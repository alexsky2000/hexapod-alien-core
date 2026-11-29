"""Optuna-driven PPO search, official evaluation, and top-policy distillation."""

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import optuna
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch import nn

if __package__:
    from .arena_failsafe import StopState, TrialProgressCallback, stop_reason, write_status
else:
    from arena_failsafe import StopState, TrialProgressCallback, stop_reason, write_status

from hexapod_core.policies.base import ResidualPolicy
from hexapod_core.sim.controller_variants import ControllerVariant, VARIANT_B
from hexapod_core.sim.env_hexapod import HexapodResidualEnv
from hexapod_core.sim.official_judge import SUMMARY_COLUMNS, run_official_evaluation


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "night_champion"
MODEL_DIR = RUN_DIR / "models"
TELEMETRY_PATH = RUN_DIR / "night_telemetry.csv"
STATUS_PATH = RUN_DIR / "arena_status.json"
NUM_ENVS = 12
BASELINE_SCORE = 51.34
TELEMETRY_COLUMNS = (
    "Trial_Number",
    "State",
    "Model_Path",
    "Params_JSON",
    "Error",
    *SUMMARY_COLUMNS,
)


def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    params = {
        "clock_hz": trial.suggest_float("clock_hz", 1.50, 2.15, step=0.05),
        "residual_scale": trial.suggest_float("residual_scale", 0.11, 0.19, step=0.01),
        "hip_scale_ratio": trial.suggest_float("hip_scale_ratio", 0.4, 1.0, step=0.1),
        "yaw_kp": trial.suggest_float("yaw_kp", 0.0, 0.14, step=0.02),
        "y_pen": trial.suggest_float("y_pen", 1.5, 5.0, step=0.5),
        "yaw_pen": trial.suggest_float("yaw_pen", 2.0, 5.0, step=0.5),
        "smooth_pen": trial.suggest_float("smooth_pen", 0.15, 0.45, step=0.05),
        "lr": trial.suggest_categorical("lr", [2e-4, 3e-4, 4.5e-4]),
    }
    consumed_keys = {
        "clock_hz",
        "residual_scale",
        "hip_scale_ratio",
        "yaw_kp",
        "y_pen",
        "yaw_pen",
        "smooth_pen",
        "lr",
    }
    if set(params) != consumed_keys:
        raise RuntimeError(
            "Refusing to retain Optuna parameters that are not consumed by the "
            "environment and benchmark"
        )
    return params


def _variant_for_params(
    params: dict[str, Any],
    *,
    add_bumps: bool = False,
) -> ControllerVariant:
    residual_scale = float(params["residual_scale"])
    hip_scale = residual_scale * float(params["hip_scale_ratio"])
    per_joint_scale = (hip_scale, residual_scale, residual_scale) * 6
    return ControllerVariant(
        name="night_arena",
        phase_stagger_rad=VARIANT_B.phase_stagger_rad,
        torque_limit_pct=84.5,
        forward_reward_weight=VARIANT_B.forward_reward_weight,
        clock_hz=float(params["clock_hz"]),
        residual_scale=per_joint_scale,
        y_pen=float(params["y_pen"]),
        yaw_pen=float(params["yaw_pen"]),
        smooth_pen=float(params["smooth_pen"]),
        lateral_velocity_penalty=VARIANT_B.lateral_velocity_penalty,
        yaw_rate_penalty=VARIANT_B.yaw_rate_penalty,
        yaw_kp=float(params["yaw_kp"]),
        add_bumps=add_bumps,
    )


def _curriculum_steps(total_steps: int) -> tuple[int, int]:
    if total_steps < 2:
        raise ValueError("Curriculum training needs at least two timesteps.")
    flat_steps = round(total_steps * (2.0 / 3.0))
    flat_steps = min(max(flat_steps, 1), total_steps - 1)
    return flat_steps, total_steps - flat_steps


def _make_env(variant: ControllerVariant) -> HexapodResidualEnv:
    return variant.make_env()


def _append_telemetry(row: dict[str, Any]) -> None:
    exists = TELEMETRY_PATH.exists() and TELEMETRY_PATH.stat().st_size > 0
    if exists:
        with TELEMETRY_PATH.open("r", newline="", encoding="utf-8") as file:
            columns = next(csv.reader(file), [])
        if columns != list(TELEMETRY_COLUMNS):
            raise ValueError(f"Night telemetry schema mismatch: {TELEMETRY_PATH}")
    with TELEMETRY_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TELEMETRY_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in TELEMETRY_COLUMNS})
        file.flush()


def _prune_models(limit: int = 10) -> None:
    ranked_models = []
    if TELEMETRY_PATH.exists():
        with TELEMETRY_PATH.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("Admissible") != "1" or not row.get("Model_Path"):
                    continue
                model_path = (ROOT / row["Model_Path"]).resolve()
                if model_path.parent != MODEL_DIR.resolve() or not model_path.is_file():
                    continue
                ranked_models.append((float(row["Score"]), model_path))

    ranked_models.sort(key=lambda item: (-item[0], item[1].name))
    retained = {path for _, path in ranked_models[:limit]}
    for model_path in MODEL_DIR.glob("*.zip"):
        if model_path.resolve() not in retained:
            model_path.unlink()


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [layer for layer in module.modules() if isinstance(layer, nn.Linear)]


def _model_weights(model: PPO) -> tuple[tuple, tuple, tuple, tuple]:
    hidden = _linear_layers(model.policy.mlp_extractor.policy_net)
    output = _linear_layers(model.policy.action_net)
    if len(hidden) != 2 or len(output) != 1:
        raise ValueError("Expected a two-hidden-layer PPO actor and one action layer.")

    def weight_values(layer: nn.Linear) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(float(value) for value in row)
            for row in layer.weight.detach().cpu().numpy()
        )

    def bias_values(layer: nn.Linear) -> tuple[float, ...]:
        return tuple(float(value) for value in layer.bias.detach().cpu().numpy())

    return (
        tuple(weight_values(layer) for layer in hidden),
        tuple(bias_values(layer) for layer in hidden),
        weight_values(output[0]),
        bias_values(output[0]),
    )


class _PythonMlpPolicy(ResidualPolicy):
    def __init__(self, weights: tuple[tuple, tuple, tuple, tuple]):
        self.hidden_weights, self.hidden_biases, self.output_weights, self.output_bias = weights

    def predict_residual(self, observation: Sequence[float]) -> list[float]:
        if len(observation) != 29:
            raise ValueError(f"Expected 29 observation values, got {len(observation)}.")
        values = [float(value) for value in observation]
        for layer_weights, layer_bias in zip(self.hidden_weights, self.hidden_biases):
            values = [
                math.tanh(bias + sum(weight * value for weight, value in zip(row, values)))
                for row, bias in zip(layer_weights, layer_bias)
            ]
        output = [
            bias + sum(weight * value for weight, value in zip(row, values))
            for row, bias in zip(self.output_weights, self.output_bias)
        ]
        return [max(-1.0, min(1.0, value)) for value in output]

    def predict(self, observation: Sequence[float], deterministic: bool = True):
        return self.predict_residual(observation), None


def _write_policy_module(
    weights: tuple[tuple, tuple, tuple, tuple],
    path: Path,
    class_name: str,
    metadata: dict[str, Any],
) -> None:
    hidden_weights, hidden_biases, output_weights, output_bias = weights
    source = f'''"""Generated deterministic residual policy."""

import math
from collections.abc import Sequence

from hexapod_core.policies.base import ResidualPolicy


POLICY_METADATA = {metadata!r}
_HIDDEN_WEIGHTS = {hidden_weights!r}
_HIDDEN_BIASES = {hidden_biases!r}
_OUTPUT_WEIGHTS = {output_weights!r}
_OUTPUT_BIASES = {output_bias!r}


class {class_name}(ResidualPolicy):
    def predict_residual(self, observation: Sequence[float]) -> list[float]:
        if len(observation) != 29:
            raise ValueError(f"Expected 29 observation values, got {{len(observation)}}.")
        values = [float(value) for value in observation]
        for layer_weights, layer_bias in zip(_HIDDEN_WEIGHTS, _HIDDEN_BIASES):
            values = [
                math.tanh(bias + sum(weight * value for weight, value in zip(row, values)))
                for row, bias in zip(layer_weights, layer_bias)
            ]
        output = [
            bias + sum(weight * value for weight, value in zip(row, values))
            for row, bias in zip(_OUTPUT_WEIGHTS, _OUTPUT_BIASES)
        ]
        return [max(-1.0, min(1.0, value)) for value in output]

    def predict(self, observation: Sequence[float], deterministic: bool = True):
        return self.predict_residual(observation), None
'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _load_baseline_score() -> float:
    path = ROOT / "data" / "baselines" / "official_record.json"
    if not path.exists():
        return BASELINE_SCORE
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload.get("score", BASELINE_SCORE))


def _current_best_score(study: optuna.Study, baseline_score: float) -> float:
    best = baseline_score
    for candidate in study.get_trials(deepcopy=False):
        metrics = candidate.user_attrs.get("metrics", {})
        if candidate.state == optuna.trial.TrialState.COMPLETE and metrics.get("Admissible") == 1:
            best = max(best, float(metrics["Score"]))
    if TELEMETRY_PATH.exists():
        with TELEMETRY_PATH.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("Admissible") == "1" and row.get("Score"):
                    best = max(best, float(row["Score"]))
    return best


def _log_champion(
    model: PPO,
    model_path: Path,
    trial_number: int,
    params: dict[str, Any],
    summary: dict[str, Any],
    best_score: float,
) -> None:
    champion_path = ROOT / "src" / "hexapod_core" / "policies" / "pico_champion.py"
    champion_zip = model_path
    _write_policy_module(
        _model_weights(model),
        champion_path,
        "PicoChampionPolicy",
        {
            "trial_number": trial_number,
            "score": float(summary["Score"]),
            "config": params,
        },
    )
    with (ROOT / "DECISIONS.md").open("a", encoding="utf-8") as file:
        file.write(
            f"\n- [Night arena {datetime.now(timezone.utc).isoformat()}] "
            f"Trial {trial_number}: score {summary['Score']}, "
            f"distance {summary['Dist_Moy_cm']} cm, "
            f"max drift {summary['Derive_Max_Pire_cm']} cm, "
            f"peak MG90S {summary['MG90S_Pire_Absolu_%']}%; "
            f"model `{champion_zip.relative_to(ROOT).as_posix()}`; "
            f"configuration `{json.dumps(params, sort_keys=True)}` "
            f"(previous best {best_score}).\n"
        )


def _objective(
    trial: optuna.Trial,
    study: optuna.Study,
    steps: int,
    seed: int,
    baseline_score: float,
    run_id: str,
    stop_state: StopState,
    trial_target: int | None,
) -> float:
    params = _suggest_params(trial)
    variant = _variant_for_params(params)
    trial_number = trial.number + 1
    trial_id = f"{run_id}_trial_{trial_number:04d}"
    model_stub = MODEL_DIR / trial_id
    model_path = model_stub.with_suffix(".zip")
    summary = None
    status = "FAILED"
    error = ""
    train_time_s = 0.0
    flat_steps, bump_steps = _curriculum_steps(steps)
    n_steps = 128 if steps < 200_000 else 1024
    write_status(STATUS_PATH, {
        "run": "night_arena",
        "state": "starting_trial",
        "trial": trial_number,
        "trial_target": trial_target,
        "total_target": steps,
        "stop_reason": stop_state.reason,
    })
    try:
        flat_variant = _variant_for_params(params, add_bumps=False)
        flat_env = SubprocVecEnv(
            [partial(_make_env, flat_variant) for _ in range(NUM_ENVS)],
            start_method="spawn",
        )
        try:
            trial_seed = seed + trial.number
            flat_env.seed(trial_seed)
            model = PPO(
                "MlpPolicy",
                flat_env,
                verbose=0,
                device="cpu",
                seed=trial_seed,
                learning_rate=float(params["lr"]),
                n_steps=n_steps,
                batch_size=384,
                n_epochs=10,
                policy_kwargs={"net_arch": [64, 64]},
            )
            train_started = time.perf_counter()
            model.learn(
                total_timesteps=flat_steps,
                callback=TrialProgressCallback(
                    root=ROOT,
                    status_path=STATUS_PATH,
                    stop_state=stop_state,
                    run_name="night_arena",
                    trial_number=trial_number,
                    trial_target=trial_target,
                    stage="flat",
                    stage_start=model.num_timesteps,
                    stage_target=flat_steps,
                    total_target=steps,
                ),
            )
        finally:
            flat_env.close()

        bump_variant = _variant_for_params(params, add_bumps=True)
        bump_env = SubprocVecEnv(
            [partial(_make_env, bump_variant) for _ in range(NUM_ENVS)],
            start_method="spawn",
        )
        try:
            bump_env.seed(seed + trial.number + 100_000)
            model.set_env(bump_env)
            model.learn(
                total_timesteps=bump_steps,
                reset_num_timesteps=False,
                callback=TrialProgressCallback(
                    root=ROOT,
                    status_path=STATUS_PATH,
                    stop_state=stop_state,
                    run_name="night_arena",
                    trial_number=trial_number,
                    trial_target=trial_target,
                    stage="micro-bumps",
                    stage_start=model.num_timesteps,
                    stage_target=bump_steps,
                    total_target=steps,
                ),
            )
        finally:
            bump_env.close()
        train_time_s = time.perf_counter() - train_started
        model.save(str(model_stub))
        stop_state.poll(force=True)
        if stop_state.reason:
            trial.set_user_attr("stop_reason", stop_state.reason)
        write_status(STATUS_PATH, {
            "run": "night_arena",
            "state": "evaluating",
            "trial": trial_number,
            "trial_target": trial_target,
            "stage": "official-evaluation",
            "steps_completed": int(model.num_timesteps),
            "total_target": steps,
            "stop_reason": stop_state.reason,
        })

        trial.set_user_attr("model_path", model_path.relative_to(ROOT).as_posix())
        trial.set_user_attr("config", params)
        summary = run_official_evaluation(
            session_id=f"night-arena-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
            variant_name="night_arena",
            trial_id=trial_id,
            policy_obj=model,
            env_factory=variant.make_env,
            train_time_s=train_time_s,
            cfg_dict={
                **params,
                "hip_residual_scale": variant.residual_scale[0],
                "knee_residual_scale": variant.residual_scale[1],
                "ankle_residual_scale": variant.residual_scale[2],
                "torque_limit_pct": variant.torque_limit_pct,
                "lateral_velocity_penalty": variant.lateral_velocity_penalty,
                "yaw_rate_penalty": variant.yaw_rate_penalty,
                "terrain_curriculum": {
                    "flat_steps": flat_steps,
                    "bumpy_steps": bump_steps,
                    "flat_add_bumps": False,
                    "bumpy_add_bumps": True,
                },
                "num_envs": NUM_ENVS,
                "total_timesteps": steps,
            },
            mode="OFFICIAL",
            output_dir=RUN_DIR / "judge",
        )
        trial.set_user_attr("metrics", summary)

        if (
            summary["Admissible"] == 1
            and float(summary["MG90S_Pire_Absolu_%"]) < 85.0
        ):
            best_score = _current_best_score(study, baseline_score)
            if float(summary["Score"]) > best_score:
                _log_champion(
                    model,
                    model_path,
                    trial_number,
                    params,
                    summary,
                    best_score,
                )
        status = "COMPLETE"
        return float(summary["Score"])
    finally:
        if status != "COMPLETE":
            exception = sys.exc_info()[1]
            if exception is not None:
                error = f"{type(exception).__name__}: {exception}"
        row = {
            "Trial_Number": trial_number,
            "State": status,
            "Model_Path": model_path.relative_to(ROOT).as_posix() if model_path.exists() else "",
            "Params_JSON": json.dumps(params, sort_keys=True),
            "Error": error,
        }
        if summary is not None:
            row.update(summary)
        _append_telemetry(row)
        _prune_models()
        write_status(STATUS_PATH, {
            "run": "night_arena",
            "state": "trial_complete" if status == "COMPLETE" else "trial_failed",
            "trial": trial_number,
            "trial_target": trial_target,
            "score": None if summary is None else summary.get("Score"),
            "drift_cm": None if summary is None else summary.get("Derive_Max_Pire_cm"),
            "mg90s_pct": None if summary is None else summary.get("MG90S_Pire_Absolu_%"),
            "stop_reason": stop_state.reason,
        })


def _stop_after_current_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    stop_state: StopState,
) -> None:
    reason = trial.user_attrs.get("stop_reason") or stop_state.poll(force=True)
    if reason:
        study.set_user_attr("stop_reason", reason)
        write_status(STATUS_PATH, {
            "run": "night_arena",
            "state": "stopped",
            "trial": trial.number + 1,
            "stop_reason": reason,
            "champion_path": "src/hexapod_core/policies/pico_champion.py",
        })
        print(f"Arena stopped after trial {trial.number + 1}: {reason}", flush=True)
        study.stop()


def _completed_results(study: optuna.Study) -> list[dict[str, Any]]:
    results = []
    for trial in study.get_trials(deepcopy=False):
        metrics = trial.user_attrs.get("metrics")
        if trial.state == optuna.trial.TrialState.COMPLETE and metrics:
            results.append({
                "trial": trial,
                "metrics": metrics,
                "params": trial.params,
                "model_path": trial.user_attrs.get("model_path", ""),
            })
    return results


def _distill_top_five(
    study: optuna.Study,
    seed: int,
) -> tuple[str, dict[str, Any] | None]:
    results = [
        result
        for result in _completed_results(study)
        if result["metrics"].get("Admissible") == 1
    ]
    results.sort(key=lambda result: float(result["metrics"]["Score"]), reverse=True)
    if len(results) < 5:
        return f"Skipped: {len(results)} admissible policies; five are required.", None
    teachers = results[:5]
    teacher_models = [
        PPO.load(str(ROOT / result["model_path"]), device="cpu")
        for result in teachers
    ]
    observations: list[np.ndarray] = []
    for index, result in enumerate(teachers):
        env = _variant_for_params(result["params"]).make_env()
        try:
            obs, _ = env.reset(seed=seed + 1000 + index)
            for episode in range(5):
                obs, _ = env.reset(seed=seed + 1000 + index * 10 + episode)
                for _ in range(env.max_steps):
                    observations.append(np.asarray(obs, dtype=np.float32).copy())
                    action = teacher_models[index].predict(obs, deterministic=True)[0]
                    obs, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        break
        finally:
            env.close()

    observation_array = np.asarray(observations, dtype=np.float32)
    targets = []
    for start in range(0, len(observation_array), 512):
        batch = observation_array[start:start + 512]
        teacher_outputs = [
            np.asarray(model.predict(batch, deterministic=True)[0], dtype=np.float32)
            for model in teacher_models
        ]
        targets.append(np.mean(teacher_outputs, axis=0))
    target_array = np.concatenate(targets, axis=0)

    student = nn.Sequential(
        nn.Linear(29, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 18),
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    observations_tensor = torch.from_numpy(observation_array)
    targets_tensor = torch.from_numpy(target_array)
    generator = torch.Generator().manual_seed(seed)
    batch_size = min(256, len(observations_tensor))
    for _ in range(25):
        order = torch.randperm(len(observations_tensor), generator=generator)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            prediction = student(observations_tensor[indices])
            loss = torch.mean(torch.square(prediction - targets_tensor[indices]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    layers = _linear_layers(student)
    if len(layers) != 3:
        raise ValueError("Distilled student must have two hidden layers and one output layer.")
    weights = (
        tuple(
            tuple(tuple(float(value) for value in row) for row in layer.weight.detach().numpy())
            for layer in layers[:2]
        ),
        tuple(
            tuple(float(value) for value in layer.bias.detach().numpy())
            for layer in layers[:2]
        ),
        tuple(tuple(float(value) for value in row) for row in layers[2].weight.detach().numpy()),
        tuple(float(value) for value in layers[2].bias.detach().numpy()),
    )
    distilled_path = ROOT / "src" / "hexapod_core" / "policies" / "pico_distilled_champion.py"
    champion = teachers[0]
    variant = _variant_for_params(champion["params"])
    _write_policy_module(
        weights,
        distilled_path,
        "PicoDistilledChampionPolicy",
        {
            "teacher_trials": [result["trial"].number + 1 for result in teachers],
            "teacher_scores": [result["metrics"]["Score"] for result in teachers],
            "config": champion["params"],
        },
    )
    policy = _PythonMlpPolicy(weights)
    summary = run_official_evaluation(
        session_id=f"night-distilled-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
        variant_name="pico_distilled_champion",
        trial_id="top_five_distillation",
        policy_obj=policy,
        env_factory=variant.make_env,
        train_time_s=0.0,
        cfg_dict={
            **champion["params"],
            "teacher_trials": [result["trial"].number + 1 for result in teachers],
            "distillation_observations": len(observation_array),
        },
        mode="DISTILLED",
        output_dir=RUN_DIR / "distilled_judge",
    )
    return f"Evaluated top-five distillation into {distilled_path.relative_to(ROOT).as_posix()}.", summary


def _write_insights(
    study: optuna.Study,
    baseline_score: float,
    distillation_status: str,
    distillation_summary: dict[str, Any] | None,
) -> None:
    results = _completed_results(study)
    admissible = [
        result for result in results if result["metrics"].get("Admissible") == 1
    ]
    admissible.sort(key=lambda result: float(result["metrics"]["Score"]), reverse=True)
    params = (
        "clock_hz", "residual_scale", "hip_scale_ratio", "yaw_kp",
        "y_pen", "yaw_pen", "smooth_pen", "lr",
    )
    lines = [
        "# Night Arena Insights",
        "",
        f"- Baseline score: {baseline_score:.2f}",
        "- Terrain curriculum: 400k/600k flat, then 200k/600k micro-bumps at the default step count.",
        f"- Completed trials: {len(results)}",
        f"- Failed trials: {sum(trial.state != optuna.trial.TrialState.COMPLETE for trial in study.get_trials(deepcopy=False))}",
        f"- Admissible trials: {len(admissible)}",
        f"- Distillation: {distillation_status}",
        "",
        "## Best parameter ranges among admissible trials",
        "",
    ]
    if admissible:
        for name in params:
            values = [float(result["params"][name]) for result in admissible]
            lines.append(f"- `{name}`: {min(values):g} to {max(values):g}")
    else:
        lines.append("- No admissible trials; ranges are unavailable.")

    failure_counts: dict[str, int] = {}
    for result in results:
        metrics = result["metrics"]
        if metrics.get("Admissible") == 1:
            continue
        reasons = []
        if float(metrics.get("Chutes", 0)) > 0:
            reasons.append("fall")
        if float(metrics.get("Dist_Pire_cm", 0)) < 55.0:
            reasons.append("minimum distance")
        if float(metrics.get("Derive_Max_Pire_cm", 0)) > 18.0:
            reasons.append("lateral drift")
        if not reasons:
            reasons.append("other admissibility condition")
        for reason in reasons:
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
    lines.extend(["", "## Failure modes", ""])
    if failure_counts:
        lines.extend(f"- {reason}: {count} trial(s)" for reason, count in sorted(failure_counts.items()))
    else:
        lines.append("- No inadmissible completed trials.")

    lines.extend([
        "",
        "## Top 5 admissible runs",
        "",
        "| Trial | Score | Mean distance (cm) | Worst drift (cm) | Peak MG90S (%) | Config |",
        "|---:|---:|---:|---:|---:|:---|",
    ])
    for result in admissible[:5]:
        metrics = result["metrics"]
        config = json.dumps(result["params"], sort_keys=True)
        lines.append(
            f"| {result['trial'].number + 1} | {metrics['Score']} | "
            f"{metrics['Dist_Moy_cm']} | {metrics['Derive_Max_Pire_cm']} | "
            f"{metrics['MG90S_Pire_Absolu_%']} | `{config}` |"
        )
    if not admissible:
        lines.append("| - | - | - | - | - | No admissible run |")

    if distillation_summary is not None:
        lines.extend([
            "",
            "## Distilled policy evaluation",
            "",
            f"- Score: {distillation_summary['Score']}",
            f"- Mean distance: {distillation_summary['Dist_Moy_cm']} cm",
            f"- Worst drift: {distillation_summary['Derive_Max_Pire_cm']} cm",
            f"- Peak MG90S: {distillation_summary['MG90S_Pire_Absolu_%']}%",
        ])
    (RUN_DIR / "NIGHT_INSIGHTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Maximum new trials; defaults to running until --hours expires.",
    )
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--hours", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args(argv)
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be at least 1.")
    if args.steps < 2:
        parser.error("--steps must be at least 2 for the terrain curriculum.")
    if not math.isfinite(args.hours) or args.hours <= 0.0:
        parser.error("--hours must be a positive finite number.")
    timeout = int(args.hours * 3600)
    if timeout < 1:
        parser.error("--hours must provide at least one second.")

    os.chdir(ROOT)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _prune_models()
    baseline_score = _load_baseline_score()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    study = optuna.create_study(
        study_name="night_arena",
        storage="sqlite:///runs/night_champion/optuna_study.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    stop_state = StopState(ROOT)
    distillation_status = "Not run."
    distillation_summary = None
    try:
        reason = stop_state.poll(force=True)
        if reason:
            distillation_status = f"Skipped after safe stop: {reason}"
            write_status(STATUS_PATH, {
                "run": "night_arena",
                "state": "stopped_before_trial",
                "stop_reason": reason,
                "champion_path": "src/hexapod_core/policies/pico_champion.py",
            })
        else:
            study.optimize(
                lambda trial: _objective(
                    trial,
                    study,
                    args.steps,
                    args.seed,
                    baseline_score,
                    run_id,
                    stop_state,
                    args.trials,
                ),
                n_trials=args.trials,
                timeout=timeout,
                n_jobs=1,
                callbacks=[partial(_stop_after_current_trial, stop_state=stop_state)],
            )
            reason = stop_state.poll(force=True)
            if reason:
                distillation_status = f"Skipped after safe stop: {reason}"
                write_status(STATUS_PATH, {
                    "run": "night_arena",
                    "state": "stopped",
                    "stop_reason": reason,
                    "champion_path": "src/hexapod_core/policies/pico_champion.py",
                })
            else:
                distillation_status, distillation_summary = _distill_top_five(study, args.seed)
                write_status(STATUS_PATH, {
                    "run": "night_arena",
                    "state": "complete",
                    "completed_trials": len(_completed_results(study)),
                    "stop_reason": None,
                })
    finally:
        _write_insights(study, baseline_score, distillation_status, distillation_summary)
    print(f"Night arena report: {RUN_DIR / 'NIGHT_INSIGHTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
