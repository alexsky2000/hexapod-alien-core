"""Run a focused Layer 1 grid and paired three-seed policy verification."""

import ast
import csv
import json
import os
import re
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

import night_arena as arena


ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "focused_reflex_20261128"
RUN_DIR = ROOT / "runs" / RUN_NAME
MODEL_DIR = RUN_DIR / "models"
TRIALS = 16
STEPS = 600_000
BASE_SEED = 20261128
NUM_ENVS = 12
TRIAL_60_MODEL = ROOT / "runs" / "night_champion" / "models" / "20261128T054718_trial_0060.zip"
TRIAL_60_CONFIG = {
    "clock_hz": 2.1,
    "residual_scale": 0.18,
    "hip_scale_ratio": 0.4,
    "yaw_kp": 0.14,
    "y_pen": 2.0,
    "yaw_pen": 4.0,
    "smooth_pen": 0.25,
    "lr": 0.0003,
}
TRIAL_60_SEARCH_SCORE = 53.19
FIXED_CONFIG = {
    "clock_hz": 2.1,
    "residual_scale": 0.18,
    "y_pen": 2.0,
    "yaw_pen": 4.0,
    "smooth_pen": 0.25,
    "lr": 0.0003,
}
GRID = {
    "hip_scale_ratio": [0.25, 0.30, 0.35, 0.40, 0.45],
    "yaw_kp": [0.12, 0.14, 0.16, 0.18, 0.20, 0.22],
}
VERIFICATION_SCENARIOS = (
    (43101, 0.91, -0.014),
    (58237, 1.17, 0.006),
    (76493, 1.46, 0.026),
)


def _config_for_trial(trial: optuna.Trial) -> dict[str, Any]:
    return {
        **FIXED_CONFIG,
        "hip_scale_ratio": trial.suggest_float(
            "hip_scale_ratio", min(GRID["hip_scale_ratio"]),
            max(GRID["hip_scale_ratio"]), step=0.05,
        ),
        "yaw_kp": trial.suggest_float(
            "yaw_kp", min(GRID["yaw_kp"]), max(GRID["yaw_kp"]), step=0.02,
        ),
    }


def _train_trial(
    trial: optuna.Trial,
    stop_state: arena.StopState,
    trial_target: int,
) -> float:
    config = _config_for_trial(trial)
    variant = arena._variant_for_params(config)
    trial_seed = BASE_SEED + trial.number
    flat_steps, bump_steps = arena._curriculum_steps(STEPS)
    model_stub = MODEL_DIR / f"trial_{trial.number + 1:02d}"
    started = time.perf_counter()
    model = None
    status_path = RUN_DIR / "arena_status.json"
    arena.write_status(status_path, {
        "run": RUN_NAME,
        "state": "starting_trial",
        "trial": trial.number + 1,
        "trial_target": trial_target,
        "total_target": STEPS,
        "stop_reason": stop_state.reason,
    })

    flat_variant = arena._variant_for_params(config, add_bumps=False)
    flat_env = SubprocVecEnv(
        [partial(arena._make_env, flat_variant) for _ in range(NUM_ENVS)],
        start_method="spawn",
    )
    try:
        flat_env.seed(trial_seed)
        model = PPO(
            "MlpPolicy",
            flat_env,
            verbose=0,
            device="cpu",
            seed=trial_seed,
            learning_rate=float(config["lr"]),
            n_steps=1024,
            batch_size=384,
            n_epochs=10,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(
            total_timesteps=flat_steps,
            callback=arena.TrialProgressCallback(
                root=ROOT,
                status_path=status_path,
                stop_state=stop_state,
                run_name=RUN_NAME,
                trial_number=trial.number + 1,
                trial_target=trial_target,
                stage="flat",
                stage_start=model.num_timesteps,
                stage_target=flat_steps,
                total_target=STEPS,
            ),
        )
    finally:
        flat_env.close()

    bump_variant = arena._variant_for_params(config, add_bumps=True)
    bump_env = SubprocVecEnv(
        [partial(arena._make_env, bump_variant) for _ in range(NUM_ENVS)],
        start_method="spawn",
    )
    try:
        bump_env.seed(trial_seed + 100_000)
        model.set_env(bump_env)
        model.learn(
            total_timesteps=bump_steps,
            reset_num_timesteps=False,
            callback=arena.TrialProgressCallback(
                root=ROOT,
                status_path=status_path,
                stop_state=stop_state,
                run_name=RUN_NAME,
                trial_number=trial.number + 1,
                trial_target=trial_target,
                stage="micro-bumps",
                stage_start=model.num_timesteps,
                stage_target=bump_steps,
                total_target=STEPS,
            ),
        )
    finally:
        bump_env.close()

    train_time_s = time.perf_counter() - started
    model_path = model_stub.with_suffix(".zip")
    model.save(str(model_stub))
    stop_state.poll(force=True)
    trial.set_user_attr("config", config)
    trial.set_user_attr("actual_timesteps", int(model.num_timesteps))
    trial.set_user_attr("model_path", model_path.relative_to(ROOT).as_posix())
    if stop_state.reason:
        trial.set_user_attr("stop_reason", stop_state.reason)
    arena.write_status(status_path, {
        "run": RUN_NAME,
        "state": "evaluating",
        "trial": trial.number + 1,
        "trial_target": trial_target,
        "stage": "official-evaluation",
        "steps_completed": int(model.num_timesteps),
        "total_target": STEPS,
        "stop_reason": stop_state.reason,
    })
    summary = arena.run_official_evaluation(
        session_id=f"{RUN_NAME}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}",
        variant_name="focused_reflex_search",
        trial_id=f"grid_{trial.number + 1:02d}",
        policy_obj=model,
        env_factory=variant.make_env,
        train_time_s=train_time_s,
        cfg_dict={
            **config,
            "num_envs": NUM_ENVS,
            "requested_timesteps": STEPS,
            "actual_timesteps": int(model.num_timesteps),
            "curriculum_flat_timesteps": flat_steps,
            "curriculum_bumpy_timesteps": bump_steps,
            "training_seed": trial_seed,
        },
        mode="FOCUSED_GRID",
        output_dir=RUN_DIR / "search_judge",
    )
    trial.set_user_attr("metrics", summary)
    arena.write_status(status_path, {
        "run": RUN_NAME,
        "state": "trial_complete",
        "trial": trial.number + 1,
        "trial_target": trial_target,
        "score": summary["Score"],
        "drift_cm": summary["Derive_Max_Pire_cm"],
        "mg90s_pct": summary["MG90S_Pire_Absolu_%"],
        "stop_reason": stop_state.reason,
    })
    print(
        f"Grid trial {trial.number + 1}/{TRIALS}: {config} "
        f"score={summary['Score']} admissible={summary['Admissible']} "
        f"actual_timesteps={model.num_timesteps}",
        flush=True,
    )
    return float(summary["Score"])


def _stop_after_current_trial(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    stop_state: arena.StopState,
) -> None:
    reason = trial.user_attrs.get("stop_reason") or stop_state.poll(force=True)
    if reason:
        study.set_user_attr("stop_reason", reason)
        arena.write_status(RUN_DIR / "arena_status.json", {
            "run": RUN_NAME,
            "state": "stopped",
            "trial": trial.number + 1,
            "stop_reason": reason,
            "champion_path": "src/hexapod_core/policies/pico_champion.py",
        })
        print(f"Arena stopped after grid trial {trial.number + 1}: {reason}", flush=True)
        study.stop()


def _seed_evaluations(
    policy: PPO,
    variant: Any,
    variant_name: str,
    trial_id: str,
) -> list[dict[str, Any]]:
    rows = []
    for seed, friction, mass_delta in VERIFICATION_SCENARIOS:
        summary = arena.run_official_evaluation(
            session_id=f"{RUN_NAME}-verification",
            variant_name=variant_name,
            trial_id=f"{trial_id}_seed_{seed}",
            policy_obj=policy,
            env_factory=variant.make_env,
            train_time_s=0.0,
            cfg_dict={
                "config": trial_id,
                "verification_seed": seed,
                "friction": friction,
                "mass_delta_kg": mass_delta,
            },
            mode="THREE_SEED_VERIFICATION",
            scenarios=((seed, friction, mass_delta),),
            output_dir=RUN_DIR / "verification_judge",
        )
        rows.append({
            "policy": variant_name,
            "seed": seed,
            "friction": friction,
            "mass_delta_kg": mass_delta,
            "score": float(summary["Score"]),
            "admissible": int(summary["Admissible"]),
            "distance_cm": float(summary["Dist_Moy_cm"]),
            "worst_drift_cm": float(summary["Derive_Max_Pire_cm"]),
            "mean_mg90s_pct": float(summary["MG90S_Moy_%"]),
        })
    return rows


def _summary_by_policy(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result = {}
    for policy in ("focused_candidate", "trial_60"):
        scores = [row["score"] for row in rows if row["policy"] == policy]
        result[policy] = {
            "mean_score": round(float(np.mean(scores)), 2),
            "worst_score": round(float(np.min(scores)), 2),
        }
    return result


def _candidate_rank(trial: optuna.trial.FrozenTrial) -> tuple[float, float]:
    metrics = trial.user_attrs["metrics"]
    official_score = float(metrics["Score"])
    raw_score = (
        float(metrics["Dist_Moy_cm"])
        - 0.5 * float(metrics["Dist_Std_cm"])
        - 2.5 * float(metrics["Derive_Max_Pire_cm"])
        - 0.25 * float(metrics["MG90S_Moy_%"])
        - 15.0 * float(metrics["Chassis_Shake_Moy"])
    )
    return official_score, raw_score


def _top_five_study(
    existing: optuna.Study,
    focused: optuna.Study,
) -> optuna.Study:
    combined = optuna.create_study(direction="maximize")
    existing_results = arena._completed_results(existing)
    for result in existing_results:
        combined.add_trial(result["trial"])
    if not existing_results:
        raise RuntimeError("The existing night_arena study has no completed trials.")
    distributions = dict(existing_results[0]["trial"].distributions)
    distributions["hip_scale_ratio"] = optuna.distributions.FloatDistribution(
        low=0.25, high=1.0,
    )
    distributions["yaw_kp"] = optuna.distributions.FloatDistribution(
        low=0.0, high=0.22,
    )
    for result in arena._completed_results(focused):
        trial = result["trial"]
        config = trial.user_attrs["config"]
        combined.add_trial(optuna.trial.create_trial(
            value=float(trial.value),
            params=config,
            distributions=distributions,
            user_attrs={
                **trial.user_attrs,
                "focused_grid_trial": trial.number + 1,
            },
        ))
    return combined


def _previous_distilled_score() -> float:
    insights = (ROOT / "runs" / "night_champion" / "NIGHT_INSIGHTS.md").read_text(
        encoding="utf-8"
    )
    section = insights.split("## Distilled policy evaluation", 1)[1]
    match = re.search(r"- Score:\s*(-?\d+(?:\.\d+)?)", section)
    if match is None:
        raise RuntimeError("Could not read the previous distilled-policy score.")
    return float(match.group(1))


def _consider_top_five_update(
    focused: optuna.Study,
    existing: optuna.Study,
) -> tuple[bool, float | None, str]:
    old_results = [
        item for item in arena._completed_results(existing)
        if item["metrics"].get("Admissible") == 1
    ]
    old_results.sort(key=lambda item: float(item["metrics"]["Score"]), reverse=True)
    focused_results = [
        item for item in arena._completed_results(focused)
        if item["metrics"].get("Admissible") == 1
    ]
    if len(old_results) >= 5:
        old_cutoff = float(old_results[4]["metrics"]["Score"])
        if not any(
            float(item["metrics"]["Score"]) > old_cutoff
            for item in focused_results
        ):
            return False, None, (
                f"Focused candidates did not exceed the existing top-five cutoff "
                f"of {old_cutoff:.2f}."
            )
    combined = _top_five_study(existing, focused)
    new_results = [
        item for item in arena._completed_results(combined)
        if item["metrics"].get("Admissible") == 1
    ]
    new_results.sort(key=lambda item: float(item["metrics"]["Score"]), reverse=True)
    new_teachers = [
        item for item in new_results[:5]
        if item["trial"].user_attrs.get("focused_grid_trial") is not None
    ]
    if not new_teachers:
        return False, None, "Focused trials did not enter the top five."

    distilled_path = ROOT / "src" / "hexapod_core" / "policies" / "pico_distilled_champion.py"
    original_source = distilled_path.read_bytes()
    previous_score = _previous_distilled_score()
    try:
        status, summary = arena._distill_top_five(combined, BASE_SEED)
        if (
            summary is None
            or summary["Admissible"] != 1
            or float(summary["Score"]) <= previous_score
        ):
            distilled_path.write_bytes(original_source)
            score = None if summary is None else float(summary["Score"])
            return False, score, f"{status} Retained previous score {previous_score:.2f}."

        source = distilled_path.read_text(encoding="utf-8")
        labels = []
        for item in new_results[:5]:
            trial = item["trial"]
            grid_number = trial.user_attrs.get("focused_grid_trial")
            labels.append(
                f"focused_grid:{grid_number}"
                if grid_number is not None
                else f"night_arena:{trial.number + 1}"
            )
        marker = "POLICY_METADATA = "
        metadata_line = next(line for line in source.splitlines() if line.startswith(marker))
        metadata = ast.literal_eval(metadata_line[len(marker):])
        metadata["teacher_labels"] = labels
        updated_line = marker + repr(metadata)
        distilled_path.write_text(source.replace(metadata_line, updated_line, 1), encoding="utf-8")
        return True, float(summary["Score"]), status
    except Exception:
        distilled_path.write_bytes(original_source)
        raise


def _append_decisions(
    winner: str,
    candidate_trial: int,
    candidate_config: dict[str, Any],
    actual_timesteps: list[int],
    rows: list[dict[str, Any]],
    summaries: dict[str, dict[str, float]],
    top_candidate_score: float,
    distilled_updated: bool,
    distilled_score: float | None,
    distilled_status: str,
) -> None:
    lines = [
        "",
        f"## Focused reflex verification {datetime.now(timezone.utc).date().isoformat()}",
        "",
        f"- Optuna study: `{RUN_NAME}`; 16 trials, 600,000 requested timesteps each, 12 `SubprocVecEnv` workers.",
        f"- PPO completed aggregate timesteps per trial: `{actual_timesteps}` (rollout-aligned; target was 600,000).",
        "- Fixed config: `clock_hz=2.1`, `residual_scale=0.18`, `y_pen=2.0`, `yaw_pen=4.0`, `smooth_pen=0.25`, `lr=0.0003`.",
        "- Search space: `hip_scale_ratio=0.25..0.45` in 0.05 steps; `yaw_kp=0.12..0.22` in 0.02 steps. Optuna sampled 16 unique pairs from the 30-pair grid.",
        f"- Top grid candidate: trial {candidate_trial}, search score {top_candidate_score:.2f}, config `{json.dumps(candidate_config, sort_keys=True)}`.",
        f"- Paired validation scenarios (seed, friction, mass delta kg): `{json.dumps(VERIFICATION_SCENARIOS)}`.",
        "",
        "| Policy | Seed | Friction | Mass delta (kg) | Score | Admissible | Distance (cm) | Worst drift (cm) | Mean MG90S (%) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['seed']} | {row['friction']:.3f} | "
            f"{row['mass_delta_kg']:.3f} | {row['score']:.2f} | {row['admissible']} | "
            f"{row['distance_cm']:.2f} | {row['worst_drift_cm']:.2f} | "
            f"{row['mean_mg90s_pct']:.1f} |"
        )
    lines.extend([
        "",
        "| Policy | Mean score | Worst-case score |",
        "|:---|---:|---:|",
    ])
    for policy in ("focused_candidate", "trial_60"):
        summary = summaries[policy]
        lines.append(
            f"| {policy} | {summary['mean_score']:.2f} | {summary['worst_score']:.2f} |"
        )
    lines.extend([
        "",
        f"- Multi-seed winner: **{winner}** (mean score is primary; worst-case score breaks ties).",
        "- Trial 60 reference config: "
        f"`{json.dumps(TRIAL_60_CONFIG, sort_keys=True)}`.",
        f"- Top-five distilled policy updated: {distilled_updated}; "
        f"score: {distilled_score if distilled_score is not None else 'not improved'}; {distilled_status}",
        "",
    ])
    with (ROOT / "DECISIONS.md").open("a", encoding="utf-8") as file:
        file.write("\n".join(lines))


def main() -> int:
    os.chdir(ROOT)
    if not TRIAL_60_MODEL.exists():
        raise FileNotFoundError(f"Trial 60 checkpoint not found: {TRIAL_60_MODEL}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(RUN_DIR / 'study.sqlite3').as_posix()}"
    study = optuna.create_study(
        study_name=RUN_NAME,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.GridSampler(GRID, seed=BASE_SEED),
    )
    stop_state = arena.StopState(ROOT)
    reason = stop_state.poll(force=True)
    if reason:
        arena.write_status(RUN_DIR / "arena_status.json", {
            "run": RUN_NAME,
            "state": "stopped_before_trial",
            "stop_reason": reason,
            "champion_path": "src/hexapod_core/policies/pico_champion.py",
        })
        print(f"Arena already stopped: {reason}", flush=True)
        return 0
    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.get_trials(deepcopy=False)
    )
    remaining = max(TRIALS - completed, 0)
    if remaining:
        study.optimize(
            lambda trial: _train_trial(trial, stop_state, TRIALS),
            n_trials=remaining,
            n_jobs=1,
            callbacks=[partial(_stop_after_current_trial, stop_state=stop_state)],
        )
    completed_trials = [
        trial for trial in study.get_trials(deepcopy=False)
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.user_attrs.get("metrics")
    ]
    reason = stop_state.poll(force=True)
    if reason and len(completed_trials) < TRIALS:
        arena.write_status(RUN_DIR / "arena_status.json", {
            "run": RUN_NAME,
            "state": "stopped",
            "completed_trials": len(completed_trials),
            "stop_reason": reason,
            "champion_path": "src/hexapod_core/policies/pico_champion.py",
        })
        print(
            f"Arena safely stopped after {len(completed_trials)} completed grid trials: {reason}",
            flush=True,
        )
        return 0
    if len(completed_trials) < TRIALS:
        raise RuntimeError(f"Expected {TRIALS} completed trials; got {len(completed_trials)}.")

    admissible = [
        trial for trial in completed_trials
        if trial.user_attrs["metrics"].get("Admissible") == 1
    ]
    candidate_trial = max(
        admissible or completed_trials,
        key=_candidate_rank,
    )
    candidate_number = candidate_trial.number + 1
    candidate_config = candidate_trial.user_attrs["config"]
    candidate_model = PPO.load(str(ROOT / candidate_trial.user_attrs["model_path"]), device="cpu")
    trial_60_model = PPO.load(str(TRIAL_60_MODEL), device="cpu")
    candidate_variant = arena._variant_for_params(candidate_config)
    trial_60_variant = arena._variant_for_params(TRIAL_60_CONFIG)
    rows = _seed_evaluations(
        candidate_model,
        candidate_variant,
        "focused_candidate",
        f"grid_{candidate_number:02d}",
    )
    rows.extend(_seed_evaluations(
        trial_60_model,
        trial_60_variant,
        "trial_60",
        "trial_60",
    ))
    summaries = _summary_by_policy(rows)
    winner = max(
        ("focused_candidate", "trial_60"),
        key=lambda policy: (
            summaries[policy]["mean_score"],
            summaries[policy]["worst_score"],
            policy == "trial_60",
        ),
    )

    if len(completed_trials) == TRIALS:
        distilled_updated, distilled_score, distilled_status = _consider_top_five_update(
            study,
            optuna.load_study(
                study_name="night_arena",
                storage="sqlite:///runs/night_champion/optuna_study.db",
            ),
        )
    else:
        distilled_updated, distilled_score = False, None
        distilled_status = f"Skipped after {len(completed_trials)} completed grid trials."

    actual_timesteps = sorted({
        int(json.loads(trial.user_attrs["metrics"]["Config_JSON"])["actual_timesteps"])
        for trial in completed_trials
    })
    if winner == "focused_candidate":
        winner_model = candidate_model
        winner_metadata = {
            "study": RUN_NAME,
            "grid_trial": candidate_number,
            "score": float(candidate_trial.user_attrs["metrics"]["Score"]),
            "config": candidate_config,
        }
    else:
        winner_model = trial_60_model
        winner_metadata = {
            "trial_number": 60,
            "score": TRIAL_60_SEARCH_SCORE,
            "config": TRIAL_60_CONFIG,
        }
    winner_metadata["verification"] = {
        "scenarios": [
            {
                "seed": row["seed"],
                "friction": row["friction"],
                "mass_delta_kg": row["mass_delta_kg"],
            }
            for row in rows
            if row["policy"] == winner
        ],
        "mean_score": summaries[winner]["mean_score"],
        "worst_case_score": summaries[winner]["worst_score"],
        "seed_scores": [
            row["score"] for row in rows if row["policy"] == winner
        ],
    }
    arena._write_policy_module(
        arena._model_weights(winner_model),
        ROOT / "src" / "hexapod_core" / "policies" / "pico_champion.py",
        "PicoChampionPolicy",
        winner_metadata,
    )

    with (RUN_DIR / "verification.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RUN_DIR / "verification_summary.json").write_text(
        json.dumps({
            "winner": winner,
            "candidate_grid_trial": candidate_number,
            "candidate_search_score": float(candidate_trial.user_attrs["metrics"]["Score"]),
            "candidate_config": candidate_config,
            "actual_timesteps_per_trial": actual_timesteps,
            "seed_summaries": summaries,
            "scenarios": VERIFICATION_SCENARIOS,
            "distilled_updated": distilled_updated,
            "distilled_score": distilled_score,
            "distilled_status": distilled_status,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    _append_decisions(
        winner,
        candidate_number,
        candidate_config,
        actual_timesteps,
        rows,
        summaries,
        float(candidate_trial.user_attrs["metrics"]["Score"]),
        distilled_updated,
        distilled_score,
        distilled_status,
    )
    arena.write_status(RUN_DIR / "arena_status.json", {
        "run": RUN_NAME,
        "state": "complete",
        "completed_trials": len(completed_trials),
        "best_score": float(candidate_trial.user_attrs["metrics"]["Score"]),
        "stop_reason": stop_state.reason,
    })
    print(
        f"Verified winner: {winner}; mean={summaries[winner]['mean_score']:.2f}, "
        f"worst={summaries[winner]['worst_score']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
