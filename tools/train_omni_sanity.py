"""Train a PPO policy across flat, slippery, and sloped omni terrain."""

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hexapod_core.sim.env_omni_hexapod import OmniHexapodEnv
from hexapod_core.sim.omni_judge import run_omni_evaluation


DEFAULT_MODEL = ROOT / "runs" / "omni_sanity" / "omni_sanity.zip"
DEFAULT_STEPS = 200_000
DEFAULT_CHECKPOINT_EVERY = 250_000
INITIAL_ENTROPY_COEF = 0.01
PROMOTION_TORQUE_LIMIT_PCT = 65.0
TRACKING_ERROR_KEYS = (
    "mean_abs_vx_error",
    "mean_abs_vy_error",
    "mean_abs_wz_error",
)


def _default_workers(cpu_count: int | None = None) -> int:
    available = os.cpu_count() if cpu_count is None else cpu_count
    return min(12, max(4, (available or 8) - 4))


def _select_device(device: str = "auto") -> str:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be one of: auto, cpu, cuda.")
    if device == "cpu":
        return "cpu"

    import torch

    cuda_available = torch.cuda.is_available()
    if device == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested, but PyTorch CUDA is unavailable.")
    return "cuda" if cuda_available else "cpu"


def _linear_schedule(initial_value: float):
    def schedule(progress_remaining: float) -> float:
        return initial_value * max(0.0, float(progress_remaining))

    return schedule


class _TerrainOmniHexapodEnv(OmniHexapodEnv):
    def reset(self, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        terrain = int(self.np_random.integers(0, 3))
        self.model.opt.gravity[:] = (0.0, 0.0, -9.81)

        if terrain == 0:
            friction = 1.3
        elif terrain == 1:
            friction = 0.45
        else:
            friction = 1.3
            slope = math.radians(float(self.np_random.uniform(0.0, 25.0)))
            direction = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            gravity_magnitude = 9.81
            self.model.opt.gravity[:] = (
                gravity_magnitude * math.sin(slope) * math.cos(direction),
                gravity_magnitude * math.sin(slope) * math.sin(direction),
                -gravity_magnitude * math.cos(slope),
            )

        self.model.geom_friction[:, 0] = friction
        self.model.geom_friction[:, 1:] = 0.01
        return observation, info


def _make_training_env() -> OmniHexapodEnv:
    return _TerrainOmniHexapodEnv()


class _EntropyDecayCallback(BaseCallback):
    def __init__(self, total_steps: int, initial_coef: float):
        super().__init__()
        self.total_steps = total_steps
        self.initial_coef = initial_coef
        self.start_timesteps = 0

    def _on_training_start(self) -> None:
        self.start_timesteps = self.model.num_timesteps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        trained_steps = self.model.num_timesteps - self.start_timesteps
        remaining = max(0.0, 1.0 - trained_steps / self.total_steps)
        self.model.ent_coef = self.initial_coef * remaining


class _NormalizedEvaluationPolicy:
    def __init__(self, model: PPO, vec_normalize: VecNormalize):
        self.model = model
        self.vec_normalize = vec_normalize

    def predict(self, observation, deterministic=True):
        normalized = self.vec_normalize.normalize_obs(
            np.asarray(observation, dtype=np.float32)[None, ...]
        )
        prediction = self.model.predict(normalized, deterministic=deterministic)
        action = prediction[0] if isinstance(prediction, tuple) else prediction
        return np.asarray(action)[0], None


def _evaluation_policy(model: PPO, env) -> Any:
    if isinstance(env, VecNormalize):
        return _NormalizedEvaluationPolicy(model, env)
    return model


def _vecnormalize_path(model_path: Path) -> Path:
    return model_path.with_suffix(".vecnormalize.pkl")


def _find_vecnormalize_path(model_path: Path) -> Path | None:
    companion = _vecnormalize_path(model_path)
    if companion.is_file():
        return companion
    checkpoint = re.fullmatch(r"(.+)_([0-9]+)_steps", model_path.stem)
    if checkpoint is None:
        return None
    checkpoint_companion = model_path.with_name(
        f"{checkpoint.group(1)}_vecnormalize_{checkpoint.group(2)}_steps.pkl"
    )
    return checkpoint_companion if checkpoint_companion.is_file() else None


def _metrics_path(model_path: Path) -> Path:
    return model_path.with_suffix(".metrics.json")


def _best_model_path(model_path: Path) -> Path:
    return model_path.parent / "omni_best.zip"


def _build_callbacks(
    *,
    workers: int,
    checkpoint_every: int,
    model_path: Path,
    total_steps: int,
) -> CallbackList:
    checkpoint = CheckpointCallback(
        save_freq=max(1, math.ceil(checkpoint_every / workers)),
        save_path=str(model_path.parent / f"{model_path.stem}_checkpoints"),
        name_prefix=model_path.stem,
        save_vecnormalize=True,
    )
    return CallbackList([
        checkpoint,
        _EntropyDecayCallback(total_steps, INITIAL_ENTROPY_COEF),
    ])


def _summarize_evaluation(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        raise ValueError("Omni evaluation returned no trial results.")
    tracking_error = float(np.mean([
        np.mean([float(row[key]) for key in TRACKING_ERROR_KEYS])
        for row in results
    ]))
    max_mean_torque = max(float(row["mean_torque_pct"]) for row in results)
    return {
        "mean_abs_tracking_error": round(tracking_error, 6),
        "max_trial_mean_torque_pct": round(max_mean_torque, 2),
    }


def _promotion_result(
    candidate: dict[str, float],
    previous: dict[str, float] | None,
) -> tuple[bool, str]:
    if previous is None:
        return False, "No previous champion was evaluated."
    if candidate["mean_abs_tracking_error"] >= previous["mean_abs_tracking_error"]:
        return False, "Tracking error did not improve over the previous champion."
    if candidate["max_trial_mean_torque_pct"] > PROMOTION_TORQUE_LIMIT_PCT:
        return False, "Mean torque exceeded the 65% promotion limit."
    return True, "Tracking error improved and mean torque stayed within 65%."


def train(
    steps: int = DEFAULT_STEPS,
    workers: int | None = None,
    model_path: Path = DEFAULT_MODEL,
    *,
    resume: Path | None = None,
    device: str = "auto",
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
) -> Path:
    workers = _default_workers() if workers is None else workers
    if steps <= 0:
        raise ValueError("Training steps must be positive.")
    if workers <= 0:
        raise ValueError("Worker count must be positive.")
    if checkpoint_every <= 0:
        raise ValueError("Checkpoint interval must be positive.")
    selected_device = _select_device(device)
    if resume is not None and not resume.is_file():
        raise ValueError(f"Resume model file does not exist: {resume}")

    model_path = model_path.with_suffix(".zip")
    if resume is not None and resume.resolve() == model_path.resolve():
        raise ValueError("The output model must differ from the resume checkpoint.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    env = SubprocVecEnv(
        [_make_training_env for _ in range(workers)],
        start_method="spawn",
    )
    try:
        env.seed(20261128)
        vecnormalize_path = (
            _find_vecnormalize_path(resume) if resume is not None else None
        )
        if vecnormalize_path is not None:
            env = VecNormalize.load(str(vecnormalize_path), env)
            env.training = True

        if resume is None:
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                device=selected_device,
                seed=20261128,
                learning_rate=_linear_schedule(3e-4),
                n_steps=1024,
                batch_size=512,
                n_epochs=8,
                ent_coef=INITIAL_ENTROPY_COEF,
                policy_kwargs={"net_arch": [64, 64]},
            )
        else:
            model = PPO.load(
                str(resume),
                env=env,
                device=selected_device,
                custom_objects={
                    "learning_rate": _linear_schedule(3e-4),
                    "n_steps": 1024,
                    "batch_size": 512,
                    "n_epochs": 8,
                    "ent_coef": INITIAL_ENTROPY_COEF,
                },
            )

        previous_results = (
            run_omni_evaluation(_evaluation_policy(model, env))
            if resume is not None else None
        )
        callbacks = _build_callbacks(
            workers=workers,
            checkpoint_every=checkpoint_every,
            model_path=model_path,
            total_steps=steps,
        )
        model.learn(
            total_timesteps=steps,
            reset_num_timesteps=resume is None,
            callback=callbacks,
        )
        model.save(str(model_path.with_suffix("")))
        if isinstance(env, VecNormalize):
            env.save(str(_vecnormalize_path(model_path)))

        benchmark_results = run_omni_evaluation(_evaluation_policy(model, env))
        benchmark_summary = _summarize_evaluation(benchmark_results)
        previous_summary = (
            _summarize_evaluation(previous_results)
            if previous_results is not None else None
        )
        promoted, promotion_reason = _promotion_result(
            benchmark_summary, previous_summary
        )
        report = {
            "training": {
                "requested_steps": steps,
                "total_timesteps": int(model.num_timesteps),
                "workers": workers,
                "device": selected_device,
                "n_steps": 1024,
                "batch_size": 512,
                "n_epochs": 8,
                "learning_rate": "linear 3e-4 to 0",
                "entropy_coefficient": "linear 0.01 to 0",
                "terrain_curriculum": ["flat", "slippery", "slope_0_to_25_deg"],
            },
            "benchmark": {
                "summary": benchmark_summary,
                "trials": benchmark_results,
            },
            "previous_champion": (
                {
                    "path": str(resume),
                    "summary": previous_summary,
                }
                if resume is not None else None
            ),
            "promotion": {
                "promoted": promoted,
                "reason": promotion_reason,
                "best_model_path": (
                    str(_best_model_path(model_path)) if promoted else None
                ),
            },
        }
        metrics_path = _metrics_path(model_path)
        metrics_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        if promoted:
            best_model_path = _best_model_path(model_path)
            if best_model_path.resolve() != model_path.resolve():
                shutil.copy2(model_path, best_model_path)
                shutil.copy2(metrics_path, _metrics_path(best_model_path))
                if isinstance(env, VecNormalize):
                    shutil.copy2(
                        _vecnormalize_path(model_path),
                        _vecnormalize_path(best_model_path),
                    )
        return model_path
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--workers", type=int, default=_default_workers())
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--resume", type=Path, help="Existing PPO .zip checkpoint.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help="Save a checkpoint after this many environment timesteps.",
    )
    args = parser.parse_args(argv)
    try:
        model_path = train(
            args.steps,
            args.workers,
            args.model,
            resume=args.resume,
            device=args.device,
            checkpoint_every=args.checkpoint_every,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved omnidirectional model to {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
