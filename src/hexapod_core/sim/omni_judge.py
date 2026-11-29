"""Deterministic five-mode flat-ground evaluator for omni policies."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from hexapod_core.sim.env_omni_hexapod import OmniHexapodEnv


TRIALS = (
    ("forward_sprint", (0.28, 0.0, 0.0, 1.0), None),
    ("backward_walk", (-0.24, 0.0, 0.0, 1.0), None),
    ("lateral_crab", (0.0, 0.22, 0.0, 1.0), (0.0, -0.22, 0.0)),
    ("in_place_yaw", (0.0, 0.0, 0.85, 1.0), (0.0, 0.0, -0.85)),
    ("high_clearance_walk", (0.20, 0.0, 0.0, 1.8), None),
)


def run_omni_evaluation(
    policy: Any,
    *,
    steps_per_trial: int = 400,
    seed: int = 20261128,
    env_factory=OmniHexapodEnv,
) -> list[dict[str, Any]]:
    if steps_per_trial < 2:
        raise ValueError("Each trial needs at least two control steps.")
    results: list[dict[str, Any]] = []
    half_steps = steps_per_trial // 2
    for trial_index, (name, initial_command, reverse_command) in enumerate(TRIALS):
        env = env_factory()
        try:
            observation, _ = env.reset(
                seed=seed + trial_index,
                options=dict(zip(
                    ("cmd_vx", "cmd_vy", "cmd_wz", "step_height_scale"),
                    initial_command,
                )),
            )
            env.model.geom_friction[:, 0] = 1.3
            env.model.geom_friction[:, 1:] = 0.01
            errors: list[np.ndarray] = []
            torques: list[float] = []
            completed = 0
            terminated = False
            truncated = False
            for step in range(steps_per_trial):
                if reverse_command is not None and step == half_steps:
                    env.set_command(*reverse_command)
                    observation = env._get_obs()
                prediction = policy.predict(observation, deterministic=True)
                action = prediction[0] if isinstance(prediction, tuple) else prediction
                observation, _, terminated, truncated, info = env.step(action)
                errors.append(np.abs(np.asarray(info["tracking_error"], dtype=float)))
                torques.append(float(info["mean_torque_pct"]))
                completed = step + 1
                if terminated or truncated:
                    break

            mean_error = np.mean(np.asarray(errors), axis=0)
            results.append({
                "trial": name,
                "steps": completed,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "mean_abs_vx_error": round(float(mean_error[0]), 4),
                "mean_abs_vy_error": round(float(mean_error[1]), 4),
                "mean_abs_wz_error": round(float(mean_error[2]), 4),
                "mean_torque_pct": round(float(np.mean(torques)), 2),
                "directions_tested": (
                    2 if reverse_command is not None else 1
                ),
            })
        finally:
            env.close()
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Stable-Baselines3 PPO model path.")
    parser.add_argument("--steps", type=int, default=400, help="Steps per trial.")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args(argv)
    if args.steps < 2:
        parser.error("--steps must be at least 2.")
    if not args.model.is_file():
        parser.error(f"Model file does not exist: {args.model}")
    from stable_baselines3 import PPO

    policy = PPO.load(str(args.model), device="cpu")
    print(json.dumps(run_omni_evaluation(
        policy, steps_per_trial=args.steps, seed=args.seed
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
