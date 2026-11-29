"""Launch an interactive passive MuJoCo view of the current Pico champion."""

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hexapod_core.policies.pico_champion import POLICY_METADATA, PicoChampionPolicy
from hexapod_core.sim.env_hexapod import HexapodResidualEnv
from hexapod_core.sim.env_omni_hexapod import OmniHexapodEnv


CONTROL_PERIOD_SECONDS = 0.02


def _make_environment(add_bumps: bool) -> HexapodResidualEnv:
    config = POLICY_METADATA["config"]
    residual_scale = float(config["residual_scale"])
    hip_scale_ratio = float(config["hip_scale_ratio"])
    per_joint_scale = (
        residual_scale * hip_scale_ratio,
        residual_scale,
        residual_scale,
    ) * 6
    return HexapodResidualEnv(
        clock_hz=float(config["clock_hz"]),
        residual_scale=per_joint_scale,
        y_pen=float(config["y_pen"]),
        yaw_pen=float(config["yaw_pen"]),
        smooth_pen=float(config["smooth_pen"]),
        yaw_kp=float(config["yaw_kp"]),
        add_bumps=add_bumps,
    )


def _watch(
    seconds: float,
    add_bumps: bool,
    seed: int,
    *,
    omni: bool = False,
    model_path: Path | None = None,
) -> None:
    environment = OmniHexapodEnv() if omni else _make_environment(add_bumps)
    if omni:
        if model_path is None or not model_path.is_file():
            environment.close()
            raise FileNotFoundError(
                "Omni viewer needs a trained model; pass --model or run "
                "tools/train_omni_sanity.py first."
            )
        from stable_baselines3 import PPO

        policy = PPO.load(str(model_path), device="cpu")
    else:
        policy = PicoChampionPolicy()
    observation, _ = environment.reset(seed=seed)
    try:
        with mujoco.viewer.launch_passive(environment.model, environment.data) as viewer:
            terrain = "with micro-bumps" if add_bumps else "flat"
            label = "omnidirectional policy" if omni else "Pico champion"
            print(f"Watching {label} on {terrain} terrain for {seconds:g} seconds.")
            deadline = time.perf_counter() + seconds
            next_step = time.perf_counter()
            while viewer.is_running() and time.perf_counter() < deadline:
                if omni:
                    prediction = policy.predict(observation, deterministic=True)
                    action = prediction[0] if isinstance(prediction, tuple) else prediction
                else:
                    action = policy.predict_residual(observation)
                observation, _, terminated, truncated, _ = environment.step(action)
                viewer.sync()
                if terminated or truncated:
                    observation, _ = environment.reset()
                next_step += CONTROL_PERIOD_SECONDS
                sleep_seconds = next_step - time.perf_counter()
                if sleep_seconds > 0.0:
                    time.sleep(sleep_seconds)
    finally:
        environment.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bumps", action="store_true", help="Add micro-bumps to the course.")
    parser.add_argument("--omni", action="store_true", help="Watch a trained omni policy.")
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "runs" / "omni_sanity" / "omni_sanity.zip",
        help="PPO model path for --omni.",
    )
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds <= 0.0:
        parser.error("--seconds must be a positive finite number.")
    if args.omni and args.bumps:
        parser.error("--omni is flat-ground only; omit --bumps.")
    _watch(
        args.seconds,
        args.bumps,
        args.seed,
        omni=args.omni,
        model_path=args.model if args.omni else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
