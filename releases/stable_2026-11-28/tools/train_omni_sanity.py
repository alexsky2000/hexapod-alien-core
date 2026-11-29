"""Train a short PPO policy on all five flat-ground omnidirectional modes."""

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hexapod_core.sim.env_omni_hexapod import OmniHexapodEnv


DEFAULT_MODEL = ROOT / "runs" / "omni_sanity" / "omni_sanity.zip"


def train(steps: int = 200_000, workers: int = 12, model_path: Path = DEFAULT_MODEL) -> Path:
    if steps <= 0:
        raise ValueError("Training steps must be positive.")
    if workers <= 0:
        raise ValueError("Worker count must be positive.")
    model_path = model_path.with_suffix(".zip")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    env = SubprocVecEnv(
        [OmniHexapodEnv for _ in range(workers)],
        start_method="spawn",
    )
    try:
        env.seed(20261128)
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device="cpu",
            seed=20261128,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=256,
            n_epochs=5,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(total_timesteps=steps)
        model.save(str(model_path.with_suffix("")))
        return model_path
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    try:
        model_path = train(args.steps, args.workers, args.model)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved omnidirectional sanity model to {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
