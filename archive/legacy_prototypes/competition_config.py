"""Shared configuration contract for algo_ami_g.py and algo_ami_c.py."""

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT_DIR / "runs"

VARIANT_SCRIPTS = {
    "ami_g": "algo_ami_g.py",  # Friend's trainer
    "ami_c": "algo_ami_c.py",  # Assistant's trainer
}

MODE_SETTINGS = {
    "smoke": {
        "mode": "SMOKE",
        "n_trials": 2,
        "total_timesteps": 30_000,
    },
    "full": {
        "mode": "OFFICIAL",
        "n_trials": 12,
        "total_timesteps": 600_000,
    },
}

NUM_ENVS = 12
N_STEPS = 1024
BATCH_SIZE = 384
TRAIN_SEED = 100
OPTUNA_SEED = 2026
MIN_DISTANCE_CM = 55.0
MAX_LATERAL_CM = 18.0


@dataclass(frozen=True)
class RunConfig:
    variant_name: str
    session_id: str
    mode: str
    smoke_test: bool
    n_trials: int
    total_timesteps: int
    num_envs: int
    n_steps: int
    batch_size: int
    train_seed: int
    optuna_seed: int
    min_distance_cm: float
    max_lateral_cm: float
    output_dir: Path
    models_dir: Path


def load_run_config():
    """Read the launcher's environment; trainers must use this instead of literals."""
    variant_name = os.environ.get("HEXAPOD_VARIANT", "")
    if variant_name not in VARIANT_SCRIPTS:
        raise RuntimeError(
            "Run this trainer through run_competition.py so HEXAPOD_VARIANT is set."
        )

    mode_name = os.environ.get("HEXAPOD_MODE", "")
    if mode_name not in MODE_SETTINGS:
        raise RuntimeError("HEXAPOD_MODE must be 'smoke' or 'full'.")

    settings = MODE_SETTINGS[mode_name]
    session_id = os.environ.get("HEXAPOD_SESSION_ID", "")
    if not session_id:
        raise RuntimeError("HEXAPOD_SESSION_ID was not set by the launcher.")

    rollout_size = NUM_ENVS * N_STEPS
    if BATCH_SIZE > rollout_size or rollout_size % BATCH_SIZE:
        raise ValueError("BATCH_SIZE must divide NUM_ENVS * N_STEPS.")

    output_dir = RUNS_DIR / variant_name
    return RunConfig(
        variant_name=variant_name,
        session_id=session_id,
        mode=settings["mode"],
        smoke_test=mode_name == "smoke",
        n_trials=settings["n_trials"],
        total_timesteps=settings["total_timesteps"],
        num_envs=NUM_ENVS,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        train_seed=TRAIN_SEED,
        optuna_seed=OPTUNA_SEED,
        min_distance_cm=MIN_DISTANCE_CM,
        max_lateral_cm=MAX_LATERAL_CM,
        output_dir=output_dir,
        models_dir=output_dir / "models",
    )
