"""Run the two hexapod variants sequentially with the shared config contract."""

import argparse
import os
import subprocess
import sys
import time
import uuid

from competition_config import (
    MODE_SETTINGS,
    ROOT_DIR,
    RUNS_DIR,
    VARIANT_SCRIPTS,
)


def main():
    parser = argparse.ArgumentParser(
        description="Sequential smoke or full run for ami_g and ami_c."
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_SETTINGS),
        default="smoke",
        help="Defaults to smoke; choose full explicitly for the 12-trial run.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANT_SCRIPTS),
        default=list(VARIANT_SCRIPTS),
        help="Variants to run, in order. Defaults to ami_g then ami_c.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned runs without starting training.",
    )
    args = parser.parse_args()

    session_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    settings = MODE_SETTINGS[args.mode]
    missing = []

    print(f"Session: {session_id}")
    print(f"Mode: {args.mode} ({settings['n_trials']} trials, "
          f"{settings['total_timesteps']:,} timesteps/trial)")

    for variant_name in args.variants:
        script_path = ROOT_DIR / VARIANT_SCRIPTS[variant_name]
        status = "ready" if script_path.is_file() else "MISSING"
        print(f"  {variant_name}: {script_path.name} [{status}]")
        if not script_path.is_file():
            missing.append(script_path.name)

    if args.dry_run:
        if missing:
            print("Dry run only: add the missing trainer files before launching.")
        return 0
    if missing:
        print("Cannot start; missing trainer file(s): " + ", ".join(missing),
              file=sys.stderr)
        return 2

    for variant_name in args.variants:
        script_path = ROOT_DIR / VARIANT_SCRIPTS[variant_name]
        output_dir = RUNS_DIR / variant_name
        (output_dir / "models").mkdir(parents=True, exist_ok=True)

        child_env = os.environ.copy()
        child_env.update({
            "HEXAPOD_VARIANT": variant_name,
            "HEXAPOD_SESSION_ID": session_id,
            "HEXAPOD_MODE": args.mode,
            "HEXAPOD_N_TRIALS": str(settings["n_trials"]),
            "HEXAPOD_TOTAL_TIMESTEPS": str(settings["total_timesteps"]),
            "HEXAPOD_OUTPUT_DIR": str(output_dir),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        })

        print(f"\nStarting {variant_name}: {script_path.name}")
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT_DIR),
            env=child_env,
            check=False,
        )
        if result.returncode:
            print(
                f"{variant_name} exited with code {result.returncode}; "
                "the next variant was not started.",
                file=sys.stderr,
            )
            return result.returncode

    print(f"\nAll selected variants completed. Session: {session_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
