import csv
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import optuna

from tools import night_arena
from tools.arena_failsafe import MIN_FREE_BYTES, StopState, stop_reason
from tools.night_arena import (
    _curriculum_steps,
    _stop_after_current_trial,
    _variant_for_params,
)


class NightArenaTests(unittest.TestCase):
    def test_trial_hip_ratio_scales_only_hip_residuals(self):
        params = {
            "clock_hz": 1.8,
            "residual_scale": 0.15,
            "hip_scale_ratio": 0.4,
            "yaw_kp": 0.08,
            "y_pen": 3.0,
            "yaw_pen": 4.0,
            "smooth_pen": 0.25,
            "lr": 3e-4,
        }
        variant = _variant_for_params(params)

        self.assertEqual(variant.residual_scale, (0.06, 0.15, 0.15) * 6)
        self.assertEqual(variant.clock_hz, 1.8)
        self.assertEqual(variant.torque_limit_pct, 84.5)
        self.assertEqual(variant.yaw_kp, 0.08)
        self.assertEqual(variant.smooth_pen, 0.25)
        self.assertFalse(variant.add_bumps)

    def test_curriculum_uses_explicit_two_thirds_flat_split(self):
        self.assertEqual(_curriculum_steps(600_000), (400_000, 200_000))
        self.assertEqual(_curriculum_steps(50_000), (33_333, 16_667))

    def test_trial_variant_can_enable_bumps_for_fine_tuning(self):
        params = {
            "clock_hz": 1.8,
            "residual_scale": 0.15,
            "hip_scale_ratio": 0.4,
            "yaw_kp": 0.08,
            "y_pen": 3.0,
            "yaw_pen": 4.0,
            "smooth_pen": 0.25,
            "lr": 3e-4,
        }

        self.assertTrue(_variant_for_params(params, add_bumps=True).add_bumps)

    def test_pruning_keeps_only_ten_highest_scoring_admissible_models(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_dir = root / "runs" / "night_champion" / "models"
            telemetry_path = root / "runs" / "night_champion" / "night_telemetry.csv"
            model_dir.mkdir(parents=True)
            rows = []
            for score in range(12):
                model_path = model_dir / f"trial_{score:02d}.zip"
                model_path.write_bytes(b"model")
                rows.append({
                    "Admissible": "1",
                    "Score": str(score),
                    "Model_Path": model_path.relative_to(root).as_posix(),
                })
            rejected_path = model_dir / "inadmissible.zip"
            rejected_path.write_bytes(b"model")
            rows.append({
                "Admissible": "0",
                "Score": "999",
                "Model_Path": rejected_path.relative_to(root).as_posix(),
            })
            with telemetry_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=("Admissible", "Score", "Model_Path"))
                writer.writeheader()
                writer.writerows(rows)

            with (
                patch.object(night_arena, "ROOT", root),
                patch.object(night_arena, "MODEL_DIR", model_dir),
                patch.object(night_arena, "TELEMETRY_PATH", telemetry_path),
            ):
                night_arena._prune_models()

            self.assertEqual(
                {path.name for path in model_dir.glob("*.zip")},
                {f"trial_{score:02d}.zip" for score in range(2, 12)},
            )

    def test_stop_flag_requests_exit_after_current_trial(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            state = StopState(root)
            self.assertIsNone(state.poll(force=True))
            (root / "STOP_ARENA").touch()
            self.assertEqual(state.poll(force=True), "STOP_ARENA flag present")

    def test_low_disk_space_requests_safe_stop_at_five_gigabytes(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self.assertIsNone(stop_reason(root, free_bytes=MIN_FREE_BYTES))
            self.assertIn("below 5 GB", stop_reason(root, free_bytes=MIN_FREE_BYTES - 1))

    def test_stop_callback_finishes_current_trial_then_stops(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "STOP_ARENA").touch()
            state = StopState(root)
            study = optuna.create_study(direction="maximize")

            def objective(trial):
                trial.set_user_attr("stop_reason", state.poll(force=True))
                return float(trial.number)

            with patch.object(night_arena, "STATUS_PATH", root / "status.json"):
                study.optimize(
                    objective,
                    n_trials=3,
                    callbacks=[partial(_stop_after_current_trial, stop_state=state)],
                )

            self.assertEqual(len(study.trials), 1)
            self.assertEqual(study.trials[0].state, optuna.trial.TrialState.COMPLETE)
            self.assertEqual(study.user_attrs["stop_reason"], "STOP_ARENA flag present")


if __name__ == "__main__":
    unittest.main()
