import csv
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hexapod_core.policies.pico_champion import PicoChampionPolicy
from tools import watch_arena
from tools.watch_champion import _make_environment


def _load_firmware_module():
    spec = importlib.util.spec_from_file_location(
        "pico_hil_node_test",
        ROOT / "firmware" / "pico_hil_node.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Pico HIL firmware module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HilToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.firmware = _load_firmware_module()
        cls.policy = PicoChampionPolicy()

    def test_embedded_firmware_weights_match_champion_in_radians(self):
        source = random.Random(20261128)
        joint_scales = [0.072 if index % 3 == 0 else 0.18 for index in range(18)]
        for sample_index in range(12):
            phase = sample_index * 0.071
            observation = [
                1.0, 0.0, 0.0, 0.0,
                *(source.uniform(-0.15, 0.15) for _ in range(3)),
                *(source.uniform(-1.0, 1.0) for _ in range(18)),
                math.sin(phase), math.cos(phase),
                source.uniform(-0.05, 0.05), source.uniform(-0.2, 0.2),
            ]
            expected = self.policy.predict_residual(observation)
            actual = self.firmware.predict_residual(observation)
            max_error_rad = max(
                abs(left - right) * scale
                for left, right, scale in zip(actual, expected, joint_scales)
            )
            self.assertLess(max_error_rad, 1e-4)

    def test_firmware_rejects_malformed_and_non_finite_observations(self):
        self.assertIsNone(self.firmware._parse_observation("OBS,1,2"))
        self.assertIsNone(self.firmware._parse_observation(
            "OBS," + ",".join(["0"] * 28 + ["nan"])
        ))

    def test_dashboard_summarizes_progress_load_and_failures(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runs_dir = root / "runs"
            night_dir = runs_dir / "night_champion"
            night_dir.mkdir(parents=True)
            status_path = night_dir / "arena_status.json"
            status_path.write_text(json.dumps({
                "run": "night_arena",
                "state": "training",
                "trial": 2,
                "trial_target": 5,
                "stage": "flat",
                "stage_steps": 4,
                "stage_target": 10,
            }), encoding="utf-8")
            telemetry_path = night_dir / "night_telemetry.csv"
            fieldnames = (
                "State", "Score", "Admissible", "Chutes", "Dist_Pire_cm",
                "Derive_Max_Pire_cm", "MG90S_Pire_Absolu_%",
            )
            with telemetry_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows([
                    {
                        "State": "COMPLETE", "Score": "80", "Admissible": "1",
                        "Chutes": "0", "Dist_Pire_cm": "70",
                        "Derive_Max_Pire_cm": "4", "MG90S_Pire_Absolu_%": "78",
                    },
                    {
                        "State": "COMPLETE", "Score": "10", "Admissible": "0",
                        "Chutes": "1", "Dist_Pire_cm": "40",
                        "Derive_Max_Pire_cm": "25", "MG90S_Pire_Absolu_%": "90",
                    },
                ])
            with (
                patch.object(watch_arena, "RUNS_DIR", runs_dir),
                patch.object(watch_arena, "DASHBOARD_PATH", runs_dir / "dashboard.html"),
            ):
                snapshot = watch_arena._snapshot()
                terminal, document = watch_arena._render(snapshot, 15)
                watch_arena._write_dashboard(document)

            self.assertEqual(snapshot["completed"], 2)
            self.assertEqual(snapshot["failures"], {
                "fall": 1,
                "lateral drift": 1,
                "minimum distance": 1,
            })
            self.assertEqual(snapshot["best"]["Score"], "80")
            self.assertIn("trial 2/5", terminal)
            self.assertIn("MG90S", document)
            self.assertTrue((runs_dir / "dashboard.html").exists())

    def test_champion_viewer_uses_policy_config_and_optional_bumps(self):
        flat = _make_environment(add_bumps=False)
        bumpy = _make_environment(add_bumps=True)
        try:
            self.assertEqual(flat.clock_hz, 2.1)
            self.assertEqual(flat.residual_scale, (0.072, 0.18, 0.18) * 6)
            self.assertEqual(bumpy.model.ngeom - flat.model.ngeom, 14)
        finally:
            flat.close()
            bumpy.close()


if __name__ == "__main__":
    unittest.main()
