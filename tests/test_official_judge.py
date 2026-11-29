import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hexapod_core.sim.env_hexapod import HexapodResidualEnv
from hexapod_core.sim.official_judge import (
    OFFICIAL_SCENARIOS,
    run_official_evaluation,
)


class ZeroPolicy:
    def predict(self, observation, deterministic=True):
        assert deterministic
        return np.zeros(18, dtype=np.float32), None


class OfficialJudgeTests(unittest.TestCase):
    def test_runs_ten_deterministic_scenarios_and_writes_csv(self):
        def make_env():
            env = HexapodResidualEnv()
            env.max_steps = 1
            return env

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            summary = run_official_evaluation(
                "test-session",
                "zero-policy",
                "trial",
                ZeroPolicy(),
                make_env,
                0.0,
                {},
                output_dir=output_dir,
            )

            self.assertEqual(len(OFFICIAL_SCENARIOS), 10)
            self.assertEqual(summary["Trial_ID"], "trial")
            with (output_dir / "zero-policy" / "eval_per_seed.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [int(row["Seed"]) for row in rows],
                [case[0] for case in OFFICIAL_SCENARIOS],
            )
            self.assertEqual(len(rows), 10)

    def test_rejects_empty_scenarios(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "At least one"):
                run_official_evaluation(
                    "test-session",
                    "zero-policy",
                    "trial",
                    ZeroPolicy(),
                    HexapodResidualEnv,
                    0.0,
                    {},
                    scenarios=(),
                    output_dir=temp_dir,
                )
