import unittest

import numpy as np

from hexapod_core.sim.omni_judge import run_omni_evaluation


class ZeroPolicy:
    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise AssertionError("Judge should request deterministic predictions.")
        return np.zeros(18, dtype=np.float32), None


class RecordingPolicy(ZeroPolicy):
    def __init__(self):
        self.observations = []

    def predict(self, observation, deterministic=True):
        self.observations.append(np.asarray(observation).copy())
        return super().predict(observation, deterministic)


class OmniJudgeTests(unittest.TestCase):
    def test_runs_five_reproducible_modes_and_checks_both_turn_directions(self):
        first = run_omni_evaluation(ZeroPolicy(), steps_per_trial=4, seed=10)
        second = run_omni_evaluation(ZeroPolicy(), steps_per_trial=4, seed=10)
        self.assertEqual([row["trial"] for row in first], [
            "forward_sprint",
            "backward_walk",
            "lateral_crab",
            "in_place_yaw",
            "high_clearance_walk",
        ])
        self.assertEqual(first, second)
        self.assertEqual(first[2]["directions_tested"], 2)
        self.assertEqual(first[3]["directions_tested"], 2)
        self.assertEqual(first[4]["steps"], 4)

    def test_direction_switch_is_visible_to_policy_on_first_switched_step(self):
        policy = RecordingPolicy()
        run_omni_evaluation(policy, steps_per_trial=4, seed=10)
        lateral_observations = policy.observations[8:12]
        yaw_observations = policy.observations[12:16]
        np.testing.assert_allclose(lateral_observations[0][-4:-1], [0.0, 0.22, 0.0])
        np.testing.assert_allclose(lateral_observations[2][-4:-1], [0.0, -0.22, 0.0])
        np.testing.assert_allclose(yaw_observations[0][-4:-1], [0.0, 0.0, 0.85])
        np.testing.assert_allclose(yaw_observations[2][-4:-1], [0.0, 0.0, -0.85])

    def test_rejects_less_than_two_steps_per_trial(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            run_omni_evaluation(ZeroPolicy(), steps_per_trial=1)


if __name__ == "__main__":
    unittest.main()
