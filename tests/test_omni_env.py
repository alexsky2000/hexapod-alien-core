import math
import unittest

import numpy as np

from hexapod_core.sim.env_omni_hexapod import (
    MAX_STEP_HEIGHT_SCALE,
    OmniHexapodEnv,
    compute_omni_cpg_base,
)
from hexapod_core.sim.env_hexapod import REAL_MG90S_TORQUE


class OmniHexapodEnvTests(unittest.TestCase):
    def test_observation_commands_and_exact_torque_cap(self):
        env = OmniHexapodEnv()
        try:
            observation, _ = env.reset(
                seed=10,
                options={
                    "cmd_vx": -0.2,
                    "cmd_vy": 0.1,
                    "cmd_wz": -0.4,
                    "step_height_scale": 1.8,
                },
            )
            self.assertEqual(observation.shape, (33,))
            np.testing.assert_allclose(observation[-4:], [-0.2, 0.1, -0.4, 1.8])
            self.assertEqual(env.action_space.shape, (18,))
            cap = REAL_MG90S_TORQUE * 0.845
            np.testing.assert_allclose(
                env.model.actuator_forcerange[env.leg_actuator_ids, 1], cap
            )
            next_observation, _, _, _, info = env.step(np.zeros(18, dtype=np.float32))
            self.assertEqual(next_observation.shape, (33,))
            self.assertEqual(info["cmd_vx"], -0.2)
        finally:
            env.close()

    def test_cpg_modulates_direction_and_scales_swing_lift(self):
        forward = compute_omni_cpg_base(0.4, 0.25, 0.0, 0.0, 1.0)
        lateral = compute_omni_cpg_base(0.4, 0.0, 0.25, 0.0, 1.0)
        turning = compute_omni_cpg_base(0.4, 0.0, 0.0, 0.85, 1.0)
        high_clearance = compute_omni_cpg_base(0.4, 0.25, 0.0, 0.0, 1.8)
        self.assertFalse(np.allclose(forward, lateral))
        self.assertFalse(np.allclose(forward, turning))
        np.testing.assert_allclose(
            high_clearance[1::3] - 0.15,
            1.8 * (forward[1::3] - 0.15),
            atol=1e-6,
        )
        self.assertEqual(MAX_STEP_HEIGHT_SCALE, 2.2)

    def test_episode_samples_all_commands_deterministically_and_is_not_shortened(self):
        first = OmniHexapodEnv(max_episode_steps=2)
        second = OmniHexapodEnv(max_episode_steps=2)
        try:
            observation_a, _ = first.reset(seed=71)
            observation_b, _ = second.reset(seed=71)
            np.testing.assert_array_equal(observation_a[-4:], observation_b[-4:])
            _, _, terminated, truncated, _ = first.step(np.zeros(18, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            _, _, _, truncated, _ = first.step(np.zeros(18, dtype=np.float32))
            self.assertTrue(truncated)
        finally:
            first.close()
            second.close()

    def test_rejects_out_of_range_commands(self):
        env = OmniHexapodEnv()
        try:
            with self.assertRaisesRegex(ValueError, "velocity bounds"):
                env.set_command(0.36, 0.0, 0.0)
            with self.assertRaisesRegex(ValueError, "Step height"):
                env.set_command(0.0, 0.0, 0.0, 2.3)
            with self.assertRaisesRegex(ValueError, "finite"):
                env.set_command(math.nan, 0.0, 0.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
