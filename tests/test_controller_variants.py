import numpy as np
import unittest
import math
import mujoco

from hexapod_core.sim.controller_variants import VARIANT_A, VARIANT_B
from hexapod_core.sim.env_hexapod import LEGS, HexapodResidualEnv, compute_cpg_base


class ControllerVariantTests(unittest.TestCase):
    def test_cpg_phase_offsets_preserve_action_shape_and_default_gait(self):
        baseline = compute_cpg_base(0.2)
        no_offsets = compute_cpg_base(0.2, phase_offsets_rad=(0.0,) * 6)
        staggered = compute_cpg_base(0.2, phase_offsets_rad=VARIANT_A.phase_offsets_rad)

        self.assertEqual(baseline.shape, (18,))
        np.testing.assert_array_equal(no_offsets, baseline)
        self.assertFalse(np.array_equal(staggered, baseline))
        self.assertEqual(len(VARIANT_B.phase_offsets_rad), 6)

    def test_cpg_rejects_invalid_phase_offsets(self):
        with self.assertRaisesRegex(ValueError, "Expected 6"):
            compute_cpg_base(0.2, phase_offsets_rad=(0.0, 0.1))
        with self.assertRaisesRegex(ValueError, "finite"):
            compute_cpg_base(0.2, phase_offsets_rad=(float("nan"),) * 6)

    def test_per_joint_residual_scale_limits_hip_steering(self):
        scales = (0.05, 0.19, 0.19) * 6
        self.assertEqual(VARIANT_B.residual_scale, scales)

        env = VARIANT_B.make_env()
        try:
            env.reset(seed=10)
            env.step(np.ones(18, dtype=np.float32))
            expected = compute_cpg_base(
                0.0,
                clock_hz=VARIANT_B.clock_hz,
                phase_offsets_rad=VARIANT_B.phase_offsets_rad,
            ) + 0.4 * np.asarray(scales, dtype=np.float32)
            np.testing.assert_allclose(env.data.ctrl[2:], expected)
        finally:
            env.close()

    def test_per_joint_residual_scale_requires_18_finite_values(self):
        with self.assertRaisesRegex(ValueError, "Expected 18"):
            HexapodResidualEnv(residual_scale=(0.1,) * 17)
        with self.assertRaisesRegex(ValueError, "finite"):
            HexapodResidualEnv(residual_scale=(float("nan"),) * 18)

    def test_yaw_kp_applies_opposite_hip_bias_by_side(self):
        yaw_kp = 0.1
        env = HexapodResidualEnv(yaw_kp=yaw_kp, residual_scale=0.0)
        try:
            env.reset(seed=10)
            yaw = 0.2
            env.data.qpos[env.root_qposadr + 3:env.root_qposadr + 7] = [
                math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)
            ]
            mujoco.mj_forward(env.model, env.data)
            expected = compute_cpg_base(0.0)[:]
            for index, (name, _, _, _) in enumerate(LEGS):
                expected[index * 3] += (-1.0 if "left" in name else 1.0) * (-yaw_kp * yaw)
            env.step(np.zeros(18, dtype=np.float32))
            np.testing.assert_allclose(env.data.ctrl[2:], expected)
        finally:
            env.close()

    def test_torque_limiter_caps_leg_actuator_force(self):
        env = HexapodResidualEnv(torque_limit_pct=VARIANT_A.torque_limit_pct)
        try:
            env.reset(seed=10)
            env.step(np.ones(18, dtype=np.float32))
            peak_force = float(np.max(np.abs(env.data.actuator_force[env.leg_actuator_ids])))
            self.assertLessEqual(
                peak_force,
                0.84 * 0.145 + 1e-6,
            )
        finally:
            env.close()

    def test_variants_keep_reference_policy_interface(self):
        for variant in (VARIANT_A, VARIANT_B):
            env = variant.make_env()
            try:
                observation, _ = env.reset(seed=10)
                self.assertEqual(observation.shape, (29,))
                env.step(np.zeros(18, dtype=np.float32))
                self.assertEqual(env.action_space.shape, (18,))
            finally:
                env.close()

    def test_observation_exposes_lateral_position_and_velocity(self):
        env = VARIANT_B.make_env()
        try:
            env.reset(seed=10)
            env.data.qpos[env.root_qposadr + 1] = 0.12
            env.data.qvel[env.root_qveladr + 1] = -0.34
            observation = env._get_obs()
            np.testing.assert_allclose(observation[-2:], [0.12, -0.34])
            self.assertEqual(observation.shape, (29,))
        finally:
            env.close()

    def test_variant_b_uses_stronger_stability_penalties_and_symmetric_phases(self):
        offsets = dict(zip(
            ("front_left", "mid_left", "rear_left", "front_right", "mid_right", "rear_right"),
            VARIANT_B.phase_offsets_rad,
        ))
        self.assertEqual(offsets["front_left"], offsets["front_right"])
        self.assertEqual(offsets["mid_left"], offsets["mid_right"])
        self.assertEqual(offsets["rear_left"], offsets["rear_right"])
        self.assertEqual(VARIANT_B.torque_limit_pct, 84.5)

        env_a = VARIANT_A.make_env()
        env_b = VARIANT_B.make_env()
        try:
            self.assertEqual(env_b.clock_hz, 2.1)
            self.assertEqual(env_b.torque_limit_pct, 84.5)
            self.assertEqual(env_a.forward_reward_weight, 4.5)
            self.assertEqual(env_b.forward_reward_weight, 6.0)
            self.assertEqual((env_a.y_pen, env_a.yaw_pen), (1.5, 2.5))
            self.assertEqual((env_b.y_pen, env_b.yaw_pen), (4.0, 6.0))
            self.assertEqual(
                (env_a.lateral_velocity_penalty, env_a.yaw_rate_penalty),
                (0.0, 0.0),
            )
            self.assertEqual(
                (env_b.lateral_velocity_penalty, env_b.yaw_rate_penalty),
                (1.0, 0.5),
            )
        finally:
            env_a.close()
            env_b.close()

    def test_stability_damping_penalizes_lateral_and_yaw_velocity(self):
        baseline = HexapodResidualEnv(y_pen=0.0, yaw_pen=0.0)
        damped = HexapodResidualEnv(
            y_pen=0.0,
            yaw_pen=0.0,
            lateral_velocity_penalty=1.0,
            yaw_rate_penalty=0.5,
        )
        try:
            baseline.reset(seed=10)
            damped.reset(seed=10)
            for env in (baseline, damped):
                env.data.qvel[env.root_qveladr + 1] = 0.2
                env.data.qvel[env.root_qveladr + 5] = 0.3
            _, baseline_reward, _, _, _ = baseline.step(np.zeros(18, dtype=np.float32))
            _, damped_reward, _, _, _ = damped.step(np.zeros(18, dtype=np.float32))
            self.assertLess(damped_reward, baseline_reward)
        finally:
            baseline.close()
            damped.close()


if __name__ == "__main__":
    unittest.main()
