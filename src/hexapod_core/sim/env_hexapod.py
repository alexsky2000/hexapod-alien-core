import math
from collections.abc import Sequence

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

LEGS = [
    ("front_left",   0.036,  0.025,   40.0),
    ("mid_left",     0.000,  0.032,   90.0),
    ("rear_left",   -0.036,  0.025,  140.0),
    ("front_right",  0.036, -0.025,  -40.0),
    ("mid_right",    0.000, -0.032,  -90.0),
    ("rear_right",  -0.036, -0.025, -140.0),
]

TRIPOD_A = {"front_left", "mid_right", "rear_left"}
SIDE_SIGN = {
    "front_left": -1.0, "mid_left": -1.0, "rear_left": -1.0,
    "front_right": 1.0, "mid_right": 1.0, "rear_right": 1.0,
}

REAL_MG90S_TORQUE = 0.145
REAL_SG90_TORQUE = 0.110
HIP_REST, KNEE_REST, ANKLE_REST = 0.0, 0.15, 1.25


def build_hexapod_xml(add_bumps: bool = False) -> str:
    legs_xml, actuators_xml = "", ""
    for name, hx, hy, yaw_deg in LEGS:
        legs_xml += f"""
          <body name="{name}_coxa" pos="{hx} {hy} 0" euler="0 0 {yaw_deg}">
            <joint name="{name}_hip" type="hinge" axis="0 0 1" range="-55 55" damping="0.06"/>
            <geom type="box" size="0.014 0.007 0.011" pos="0.014 0 0" mass="0.014" rgba="0.1 0.45 0.85 1" contype="0" conaffinity="0"/>
            <body name="{name}_femur" pos="0.028 0 0">
              <joint name="{name}_knee" type="hinge" axis="0 1 0" range="-95 95" damping="0.06"/>
              <geom type="box" size="0.024 0.006 0.009" pos="0.024 0 0" mass="0.014" rgba="0.18 0.18 0.22 1" contype="0" conaffinity="0"/>
              <body name="{name}_tibia" pos="0.048 0 0">
                <joint name="{name}_ankle" type="hinge" axis="0 1 0" range="-135 135" damping="0.06"/>
                <geom type="box" size="0.034 0.004 0.006" pos="0.034 0 0" mass="0.008" rgba="0.18 0.18 0.22 1" contype="0" conaffinity="0"/>
                <geom type="sphere" size="0.006" pos="0.068 0 0" mass="0.002" friction="1.3 0.01 0.01" rgba="0.9 0.2 0.2 1"/>
              </body>
            </body>
          </body>"""
        actuators_xml += f"""
          <position name="{name}_hip_srv"   joint="{name}_hip"   kp="2.2" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_knee_srv"  joint="{name}_knee"  kp="2.4" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_ankle_srv" joint="{name}_ankle" kp="2.4" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>"""

    bumps_xml = "".join(
        f'<geom type="cylinder" fromto="{i*0.25} -1.5 0.0025 {i*0.25} 1.5 0.0025" size="0.0035" rgba="0.8 0.4 0.1 1"/>\n'
        for i in range(1, 15)
    ) if add_bumps else ""

    return f"""<mujoco model="hexapod_residual_cpg">
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <worldbody>
        <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
        <geom name="floor" type="plane" size="15 15 0.1" friction="1.3 0.01 0.01"/>
        {bumps_xml}
        <body name="chassis" pos="0 0 0.075">
          <freejoint name="root"/>
          <geom type="box" size="0.056 0.039 0.0125" mass="0.223"/>
          <geom type="box" size="0.044 0.017 0.009" pos="-0.008 0 0.0215" mass="0.098" contype="0" conaffinity="0"/>
          <body name="cam_pan_link" pos="0.046 0 0.016">
            <joint name="cam_pan" type="hinge" axis="0 0 1" range="-75 75" damping="0.02"/>
            <geom type="box" size="0.008 0.008 0.005" mass="0.009" contype="0" conaffinity="0"/>
            <body name="cam_tilt_link" pos="0 0 0.009">
              <joint name="cam_tilt" type="hinge" axis="0 1 0" range="-45 45" damping="0.02"/>
              <geom type="box" size="0.010 0.014 0.011" mass="0.015" contype="0" conaffinity="0"/>
            </body>
          </body>
          {legs_xml}
        </body>
      </worldbody>
      <actuator>
        <position name="cam_pan_srv"  joint="cam_pan"  kp="1.5" kv="0.08" forcerange="-{REAL_SG90_TORQUE} {REAL_SG90_TORQUE}"/>
        <position name="cam_tilt_srv" joint="cam_tilt" kp="1.5" kv="0.08" forcerange="-{REAL_SG90_TORQUE} {REAL_SG90_TORQUE}"/>
        {actuators_xml}
      </actuator>
    </mujoco>"""


def compute_cpg_base(
    t_sec: float,
    clock_hz: float = 1.8,
    swing_amp: float = 0.26,
    lift_amp: float = 0.28,
    phase_offsets_rad: Sequence[float] | None = None,
) -> np.ndarray:
    if phase_offsets_rad is not None:
        if len(phase_offsets_rad) != len(LEGS):
            raise ValueError(f"Expected {len(LEGS)} CPG phase offsets.")
        if not all(math.isfinite(float(offset)) for offset in phase_offsets_rad):
            raise ValueError("CPG phase offsets must be finite.")

    omega = 2.0 * math.pi * clock_hz
    phase = t_sec * omega
    ramp = min(1.0, t_sec / 0.4)
    angles = []
    for index, (name, _, _, _) in enumerate(LEGS):
        offset = 0.0 if phase_offsets_rad is None else float(phase_offsets_rad[index])
        leg_phase = (phase if name in TRIPOD_A else phase + math.pi) + offset
        factor = 0.85 if "mid" not in name else 1.0
        hip = HIP_REST + SIDE_SIGN[name] * swing_amp * ramp * factor * math.sin(leg_phase)
        lift = max(0.0, math.cos(leg_phase)) * lift_amp * ramp
        angles.extend([hip, KNEE_REST - lift, ANKLE_REST + lift * 0.5])
    return np.array(angles, dtype=np.float32)


class HexapodResidualEnv(gym.Env):
    def __init__(
        self,
        clock_hz: float = 1.8,
        residual_scale: float | Sequence[float] = 0.14,
        forward_reward_weight: float = 4.5,
        y_pen: float = 1.5,
        yaw_pen: float = 2.5,
        smooth_pen: float = 0.20,
        add_bumps: bool = False,
        phase_offsets_rad: Sequence[float] | None = None,
        torque_limit_pct: float | None = None,
        lateral_velocity_penalty: float = 0.0,
        yaw_rate_penalty: float = 0.0,
        yaw_kp: float = 0.0,
    ):
        super().__init__()
        self.clock_hz = clock_hz
        if np.isscalar(residual_scale):
            scalar_scale = float(residual_scale)
            if not math.isfinite(scalar_scale):
                raise ValueError("Residual scale must be finite.")
            self.residual_scale = scalar_scale
            self._residual_scale = scalar_scale
        else:
            scales = tuple(float(scale) for scale in residual_scale)
            if len(scales) != 18:
                raise ValueError("Expected 18 per-joint residual scales.")
            if not all(math.isfinite(scale) for scale in scales):
                raise ValueError("Per-joint residual scales must be finite.")
            self.residual_scale = scales
            self._residual_scale = np.asarray(scales, dtype=np.float32)
        self.forward_reward_weight = forward_reward_weight
        self.y_pen = y_pen
        self.yaw_pen = yaw_pen
        self.lateral_velocity_penalty = lateral_velocity_penalty
        self.yaw_rate_penalty = yaw_rate_penalty
        if not math.isfinite(yaw_kp) or yaw_kp < 0.0:
            raise ValueError("Yaw proportional gain must be finite and non-negative.")
        self.yaw_kp = yaw_kp
        self.smooth_pen = smooth_pen
        if phase_offsets_rad is not None and len(phase_offsets_rad) != len(LEGS):
            raise ValueError(f"Expected {len(LEGS)} CPG phase offsets.")
        self.phase_offsets_rad = (
            None if phase_offsets_rad is None
            else tuple(float(offset) for offset in phase_offsets_rad)
        )
        if self.phase_offsets_rad is not None and not all(
            math.isfinite(offset) for offset in self.phase_offsets_rad
        ):
            raise ValueError("CPG phase offsets must be finite.")
        if torque_limit_pct is not None and (
            not math.isfinite(torque_limit_pct) or not 0.0 < torque_limit_pct <= 100.0
        ):
            raise ValueError("Torque limit must be greater than 0 and at most 100 percent.")
        self.torque_limit_pct = torque_limit_pct
        self.model = mujoco.MjModel.from_xml_string(build_hexapod_xml(add_bumps=add_bumps))
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(18,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self.root_qposadr = int(np.asarray(self.model.joint("root").qposadr).item())
        self.root_qveladr = int(np.asarray(self.model.joint("root").dofadr).item())
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.base_mass = float(self.model.body_mass[self.body_id])
        self.base_inertia = self.model.body_inertia[self.body_id].copy()
        self.leg_actuator_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{leg}_{j}_srv")
            for leg, _, _, _ in LEGS for j in ("hip", "knee", "ankle")
        ], dtype=np.int32)
        if self.torque_limit_pct is not None:
            torque_limit = REAL_MG90S_TORQUE * self.torque_limit_pct / 100.0
            self.model.actuator_forcerange[self.leg_actuator_ids, 0] = -torque_limit
            self.model.actuator_forcerange[self.leg_actuator_ids, 1] = torque_limit

        self.rest_pose = np.array([HIP_REST, KNEE_REST, ANKLE_REST] * 6, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 500
        self.prev_action = np.zeros(18, dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        q_start = self.root_qposadr + 3
        v_start = self.root_qveladr + 3
        quat = self.data.qpos[q_start:q_start + 4] + self.np_random.normal(0.0, 0.004, 4)
        quat = quat / (np.linalg.norm(quat) + 1e-8)
        ang_vel = (self.data.qvel[v_start:v_start + 3] + self.np_random.normal(0.0, 0.02, 3)) * 0.2
        phase = self.data.time * 2.0 * math.pi * self.clock_hz
        clock = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
        lateral_state = np.array([
            self.data.qpos[self.root_qposadr + 1],
            self.data.qvel[self.root_qveladr + 1],
        ], dtype=np.float32)
        return np.concatenate([quat, ang_vel, self.prev_action, clock, lateral_state]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction[:, 0] = self.np_random.uniform(0.80, 1.50)
        self.model.geom_friction[:, 1:] = 0.01
        mass = self.base_mass + float(self.np_random.uniform(-0.02, 0.03))
        self.model.body_mass[self.body_id] = mass
        self.model.body_inertia[self.body_id] = self.base_inertia * (mass / self.base_mass)
        mujoco.mj_setConst(self.model, self.data)

        adr = self.root_qposadr
        self.data.qpos[adr:adr + 3] = [0.0, 0.0, 0.075]
        self.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[adr + 7:adr + 9] = [0.0, 0.0]
        self.data.qpos[adr + 9:] = self.rest_pose
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action[:] = 0.0
        return self._get_obs(), {}

    def step(self, action):
        adr, vadr = self.root_qposadr, self.root_qveladr
        x0, y0, _ = self.data.qpos[adr:adr + 3]
        w0, rx0, ry0, rz0 = self.data.qpos[adr + 3:adr + 7]

        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        smooth_res = 0.40 * action + 0.60 * self.prev_action
        yaw = math.atan2(
            2.0 * (w0 * rz0 + rx0 * ry0),
            1.0 - 2.0 * (ry0 * ry0 + rz0 * rz0),
        )
        yaw_bias = -self.yaw_kp * yaw
        final_legs = compute_cpg_base(
            self.data.time,
            clock_hz=self.clock_hz,
            phase_offsets_rad=self.phase_offsets_rad,
        ) + smooth_res * self._residual_scale
        for index, (name, _, _, _) in enumerate(LEGS):
            final_legs[index * 3] += SIDE_SIGN[name] * yaw_bias

        pitch_est = 2.0 * (w0 * ry0 - rz0 * rx0)
        tilt_cmd = float(np.clip(-pitch_est * 1.2, -0.7, 0.7))
        self.data.ctrl[:] = np.concatenate([[0.0, tilt_cmd], final_legs])

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        x1, y1, z1 = self.data.qpos[adr:adr + 3]
        w1, rx1, ry1, rz1 = self.data.qpos[adr + 3:adr + 7]
        yaw = math.atan2(2.0 * (w1 * rz1 + rx1 * ry1), 1.0 - 2.0 * (ry1 * ry1 + rz1 * rz1))

        fwd_vel = ((float(x1) - float(x0)) * math.cos(yaw) + (float(y1) - float(y0)) * math.sin(yaw)) / 0.02
        straight_reward = self.yaw_pen * math.exp(-8.0 * yaw * yaw) - self.y_pen * abs(float(y1))
        stability_damping = (
            self.lateral_velocity_penalty * abs(float(self.data.qvel[vadr + 1]))
            + self.yaw_rate_penalty * abs(float(self.data.qvel[vadr + 5]))
        )
        smooth_penalty = self.smooth_pen * float(np.mean(np.square(smooth_res - self.prev_action)))
        shake_penalty = 0.08 * float(np.sum(np.square(self.data.qvel[vadr + 3:vadr + 5])))
        leg_forces = self.data.actuator_force[self.leg_actuator_ids]
        torque_penalty = 0.08 * float(np.mean(np.square(leg_forces / REAL_MG90S_TORQUE)))

        reward = (
            self.forward_reward_weight * fwd_vel + straight_reward + 0.30
            - stability_damping - smooth_penalty - shake_penalty - torque_penalty
        )
        self.prev_action = smooth_res.copy()

        terminated = bool(float(z1) < 0.038 or float(z1) > 0.16)
        truncated = bool(self.step_count >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}