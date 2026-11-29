"""Command-conditioned flat-ground environment for omnidirectional locomotion."""

import math
from collections.abc import Sequence

from gymnasium import spaces
import mujoco
import numpy as np

from hexapod_core.sim.env_hexapod import (
    HIP_REST,
    KNEE_REST,
    ANKLE_REST,
    LEGS,
    REAL_MG90S_TORQUE,
    SIDE_SIGN,
    TRIPOD_A,
    HexapodResidualEnv,
)


MAX_CMD_VX = 0.35
MAX_CMD_VY = 0.30
MAX_CMD_WZ = 1.20
MIN_STEP_HEIGHT_SCALE = 1.0
MAX_STEP_HEIGHT_SCALE = 2.2
PHASE_STAGGER_RAD = math.radians(12.0)
_PHASE_OFFSETS_BY_LEG = {
    "front_left": -PHASE_STAGGER_RAD,
    "mid_left": 0.0,
    "rear_left": PHASE_STAGGER_RAD,
    "front_right": -PHASE_STAGGER_RAD,
    "mid_right": 0.0,
    "rear_right": PHASE_STAGGER_RAD,
}
OMNI_PHASE_OFFSETS = tuple(
    _PHASE_OFFSETS_BY_LEG[name] for name, _, _, _ in LEGS
)
CONTROL_DT = 0.02


def _validate_command(
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
    step_height_scale: float,
) -> tuple[float, float, float, float]:
    values = tuple(float(value) for value in (cmd_vx, cmd_vy, cmd_wz, step_height_scale))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Omnidirectional commands must be finite.")
    vx, vy, wz, height_scale = values
    if abs(vx) > MAX_CMD_VX or abs(vy) > MAX_CMD_VY or abs(wz) > MAX_CMD_WZ:
        raise ValueError("Command exceeds the configured velocity bounds.")
    if not MIN_STEP_HEIGHT_SCALE <= height_scale <= MAX_STEP_HEIGHT_SCALE:
        raise ValueError(
            f"Step height scale must be between {MIN_STEP_HEIGHT_SCALE} and "
            f"{MAX_STEP_HEIGHT_SCALE}."
        )
    return values


def compute_omni_cpg_base(
    t_sec: float,
    cmd_vx: float,
    cmd_vy: float,
    cmd_wz: float,
    step_height_scale: float,
    clock_hz: float = 2.4,
    swing_amp: float = 0.30,
    lift_amp: float = 0.28,
    phase_offsets_rad: Sequence[float] = OMNI_PHASE_OFFSETS,
) -> np.ndarray:
    """Build a symmetric command-modulated gait in joint radians."""
    cmd_vx, cmd_vy, cmd_wz, step_height_scale = _validate_command(
        cmd_vx, cmd_vy, cmd_wz, step_height_scale
    )
    if not math.isfinite(t_sec) or not math.isfinite(clock_hz):
        raise ValueError("CPG time and frequency must be finite.")
    if len(phase_offsets_rad) != len(LEGS):
        raise ValueError(f"Expected {len(LEGS)} CPG phase offsets.")
    offsets = tuple(float(offset) for offset in phase_offsets_rad)
    if not all(math.isfinite(offset) for offset in offsets):
        raise ValueError("CPG phase offsets must be finite.")

    phase = t_sec * 2.0 * math.pi * clock_hz
    ramp = min(1.0, max(0.0, t_sec / 0.35))
    linear_speed = math.hypot(cmd_vx, cmd_vy)
    activity = max(min(1.0, linear_speed / 0.30), min(1.0, abs(cmd_wz) / 0.80))
    stride_gain = 0.25 + 0.75 * activity
    reverse_offset = math.pi if cmd_vx < 0.0 else 0.0
    reverse_gain = 1.25 if cmd_vx < 0.0 else 1.0

    vx_norm = cmd_vx / MAX_CMD_VX
    vy_norm = cmd_vy / MAX_CMD_VY
    wz_norm = cmd_wz / MAX_CMD_WZ

    angles: list[float] = []
    for index, (name, _, hy, yaw_deg) in enumerate(LEGS):
        tripod_phase = phase if name in TRIPOD_A else phase + math.pi
        leg_phase = tripod_phase + offsets[index] + reverse_offset
        factor = 0.85 if "mid" not in name else 1.0

        # Signed amplitude: forward/reverse + differential left/right yaw
        side = SIDE_SIGN[name]
        yaw_sign = -math.copysign(1.0, hy)
        hip_drive = side * abs(vx_norm) * reverse_gain + yaw_sign * wz_norm * 1.45
        hip = HIP_REST + swing_amp * ramp * factor * stride_gain * hip_drive * math.sin(leg_phase)

        # Synchronized vertical lift + lateral crab extension
        lift = max(0.0, math.cos(leg_phase)) * lift_amp * ramp * step_height_scale
        lateral_pull = side * vy_norm * 0.22 * ramp * math.sin(leg_phase)
        knee = KNEE_REST - lift + lateral_pull
        ankle = ANKLE_REST + lift * 0.5 - lateral_pull * 0.6
        angles.extend([hip, knee, ankle])
    return np.asarray(angles, dtype=np.float32)

class OmniHexapodEnv(HexapodResidualEnv):
    """A 33-observation command-tracking variant; the 29D baseline stays separate."""

    def __init__(
        self,
        *,
        clock_hz: float = 2.1,
        residual_scale: float | Sequence[float] = 0.14,
        smooth_pen: float = 0.20,
        max_episode_steps: int = 750,
    ):
        if max_episode_steps <= 0:
            raise ValueError("Maximum episode steps must be positive.")
        super().__init__(
            clock_hz=clock_hz,
            residual_scale=residual_scale,
            forward_reward_weight=0.0,
            y_pen=0.0,
            yaw_pen=0.0,
            smooth_pen=smooth_pen,
            add_bumps=False,
            phase_offsets_rad=OMNI_PHASE_OFFSETS,
            torque_limit_pct=84.5,
        )
        self.max_steps = max_episode_steps
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(33,), dtype=np.float32
        )
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_wz = 0.0
        self.step_height_scale = MIN_STEP_HEIGHT_SCALE

    def _get_obs(self) -> np.ndarray:
        base_obs = super()._get_obs()
        command = np.asarray(
            [self.cmd_vx, self.cmd_vy, self.cmd_wz, self.step_height_scale],
            dtype=np.float32,
        )
        return np.concatenate([base_obs, command]).astype(np.float32)

    def set_command(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        step_height_scale: float | None = None,
    ) -> None:
        height_scale = (
            self.step_height_scale
            if step_height_scale is None else step_height_scale
        )
        (
            self.cmd_vx,
            self.cmd_vy,
            self.cmd_wz,
            self.step_height_scale,
        ) = _validate_command(cmd_vx, cmd_vy, cmd_wz, height_scale)

    def _sample_command(self) -> tuple[float, float, float, float]:
        mode = int(self.np_random.integers(0, 5))
        if mode == 0:
            return float(self.np_random.uniform(0.18, MAX_CMD_VX)), 0.0, 0.0, 1.0
        if mode == 1:
            return float(self.np_random.uniform(-MAX_CMD_VX, -0.18)), 0.0, 0.0, 1.0
        if mode == 2:
            direction = float(self.np_random.choice((-1.0, 1.0)))
            return 0.0, direction * float(self.np_random.uniform(0.14, MAX_CMD_VY)), 0.0, 1.0
        if mode == 3:
            direction = float(self.np_random.choice((-1.0, 1.0)))
            return 0.0, 0.0, direction * float(self.np_random.uniform(0.5, 1.0)), 1.0
        return float(self.np_random.uniform(0.16, 0.25)), 0.0, 0.0, float(
            self.np_random.uniform(1.5, MAX_STEP_HEIGHT_SCALE)
        )

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        if options is not None:
            unknown = set(options) - {
                "cmd_vx", "cmd_vy", "cmd_wz", "step_height_scale"
            }
            if unknown:
                raise ValueError(f"Unsupported reset options: {sorted(unknown)}")
            sampled = self._sample_command()
            command = (
                options.get("cmd_vx", sampled[0]),
                options.get("cmd_vy", sampled[1]),
                options.get("cmd_wz", sampled[2]),
                options.get("step_height_scale", sampled[3]),
            )
        else:
            command = self._sample_command()
        self.set_command(*command)
        return self._get_obs(), info

    def step(self, action):
        adr, vadr = self.root_qposadr, self.root_qveladr
        x0, y0 = (float(value) for value in self.data.qpos[adr:adr + 2])
        yaw0 = _yaw(self.data.qpos[adr + 3:adr + 7])
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        smooth_res = 0.40 * action + 0.60 * self.prev_action
        final_legs = compute_omni_cpg_base(
            float(self.data.time),
            self.cmd_vx,
            self.cmd_vy,
            self.cmd_wz,
            self.step_height_scale,
            clock_hz=self.clock_hz,
            phase_offsets_rad=self.phase_offsets_rad,
        ) + smooth_res * self._residual_scale
        self.data.ctrl[:] = np.concatenate([[0.0, 0.0], final_legs])

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        x1, y1, z1 = (float(value) for value in self.data.qpos[adr:adr + 3])
        yaw1 = _yaw(self.data.qpos[adr + 3:adr + 7])
        delta_yaw = (yaw1 - yaw0 + math.pi) % (2.0 * math.pi) - math.pi
        avg_yaw = yaw0 + 0.5 * delta_yaw
        dx, dy = x1 - x0, y1 - y0
        velocity = np.asarray([
            (dx * math.cos(avg_yaw) + dy * math.sin(avg_yaw)) / CONTROL_DT,
            (-dx * math.sin(avg_yaw) + dy * math.cos(avg_yaw)) / CONTROL_DT,
            delta_yaw / CONTROL_DT,
        ], dtype=np.float32)
        target = np.asarray(
            [self.cmd_vx, self.cmd_vy, self.cmd_wz], dtype=np.float32
        )
        tracking_error = velocity - target
        normalized_error = np.asarray([
            tracking_error[0] / MAX_CMD_VX,
            tracking_error[1] / MAX_CMD_VY,
            tracking_error[2] / MAX_CMD_WZ,
        ])
        tracking_loss = min(float(np.dot(normalized_error, normalized_error)), 12.0)
        tracking_reward = 3.0 - 0.5 * tracking_loss
        smooth_penalty = self.smooth_pen * float(
            np.mean(np.square(smooth_res - self.prev_action))
        )
        leg_forces = self.data.actuator_force[self.leg_actuator_ids]
        torque_penalty = 0.08 * float(
            np.mean(np.square(leg_forces / REAL_MG90S_TORQUE))
        )
        roll_pitch_rate = self.data.qvel[vadr + 3:vadr + 5]
        stability_penalty = 0.025 * float(np.sum(np.square(roll_pitch_rate)))
        reward = tracking_reward - smooth_penalty - torque_penalty - stability_penalty
        self.prev_action = smooth_res.copy()

        terminated = bool(z1 < 0.038 or z1 > 0.16)
        truncated = bool(self.step_count >= self.max_steps)
        info = {
            "cmd_vx": self.cmd_vx,
            "cmd_vy": self.cmd_vy,
            "cmd_wz": self.cmd_wz,
            "step_height_scale": self.step_height_scale,
            "vx": float(velocity[0]),
            "vy": float(velocity[1]),
            "wz": float(velocity[2]),
            "tracking_error": tracking_error.tolist(),
            "mean_torque_pct": float(
                np.mean(np.abs(leg_forces)) / REAL_MG90S_TORQUE * 100.0
            ),
        }
        return self._get_obs(), reward, terminated, truncated, info


def _yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = (float(value) for value in quaternion)
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
