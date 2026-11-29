"""Phase-staggered CPG and torque-limiting controller configurations."""

import math
from dataclasses import dataclass

from hexapod_core.sim.env_hexapod import HexapodResidualEnv, LEGS


@dataclass(frozen=True)
class ControllerVariant:
    name: str
    phase_stagger_rad: float
    torque_limit_pct: float
    forward_reward_weight: float = 4.5
    clock_hz: float = 1.8
    residual_scale: float | tuple[float, ...] = 0.14
    y_pen: float = 1.5
    yaw_pen: float = 2.5
    smooth_pen: float = 0.20
    lateral_velocity_penalty: float = 0.0
    yaw_rate_penalty: float = 0.0
    yaw_kp: float = 0.0
    add_bumps: bool = False

    @property
    def phase_offsets_rad(self) -> tuple[float, ...]:
        stagger = self.phase_stagger_rad
        by_name = {
            "front_left": -stagger,
            "mid_left": 0.0,
            "rear_left": stagger,
            "front_right": -stagger,
            "mid_right": 0.0,
            "rear_right": stagger,
        }
        return tuple(by_name[name] for name, _, _, _ in LEGS)

    def make_env(self) -> HexapodResidualEnv:
        return HexapodResidualEnv(
            clock_hz=self.clock_hz,
            residual_scale=self.residual_scale,
            phase_offsets_rad=self.phase_offsets_rad,
            torque_limit_pct=self.torque_limit_pct,
            forward_reward_weight=self.forward_reward_weight,
            y_pen=self.y_pen,
            yaw_pen=self.yaw_pen,
            smooth_pen=self.smooth_pen,
            lateral_velocity_penalty=self.lateral_velocity_penalty,
            yaw_rate_penalty=self.yaw_rate_penalty,
            yaw_kp=self.yaw_kp,
            add_bumps=self.add_bumps,
        )


VARIANT_A = ControllerVariant(
    name="variant_a",
    phase_stagger_rad=math.radians(2.0),
    torque_limit_pct=84.0,
)

VARIANT_B = ControllerVariant(
    name="variant_b",
    phase_stagger_rad=math.radians(12.0),
    torque_limit_pct=84.5,
    forward_reward_weight=6.0,
    clock_hz=2.1,
    residual_scale=(0.05, 0.19, 0.19) * 6,
    y_pen=4.0,
    yaw_pen=6.0,
    lateral_velocity_penalty=1.0,
    yaw_rate_penalty=0.5,
)
