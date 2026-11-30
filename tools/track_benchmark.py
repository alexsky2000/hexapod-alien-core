"""Closed-loop MuJoCo sim-to-real circuit benchmark with strict sequential checkpoints, track boundaries, and watchdog."""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hexapod_core.comms.bridge_protocol import apply_watchdog_failsafe, encode_packet
from hexapod_core.homelab.vision_planner import plan_homelab_command
from hexapod_core.sim.env_omni_hexapod import OmniHexapodEnv


def point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab_len_sq))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def project_world_to_camera(
    robot_xy: tuple[float, float],
    robot_yaw: float,
    world_points: list[dict[str, Any]],
    *,
    frame_width: int = 640,
    frame_height: int = 480,
    fov_deg: float = 70.0,
    max_range_m: float = 3.0,
) -> list[dict[str, Any]]:
    rx, ry = robot_xy
    half_fov = math.radians(fov_deg * 0.5)
    detections: list[dict[str, Any]] = []
    for item in world_points:
        dx = float(item["x"]) - rx
        dy = float(item["y"]) - ry
        dist = math.hypot(dx, dy)
        if dist < 0.05 or dist > max_range_m:
            continue
        rel_angle = (math.atan2(dy, dx) - robot_yaw + math.pi) % (2.0 * math.pi) - math.pi
        if abs(rel_angle) > half_fov:
            continue
        cx = (0.5 + 0.5 * (-rel_angle / half_fov)) * frame_width
        cy = 0.55 * frame_height
        size_scale = max(0.06, min(0.65, 0.35 / max(0.25, dist)))
        half_w = 0.5 * size_scale * frame_width
        half_h = 0.5 * size_scale * frame_height
        detections.append({
            "label": str(item["label"]),
            "confidence": float(item.get("confidence", 0.90)),
            "bbox": (max(0.0, cx - half_w), max(0.0, cy - half_h), min(float(frame_width), cx + half_w), min(float(frame_height), cy + half_h)),
        })
    return detections


def _quat_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _load_policy(model_path: str | None):
    if not model_path:
        return None, None
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    ckpt = Path(model_path)
    policy = PPO.load(str(ckpt), device="cpu")
    vec_path = ckpt.with_suffix(".vecnormalize.pkl")
    vec_norm = None
    if vec_path.is_file():
        dummy = DummyVecEnv([OmniHexapodEnv])
        vec_norm = VecNormalize.load(str(vec_path), dummy)
        vec_norm.training = False
    return policy, vec_norm


def run_circuit_benchmark(
    model_path: str | None = None,
    *,
    steps: int = 300,
    seed: int = 20261128,
    packet_drop_rate: float = 0.05,
    latency_steps: int = 3,
    camera_fov_deg: float = 70.0,
    track_half_width: float = 0.45,
) -> dict[str, Any]:
    waypoints = [(0.55, 0.0), (1.10, 0.40), (1.65, -0.30), (2.20, 0.0)]
    obstacles = [
        {"x": 0.85, "y": 0.14, "label": "obstacle", "confidence": 0.91},
        {"x": 1.42, "y": -0.05, "label": "obstacle", "confidence": 0.89},
    ]

    policy, vec_norm = _load_policy(model_path)
    env = OmniHexapodEnv(max_episode_steps=max(750, steps + 10))
    try:
        obs, _ = env.reset(seed=seed)
        adr = env.root_qposadr
        start_xy = (float(env.data.qpos[adr]), float(env.data.qpos[adr + 1]))
        active_idx = 0
        off_track_steps = 0
        obstacle_collisions = 0
        watchdog_triggers = 0
        out_of_fov_steps = 0
        disqualified = False
        disqualification_reason = ""
        last_seen_wz_sign = 1.0
        lost_target_steps = 0
        torques: list[float] = []
        watchdog_state: dict[str, Any] = {"last_heartbeat_ms": 0, "command": (0.0, 0.0, 0.0, 1.0), "ramp_alpha": 0.0}
        latency_queue: deque[tuple[int, bytes]] = deque()
        seq = 0

        for step in range(steps):
            now_ms = step * 20
            rx, ry = float(env.data.qpos[adr]), float(env.data.qpos[adr + 1])
            ryaw = _quat_to_yaw(env.data.qpos[adr + 3:adr + 7])

            if active_idx == 1:
                slope = math.radians(12.0)
                env.model.opt.gravity[:] = (9.81 * math.sin(slope), 0.0, -9.81 * math.cos(slope))
                env.model.geom_friction[:, 0] = 1.3
            elif active_idx >= 2:
                env.model.opt.gravity[:] = (0.0, 0.0, -9.81)
                env.model.geom_friction[:, 0] = 0.50
            else:
                env.model.opt.gravity[:] = (0.0, 0.0, -9.81)
                env.model.geom_friction[:, 0] = 1.3

            prev_wp = start_xy if active_idx == 0 else waypoints[active_idx - 1]
            curr_wp = waypoints[active_idx]
            corridor_dist = point_to_segment_distance(rx, ry, prev_wp[0], prev_wp[1], curr_wp[0], curr_wp[1])
            if corridor_dist > track_half_width:
                off_track_steps += 1
            if corridor_dist > track_half_width * 1.35:
                disqualified = True
                disqualification_reason = "off_track_shortcut"
                break

            if math.hypot(curr_wp[0] - rx, curr_wp[1] - ry) <= 0.25:
                active_idx += 1
                lost_target_steps = 0
                if active_idx >= len(waypoints):
                    break
                curr_wp = waypoints[active_idx]

            world_points = [{"x": curr_wp[0], "y": curr_wp[1], "label": "target", "confidence": 0.95, "width_scale": 0.28, "height_scale": 0.28}] + obstacles
            detections = project_world_to_camera((rx, ry), ryaw, world_points, fov_deg=camera_fov_deg)
            if any(d["label"] == "target" for d in detections):
                lost_target_steps = 0
                vx, vy, wz, step_scale = plan_homelab_command(detections, 640, 480)
                if abs(wz) > 1e-3:
                    last_seen_wz_sign = 1.0 if wz > 0.0 else -1.0
            else:
                out_of_fov_steps += 1
                lost_target_steps += 1
                vx, vy, wz, step_scale = (0.0, 0.0, 0.45 * last_seen_wz_sign, 1.0) if lost_target_steps <= 75 else (0.0, 0.0, 0.0, 1.0)

            packet = encode_packet(1, seq & 0xFFFF, struct.pack(">4f", vx, vy, wz, step_scale))
            seq += 1
            if float(env.np_random.random()) >= packet_drop_rate:
                latency_queue.append((step + max(0, latency_steps), packet))

            while latency_queue and latency_queue[0][0] <= step:
                _, arrived_pkt = latency_queue.popleft()
                watchdog_state["last_heartbeat_ms"] = now_ms
                watchdog_state["command"] = struct.unpack(">4f", arrived_pkt[8:24])

            safe_cmd = apply_watchdog_failsafe(watchdog_state, now_ms, heartbeat_timeout_ms=200)
            if watchdog_state["ramp_alpha"] > 0.0:
                watchdog_triggers += 1

            for obs_item in obstacles:
                if math.hypot(float(obs_item["x"]) - rx, float(obs_item["y"]) - ry) < 0.14 and safe_cmd[3] < 1.15:
                    obstacle_collisions += 1

            env.set_command(*safe_cmd)
            obs = env._get_obs()
            if policy is None:
                action = np.zeros(18, dtype=np.float32)
            else:
                obs_in = vec_norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, ...]) if vec_norm is not None else obs
                pred = policy.predict(obs_in, deterministic=True)
                raw_act = pred[0] if isinstance(pred, tuple) else pred
                action = np.asarray(raw_act, dtype=np.float32).reshape(-1)

            obs, _, terminated, truncated, info = env.step(action)
            torques.append(float(info.get("mean_torque_pct", 0.0)))
            if terminated or truncated:
                break

        return {
            "completed_circuit": bool(active_idx >= len(waypoints) and not disqualified),
            "disqualified": bool(disqualified),
            "disqualification_reason": disqualification_reason,
            "waypoints_reached": int(active_idx),
            "total_waypoints": len(waypoints),
            "off_track_steps": int(off_track_steps),
            "obstacle_collisions": int(obstacle_collisions),
            "watchdog_triggers": int(watchdog_triggers),
            "out_of_fov_steps": int(out_of_fov_steps),
            "mean_torque_pct": round(float(np.mean(torques)) if torques else 0.0, 2),
            "peak_torque_pct": round(float(np.max(torques)) if torques else 0.0, 2),
            "final_xy": [round(float(env.data.qpos[adr]), 3), round(float(env.data.qpos[adr + 1]), 3)],
        }
    finally:
        if vec_norm is not None:
            vec_norm.close()
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default=None, help="Optional PPO .zip checkpoint path.")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--drop-rate", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(run_circuit_benchmark(args.model, steps=args.steps, seed=args.seed, packet_drop_rate=args.drop_rate), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
