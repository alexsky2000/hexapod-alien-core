"""Homelab high-level vision planner converting ESP32-CAM detections into bounded gait commands."""
from __future__ import annotations


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def plan_homelab_command(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
    max_vx: float = 0.35,
    max_wz: float = 0.8,
) -> tuple[float, float, float, float]:
    """Compute bounded (vx, vy, wz, step_height_scale) velocity command from Homelab vision detections."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")
    if max_vx <= 0.0 or max_wz <= 0.0:
        raise ValueError("max_vx and max_wz must be positive")
    if not detections:
        return (0.0, 0.0, 0.0, 1.0)

    best_target: dict | None = None
    best_target_conf = -1.0
    nearest_obstacle_ratio = 0.0
    obstacle_bias = 0.0

    for det in detections:
        label = str(det.get("label", "")).lower()
        conf = float(det.get("confidence", 0.0))
        bbox = det.get("bbox", (0.0, 0.0, 0.0, 0.0))
        if conf < 0.35 or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        cx = 0.5 * (x1 + x2)
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(frame_width * frame_height)
        norm_x = (cx - 0.5 * frame_width) / (0.5 * frame_width)

        if label in ("obstacle", "hazard", "step"):
            if area_ratio > nearest_obstacle_ratio:
                nearest_obstacle_ratio = area_ratio
                obstacle_bias = -1.0 if norm_x >= 0.0 else 1.0
        elif label in ("target", "person", "beacon"):
            if conf > best_target_conf:
                best_target_conf = conf
                best_target = {"norm_x": norm_x, "area_ratio": area_ratio}

    if nearest_obstacle_ratio >= 0.28:
        return (0.0, 0.0, _clamp(obstacle_bias * 0.6 * max_wz, -max_wz, max_wz), 1.25)
    if best_target is None:
        return (0.0, 0.0, 0.0, 1.0)

    norm_x = _clamp(best_target["norm_x"], -1.0, 1.0)
    area_ratio = best_target["area_ratio"]
    wz = _clamp(-norm_x * 0.75 * max_wz + obstacle_bias * 0.25 * max_wz, -max_wz, max_wz)
    vy = _clamp(-norm_x * 0.12, -0.15, 0.15)
    if area_ratio >= 0.22:
        vx = 0.0
    else:
        distance_factor = _clamp((0.22 - area_ratio) / 0.22, 0.0, 1.0)
        alignment_factor = max(0.2, 1.0 - abs(norm_x))
        vx = _clamp(distance_factor * alignment_factor * max_vx, 0.0, max_vx)
    step_height_scale = 1.2 if nearest_obstacle_ratio >= 0.10 else 1.0
    return (round(vx, 6), round(vy, 6), round(wz, 6), round(step_height_scale, 6))
