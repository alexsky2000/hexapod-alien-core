"""Deterministic ten-scenario evaluator and CSV logger for controller variants."""

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

from hexapod_core.sim.env_hexapod import LEGS, REAL_MG90S_TORQUE


OFFICIAL_SCENARIOS = (
    (10, 1.30, 0.000),
    (20, 0.85, 0.000),
    (30, 1.50, 0.000),
    (40, 1.15, -0.025),
    (50, 1.15, 0.035),
    (60, 0.90, 0.030),
    (70, 1.45, -0.020),
    (80, 1.00, 0.015),
    (90, 1.35, -0.015),
    (100, 0.80, 0.035),
)

SEED_COLUMNS = (
    "Session_ID", "Variante", "Mode", "Trial_ID", "Seed", "Friction",
    "Masse_g", "Distance_cm", "Derive_Finale_Y_cm", "Derive_Max_Y_cm",
    "Lacet_Final_deg", "Duree_s", "Raison_Arret", "MG90S_Moy_%",
    "MG90S_Pire_%", "Chassis_RollPitch_rad_s", "Train_Time_s",
)

SUMMARY_COLUMNS = (
    "Session_ID", "Variante", "Mode", "Trial_ID", "Admissible", "Score",
    "Chutes", "Dist_Moy_cm", "Dist_Std_cm", "Dist_Pire_cm",
    "Derive_Fin_Moy_cm", "Derive_Fin_Std_cm", "Derive_Fin_Pire_cm",
    "Derive_Max_Moy_cm", "Derive_Max_Std_cm", "Derive_Max_Pire_cm",
    "Lacet_Moy_deg", "Lacet_Std_deg", "Lacet_Pire_deg",
    "MG90S_Moy_%", "MG90S_Std_%", "MG90S_Pire_Absolu_%",
    "Chassis_Shake_Moy", "Chassis_Shake_Std", "Chassis_Shake_Pire",
    "Duree_Moy_s", "Train_Time_s", "Config_JSON",
)


def _append_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open("r", newline="", encoding="utf-8") as file:
            existing_columns = next(csv.reader(file), [])
        if existing_columns != list(columns):
            raise ValueError(f"CSV schema does not match existing header: {path}")

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def _yaw_from_qpos(qpos: np.ndarray, qposadr: int) -> float:
    w, x, y, z = qpos[qposadr + 3:qposadr + 7]
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def run_official_evaluation(
    session_id: str,
    variant_name: str,
    trial_id: str,
    policy_obj: Any,
    env_factory: Callable[[], Any],
    train_time_s: float,
    cfg_dict: dict[str, Any],
    *,
    mode: str = "OFFICIAL",
    scenarios: Sequence[tuple[int, float, float]] = OFFICIAL_SCENARIOS,
    min_distance_cm: float = 55.0,
    max_lateral_cm: float = 18.0,
    output_dir: str | Path = "runs",
) -> dict[str, Any]:
    """Evaluate one deterministic policy across fixed friction and mass cases.

    `policy_obj` must provide `predict(observation, deterministic=True)`.
    Environments expose `model`, `data`, `body_id`, `root_qposadr`,
    `root_qveladr`, and `max_steps`, and use the shared joint naming.
    """
    if not scenarios:
        raise ValueError("At least one evaluation scenario is required.")

    variant_dir = Path(output_dir) / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    seed_csv = variant_dir / "eval_per_seed.csv"
    summary_csv = variant_dir / "summary.csv"

    env = env_factory()
    model = env.model
    data = env.data
    body_id = int(env.body_id)
    qposadr = int(env.root_qposadr)
    qveladr = int(env.root_qveladr)
    base_mass = float(getattr(env, "base_mass", model.body_mass[body_id]))
    base_inertia = model.body_inertia[body_id].copy()
    max_steps = int(env.max_steps)
    if max_steps <= 0:
        raise ValueError("Environment max_steps must be positive.")

    leg_actuator_ids = np.asarray([
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{leg}_{joint}_srv",
        )
        for leg, _, _, _ in LEGS
        for joint in ("hip", "knee", "ankle")
    ], dtype=np.int32)
    if np.any(leg_actuator_ids < 0):
        raise ValueError("Environment is missing one or more named leg actuators.")

    seed_rows: list[dict[str, Any]] = []
    falls = 0
    try:
        for seed, friction, mass_delta in scenarios:
            if base_mass + mass_delta <= 0.0:
                raise ValueError("Scenario produces a non-positive chassis mass.")

            obs, _ = env.reset(seed=int(seed))
            saved_qpos = data.qpos.copy()
            saved_qvel = data.qvel.copy()
            model.geom_friction[:, 0] = float(friction)
            model.geom_friction[:, 1:] = 0.01
            scenario_mass = base_mass + float(mass_delta)
            model.body_mass[body_id] = scenario_mass
            model.body_inertia[body_id] = base_inertia * (scenario_mass / base_mass)
            mujoco.mj_setConst(model, data)
            data.qpos[:] = saved_qpos
            data.qvel[:] = saved_qvel
            mujoco.mj_forward(model, data)

            x_start = float(data.qpos[qposadr])
            y_start = float(data.qpos[qposadr + 1])
            yaw_start = _yaw_from_qpos(data.qpos, qposadr)
            time_start = float(data.time)
            max_y_drift = 0.0
            torques = []
            peak_torques = []
            shakes = []
            steps_done = 0
            stop_reason = "Horizon_Max"

            for step in range(max_steps):
                prediction = policy_obj.predict(obs, deterministic=True)
                action = prediction[0] if isinstance(prediction, tuple) else prediction
                obs, _, terminated, truncated, _ = env.step(action)
                steps_done = step + 1

                y_drift = abs(float(data.qpos[qposadr + 1]) - y_start) * 100.0
                max_y_drift = max(max_y_drift, y_drift)
                leg_forces = np.abs(data.actuator_force[leg_actuator_ids])
                torques.append(float(np.mean(leg_forces)) / REAL_MG90S_TORQUE * 100.0)
                peak_torques.append(float(np.max(leg_forces)) / REAL_MG90S_TORQUE * 100.0)
                shakes.append(float(np.sqrt(np.sum(np.square(data.qvel[qveladr + 3:qveladr + 5])))))

                if terminated:
                    falls += 1
                    stop_reason = "Terminated"
                    break
                if truncated:
                    stop_reason = "Horizon_Max" if steps_done >= max_steps else "Truncated_Early"
                    break

            if not torques:
                raise RuntimeError(f"Scenario {seed} completed no control steps.")

            yaw_final = _yaw_from_qpos(data.qpos, qposadr)
            yaw_delta = (yaw_final - yaw_start + math.pi) % (2.0 * math.pi) - math.pi
            seed_rows.append({
                "Session_ID": session_id,
                "Variante": variant_name,
                "Mode": mode,
                "Trial_ID": trial_id,
                "Seed": int(seed),
                "Friction": float(friction),
                "Masse_g": round(float(mujoco.mj_getTotalmass(model)) * 1000.0, 1),
                "Distance_cm": round((float(data.qpos[qposadr]) - x_start) * 100.0, 2),
                "Derive_Finale_Y_cm": round(
                    abs(float(data.qpos[qposadr + 1]) - y_start) * 100.0, 2
                ),
                "Derive_Max_Y_cm": round(max_y_drift, 2),
                "Lacet_Final_deg": round(math.degrees(yaw_delta), 2),
                "Duree_s": round(float(data.time) - time_start, 3),
                "Raison_Arret": stop_reason,
                "MG90S_Moy_%": round(float(np.mean(torques)), 1),
                "MG90S_Pire_%": round(float(np.max(peak_torques)), 1),
                "Chassis_RollPitch_rad_s": round(float(np.mean(shakes)), 4),
                "Train_Time_s": round(float(train_time_s), 1),
            })
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    _append_csv(seed_csv, SEED_COLUMNS, seed_rows)

    distances = np.asarray([row["Distance_cm"] for row in seed_rows], dtype=float)
    final_drifts = np.asarray([row["Derive_Finale_Y_cm"] for row in seed_rows], dtype=float)
    max_drifts = np.asarray([row["Derive_Max_Y_cm"] for row in seed_rows], dtype=float)
    yaws = np.abs(np.asarray([row["Lacet_Final_deg"] for row in seed_rows], dtype=float))
    mean_torques = np.asarray([row["MG90S_Moy_%"] for row in seed_rows], dtype=float)
    peak_torques = np.asarray([row["MG90S_Pire_%"] for row in seed_rows], dtype=float)
    shakes = np.asarray([row["Chassis_RollPitch_rad_s"] for row in seed_rows], dtype=float)
    durations = np.asarray([row["Duree_s"] for row in seed_rows], dtype=float)

    eligible = (
        falls == 0
        and bool(np.all(distances >= min_distance_cm))
        and bool(np.all(max_drifts <= max_lateral_cm))
    )
    score = -999.0
    if eligible:
        score = round(
            float(np.mean(distances))
            - 0.5 * float(np.std(distances))
            - 2.5 * float(np.max(max_drifts))
            - 0.25 * float(np.mean(mean_torques))
            - 15.0 * float(np.mean(shakes)),
            2,
        )

    summary = {
        "Session_ID": session_id,
        "Variante": variant_name,
        "Mode": mode,
        "Trial_ID": trial_id,
        "Admissible": int(eligible),
        "Score": score,
        "Chutes": falls,
        "Dist_Moy_cm": round(float(np.mean(distances)), 1),
        "Dist_Std_cm": round(float(np.std(distances)), 1),
        "Dist_Pire_cm": round(float(np.min(distances)), 1),
        "Derive_Fin_Moy_cm": round(float(np.mean(final_drifts)), 1),
        "Derive_Fin_Std_cm": round(float(np.std(final_drifts)), 1),
        "Derive_Fin_Pire_cm": round(float(np.max(final_drifts)), 1),
        "Derive_Max_Moy_cm": round(float(np.mean(max_drifts)), 1),
        "Derive_Max_Std_cm": round(float(np.std(max_drifts)), 1),
        "Derive_Max_Pire_cm": round(float(np.max(max_drifts)), 1),
        "Lacet_Moy_deg": round(float(np.mean(yaws)), 1),
        "Lacet_Std_deg": round(float(np.std(yaws)), 1),
        "Lacet_Pire_deg": round(float(np.max(yaws)), 1),
        "MG90S_Moy_%": round(float(np.mean(mean_torques)), 1),
        "MG90S_Std_%": round(float(np.std(mean_torques)), 1),
        "MG90S_Pire_Absolu_%": round(float(np.max(peak_torques)), 1),
        "Chassis_Shake_Moy": round(float(np.mean(shakes)), 4),
        "Chassis_Shake_Std": round(float(np.std(shakes)), 4),
        "Chassis_Shake_Pire": round(float(np.max(shakes)), 4),
        "Duree_Moy_s": round(float(np.mean(durations)), 3),
        "Train_Time_s": round(float(train_time_s), 1),
        "Config_JSON": json.dumps(cfg_dict, sort_keys=True),
    }

    _append_csv(summary_csv, SUMMARY_COLUMNS, [summary])
    print(
        f"[{variant_name} | {trial_id} | {mode}] "
        f"Score: {score:6.1f} | Chutes: {falls}/{len(seed_rows)} | "
        f"Distance: {np.mean(distances):.1f} +/- {np.std(distances):.1f} cm | "
        f"Pire derive: {np.max(max_drifts):.1f} cm | "
        f"Pire servo: {np.max(peak_torques):.0f}%"
    )
    return summary
