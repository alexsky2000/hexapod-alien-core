import json
import time
from pathlib import Path
import mujoco
import numpy as np


def load_baseline(root: Path) -> dict:
    p = root / "data" / "baselines" / "official_record.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"score": 0.0}


def evaluate_policy(xml_path: str, policy_fn, steps: int = 500, control_decimation: int = 10) -> dict:
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    prev_ctrl = np.zeros(max(model.nu, 1), dtype=np.float64)
    jitter_events = 0
    ctrl_dt = model.opt.timestep * control_decimation
    action = np.zeros(18, dtype=np.float64)

    t0 = time.perf_counter()
    for step in range(steps):
        if step % control_decimation == 0:
            obs = np.zeros(29, dtype=np.float64)
            raw = np.concatenate([data.qpos, data.qvel])
            obs[: min(29, raw.size)] = raw[: min(29, raw.size)]
            action = np.asarray(policy_fn(obs.tolist()), dtype=np.float64)
            if model.nu > 0:
                ctrl = np.clip(action[: model.nu], -1.0, 1.0)
                if np.any(np.abs(ctrl - prev_ctrl) / max(ctrl_dt, 1e-6) > 20.0):
                    jitter_events += 1
                prev_ctrl = ctrl
                data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            return {"status": "nan_explosion", "dist_cm": 0.0, "jitter_events": jitter_events}

    elapsed = max(time.perf_counter() - t0, 1e-9)
    dist_cm = float(data.qpos[0]) * 100.0
    return {
        "status": "ok",
        "dist_cm": round(dist_cm, 2),
        "sps": int(steps / elapsed),
        "jitter_events": jitter_events,
    }


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[3]
    xml = Path(__file__).with_name("hexapod_mg90s.xml")
    res = evaluate_policy(str(xml), lambda obs: [0.0] * 18, steps=250)
    res["target_to_beat"] = load_baseline(repo)
    print(json.dumps(res, indent=2))
