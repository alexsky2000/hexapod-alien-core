import os
import math
import time
import numpy as np
import optuna
import torch
import torch.nn as nn
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from competition_config import load_run_config
from micro_test_cpg import ResidualHexapodEnv, REAL_MG90S_TORQUE
from official_judge import run_official_evaluation


class StraightResidualEnv(ResidualHexapodEnv):
    def __init__(self, clock_hz=1.6, residual_scale=0.16, y_pen=2.5, yaw_pen=2.5, smooth_pen=0.30, add_bumps=False):
        super().__init__(clock_hz=clock_hz, residual_scale=residual_scale, add_bumps=add_bumps)
        self.y_pen = y_pen
        self.yaw_pen = yaw_pen
        self.smooth_pen_w = smooth_pen
        self.base_inertia = self.model.body_inertia[self.body_id].copy()

    def _get_obs(self):
        q_start = self.root_qposadr + 3
        v_start = self.root_qveladr + 3
        quat = self.data.qpos[q_start : q_start + 4] + self.np_random.normal(0, 0.004, 4)
        quat = quat / (np.linalg.norm(quat) + 1e-8)
        ang_vel = (self.data.qvel[v_start : v_start + 3] + self.np_random.normal(0, 0.02, 3)) * 0.2
        phase = self.data.time * 2.0 * math.pi * self.clock_hz
        clock = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
        return np.concatenate([quat, ang_vel, self.prev_action, clock, [1.0, 0.0]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        self.model.geom_friction[:, 0] = self.np_random.uniform(0.80, 1.50)
        self.model.geom_friction[:, 1:] = 0.01
        mass_ratio = float(self.model.body_mass[self.body_id]) / self.base_mass
        self.model.body_inertia[self.body_id] = self.base_inertia * mass_ratio
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        mujoco.mj_forward(self.model, self.data)
        return obs, info


    def step(self, action):
        previous_action = self.prev_action.copy()
        obs, _, terminated, truncated, info = super().step(action)
        adr, vadr = self.root_qposadr, self.root_qveladr
        _, y_now, _ = self.data.qpos[adr : adr + 3]
        w, x, y, z = self.data.qpos[adr + 3 : adr + 7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        vx_world, vy_world = float(self.data.qvel[vadr]), float(self.data.qvel[vadr + 1])
        fwd_vel = vx_world * math.cos(yaw) + vy_world * math.sin(yaw)

        straight_bonus = self.yaw_pen * math.exp(-8.0 * (yaw ** 2)) - self.y_pen * abs(float(y_now))
        smooth_penalty = self.smooth_pen_w * float(np.mean(np.square(self.prev_action - previous_action)))
        shake_pen = 0.08 * float(np.sum(np.square(self.data.qvel[vadr + 3 : vadr + 5])))
        torque_pen = 0.08 * float(np.mean(np.square(self.data.actuator_force[2:] / REAL_MG90S_TORQUE)))
        reward = (4.5 * fwd_vel) + straight_bonus + 0.30 - smooth_penalty - shake_pen - torque_pen
        return obs, reward, terminated, truncated, info

def export_to_pico(w0, b0, w1, b1, w2, b2, filename):
    fm = lambda m: "[" + ",\n ".join("[" + ",".join(f"{x:.4f}" for x in r) + "]" for r in m) + "]"
    fv = lambda v: "[" + ",".join(f"{x:.4f}" for x in v) + "]"
    code = f"""# AUTO-GENERATED RESIDUAL BRAIN (ami_g) FOR PICO 2 W (50 Hz)
import math
W0 = {fm(w0)}
B0 = {fv(b0)}
W1 = {fm(w1)}
B1 = {fv(b1)}
W2 = {fm(w2)}
B2 = {fv(b2)}
def _tanh(x, W, b):
    return [math.tanh(b[i] + sum(W[i][j]*x[j] for j in range(len(x)))) for i in range(len(b))]
def _lin(x, W, b):
    return [max(-1.0, min(1.0, b[i] + sum(W[i][j]*x[j] for j in range(len(x))))) for i in range(len(b))]
def predict_residual(obs):
    return _lin(_tanh(_tanh(obs, W0, B0), W1, B1), W2, B2)
"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(code)


def run_distillation(rc, candidate_pool):
    top5 = sorted(candidate_pool, key=lambda item: item[0], reverse=True)[:5]
    if len(top5) < 2:
        print(f"[{rc.variant_name}] Moins de 2 modèles disponibles pour la distillation.")
        return

    t0 = time.time()
    _, _, best_cfg = top5[0]
    compatible = [
        (sc, path) for sc, path, cfg in top5
        if cfg["clock_hz"] == best_cfg["clock_hz"]
        and cfg["residual_scale"] == best_cfg["residual_scale"]
        and cfg["bumps"] == best_cfg["bumps"]
    ]
    if len(compatible) < 2:
        compatible = [(sc, path) for sc, path, _ in top5]

    teachers = [PPO.load(path, device="cpu") for _, path in compatible]
    scores = np.array([max(sc, -100.0) for sc, _ in compatible], dtype=np.float32)
    weights = np.exp((scores - np.max(scores)) / 10.0)
    weights /= np.sum(weights)

    obs_buf, act_buf = [], []
    env = StraightResidualEnv(best_cfg["clock_hz"], best_cfg["residual_scale"], best_cfg["y_pen"],
                              best_cfg["yaw_pen"], best_cfg["smooth_pen"], best_cfg["bumps"])
    for idx, teacher in enumerate(teachers):
        obs, _ = env.reset(seed=200 + idx)
        for _ in range(800 if rc.smoke_test else 3000):
            t_act, _ = teacher.predict(obs, deterministic=True)
            ens_act = sum(w * m.predict(obs, deterministic=True)[0] for w, m in zip(weights, teachers))
            obs_buf.append(obs.copy())
            act_buf.append(ens_act)
            obs, _, term, trunc, _ = env.step(t_act)
            if term or trunc:
                obs, _ = env.reset()

    X = torch.tensor(np.array(obs_buf), dtype=torch.float32)
    Y = torch.tensor(np.array(act_buf), dtype=torch.float32)
    student = nn.Sequential(nn.Linear(29, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 18))
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for _ in range(15 if rc.smoke_test else 45):
        perm = torch.randperm(X.size(0))
        for i in range(0, X.size(0), 256):
            opt.zero_grad()
            nn.MSELoss()(student(X[perm[i:i+256]]), Y[perm[i:i+256]]).backward()
            opt.step()

    sd = student.state_dict()
    export_to_pico(sd["0.weight"].numpy(), sd["0.bias"].numpy(), sd["2.weight"].numpy(),
                   sd["2.bias"].numpy(), sd["4.weight"].numpy(), sd["4.bias"].numpy(),
                   str(rc.output_dir / f"pico_brain_{rc.variant_name}_distilled.py"))

    class StudentPolicy:
        def predict(self, obs_in, deterministic=True):
            with torch.inference_mode():
                t_obs = torch.as_tensor(obs_in, dtype=torch.float32)
                act_out = student(t_obs).cpu().numpy()
            return np.clip(act_out, -1.0, 1.0), None

    run_official_evaluation(
        rc.session_id, rc.variant_name, "distilled_student", StudentPolicy(),
        lambda: StraightResidualEnv(best_cfg["clock_hz"], best_cfg["residual_scale"], best_cfg["y_pen"],
                                    best_cfg["yaw_pen"], best_cfg["smooth_pen"], best_cfg["bumps"]),
        time.time() - t0, best_cfg, mode=rc.mode,
        min_distance_cm=rc.min_distance_cm, max_lateral_cm=rc.max_lateral_cm,
    )


if __name__ == "__main__":
    rc = load_run_config()
    rc.models_dir.mkdir(parents=True, exist_ok=True)
    valid_pool = []
    smoke_pool = []

    def objective(trial):
        cfg = {
            "clock_hz":       trial.suggest_float("clock_hz", 1.5, 2.0, step=0.1),
            "residual_scale": trial.suggest_float("residual_scale", 0.12, 0.22, step=0.02),
            "y_pen":          trial.suggest_float("y_pen", 1.5, 4.0, step=0.5),
            "yaw_pen":        trial.suggest_float("yaw_pen", 1.5, 4.0, step=0.5),
            "smooth_pen":     trial.suggest_float("smooth_pen", 0.20, 0.50, step=0.10),
            "lr":             trial.suggest_categorical("lr", [2e-4, 3e-4, 4e-4]),
            "bumps":          trial.suggest_categorical("bumps", [False, True]),
        }

        def _make_eval_env():
            return StraightResidualEnv(cfg["clock_hz"], cfg["residual_scale"], cfg["y_pen"],
                                       cfg["yaw_pen"], cfg["smooth_pen"], cfg["bumps"])

        def _make_train_env():
            return Monitor(_make_eval_env())

        t0 = time.time()
        vec_env = SubprocVecEnv([_make_train_env for _ in range(rc.num_envs)])
        model = PPO(
            "MlpPolicy", vec_env, verbose=0, device="cpu",
            seed=rc.train_seed + trial.number,
            learning_rate=cfg["lr"], n_steps=rc.n_steps,
            batch_size=rc.batch_size, n_epochs=10,
            policy_kwargs=dict(net_arch=[64, 64]),
        )
        model.learn(total_timesteps=rc.total_timesteps)
        vec_env.close()
        train_dur = time.time() - t0

        trial_id = f"trial_{trial.number:02d}"
        summary = run_official_evaluation(
            rc.session_id, rc.variant_name, trial_id, model, _make_eval_env, train_dur, cfg,
            mode=rc.mode, min_distance_cm=rc.min_distance_cm, max_lateral_cm=rc.max_lateral_cm,
        )
        score = float(summary["Score"])

        if rc.smoke_test:
            m_path = str(rc.models_dir / f"{rc.session_id}_{trial_id}.zip")
            model.save(m_path)
            smoke_pool.append((score, m_path, cfg))
        elif summary["Admissible"] == 1:
            best_before = max((s for s, _, _ in valid_pool), default=float("-inf"))
            m_path = str(rc.models_dir / f"{rc.session_id}_{trial_id}_sc{int(score)}.zip")
            model.save(m_path)
            valid_pool.append((score, m_path, cfg))
            valid_pool.sort(key=lambda item: item[0], reverse=True)
            if len(valid_pool) > 8:
                _, old_p, _ = valid_pool.pop()
                if os.path.exists(old_p):
                    os.remove(old_p)
            if score >= best_before:
                sd = model.policy.state_dict()
                export_to_pico(
                    sd["mlp_extractor.policy_net.0.weight"].numpy(), sd["mlp_extractor.policy_net.0.bias"].numpy(),
                    sd["mlp_extractor.policy_net.2.weight"].numpy(), sd["mlp_extractor.policy_net.2.bias"].numpy(),
                    sd["action_net.weight"].numpy(), sd["action_net.bias"].numpy(),
                    str(rc.output_dir / f"pico_brain_{rc.variant_name}_champion.py"),
                )
        return score

    sampler = optuna.samplers.TPESampler(seed=rc.optuna_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=rc.n_trials)
    run_distillation(rc, smoke_pool if rc.smoke_test else valid_pool)
