import os
import csv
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
from micro_test_cpg import ResidualHexapodEnv, REAL_MG90S_TORQUE


class StraightResidualEnv(ResidualHexapodEnv):
    """Ajoute une pénalité stricte contre la dérive latérale (Y) et le lacet (Yaw)."""
    def __init__(self, clock_hz=1.6, residual_scale=0.16, y_pen=2.5, yaw_pen=2.5, smooth_pen=0.30, add_bumps=False):
        super().__init__(clock_hz=clock_hz, residual_scale=residual_scale, add_bumps=add_bumps)
        self.y_pen = y_pen
        self.yaw_pen = yaw_pen
        self.smooth_pen_w = smooth_pen

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        adr = self.root_qposadr
        vadr = self.root_qveladr
        x_now, y_now, _ = self.data.qpos[adr : adr + 3]
        w, x, y, z = self.data.qpos[adr + 3 : adr + 7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        vx = float(self.data.qvel[self.root_qveladr])

        # Récompense centrée sur la vitesse + trajectoire parfaitement droite
        straight_bonus = self.yaw_pen * math.exp(-8.0 * (yaw ** 2)) - self.y_pen * abs(float(y_now))
        shake_pen = 0.08 * float(np.sum(np.square(self.data.qvel[vadr + 3 : vadr + 5])))
        torque_pen = 0.08 * float(np.mean(np.square(self.data.actuator_force[2:] / REAL_MG90S_TORQUE)))
        reward = (4.5 * vx) + straight_bonus + 0.30 - shake_pen - torque_pen
        return obs, reward, terminated, truncated, info

def evaluate_model(model, cfg):
    env = StraightResidualEnv(
        clock_hz=cfg["clock_hz"],
        residual_scale=cfg["residual_scale"],
        y_pen=cfg["y_pen"],
        yaw_pen=cfg["yaw_pen"],
        smooth_pen=cfg["smooth_pen"],
    )
    obs, _ = env.reset(seed=42)
    torques, shakes = [], []
    fell = False

    for _ in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        torques.append(float(np.mean(np.abs(env.data.actuator_force[2:]))) / REAL_MG90S_TORQUE * 100.0)
        vadr = env.root_qveladr
        shakes.append(float(np.sqrt(np.sum(np.square(env.data.qvel[vadr + 3 : vadr + 5])))))
        if term:
            fell = True
            break

    dist_cm = float(env.data.qpos[env.root_qposadr]) * 100.0
    drift_cm = abs(float(env.data.qpos[env.root_qposadr + 1])) * 100.0
    avg_tq = float(np.mean(torques))
    max_tq = float(np.max(torques))
    avg_shk = float(np.mean(shakes))

    if fell or dist_cm < 75.0 or drift_cm > 10.0:
        return -999.0, dist_cm, drift_cm, avg_tq, max_tq, avg_shk

    score = dist_cm - (3.0 * drift_cm) - (0.25 * avg_tq) - (15.0 * avg_shk)
    return score, dist_cm, drift_cm, avg_tq, max_tq, avg_shk


def export_to_pico(w0, b0, w1, b1, w2, b2, filename):
    fm = lambda m: "[" + ",\n ".join("[" + ",".join(f"{x:.4f}" for x in r) + "]" for r in m) + "]"
    fv = lambda v: "[" + ",".join(f"{x:.4f}" for x in v) + "]"
    code = f"""# AUTO-GENERATED RESIDUAL BRAIN FOR PICO 2 W (50 Hz)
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

def distill_and_compare(saved_trials):
    top5 = sorted(saved_trials, key=lambda x: x, reverse=True)[:5]
    if len(top5) < 2:
        print("Pas assez de modèles valides pour la distillation.")
        return

    print(f"\n=== DISTILLATION DES TOP {len(top5)} MODÈLES & COMPARAISON FINALE ===")
    teachers = [PPO.load(p, device="cpu") for _, p, _ in top5]
    scores = np.array([s for s, _, _ in top5], dtype=np.float32)
    weights = np.exp((scores - np.max(scores)) / 10.0)
    weights /= np.sum(weights)

    obs_buf, act_buf = [], []
    env = StraightResidualEnv(clock_hz=top5["clock_hz"], residual_scale=top5["residual_scale"])
    for idx, t_mod in enumerate(teachers):
        obs, _ = env.reset(seed=200 + idx)
        for _ in range(4000):
            act, _ = t_mod.predict(obs, deterministic=True)
            ens = sum(w * m.predict(obs, deterministic=True) for w, m in zip(weights, teachers))
            obs_buf.append(obs.copy())
            act_buf.append(ens)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                obs, _ = env.reset()

    X = torch.tensor(np.array(obs_buf), dtype=torch.float32)
    Y = torch.tensor(np.array(act_buf), dtype=torch.float32)
    student = nn.Sequential(nn.Linear(29, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 18))
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for _ in range(50):
        perm = torch.randperm(X.size(0))
        for i in range(0, X.size(0), 256):
            opt.zero_grad()
            nn.MSELoss()(student(X[perm[i:i+256]]), Y[perm[i:i+256]]).backward()
            opt.step()

    sd = student.state_dict()
    export_to_pico(sd["0.weight"].numpy(), sd["0.bias"].numpy(), sd["2.weight"].numpy(),
                   sd["2.bias"].numpy(), sd["4.weight"].numpy(), sd["4.bias"].numpy(), "pico_brain_distilled.py")

    # Comparer les 5 meilleurs modèles individuels vs le Cerveau Distillé sur le même banc d'essai !
    print("\n--- TABLEAU COMPARATIF : TOP 5 INDIVIDUELS VS CERVEAU DISTILLÉ ---")
    for rank, (sc, path, cfg) in enumerate(top5, 1):
        _, dist, drift, tq_m, tq_x, shk = evaluate_model(PPO.load(path, device="cpu"), cfg)
        print(f"  Top #{rank} | Score: {sc:6.1f} | Dist: {dist:5.1f}cm | Dérive Y: {drift:4.1f}cm | MG90S Moy/Max: {tq_m:.0f}%/{tq_x:.0f}% | Cam: {shk:.3f}")

if __name__ == "__main__":
    os.makedirs("elite_models", exist_ok=True)
    saved_trials = []
    report_rows = []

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

        def _make():
            return Monitor(StraightResidualEnv(cfg["clock_hz"], cfg["residual_scale"], cfg["y_pen"],
                                               cfg["yaw_pen"], cfg["smooth_pen"], cfg["bumps"]))

        t0 = time.time()
        vec_env = SubprocVecEnv([_make for _ in range(12)])
        # Cerveau 100% neuf à chaque essai Optuna !
        model = PPO("MlpPolicy", vec_env, verbose=0, device="cpu", seed=trial.number + 100,
                    learning_rate=cfg["lr"], n_steps=1024, batch_size=384, n_epochs=10,
                    policy_kwargs=dict(net_arch=list((64, 64))))
        model.learn(total_timesteps=700_000)
        vec_env.close()

        score, dist, drift, tq_m, tq_x, shk = evaluate_model(model, cfg)
        dur = time.time() - t0
        status = "ÉLITE" if score > -900 else "REJETÉ"
        print(f"[Optuna #{trial.number:02d} | {status}] Score: {score:6.1f} | Dist: {dist:5.1f}cm | Dérive Y: {drift:4.1f}cm | MG90S: {tq_m:.0f}%/{tq_x:.0f}% | {dur:.0f}s")

        report_rows.append({"Essai": trial.number, "Statut": status, "Score": round(score, 1),
                            "Dist_10s_cm": round(dist, 1), "Derive_Y_cm": round(drift, 1),
                            "MG90S_Moy_%": round(tq_m, 1), "MG90S_Max_%": round(tq_x, 1), "Cam_Shake": round(shk, 3), **cfg})
        with open("optuna_full_analysis.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(report_rows.keys()))
            w.writeheader()
            w.writerows(report_rows)

        if score > -900:
            path = f"elite_models/optuna_{trial.number:02d}_sc{int(score)}.zip"
            model.save(path)
            saved_trials.append((score, path, cfg))
            saved_trials.sort(key=lambda x: x, reverse=True)
            if len(saved_trials) > 8:
                _, old_p, _ = saved_trials.pop()
                if os.path.exists(old_p):
                    os.remove(old_p)
            if trial.number == 0 or score >= saved_trials:
                sd = model.policy.state_dict()
                export_to_pico(sd["mlp_extractor.policy_net.0.weight"].numpy(), sd["mlp_extractor.policy_net.0.bias"].numpy(),
                               sd["mlp_extractor.policy_net.2.weight"].numpy(), sd["mlp_extractor.policy_net.2.bias"].numpy(),
                               sd["action_net.weight"].numpy(), sd["action_net.bias"].numpy(), "pico_brain_champion.py")
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, timeout=int(2.5 * 3600))
    distill_and_compare(saved_trials)
