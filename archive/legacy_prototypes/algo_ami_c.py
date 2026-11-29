"""Assistant's CPG-residual PPO/Optuna variant for the shared competition."""

import math
import time
from pathlib import Path

import mujoco
import numpy as np
import optuna
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from competition_config import load_run_config
from micro_test_cpg import LEGS, REAL_MG90S_TORQUE, ResidualHexapodEnv
from official_judge import run_official_evaluation


class StraightResidualEnv(ResidualHexapodEnv):
    def __init__(
        self,
        clock_hz=1.6,
        residual_scale=0.16,
        y_pen=2.5,
        yaw_pen=2.5,
        smooth_pen=0.30,
        add_bumps=False,
    ):
        super().__init__(
            clock_hz=clock_hz,
            residual_scale=residual_scale,
            add_bumps=add_bumps,
        )
        self.y_pen = y_pen
        self.yaw_pen = yaw_pen
        self.smooth_pen_weight = smooth_pen
        self.base_inertia = self.model.body_inertia[self.body_id].copy()
        self.leg_actuator_ids = np.asarray([
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                f"{leg}_{joint}_srv",
            )
            for leg, _, _, _ in LEGS
            for joint in ("hip", "knee", "ankle")
        ], dtype=np.int32)
        if np.any(self.leg_actuator_ids < 0):
            raise ValueError("The model is missing a named leg actuator.")

    def _get_obs(self):
        q_start = self.root_qposadr + 3
        v_start = self.root_qveladr + 3
        quat = self.data.qpos[q_start:q_start + 4]
        quat = quat + self.np_random.normal(0.0, 0.004, 4)
        quat = quat / (np.linalg.norm(quat) + 1e-8)
        ang_vel = self.data.qvel[v_start:v_start + 3]
        ang_vel = (ang_vel + self.np_random.normal(0.0, 0.02, 3)) * 0.2
        phase = self.data.time * 2.0 * math.pi * self.clock_hz
        clock = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
        return np.concatenate([
            quat,
            ang_vel,
            self.prev_action,
            clock,
            [1.0, 0.0],
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        self.model.geom_friction[:, 0] = self.np_random.uniform(0.80, 1.50)
        self.model.geom_friction[:, 1:] = 0.01
        mass = float(self.model.body_mass[self.body_id])
        mass_ratio = mass / self.base_mass
        self.model.body_inertia[self.body_id] = self.base_inertia * mass_ratio
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        mujoco.mj_forward(self.model, self.data)
        return obs, info

    def step(self, action):
        previous_action = self.prev_action.copy()
        obs, _, terminated, truncated, info = super().step(action)

        adr = self.root_qposadr
        vadr = self.root_qveladr
        y_now = float(self.data.qpos[adr + 1])
        w, x, y, z = self.data.qpos[adr + 3:adr + 7]
        yaw = math.atan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y * y + z * z),
        )

        vx_world = float(self.data.qvel[vadr])
        vy_world = float(self.data.qvel[vadr + 1])
        forward_velocity = vx_world * math.cos(yaw) + vy_world * math.sin(yaw)

        straight_reward = (
            self.yaw_pen * math.exp(-8.0 * yaw * yaw)
            - self.y_pen * abs(y_now)
        )
        smooth_penalty = self.smooth_pen_weight * float(
            np.mean(np.square(self.prev_action - previous_action))
        )
        shake_penalty = 0.08 * float(
            np.sum(np.square(self.data.qvel[vadr + 3:vadr + 5]))
        )
        leg_forces = self.data.actuator_force[self.leg_actuator_ids]
        torque_penalty = 0.08 * float(
            np.mean(np.square(leg_forces / REAL_MG90S_TORQUE))
        )
        reward = (
            4.5 * forward_velocity
            + straight_reward
            + 0.30
            - smooth_penalty
            - shake_penalty
            - torque_penalty
        )
        return obs, reward, terminated, truncated, info


def _env_factory(cfg):
    return StraightResidualEnv(
        clock_hz=cfg["clock_hz"],
        residual_scale=cfg["residual_scale"],
        y_pen=cfg["y_pen"],
        yaw_pen=cfg["yaw_pen"],
        smooth_pen=cfg["smooth_pen"],
        add_bumps=cfg["bumps"],
    )


def _make_train_env(cfg):
    def initialize():
        return Monitor(_env_factory(cfg))
    return initialize


def _export_to_pico(model, output_path):
    if hasattr(model, "policy"):
        state = model.policy.state_dict()
        keys = (
            "mlp_extractor.policy_net.0.weight",
            "mlp_extractor.policy_net.0.bias",
            "mlp_extractor.policy_net.2.weight",
            "mlp_extractor.policy_net.2.bias",
            "action_net.weight",
            "action_net.bias",
        )
    else:
        state = model.state_dict()
        keys = (
            "0.weight",
            "0.bias",
            "2.weight",
            "2.bias",
            "4.weight",
            "4.bias",
        )

    def array(key):
        return state[key].detach().cpu().numpy()

    matrices = tuple(array(key) for key in keys)

    def format_matrix(matrix):
        return "[" + ",\n ".join(
            "[" + ",".join(f"{value:.5f}" for value in row) + "]"
            for row in matrix
        ) + "]"

    def format_vector(vector):
        return "[" + ",".join(f"{value:.5f}" for value in vector) + "]"

    w0, b0, w1, b1, w2, b2 = matrices
    source = f'''"""Exported normalized residual policy for Pico 2 W."""
import math

W0 = {format_matrix(w0)}
B0 = {format_vector(b0)}
W1 = {format_matrix(w1)}
B1 = {format_vector(b1)}
W2 = {format_matrix(w2)}
B2 = {format_vector(b2)}

def _dense_tanh(values, weights, bias):
    return [
        math.tanh(bias[i] + sum(weights[i][j] * values[j] for j in range(len(values))))
        for i in range(len(bias))
    ]

def predict_residual(observation):
    hidden0 = _dense_tanh(observation, W0, B0)
    hidden1 = _dense_tanh(hidden0, W1, B1)
    return [
        max(-1.0, min(1.0, B2[i] + sum(W2[i][j] * hidden1[j] for j in range(len(hidden1)))))
        for i in range(len(B2))
    ]
'''
    output_path.write_text(source, encoding="utf-8")


class StudentPolicy:
    def __init__(self, network):
        self.network = network

    def predict(self, observation, deterministic=True):
        with torch.inference_mode():
            values = torch.as_tensor(observation, dtype=torch.float32)
            action = self.network(values).cpu().numpy()
        return np.clip(action, -1.0, 1.0), None


def _distill_and_compare(candidates, run_config):
    if not candidates:
        print("No qualified or smoke-candidate policies; skipping distillation.")
        return

    ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)[:5]
    best_cfg = ranked[0]["cfg"]

    def compatible(item):
        cfg = item["cfg"]
        return (
            cfg["clock_hz"] == best_cfg["clock_hz"]
            and cfg["residual_scale"] == best_cfg["residual_scale"]
            and cfg["bumps"] == best_cfg["bumps"]
        )

    teachers_data = [item for item in ranked if compatible(item)]
    teachers = [
        PPO.load(item["path"], device="cpu")
        for item in teachers_data
    ]
    scores = np.asarray([item["score"] for item in teachers_data], dtype=np.float32)
    weights = np.exp((scores - np.max(scores)) / 10.0)
    weights /= np.sum(weights)

    env = _env_factory(best_cfg)
    observations = []
    targets = []
    try:
        for teacher_index, teacher in enumerate(teachers):
            obs, _ = env.reset(seed=200 + teacher_index)
            for _ in range(3000):
                teacher_action, _ = teacher.predict(obs, deterministic=True)
                ensemble_action = sum(
                    weight * model.predict(obs, deterministic=True)[0]
                    for weight, model in zip(weights, teachers)
                )
                observations.append(obs.copy())
                targets.append(ensemble_action)
                obs, _, terminated, truncated, _ = env.step(teacher_action)
                if terminated or truncated:
                    obs, _ = env.reset()

        observation_size = env.observation_space.shape[0]
        action_size = env.action_space.shape[0]
    finally:
        env.close()

    torch.manual_seed(run_config.train_seed + 10_000)
    inputs = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    labels = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
    student = nn.Sequential(
        nn.Linear(observation_size, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, action_size),
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(45):
        permutation = torch.randperm(inputs.shape[0])
        for start in range(0, inputs.shape[0], 256):
            indices = permutation[start:start + 256]
            optimizer.zero_grad()
            loss_fn(student(inputs[indices]), labels[indices]).backward()
            optimizer.step()

    output_dir = run_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _export_to_pico(student, output_dir / "pico_brain_distilled.py")
    summary = run_official_evaluation(
        session_id=run_config.session_id,
        variant_name=run_config.variant_name,
        trial_id="distilled",
        policy_obj=StudentPolicy(student),
        env_factory=lambda: _env_factory(best_cfg),
        train_time_s=0.0,
        cfg_dict=best_cfg,
        mode=run_config.mode,
        min_distance_cm=run_config.min_distance_cm,
        max_lateral_cm=run_config.max_lateral_cm,
    )

    print("\n--- Distillation results (common official judge) ---")
    for rank, item in enumerate(ranked, 1):
        report = item["summary"]
        print(
            f"  Teacher #{rank}: score={item['score']:.1f}, "
            f"distance={report['Dist_Moy_cm']:.1f} cm, "
            f"worst servo={report['MG90S_Pire_Absolu_%']:.1f}%"
        )
    print(
        f"  Student: score={summary['Score']:.1f}, "
        f"distance={summary['Dist_Moy_cm']:.1f} cm, "
        f"worst servo={summary['MG90S_Pire_Absolu_%']:.1f}%"
    )


def main():
    run_config = load_run_config()
    torch.set_num_threads(1)
    run_config.models_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    best_score = float("-inf")

    def objective(trial):
        nonlocal best_score
        cfg = {
            "clock_hz": trial.suggest_float("clock_hz", 1.5, 2.0, step=0.1),
            "residual_scale": trial.suggest_float(
                "residual_scale", 0.12, 0.22, step=0.02
            ),
            "y_pen": trial.suggest_float("y_pen", 1.5, 4.0, step=0.5),
            "yaw_pen": trial.suggest_float("yaw_pen", 1.5, 4.0, step=0.5),
            "smooth_pen": trial.suggest_float(
                "smooth_pen", 0.20, 0.50, step=0.10
            ),
            "lr": trial.suggest_categorical("lr", [2e-4, 3e-4, 4e-4]),
            "bumps": trial.suggest_categorical("bumps", [False, True]),
        }

        vector_env = SubprocVecEnv([
            _make_train_env(cfg) for _ in range(run_config.num_envs)
        ])
        model = PPO(
            "MlpPolicy",
            vector_env,
            verbose=0,
            device="cpu",
            seed=run_config.train_seed + trial.number,
            learning_rate=cfg["lr"],
            n_steps=run_config.n_steps,
            batch_size=run_config.batch_size,
            n_epochs=10,
            policy_kwargs={"net_arch": [64, 64]},
        )
        start_time = time.perf_counter()
        try:
            model.learn(total_timesteps=run_config.total_timesteps)
        finally:
            vector_env.close()
        train_time_s = time.perf_counter() - start_time

        summary = run_official_evaluation(
            session_id=run_config.session_id,
            variant_name=run_config.variant_name,
            trial_id=f"trial_{trial.number:02d}",
            policy_obj=model,
            env_factory=lambda: _env_factory(cfg),
            train_time_s=train_time_s,
            cfg_dict=cfg,
            mode=run_config.mode,
            min_distance_cm=run_config.min_distance_cm,
            max_lateral_cm=run_config.max_lateral_cm,
        )
        score = float(summary["Score"])

        if run_config.smoke_test:
            candidate_dir = run_config.output_dir / "smoke_candidates"
            candidate_dir.mkdir(parents=True, exist_ok=True)
            model_path = candidate_dir / f"trial_{trial.number:02d}.zip"
            model.save(str(model_path))
            candidates.append({
                "score": score,
                "path": str(model_path),
                "cfg": cfg,
                "summary": summary,
            })
        elif summary["Admissible"]:
            model_path = run_config.models_dir / (
                f"trial_{trial.number:02d}_score_{int(score)}.zip"
            )
            model.save(str(model_path))
            candidates.append({
                "score": score,
                "path": str(model_path),
                "cfg": cfg,
                "summary": summary,
            })
            candidates.sort(key=lambda item: item["score"], reverse=True)
            if len(candidates) > 8:
                removed = candidates.pop()
                Path(removed["path"]).unlink(missing_ok=True)

            if score >= best_score:
                best_score = score
                _export_to_pico(
                    model,
                    run_config.output_dir / "pico_brain_champion.py",
                )

        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=run_config.optuna_seed),
        study_name=f"{run_config.variant_name}_{run_config.session_id}",
    )
    study.optimize(objective, n_trials=run_config.n_trials, n_jobs=1)
    _distill_and_compare(candidates, run_config)


if __name__ == "__main__":
    main()
