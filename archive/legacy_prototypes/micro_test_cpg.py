import os
import csv
import math
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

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
REAL_SG90_TORQUE  = 0.110
HIP_REST   = 0.0
KNEE_REST  = 0.15
ANKLE_REST = 1.25


def build_xml(add_bumps=False):
    legs_xml = ""
    actuators_xml = ""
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
          </body>
        """
        actuators_xml += f"""
          <position name="{name}_hip_srv"   joint="{name}_hip"   kp="2.2" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_knee_srv"  joint="{name}_knee"  kp="2.4" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_ankle_srv" joint="{name}_ankle" kp="2.4" kv="0.14" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
        """

    bumps_xml = ""
    if add_bumps:
        for i in range(1, 15):
            bx = i * 0.25
            bumps_xml += f'<geom type="cylinder" fromto="{bx} -1.5 0.0025 {bx} 1.5 0.0025" size="0.0035" rgba="0.8 0.4 0.1 1"/>\n'

    return f"""
    <mujoco model="hexapod_residual_cpg">
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual><headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35"/></visual>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1=".22 .26 .32" rgb2=".32 .36 .42" width="300" height="300"/>
        <material name="grid" texture="grid" texrepeat="15 15" reflectance="0.1"/>
      </asset>
      <worldbody>
        <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
        <geom name="floor" type="plane" size="15 15 0.1" material="grid" friction="1.3 0.01 0.01"/>
        {bumps_xml}
        <body name="chassis" pos="0 0 0.075">
          <freejoint name="root"/>
          <geom type="box" size="0.056 0.039 0.0125" mass="0.223" rgba="0.12 0.12 0.15 1"/>
          <geom type="box" size="0.044 0.017 0.009" pos="-0.008 0 0.0215" mass="0.098" rgba="0.15 0.65 0.25 1" contype="0" conaffinity="0"/>
          <body name="cam_pan_link" pos="0.046 0 0.016">
            <joint name="cam_pan" type="hinge" axis="0 0 1" range="-75 75" damping="0.02"/>
            <geom type="box" size="0.008 0.008 0.005" mass="0.009" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>
            <body name="cam_tilt_link" pos="0 0 0.009">
              <joint name="cam_tilt" type="hinge" axis="0 1 0" range="-45 45" damping="0.02"/>
              <geom type="box" size="0.010 0.014 0.011" mass="0.015" rgba="0.85 0.65 0.2 1" contype="0" conaffinity="0"/>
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
    </mujoco>
    """


def compute_cpg_base(t_sec, clock_hz=1.6, swing_amp=0.26, lift_amp=0.28):
    """Générateur biologique de base (CPG) : garantit que le robot tient debout et marche dès t=0."""
    omega = 2.0 * math.pi * clock_hz
    phase = t_sec * omega
    ramp = min(1.0, t_sec / 0.4)
    angles = []
    for name, _, _, _ in LEGS:
        leg_phase = phase if name in TRIPOD_A else phase + math.pi
        angle_factor = 0.85 if "mid" not in name else 1.0
        hip = HIP_REST + SIDE_SIGN[name] * swing_amp * ramp * angle_factor * math.sin(leg_phase)
        lift = max(0.0, math.cos(leg_phase)) * lift_amp * ramp
        knee = KNEE_REST - lift
        ankle = ANKLE_REST + lift * 0.5
        angles.extend([hip, knee, ankle])
    return np.array(angles, dtype=np.float32)


class ResidualHexapodEnv(gym.Env):
    def __init__(self, clock_hz=1.6, residual_scale=0.16, add_bumps=False):
        super().__init__()
        self.clock_hz = clock_hz
        self.residual_scale = residual_scale
        self.model = mujoco.MjModel.from_xml_string(build_xml(add_bumps=add_bumps))
        self.data = mujoco.MjData(self.model)

        # L'IA apprend uniquement les micro-corrections (-0.16 à +0.16 rad) par-dessus le CPG !
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(18,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self.root_qposadr = int(np.asarray(self.model.joint("root").qposadr).item())
        self.root_qveladr = int(np.asarray(self.model.joint("root").dofadr).item())
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.base_mass = float(self.model.body_mass[self.body_id])

        self.rest_pose = np.array([HIP_REST, KNEE_REST, ANKLE_REST] * 6, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 500
        self.prev_action = np.zeros(18, dtype=np.float32)

    def _get_obs(self):
        q_start = self.root_qposadr + 3
        v_start = self.root_qveladr + 3
        quat = self.data.qpos[q_start : q_start + 4] + self.np_random.normal(0, 0.004, 4)
        ang_vel = (self.data.qvel[v_start : v_start + 3] + self.np_random.normal(0, 0.02, 3)) * 0.2
        phase = self.data.time * 2.0 * math.pi * self.clock_hz
        clock = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
        return np.concatenate([quat, ang_vel, self.prev_action, clock, [1.0, 0.0]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction = self.np_random.uniform(0.85, 1.50)
        self.model.body_mass[self.body_id] = self.base_mass + self.np_random.uniform(-0.02, 0.03)

        adr = self.root_qposadr
        self.data.qpos[adr : adr + 3] = [0.0, 0.0, 0.075]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[adr + 7 : adr + 9] = [0.0, 0.0]
        self.data.qpos[adr + 9 :] = self.rest_pose
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action[:] = 0.0
        return self._get_obs(), {}

    def step(self, action):
        adr = self.root_qposadr
        vadr = self.root_qveladr
        x_before, y_before, _ = self.data.qpos[adr : adr + 3]
        w0, x0, y0, z0 = self.data.qpos[adr + 3 : adr + 7]
        yaw_before = math.atan2(2.0 * (w0 * z0 + x0 * y0), 1.0 - 2.0 * (y0 * y0 + z0 * z0))

        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        smooth_res = 0.40 * action + 0.60 * self.prev_action

        # CPG de base + correction intelligente de l'IA
        cpg_angles = compute_cpg_base(self.data.time, clock_hz=self.clock_hz)
        final_legs = cpg_angles + smooth_res * self.residual_scale

        pitch_est = 2.0 * (w0 * y0 - z0 * x0)
        tilt_cmd = float(np.clip(-pitch_est * 1.2, -0.7, 0.7))
        self.data.ctrl[:] = np.concatenate([[0.0, tilt_cmd], final_legs])

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        x_after, y_after, z_after = self.data.qpos[adr : adr + 3]
        w1, x1, y1, z1 = self.data.qpos[adr + 3 : adr + 7]
        yaw_after = math.atan2(2.0 * (w1 * z1 + x1 * y1), 1.0 - 2.0 * (y1 * y1 + z1 * z1))

        dx = (float(x_after) - float(x_before)) / 0.02
        dy = (float(y_after) - float(y_before)) / 0.02
        fwd_vel = dx * math.cos(yaw_after) + dy * math.sin(yaw_after)
        yaw_rate = ((yaw_after - yaw_before + math.pi) % (2.0 * math.pi) - math.pi) / 0.02

        # Récompense : accélérer proprement au-dessus du CPG + trajectoire droite + économie servos
        vel_reward = 4.0 * fwd_vel
        straight_reward = 1.2 * math.exp(-4.0 * (yaw_rate ** 2)) - 0.5 * abs(float(y_after))
        smooth_pen = 0.25 * float(np.mean(np.square(action - self.prev_action)))
        shake_pen = 0.06 * float(np.sum(np.square(self.data.qvel[vadr + 3 : vadr + 5])))
        torque_pen = 0.08 * float(np.mean(np.square(self.data.actuator_force[2:] / REAL_MG90S_TORQUE)))
        reward = vel_reward + straight_reward + 0.30 - smooth_pen - shake_pen - torque_pen
        self.prev_action = smooth_res.copy()

        terminated = bool(float(z_after) < 0.038 or float(z_after) > 0.16)
        truncated = bool(self.step_count >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}

def make_env():
    def _init():
        return Monitor(ResidualHexapodEnv(clock_hz=1.6, residual_scale=0.16))
    return _init


def run_benchmark(label, model=None):
    env = ResidualHexapodEnv(clock_hz=1.6, residual_scale=0.16)
    obs, _ = env.reset(seed=7)
    heights, torques, shakes = [], [], []
    stop_reason = "Complet (10.0s)"

    for step in range(500):
        if model is None:
            action = np.zeros(18, dtype=np.float32)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)

        heights.append(float(env.data.qpos[env.root_qposadr + 2]) * 100.0)
        torques.append(float(np.mean(np.abs(env.data.actuator_force[2:]))) / REAL_MG90S_TORQUE * 100.0)
        vadr = env.root_qveladr
        shakes.append(float(np.sqrt(np.sum(np.square(env.data.qvel[vadr + 3 : vadr + 5])))))
        if term:
            stop_reason = f"Chute à {step*0.02:.2f}s (Z={heights[-1]:.1f}cm)"
            break

    dist_cm = float(env.data.qpos[env.root_qposadr]) * 100.0
    drift_cm = abs(float(env.data.qpos[env.root_qposadr + 1])) * 100.0
    return {
        "Mode": label,
        "Distance_10s_cm": round(dist_cm, 1),
        "Vitesse_cm_s": round(dist_cm / max(0.1, len(heights) * 0.02), 2),
        "Derive_Y_cm": round(drift_cm, 1),
        "Hauteur_Moy_cm": round(float(np.mean(heights)), 2),
        "Charge_MG90S_Moy_%": round(float(np.mean(torques)), 1),
        "Charge_MG90S_Max_%": round(float(np.max(torques)), 1),
        "Tremblement_Cam_rad_s": round(float(np.mean(shakes)), 3),
        "Statut": stop_reason,
    }

if __name__ == "__main__":
    print("\n=== MICRO-TEST 1 : VALIDATION DU CPG PUR (SANS IA) ===")
    base_rep = run_benchmark("1_CPG_Pur_Sans_IA", model=None)
    for k, v in base_rep.items():
        print(f"  {k:22s}: {v}")

    print("\n=== MICRO-TEST 2 : ENTRAÎNEMENT IA RÉSIDUELLE (12 CŒURS, ~90 SEC) ===")
    vec_env = SubprocVecEnv([make_env() for _ in range(12)])
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        device="cpu",
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=384,
        n_epochs=10,
        policy_kwargs=dict(net_arch=list((64, 64))),
    )
    model.learn(total_timesteps=400_000)
    model.save("hexapod_residual_v1")
    vec_env.close()

    ai_rep = run_benchmark("2_CPG_Plus_IA_Residuelle", model=model)

    print("\n================ RAPPORT COMPARATIF DÉTAILLÉ ================")
    with open("telemetry_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(base_rep.keys()))
        writer.writeheader()
        writer.writerow(base_rep)
        writer.writerow(ai_rep)

    for k in base_rep.keys():
        print(f"  {k:22s} | CPG Pur: {str(base_rep[k]):16s} | CPG + IA: {str(ai_rep[k])}")

    demo_env = ResidualHexapodEnv(clock_hz=1.6, residual_scale=0.16)
    obs, _ = demo_env.reset()
    with mujoco.viewer.launch_passive(demo_env.model, demo_env.data) as viewer:
        viewer.cam.distance = 0.45
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        while viewer.is_running():
            step_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = demo_env.step(action)
            viewer.cam.lookat[:] = demo_env.data.body("chassis").xpos
            viewer.sync()
            if term or trunc:
                obs, _ = demo_env.reset()
            if time.time() - step_start < 0.02:
                time.sleep(0.02 - (time.time() - step_start))
