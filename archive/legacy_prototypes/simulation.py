import os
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

TRIPOD_SIGN = {
    "front_left": 1.0, "mid_right": 1.0, "rear_left": 1.0,
    "front_right": -1.0, "mid_left": -1.0, "rear_right": -1.0,
}

REAL_MG90S_TORQUE = 0.145
REAL_SG90_TORQUE  = 0.110
HIP_REST   = 0.0
KNEE_REST  = 0.15
ANKLE_REST = 1.25


def build_full_xml():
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
                <geom type="sphere" size="0.006" pos="0.068 0 0" mass="0.002" friction="1.2 0.01 0.01" rgba="0.9 0.2 0.2 1"/>
              </body>
            </body>
          </body>
        """
        actuators_xml += f"""
          <position name="{name}_hip_srv"   joint="{name}_hip"   kp="2.0" kv="0.15" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_knee_srv"  joint="{name}_knee"  kp="2.2" kv="0.15" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
          <position name="{name}_ankle_srv" joint="{name}_ankle" kp="2.2" kv="0.15" forcerange="-{REAL_MG90S_TORQUE} {REAL_MG90S_TORQUE}"/>
        """

    turret_xml = """
      <body name="cam_pan_link" pos="0.046 0 0.016">
        <joint name="cam_pan" type="hinge" axis="0 0 1" range="-75 75" damping="0.02"/>
        <geom type="box" size="0.008 0.008 0.005" mass="0.009" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>
        <body name="cam_tilt_link" pos="0 0 0.009">
          <joint name="cam_tilt" type="hinge" axis="0 1 0" range="-45 45" damping="0.02"/>
          <geom type="box" size="0.010 0.014 0.011" mass="0.015" rgba="0.85 0.65 0.2 1" contype="0" conaffinity="0"/>
        </body>
      </body>
    """
    actuators_xml += f"""
      <position name="cam_pan_srv"  joint="cam_pan"  kp="1.5" kv="0.08" forcerange="-{REAL_SG90_TORQUE} {REAL_SG90_TORQUE}"/>
      <position name="cam_tilt_srv" joint="cam_tilt" kp="1.5" kv="0.08" forcerange="-{REAL_SG90_TORQUE} {REAL_SG90_TORQUE}"/>
    """

    return f"""
    <mujoco model="hexapod_dual_chip_hil">
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual><headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35"/></visual>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1=".22 .26 .32" rgb2=".32 .36 .42" width="300" height="300"/>
        <material name="grid" texture="grid" texrepeat="15 15" reflectance="0.1"/>
      </asset>
      <worldbody>
        <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
        <geom name="floor" type="plane" size="15 15 0.1" material="grid" friction="1.2 0.01 0.01"/>
        <body name="chassis" pos="0 0 0.075">
          <freejoint name="root"/>
          <geom type="box" size="0.056 0.039 0.0125" mass="0.223" rgba="0.12 0.12 0.15 1"/>
          <geom type="box" size="0.044 0.017 0.009" pos="-0.008 0 0.0215" mass="0.098" rgba="0.15 0.65 0.25 1" contype="0" conaffinity="0"/>
          {turret_xml}
          {legs_xml}
        </body>
      </worldbody>
      <actuator>{actuators_xml}</actuator>
    </mujoco>
    """
class DualChipHexapodEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_string(build_full_xml())
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(18,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self.root_qposadr = int(np.asarray(self.model.joint("root").qposadr).item())
        self.root_qveladr = int(np.asarray(self.model.joint("root").dofadr).item())
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.base_mass = float(self.model.body_mass[self.body_id])

        self.rest_pose = np.array([HIP_REST, KNEE_REST, ANKLE_REST] * 6, dtype=np.float32)
        # Pas plus courts et contrôlés pour éviter que le robot ne trébuche
        self.action_scale = np.array([0.25, 0.30, 0.30] * 6, dtype=np.float32)
        self.tripod_signs = np.array([TRIPOD_SIGN[leg] for leg, _, _, _ in LEGS], dtype=np.float32)

        self.step_count = 0
        self.max_steps = 500
        self.prev_action = np.zeros(18, dtype=np.float32)
        self.delayed_action = np.zeros(18, dtype=np.float32)

        self.cmd_vel = 1.0
        self.cmd_turn = 0.0

    def _get_obs(self):
        q_start = self.root_qposadr + 3
        v_start = self.root_qveladr + 3
        quat = self.data.qpos[q_start : q_start + 4] + self.np_random.normal(0, 0.005, 4)
        ang_vel = (self.data.qvel[v_start : v_start + 3] + self.np_random.normal(0, 0.03, 3)) * 0.2
        phase = self.data.time * 2.0 * math.pi * 1.6
        clock = np.array([math.sin(phase), math.cos(phase)], dtype=np.float32)
        uart_cmd = np.array([self.cmd_vel, self.cmd_turn], dtype=np.float32)
        return np.concatenate([quat, ang_vel, self.prev_action, clock, uart_cmd]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self.model.geom_friction = self.np_random.uniform(0.80, 1.50)
        self.model.body_mass[self.body_id] = self.base_mass + self.np_random.uniform(-0.025, 0.035)

        adr = self.root_qposadr
        self.data.qpos[adr : adr + 3] = [0.0, 0.0, 0.075]
        self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[adr + 7 : adr + 9] = [0.0, 0.0]
        self.data.qpos[adr + 9 :] = self.rest_pose
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action[:] = 0.0
        self.delayed_action[:] = 0.0
        # Verrouillé sur "marche tout droit" pour un apprentissage ultra-stable
        self.cmd_vel = 1.0
        self.cmd_turn = 0.0
        return self._get_obs(), {}

    def step(self, action):
        self.cmd_vel = 1.0
        self.cmd_turn = 0.0

        adr = self.root_qposadr
        vadr = self.root_qveladr
        x_before, y_before, _ = self.data.qpos[adr : adr + 3]
        w0, x0, y0, z0 = self.data.qpos[adr + 3 : adr + 7]
        yaw_before = math.atan2(2.0 * (w0 * z0 + x0 * y0), 1.0 - 2.0 * (y0 * y0 + z0 * z0))

        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        smoothed_action = 0.35 * self.delayed_action + 0.65 * self.prev_action
        self.delayed_action = action.copy()

        pitch_est = 2.0 * (w0 * y0 - z0 * x0)
        pan_cmd = 0.0
        tilt_cmd = float(np.clip(-pitch_est * 1.2, -0.7, 0.7))
        leg_cmds = self.rest_pose + smoothed_action * self.action_scale
        self.data.ctrl[:] = np.concatenate([[pan_cmd, tilt_cmd], leg_cmds])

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

        # Récompense : avancer tout droit (+X) sans dévier sur le côté (Y) ni pivoter
        target_fwd = 0.14
        vel_reward = 3.0 * math.exp(-15.0 * (fwd_vel - target_fwd) ** 2)
        straight_reward = 1.5 * math.exp(-4.0 * (yaw_rate ** 2)) - 0.5 * abs(float(y_after))

        # Guide de symétrie sur les 6 pattes
        phase = self.data.time * 2.0 * math.pi * 1.6
        knee_actions = smoothed_action[1::3]
        desired_lift = np.sin(phase) * self.tripod_signs * 0.5
        symmetry_reward = 0.45 * float(np.mean(knee_actions * desired_lift))

        smoothness_pen = 0.55 * float(np.mean(np.square(action - self.prev_action)))
        roll_pitch_vel = float(np.sum(np.square(self.data.qvel[vadr + 3 : vadr + 5])))
        shake_pen = 0.08 * roll_pitch_vel
        torque_pen = 0.08 * float(np.mean(np.square(self.data.actuator_force[2:] / REAL_MG90S_TORQUE)))

        reward = vel_reward + straight_reward + symmetry_reward + 0.25 - smoothness_pen - shake_pen - torque_pen
        self.prev_action = smoothed_action.copy()

        terminated = bool(float(z_after) < 0.032 or float(z_after) > 0.18)
        truncated = bool(self.step_count >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}

def make_env():
    def _init():
        return Monitor(DualChipHexapodEnv())
    return _init


def export_to_pico_micropython(ppo_model, filename="pico_brain.py"):
    params = ppo_model.policy.state_dict()
    w0 = params["mlp_extractor.policy_net.0.weight"].cpu().numpy()
    b0 = params["mlp_extractor.policy_net.0.bias"].cpu().numpy()
    w1 = params["mlp_extractor.policy_net.2.weight"].cpu().numpy()
    b1 = params["mlp_extractor.policy_net.2.bias"].cpu().numpy()
    w2 = params["action_net.weight"].cpu().numpy()
    b2 = params["action_net.bias"].cpu().numpy()

    def fmt_mat(m):
        return "[" + ",\n ".join("[" + ",".join(f"{x:.4f}" for x in row) + "]" for row in m) + "]"

    def fmt_vec(v):
        return "[" + ",".join(f"{x:.4f}" for x in v) + "]"

    code = f'''# AUTO-GENERATED NEURAL NETWORK BRAIN FOR RASPBERRY PI PICO 2 W (50 Hz)
import math

W0 = {fmt_mat(w0)}
B0 = {fmt_vec(b0)}
W1 = {fmt_mat(w1)}
B1 = {fmt_vec(b1)}
W2 = {fmt_mat(w2)}
B2 = {fmt_vec(b2)}

def _dense_tanh(x, W, b):
    out = []
    for i in range(len(b)):
        s = b[i]
        row = W[i]
        for j in range(len(x)):
            s += row[j] * x[j]
        out.append(math.tanh(s))
    return out

def _dense_linear(x, W, b):
    out = []
    for i in range(len(b)):
        s = b[i]
        row = W[i]
        for j in range(len(x)):
            s += row[j] * x[j]
        out.append(max(-1.0, min(1.0, s)))
    return out

def predict_action(obs):
    h0 = _dense_tanh(obs, W0, B0)
    h1 = _dense_tanh(h0, W1, B1)
    return _dense_linear(h1, W2, B2)
'''
    with open(filename, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"--> Exported Pico 2 W MicroPython brain to '{filename}' ({os.path.getsize(filename)/1024:.1f} KB)!")


if __name__ == "__main__":
    NUM_ENVS = 12
    MODEL_PATH = "hexapod_dual_chip_ppo"

    print(f"\n--- TRAINING DUAL-CHIP HEXAPOD BRAIN ({NUM_ENVS} PARALLEL CORES) ---")
    vec_env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])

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
    model.learn(total_timesteps=800_000)
    model.save(MODEL_PATH)
    vec_env.close()

    export_to_pico_micropython(model, "pico_brain.py")

    demo_env = DualChipHexapodEnv()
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
