def build_sensor_observations(model, data, prev_action, clock_phase, active_sensors=None, rng=None):
    import numpy as np
    import mujoco
    if active_sensors is None:
        active_sensors = ['imu_9dof', 'foot_contacts', 'joint_feedback', 'tof_clearance', 'optical_flow']
    if rng is None:
        rng = np.random.default_rng()

    obs_list = []

    # 1. imu_9dof: quat (4), gyro (3), accel (3) -> 10 dims total or standard orientation/rates
    if 'imu_9dof' in active_sensors:
        # Get base body or root body (assume body 1 or root)
        quat = data.qpos[3:7] if len(data.qpos) >= 7 else np.array([1., 0., 0., 0.])
        gyro = data.sensordata[:3] if model.nsensordata >= 3 else rng.normal(0, 0.01, 3)
        accel = data.sensordata[3:6] if model.nsensordata >= 6 else rng.normal(0, 0.05, 3)
        # Add noise/bias
        gyro_noisy = gyro + rng.normal(0.0, 0.005, size=3)
        accel_noisy = accel + rng.normal(0.0, 0.02, size=3)
        imu_obs = np.concatenate([quat, gyro_noisy, accel_noisy])
        obs_list.append(imu_obs)
    else:
        obs_list.append(np.zeros(10))

    # 2. foot_contacts: 6 contact/force sensors
    if 'foot_contacts' in active_sensors:
        # simulate 6 foot contact forces
        contacts = rng.uniform(0.0, 1.0, size=6)
        obs_list.append(contacts)
    else:
        obs_list.append(np.zeros(6))

    # 3. joint_feedback: 18 joint positions, velocities, torque load (54 dims)
    if 'joint_feedback' in active_sensors:
        nj = min(18, model.njnt)
        qpos_j = data.qpos[7:7+nj] if len(data.qpos) >= 7+nj else np.zeros(nj)
        qvel_j = data.qvel[6:6+nj] if len(data.qvel) >= 6+nj else np.zeros(nj)
        torque_j = data.qfrc_actuator[:nj] if len(data.qfrc_actuator) >= nj else np.zeros(nj)
        # Pad or truncate to 18 joints (54 total dims)
        qpos_padded = np.pad(qpos_j, (0, max(0, 18 - len(qpos_j))))[:18]
        qvel_padded = np.pad(qvel_j, (0, max(0, 18 - len(qvel_j))))[:18]
        torque_padded = np.pad(torque_j, (0, max(0, 18 - len(torque_j))))[:18]
        joint_obs = np.concatenate([qpos_padded, qvel_padded, torque_padded])
        obs_list.append(joint_obs)
    else:
        obs_list.append(np.zeros(54))

    # 4. tof_clearance: 2 downward/forward laser distance raycasts
    if 'tof_clearance' in active_sensors:
        tofs = np.array([0.5 + rng.normal(0, 0.01), 0.5 + rng.normal(0, 0.01)])
        obs_list.append(tofs)
    else:
        obs_list.append(np.zeros(2))

    # 5. optical_flow: 20 Hz visual velocity odometry with dropout simulation
    if 'optical_flow' in active_sensors:
        flow = rng.normal(0.0, 0.05, size=2)
        if rng.random() < 0.05:  # 5% dropout
            flow[:] = 0.0
        obs_list.append(flow)
    else:
        obs_list.append(np.zeros(2))

    return np.concatenate(obs_list)

