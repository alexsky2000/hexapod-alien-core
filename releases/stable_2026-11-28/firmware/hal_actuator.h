#pragma once
#include <cstdint>

namespace robot::hal {

struct JointCommand {
    uint8_t joint_id;
    float position_rad;
    float velocity_rad_s;
    float torque_nm;
};

struct SafetyLimits {
    float max_pos_rad;
    float min_pos_rad;
    float max_vel_rad_s;
    float max_torque_nm;
    uint32_t watchdog_timeout_ms;
};

class IActuatorBus {
public:
    virtual ~IActuatorBus() = default;
    virtual bool init(const SafetyLimits& limits) = 0;
    virtual bool setJointTarget(const JointCommand& cmd, uint32_t now_ms) = 0;
    virtual void emergencyStop(const char* reason) = 0;
};

} // namespace robot::hal
