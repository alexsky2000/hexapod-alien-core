#include "hal_actuator.h"
#include <algorithm>
#include <cmath>

namespace robot::hal {

class Mg90sPico2WDriver final : public IActuatorBus {
public:
    bool init(const SafetyLimits& limits) override {
        limits_ = limits;
        last_cmd_ms_ = 0;
        active_ = true;
        return true;
    }

    bool setJointTarget(const JointCommand& cmd, uint32_t now_ms) override {
        if (!active_ || cmd.joint_id >= 18) return false;
        if (last_cmd_ms_ > 0 && (now_ms - last_cmd_ms_) > limits_.watchdog_timeout_ms) {
            emergencyStop("watchdog_timeout");
            return false;
        }
        const float pos = std::clamp(cmd.position_rad, limits_.min_pos_rad, limits_.max_pos_rad);
        const float vel = std::clamp(std::fabs(cmd.velocity_rad_s), 0.0f, limits_.max_vel_rad_s);
        const float tau = std::clamp(std::fabs(cmd.torque_nm), 0.0f, limits_.max_torque_nm);
        // TODO: Map clamped SI targets (pos, vel, tau) to staggered 50Hz PWM pulse widths
        (void)pos; (void)vel; (void)tau;
        last_cmd_ms_ = now_ms;
        return true;
    }

    void emergencyStop(const char* reason) override {
        active_ = false;
        (void)reason;
    }

private:
    SafetyLimits limits_{};
    uint32_t last_cmd_ms_ = 0;
    bool active_ = false;
};

} // namespace robot::hal
