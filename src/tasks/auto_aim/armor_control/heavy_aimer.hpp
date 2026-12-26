#pragma once

#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/base/common.hpp"

#include <yaml-cpp/node/node.h>

#include <memory>
#include <utility>

namespace awakening::auto_aim {

enum class HeavyAimStrategy {
    SingleOrCenter,
    CenterOnly,
};

enum class CenterAxisZMode {
    Auto,
    Mean,
    Pair,
    LowerPair,
    Both,
};

struct HeavyAimDebugInfo {
    bool valid = false;
    bool enabled = false;
    bool center_mode_active = false;
    bool spinning = false;
    bool gate_active = false;
    bool gate_ready = false;
    bool armor_hit_window = false;
    bool facing_window = false;
    double strategy_transfer_elapsed_s = 0.0;
    double control_yaw_rad = 0.0;
    double control_pitch_rad = 0.0;
    double center_yaw_rad = 0.0;
    double center_pitch_rad = 0.0;
    double armor_cmd_yaw_rad = 0.0;
    double armor_cmd_pitch_rad = 0.0;
    double enable_yaw_rad = 0.0;
    double enable_pitch_rad = 0.0;
    double fire_delay_s = 0.0;
    double fly_time_s = 0.0;
};

class HeavyAimer {
public:
    explicit HeavyAimer(const YAML::Node& config);
    ~HeavyAimer() noexcept;
    HeavyAimer(const HeavyAimer&) = delete;
    HeavyAimer& operator=(const HeavyAimer&) = delete;
    HeavyAimer(HeavyAimer&&) noexcept;
    HeavyAimer& operator=(HeavyAimer&&) noexcept;

    [[nodiscard]] GimbalCmd
    aim(const ArmorTarget& target,
        double bullet_speed,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        const TimePoint& now = Clock::now());

    void reset();
    [[nodiscard]] std::pair<double, double> get_yaw_pitch_offset() const;
    void set_operator_offset(std::pair<double, double> offset);
    [[nodiscard]] bool is_center_mode_active() const noexcept;
    [[nodiscard]] bool enabled() const noexcept;
    [[nodiscard]] HeavyAimStrategy strategy() const noexcept;
    [[nodiscard]] CenterAxisZMode center_z_mode() const noexcept;
    [[nodiscard]] HeavyAimDebugInfo get_debug_info() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] const char* heavy_aim_strategy_name(HeavyAimStrategy strategy) noexcept;
[[nodiscard]] const char* center_axis_z_mode_name(CenterAxisZMode mode) noexcept;

} // namespace awakening::auto_aim
