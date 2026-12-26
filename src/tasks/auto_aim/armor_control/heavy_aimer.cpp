#include "tasks/auto_aim/armor_control/heavy_aimer.hpp"

#include "angles.h"
#include "tasks/base/ballistic_trajectory.hpp"
#include "utils/utils.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace awakening::auto_aim {
namespace {

    template<typename T>
    T yaml_value(const YAML::Node& node, const char* key, T fallback) {
        if (!node || !node[key]) {
            return fallback;
        }
        return node[key].as<T>();
    }

    void require_finite(double value, const char* name) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string("heavy_aimer: ") + name + " must be finite");
        }
    }

    void require_positive(double value, const char* name) {
        require_finite(value, name);
        if (value <= 0.0) {
            throw std::invalid_argument(std::string("heavy_aimer: ") + name + " must be positive");
        }
    }

    void require_non_negative(double value, const char* name) {
        require_finite(value, name);
        if (value < 0.0) {
            throw std::invalid_argument(std::string("heavy_aimer: ") + name + " must be >= 0");
        }
    }

    double shortest(double from, double to) noexcept {
        return angles::shortest_angular_distance(from, to);
    }

    double xy_distance(const Vec3& v) noexcept {
        return std::hypot(v.x(), v.y());
    }

} // namespace

struct HeavyAimer::Impl {
    struct Params {
        bool enable = false;
        HeavyAimStrategy strategy = HeavyAimStrategy::SingleOrCenter;
        CenterAxisZMode center_z_mode = CenterAxisZMode::Auto;
        double high_low_z_thresh = -1.0;
        double lower_pair_hysteresis_m = 0.01;
        double base_yaw_offset_rad = 0.0;
        double base_pitch_offset_rad = 0.0;
        double prediction_delay_s = 0.0;
        double center_fire_delay_s = 0.03;
        double fire_delay_spread_s = 0.0;
        double max_armor_angle_rad = angles::from_degrees(35.0);
        double shooting_range_h = 0.12;
        double shooting_range_w_small = 0.12;
        double shooting_range_w_large = 0.24;
        double min_enable_yaw_rad = angles::from_degrees(0.25);
        double min_enable_pitch_rad = angles::from_degrees(0.25);
        bool fire_gate_enable = true;
        double fire_gate_yaw_enter_rad = angles::from_degrees(1.0);
        double fire_gate_yaw_exit_rad = angles::from_degrees(1.5);
        double fire_gate_hold_s = 0.015;
        double cmd_lpf_tau_s = 0.02;
        double cmd_deadband_rad = 0.0;
        double cmd_rate_limit_dps = 90.0;
        double yaw_gate_hold_s = 0.0;
        double yaw_gate_median_window_s = 0.0;
        double reset_gap_s = 0.25;
        double spin_enter_vyaw = 0.8;
        double spin_exit_vyaw = 0.4;
        double strategy_transfer_time_s = 0.15;
        double single_lock_switch_margin_rad = angles::from_degrees(10.0);

        void load(const YAML::Node& config) {
            enable = yaml_value<bool>(config, "enable", false);

            const std::string strategy_name =
                yaml_value<std::string>(config, "strategy", "single_or_center");
            if (strategy_name == "single_or_center") {
                strategy = HeavyAimStrategy::SingleOrCenter;
            } else if (strategy_name == "center_only") {
                strategy = HeavyAimStrategy::CenterOnly;
            } else {
                throw std::invalid_argument(
                    "heavy_aimer: strategy must be single_or_center or center_only"
                );
            }

            const std::string center_mode_name =
                yaml_value<std::string>(config, "center_z_mode", "auto");
            if (center_mode_name == "auto") {
                center_z_mode = CenterAxisZMode::Auto;
            } else if (center_mode_name == "mean") {
                center_z_mode = CenterAxisZMode::Mean;
            } else if (center_mode_name == "pair") {
                center_z_mode = CenterAxisZMode::Pair;
            } else if (center_mode_name == "lower_pair") {
                center_z_mode = CenterAxisZMode::LowerPair;
            } else if (center_mode_name == "both") {
                center_z_mode = CenterAxisZMode::Both;
            } else {
                throw std::invalid_argument(
                    "heavy_aimer: center_z_mode must be auto, mean, pair, lower_pair, or both"
                );
            }

            high_low_z_thresh = yaml_value<double>(config, "high_low_z_thresh", -1.0);
            lower_pair_hysteresis_m = yaml_value<double>(config, "lower_pair_hysteresis_m", 0.01);
            base_yaw_offset_rad =
                angles::from_degrees(yaml_value<double>(config, "base_yaw_offset", 0.0));
            base_pitch_offset_rad =
                angles::from_degrees(yaml_value<double>(config, "base_pitch_offset", 0.0));
            prediction_delay_s = yaml_value<double>(config, "prediction_delay", 0.0);
            center_fire_delay_s = yaml_value<double>(config, "center_fire_delay", 0.03);
            fire_delay_spread_s = yaml_value<double>(config, "fire_delay_spread", 0.0);
            max_armor_angle_rad =
                angles::from_degrees(yaml_value<double>(config, "max_armor_angle_deg", 35.0));
            shooting_range_h = yaml_value<double>(config, "shooting_range_h", 0.12);
            shooting_range_w_small = yaml_value<double>(config, "shooting_range_w_small", 0.12);
            shooting_range_w_large = yaml_value<double>(config, "shooting_range_w_large", 0.24);
            min_enable_yaw_rad =
                angles::from_degrees(yaml_value<double>(config, "min_enable_yaw_deg", 0.25));
            min_enable_pitch_rad =
                angles::from_degrees(yaml_value<double>(config, "min_enable_pitch_deg", 0.25));
            fire_gate_enable = yaml_value<bool>(config, "fire_gate_enable", true);
            fire_gate_yaw_enter_rad =
                angles::from_degrees(yaml_value<double>(config, "fire_gate_yaw_enter_deg", 1.0));
            fire_gate_yaw_exit_rad =
                angles::from_degrees(yaml_value<double>(config, "fire_gate_yaw_exit_deg", 1.5));
            fire_gate_hold_s = yaml_value<double>(config, "fire_gate_hold_ms", 15.0) * 1e-3;
            cmd_lpf_tau_s = yaml_value<double>(config, "cmd_lpf_tau_s", 0.02);
            cmd_deadband_rad =
                angles::from_degrees(yaml_value<double>(config, "cmd_deadband_deg", 0.0));
            cmd_rate_limit_dps = yaml_value<double>(config, "cmd_rate_limit_dps", 90.0);
            yaw_gate_hold_s =
                yaml_value<double>(config, "yaw_gate_hold_ms", 0.0) * 1e-3;
            yaw_gate_median_window_s =
                yaml_value<double>(config, "yaw_gate_median_window_ms", 0.0) * 1e-3;
            reset_gap_s = yaml_value<double>(config, "reset_gap_s", 0.25);
            spin_enter_vyaw = yaml_value<double>(config, "spin_enter_vyaw", 0.8);
            spin_exit_vyaw = yaml_value<double>(config, "spin_exit_vyaw", 0.4);
            strategy_transfer_time_s = yaml_value<double>(config, "strategy_transfer_time_s", 0.15);
            single_lock_switch_margin_rad = angles::from_degrees(
                yaml_value<double>(config, "single_lock_switch_margin_deg", 10.0)
            );

            require_finite(high_low_z_thresh, "high_low_z_thresh");
            require_non_negative(lower_pair_hysteresis_m, "lower_pair_hysteresis_m");
            require_non_negative(prediction_delay_s, "prediction_delay");
            require_non_negative(center_fire_delay_s, "center_fire_delay");
            require_non_negative(fire_delay_spread_s, "fire_delay_spread");
            if (fire_delay_spread_s > prediction_delay_s + center_fire_delay_s) {
                throw std::invalid_argument(
                    "heavy_aimer: fire_delay_spread exceeds prediction_delay + center_fire_delay"
                );
            }
            if (max_armor_angle_rad <= 0.0 || max_armor_angle_rad >= std::numbers::pi / 2.0) {
                throw std::invalid_argument("heavy_aimer: max_armor_angle_deg must be in (0, 90)");
            }
            require_positive(shooting_range_h, "shooting_range_h");
            require_positive(shooting_range_w_small, "shooting_range_w_small");
            require_positive(shooting_range_w_large, "shooting_range_w_large");
            require_non_negative(min_enable_yaw_rad, "min_enable_yaw_deg");
            require_non_negative(min_enable_pitch_rad, "min_enable_pitch_deg");
            require_non_negative(fire_gate_yaw_enter_rad, "fire_gate_yaw_enter_deg");
            require_non_negative(fire_gate_yaw_exit_rad, "fire_gate_yaw_exit_deg");
            if (fire_gate_yaw_exit_rad < fire_gate_yaw_enter_rad) {
                throw std::invalid_argument(
                    "heavy_aimer: fire_gate_yaw_exit_deg must be >= fire_gate_yaw_enter_deg"
                );
            }
            require_non_negative(fire_gate_hold_s, "fire_gate_hold_ms");
            require_finite(cmd_lpf_tau_s, "cmd_lpf_tau_s");
            require_finite(cmd_deadband_rad, "cmd_deadband_deg");
            require_finite(cmd_rate_limit_dps, "cmd_rate_limit_dps");
            require_non_negative(yaw_gate_hold_s, "yaw_gate_hold_ms");
            require_non_negative(yaw_gate_median_window_s, "yaw_gate_median_window_ms");
            require_positive(reset_gap_s, "reset_gap_s");
            require_non_negative(spin_enter_vyaw, "spin_enter_vyaw");
            require_non_negative(spin_exit_vyaw, "spin_exit_vyaw");
            if (spin_enter_vyaw <= spin_exit_vyaw) {
                throw std::invalid_argument(
                    "heavy_aimer: spin_enter_vyaw must be greater than spin_exit_vyaw"
                );
            }
            require_non_negative(strategy_transfer_time_s, "strategy_transfer_time_s");
            require_non_negative(single_lock_switch_margin_rad, "single_lock_switch_margin_deg");
        }
    };

    struct ControlSolution {
        bool valid = false;
        double yaw_rad = 0.0;
        double pitch_rad = 0.0;
        Vec3 point_in_odom = Vec3::Zero();
    };

    struct AimSolution {
        bool valid = false;
        double fly_time_s = 0.0;
        ControlSolution control;
        ArmorTarget impact_target;
    };

    struct ArmorHitEval {
        bool valid = false;
        bool facing = false;
        bool hit = false;
        int id = -1;
        double incidence_rad = std::numbers::pi;
        double yaw_rad = 0.0;
        double pitch_rad = 0.0;
        double enable_yaw_rad = 0.0;
        double enable_pitch_rad = 0.0;
        ISO3 pose = ISO3::Identity();
    };

    explicit Impl(const YAML::Node& config):
        params(),
        ballistic_trajectory(make_ballistic(config)) {
        params.load(config);
    }

    static BallisticTrajectory make_ballistic(const YAML::Node& config) {
        YAML::Node ballistic;
        if (config && config["ballistic_trajectory"]) {
            ballistic = config["ballistic_trajectory"];
        } else {
            ballistic = YAML::Node(YAML::NodeType::Map);
        }
        if (!ballistic["gravity"]) {
            ballistic["gravity"] = 9.8;
        }
        if (!ballistic["resistance"]) {
            ballistic["resistance"] = 0.001;
        }
        return BallisticTrajectory(ballistic);
    }

    ArmorTarget predict_target(const ArmorTarget& target, double dt_s) const {
        auto prediction = target.fast_copy_without_ekf();
        const int old_this_id = prediction.this_id;
        const ArmorClass armor_class = prediction.target_number;
        prediction.set_target_state([dt_s, armor_class](armor_point_motion_model::State& state) {
            state.predict(dt_s, armor_class);
        });
        prediction.this_id = old_this_id;
        return prediction;
    }

    ArmorTarget
    predict_from_now(const ArmorTarget& target, double future_s, const TimePoint& now) const {
        const double age_s =
            std::chrono::duration<double>(now - target.get_target_state().timestamp).count();
        return predict_target(target, age_s + future_s);
    }

    struct CenterPoint {
        bool valid = false;
        Vec3 point_in_odom = Vec3::Zero();
        double radius = 0.0;
        double z = 0.0;
    };

    int resolve_active_pair(const ArmorTarget& target) {
        if (params.center_z_mode != CenterAxisZMode::LowerPair
            || armor_num_by_armor_class(target.target_number) != 4)
        {
            locked_lower_pair_ = -1;
            return -1;
        }
        const auto armors = target.get_target_state().get_armors_pose(target.target_number);
        if (armors.size() < 4) {
            locked_lower_pair_ = -1;
            return -1;
        }
        const double z_pair0 = 0.5 * (armors[0].translation().z() + armors[2].translation().z());
        const double z_pair1 = 0.5 * (armors[1].translation().z() + armors[3].translation().z());
        const double dz = z_pair1 - z_pair0;
        if (locked_lower_pair_ < 0) {
            locked_lower_pair_ = (dz < 0.0) ? 1 : 0;
        } else if (locked_lower_pair_ == 0 && dz < -params.lower_pair_hysteresis_m) {
            locked_lower_pair_ = 1;
        } else if (locked_lower_pair_ == 1 && dz > params.lower_pair_hysteresis_m) {
            locked_lower_pair_ = 0;
        }
        return locked_lower_pair_;
    }

    CenterPoint center_point(
        const armor_point_motion_model::State& state,
        ArmorClass armor_class,
        const ISO3& shoot_in_gimbal_odom,
        int active_pair = -1
    ) const {
        const Vec3 center = state.pos();
        const Vec3 shoot = shoot_in_gimbal_odom.translation();

        Vec3 axis_center = center;
        double radius = 0.0;
        double z_ref = center.z();

        if (armor_class == ArmorClass::OUTPOST) {
            radius = armor_point_motion_model::OUTPOST_R;
            z_ref = center.z() + (state.outpost01DZ() + state.outpost02DZ()) / 3.0;
        } else if (armor_class == ArmorClass::BASE) {
            radius = 0.0;
            z_ref = center.z();
        } else if (armor_num_by_armor_class(armor_class) == 4) {
            const auto armors = state.get_armors_pose(armor_class);
            int pair = active_pair;
            if (params.center_z_mode == CenterAxisZMode::Both) {
                // both: 不锁死低板对，按当前/预测时刻最正对射手的那块板选所属板对。
                // 两对是 0/2 与 1/3，各自取这对中心 z；yaw 仍是共同旋转中心方向。
                double best_incidence = std::numeric_limits<double>::infinity();
                int best_pair = 0;
                for (int candidate = 0; candidate < 2; ++candidate) {
                    double pair_incidence = std::numeric_limits<double>::infinity();
                    for (int id: { candidate, candidate + 2 }) {
                        if (id >= static_cast<int>(armors.size())) {
                            continue;
                        }
                        const Vec3 armor_from_shoot = armors[id].translation() - shoot;
                        const double bearing =
                            std::atan2(armor_from_shoot.y(), armor_from_shoot.x());
                        const double armor_yaw =
                            std::atan2(armors[id].linear()(1, 0), armors[id].linear()(0, 0));
                        const double incidence = std::abs(shortest(bearing, armor_yaw));
                        pair_incidence = std::min(pair_incidence, incidence);
                    }
                    if (pair_incidence < best_incidence) {
                        best_incidence = pair_incidence;
                        best_pair = candidate;
                    }
                }
                pair = best_pair;
            }
            if (pair >= 0) {
                const int p0 = pair;
                const int p2 = pair + 2;
                const Vec3 pair_center =
                    0.5 * (armors[p0].translation() + armors[p2].translation());
                // yaw 只跟踪 EKF 车体中心的 xy；板对中心只提供 pitch 用的高度。
                // pair_center 的 xy 会随 EKF 姿态/高度估计旋转，直接用于 yaw 会造成车中心 yaw 摆动。
                axis_center = center;
                axis_center.z() = pair_center.z();
                radius = (pair == 0) ? state.r1() : state.r2();
                z_ref = pair_center.z();
            } else {
                const double h = state.h();
                const double threshold = params.high_low_z_thresh > 0.0
                    ? params.high_low_z_thresh
                    : 0.5 * params.shooting_range_h;

                bool use_pair = params.center_z_mode == CenterAxisZMode::Pair;
                if (params.center_z_mode == CenterAxisZMode::Auto) {
                    use_pair = std::abs(h) > threshold;
                }

                if (use_pair) {
                    radius = state.r1();
                    z_ref = center.z();
                } else {
                    radius = 0.5 * (state.r1() + state.r2());
                    z_ref = center.z() + 0.5 * h;
                }
            }
        } else {
            radius = state.r1();
            z_ref = center.z();
        }

        const Vec3 center_from_shoot = axis_center - shoot;
        const double distance_xy = xy_distance(center_from_shoot);
        const double center_yaw = std::atan2(center_from_shoot.y(), center_from_shoot.x());
        const double d_front = distance_xy - radius;
        if (d_front <= 0.1) {
            return {};
        }

        const Vec3 point(
            shoot.x() + d_front * std::cos(center_yaw),
            shoot.y() + d_front * std::sin(center_yaw),
            z_ref
        );
        return { .valid = true, .point_in_odom = point, .radius = radius, .z = z_ref };
    }

    ControlSolution control_point(
        const Vec3& point_in_odom,
        double ballistic_pitch_rad,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom
    ) const {
        ControlSolution control;
        const Vec3 point_from_shoot = point_in_odom - shoot_in_gimbal_odom.translation();
        if (xy_distance(point_from_shoot) < 1e-6) {
            return control;
        }

        const auto [yaw_offset, pitch_offset] = get_yaw_pitch_offset();
        const double desired_control_yaw = std::atan2(point_from_shoot.y(), point_from_shoot.x());
        const Mat3 desired_shoot = utils::rpy2matrix(Vec3(
            0.0,
            ballistic_pitch_rad + pitch_offset,
            angles::normalize_angle(desired_control_yaw + yaw_offset)
        ));
        const Mat3 R_gimbal_shoot =
            gimbal_in_gimbal_odom.linear().transpose() * shoot_in_gimbal_odom.linear();
        const Mat3 desired_gimbal = desired_shoot * R_gimbal_shoot.transpose();
        const Vec3 rpy = utils::matrix2rpy<double>(desired_gimbal, utils::RPYOrder::ZYX);

        control.valid = true;
        control.yaw_rad = angles::normalize_angle(rpy[2]);
        control.pitch_rad = rpy[1];
        control.point_in_odom = point_in_odom;
        return control;
    }

    std::optional<ControlSolution> control_to_point(
        const Vec3& point_in_odom,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        double bullet_speed
    ) const {
        const Vec3 point_from_shoot = point_in_odom - shoot_in_gimbal_odom.translation();
        const auto solution =
            ballistic_trajectory.solve_pitch_and_flytime(point_from_shoot, bullet_speed);
        if (!solution) {
            return std::nullopt;
        }
        return control_point(
            point_in_odom,
            solution->first,
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom
        );
    }

    AimSolution solve_center_aim(
        const ArmorTarget& target,
        double bullet_speed,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        const TimePoint& now,
        int active_pair = -1
    ) const {
        AimSolution result;
        auto current_target = predict_from_now(target, 0.0, now);
        auto center = center_point(
            current_target.get_target_state(),
            target.target_number,
            shoot_in_gimbal_odom,
            active_pair
        );
        if (!center.valid) {
            return result;
        }

        const Vec3 current_from_shoot = center.point_in_odom - shoot_in_gimbal_odom.translation();
        const auto initial =
            ballistic_trajectory.solve_pitch_and_flytime(current_from_shoot, bullet_speed);
        if (!initial) {
            return result;
        }

        double fly_time = initial->second;
        double ballistic_pitch = initial->first;
        ArmorTarget impact_target = current_target;

        const double fire_delay = params.prediction_delay_s + params.center_fire_delay_s;
        for (int iter = 0; iter < 10; ++iter) {
            impact_target = predict_from_now(target, fly_time + fire_delay, now);
            center = center_point(
                impact_target.get_target_state(),
                target.target_number,
                shoot_in_gimbal_odom,
                active_pair
            );
            if (!center.valid) {
                return result;
            }

            const Vec3 point_from_shoot = center.point_in_odom - shoot_in_gimbal_odom.translation();
            const auto next =
                ballistic_trajectory.solve_pitch_and_flytime(point_from_shoot, bullet_speed);
            if (!next) {
                return result;
            }
            ballistic_pitch = next->first;
            const double next_fly_time = next->second;
            const bool converged = std::abs(next_fly_time - fly_time) < 1e-3;
            fly_time = next_fly_time;
            if (converged) {
                break;
            }
        }

        impact_target = predict_from_now(target, fly_time + fire_delay, now);
        center = center_point(
            impact_target.get_target_state(),
            target.target_number,
            shoot_in_gimbal_odom,
            active_pair
        );
        if (!center.valid) {
            return result;
        }
        const Vec3 final_from_shoot = center.point_in_odom - shoot_in_gimbal_odom.translation();
        const auto final_solution =
            ballistic_trajectory.solve_pitch_and_flytime(final_from_shoot, bullet_speed);
        if (!final_solution) {
            return result;
        }
        fly_time = final_solution->second;
        ballistic_pitch = final_solution->first;

        result.control = control_point(
            center.point_in_odom,
            ballistic_pitch,
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom
        );
        result.valid = result.control.valid;
        result.fly_time_s = fly_time;
        result.impact_target = std::move(impact_target);
        return result;
    }

    int best_facing_armor(
        const ArmorTarget& target,
        const ISO3& shoot_in_gimbal_odom,
        int active_pair = -1
    ) const {
        const auto armors = target.get_target_state().get_armors_pose(target.target_number);
        const Vec3 shoot = shoot_in_gimbal_odom.translation();
        int best_id = -1;
        double best_incidence = std::numeric_limits<double>::infinity();
        for (int id = 0; id < static_cast<int>(armors.size()); ++id) {
            if (active_pair >= 0 && (id & 1) != active_pair) {
                continue;
            }
            const Vec3 armor_from_shoot = armors[id].translation() - shoot;
            const double bearing = std::atan2(armor_from_shoot.y(), armor_from_shoot.x());
            const double armor_yaw =
                std::atan2(armors[id].linear()(1, 0), armors[id].linear()(0, 0));
            const double incidence = std::abs(shortest(bearing, armor_yaw));
            if (incidence < best_incidence) {
                best_incidence = incidence;
                best_id = id;
            }
        }
        return best_id;
    }

    int select_single_armor(
        const ArmorTarget& target,
        const ISO3& shoot_in_gimbal_odom,
        int active_pair = -1
    ) {
        const int best_id = best_facing_armor(target, shoot_in_gimbal_odom, active_pair);
        if (best_id < 0) {
            last_single_lock_id_ = -1;
            return -1;
        }

        const auto armors = target.get_target_state().get_armors_pose(target.target_number);
        auto incidence_of = [&](int id) {
            const Vec3 shoot = shoot_in_gimbal_odom.translation();
            const Vec3 armor_from_shoot = armors[id].translation() - shoot;
            const double bearing = std::atan2(armor_from_shoot.y(), armor_from_shoot.x());
            const double armor_yaw =
                std::atan2(armors[id].linear()(1, 0), armors[id].linear()(0, 0));
            return std::abs(shortest(bearing, armor_yaw));
        };

        int selected = best_id;
        const bool lock_allowed =
            last_single_lock_id_ >= 0 && last_single_lock_id_ < static_cast<int>(armors.size())
            && (active_pair < 0 || (last_single_lock_id_ & 1) == active_pair);
        if (lock_allowed) {
            const double held_incidence = incidence_of(last_single_lock_id_);
            const double best_incidence = incidence_of(best_id);
            if (held_incidence < params.max_armor_angle_rad
                && held_incidence <= best_incidence + params.single_lock_switch_margin_rad)
            {
                selected = last_single_lock_id_;
            }
        }
        last_single_lock_id_ = selected;
        return selected;
    }

    AimSolution solve_single_aim(
        const ArmorTarget& target,
        int selected_id,
        double bullet_speed,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        const TimePoint& now
    ) const {
        AimSolution result;
        if (selected_id < 0) {
            return result;
        }

        auto current_target = predict_from_now(target, 0.0, now);
        const auto current_armors =
            current_target.get_target_state().get_armors_pose(target.target_number);
        if (selected_id >= static_cast<int>(current_armors.size())) {
            return result;
        }

        const Vec3 current_from_shoot =
            current_armors[selected_id].translation() - shoot_in_gimbal_odom.translation();
        const auto initial =
            ballistic_trajectory.solve_pitch_and_flytime(current_from_shoot, bullet_speed);
        if (!initial) {
            return result;
        }

        double fly_time = initial->second;
        double ballistic_pitch = initial->first;
        ArmorTarget impact_target = current_target;
        const double fire_delay = params.prediction_delay_s + params.center_fire_delay_s;

        for (int iter = 0; iter < 10; ++iter) {
            impact_target = predict_from_now(target, fly_time + fire_delay, now);
            const auto armors =
                impact_target.get_target_state().get_armors_pose(target.target_number);
            if (selected_id >= static_cast<int>(armors.size())) {
                return result;
            }
            const Vec3 point = armors[selected_id].translation();
            const Vec3 point_from_shoot = point - shoot_in_gimbal_odom.translation();
            const auto next =
                ballistic_trajectory.solve_pitch_and_flytime(point_from_shoot, bullet_speed);
            if (!next) {
                return result;
            }
            ballistic_pitch = next->first;
            const double next_fly_time = next->second;
            const bool converged = std::abs(next_fly_time - fly_time) < 1e-3;
            fly_time = next_fly_time;
            if (converged) {
                break;
            }
        }

        impact_target = predict_from_now(target, fly_time + fire_delay, now);
        const auto armors = impact_target.get_target_state().get_armors_pose(target.target_number);
        if (selected_id >= static_cast<int>(armors.size())) {
            return result;
        }
        const Vec3 final_point = armors[selected_id].translation();
        const Vec3 final_from_shoot = final_point - shoot_in_gimbal_odom.translation();
        const auto final_solution =
            ballistic_trajectory.solve_pitch_and_flytime(final_from_shoot, bullet_speed);
        if (!final_solution) {
            return result;
        }

        result.control = control_point(
            final_point,
            final_solution->first,
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom
        );
        result.valid = result.control.valid;
        result.fly_time_s = final_solution->second;
        result.impact_target = std::move(impact_target);
        return result;
    }

    std::pair<double, double> angular_half_widths(
        const ISO3& armor_pose,
        const ArmorClass armor_class,
        const ISO3& shoot_in_gimbal_odom
    ) const {
        const Vec3 shoot = shoot_in_gimbal_odom.translation();
        const double half_w = 0.5
            * (armor_class == ArmorClass::NO1 ? params.shooting_range_w_large
                                              : params.shooting_range_w_small);
        const double half_h = 0.5 * params.shooting_range_h;
        const Vec3 center_from_shoot = armor_pose.translation() - shoot;
        const double center_distance = center_from_shoot.norm();
        if (center_distance < 1e-6) {
            return { params.min_enable_yaw_rad, params.min_enable_pitch_rad };
        }

        const double center_yaw = std::atan2(center_from_shoot.y(), center_from_shoot.x());
        const double center_pitch = std::atan2(
            center_from_shoot.z(),
            std::hypot(center_from_shoot.x(), center_from_shoot.y())
        );
        const std::array<Vec3, 4> local_corners = {
            Vec3(0.0, -half_w, -half_h),
            Vec3(0.0, half_w, -half_h),
            Vec3(0.0, -half_w, half_h),
            Vec3(0.0, half_w, half_h),
        };

        double yaw_half_width = std::numeric_limits<double>::infinity();
        double pitch_half_width = std::numeric_limits<double>::infinity();
        for (const Vec3& local: local_corners) {
            const Vec3 corner_from_shoot = armor_pose * local - shoot;
            const double corner_yaw = std::atan2(corner_from_shoot.y(), corner_from_shoot.x());
            const double corner_pitch = std::atan2(
                corner_from_shoot.z(),
                std::hypot(corner_from_shoot.x(), corner_from_shoot.y())
            );
            yaw_half_width = std::min(yaw_half_width, std::abs(shortest(center_yaw, corner_yaw)));
            pitch_half_width =
                std::min(pitch_half_width, std::abs(shortest(center_pitch, corner_pitch)));
        }
        return {
            std::max(yaw_half_width, params.min_enable_yaw_rad),
            std::max(pitch_half_width, params.min_enable_pitch_rad),
        };
    }

    ArmorHitEval evaluate_armor(
        int id,
        const ISO3& armor_pose,
        const ArmorTarget& target,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        double bullet_speed,
        double control_yaw_rad,
        double control_pitch_rad,
        double actual_gimbal_yaw_rad,
        bool gate_ready
    ) const {
        ArmorHitEval eval;
        eval.id = id;
        eval.pose = armor_pose;
        const Vec3 shoot = shoot_in_gimbal_odom.translation();
        const Vec3 armor_from_shoot = armor_pose.translation() - shoot;
        if (xy_distance(armor_from_shoot) < 1e-6) {
            return eval;
        }

        const double bearing = std::atan2(armor_from_shoot.y(), armor_from_shoot.x());
        const double armor_yaw = std::atan2(armor_pose.linear()(1, 0), armor_pose.linear()(0, 0));
        eval.incidence_rad = std::abs(shortest(bearing, armor_yaw));
        eval.facing = eval.incidence_rad < params.max_armor_angle_rad;

        const auto armor_control = control_to_point(
            armor_pose.translation(),
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom,
            bullet_speed
        );
        if (!armor_control) {
            return eval;
        }
        eval.valid = true;
        eval.yaw_rad = armor_control->yaw_rad;
        eval.pitch_rad = armor_control->pitch_rad;
        const auto [enable_yaw, enable_pitch] =
            angular_half_widths(armor_pose, target.target_number, shoot_in_gimbal_odom);
        eval.enable_yaw_rad = enable_yaw;
        eval.enable_pitch_rad = enable_pitch;

        const double yaw_reference =
            params.fire_gate_enable ? actual_gimbal_yaw_rad : control_yaw_rad;
        const bool yaw_ok = (!params.fire_gate_enable || gate_ready)
            && std::abs(shortest(yaw_reference, eval.yaw_rad)) < enable_yaw;
        const bool pitch_ok = std::abs(shortest(control_pitch_rad, eval.pitch_rad)) < enable_pitch;
        eval.hit = eval.facing && yaw_ok && pitch_ok;
        return eval;
    }

    ArmorHitEval best_armor_eval(
        const ArmorTarget& impact_target,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        double bullet_speed,
        double control_yaw_rad,
        double control_pitch_rad,
        double actual_gimbal_yaw_rad,
        bool gate_ready,
        int active_pair = -1
    ) const {
        const auto armors =
            impact_target.get_target_state().get_armors_pose(impact_target.target_number);
        ArmorHitEval best;
        for (int id = 0; id < static_cast<int>(armors.size()); ++id) {
            if (active_pair >= 0 && (id & 1) != active_pair) {
                continue;
            }
            const auto eval = evaluate_armor(
                id,
                armors[id],
                impact_target,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom,
                bullet_speed,
                control_yaw_rad,
                control_pitch_rad,
                actual_gimbal_yaw_rad,
                gate_ready
            );
            if (eval.hit) {
                return eval;
            }
            if (eval.valid && eval.incidence_rad < best.incidence_rad) {
                best = eval;
            }
        }
        return best;
    }

    bool
    update_fire_gate(double actual_gimbal_yaw_rad, double target_yaw_rad, const TimePoint& now) {
        if (!params.fire_gate_enable) {
            gate_active_ = false;
            gate_ready_ = true;
            return gate_ready_;
        }

        const double error = std::abs(shortest(actual_gimbal_yaw_rad, target_yaw_rad));
        const bool inside = error < params.fire_gate_yaw_enter_rad;
        const bool outside = error > params.fire_gate_yaw_exit_rad;
        if (outside) {
            gate_active_ = false;
        } else if (!gate_active_ && inside) {
            gate_active_ = true;
            gate_since_ = now;
        }

        gate_ready_ = gate_active_
            && std::chrono::duration<double>(now - gate_since_).count() >= params.fire_gate_hold_s;
        return gate_ready_;
    }

    bool strategy_uses_center(const ArmorTarget& target, const TimePoint& now) {
        if (target.target_number == ArmorClass::BASE) {
            center_mode_active_ = false;
            return false;
        }
        if (params.strategy == HeavyAimStrategy::CenterOnly) {
            center_mode_active_ = true;
            return true;
        }

        const double vyaw = std::abs(target.get_target_state().vyaw());
        const bool enter_spin = vyaw > params.spin_enter_vyaw || target.jumped;
        const bool stay_spin = vyaw > params.spin_exit_vyaw || target.jumped;

        if (!center_mode_active_) {
            if (!enter_spin) {
                spin_transition_started_ = false;
                strategy_transition_elapsed_s_ = 0.0;
                return false;
            }
            if (!spin_transition_started_) {
                spin_transition_started_ = true;
                spin_transition_since_ = now;
            }
            strategy_transition_elapsed_s_ =
                std::chrono::duration<double>(now - spin_transition_since_).count();
            if (strategy_transition_elapsed_s_ >= params.strategy_transfer_time_s) {
                center_mode_active_ = true;
                spin_transition_started_ = false;
                last_single_lock_id_ = -1;
            }
            return center_mode_active_;
        }

        if (stay_spin) {
            spin_transition_started_ = false;
            strategy_transition_elapsed_s_ = 0.0;
            return true;
        }
        if (!spin_transition_started_) {
            spin_transition_started_ = true;
            spin_transition_since_ = now;
        }
        strategy_transition_elapsed_s_ =
            std::chrono::duration<double>(now - spin_transition_since_).count();
        if (strategy_transition_elapsed_s_ >= params.strategy_transfer_time_s) {
            center_mode_active_ = false;
            spin_transition_started_ = false;
            last_single_lock_id_ = -1;
        }
        return center_mode_active_;
    }

    double yaw_gate_median(double fallback_yaw_rad) const {
        if (yaw_gate_samples_.empty()) {
            return fallback_yaw_rad;
        }
        const double reference = yaw_gate_samples_.back().second;
        std::vector<double> offsets;
        offsets.reserve(yaw_gate_samples_.size());
        for (const auto& sample: yaw_gate_samples_) {
            offsets.push_back(shortest(reference, sample.second));
        }
        std::sort(offsets.begin(), offsets.end());
        const std::size_t count = offsets.size();
        const double median_offset =
            (count % 2 == 1)
                ? offsets[count / 2]
                : 0.5 * (offsets[count / 2 - 1] + offsets[count / 2]);
        return angles::normalize_angle(reference + median_offset);
    }

    double apply_yaw_gate(double yaw_rad, const TimePoint& now) {
        const double hold_s = params.yaw_gate_hold_s;
        const double median_window_s = params.yaw_gate_median_window_s;
        if (hold_s <= 0.0 && median_window_s <= 0.0) {
            yaw_gate_samples_.clear();
            yaw_gate_has_hold_ = false;
            return yaw_rad;
        }

        if (median_window_s > 0.0) {
            yaw_gate_samples_.emplace_back(now, yaw_rad);
            const auto window = std::chrono::duration_cast<TimePoint::duration>(
                std::chrono::duration<double>(median_window_s)
            );
            const TimePoint cutoff = now - window;
            while (!yaw_gate_samples_.empty() && yaw_gate_samples_.front().first < cutoff) {
                yaw_gate_samples_.pop_front();
            }
        }

        const double median_yaw =
            median_window_s > 0.0 ? yaw_gate_median(yaw_rad) : yaw_rad;
        if (hold_s <= 0.0) {
            return median_yaw;
        }

        if (!yaw_gate_has_hold_ || now >= yaw_gate_hold_until_) {
            yaw_gate_held_yaw_rad_ = median_yaw;
            yaw_gate_hold_until_ =
                now + std::chrono::duration_cast<TimePoint::duration>(
                          std::chrono::duration<double>(hold_s)
                      );
            yaw_gate_has_hold_ = true;
        }
        return yaw_gate_held_yaw_rad_;
    }

    std::pair<double, double>
    condition_command(
        double target_yaw_rad,
        double target_pitch_rad,
        double dt_s,
        const TimePoint& now
    ) {
        if (!has_filter_state_) {
            filtered_yaw_rad_ = target_yaw_rad;
            filtered_pitch_rad_ = target_pitch_rad;
            has_filter_state_ = true;
        } else if (params.cmd_lpf_tau_s > 0.0) {
            const double alpha = 1.0 - std::exp(-std::max(dt_s, 0.0) / params.cmd_lpf_tau_s);
            filtered_yaw_rad_ += alpha * shortest(filtered_yaw_rad_, target_yaw_rad);
            filtered_pitch_rad_ += alpha * (target_pitch_rad - filtered_pitch_rad_);
        } else {
            filtered_yaw_rad_ = target_yaw_rad;
            filtered_pitch_rad_ = target_pitch_rad;
        }

        double conditioned_yaw = filtered_yaw_rad_;
        double conditioned_pitch = filtered_pitch_rad_;
        if (params.cmd_deadband_rad > 0.0 && has_held_state_) {
            if (std::abs(shortest(held_yaw_rad_, conditioned_yaw)) <= params.cmd_deadband_rad) {
                conditioned_yaw = held_yaw_rad_;
            }
            if (std::abs(conditioned_pitch - held_pitch_rad_) <= params.cmd_deadband_rad) {
                conditioned_pitch = held_pitch_rad_;
            }
        }

        if (params.cmd_rate_limit_dps > 0.0 && has_last_output_ && dt_s > 0.0) {
            const double max_step =
                angles::from_degrees(params.cmd_rate_limit_dps) * std::min(dt_s, 0.1);
            const double yaw_delta = shortest(last_output_yaw_rad_, conditioned_yaw);
            if (std::abs(yaw_delta) > max_step) {
                conditioned_yaw = angles::normalize_angle(
                    last_output_yaw_rad_ + std::copysign(max_step, yaw_delta)
                );
            }
            const double pitch_delta = conditioned_pitch - last_output_pitch_rad_;
            if (std::abs(pitch_delta) > max_step) {
                conditioned_pitch = last_output_pitch_rad_ + std::copysign(max_step, pitch_delta);
            }
        }

        conditioned_yaw = apply_yaw_gate(conditioned_yaw, now);

        held_yaw_rad_ = conditioned_yaw;
        held_pitch_rad_ = conditioned_pitch;
        has_held_state_ = true;

        double v_yaw_dps = 0.0;
        double v_pitch_dps = 0.0;
        if (params.cmd_rate_limit_dps > 0.0 && has_last_output_ && dt_s > 0.0) {
            v_yaw_dps = angles::to_degrees(shortest(last_output_yaw_rad_, conditioned_yaw) / dt_s);
            v_pitch_dps = angles::to_degrees(conditioned_pitch - last_output_pitch_rad_) / dt_s;
            v_yaw_dps =
                std::clamp(v_yaw_dps, -params.cmd_rate_limit_dps, params.cmd_rate_limit_dps);
            v_pitch_dps =
                std::clamp(v_pitch_dps, -params.cmd_rate_limit_dps, params.cmd_rate_limit_dps);
        }

        last_output_yaw_rad_ = conditioned_yaw;
        last_output_pitch_rad_ = conditioned_pitch;
        has_last_output_ = true;
        last_output_velocity_dps_ = { v_yaw_dps, v_pitch_dps };
        return { conditioned_yaw, conditioned_pitch };
    }

    GimbalCmd
    aim(const ArmorTarget& target,
        double bullet_speed,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        const TimePoint& now) {
        GimbalCmd cmd;
        cmd.timestamp = now;

        if (has_last_aim_time_) {
            const double gap_s = std::chrono::duration<double>(now - last_aim_time_).count();
            if (target.target_number != last_target_class_ || gap_s > params.reset_gap_s) {
                reset();
            }
        }

        const double dt_s =
            has_last_aim_time_ ? std::chrono::duration<double>(now - last_aim_time_).count() : 0.0;
        last_aim_time_ = now;
        has_last_aim_time_ = true;
        last_target_class_ = target.target_number;

        debug_ = {};
        debug_.enabled = params.enable;
        debug_.fire_delay_s = params.prediction_delay_s + params.center_fire_delay_s;

        if (!std::isfinite(bullet_speed) || bullet_speed <= 0.0) {
            return cmd;
        }

        const int active_pair = resolve_active_pair(target);
        const bool center_mode = strategy_uses_center(target, now);
        debug_.center_mode_active = center_mode;

        AimSolution solution;
        int selected_id = -1;
        if (center_mode) {
            solution = solve_center_aim(
                target,
                bullet_speed,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom,
                now,
                active_pair
            );
            if (solution.valid) {
                selected_id =
                    best_facing_armor(solution.impact_target, shoot_in_gimbal_odom, active_pair);
            }
        } else {
            selected_id = select_single_armor(target, shoot_in_gimbal_odom, active_pair);
            solution = solve_single_aim(
                target,
                selected_id,
                bullet_speed,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom,
                now
            );
        }

        if (!solution.valid) {
            return cmd;
        }

        const auto commanded =
            condition_command(solution.control.yaw_rad, solution.control.pitch_rad, dt_s, now);
        const double commanded_yaw = commanded.first;
        const double commanded_pitch = commanded.second;
        const Vec3 gimbal_rpy =
            utils::matrix2rpy<double>(gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX);
        const double actual_gimbal_yaw = angles::normalize_angle(gimbal_rpy[2]);
        const bool gate_ready = update_fire_gate(actual_gimbal_yaw, commanded_yaw, now);

        const double fire_delay = params.prediction_delay_s + params.center_fire_delay_s;
        std::vector<double> fire_delays { fire_delay };
        if (params.fire_delay_spread_s > 0.0) {
            fire_delays = {
                std::max(0.0, fire_delay - params.fire_delay_spread_s),
                fire_delay,
                fire_delay + params.fire_delay_spread_s,
            };
        }

        auto evaluate_impact = [&](const ArmorTarget& impact_target) {
            if (center_mode) {
                return best_armor_eval(
                    impact_target,
                    shoot_in_gimbal_odom,
                    gimbal_in_gimbal_odom,
                    bullet_speed,
                    commanded_yaw,
                    commanded_pitch,
                    actual_gimbal_yaw,
                    gate_ready,
                    active_pair
                );
            }

            ArmorHitEval eval;
            const auto armors =
                impact_target.get_target_state().get_armors_pose(target.target_number);
            if (selected_id >= 0 && selected_id < static_cast<int>(armors.size())) {
                eval = evaluate_armor(
                    selected_id,
                    armors[selected_id],
                    impact_target,
                    shoot_in_gimbal_odom,
                    gimbal_in_gimbal_odom,
                    bullet_speed,
                    commanded_yaw,
                    commanded_pitch,
                    actual_gimbal_yaw,
                    gate_ready
                );
            }
            return eval;
        };

        bool all_delays_hit = true;
        ArmorHitEval base_eval;
        for (double delay: fire_delays) {
            auto impact_target = predict_from_now(target, solution.fly_time_s + delay, now);
            const auto eval = evaluate_impact(impact_target);
            if (!eval.hit) {
                all_delays_hit = false;
            }
            if (std::abs(delay - fire_delay) < 1e-12) {
                base_eval = eval;
            }
        }
        auto base_impact_target = predict_from_now(target, solution.fly_time_s + fire_delay, now);
        const auto base_armors =
            base_impact_target.get_target_state().get_armors_pose(target.target_number);
        if (center_mode && base_eval.valid) {
            selected_id = base_eval.id;
        } else if (selected_id < 0) {
            selected_id = best_facing_armor(base_impact_target, shoot_in_gimbal_odom, active_pair);
        }

        if (selected_id < 0 || selected_id >= static_cast<int>(base_armors.size())) {
            return cmd;
        }

        ArmorHitEval selected_eval = base_eval;
        if (!selected_eval.valid || selected_eval.id != selected_id) {
            selected_eval = evaluate_armor(
                selected_id,
                base_armors[selected_id],
                base_impact_target,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom,
                bullet_speed,
                commanded_yaw,
                commanded_pitch,
                actual_gimbal_yaw,
                gate_ready
            );
        }
        const auto [enable_yaw, enable_pitch] = angular_half_widths(
            base_armors[selected_id],
            target.target_number,
            shoot_in_gimbal_odom
        );

        if (center_mode) {
            cmd.aim_point.pose = ISO3::Identity();
            cmd.aim_point.pose.translation() = solution.control.point_in_odom;
        } else {
            cmd.aim_point.pose = base_armors[selected_id];
        }
        cmd.aim_point.frame_id = base_impact_target.get_target_state().frame_id;
        cmd.target_yaw = angles::to_degrees(solution.control.yaw_rad);
        cmd.target_pitch = angles::to_degrees(solution.control.pitch_rad);
        cmd.yaw = angles::to_degrees(commanded_yaw);
        cmd.pitch = angles::to_degrees(commanded_pitch);
        cmd.enable_yaw_diff = angles::to_degrees(enable_yaw);
        cmd.enable_pitch_diff = angles::to_degrees(enable_pitch);
        cmd.v_yaw = last_output_velocity_dps_.first;
        cmd.v_pitch = last_output_velocity_dps_.second;
        cmd.a_yaw = 0.0;
        cmd.a_pitch = 0.0;
        cmd.fly_time = solution.fly_time_s;
        cmd.select_id = selected_id;
        cmd.appear = true;
        cmd.fire_advice = all_delays_hit;

        debug_.valid = cmd.is_valid();
        debug_.spinning =
            std::abs(target.get_target_state().vyaw()) > params.spin_exit_vyaw || target.jumped;
        debug_.gate_active = gate_active_;
        debug_.gate_ready = gate_ready;
        debug_.armor_hit_window = all_delays_hit;
        debug_.facing_window = selected_eval.facing;
        debug_.strategy_transfer_elapsed_s = strategy_transition_elapsed_s_;
        debug_.control_yaw_rad = commanded_yaw;
        debug_.control_pitch_rad = commanded_pitch;
        debug_.center_yaw_rad = solution.control.yaw_rad;
        debug_.center_pitch_rad = solution.control.pitch_rad;
        debug_.armor_cmd_yaw_rad = selected_eval.yaw_rad;
        debug_.armor_cmd_pitch_rad = selected_eval.pitch_rad;
        debug_.enable_yaw_rad = enable_yaw;
        debug_.enable_pitch_rad = enable_pitch;
        debug_.fly_time_s = solution.fly_time_s;
        return cmd;
    }

    void reset() {
        has_last_aim_time_ = false;
        last_aim_time_ = {};
        last_target_class_ = ArmorClass::UNKNOWN;

        center_mode_active_ = false;
        spin_transition_started_ = false;
        spin_transition_since_ = {};
        strategy_transition_elapsed_s_ = 0.0;
        last_single_lock_id_ = -1;
        locked_lower_pair_ = -1;

        has_filter_state_ = false;
        filtered_yaw_rad_ = 0.0;
        filtered_pitch_rad_ = 0.0;
        has_held_state_ = false;
        held_yaw_rad_ = 0.0;
        held_pitch_rad_ = 0.0;
        has_last_output_ = false;
        last_output_yaw_rad_ = 0.0;
        last_output_pitch_rad_ = 0.0;
        last_output_velocity_dps_ = { 0.0, 0.0 };

        yaw_gate_samples_.clear();
        yaw_gate_has_hold_ = false;
        yaw_gate_held_yaw_rad_ = 0.0;
        yaw_gate_hold_until_ = {};

        gate_active_ = false;
        gate_ready_ = false;
        gate_since_ = {};
        debug_ = {};
    }

    std::pair<double, double> get_yaw_pitch_offset() const {
        return {
            params.base_yaw_offset_rad + operator_yaw_rad_.load(std::memory_order_relaxed),
            params.base_pitch_offset_rad + operator_pitch_rad_.load(std::memory_order_relaxed),
        };
    }

    Params params;
    BallisticTrajectory ballistic_trajectory;
    std::atomic<double> operator_yaw_rad_ = 0.0;
    std::atomic<double> operator_pitch_rad_ = 0.0;

    bool has_last_aim_time_ = false;
    TimePoint last_aim_time_ {};
    ArmorClass last_target_class_ = ArmorClass::UNKNOWN;

    bool center_mode_active_ = false;
    bool spin_transition_started_ = false;
    TimePoint spin_transition_since_ {};
    double strategy_transition_elapsed_s_ = 0.0;
    int last_single_lock_id_ = -1;
    int locked_lower_pair_ = -1;

    bool has_filter_state_ = false;
    double filtered_yaw_rad_ = 0.0;
    double filtered_pitch_rad_ = 0.0;
    bool has_held_state_ = false;
    double held_yaw_rad_ = 0.0;
    double held_pitch_rad_ = 0.0;
    bool has_last_output_ = false;
    double last_output_yaw_rad_ = 0.0;
    double last_output_pitch_rad_ = 0.0;
    std::pair<double, double> last_output_velocity_dps_ = { 0.0, 0.0 };

    std::deque<std::pair<TimePoint, double>> yaw_gate_samples_;
    bool yaw_gate_has_hold_ = false;
    double yaw_gate_held_yaw_rad_ = 0.0;
    TimePoint yaw_gate_hold_until_ {};

    bool gate_active_ = false;
    bool gate_ready_ = false;
    TimePoint gate_since_ {};
    HeavyAimDebugInfo debug_ {};
};

HeavyAimer::HeavyAimer(const YAML::Node& config): impl_(std::make_unique<Impl>(config)) {}

HeavyAimer::~HeavyAimer() noexcept = default;
HeavyAimer::HeavyAimer(HeavyAimer&&) noexcept = default;
HeavyAimer& HeavyAimer::operator=(HeavyAimer&&) noexcept = default;

GimbalCmd HeavyAimer::aim(
    const ArmorTarget& target,
    double bullet_speed,
    const ISO3& shoot_in_gimbal_odom,
    const ISO3& gimbal_in_gimbal_odom,
    const TimePoint& now
) {
    return impl_->aim(target, bullet_speed, shoot_in_gimbal_odom, gimbal_in_gimbal_odom, now);
}

void HeavyAimer::reset() {
    impl_->reset();
}

std::pair<double, double> HeavyAimer::get_yaw_pitch_offset() const {
    return impl_->get_yaw_pitch_offset();
}

void HeavyAimer::set_operator_offset(std::pair<double, double> offset) {
    impl_->operator_yaw_rad_.store(offset.first, std::memory_order_relaxed);
    impl_->operator_pitch_rad_.store(offset.second, std::memory_order_relaxed);
}

bool HeavyAimer::is_center_mode_active() const noexcept {
    return impl_->center_mode_active_;
}

bool HeavyAimer::enabled() const noexcept {
    return impl_->params.enable;
}

HeavyAimStrategy HeavyAimer::strategy() const noexcept {
    return impl_->params.strategy;
}

CenterAxisZMode HeavyAimer::center_z_mode() const noexcept {
    return impl_->params.center_z_mode;
}

HeavyAimDebugInfo HeavyAimer::get_debug_info() const {
    return impl_->debug_;
}

const char* heavy_aim_strategy_name(HeavyAimStrategy strategy) noexcept {
    switch (strategy) {
        case HeavyAimStrategy::SingleOrCenter:
            return "single_or_center";
        case HeavyAimStrategy::CenterOnly:
            return "center_only";
    }
    return "unknown";
}

const char* center_axis_z_mode_name(CenterAxisZMode mode) noexcept {
    switch (mode) {
        case CenterAxisZMode::Auto:
            return "auto";
        case CenterAxisZMode::Mean:
            return "mean";
        case CenterAxisZMode::Pair:
            return "pair";
        case CenterAxisZMode::LowerPair:
            return "lower_pair";
        case CenterAxisZMode::Both:
            return "both";
    }
    return "unknown";
}

} // namespace awakening::auto_aim
