#include "very_aimer.hpp"
#include "angles.h"
#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/base/ballistic_trajectory.hpp"
#include "tasks/base/dta_utils.hpp"
#include "utils/common/type_common.hpp"
#include "utils/logger.hpp"
#include "utils/utils.hpp"
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace awakening::auto_aim {
namespace {
MpcMode parse_mpc_mode(const YAML::Node& config) {
    if (!config["mpc_mode"]) {
        return MpcMode::VisionD;
    }
    const std::string mode = utils::to_upper(config["mpc_mode"].as<std::string>());
    if (mode == "VISION_D" || mode == "VISION-D") {
        return MpcMode::VisionD;
    }
    if (mode == "AWAKENING") {
        return MpcMode::Awakening;
    }
    throw std::invalid_argument(
        "very_aimer: invalid mpc_mode '" + config["mpc_mode"].as<std::string>()
        + "' (expected 'vision_d' or 'awakening')"
    );
}
} // namespace

struct VeryAimer::Impl {
    struct Params {
        double sample_total_time;
        int sample_horizon;
        double fire_delay_min;
        double fire_delay_max;
        double max_yaw_acc;
        double max_pitch_acc;
        // TinyMPC 的 ADMM 迭代预算，和加速度上下限是两回事：
        // 它不构成任何硬约束，只是"算到多少步就停"。设小了会把未收敛的迭代点当解交出去
        // （status=11，x 基本停在 x0、u≈0），表现为命令原地不动。
        int mpc_max_iter = 60;
        // 下发取第几个节点（-1 = 自动取 sample_horizon/2，对齐 vision-d 的 index 50/100）
        int mpc_out_index = -1;
        // MPC 单独的加速度上限（<=0 表示沿用 max_yaw_acc / max_pitch_acc）。
        // 和 max_yaw_acc 分开是因为 limit 只需"参考本身可行"，而 MPC 还要在这个授权内做闭环，
        // 授权越紧它越容易一直贴着上界打（表现为 a 方波、手感发涩）。
        double mpc_max_yaw_acc = -1.0;
        double mpc_max_pitch_acc = -1.0;
        double prediction_delay;
        double aim_center_more_prediction_time;
        double shooting_range_h;
        double shooting_range_w_small;
        double shooting_range_w_large;
        double min_enable_pitch_deg;
        double min_enable_yaw_deg;
        MpcMode mpc_mode = MpcMode::VisionD;
        double gimbal_response_delay_ms = 0.0;
        // 重装模式：yaw 固定锁车体中心，pitch 仍按所选装甲板做弹道解算
        bool lock_center_yaw = false;
        // 重装降频门控：保持当前下发中心，误差连续超阈值才跟正，移动后最小保持
        bool low_rate_gate_enable = false;
        double low_rate_gate_yaw_deadband_deg = 1.0;
        double low_rate_gate_pitch_deadband_deg = 0.8;
        int low_rate_gate_trigger_frames = 3;
        double low_rate_gate_min_hold_ms = 200.0;
        // 实际云台到位门控：只有云台真实 yaw 进入目标窗口并保持一段时间才允许开火
        double fire_gate_yaw_enter_deg = 0.5;
        double fire_gate_yaw_exit_deg = 0.8;
        double fire_gate_hold_ms = 10.0;
        bool fire_gate_enable = true;   // 开火门控总开关：false 时完全跳过 yaw 到位门控
        // 下发角的速率保护（deg/s）。<=0 关闭（默认，行为与改动前完全一致）。
        // 重建帧（换板/重捕，this_id 变化）eval_time 归零，cmd = p(0) + cp0 直接等于新瞄点，
        // build_limit 只限制相对量 p，管不住这一下，于是命令出现单帧阶跃（曲线上的尖峰）。
        // 这里对最终下发角再限一次速率，把它摊成 2~6 帧的斜坡；换板本身该走的角度照走，只是不再跳。
        double cmd_rate_limit_dps = -1.0;

        void load(const YAML::Node& config) {
            sample_total_time = config["sample_total_time"].as<double>();
            sample_horizon = config["sample_horizon"].as<int>();
            fire_delay_min = config["fire_delay_min"].as<double>();
            fire_delay_max = config["fire_delay_max"].as<double>();
            max_yaw_acc = config["max_yaw_acc"].as<double>();
            max_pitch_acc = config["max_pitch_acc"].as<double>();
            mpc_max_iter = config["mpc_max_iter"] ? config["mpc_max_iter"].as<int>() : 60;
            mpc_out_index = config["mpc_out_index"] ? config["mpc_out_index"].as<int>() : -1;
            mpc_max_yaw_acc =
                config["mpc_max_yaw_acc"] ? config["mpc_max_yaw_acc"].as<double>() : -1.0;
            mpc_max_pitch_acc =
                config["mpc_max_pitch_acc"] ? config["mpc_max_pitch_acc"].as<double>() : -1.0;
            prediction_delay = config["prediction_delay"].as<double>();
            aim_center_more_prediction_time =
                config["aim_center_more_prediction_time"].as<double>();
            shooting_range_h = config["shooting_range_h"].as<double>();
            shooting_range_w_small = config["shooting_range_w_small"].as<double>();
            shooting_range_w_large = config["shooting_range_w_large"].as<double>();
            min_enable_pitch_deg = config["min_enable_pitch_deg"].as<double>();
            min_enable_yaw_deg = config["min_enable_yaw_deg"].as<double>();
            mpc_mode = parse_mpc_mode(config);
            gimbal_response_delay_ms = config["gimbal_response_delay_ms"]
                ? config["gimbal_response_delay_ms"].as<double>()
                : 0.0;
            lock_center_yaw =
                config["lock_center_yaw"] ? config["lock_center_yaw"].as<bool>() : false;
            low_rate_gate_enable =
                config["low_rate_gate_enable"] ? config["low_rate_gate_enable"].as<bool>() : false;
            low_rate_gate_yaw_deadband_deg = config["low_rate_gate_yaw_deadband_deg"]
                ? config["low_rate_gate_yaw_deadband_deg"].as<double>()
                : 1.0;
            low_rate_gate_pitch_deadband_deg = config["low_rate_gate_pitch_deadband_deg"]
                ? config["low_rate_gate_pitch_deadband_deg"].as<double>()
                : 0.8;
            low_rate_gate_trigger_frames = config["low_rate_gate_trigger_frames"]
                ? config["low_rate_gate_trigger_frames"].as<int>()
                : 3;
            low_rate_gate_min_hold_ms = config["low_rate_gate_min_hold_ms"]
                ? config["low_rate_gate_min_hold_ms"].as<double>()
                : 200.0;
            fire_gate_yaw_enter_deg = config["fire_gate_yaw_enter_deg"]
                ? config["fire_gate_yaw_enter_deg"].as<double>()
                : 0.5;
            fire_gate_yaw_exit_deg = config["fire_gate_yaw_exit_deg"]
                ? config["fire_gate_yaw_exit_deg"].as<double>()
                : 0.8;
            fire_gate_hold_ms =
                config["fire_gate_hold_ms"] ? config["fire_gate_hold_ms"].as<double>() : 10.0;
            fire_gate_enable =
                config["fire_gate_enable"] ? config["fire_gate_enable"].as<bool>() : true;
            cmd_rate_limit_dps = config["cmd_rate_limit_dps"]
                ? config["cmd_rate_limit_dps"].as<double>()
                : -1.0;
            if (!std::isfinite(fire_gate_yaw_enter_deg) || !std::isfinite(fire_gate_yaw_exit_deg)
                || !std::isfinite(fire_gate_hold_ms) || fire_gate_yaw_enter_deg <= 0.0
                || fire_gate_yaw_exit_deg < fire_gate_yaw_enter_deg || fire_gate_hold_ms < 0.0
                || fire_gate_hold_ms > 100.0)
            {
                throw std::invalid_argument(
                    "very_aimer: invalid fire gate params (enter <= exit, positive, hold in [0,100] ms)"
                );
            }
            if (!std::isfinite(sample_total_time) || sample_total_time <= 0.0
                || sample_horizon < 2)
            {
                throw std::invalid_argument(
                    "very_aimer: sample_total_time must be > 0 and sample_horizon >= 2"
                );
            }
            if (!std::isfinite(gimbal_response_delay_ms) || gimbal_response_delay_ms < 0.0
                || gimbal_response_delay_ms > 100.0)
            {
                throw std::invalid_argument(
                    "very_aimer: gimbal_response_delay_ms must be finite and in [0, 100]"
                );
            }
            if (!std::isfinite(low_rate_gate_yaw_deadband_deg)
                || !std::isfinite(low_rate_gate_pitch_deadband_deg)
                || !std::isfinite(low_rate_gate_min_hold_ms)
                || low_rate_gate_yaw_deadband_deg <= 0.0
                || low_rate_gate_pitch_deadband_deg <= 0.0
                || low_rate_gate_trigger_frames < 1
                || low_rate_gate_min_hold_ms < 0.0 || low_rate_gate_min_hold_ms > 5000.0)
            {
                throw std::invalid_argument(
                    "very_aimer: invalid low_rate_gate params (deadbands > 0, trigger_frames >= 1, hold in [0,5000] ms)"
                );
            }
            if (mpc_max_iter < 1 || mpc_max_iter > 1000) {
                throw std::invalid_argument("very_aimer: mpc_max_iter must be in [1, 1000]");
            }
            if (mpc_out_index != -1 && (mpc_out_index < 1 || mpc_out_index > 2000)) {
                throw std::invalid_argument(
                    "very_aimer: mpc_out_index must be -1 (auto) or in [1, 2000]"
                );
            }
            if (cmd_rate_limit_dps > 2000.0) {
                throw std::invalid_argument(
                    "very_aimer: cmd_rate_limit_dps must be <=0 (off) or <= 2000"
                );
            }
        }
    } params_;
    using MPCType = dta_utils::TinyMpcTrajectory;
    Impl(const YAML::Node& config) {
        params_.load(config);
        ballistic_trajectory_ = BallisticTrajectory::create(config["ballistic_trajectory"]);
        base_yaw_offset_rad_ = angles::from_degrees(config["base_yaw_offset"].as<double>());
        base_pitch_offset_rad_ = angles::from_degrees(config["base_pitch_offset"].as<double>());
        auto type = config["type"].as<std::string>();
        if (type == "mpc" || type == "MPC") {
            const int horizon =
                params_.sample_horizon % 2 == 0 ? params_.sample_horizon : params_.sample_horizon + 1;
            MPCType::Params mpc_p {
                // 可用 mpc_max_yaw_acc / mpc_max_pitch_acc 单独收紧 MPC 的加速度授权；
                // 不写就沿用 max_yaw_acc / max_pitch_acc，行为与之前一致。
                .yaw_max_acc = (float)(params_.mpc_max_yaw_acc > 0.0 ? params_.mpc_max_yaw_acc
                                                                     : params_.max_yaw_acc),
                .pitch_max_acc = (float)(params_.mpc_max_pitch_acc > 0.0
                                             ? params_.mpc_max_pitch_acc
                                             : params_.max_pitch_acc),
                .horizon = horizon,
                .dt = params_.sample_total_time / horizon,
                .max_iter = params_.mpc_max_iter,
            };
            mpc_traj_ = MPCType::create(mpc_p);
            AWAKENING_INFO(
                "very_aimer: using MpcTrajectory (mpc_mode={}, max_iter={}, yaw_acc={}, out_index={}, "
                "gimbal_response_delay_ms={})",
                VeryAimer::mpc_mode_name(params_.mpc_mode),
                params_.mpc_max_iter,
                mpc_p.yaw_max_acc,
                params_.mpc_out_index,
                params_.gimbal_response_delay_ms
            );
            if (params_.lock_center_yaw) {
                AWAKENING_INFO("very_aimer: lock_center_yaw enabled (yaw tracks car center)");
            }
            if (params_.low_rate_gate_enable) {
                AWAKENING_INFO(
                    "very_aimer: low_rate_gate enabled (yaw_db={:.2f} deg, pitch_db={:.2f} deg, frames={}, min_hold={:.0f} ms)",
                    params_.low_rate_gate_yaw_deadband_deg,
                    params_.low_rate_gate_pitch_deadband_deg,
                    params_.low_rate_gate_trigger_frames,
                    params_.low_rate_gate_min_hold_ms
                );
            }
        }
    }
    [[nodiscard]] bool uses_vision_d_mpc() const noexcept {
        return mpc_traj_ != nullptr && params_.mpc_mode == MpcMode::VisionD;
    }
    [[nodiscard]] MpcMode mpc_mode() const noexcept {
        return params_.mpc_mode;
    }
    [[nodiscard]] int
    select_armor(const ArmorTarget& target, const AutoAimFsm& auto_aim_fsm) const noexcept {
        static int lock_id = -1;
        const auto& target_state = target.get_target_state();
        const auto armors_pose = target_state.get_armors_pose(target.target_number);
        const int armor_num = static_cast<int>(armors_pose.size());
        if (armor_num <= 0) {
            return -1;
        }
        int i_chosen = 0;
        const double center_yaw = std::atan2(target_state.pos().y(), target_state.pos().x());
        auto delta_angle = [&](int i) {
            auto rpy = utils::matrix2rpy<double>(armors_pose[i].linear());
            // return angles::normalize_angle(
            //     rpy[2]
            //     - std::atan2(armors_pose[i].translation().y(), armors_pose[i].translation().x())
            // );
            return angles::normalize_angle(rpy[2] - center_yaw);
        };
        auto abs_delta_angle = [&](int i) { return std::abs(delta_angle(i)); };
        auto pick_best_range = [&](int first, int last, auto&& accept) -> int {
            int best = -1;
            double best_val = std::numeric_limits<double>::infinity();
            for (int i = first; i < last; ++i) {
                if (!accept(i))
                    continue;
                const double val = abs_delta_angle(i);
                if (val < best_val) {
                    best_val = val;
                    best = i;
                }
            }
            return best;
        };
        auto accept_all = [](int) { return true; };
        auto accept_pair = [&](int i) { return (i == 0 || i == 2); };

        if (auto_aim_fsm == AutoAimFsm::AIM_SINGLE_ARMOR
            && target.target_number != ArmorClass::OUTPOST && armor_num > 0)
        {
            int candidates[2] = { -1, -1 };
            int candidate_count = 0;
            for (int i = 0; i < armor_num && candidate_count < 2; ++i) {
                if (std::abs(delta_angle(i)) <= 60.0 / 57.3) {
                    candidates[candidate_count++] = i;
                }
            }

            if (candidate_count > 0) {
                int pick = -1;

                if (candidate_count == 1) {
                    pick = candidates[0];
                    lock_id = -1;
                } else {
                    if (lock_id < 0 || (lock_id != candidates[0] && lock_id != candidates[1])) {
                        lock_id = (abs_delta_angle(candidates[0]) < abs_delta_angle(candidates[1]))
                            ? candidates[0]
                            : candidates[1];
                    }
                    pick = lock_id;
                }

                if (pick >= 0 && pick < armor_num) {
                    i_chosen = pick;
                }
            }

            return i_chosen;
        }
        if (armor_num > 0) {
            int best_idx = -1;

            if (auto_aim_fsm
                    == AutoAimFsm::AIM_WHOLE_CAR_PAIR //4选2,本质提升控制轨迹与目标轨迹重合窗口
                && target.target_number != ArmorClass::OUTPOST)
            {
                best_idx = pick_best_range(0, armor_num, accept_pair);
            }
            if (best_idx < 0) {
                best_idx = pick_best_range(0, armor_num, accept_all);
            }

            i_chosen = best_idx;
        }

        return i_chosen;
    }
    [[nodiscard]] dta_utils::ControlPoint get_control_point(
        const ISO3& armor_pose,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom,
        double bullet_speed,
        int aim_id,
        const std::optional<Vec3>& yaw_target_in_odom
    ) const noexcept {
        dta_utils::ControlPoint cp;
        auto p = armor_pose.translation() - shoot_in_gimbal_odom.translation();
        auto desired_pitch_opt = ballistic_trajectory_->solve_pitch(p, bullet_speed);
        if (!desired_pitch_opt) {
            cp.valid = false;
            AWAKENING_ERROR(
                "very_aimer: get_control_point: Failed to solve pitch armor_pos: [{}, {}, {}], bullet_speed: {}",
                p.x(),
                p.y(),
                p.z(),
                bullet_speed
            );
            return cp;
        }
        const auto [yaw_offset, pitch_offset] = get_yaw_pitch_offset();
        Vec3 yaw_vec = p;
        if (yaw_target_in_odom) {
            yaw_vec = *yaw_target_in_odom - shoot_in_gimbal_odom.translation();
        }
        const double desired_control_yaw = std::atan2(yaw_vec.y(), yaw_vec.x());
        auto desired_shoot = utils::rpy2matrix(Vec3(
            0.0,
            desired_pitch_opt.value() + pitch_offset,
            angles::normalize_angle(desired_control_yaw + yaw_offset)
        ));
        const Mat3 R_gimbal_shoot =
            gimbal_in_gimbal_odom.linear().transpose() * shoot_in_gimbal_odom.linear();
        auto desired_gimbal = desired_shoot * R_gimbal_shoot.transpose();
        auto rpy = utils::matrix2rpy<double>(desired_gimbal);
        cp.yaw = rpy[2];
        cp.pitch = rpy[1];
        cp.valid = true;

        cp.aim_point.pose = armor_pose;
        cp.aim_id = aim_id;
        return cp;
    };
    [[nodiscard]] dta_utils::ControlPoint get_control_point_for_armor(
        const ArmorTarget& target,
        double bullet_speed,
        const AutoAimFsm& fsm,
        int selected_armor,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom
    ) const noexcept {
        const auto& target_state = target.get_target_state();
        auto armors_pose = target_state.get_armors_pose(target.target_number);
        if (selected_armor < 0 || selected_armor >= static_cast<int>(armors_pose.size())) {
            dta_utils::ControlPoint cp;
            cp.valid = false;
            return cp;
        }
        std::optional<Vec3> yaw_target_in_odom;
        if (params_.lock_center_yaw) {
            yaw_target_in_odom = target_state.pos();
        }
        if (fsm == AutoAimFsm::AIM_WHOLE_CAR_CENTER) { //瞄准中间把目标推回原来板子的位置
            auto p = target_state.pos() - shoot_in_gimbal_odom.translation();
            double center_xy_dis = std::hypot(p.x(), p.y());
            double center_yaw = std::atan2(p.y(), p.x());
            center_xy_dis -= target_state.get_armor_r(selected_armor, target.target_number);
            armors_pose[selected_armor].translation().x() = center_xy_dis * std::cos(center_yaw);
            armors_pose[selected_armor].translation().y() = center_xy_dis * std::sin(center_yaw);
        }
        return get_control_point(
            armors_pose[selected_armor],
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom,
            bullet_speed,
            selected_armor,
            yaw_target_in_odom
        );
    }
    [[nodiscard]] dta_utils::ControlPoint select_and_get_control_point(
        const ArmorTarget& target,
        double bullet_speed,
        const AutoAimFsm& fsm,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom
    ) const noexcept {
        const int selected_armor = select_armor(target, fsm);
        return get_control_point_for_armor(
            target,
            bullet_speed,
            fsm,
            selected_armor,
            shoot_in_gimbal_odom,
            gimbal_in_gimbal_odom
        );
    }
    struct HitCtx {
        ArmorTarget hit_time_target;
        double fly_time;
    };
    std::optional<HitCtx> get_hit(
        const ArmorTarget& target_ready_to_aim,
        double bullet_speed,
        const AutoAimFsm& fsm,
        const ISO3& shoot_in_gimbal_odom
    ) const noexcept {
        auto hit_time_target = target_ready_to_aim.fast_copy_without_ekf();
        const int roughly_select = select_armor(hit_time_target, fsm);
        const auto __armors_pose =
            hit_time_target.get_target_state().get_armors_pose(hit_time_target.target_number);
        if (roughly_select < 0 || roughly_select >= static_cast<int>(__armors_pose.size())) {
            return std::nullopt;
        }
        auto prev_pitch_and_fly_time_opt = ballistic_trajectory_->solve_pitch_and_flytime(
            __armors_pose[roughly_select].translation() - shoot_in_gimbal_odom.translation(),
            bullet_speed
        );
        if (!prev_pitch_and_fly_time_opt) {
            return std::nullopt;
        }
        auto prev_fly_time = prev_pitch_and_fly_time_opt.value().second;

        for (int iter = 0; iter < 10; ++iter) {
            auto i_target = hit_time_target.fast_copy_without_ekf();
            i_target.set_target_state([&](armor_point_motion_model::State& state) {
                state.predict(prev_fly_time, i_target.target_number);
            });
            // auto iter_select = select_armor(i_target, fsm);//不知道哪个最好
            const auto iter_armors_pose =
                i_target.get_target_state().get_armors_pose(i_target.target_number);
            // auto iter_pitch_and_fly_time_opt = ballistic_trajectory_->solve_pitch_and_flytime(
            //     iter_armors_xyza[iter_select].head<3>(),
            //     bullet_speed
            // );
            auto iter_pitch_and_fly_time_opt = ballistic_trajectory_->solve_pitch_and_flytime(
                iter_armors_pose[roughly_select].translation() - shoot_in_gimbal_odom.translation(),
                bullet_speed
            );
            if (!iter_pitch_and_fly_time_opt) {
                return std::nullopt;
            }
            if (std::abs(iter_pitch_and_fly_time_opt.value().second - prev_fly_time) < 1e-3) {
                prev_fly_time = iter_pitch_and_fly_time_opt.value().second;
                break;
            }
            prev_fly_time = iter_pitch_and_fly_time_opt.value().second;
        }
        const double predict_time = prev_fly_time + params_.prediction_delay
            + (fsm == AutoAimFsm::AIM_WHOLE_CAR_CENTER ? params_.aim_center_more_prediction_time : 0
            ); //瞄准中间只能预测一段发弹延迟
        hit_time_target.set_target_state([&](auto& state) {
            state.predict(predict_time, hit_time_target.target_number);
        });
        return HitCtx {
            .hit_time_target = hit_time_target,
            .fly_time = prev_fly_time,
        };
    }
    struct InputCtx {
        ArmorTarget target;
        double bullet_speed;
        AutoAimFsm fsm;
        ISO3 shoot_in_gimbal_odom;
        ISO3 gimbal_in_gimbal_odom;
        bool valid = false;
        bool is_same(
            const ArmorTarget& _target,
            double _bullet_speed,
            AutoAimFsm _fsm,
            const ISO3& _shoot_in_gimbal_odom,
            const ISO3& _gimbal_in_gimbal_odom
        ) {
            if (!valid)
                return false;
            bool same_target = _target.this_id == target.this_id;
            return same_target && _fsm == fsm && std::abs(_bullet_speed - bullet_speed) < 1e-2
                && _shoot_in_gimbal_odom.isApprox(shoot_in_gimbal_odom, 1e-2)
                && _gimbal_in_gimbal_odom.isApprox(gimbal_in_gimbal_odom, 1e-2);
        }
        void
        set(const ArmorTarget& _target,
            double _bullet_speed,
            AutoAimFsm _fsm,
            const ISO3& _shoot_in_gimbal_odom,
            const ISO3& _gimbal_in_gimbal_odom) {
            target = _target.fast_copy_without_ekf();
            bullet_speed = _bullet_speed;
            fsm = _fsm;
            shoot_in_gimbal_odom = _shoot_in_gimbal_odom;
            gimbal_in_gimbal_odom = _gimbal_in_gimbal_odom;
            valid = true;
        }

    } last_input_;
    TimePoint last_time_;
    dta_utils::LimitTrajectory limit_traj_;
    dta_utils::ControlPoint limit_traj_cp0_;
    Trajectory<AimPoint, double> aim_traj_;
    Trajectory<AimPoint, double> aim_center_aim_traj_;
    Trajectory<dta_utils::GimbalState, double> aim_center_target_traj_;
    dta_utils::ControlPoint aim_center_target_traj_cp0_;
    double last_fly_time_ = 0.0;
    int last_select_ = -1;
    // 下发角速率保护用的上一次下发值（只在 cmd_rate_limit_dps > 0 时生效）
    double last_out_yaw_deg_ = 0.0;
    double last_out_pitch_deg_ = 0.0;
    TimePoint last_out_time_ {};
    bool has_last_out_ = false;
    // 实际云台门控状态：进入窗口后开始计时，离开退出窗口才复位
    bool fire_gate_active_ = false;
    std::chrono::steady_clock::time_point fire_gate_since_{};
    std::chrono::steady_clock::time_point last_gate_block_log_{};
    VeryAimDebugInfo debug_;
    // 降频门控状态（仅 heavy_engineer 配置开启）
    bool last_call_output_valid_ = false;
    bool low_rate_gate_valid_ = false;
    int low_rate_gate_target_id_ = -1;
    double low_rate_gate_held_yaw_deg_ = 0.0;
    double low_rate_gate_held_pitch_deg_ = 0.0;
    int low_rate_gate_over_frames_ = 0;
    TimePoint low_rate_gate_last_move_ {};
    // 上一次真正下发成功（非提前返回）后，下一次调用才保留门控保持状态；
    // 中间丢目标时下一帧重新初始化，避免丢失后继续用旧中心等待。
    void reset_low_rate_gate() noexcept {
        low_rate_gate_valid_ = false;
        low_rate_gate_target_id_ = -1;
        low_rate_gate_held_yaw_deg_ = 0.0;
        low_rate_gate_held_pitch_deg_ = 0.0;
        low_rate_gate_over_frames_ = 0;
    }
    void apply_low_rate_gate(
        double& control_yaw,
        double& control_pitch,
        int target_id,
        TimePoint now
    ) noexcept {
        if (!params_.low_rate_gate_enable) {
            return;
        }
        const double desired_yaw_deg = angles::to_degrees(control_yaw);
        const double desired_pitch_deg = angles::to_degrees(control_pitch);
        if (!low_rate_gate_valid_ || target_id != low_rate_gate_target_id_) {
            // 首次捕获或换目标：立即对准当前中心，并从这个时刻开始计最小保持。
            low_rate_gate_valid_ = true;
            low_rate_gate_target_id_ = target_id;
            low_rate_gate_held_yaw_deg_ = desired_yaw_deg;
            low_rate_gate_held_pitch_deg_ = desired_pitch_deg;
            low_rate_gate_over_frames_ = 0;
            low_rate_gate_last_move_ = now;
            AWAKENING_INFO(
                "low_rate_gate: init/snap yaw={:.2f} pitch={:.2f} (target_id={})",
                desired_yaw_deg,
                desired_pitch_deg,
                target_id
            );
        } else {
            const double yaw_err_deg = std::abs(angles::to_degrees(
                angles::shortest_angular_distance(
                    angles::from_degrees(low_rate_gate_held_yaw_deg_),
                    angles::from_degrees(desired_yaw_deg)
                )
            ));
            const double pitch_err_deg = std::abs(angles::to_degrees(
                angles::shortest_angular_distance(
                    angles::from_degrees(low_rate_gate_held_pitch_deg_),
                    angles::from_degrees(desired_pitch_deg)
                )
            ));
            const bool over = yaw_err_deg > params_.low_rate_gate_yaw_deadband_deg
                || pitch_err_deg > params_.low_rate_gate_pitch_deadband_deg;
            if (over) {
                ++low_rate_gate_over_frames_;
            } else {
                low_rate_gate_over_frames_ = 0;
            }
            const double since_move_ms =
                std::chrono::duration<double, std::milli>(now - low_rate_gate_last_move_).count();
            if (over && low_rate_gate_over_frames_ >= params_.low_rate_gate_trigger_frames
                && since_move_ms >= params_.low_rate_gate_min_hold_ms)
            {
                low_rate_gate_held_yaw_deg_ = desired_yaw_deg;
                low_rate_gate_held_pitch_deg_ = desired_pitch_deg;
                low_rate_gate_over_frames_ = 0;
                low_rate_gate_last_move_ = now;
                AWAKENING_INFO(
                    "low_rate_gate: follow new center yaw={:.2f} pitch={:.2f} (yaw_err={:.2f} deg, pitch_err={:.2f} deg, hold={:.0f} ms)",
                    desired_yaw_deg,
                    desired_pitch_deg,
                    yaw_err_deg,
                    pitch_err_deg,
                    params_.low_rate_gate_min_hold_ms
                );
            }
        }
        control_yaw = angles::normalize_angle(angles::from_degrees(low_rate_gate_held_yaw_deg_));
        control_pitch = angles::normalize_angle(angles::from_degrees(low_rate_gate_held_pitch_deg_));
    }
    [[nodiscard]] GimbalCmd very_aim(
        const ArmorTarget& _target,
        double bullet_speed,
        AutoAimFsm fsm,
        const ISO3& shoot_in_gimbal_odom,
        const ISO3& gimbal_in_gimbal_odom
    ) noexcept {
        if (_target.target_number == ArmorClass::BASE) {
            fsm = AutoAimFsm::AIM_SINGLE_ARMOR;
        }
        GimbalCmd cmd;
        cmd.appear = false;
        {
            const bool prev_call_output_valid = last_call_output_valid_;
            last_call_output_valid_ = false;
            if (!prev_call_output_valid) {
                reset_low_rate_gate();
            }
        }

        const bool use_vision_d = uses_vision_d_mpc();
        const bool prev_valid = last_input_.valid;
        const bool this_id_same = prev_valid && _target.this_id == last_input_.target.this_id;
        const bool fsm_same = prev_valid && fsm == last_input_.fsm;
        const bool bullet_speed_same =
            prev_valid && std::abs(bullet_speed - last_input_.bullet_speed) < 1e-2;
        const bool shoot_pose_same = prev_valid
            && shoot_in_gimbal_odom.isApprox(last_input_.shoot_in_gimbal_odom, 1e-2);
        const bool gimbal_pose_same = prev_valid
            && gimbal_in_gimbal_odom.isApprox(last_input_.gimbal_in_gimbal_odom, 1e-2);
        // 只有第一次进入（或上一帧无目标）时清一次门控；换板/换目标靠 yaw 误差退出窗口自然复位
        if (!prev_valid || !params_.fire_gate_enable) {
            fire_gate_active_ = false;
        }
        // vision_d 模式对齐新真机哨兵链路：每次调用直接重算前向窗口，不复用旧轨迹插值。
        const bool is_same = !use_vision_d && prev_valid && this_id_same && fsm_same
            && bullet_speed_same && shoot_pose_same && gimbal_pose_same;

        double time_in_traj = 0.0;
        const auto now = Clock::now();
        if (is_same) { //状态完全未更新，使用第一次构建的轨迹基于时间进行推进减少重复计算
            time_in_traj = std::chrono::duration<double>(now - last_time_).count();
        } else {
            last_input_
                .set(_target, bullet_speed, fsm, shoot_in_gimbal_odom, gimbal_in_gimbal_odom);
            last_time_ = now;
        }

        debug_ = VeryAimDebugInfo {};
        debug_.valid = true;
        debug_.is_same = is_same;
        debug_.this_id_same = this_id_same;
        debug_.fsm_same = fsm_same;
        debug_.bullet_speed_same = bullet_speed_same;
        debug_.shoot_pose_same = shoot_pose_same;
        debug_.gimbal_pose_same = gimbal_pose_same;
        debug_.time_in_traj_s = time_in_traj;
        auto target = _target.fast_copy_without_ekf();
        target.set_target_state([&](armor_point_motion_model::State& state) {
            state.predict(now, target.target_number);
        });
        auto make_even = [](int x) { return x % 2 == 0 ? x : x + 1; };
        const int horizon = make_even(params_.sample_horizon);
        const double dt = params_.sample_total_time / horizon;
        // vision_d 模式下发时刻在规划时刻后 2*dt（dt=0.01s 即 20ms），
        // 只额外前推实测云台响应滞后超出 2*dt 的部分。
        // MPC already looks 2*dt ahead. The limit path has no such
        // response-time lookahead, so advance its target by the full delay.
        const double response_delay_s = params_.gimbal_response_delay_ms * 1e-3;
        const double extra_lead_s = use_vision_d
            ? std::max(0.0, response_delay_s - 2.0 * dt)
            : response_delay_s;
        auto plan_target = target.fast_copy_without_ekf();
        if (extra_lead_s > 0.0) {
            plan_target.set_target_state([&](armor_point_motion_model::State& state) {
                state.predict(extra_lead_s, plan_target.target_number);
            });
        }
        auto sample_once = [&](double t,
                               const ArmorTarget& base_target,
                               AutoAimFsm fsm_mode,
                               const dta_utils::ControlPoint& _cp0,
                               dta_utils::GimbalState& out_gs,
                               AimPoint& out_ap) -> bool {
            auto tmp_target = base_target.fast_copy_without_ekf();
            tmp_target.set_target_state([&](armor_point_motion_model::State& state) {
                state.predict(t, tmp_target.target_number);
            }); //保证轨迹完全为不同时间对同一状态的瞄准控制点
            auto hit_opt = get_hit(tmp_target, bullet_speed, fsm_mode, shoot_in_gimbal_odom);
            if (!hit_opt)
                return false;
            auto cp = select_and_get_control_point(
                hit_opt->hit_time_target,
                bullet_speed,
                fsm_mode,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom
            );
            if (!cp.valid)
                return false;
            out_gs.aim_id = cp.aim_id;
            out_gs.yaw_state.p = angles::normalize_angle(cp.yaw - _cp0.yaw);
            out_gs.pitch_state.p = angles::normalize_angle(cp.pitch - _cp0.pitch);
            out_ap = cp.aim_point;
            return true;
        };
        auto push_sample = [&](auto& traj_gs,
                               auto& traj_ap,
                               double t,
                               const dta_utils::ControlPoint& _cp0,
                               AutoAimFsm fsm_mode) -> bool {
            dta_utils::GimbalState gs;
            AimPoint ap;
            if (!sample_once(t, plan_target, fsm_mode, _cp0, gs, ap)) {
                return false;
            }
            traj_gs.push_back(gs, t);
            traj_ap.push_back(ap, t);
            return true;
        };
        if (!is_same) {
            auto hit_ctx_opt =
                get_hit(plan_target, bullet_speed, fsm, shoot_in_gimbal_odom); //直接算到击中目标时间
            if (!hit_ctx_opt) {
                return cmd;
            }
            const auto& hit_ctx = *hit_ctx_opt;
            auto cp0 = select_and_get_control_point(
                hit_ctx.hit_time_target,
                bullet_speed,
                fsm,
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom
            );
            if (!cp0.valid) {
                return cmd;
            }
            last_fly_time_ = hit_ctx.fly_time;
            last_select_ = cp0.aim_id;
            auto build_traj = [&](auto& traj_gs,
                                  auto& traj_ap,
                                  const dta_utils::ControlPoint& _cp0,
                                  AutoAimFsm fsm_mode,
                                  int horizon,
                                  double dt) -> bool {
                if (use_vision_d) {
                    dta_utils::GimbalState gs0;
                    gs0.aim_id = _cp0.aim_id;
                    gs0.yaw_state.p = 0.0;
                    gs0.pitch_state.p = 0.0;
                    traj_gs.push_back(gs0, 0.0);
                    traj_ap.push_back(_cp0.aim_point, 0.0);

                    for (int i = 1; i <= horizon; ++i) {
                        if (!push_sample(traj_gs, traj_ap, i * dt, _cp0, fsm_mode)) {
                            return false;
                        }
                    }
                    return true;
                }

                int half = horizon / 2;
                for (int i = half; i >= 1; --i) {
                    if (!push_sample(traj_gs, traj_ap, -i * dt, _cp0, fsm_mode)) {
                        return false;
                    }
                }

                dta_utils::GimbalState gs0;
                gs0.aim_id = _cp0.aim_id;
                gs0.yaw_state.p = 0.0;
                gs0.pitch_state.p = 0.0;
                traj_gs.push_back(gs0, 0.0);
                traj_ap.push_back(_cp0.aim_point, 0.0);

                for (int i = 1; i <= half; ++i) {
                    if (!push_sample(traj_gs, traj_ap, i * dt, _cp0, fsm_mode)) {
                        return false;
                    }
                }

                return true;
            };
            auto build_hold = [&](auto& traj_gs,
                                  auto& traj_ap,
                                  const dta_utils::ControlPoint& _cp0,
                                  int horizon,
                                  double dt) {
                // 轨迹中只要有一个预测点被 PnP 噪声推到枪口前（0.1~0.3m），
                // 原实现会让整条轨迹构建失败，standard 随后发 idle/保持上一帧，
                // 云台表现为突然不动。这里退化为“保持当前有效控制点”的
                // 常值轨迹，至少不会丢输出，也不会把非法点送给 MPC。
                const int begin_idx = use_vision_d ? 0 : -(horizon / 2);
                const int end_idx = use_vision_d ? horizon : (horizon / 2);
                for (int i = begin_idx; i <= end_idx; ++i) {
                    dta_utils::GimbalState gs;
                    gs.aim_id = _cp0.aim_id;
                    gs.yaw_state.p = 0.0;
                    gs.pitch_state.p = 0.0;
                    traj_gs.push_back(gs, i * dt);
                    traj_ap.push_back(_cp0.aim_point, i * dt);
                }
            };
            limit_traj_cp0_ = cp0;
            limit_traj_.clear();
            aim_traj_.clear();
            limit_traj_.reserve(horizon + 1);
            aim_traj_.reserve(horizon + 1);

            const bool traj_built =
                build_traj(limit_traj_, aim_traj_, limit_traj_cp0_, fsm, horizon, dt);
            if (!traj_built) {
                AWAKENING_WARN(
                    "very_aimer: build_traj failed, holding current valid control point"
                );
                limit_traj_.clear();
                aim_traj_.clear();
                build_hold(limit_traj_, aim_traj_, limit_traj_cp0_, horizon, dt);
            }
            // 两条路都先做加速度限制。MPC 若直接吃 build_traj 的原始轨迹，换板处是 8deg 阶跃、
            // 一次限幅都没有，手感天生比 limit 生硬；build_limit 把跳变摊成受 max_yaw_acc 约束的
            // 过渡段，MPC 再跟踪这条平滑参考。实测关掉它并没有更好，所以固定开启。
            limit_traj_.build_limit(params_.max_yaw_acc, params_.max_pitch_acc, time_in_traj);
            if (mpc_traj_) {
                std::optional<double> x0_yaw_vel;
                std::optional<double> x0_pitch_vel;
                // 运行时开关：VA_X0FB=0 退回旧行为（x0 位置取参考，恒 0），方便 A/B。
                static const bool x0_feedback_on = [] {
                    const char* env = std::getenv("VA_X0FB");
                    return !(env != nullptr && std::string(env) == "0");
                }();
                std::optional<double> x0_yaw_pos;
                if (use_vision_d && x0_feedback_on) {
                    // 参考轨迹首节点恒为 p=0（build_traj 里 gs0.p=0），也就是"云台已经在瞄点上"。
                    // 换板时瞄点跳 6~8deg 而云台没动，这个假 0 会让 MPC 直接输出瞄点，位置环
                    // 硬拉一个大阶跃；稳态时又永远没有误差可纠，只能靠位置环，卡在 0.5~0.8deg。
                    // 这里按 vision-d 的 yaw_x0 = state.yaw - yaw0 把真实误差接进去：
                    // 换板后 MPC 必须从"云台当前所在角"走到瞄点，受 max_yaw_acc 约束，输出是 S 曲线。
                    // 实测 err 换板瞬间约 ±7.2deg、稳态 0.2~1.5deg，30deg 门限只用来挡异常帧。
                    const double gimbal_yaw_now = angles::normalize_angle(
                        utils::matrix2rpy<double>(
                            gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX
                        )[2]
                    );
                    const double yaw_err =
                        angles::shortest_angular_distance(limit_traj_cp0_.yaw, gimbal_yaw_now);
                    if (std::abs(yaw_err) < angles::from_degrees(30.0)) {
                        x0_yaw_pos = yaw_err;
                    }
                }
                if (use_vision_d) {
                    if (traj_built) {
                        // 对齐 vision-d reference_mode：初始速度只从当前板的连续轨迹中心差分求取，
                        // 避免换板阶跃污染 x0。
                        auto before_target = hit_ctx.hit_time_target.fast_copy_without_ekf();
                        auto after_target = hit_ctx.hit_time_target.fast_copy_without_ekf();
                        before_target.set_target_state([&](armor_point_motion_model::State& state) {
                            state.predict(-dt, before_target.target_number);
                        });
                        after_target.set_target_state([&](armor_point_motion_model::State& state) {
                            state.predict(dt, after_target.target_number);
                        });
                        const auto cp_before = get_control_point_for_armor(
                            before_target,
                            bullet_speed,
                            fsm,
                            cp0.aim_id,
                            shoot_in_gimbal_odom,
                            gimbal_in_gimbal_odom
                        );
                        const auto cp_after = get_control_point_for_armor(
                            after_target,
                            bullet_speed,
                            fsm,
                            cp0.aim_id,
                            shoot_in_gimbal_odom,
                            gimbal_in_gimbal_odom
                        );
                        if (cp_before.valid && cp_after.valid) {
                            x0_yaw_vel =
                                angles::shortest_angular_distance(cp_before.yaw, cp_after.yaw)
                                / (2.0 * dt);
                            x0_pitch_vel =
                                angles::shortest_angular_distance(cp_before.pitch, cp_after.pitch)
                                / (2.0 * dt);
                        }
                    } else {
                        x0_yaw_vel = 0.0;
                        x0_pitch_vel = 0.0;
                    }
                }
                if (!mpc_traj_->solve(
                        limit_traj_,
                        time_in_traj,
                        use_vision_d,
                        x0_yaw_vel,
                        x0_pitch_vel,
                        x0_yaw_pos
                    ))
                {
                    AWAKENING_ERROR("very_aimer: mpc solve failed");
                    return cmd;
                }
            }

            if (fsm == AutoAimFsm::AIM_WHOLE_CAR_CENTER) { //瞄准中间的目标和控制不一样
                aim_center_target_traj_.clear();
                aim_center_target_traj_.reserve(horizon + 1);
                auto aim_center_target_hit_ctx_opt = get_hit(
                    plan_target,
                    bullet_speed,
                    AutoAimFsm::AIM_WHOLE_CAR_ARMOR,
                    shoot_in_gimbal_odom
                );
                if (!aim_center_target_hit_ctx_opt) {
                    return cmd;
                }
                const auto& aim_center_target_hit_ctx = *aim_center_target_hit_ctx_opt;
                aim_center_target_traj_cp0_ = select_and_get_control_point(
                    aim_center_target_hit_ctx.hit_time_target,
                    bullet_speed,
                    AutoAimFsm::AIM_WHOLE_CAR_ARMOR,
                    shoot_in_gimbal_odom,
                    gimbal_in_gimbal_odom
                );
                aim_center_aim_traj_.clear();
                aim_center_aim_traj_.reserve(horizon + 1);
                if (!build_traj(
                        aim_center_target_traj_,
                        aim_center_aim_traj_,
                        aim_center_target_traj_cp0_,
                        AutoAimFsm::AIM_WHOLE_CAR_ARMOR,
                        horizon,
                        dt
                    ))
                {
                    return cmd;
                }
            }
        } else {
            const int target_forward_idx = ((int)(horizon / 2) + time_in_traj / dt);
            auto replenish_traj = [&](auto& traj_gs,
                                      auto& traj_ap,
                                      const dta_utils::ControlPoint& _cp0,
                                      AutoAimFsm fsm_mode,
                                      int target_forward_idx,
                                      double dt) -> bool {
                if (traj_gs.empty())
                    return false;
                int last_forward_idx =
                    static_cast<int>(std::floor(traj_gs.time_at(traj_gs.size() - 1) / dt));
                for (int i = last_forward_idx + 1; i <= target_forward_idx; ++i) {
                    if (!push_sample(traj_gs, traj_ap, i * dt, _cp0, fsm_mode)) {
                        return false;
                    }
                }
                return true;
            };
            const size_t old_limit_size = limit_traj_.size();
            if (!replenish_traj(
                    limit_traj_,
                    aim_traj_,
                    limit_traj_cp0_,
                    fsm,
                    target_forward_idx,
                    dt
                )) {
                return cmd;
            }
            if (limit_traj_.size() > old_limit_size) {
                if (!mpc_traj_) {
                    limit_traj_.update_limit_after_append(
                        params_.max_yaw_acc,
                        params_.max_pitch_acc,
                        time_in_traj,
                        old_limit_size
                    );
                } else {
                    if (!mpc_traj_->solve(limit_traj_, time_in_traj)) {
                        AWAKENING_ERROR("very_aimer: mpc solve failed");
                        return cmd;
                    }
                }
            }
            if (fsm == AutoAimFsm::AIM_WHOLE_CAR_CENTER) { //瞄准中间的目标和控制不一样
                if (!replenish_traj(
                        aim_center_target_traj_,
                        aim_center_aim_traj_,
                        aim_center_target_traj_cp0_,
                        AutoAimFsm::AIM_WHOLE_CAR_ARMOR,
                        target_forward_idx,
                        dt
                    ))
                {
                    return cmd;
                }
            }
        }

        // 输出节点：vision-d 主 planner 是 HORIZON=100 / DT=0.01 / 输出 index=50，即"提前 0.5 s
        // 的设定值"。移植版原来取第 2 个节点(10 ms)，位置环只拿到 10 ms 提前量，只能几度每秒地爬。
        // 这里按同样的"半时域"取，可用 mpc_out_index 覆盖。
        const int out_node = use_vision_d
            ? (params_.mpc_out_index > 0 ? params_.mpc_out_index : std::max(1, params_.sample_horizon / 2))
            : 0;
        const double eval_time = use_vision_d ? (out_node * dt) : time_in_traj;
        const bool use_center_target = fsm == AutoAimFsm::AIM_WHOLE_CAR_CENTER;
        const dta_utils::ControlPoint& target_traj_cp0 =
            use_center_target ? aim_center_target_traj_cp0_ : limit_traj_cp0_;
        const Trajectory<dta_utils::GimbalState, double>& target_traj = use_center_target
            ? static_cast<const Trajectory<dta_utils::GimbalState, double>&>(aim_center_target_traj_
            )
            : static_cast<const Trajectory<dta_utils::GimbalState, double>&>(limit_traj_);
        const Trajectory<AimPoint, double>& aim_traj =
            use_center_target ? aim_center_aim_traj_ : aim_traj_;
        auto target_gimbal_state = target_traj.Trajectory::state_at(eval_time);
        //目标轨迹，一定击中目标
        auto get_control = [&](double t) {
            if (!mpc_traj_) {
                return limit_traj_.dta_utils::LimitTrajectory::state_at(t);
            } else {
                return mpc_traj_->state_at(t);
            }
        };
        dta_utils::GimbalState control;
        if (use_vision_d) {
            // 位置、速度、加速度三路取同一个节点，避免时基互相矛盾。
            // 节点取半时域（vision-d 的 index 50 / 100），位置设定值才有足够的提前量让位置环跟。
            const auto out_state = mpc_traj_->step_state(static_cast<size_t>(out_node));
            control.yaw_state.p = out_state.yaw_state.p;
            control.yaw_state.v = out_state.yaw_state.v;
            control.yaw_state.a = out_state.yaw_state.a;
            control.pitch_state.p = out_state.pitch_state.p;
            control.pitch_state.v = out_state.pitch_state.v;
            control.pitch_state.a = out_state.pitch_state.a;
        } else {
            control = get_control(eval_time);
        }
        //控制轨迹，轨迹优化后最优控制（并非最优，下位机实际vel acc 可以基于error和上位机规划叠加）
        double control_yaw = angles::normalize_angle(control.yaw_state.p + limit_traj_cp0_.yaw);
        double control_pitch =
            angles::normalize_angle(control.pitch_state.p + limit_traj_cp0_.pitch);
        double target_yaw =
            angles::normalize_angle(target_gimbal_state.yaw_state.p + target_traj_cp0.yaw);
        double target_pitch =
            angles::normalize_angle(target_gimbal_state.pitch_state.p + target_traj_cp0.pitch);
        cmd.timestamp = Clock::now();
        if (params_.low_rate_gate_enable) {
            // 在位置指令进入限速前做保持/跟正门控：保持期间目标坐标不动；
            // 跟正时仍由下面的 cmd_rate_limit_dps 限速，把 1° 级小步摊成少量帧。
            apply_low_rate_gate(control_yaw, control_pitch, _target.this_id, cmd.timestamp);
            // 保持/离散步进不需要速度、加速度前馈，避免重装云台被额外高频激励。
            control.yaw_state.v = 0.0;
            control.yaw_state.a = 0.0;
            control.pitch_state.v = 0.0;
            control.pitch_state.a = 0.0;
        }
        // 下发角速率保护：重建帧 eval_time 归零，命令会直接等于新瞄点（加速度限幅管不住），
        // 打开后把它摊成 2~6 帧的斜坡。<=0 时整段跳过，行为与改动前逐位一致。
        if (params_.cmd_rate_limit_dps > 0.0) {
            const double dt_out = has_last_out_
                ? std::clamp(
                      std::chrono::duration<double>(cmd.timestamp - last_out_time_).count(),
                      0.0,
                      0.1
                  )
                : 0.0;
            const double max_step_deg = params_.cmd_rate_limit_dps * dt_out;
            if (max_step_deg > 0.0) {
                const double dy = angles::to_degrees(angles::shortest_angular_distance(
                    angles::from_degrees(last_out_yaw_deg_), control_yaw
                ));
                if (std::abs(dy) > max_step_deg) {
                    control_yaw = angles::from_degrees(
                        last_out_yaw_deg_ + std::copysign(max_step_deg, dy)
                    );
                }
                const double dp = angles::to_degrees(angles::shortest_angular_distance(
                    angles::from_degrees(last_out_pitch_deg_), control_pitch
                ));
                if (std::abs(dp) > max_step_deg) {
                    control_pitch = angles::from_degrees(
                        last_out_pitch_deg_ + std::copysign(max_step_deg, dp)
                    );
                }
            }
            last_out_yaw_deg_ = angles::to_degrees(control_yaw);
            last_out_pitch_deg_ = angles::to_degrees(control_pitch);
            last_out_time_ = cmd.timestamp;
            has_last_out_ = true;
        }
        cmd.yaw = angles::to_degrees(control_yaw);
        cmd.v_yaw = angles::to_degrees(control.yaw_state.v);
        cmd.a_yaw = angles::to_degrees(std::clamp(control.yaw_state.a, -params_.max_yaw_acc, params_.max_yaw_acc));  // 剪到规划加速度上限后下发；幅值再由 a_send_gain 缩放
        cmd.pitch = angles::to_degrees(control_pitch);
        cmd.v_pitch = angles::to_degrees(control.pitch_state.v);
        cmd.a_pitch = angles::to_degrees(std::clamp(control.pitch_state.a, -params_.max_pitch_acc, params_.max_pitch_acc));  // 同上
        if (params_.cmd_rate_limit_dps > 0.0) {
            // 位置被限速后，v 前馈必须跟着限，否则下位机按未限速的 v 前馈会冲过头、越限更多
            cmd.v_yaw =
                std::clamp(cmd.v_yaw, -params_.cmd_rate_limit_dps, params_.cmd_rate_limit_dps);
            cmd.v_pitch =
                std::clamp(cmd.v_pitch, -params_.cmd_rate_limit_dps, params_.cmd_rate_limit_dps);
        }
        cmd.target_yaw = angles::to_degrees(target_yaw);
        cmd.target_pitch = angles::to_degrees(target_pitch);
        cmd.fly_time = last_fly_time_;
        cmd.appear = true;
        cmd.aim_point = aim_traj.state_at(eval_time);
        cmd.aim_point.frame_id = target.get_target_state().frame_id;
        cmd.select_id = last_select_;
        const bool is_big = target.target_number == ArmorClass::NO1;
        const double half_w =
            (is_big ? params_.shooting_range_w_large : params_.shooting_range_w_small) * 0.5;
        const double half_h = params_.shooting_range_h * 0.5;
        const double min_enable_yaw = angles::from_degrees(params_.min_enable_yaw_deg);
        const double min_enable_pitch = angles::from_degrees(params_.min_enable_pitch_deg);
        const double pitch_factor = std::cos(FIFTTEN_DEGREE_RAD);
        auto cal_enbale_diff = [&](double _t) {
            auto aim_point = aim_traj.state_at(_t);
            const auto& pos = aim_point.pose.translation();
            const double distance = pos.norm();
            auto pose1_in_aim_point = ISO3::Identity();
            pose1_in_aim_point.translation() = Vec3(0, -half_w, 0);
            auto pose2_in_aim_point = ISO3::Identity();
            pose2_in_aim_point.translation() = Vec3(0, half_w, 0);
            auto pose1_in_odom = aim_point.pose * pose1_in_aim_point;
            auto pose2_in_odom = aim_point.pose * pose2_in_aim_point;
            auto yaw1 =
                std::atan2(pose1_in_odom.translation().y(), pose1_in_odom.translation().x());
            auto yaw2 =
                std::atan2(pose2_in_odom.translation().y(), pose2_in_odom.translation().x());
            auto aim_yaw = std::atan2(pos.y(), pos.x());
            double shooting_range_yaw = std::min(
                std::abs(angles::normalize_angle(yaw1 - aim_yaw)),
                std::abs(angles::normalize_angle(yaw2 - aim_yaw))
            ); //直接算两个边缘yaw
            double shooting_range_pitch = std::abs(std::atan2(half_h, distance));
            auto rpy = utils::matrix2rpy<double>(aim_point.pose.linear(), utils::RPYOrder::XYZ);
            shooting_range_pitch *= std::cos(rpy[1]);
            shooting_range_yaw = std::max(shooting_range_yaw, min_enable_yaw);
            shooting_range_pitch = std::max(shooting_range_pitch, min_enable_pitch);
            return std::make_pair(std::abs(shooting_range_yaw), std::abs(shooting_range_pitch));
        };
        auto enable_diff = cal_enbale_diff(eval_time);
        cmd.enable_yaw_diff = angles::to_degrees(enable_diff.first);
        cmd.enable_pitch_diff = angles::to_degrees(enable_diff.second);
        auto abs_angle_error = [](double from, double to) {
            return std::abs(angles::shortest_angular_distance(from, to));
        };
        cmd.fire_advice =
            abs_angle_error(angles::from_degrees(cmd.target_yaw), angles::from_degrees(cmd.yaw))
                < cmd.enable_yaw_diff
            && abs_angle_error(
                   angles::from_degrees(cmd.target_pitch),
                   angles::from_degrees(cmd.pitch)
               ) < cmd.enable_pitch_diff;
        if (fsm != AutoAimFsm::AIM_WHOLE_CAR_CENTER) {
            auto delay_fire = [&](double delay) {
                auto delay_control = get_control(eval_time + delay);
                auto delay_target = target_traj.Trajectory::state_at(eval_time + delay);
                auto delay_enable = cal_enbale_diff(eval_time + delay);
                const double control_yaw =
                    angles::normalize_angle(delay_control.yaw_state.p + limit_traj_cp0_.yaw);
                const double target_yaw =
                    angles::normalize_angle(delay_target.yaw_state.p + target_traj_cp0.yaw);
                const double control_pitch =
                    angles::normalize_angle(delay_control.pitch_state.p + limit_traj_cp0_.pitch);
                const double target_pitch =
                    angles::normalize_angle(delay_target.pitch_state.p + target_traj_cp0.pitch);

                return abs_angle_error(control_yaw, target_yaw) < delay_enable.first
                    && abs_angle_error(control_pitch, target_pitch) < delay_enable.second;
            };
            {
                bool has_can = false;

                double t_check = 0 + params_.fire_delay_min; //发射延迟内不让打弹
                const double max_check_t =
                    use_vision_d ? std::max(0.0, horizon * dt - eval_time) : (horizon / 2.0);
                while (t_check < (0 + params_.fire_delay_max) && t_check <= max_check_t) {
                    if (!delay_fire(+t_check)) {
                        cmd.no_shoot();
                    } else {
                        has_can = true;
                    }
                    t_check += (dt / 2.0);
                }
                // if (!has_can) {
                //     cmd.no_shoot();
                // }
            }
        }

        // 视觉端最后一道开火门控：计划认为可打，还必须等实际云台 yaw 进入目标窗口并保持 10 ms。
        // 这里必须比较“实际云台 yaw”与“弹丸到达时刻的目标 yaw”，也就是 target_traj 的 t=0 点。
        // 注意不能用上面的 target_yaw：它在 eval_time=2*dt(20ms) 处，含义是下发给下位机的
        // 提前量；如果用它做门控，6 rad/s 目标会平白多出约 0.36deg 的门控偏置。
        const auto gimbal_rpy =
            utils::matrix2rpy<double>(gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX);
        const double actual_gimbal_yaw = angles::normalize_angle(gimbal_rpy[2]);
        const auto gate_target_at_impact = target_traj.Trajectory::state_at(0.0);
        const double gate_target_yaw =
            angles::normalize_angle(gate_target_at_impact.yaw_state.p + target_traj_cp0.yaw);
        const double gate_yaw_error = abs_angle_error(actual_gimbal_yaw, gate_target_yaw);
        const bool gate_inside =
            gate_yaw_error < angles::from_degrees(params_.fire_gate_yaw_enter_deg);
        const bool gate_outside =
            gate_yaw_error > angles::from_degrees(params_.fire_gate_yaw_exit_deg);
        const auto gate_now = std::chrono::steady_clock::now();
        if (gate_outside) {
            fire_gate_active_ = false;
        } else if (!fire_gate_active_ && gate_inside) {
            fire_gate_active_ = true;
            fire_gate_since_ = gate_now;
        }
        const bool gate_ready = !params_.fire_gate_enable
            || (fire_gate_active_
                && std::chrono::duration<double>(gate_now - fire_gate_since_).count()
                    >= params_.fire_gate_hold_ms * 1e-3);
        const bool planned_fire = cmd.fire_advice;
        cmd.fire_advice = planned_fire && gate_ready;
        if (planned_fire && !gate_ready
            && std::chrono::duration<double>(gate_now - last_gate_block_log_).count() > 0.5)
        {
            AWAKENING_INFO(
                "fire_gate blocked: gimbal_yaw={:.2f} target_yaw={:.2f} err={:.2f} active={} hold_reached={}",
                angles::to_degrees(actual_gimbal_yaw),
                angles::to_degrees(gate_target_yaw),
                angles::to_degrees(gate_yaw_error),
                fire_gate_active_,
                fire_gate_active_
                    && std::chrono::duration<double>(gate_now - fire_gate_since_).count()
                        >= params_.fire_gate_hold_ms * 1e-3
            );
            last_gate_block_log_ = gate_now;
        }

        last_call_output_valid_ = true;
        return cmd;
    }
    void set_operator_offset(std::pair<double, double> offset) {
        operator_offset_ = offset;
    }
    VeryAimDebugInfo get_debug_info() const noexcept {
        return debug_;
    }

    std::pair<double, double> get_yaw_pitch_offset() const noexcept {
        return std::make_pair(
            base_yaw_offset_rad_ + operator_offset_.first, //操作手在线调偏置
            base_pitch_offset_rad_ + operator_offset_.second
        );
    }
    BallisticTrajectory::Ptr ballistic_trajectory_;
    double base_yaw_offset_rad_;
    double base_pitch_offset_rad_;
    std::pair<double, double> operator_offset_ = std::make_pair(0, 0);
    MPCType::Ptr mpc_traj_;
};
VeryAimer::VeryAimer(const YAML::Node& config) {
    _impl = std::make_unique<Impl>(config);
}
VeryAimer::~VeryAimer() noexcept {
    _impl.reset();
}
GimbalCmd VeryAimer::very_aim(
    const ArmorTarget& target,
    double bullet_speed,
    const AutoAimFsm& fsm,
    const ISO3& shoot_in_gimbal_odom,
    const ISO3& gimbal_in_gimbal_odom
) {
    return _impl->very_aim(target, bullet_speed, fsm, shoot_in_gimbal_odom, gimbal_in_gimbal_odom);
}
VeryAimDebugInfo VeryAimer::get_debug_info() const {
    return _impl->get_debug_info();
}
bool VeryAimer::uses_vision_d_mpc() const noexcept {
    return _impl->uses_vision_d_mpc();
}
MpcMode VeryAimer::mpc_mode() const noexcept {
    return _impl->mpc_mode();
}
const char* VeryAimer::mpc_mode_name(MpcMode mode) noexcept {
    switch (mode) {
    case MpcMode::VisionD: return "vision_d";
    case MpcMode::Awakening: return "awakening";
    }
    return "unknown";
}

std::pair<double, double> VeryAimer::get_yaw_pitch_offset() {
    return _impl->get_yaw_pitch_offset();
}
void VeryAimer::set_operator_offset(std::pair<double, double> offset) {
    _impl->set_operator_offset(offset);
}
} // namespace awakening::auto_aim
