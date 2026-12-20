#include "angles.h"
#include "ascii_banner.hpp"
#include "daedalus_interface/shm_layout.hpp"
#include "tasks/auto_aim/armor_track/motion_model.hpp"
#include "tasks/auto_buff/rune_control/rune_aimer.hpp"
#include "tasks/auto_buff/rune_detect/rune_detector.hpp"
#include "tasks/auto_buff/rune_track/rune_target.hpp"
#include "tasks/auto_buff/rune_track/rune_tracker.hpp"
#include "tasks/auto_buff/type.hpp"
#include "tasks/base/ballistic_trajectory.hpp"
#include "tasks/base/wheel_odometry.hpp"
#include "utils/drivers/camera_factory.hpp"
#include "utils/io/video_save.hpp"
#include "utils/io/serial_trace.hpp"
#include "utils/io/timing_csv.hpp"
#include "utils/plotter.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#ifdef USE_RERUN
    #include "_rerun/recorder.hpp"
    #include "_rerun/tf.hpp"
#endif
#ifdef USE_ROS2
    #include "_rcl/node.hpp"
    #include "_rcl/tf.hpp"
    #include "_rcl/visual/armor.hpp"
    #include "_rcl/visual/armor_target.hpp"
    #include "sensor_msgs/msg/camera_info.hpp"
    #include "sensor_msgs/msg/image.hpp"
    #include <rclcpp/qos.hpp>
#endif
#include "backward-cpp/backward.hpp"
#ifdef USE_Daedalus
    #include "daedalus_interface/shm_client.hpp"
#endif
#include "param_deliver.h"
#include "runtime/config.hpp"
#include "runtime/frame_plan_loop.hpp"
#include "tasks/auto_aim/armor_control/very_aimer.hpp"
#include "tasks/auto_aim/armor_detect/armor_detector.hpp"
#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/auto_aim/armor_track/armor_tracker.hpp"
#include "tasks/auto_aim/auto_aim_fsm.hpp"
#include "tasks/auto_aim/type.hpp"
#include "tasks/base/common.hpp"
#include "tasks/base/web.hpp"
#include "utils/buffer.hpp"
#include "utils/common/image.hpp"
#include "utils/common/type_common.hpp"
#include "utils/drivers/command_protocol.hpp"
#include "utils/drivers/serial_driver.hpp"
#include "utils/drivers/telemetry_protocol.hpp"
#include "utils/drivers/vision_command_guard.hpp"
#include "utils/logger.hpp"
#include "utils/runtime_tf.hpp"
#include "utils/scheduler/scheduler.hpp"
#include "utils/semaphore_guard.hpp"
#include "utils/signal_guard.hpp"
#include "utils/utils.hpp"
namespace backward {
static backward::SignalHandling sh;
}
using namespace awakening;
enum class Mode : int { AutoAim = 0, AutoBuff = 1 };
Mode str_to_Mode(std::string str) {
    str = utils::to_upper(str);
    if (str == "AUTO_AIM") {
        return Mode::AutoAim;
    } else if (str == "AUTO_BUFF") {
        return Mode::AutoBuff;
    } else {
        throw std::invalid_argument("Invalid mode string");
    }
}
enum class SimpleFrame : int { ODOM, GIMBAL_ODOM, GIMBAL, CAMERA, CAMERA_CV, SHOOT, N };

using SimpleRobotTF = utils::tf::RobotTF<SimpleFrame, static_cast<size_t>(SimpleFrame::N), false>;

std::string SimpleFrame_to_str(int frame) {
    constexpr const char* details[] = { "odom",   "gimbal_odom", "gimbal",
                                        "camera", "camera_cv",   "shoot" };
    return std::string(details[frame]);
}
std::string SimpleFrame_to_str(SimpleFrame frame) {
    return SimpleFrame_to_str(std::to_underlying(frame));
}
struct CameraTag {};
struct SerialTag {};
struct DetectTag {};
struct FrameTag {};

using CameraIO = IOPair<CameraTag, ImageFrame>;
using SerialIO = IOPair<SerialTag, std::vector<uint8_t>>;
using CommonFrameIo = IOPair<FrameTag, CommonFrame>;
struct Detection {
    std::optional<std::vector<auto_aim::Armors>> armors;
    std::optional<std::vector<auto_buff::RuneDetection>> rune;
    std::optional<TimePoint> detect_start;
};
using DetIo = IOPair<DetectTag, Detection>;
struct LogCtx {
    int camera_count = 0;
    int detect_count = 0;
    int track_count = 0;
    int solve_count = 0;
    int serial_count = 0;
    int found_count = 0;
    int ekf_count = 0;
    double latency_ms_total = 0.0;
    void reset() {
        *this = {};
    }
};
struct AutoExposureCfg {
    double target_brightness = 0.0;
    double step_gain = 0.0;
    double decay_step = 0.0;
    double tolerance = 0.0;
    double exposure_min = 0.0;
    double exposure_max = 0.0;
    double control_interval_ms = 0.0;

    explicit AutoExposureCfg(const YAML::Node& c):
        target_brightness(c["target_brightness"].as<double>()),
        step_gain(c["step_gain"].as<double>()),
        decay_step(c["decay_step"].as<double>()),
        tolerance(c["tolerance"].as<double>()),
        exposure_min(c["exposure_min"].as<double>()),
        exposure_max(c["exposure_max"].as<double>()),
        control_interval_ms(c["control_interval_ms"].as<double>()) {}
};
// 重装专用输出层：只作用于 heavy_engineer 的装甲板瞄准路径，不改共用 very_aimer/standard。
// 1) 死区保持：期望 yaw/pitch 相对上一次下发值未超过死区时，保持上一次下发值；
// 2) 单板单发：同一跟踪目标下，每块装甲板（armor id 0..3）最多触发一次开火脉冲。
struct HeavyOutputCfg {
    bool deadband_enable = true;
    double yaw_deadband_deg = 1.0;
    double pitch_deadband_deg = 0.8;
    bool single_shot_per_armor = true;
    double fire_pulse_ms = 100.0;
    // 只允许在装甲板中间区域开火（相对 enable_yaw_diff/pitch_diff 的比例）；
    // 触发后保持一段连续 fireflag，避免 1~2 帧脉冲拨弹盘来不及响应。
    double fire_center_window_ratio = 0.35;
    double fire_center_exit_ratio = 0.6;
    double single_shot_reset_ms = 2000.0;
    double target_lost_reset_ms = 1500.0;
    // pitch 用最近窗口的中位数代替瞬时值，并按 stay 周期离散更新，避免死区把噪声锁成上下跳变。
    bool pitch_median_filter_enable = true;
    double pitch_median_window_ms = 1000.0;
    double pitch_stay_ms = 200.0;
    // yaw 跳变门控：同一目标下目标 yaw 相对已接受值突变超过阈值时先保持上一次下发值，
    // 只有连续稳定 confirm_ms 后才接受；TEMP_LOST/无匹配期间也保持上一次有效 yaw。
    bool yaw_jump_gate_enable = true;
    double yaw_jump_threshold_deg = 2.0;
    double yaw_jump_confirm_ms = 150.0;
    double yaw_jump_stable_tol_deg = 0.5;
    bool yaw_jump_hold_on_temp_lost = true;
    // yaw 中位数滤波：对已通过跳变门控的中心 yaw 做最近 500ms 滑窗中位数，
    // 进一步压掉短时观测噪声；真实中心慢速移动仍会通过中位数逐渐体现。
    bool yaw_median_filter_enable = true;
    double yaw_median_window_ms = 500.0;
};

class HeavyOutputController {
public:
    explicit HeavyOutputController(const YAML::Node& config) {
        if (const auto node = config["heavy_output"]) {
            deadband_enable_ = node["deadband_enable"].as<bool>(deadband_enable_);
            yaw_deadband_deg_ = node["yaw_deadband_deg"].as<double>(yaw_deadband_deg_);
            pitch_deadband_deg_ = node["pitch_deadband_deg"].as<double>(pitch_deadband_deg_);
            single_shot_per_armor_ =
                node["single_shot_per_armor"].as<bool>(single_shot_per_armor_);
            fire_pulse_ms_ = node["fire_pulse_ms"].as<double>(fire_pulse_ms_);
            fire_center_window_ratio_ = node["fire_center_window_ratio"]
                .as<double>(fire_center_window_ratio_);
            fire_center_exit_ratio_ =
                node["fire_center_exit_ratio"].as<double>(fire_center_exit_ratio_);
            single_shot_reset_ms_ =
                node["single_shot_reset_ms"].as<double>(single_shot_reset_ms_);
            target_lost_reset_ms_ =
                node["target_lost_reset_ms"].as<double>(target_lost_reset_ms_);
            pitch_median_filter_enable_ =
                node["pitch_median_filter_enable"].as<bool>(pitch_median_filter_enable_);
            pitch_median_window_ms_ =
                node["pitch_median_window_ms"].as<double>(pitch_median_window_ms_);
            pitch_stay_ms_ =
                node["pitch_stay_ms"].as<double>(pitch_stay_ms_);
            yaw_jump_gate_enable_ =
                node["yaw_jump_gate_enable"].as<bool>(yaw_jump_gate_enable_);
            yaw_jump_threshold_deg_ =
                node["yaw_jump_threshold_deg"].as<double>(yaw_jump_threshold_deg_);
            yaw_jump_confirm_ms_ =
                node["yaw_jump_confirm_ms"].as<double>(yaw_jump_confirm_ms_);
            yaw_jump_stable_tol_deg_ =
                node["yaw_jump_stable_tol_deg"].as<double>(yaw_jump_stable_tol_deg_);
            yaw_jump_hold_on_temp_lost_ =
                node["yaw_jump_hold_on_temp_lost"].as<bool>(yaw_jump_hold_on_temp_lost_);
            yaw_median_filter_enable_ =
                node["yaw_median_filter_enable"].as<bool>(yaw_median_filter_enable_);
            yaw_median_window_ms_ =
                node["yaw_median_window_ms"].as<double>(yaw_median_window_ms_);
        }
        if (!std::isfinite(yaw_deadband_deg_) || yaw_deadband_deg_ < 0.0) {
            yaw_deadband_deg_ = 0.0;
        }
        if (!std::isfinite(pitch_deadband_deg_) || pitch_deadband_deg_ < 0.0) {
            pitch_deadband_deg_ = 0.0;
        }
        if (!std::isfinite(fire_pulse_ms_) || fire_pulse_ms_ < 0.0) {
            fire_pulse_ms_ = 0.0;
        }
        if (!std::isfinite(fire_center_window_ratio_)
            || fire_center_window_ratio_ <= 0.0)
        {
            fire_center_window_ratio_ = 0.35;
        }
        fire_center_window_ratio_ = std::min(fire_center_window_ratio_, 1.0);
        if (!std::isfinite(fire_center_exit_ratio_)
            || fire_center_exit_ratio_ < fire_center_window_ratio_)
        {
            fire_center_exit_ratio_ = fire_center_window_ratio_;
        }
        fire_center_exit_ratio_ = std::min(fire_center_exit_ratio_, 1.0);
        if (!std::isfinite(single_shot_reset_ms_) || single_shot_reset_ms_ < 0.0) {
            single_shot_reset_ms_ = 0.0;
        }
        if (!std::isfinite(target_lost_reset_ms_) || target_lost_reset_ms_ < 0.0) {
            target_lost_reset_ms_ = 0.0;
        }
        if (!std::isfinite(pitch_median_window_ms_) || pitch_median_window_ms_ <= 0.0) {
            pitch_median_window_ms_ = 1000.0;
        }
        if (!std::isfinite(pitch_stay_ms_) || pitch_stay_ms_ < 0.0) {
            pitch_stay_ms_ = 0.0;
        }
        if (!std::isfinite(yaw_jump_threshold_deg_) || yaw_jump_threshold_deg_ <= 0.0) {
            yaw_jump_threshold_deg_ = 2.0;
        }
        if (!std::isfinite(yaw_jump_confirm_ms_) || yaw_jump_confirm_ms_ < 0.0) {
            yaw_jump_confirm_ms_ = 0.0;
        }
        if (!std::isfinite(yaw_jump_stable_tol_deg_) || yaw_jump_stable_tol_deg_ < 0.0) {
            yaw_jump_stable_tol_deg_ = 0.5;
        }
        if (!std::isfinite(yaw_median_window_ms_) || yaw_median_window_ms_ <= 0.0) {
            yaw_median_window_ms_ = 500.0;
        }
        AWAKENING_INFO(
            "heavy_output: deadband={} yaw_db={:.2f} deg pitch_db={:.2f} deg "
            "pitch_median={} pitch_win={:.0f} ms pitch_stay={:.0f} ms "
            "single_shot={} pulse={:.0f} ms center_win={:.2f} center_exit={:.2f} "
            "single_shot_reset={:.0f} ms "
            "target_lost_reset={:.0f} ms "
            "yaw_jump_gate={} yaw_jump_thr={:.2f} deg confirm={:.0f} ms "
            "stable_tol={:.2f} deg temp_lost_hold={} yaw_median={} yaw_median_win={:.0f} ms",
            deadband_enable_ ? "on" : "off",
            yaw_deadband_deg_,
            pitch_deadband_deg_,
            pitch_median_filter_enable_ ? "on" : "off",
            pitch_median_window_ms_,
            pitch_stay_ms_,
            single_shot_per_armor_ ? "on" : "off",
            fire_pulse_ms_,
            fire_center_window_ratio_,
            fire_center_exit_ratio_,
            single_shot_reset_ms_,
            target_lost_reset_ms_,
            yaw_jump_gate_enable_ ? "on" : "off",
            yaw_jump_threshold_deg_,
            yaw_jump_confirm_ms_,
            yaw_jump_stable_tol_deg_,
            yaw_jump_hold_on_temp_lost_ ? "on" : "off",
            yaw_median_filter_enable_ ? "on" : "off",
            yaw_median_window_ms_
        );
    }

    void apply(
        GimbalCmd& cmd,
        const auto_aim::ArmorTarget& target,
        bool fire_allowed,
        const TimePoint& now
    ) {
        if (!cmd.appear || !cmd.is_valid()) {
            cmd.fire_advice = false;
            return;
        }

        // 目标短暂丢失（TEMP_LOST）不清记录；超过阈值才视为新目标重新计数。
        if (has_last_valid_
            && elapsed_ms(now, last_valid_) > target_lost_reset_ms_)
        {
            reset_tracking_state();
        }
        last_valid_ = now;
        has_last_valid_ = true;

        const int target_number = static_cast<int>(target.target_number);
        if (last_target_number_ >= 0 && target_number != last_target_number_) {
            reset_tracking_state();
        }
        last_target_number_ = target_number;

        const double raw_yaw_deg = cmd.yaw;
        const double raw_pitch_deg = cmd.pitch;
        const bool tracker_temp_lost =
            target.track_state.tracker_state == auto_aim::ArmorTarget::TrackState::TEMP_LOST
            || target.last_match_count <= 0;
        bool yaw_blocked_by_gate = false;
        const bool yaw_update_allowed = has_held_
            ? gate_yaw_update(raw_yaw_deg, tracker_temp_lost, now, yaw_blocked_by_gate)
            : true;
        double desired_yaw_deg = raw_yaw_deg;
        if (yaw_median_filter_enable_ && yaw_update_allowed) {
            yaw_history_.emplace_back(now, raw_yaw_deg);
            while (!yaw_history_.empty()
                   && elapsed_ms(now, yaw_history_.front().first) > yaw_median_window_ms_)
            {
                yaw_history_.pop_front();
            }
            while (yaw_history_.size() > 4000) {
                yaw_history_.pop_front();
            }
            desired_yaw_deg = yaw_history_median(raw_yaw_deg);
        }

        if (cmd.select_id != last_select_id_) {
            pitch_history_.clear();
            has_last_pitch_update_ = false;
            pulse_active_ = false;
            last_select_id_ = cmd.select_id;
        }
        if (deadband_enable_ && pitch_median_filter_enable_) {
            pitch_history_.emplace_back(now, raw_pitch_deg);
            while (!pitch_history_.empty()
                   && elapsed_ms(now, pitch_history_.front().first) > pitch_median_window_ms_)
            {
                pitch_history_.pop_front();
            }
            while (pitch_history_.size() > 2000) {
                pitch_history_.pop_front();
            }
        }

        if (!has_held_) {
            has_held_ = true;
            held_yaw_deg_ = desired_yaw_deg;
            accepted_yaw_deg_ = raw_yaw_deg;
            has_accepted_yaw_ = true;
            yaw_jump_pending_ = false;
            held_pitch_deg_ = raw_pitch_deg;
            if (deadband_enable_ && pitch_median_filter_enable_) {
                last_pitch_update_ = now;
                has_last_pitch_update_ = true;
            }
        } else {
            if (yaw_update_allowed) {
                const double yaw_err = std::abs(
                    angles::shortest_angular_distance_degrees(held_yaw_deg_, desired_yaw_deg)
                );
                if (yaw_err > yaw_deadband_deg_) {
                    held_yaw_deg_ = desired_yaw_deg;
                }
            }
            if (deadband_enable_ && pitch_median_filter_enable_) {
                // 按 stay 周期更新一次：取最近一段观测窗口的中位数，hold 期间保持不变。
                if (!has_last_pitch_update_ || pitch_stay_ms_ <= 0.0
                    || elapsed_ms(now, last_pitch_update_) >= pitch_stay_ms_)
                {
                    held_pitch_deg_ = pitch_history_median();
                    last_pitch_update_ = now;
                    has_last_pitch_update_ = true;
                }
            } else {
                const double pitch_err = std::abs(
                    angles::shortest_angular_distance_degrees(held_pitch_deg_, raw_pitch_deg)
                );
                if (pitch_err > pitch_deadband_deg_) {
                    held_pitch_deg_ = raw_pitch_deg;
                }
            }
        }
        if (deadband_enable_) {
            cmd.yaw = held_yaw_deg_;
            cmd.pitch = held_pitch_deg_;
            // 保持/离散跳步不再叠加 v/a 前馈，避免重装云台被额外激励。
            cmd.v_yaw = 0.0;
            cmd.v_pitch = 0.0;
            cmd.a_yaw = 0.0;
            cmd.a_pitch = 0.0;
        } else if (yaw_median_filter_enable_ && yaw_update_allowed) {
            // 关闭死区时仍输出中位数滤波后的 yaw；拒绝期间保持上一次有效值。
            cmd.yaw = desired_yaw_deg;
        } else if (yaw_blocked_by_gate) {
            // 即使关闭死区，yaw 跳变门控拒绝时也必须保持上一次有效下发值。
            cmd.yaw = held_yaw_deg_;
        }

        if (pulse_active_ && now >= pulse_end_) {
            pulse_active_ = false;
        }
        if (!fire_allowed) {
            pulse_active_ = false;
            cmd.fire_advice = false;
            return;
        }

        const int armor_count = auto_aim::armor_num_by_armor_class(target.target_number);
        const int plate_id = cmd.select_id;
        const bool plate_valid = plate_id >= 0 && plate_id < armor_count && plate_id < 32;
        const double yaw_err_deg = std::abs(
            angles::shortest_angular_distance_degrees(cmd.yaw, cmd.target_yaw)
        );
        const double pitch_err_deg = std::abs(
            angles::shortest_angular_distance_degrees(cmd.pitch, cmd.target_pitch)
        );
        const bool aligned = plate_valid
            && yaw_err_deg <= cmd.enable_yaw_diff * fire_center_window_ratio_
            && pitch_err_deg <= cmd.enable_pitch_diff * fire_center_window_ratio_;
        const bool still_in_fire_window = plate_valid
            && yaw_err_deg <= cmd.enable_yaw_diff * fire_center_exit_ratio_
            && pitch_err_deg <= cmd.enable_pitch_diff * fire_center_exit_ratio_;

        if (!single_shot_per_armor_) {
            cmd.fire_advice = cmd.fire_advice && aligned;
            return;
        }

        if (pulse_active_) {
            // 触发后连续保持 fireflag，期间若已明显偏离中间窗口则提前结束，保证精度。
            if (still_in_fire_window) {
                cmd.fire_advice = true;
                return;
            }
            pulse_active_ = false;
            cmd.fire_advice = false;
            return;
        }

        // 单板单发锁按每块板独立计时，超过 single_shot_reset_ms 后允许再次击打该板。
        if (single_shot_reset_ms_ > 0.0) {
            for (int i = 0; i < armor_count && i < 32; ++i) {
                if (((fired_mask_ >> i) & 1U) != 0
                    && elapsed_ms(now, plate_fired_at_[i]) >= single_shot_reset_ms_)
                {
                    fired_mask_ &= ~(1U << i);
                }
            }
        }

        const bool already_fired = plate_valid && ((fired_mask_ >> plate_id) & 1U) != 0;
        if (plate_valid && aligned && !already_fired && cmd.fire_advice) {
            fired_mask_ |= (1U << plate_id);
            plate_fired_at_[plate_id] = now;
            const auto pulse_duration = std::chrono::duration_cast<TimePoint::duration>(
                std::chrono::duration<double, std::milli>(fire_pulse_ms_)
            );
            pulse_active_ = fire_pulse_ms_ > 0.0;
            pulse_end_ = now + pulse_duration;
            cmd.fire_advice = true;
            AWAKENING_INFO(
                "heavy_output: single shot plate={} yaw_err={:.2f} deg pitch_err={:.2f} deg "
                "fired_mask=0x{:x} ({}/{})",
                plate_id,
                yaw_err_deg,
                pitch_err_deg,
                fired_mask_,
                __builtin_popcount(fired_mask_),
                armor_count
            );
        } else {
            cmd.fire_advice = false;
        }
    }

private:
    bool gate_yaw_update(
        double raw_yaw_deg,
        bool tracker_temp_lost,
        const TimePoint& now,
        bool& blocked
    ) {
        blocked = false;
        if (!yaw_jump_gate_enable_ || !has_accepted_yaw_ || !has_held_) {
            return true;
        }
        if (yaw_jump_hold_on_temp_lost_ && tracker_temp_lost) {
            yaw_jump_pending_ = false;
            blocked = true;
            log_yaw_jump_hold("temp_lost", raw_yaw_deg, now);
            return false;
        }

        const double delta = std::abs(
            angles::shortest_angular_distance_degrees(accepted_yaw_deg_, raw_yaw_deg)
        );
        if (!yaw_jump_pending_) {
            if (delta <= yaw_jump_threshold_deg_) {
                // 正常变化：逐步更新已接受中心，不改变原有死区跟随逻辑。
                accepted_yaw_deg_ = raw_yaw_deg;
                return true;
            }
            start_yaw_jump_pending(raw_yaw_deg, now);
            blocked = true;
            log_yaw_jump_hold("jump_rejected", raw_yaw_deg, now);
            return false;
        }

        const double pending_dev = std::abs(
            angles::shortest_angular_distance_degrees(yaw_jump_center_deg_, raw_yaw_deg)
        );
        if (delta <= yaw_jump_threshold_deg_) {
            // 尖峰回来了，取消待确认值。
            yaw_jump_pending_ = false;
            accepted_yaw_deg_ = raw_yaw_deg;
            return true;
        }
        if (pending_dev > yaw_jump_stable_tol_deg_) {
            // 候选值在确认窗口内不稳定，重新开始计时。
            start_yaw_jump_pending(raw_yaw_deg, now);
            blocked = true;
            return false;
        }
        if (elapsed_ms(now, yaw_jump_start_) >= yaw_jump_confirm_ms_) {
            accepted_yaw_deg_ = raw_yaw_deg;
            yaw_jump_pending_ = false;
            AWAKENING_INFO(
                "heavy_output: yaw jump confirmed new_yaw={:.2f} deg (held_yaw={:.2f} deg)",
                raw_yaw_deg,
                held_yaw_deg_
            );
            return true;
        }
        blocked = true;
        return false;
    }

    void start_yaw_jump_pending(double raw_yaw_deg, const TimePoint& now) noexcept {
        yaw_jump_pending_ = true;
        yaw_jump_start_ = now;
        yaw_jump_center_deg_ = raw_yaw_deg;
    }

    void log_yaw_jump_hold(
        const char* reason,
        double raw_yaw_deg,
        const TimePoint& now
    ) {
        if (has_yaw_gate_log_ && elapsed_ms(now, last_yaw_gate_log_) < 500.0) {
            return;
        }
        has_yaw_gate_log_ = true;
        last_yaw_gate_log_ = now;
        AWAKENING_INFO(
            "heavy_output: yaw gate hold reason={} raw_yaw={:.2f} deg accepted_yaw={:.2f} deg "
            "held_yaw={:.2f} deg",
            reason,
            raw_yaw_deg,
            accepted_yaw_deg_,
            held_yaw_deg_
        );
    }

    void reset_tracking_state() noexcept {
        has_held_ = false;
        has_accepted_yaw_ = false;
        accepted_yaw_deg_ = 0.0;
        yaw_jump_pending_ = false;
        yaw_jump_start_ = {};
        yaw_jump_center_deg_ = 0.0;
        yaw_history_.clear();
        fired_mask_ = 0;
        plate_fired_at_.fill(TimePoint {});
        pitch_history_.clear();
        last_select_id_ = -1;
        has_last_pitch_update_ = false;
        pulse_active_ = false;
    }

    double pitch_history_median() const {
        if (pitch_history_.empty()) {
            return held_pitch_deg_;
        }
        std::vector<double> values;
        values.reserve(pitch_history_.size());
        for (const auto& [_, value]: pitch_history_) {
            values.push_back(value);
        }
        const std::size_t mid = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + mid, values.end());
        const double hi = values[mid];
        if ((values.size() & 1U) != 0) {
            return hi;
        }
        const double lo = *std::max_element(values.begin(), values.begin() + mid);
        return 0.5 * (lo + hi);
    }

    double yaw_history_median(double fallback) const {
        if (yaw_history_.empty()) {
            return fallback;
        }
        // 先以最新样本为参考做角度解缠，避免 ±180° 附近直接取中位数出错。
        const double ref = yaw_history_.back().second;
        std::vector<double> offsets;
        offsets.reserve(yaw_history_.size());
        for (const auto& [_, value]: yaw_history_) {
            offsets.push_back(
                angles::shortest_angular_distance_degrees(ref, value)
            );
        }
        const std::size_t mid = offsets.size() / 2;
        std::nth_element(offsets.begin(), offsets.begin() + mid, offsets.end());
        const double hi = offsets[mid];
        double med_offset = hi;
        if ((offsets.size() & 1U) == 0) {
            const double lo =
                *std::max_element(offsets.begin(), offsets.begin() + mid);
            med_offset = 0.5 * (lo + hi);
        }
        return angles::normalize_degrees(ref + med_offset);
    }

    static double elapsed_ms(const TimePoint& now, const TimePoint& then) noexcept {
        return std::chrono::duration<double, std::milli>(now - then).count();
    }

    bool deadband_enable_ = true;
    double yaw_deadband_deg_ = 1.0;
    double pitch_deadband_deg_ = 0.8;
    bool single_shot_per_armor_ = true;
    double fire_pulse_ms_ = 100.0;
    double fire_center_window_ratio_ = 0.35;
    double fire_center_exit_ratio_ = 0.6;
    double single_shot_reset_ms_ = 2000.0;
    double target_lost_reset_ms_ = 1500.0;
    bool pitch_median_filter_enable_ = true;
    double pitch_median_window_ms_ = 1000.0;
    double pitch_stay_ms_ = 200.0;
    bool yaw_jump_gate_enable_ = true;
    double yaw_jump_threshold_deg_ = 2.0;
    double yaw_jump_confirm_ms_ = 150.0;
    double yaw_jump_stable_tol_deg_ = 0.5;
    bool yaw_jump_hold_on_temp_lost_ = true;
    bool yaw_median_filter_enable_ = true;
    double yaw_median_window_ms_ = 500.0;

    bool has_held_ = false;
    double held_yaw_deg_ = 0.0;
    double held_pitch_deg_ = 0.0;
    bool has_accepted_yaw_ = false;
    double accepted_yaw_deg_ = 0.0;
    bool yaw_jump_pending_ = false;
    TimePoint yaw_jump_start_ {};
    double yaw_jump_center_deg_ = 0.0;
    bool has_yaw_gate_log_ = false;
    TimePoint last_yaw_gate_log_ {};
    int last_target_number_ = -1;
    int last_select_id_ = -1;
    bool has_last_valid_ = false;
    TimePoint last_valid_ {};
    std::deque<std::pair<TimePoint, double>> pitch_history_;
    std::deque<std::pair<TimePoint, double>> yaw_history_;
    TimePoint last_pitch_update_ {};
    bool has_last_pitch_update_ = false;
    std::uint32_t fired_mask_ = 0;
    std::array<TimePoint, 32> plate_fired_at_ {};
    bool pulse_active_ = false;
    TimePoint pulse_end_ {};
};

bool is_web_running() {
    static std::atomic<bool> cached { true };
    utils::dt_once(
        [&]() {
            const int ret = std::system("pgrep -x wust_vision_web > /dev/null 2>&1");
            cached = (ret == 0);
        },
        std::chrono::duration<double>(1.0)
    );
    bool running = cached.load();
#ifdef USE_RERUN
    running = running || rerun_visual::Recorder::instance().enabled();
#endif
    return running;
}
static constexpr auto RECORD_FOLDER_PATH_ARR = utils::concat(ROOT_DIR, "/record/auto_aim");
static constexpr std::string_view RECORD_FOLDER_PATH(RECORD_FOLDER_PATH_ARR.data());

int main(int argc, char** argv) {
    print_banner();
    auto& signal = utils::SignalGuard::instance();
    logger::init(spdlog::level::trace);

    bool debug = false;
    std::string config_path;
    std::string robot_name;
    auto first_arg = utils::get_arg(1, argc, argv);
    if (first_arg) {
        robot_name = first_arg.value();
        config_path = get_robot_config_path(robot_name).value_or(robot_name);
    } else {
        return 1;
    }
    auto second_arg = utils::get_arg(2, argc, argv);
    if (second_arg) {
        debug = second_arg.value() == "true";
    }
    // --plot / --plot=<port> / --debug-udp（与 vision-d 的参数名保持一致）：
    // 打开逐帧曲线发送，独立于 Web 前端是否在运行。
    bool plot_enabled = false;
    uint16_t plot_port = 9870;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i] ? argv[i] : "";
        if (arg == "--plot" || arg == "--debug-udp") {
            plot_enabled = awakening::utils::set_plot_target();
        } else if (arg.rfind("--plot=", 0) == 0) {
            plot_port = 9870;
            try {
                plot_port = static_cast<uint16_t>(std::stoi(arg.substr(7)));
            } catch (...) {
                plot_port = 9870;
            }
            plot_enabled = awakening::utils::set_plot_target("127.0.0.1", plot_port);
        }
    }
    if (plot_enabled) {
        AWAKENING_INFO("plot: 逐帧曲线已发往 UDP 127.0.0.1:{}（PlotJuggler UDP Server）", plot_port);
    }
    auto config = YAML::LoadFile(config_path);
    Scheduler s;
    std::atomic<Mode> mode = str_to_Mode(config["mode"].as<std::string>());
    std::atomic<EnemyColor> enemy_color =
        enemy_color_from_string(config["enemy_color"].as<std::string>());
    std::atomic<double> bullet_speed = config["bullet_speed"].as<double>();
#ifdef USE_ROS2
    rcl::RclcppNode rcl_node("awakening");
    rcl::TF rcl_tf(rcl_node);
#endif
    bool use_daedalus = false;
#ifdef USE_Daedalus
    std::unique_ptr<talos::ipc::ShmClient> daedalus_shm_client;
    if (config["use_sim"].as<bool>()) {
        auto client = talos::ipc::ShmClient::connect();
        if (!client) {
            AWAKENING_ERROR("Failed to connect to talos::ipc::ShmClient");
            return 1;
        } else {
            use_daedalus = true;
            daedalus_shm_client = std::make_unique<talos::ipc::ShmClient>(std::move(*client));
        }
    }
#endif
    std::unique_ptr<SerialDriver> serial;
    if (!use_daedalus && config["serial"]["enable"].as<bool>()) {
        serial = std::make_unique<SerialDriver>(config["serial"], s);
    }
    VisionCommandGuard::Params command_guard_params;
    if (const auto guard = config["serial"]["command_guard"]) {
        command_guard_params.acquire_ms =
            guard["acquire_ms"].as<int>(command_guard_params.acquire_ms);
        command_guard_params.fire_settle_ms =
            guard["fire_settle_ms"].as<int>(command_guard_params.fire_settle_ms);
        command_guard_params.min_distance_m =
            guard["min_distance_m"].as<double>(command_guard_params.min_distance_m);
        command_guard_params.max_distance_m =
            guard["max_distance_m"].as<double>(command_guard_params.max_distance_m);
        command_guard_params.max_yaw_jump_deg =
            guard["max_yaw_jump_deg"].as<double>(command_guard_params.max_yaw_jump_deg);
        command_guard_params.max_pitch_jump_deg =
            guard["max_pitch_jump_deg"].as<double>(command_guard_params.max_pitch_jump_deg);
        command_guard_params.max_yaw_rate_deg_s =
            guard["max_yaw_rate_deg_s"].as<double>(command_guard_params.max_yaw_rate_deg_s);
        command_guard_params.max_pitch_rate_deg_s =
            guard["max_pitch_rate_deg_s"].as<double>(command_guard_params.max_pitch_rate_deg_s);
        command_guard_params.filter_time_constant_s = guard["filter_time_constant_s"].as<double>(
            command_guard_params.filter_time_constant_s
        );
        command_guard_params.fire_alignment_tolerance_deg =
            guard["fire_alignment_tolerance_deg"].as<double>(
                command_guard_params.fire_alignment_tolerance_deg
            );
        command_guard_params.reset_on_target_change =
            guard["reset_on_target_change"].as<bool>(
                command_guard_params.reset_on_target_change
            );
    }
    VisionCommandGuard command_guard(command_guard_params);
    const std::string command_guard_profile =
        config["serial"]["command_guard"]["profile"].as<std::string>("custom");
    const bool command_guard_bypass = command_guard_profile == "raw";

    auto camera_config = config["camera"];
    std::unique_ptr<Camera> camera;
    utils::SignalGuard::add_callback([&]() {
        if (camera) {
            camera->stop();
        }
    });
    if (!use_daedalus) {
        camera = create_camera(camera_config, s, "daheng");
        camera->init();
        if (!camera->is_running()) {
            return 0;
        }
    }
    std::unique_ptr<VideoSaver> video_saver;
    std::shared_ptr<SerialTrace> serial_trace;
    std::atomic<uint64_t> video_frame_index {0};
    if (config["record"]["enable"].as<bool>()) {
        const std::string video_path =
            VideoSaver::generate_record_filename(RECORD_FOLDER_PATH.data());
        video_saver =
            std::make_unique<VideoSaver>(video_path, VideoSaver::Mode::NonBlocking);
        std::string trace_path = video_path;
        if (trace_path.size() >= 4) {
            trace_path = trace_path.substr(0, trace_path.size() - 4) + ".csv";
        }
        serial_trace = std::make_shared<SerialTrace>(trace_path, video_path);
        AWAKENING_INFO("record video={} serial_trace={}", video_path, trace_path);
    }
    if (serial && serial_trace) {
        serial->set_trace_callbacks(
            [serial_trace](
                const TongjiTelemetry& telemetry,
                const uint8_t* raw,
                size_t size,
                TelemetryStream::Clock::time_point
            ) { serial_trace->log_rx(telemetry, raw, size); },
            [serial_trace](
                const std::vector<uint8_t>& command,
                TelemetryStream::Clock::time_point
            ) { serial_trace->log_tx(command); }
        );
    }
    CameraInfo camera_info;
    camera_info.load(camera_config["camera_info"]);
    auto_aim::ArmorDetector armor_detector(config["armor_detector"]);
    auto_aim::ArmorTracker armor_tracker(config["armor_tracker"]);
    auto_aim::AutoAimFsmController auto_aim_fsm_controller(config["auto_aim_fsm"]);
    auto_aim::VeryAimer very_aimer(config["very_aimer"]);
    // Plot only: 计算“瞄准靶车中心”的 yaw/pitch 诊断曲线（与 VeryAimer 相同的弹道+偏置变换）。
    auto center_ballistic =
        BallisticTrajectory::create(config["very_aimer"]["ballistic_trajectory"]);
    HeavyOutputController heavy_output(config);
    auto_buff::RuneDetector rune_detector(config["rune_detector"]);
    auto_buff::RuneTracker rune_tracker(config["rune_tracker"]);
    auto_buff::RuneAimer rune_aimer(config["rune_aimer"]);
    utils::OrderedQueue<auto_aim::Armors> armors_queue;
    utils::OrderedQueue<auto_buff::RuneDetection> rune_detections_queue;
    utils::SWMR<auto_aim::ArmorTarget> armor_target;
    utils::SWMR<auto_buff::RuneTarget> rune_target;
    BulletPickUp bullet_pick_up(config["bullet_pick_up"]);
    LogCtx log_ctx;
    std::optional<VisionDebugCtx> dbg;
    std::pair<double, double> operator_offset = std::make_pair(0, 0);
    if (debug || plot_enabled) {
        dbg.emplace();
        dbg->camera_info_ = camera_info;
    }
    WheelOdometry wheel_odometry(config["wheel_odometry"], Clock::now());
    auto tf = SimpleRobotTF::create();
    {
        for (auto [from, to]: std::array {
                 std::pair { SimpleFrame::ODOM, SimpleFrame::GIMBAL_ODOM },
                 std::pair { SimpleFrame::GIMBAL_ODOM, SimpleFrame::GIMBAL },
                 std::pair { SimpleFrame::GIMBAL, SimpleFrame::CAMERA },
                 std::pair { SimpleFrame::GIMBAL, SimpleFrame::SHOOT },
                 std::pair { SimpleFrame::CAMERA, SimpleFrame::CAMERA_CV },
             })
        {
            tf->add_edge(from, to);
        }
        ISO3 cv_in_camera = ISO3::Identity();
        cv_in_camera.linear() = R_CV2PHYSICS;
        tf->push(SimpleFrame::CAMERA, SimpleFrame::CAMERA_CV, Clock::now(), cv_in_camera);
        tf->push(
            SimpleFrame::GIMBAL,
            SimpleFrame::CAMERA,
            Clock::now(),
            utils::load_isometry3(config["tf"]["camera_in_gimbal"])
        );
        tf->push(
            SimpleFrame::GIMBAL,
            SimpleFrame::SHOOT,
            Clock::now(),
            utils::load_isometry3(config["tf"]["shoot_in_gimbal"])
        );
    }
    auto serial_send_to_image_microseconds = config["serial_send_to_image_microseconds"].as<int>();
    // 同济状态回传的消息 ID，必须与下位机 InitParam() 的注册一致（见 config/dong.yaml）。
    const int telemetry_gimbal_id = config["serial"]["telemetry_gimbal_id"].as<int>(-1);
    const int telemetry_shoot_id = config["serial"]["telemetry_shoot_id"].as<int>(-1);
    // 视觉 pitch（抬头为正）到固件 IMU Pitch 的符号，只在发送边界使用。
    // 哨兵（IMU 安装 .Pitch = 0）实机验证为 -1；IMU 倒装的车（如六轮步兵 .Pitch = 180）需要 +1。
    // 首次上车先小角度点动：云台往反方向走就说明这一项要取反（改 config/dong.yaml，无需重编译）。
    const double pitch_sign = config["serial"]["pitch_sign"].as<double>(-1.0);
    // 回传侧 pitch 符号：固件 IMU pitch 与「抬头为正」相反时取 -1。
    // 默认跟随 pitch_sign（同一台车收发两侧约定相同）；单独配置可覆盖。
    const double telemetry_pitch_sign = config["serial"]["telemetry_pitch_sign"]
        ? config["serial"]["telemetry_pitch_sign"].as<double>(pitch_sign)
        : pitch_sign;
    // 台架调试用总开火开关：true = 不管 fire_advice 如何，下发的 fire 恒为 0。
    const bool fire_disabled = config["serial"]["fire_disabled"].as<bool>(false);
    // 下位机线协议版本：18 = 老固件（id1 角 + id2 开火），38 = 新固件（追加 id3 v / id4 a）。
    // 默认 18，等价于改动前的行为；新车固件支持 v/a 后改成 38 即可，不用重编。
    const int protocol_version = config["serial"]["protocol"]
        ? config["serial"]["protocol"].as<int>(18)
        : 18;
    if (protocol_version != 18 && protocol_version != 38) {
        AWAKENING_WARN(
            "serial.protocol = {} 非法（只支持 18 / 38），按 18 处理", protocol_version
        );
    }
    const auto protocol = protocol_version == 38
        ? VisionCommand::Protocol::Feedforward38
        : VisionCommand::Protocol::Legacy18;
    // 发送边界 a 前馈增益：0 = 不下发加速度。只缩放 id4 的幅值，不影响 very_aimer 内部规划。
    // 仅 protocol: 38 时有意义；18 模式下 a 参数根本不会上线。
    const double a_send_gain_yaw = config["a_send_gain"] && config["a_send_gain"]["yaw"]
        ? config["a_send_gain"]["yaw"].as<double>(0.0)
        : 0.0;
    const double a_send_gain_pitch = config["a_send_gain"] && config["a_send_gain"]["pitch"]
        ? config["a_send_gain"]["pitch"].as<double>(0.0)
        : 0.0;
    // ---- debug timing CSV: 运行中实时落盘，不改变控制路径 ----
    const bool debug_timing_enable =
        config["debug_timing"] && config["debug_timing"]["enable"].as<bool>(false);
    const int debug_timing_every_n = std::max(
        1,
        config["debug_timing"] && config["debug_timing"]["every_n"]
            ? config["debug_timing"]["every_n"].as<int>(10)
            : 10
    );
    std::unique_ptr<utils::TimingCsvLogger> timing_logger;
    if (debug_timing_enable) {
        std::string timing_path = config["debug_timing"] && config["debug_timing"]["path"]
            ? config["debug_timing"]["path"].as<std::string>()
            : "log/timing.csv";
        if (!timing_path.empty() && timing_path.front() != '/') {
            timing_path = std::string(ROOT_DIR) + "/" + timing_path;
        }
        timing_logger = std::make_unique<utils::TimingCsvLogger>(timing_path);
        if (timing_logger->is_open()) {
            AWAKENING_INFO(
                "timing csv: {} every_n={}", timing_logger->path(), debug_timing_every_n
            );
        } else {
            AWAKENING_WARN("timing csv open failed: {}", timing_path);
            timing_logger.reset();
        }
    }
    const double camera_fps = camera_config["hik_camera"]
        && camera_config["hik_camera"]["acquisition_frame_rate"]
        ? camera_config["hik_camera"]["acquisition_frame_rate"].as<double>(-1.0)
        : -1.0;
    const double camera_exposure_cfg_us = camera_config["hik_camera"]
        && camera_config["hik_camera"]["exposure_time"]
        ? camera_config["hik_camera"]["exposure_time"].as<double>(-1.0)
        : -1.0;

    if (serial) {
        AWAKENING_INFO("serial pitch_sign = {} (按实车云台方向在 config/dong.yaml 调整)", pitch_sign);
        AWAKENING_INFO(
            "serial telemetry_pitch_sign = {}，fire_disabled = {}（true = 台架调试不下发开火）",
            telemetry_pitch_sign,
            fire_disabled
        );
        AWAKENING_INFO(
            "serial protocol = {} B (18 = 老固件 id1/id2，38 = 追加 id3 v / id4 a)，"
            "a_send_gain yaw = {} pitch = {}",
            VisionCommand::frame_size(protocol),
            a_send_gain_yaw,
            a_send_gain_pitch
        );
        if (telemetry_gimbal_id <= 0 || telemetry_shoot_id <= 0) {
            AWAKENING_WARN(
                "serial.telemetry_gimbal_id/shoot_id 未配置：不再解析旧协议回传，"
                "本车拿不到云台姿态（仅发送控制帧）"
            );
        }
    }
#ifdef USE_Daedalus
    if (daedalus_shm_client) {
        auto daedalus_imgs = s.register_source<CameraIO>("daedalus_img");

        auto push_pose = [&](talos::ipc::PoseIndex idx, SimpleFrame parent, SimpleFrame child) {
            if (auto pose = daedalus_shm_client->recv_pose(idx)) {
                ISO3 T = ISO3::Identity();
                T.translation() << pose->x, pose->y, pose->z;
                T.linear() =
                    Quaternion { pose->qw, pose->qx, pose->qy, pose->qz }.toRotationMatrix();

                tf->push(parent, child, TimePoint(std::chrono::nanoseconds(pose->timestamp_ns)), T);
            }
        };

        s.add_rate_source<>("daedalus_tick", 300.0, [&]() {
            static bool has_camera_info = false;

            if (!has_camera_info) {
                auto info = daedalus_shm_client->camera_info();
                has_camera_info = true;
                camera_info.camera_matrix = cv::Mat::eye(3, 3, CV_64F);
                camera_info.camera_matrix.at<double>(0, 0) = info.fx;
                camera_info.camera_matrix.at<double>(1, 1) = info.fy;
                camera_info.camera_matrix.at<double>(0, 2) = info.cx;
                camera_info.camera_matrix.at<double>(1, 2) = info.cy;
                camera_info.distortion_coefficients = cv::Mat(1, 5, CV_64F);
                std::memcpy(
                    camera_info.distortion_coefficients.ptr<double>(),
                    info.distortion,
                    5 * sizeof(double)
                );
            }

            if (auto frame = daedalus_shm_client->recv_image()) {
                ImageFrame img_frame {
                    .src_img = std::move(frame->image),
                    .format = PixelFormat::RGB,
                    .timestamp = TimePoint(std::chrono::nanoseconds(frame->timestamp_ns)),
                };
                s.runtime_push_source<CameraIO>(
                    daedalus_imgs,
                    [f = std::move(img_frame)]() mutable {
                        return std::make_tuple(std::optional<CameraIO::second_type>(std::move(f)));
                    }
                );
            }
            if (auto ground_truth = daedalus_shm_client->recv_ground_truth()) {
                if (dbg) {
                    dbg->ground_truth.set(ground_truth.value());
                }
            }

            push_pose(talos::ipc::PoseIndex::POSE_CAMERA, SimpleFrame::GIMBAL, SimpleFrame::CAMERA);
            push_pose(talos::ipc::PoseIndex::POSE_MUZZLE, SimpleFrame::GIMBAL, SimpleFrame::SHOOT);
            push_pose(
                talos::ipc::PoseIndex::POSE_GIMBAL,
                SimpleFrame::GIMBAL_ODOM,
                SimpleFrame::GIMBAL
            );
        });
    }
#endif
    if (video_saver) {
        s.register_task<CameraIO>("save_video", [&](CameraIO::second_type&& f) {
            if (!f.src_img.empty()) {
                const auto frame_index = video_frame_index.load();
                cv::Mat annotated = f.src_img.clone();
                std::ostringstream label;
                label << SerialTrace::wall_now() << "  #" << frame_index;
                cv::putText(
                    annotated,
                    label.str(),
                    cv::Point(12, 36),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.8,
                    cv::Scalar(0, 255, 0),
                    2,
                    cv::LINE_AA
                );
                if (video_saver->write_frame(annotated)) {
                    // 只有真正进入 VideoWriter 队列的帧才记录，视频帧号从 0 连续计数。
                    if (serial_trace) {
                        serial_trace->log_video(f.timestamp, frame_index);
                    }
                    video_frame_index.fetch_add(1);
                }
            }
            return std::make_tuple(std::optional<CameraIO::second_type>(std::nullopt));
        });
    }
    s.register_task<CameraIO, CommonFrameIo>("push_common_frame", [&](CameraIO::second_type&& f) {
        static int current_id = 0;
        if (f.src_img.empty()) {
            return std::make_tuple(std::optional<CommonFrameIo::second_type>(std::nullopt));
        }
        log_ctx.camera_count++;
        CommonFrame frame {
            .img_frame = std::move(f),
            .id = current_id++,
            .frame_id = std::to_underlying(SimpleFrame::CAMERA_CV),
        };

        return std::make_tuple(std::optional<CommonFrameIo::second_type>(std::move(frame)));
    });

    const bool direct_telemetry_tf =
        serial && telemetry_gimbal_id > 0 && telemetry_shoot_id > 0;
    const auto serial_tf_offset = direct_telemetry_tf
        ? std::chrono::microseconds(serial_send_to_image_microseconds)
        : std::chrono::microseconds(0);
    // TimePoseBuffer 为空时会返回单位阵，不能把它当成 yaw=0 的真实姿态。
    // 串口遥测模式下，只有查询时刻附近存在真实样本才允许建目标/解算。
    auto gimbal_pose_fresh = [&, direct_telemetry_tf](const TimePoint& query_time) {
        if (!direct_telemetry_tf) return true;
        const auto stamp = tf->latest_stamp(SimpleFrame::GIMBAL_ODOM, SimpleFrame::GIMBAL);
        if (!stamp) return false;
        const auto age = query_time - *stamp;
        return age >= std::chrono::milliseconds(-100)
            && age <= std::chrono::milliseconds(100);
    };
    auto serial_rx_counter = std::make_shared<std::atomic<int>>(0);
    if (direct_telemetry_tf) {
        // 直接在 SerialDriver 单 IO 线程入 TF：按单次 USB 读取批次取最新帧并打接收时刻，
        // 避免经由 Scheduler 16 线程 TBB 队列乱序与微秒级假间隔污染 TimePoseBuffer。
        serial->set_telemetry_callback(
            [tf, serial_tf_offset, serial_rx_counter, telemetry_pitch_sign](
                const TongjiTelemetry& state,
                std::chrono::system_clock::time_point rx_wall_time,
                std::size_t batch_frames
            ) {
                serial_rx_counter->fetch_add(
                    static_cast<int>(batch_frames), std::memory_order_relaxed
                );
                const auto packet_time = rx_wall_time - serial_tf_offset;
                ISO3 gimbal_in_gimbal_odom = ISO3::Identity();
                gimbal_in_gimbal_odom.linear() = utils::rpy2matrix(
                    Vec3(
                        angles::from_degrees(state.roll),
                        angles::from_degrees(telemetry_pitch_sign * state.pitch),
                        angles::from_degrees(state.yaw)
                    ),
                    utils::RPYOrder::ZYX
                );
                tf->push(
                    SimpleFrame::GIMBAL_ODOM,
                    SimpleFrame::GIMBAL,
                    packet_time,
                    gimbal_in_gimbal_odom
                );
            }
        );
    }

    if (serial) {
        s.register_task<SerialIO>("receive_serial", [direct_telemetry_tf](SerialIO::second_type&&) {
            // 同济协议已由 SerialDriver IO 线程直通写入 TF；
            // 未配置回传 ID 的旧配置不再解析旧协议，这里仅保持 Scheduler 拓扑连接。
            if (direct_telemetry_tf) return;
        });
    }
    if (camera) {
        s.register_task<CommonFrameIo>("auto_exposure", [&](CommonFrameIo::second_type&& frame) {
            static std::mutex mutex;
            std::lock_guard<std::mutex> lock(mutex);
            static std::optional<AutoExposureCfg> auto_exposure_cfg =
                config["auto_exposure"]["enable"].as<bool>()
                ? std::optional<AutoExposureCfg>(std::in_place, config["auto_exposure"])
                : std::nullopt;
            if (auto_exposure_cfg) { // 平均亮度pid
                auto& cfg = auto_exposure_cfg.value();
                utils::dt_once(
                    [&]() {
                        cv::Mat gray;
                        cv::cvtColor(frame.img_frame.src_img, gray, cv::COLOR_BGR2GRAY);
                        double exposure_time = camera->get_ExposureTime();
                        static double last_exposure_time = 0.0;
                        const double diff = cv::mean(gray)[0] - cfg.target_brightness;
                        if (std::fabs(diff) > cfg.tolerance && exposure_time > 0.0) {
                            exposure_time -= diff * cfg.step_gain;
                        } else {
                            exposure_time -= cfg.decay_step;
                        }
                        exposure_time =
                            std::clamp(exposure_time, cfg.exposure_min, cfg.exposure_max);
                        if (std::abs(exposure_time - last_exposure_time) > 10) {
                            camera->set_ExposureTime(exposure_time);
                            last_exposure_time = exposure_time;
                        }
                    },
                    std::chrono::milliseconds((int)cfg.control_interval_ms)
                );
            }
        });
    }

    s.register_task<CommonFrameIo, DetIo>("detector", [&](CommonFrameIo::second_type&& frame) {
        Detection r;
        cv::Rect net_focus =
            cv::Rect(0, 0, frame.img_frame.src_img.cols, frame.img_frame.src_img.rows);
        if (mode == Mode::AutoAim) {
            static std::unique_ptr<std::counting_semaphore<>> detector_sem;
            if (!detector_sem) {
                detector_sem = std::make_unique<std::counting_semaphore<>>(
                    config["armor_detector"]["max_infer_num"].as<int>()
                );
            }
            std::optional<cv::Rect> detect_light = std::nullopt;
            auto target = armor_target.read();
            if (target.need_focus()) {
                auto camera_cv_in_old = tf->pose_a_in_b(
                    SimpleFrame(frame.frame_id),
                    SimpleFrame(target.get_target_state().frame_id),
                    frame.img_frame.timestamp
                );
                net_focus = target.get_net_focus_roi(
                    frame.img_frame.timestamp,
                    camera_cv_in_old,
                    camera_info,
                    frame.img_frame.src_img.size(),
                    armor_detector.get_net_wh_ratio()
                );
                if (target.need_detect_lights()) {
                    detect_light = target.expanded( // 送给传统越小越好
                        frame.img_frame.timestamp,
                        camera_cv_in_old,
                        camera_info,
                        frame.img_frame.src_img.size()
                    );
                    detect_light = utils::expand_and_clip_rect(
                        detect_light.value(),
                        1.6,
                        frame.img_frame.src_img.size()
                    );
                }
            }

            auto_aim::Armors armors { .timestamp = frame.img_frame.timestamp,
                                      .id = frame.id,
                                      .frame_id = frame.frame_id };
            {
                bool got = detector_sem->try_acquire();
                utils::SemaphoreGuard guard(*detector_sem, got); //并发控制
                if (got) {
                    auto start = Clock::now();
                    r.detect_start = start;
                    auto [ls, as] = armor_detector.detect(frame, net_focus, detect_light);
                    armors.armors = as;
                    armors.lights = ls;
                    log_ctx.detect_count++;
                }
            }
            armors_queue.enqueue(armors);
            auto batch_armors = armors_queue.dequeue_batch(); // 根据id有序输出
            r.armors = batch_armors;
        } else {
            static std::unique_ptr<std::counting_semaphore<>> detector_sem;
            if (!detector_sem) {
                detector_sem = std::make_unique<std::counting_semaphore<>>(
                    config["rune_detector"]["max_infer_num"].as<int>()
                );
            }
            auto target = rune_target.read();
            if (target.need_focus()) {
                auto camera_cv_in_old = tf->pose_a_in_b(
                    SimpleFrame(frame.frame_id),
                    SimpleFrame(target.get_target_state().frame_id),
                    frame.img_frame.timestamp
                );
                net_focus = target.get_net_focus_roi(
                    frame.img_frame.timestamp,
                    camera_cv_in_old,
                    camera_info,
                    frame.img_frame.src_img.size(),
                    armor_detector.get_net_wh_ratio()
                );
            }
            auto_buff::RuneDetection rune_detection;
            {
                bool got = detector_sem->try_acquire();
                utils::SemaphoreGuard guard(*detector_sem, got); //并发控制
                if (got) {
                    auto start = Clock::now();
                    r.detect_start = start;
                    rune_detection = rune_detector.detect(frame, net_focus, enemy_color);
                    log_ctx.detect_count++;
                }
            }
            rune_detection.frame_id = frame.frame_id;
            rune_detection.id = frame.id;
            rune_detection.timestamp = frame.img_frame.timestamp;
            rune_detections_queue.enqueue(rune_detection);
            auto batch_runes = rune_detections_queue.dequeue_batch();
            r.rune = batch_runes;
        }

        if (dbg && is_web_running()) {
            dbg->expanded.set(net_focus);
            dbg->img_frame.set(std::move(frame.img_frame));
        }

        return std::make_tuple(std::optional<DetIo::second_type>(std::move(r)));
    });

    struct RawArmorTimingObs {
        std::int64_t t_img_ns = 0;
        cv::Point2f center { 0.0f, 0.0f };
        double yaw_camera_deg = 0.0;
        double pitch_camera_deg = 0.0;
        int target_number = -1;
        int armor_count = 0;
        bool valid = false;
    };
    std::mutex raw_armor_timing_mutex;
    RawArmorTimingObs raw_armor_timing_obs;

    const bool vision_d_plan_loop = very_aimer.uses_vision_d_mpc();
    auto plan_signal = std::make_shared<runtime::FramePlanLoop::Signal>();
    std::mutex solver_mutex;
    std::function<void()> run_solver_step;

    s.register_task<DetIo>("tracker", [&, plan_signal](DetIo::second_type&& io) {
        bool updated = false;
        {
            static std::mutex mutex;
            std::lock_guard<std::mutex> lock(mutex);
        if (io.armors) {
            for (const auto& armors_raw: io.armors.value()) {
                auto armors = armors_raw;
                if (!gimbal_pose_fresh(armors.timestamp)) {
                    utils::dt_once(
                        []() {
                            AWAKENING_WARN(
                                "armor_tracker: waiting for fresh gimbal telemetry; "
                                "skip target initialization/update"
                            );
                        },
                        std::chrono::seconds(1)
                    );
                    continue;
                }
                auto is_ally = [&](const auto& obj) {
                    return (enemy_color == EnemyColor::BLUE
                            && obj.color == auto_aim::ArmorColor::RED)
                        || (enemy_color == EnemyColor::RED
                            && obj.color == auto_aim::ArmorColor::BLUE);
                };
                armors.armors.erase(
                    std::remove_if(armors.armors.begin(), armors.armors.end(), is_ally),
                    armors.armors.end()
                );
                armors.lights.erase(
                    std::remove_if(armors.lights.begin(), armors.lights.end(), is_ally),
                    armors.lights.end()
                );
                // 时间标定只使用原始检测，不能混入 EKF 的滞后或换板状态。
                if (debug_timing_enable) {
                    RawArmorTimingObs obs;
                    obs.t_img_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        armors.timestamp.time_since_epoch()
                    ).count();
                    obs.armor_count = static_cast<int>(armors.armors.size());
                    const auto principal = cv::Point2f(
                        static_cast<float>(camera_info.camera_matrix.at<double>(0, 2)),
                        static_cast<float>(camera_info.camera_matrix.at<double>(1, 2))
                    );
                    float best_dist = std::numeric_limits<float>::max();
                    for (auto& armor: armors.armors) {
                        if (armor.number == auto_aim::ArmorClass::UNKNOWN
                            || armor.color == auto_aim::ArmorColor::NONE
                            || armor.color == auto_aim::ArmorColor::PURPLE)
                        {
                            continue;
                        }
                        try {
                            const auto& kp = armor.key_points.landmarks();
                            const cv::Point2f center =
                                (kp[auto_aim::ArmorKeyPointsIndex::LEFT_TOP]
                                 + kp[auto_aim::ArmorKeyPointsIndex::LEFT_BOTTOM]
                                 + kp[auto_aim::ArmorKeyPointsIndex::RIGHT_BOTTOM]
                                 + kp[auto_aim::ArmorKeyPointsIndex::RIGHT_TOP])
                                * 0.25f;
                            const float dist = cv::norm(center - principal);
                            if (dist >= best_dist) continue;
                            best_dist = dist;
                            const auto normalized = utils::undistort_point(
                                camera_info.camera_matrix,
                                camera_info.distortion_coefficients,
                                center
                            );
                            obs.center = center;
                            // Camera CV: x右/y下/z前；physics: x前/y左/z上。
                            obs.yaw_camera_deg = angles::to_degrees(
                                std::atan2(-static_cast<double>(normalized.x), 1.0)
                            );
                            obs.pitch_camera_deg = angles::to_degrees(std::atan2(
                                -static_cast<double>(normalized.y),
                                std::sqrt(1.0 + static_cast<double>(normalized.x) * normalized.x)
                            ));
                            obs.target_number = static_cast<int>(armor.number);
                            obs.valid = true;
                        } catch (...) {
                        }
                    }
                    std::lock_guard<std::mutex> raw_lock(raw_armor_timing_mutex);
                    raw_armor_timing_obs = obs;
                }
                auto camera_cv_in_odom = tf->pose_a_in_b(
                    SimpleFrame(armors.frame_id),
                    SimpleFrame::ODOM,
                    armors.timestamp
                ); //转到odom
                armors.frame_id = std::to_underlying(SimpleFrame::ODOM);
                auto __armor_target =
                    armor_tracker.track(armors, camera_info, camera_cv_in_odom, armors.frame_id);
                auto_aim_fsm_controller.update(
                    __armor_target.get_target_state().vyaw(),
                    __armor_target.jumped,
                    __armor_target.get_target_state().timestamp
                );
                armor_target.write(__armor_target);
                updated = true;
                if (io.detect_start) {
                    auto latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          Clock::now() - io.detect_start.value()
                    )
                                          .count();
                    log_ctx.latency_ms_total += latency_ms;
                }

                log_ctx.found_count += armor_tracker.get_count();
                log_ctx.ekf_count += armor_tracker.get_ekf_count();
                armor_tracker.reset_count();
                armor_tracker.reset_ekf_count();
                if (dbg) {
                    dbg->armors.set(armors);
                }

                log_ctx.track_count++;
            }
        } else if (io.rune) {
            for (auto& rune: io.rune.value()) {
                auto camera_cv_in_odom = tf->pose_a_in_b(
                    SimpleFrame(rune.frame_id),
                    SimpleFrame::ODOM,
                    rune.timestamp
                ); //转到odom
                rune.frame_id = std::to_underlying(SimpleFrame::ODOM);

                auto __rune_target =
                    rune_tracker.track(rune, camera_info, camera_cv_in_odom, rune.frame_id);

                rune_target.write(__rune_target);
                updated = true;
                if (io.detect_start) {
                    auto latency_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          Clock::now() - io.detect_start.value()
                    )
                                          .count();
                    log_ctx.latency_ms_total += latency_ms;
                }
                log_ctx.found_count += rune_tracker.get_count();
                rune_tracker.reset_count();

                if (dbg) {
                    dbg->rune.set(rune);
                }
                log_ctx.track_count++;
            }
        }
        }
        if (vision_d_plan_loop && updated) {
            plan_signal->notify();
        }
    });
    run_solver_step = [&]() {
        std::lock_guard<std::mutex> solver_lock(solver_mutex);
        log_ctx.solve_count++;
        auto a_target = armor_target.read(); //需要转为相对gimbal_odom
        int old_this_id = a_target.this_id;
        auto gimbal_odom_state_in_odom = wheel_odometry.state;
        gimbal_odom_state_in_odom.predict(Clock::now());
        a_target.set_target_state([&](auto& s) {
            namespace idx = auto_aim::armor_point_motion_model::idx;
            s.frame_id = std::to_underlying(SimpleFrame::GIMBAL_ODOM);
            const auto pos = gimbal_odom_state_in_odom.pos();
            const auto vel = gimbal_odom_state_in_odom.vel();
            s.x[idx::CX] -= pos.x();
            s.x[idx::CY] -= pos.y();
            s.x[idx::CZ] -= pos.z();
            s.x[idx::VCX] -= vel.x();
            s.x[idx::VCY] -= vel.y();
            s.x[idx::VCZ] -= vel.z();
            // s.x[idx::VCX] =0;
            // s.x[idx::VCY] =0;
            // s.x[idx::VCZ] =0;
            // s.x[idx::VYAW] =12.0;
        });
        a_target.this_id = old_this_id;
        auto r_target = rune_target.read();
        old_this_id = r_target.this_id;
        r_target.set_target_state([&](auto& s) {
            namespace idx = auto_buff::motion_model::idx;
            s.frame_id = std::to_underlying(SimpleFrame::GIMBAL_ODOM);
            const auto pos = gimbal_odom_state_in_odom.pos();
            const auto vel = gimbal_odom_state_in_odom.vel();
            s.x[idx::CX] -= pos.x();
            s.x[idx::CY] -= pos.y();
            s.x[idx::CZ] -= pos.z();
        });
        r_target.this_id = old_this_id;
        GimbalCmd cmd {
            .appear = false,
        };
        int command_target_key = -1;
        // Final serial-facing fire flag after tracking/guard/global fire disable.
        int tx_fire_flag = 0;
        const auto solver_tf_now = Clock::now() - serial_tf_offset;
        auto shoot_in_gimbal_odom =
            tf->pose_a_in_b(SimpleFrame::SHOOT, SimpleFrame::GIMBAL_ODOM, solver_tf_now);
        auto gimbal_in_gimbal_odom =
            tf->pose_a_in_b(SimpleFrame::GIMBAL, SimpleFrame::GIMBAL_ODOM, solver_tf_now);
        const bool solver_gimbal_pose_ok = gimbal_pose_fresh(solver_tf_now);
        if (solver_gimbal_pose_ok && a_target.check()) {
            command_target_key = std::to_underlying(a_target.target_number);
            very_aimer.set_operator_offset(operator_offset);
            cmd = very_aimer.very_aim(
                a_target,
                bullet_speed,
                auto_aim_fsm_controller.get_state(),
                shoot_in_gimbal_odom,
                gimbal_in_gimbal_odom
            );
            if (cmd.appear && cmd.is_valid()) {
                heavy_output.apply(cmd, a_target, !fire_disabled, Clock::now());
            }

        } else if (solver_gimbal_pose_ok && r_target.check()) {
            command_target_key = 1000;
            rune_aimer.set_operator_offset(operator_offset);
            cmd =
                rune_aimer.aim(r_target, bullet_speed, shoot_in_gimbal_odom, gimbal_in_gimbal_odom);
            // 与 sentry 一致：打符用 tick_fire 限频，避免每毫秒都请求一次开火。
            cmd.fire_advice = rune_aimer.tick_fire(r_target, cmd);
        }


        if (timing_logger) {
            static int timing_tick = 0;
            if (++timing_tick >= debug_timing_every_n) {
                timing_tick = 0;
                utils::TimingCsvSample sample;
                sample.wall_time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::system_clock::now().time_since_epoch()
                                      ).count();
                {
                    std::lock_guard<std::mutex> raw_lock(raw_armor_timing_mutex);
                    const auto& raw = raw_armor_timing_obs;
                    sample.raw_obs_t_img_ns = raw.t_img_ns;
                    sample.raw_obs_valid = raw.valid ? 1 : 0;
                    sample.raw_obs_center_u = raw.center.x;
                    sample.raw_obs_center_v = raw.center.y;
                    sample.raw_obs_yaw_camera_deg = raw.yaw_camera_deg;
                    sample.raw_obs_pitch_camera_deg = raw.pitch_camera_deg;
                    sample.raw_obs_target_number = raw.target_number;
                    sample.raw_obs_armor_count = raw.armor_count;
                }
                if (a_target.check()) {
                    sample.target_vyaw = a_target.get_target_state().vyaw();
                    sample.last_match_id = a_target.last_match_id;
                }
                const auto to_ns = [](const TimePoint& t) {
                    return std::chrono::duration_cast<std::chrono::nanoseconds>(
                               t.time_since_epoch()
                           ).count();
                };
                const auto t_img = a_target.last_update;
                const auto t_state = a_target.get_target_state().timestamp;
                const auto t_cmd =
                    (cmd.timestamp.time_since_epoch().count() != 0) ? cmd.timestamp : Clock::now();
                sample.t_img_ns = to_ns(t_img);
                sample.t_cmd_ns = to_ns(t_cmd);
                sample.target_state_ts_ns = to_ns(t_state);
                if (t_img.time_since_epoch().count() != 0) {
                    sample.dt_img_cmd_ms =
                        std::chrono::duration<double, std::milli>(t_cmd - t_img).count();
                }
                if (t_state.time_since_epoch().count() != 0) {
                    sample.dt_state_cmd_ms =
                        std::chrono::duration<double, std::milli>(t_cmd - t_state).count();
                }
                if (dbg) {
                    const auto frame_ts = dbg->img_frame.get().timestamp;
                    sample.frame_ts_ns = to_ns(frame_ts);
                    if (frame_ts.time_since_epoch().count() != 0) {
                        sample.frame_dt_cmd_ms =
                            std::chrono::duration<double, std::milli>(t_cmd - frame_ts).count();
                        if (t_img.time_since_epoch().count() != 0) {
                            sample.target_frame_age_ms =
                                std::chrono::duration<double, std::milli>(frame_ts - t_img).count();
                        }
                    }
                }

                const auto rpy_cmd = utils::matrix2rpy<double>(
                    gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX
                );
                sample.gimbal_yaw_cmd_deg = angles::to_degrees(rpy_cmd[2]);
                sample.gimbal_pitch_cmd_deg = -angles::to_degrees(rpy_cmd[1]);
                if (t_img.time_since_epoch().count() != 0) {
                    try {
                        const auto gimbal_at_img = tf->pose_a_in_b(
                            SimpleFrame::GIMBAL, SimpleFrame::GIMBAL_ODOM, t_img
                        );
                        const auto rpy_img = utils::matrix2rpy<double>(
                            gimbal_at_img.linear(), utils::RPYOrder::ZYX
                        );
                        sample.gimbal_yaw_img_deg = angles::to_degrees(rpy_img[2]);
                        sample.gimbal_pitch_img_deg = -angles::to_degrees(rpy_img[1]);
                        sample.tf_img_valid = gimbal_pose_fresh(t_img) ? 1 : 0;
                    } catch (...) {
                        sample.tf_img_valid = 0;
                    }
                }

                if (serial) {
                    if (const auto angles = serial->latest_gimbal_angles()) {
                        sample.gimbal_yaw_deg = angles->first;
                        sample.telemetry_yaw_deg = angles->first;
                        sample.telemetry_pitch_deg = angles->second;
                        sample.telemetry_valid = 1;
                    }
                    if (const auto rx = serial->latest_gimbal_rx_time()) {
                        sample.telemetry_age_ms =
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - *rx
                            ).count();
                    }
                }

                if (tf) {
                    if (const auto tf_stamp = tf->latest_stamp(
                            SimpleFrame::GIMBAL_ODOM, SimpleFrame::GIMBAL
                        )) {
                        sample.tf_age_ms = std::chrono::duration<double, std::milli>(
                            (t_cmd - serial_tf_offset) - *tf_stamp
                        ).count();
                    }
                }

                sample.cmd_yaw_deg = cmd.yaw;
                sample.cmd_pitch_deg = cmd.pitch;
                sample.target_yaw_deg = cmd.target_yaw;
                sample.target_pitch_deg = cmd.target_pitch;
                if (a_target.check()) {
                    const auto& target_state = a_target.get_target_state();
                    const auto target_pos = target_state.pos();
                    sample.target_bearing_deg =
                        angles::to_degrees(std::atan2(target_pos.y(), target_pos.x()));
                    const auto target_from_shoot =
                        target_pos - shoot_in_gimbal_odom.translation();
                    sample.shoot_bearing_deg = angles::to_degrees(
                        std::atan2(target_from_shoot.y(), target_from_shoot.x())
                    );
                }
                sample.err_cmd_target_yaw_deg =
                    angles::shortest_angular_distance_degrees(cmd.yaw, cmd.target_yaw);
                sample.err_cmd_gimbal_yaw_deg =
                    angles::shortest_angular_distance_degrees(cmd.yaw, sample.gimbal_yaw_cmd_deg);
                sample.err_target_gimbal_yaw_deg = angles::shortest_angular_distance_degrees(
                    cmd.target_yaw, sample.gimbal_yaw_cmd_deg
                );
                sample.err_cmd_target_pitch_deg =
                    angles::shortest_angular_distance_degrees(sample.cmd_pitch_deg, sample.target_pitch_deg);
                sample.err_cmd_gimbal_pitch_deg =
                    angles::shortest_angular_distance_degrees(sample.cmd_pitch_deg, sample.gimbal_pitch_cmd_deg);
                sample.err_target_gimbal_pitch_deg = angles::shortest_angular_distance_degrees(
                    sample.target_pitch_deg, sample.gimbal_pitch_cmd_deg
                );
                sample.cmd_v_yaw = cmd.v_yaw;
                sample.cmd_a_yaw = cmd.a_yaw;
                sample.cmd_v_pitch = cmd.v_pitch;
                sample.cmd_a_pitch = cmd.a_pitch;

                sample.select_id = cmd.select_id;
                sample.target_number = static_cast<int>(a_target.target_number);
                sample.this_id = a_target.this_id;
                sample.match_count = a_target.last_match_count;
                sample.aim_id = cmd.select_id;
                sample.aimer_type = [] (const YAML::Node& cfg) {
                    return cfg["very_aimer"] && cfg["very_aimer"]["type"]
                        ? cfg["very_aimer"]["type"].as<std::string>()
                        : std::string("unknown");
                }(config);
                {
                    // 只记录 this_id 变化时的直接原因，避免把同一目标的重复采样算成切换。
                    static int last_this_id = -1;
                    static int last_target_number = -1;
                    const int cur_this_id = a_target.this_id;
                    const int cur_target_number = static_cast<int>(a_target.target_number);
                    if (cur_this_id < 0) {
                        sample.this_id_change_reason = "no_target";
                    } else if (last_this_id < 0) {
                        sample.this_id_change_reason = "first_target";
                    } else if (cur_this_id == last_this_id) {
                        sample.this_id_change_reason = "same";
                    } else if (a_target.jumped) {
                        sample.this_id_change_reason = "jumped";
                    } else if (cur_target_number != last_target_number) {
                        sample.this_id_change_reason = "target_number_changed";
                    } else if (a_target.track_state.tracker_state
                               == auto_aim::ArmorTarget::TrackState::DETECTING) {
                        sample.this_id_change_reason = "new_target_detecting";
                    } else if (a_target.track_state.tracker_state
                               == auto_aim::ArmorTarget::TrackState::TEMP_LOST) {
                        sample.this_id_change_reason = "temp_lost_reacquire";
                    } else {
                        sample.this_id_change_reason = "new_id";
                    }
                    last_this_id = cur_this_id;
                    last_target_number = cur_target_number;
                }
                if (a_target.check()) {
                    const auto aim_debug = very_aimer.get_debug_info();
                    sample.this_id_same = aim_debug.this_id_same ? 1 : 0;
                    sample.fsm_same = aim_debug.fsm_same ? 1 : 0;
                    sample.bullet_speed_same = aim_debug.bullet_speed_same ? 1 : 0;
                    sample.shoot_pose_same = aim_debug.shoot_pose_same ? 1 : 0;
                    sample.gimbal_pose_same = aim_debug.gimbal_pose_same ? 1 : 0;
                    sample.time_in_traj_s = aim_debug.time_in_traj_s;
                }
                sample.frame_id = a_target.get_target_state().frame_id;
                sample.fsm = static_cast<int>(auto_aim_fsm_controller.get_state());
                sample.track_state =
                    static_cast<int>(a_target.track_state.tracker_state);
                sample.target_valid = a_target.check() ? 1 : 0;
                sample.cmd_appear = cmd.appear ? 1 : 0;
                sample.cmd_valid = cmd.is_valid() ? 1 : 0;
                sample.fire = cmd.fire_advice ? 1 : 0;

                if (cmd.appear && cmd.is_valid()) {
                    sample.distance_m =
                        (cmd.aim_point.pose.translation() - shoot_in_gimbal_odom.translation()).norm();
                    sample.fly_time_s = cmd.fly_time;
                }
                sample.exposure_us = camera_exposure_cfg_us;
                if (camera) {
                    const double actual = camera->get_ExposureTime();
                    if (actual > 0.0) sample.exposure_us = actual;
                }
                sample.camera_fps = camera_fps;
                sample.bullet_speed = bullet_speed;
                sample.serial_send_to_image_us = serial_send_to_image_microseconds;
                sample.mode = static_cast<int>(mode.load());
                timing_logger->write(sample);
            }
        }

        if (serial) {
            // 下位机（control-2026）只接受「长度 + ID」帧：
            // 18 字节 = id1{float yaw, float pitch} + id2{int32 fire_flag}（serial.protocol: 18）
            // 38 字节 = 再追加 id3{v_yaw, v_pitch} + id4{a_yaw, a_pitch}（serial.protocol: 38）
            // 角度是绝对角（度）：yaw 同向；视觉 pitch 抬头为正，固件 IMU Pitch 抬头为负，
            // 因此只在发送边界乘 pitch_sign（见 config/dong.yaml，哨兵实机验证为 -1）。
            //
            // 发送前门控：只处理输出，不改 very_aimer / 选板 / PnP。
            // profile=raw 时完全旁路 command_guard，和 srm_auto_aim 的
            // auto_aim_debug_mpc 一样直接发送 MPC 解出的位置。
            const auto now = Clock::now();
            const bool fire_wanted = cmd.fire_advice && !fire_disabled;
            const bool raw_target = cmd.appear && cmd.is_valid();
            const float raw_yaw_deg = static_cast<float>(cmd.yaw);
            const float raw_pitch_deg = static_cast<float>(pitch_sign * cmd.pitch);
            // v/a 前馈：只在 protocol: 38 时真正上线；18 模式下 encode 会忽略这几个参数。
            const float raw_v_yaw_deg_s = static_cast<float>(cmd.v_yaw);
            const float raw_v_pitch_deg_s = static_cast<float>(pitch_sign * cmd.v_pitch);
            const float raw_a_yaw_deg_s2 = static_cast<float>(cmd.a_yaw * a_send_gain_yaw);
            const float raw_a_pitch_deg_s2 =
                static_cast<float>(pitch_sign * cmd.a_pitch * a_send_gain_pitch);
            const double target_distance_m = raw_target
                ? (cmd.aim_point.pose.translation() - shoot_in_gimbal_odom.translation()).norm()
                : 0.0;
            VisionCommandGuard::Output guarded;
            if (command_guard_bypass) {
                static bool has_raw_hold = false;
                static float raw_hold_yaw_deg = 0.0F;
                static float raw_hold_pitch_deg = 0.0F;
                if (raw_target) {
                    raw_hold_yaw_deg = raw_yaw_deg;
                    raw_hold_pitch_deg = raw_pitch_deg;
                    has_raw_hold = true;
                    guarded.has_output = true;
                    guarded.tracking = true;
                    guarded.fire = fire_wanted;
                    guarded.yaw_deg = raw_yaw_deg;
                    guarded.pitch_deg = raw_pitch_deg;
                    guarded.state = VisionCommandGuard::State::Tracking;
                } else if (has_raw_hold) {
                    // 与 SrmLink 一致：失目标时保留最后有效角度，只撤开火。
                    guarded.has_output = true;
                    guarded.tracking = false;
                    guarded.fire = false;
                    guarded.yaw_deg = raw_hold_yaw_deg;
                    guarded.pitch_deg = raw_hold_pitch_deg;
                    guarded.state = VisionCommandGuard::State::NoTarget;
                }
            } else {
                if (!command_guard.has_output()) {
                    if (const auto telemetry = serial->latest_gimbal_angles()) {
                        command_guard.seed(telemetry->first, telemetry->second, now);
                    }
                }
                guarded = command_guard.update(
                    {
                        .target = raw_target,
                        .target_key = command_target_key,
                        .yaw_deg = raw_yaw_deg,
                        .pitch_deg = raw_pitch_deg,
                        .distance_m = target_distance_m,
                        .fire = fire_wanted,
                    },
                    now
                );
            }
            bool command_accepted = false;
            if (guarded.has_output) {
                const float guarded_yaw_deg = static_cast<float>(guarded.yaw_deg);
                const float guarded_pitch_deg = static_cast<float>(guarded.pitch_deg);
                const auto hold =
                    VisionCommand::encode_hold(guarded_yaw_deg, guarded_pitch_deg, protocol);
                command_accepted = serial->set_latest_command(
                    guarded.tracking
                        ? VisionCommand::encode(
                              guarded_yaw_deg,
                              guarded_pitch_deg,
                              guarded.fire,
                              raw_v_yaw_deg_s,
                              raw_v_pitch_deg_s,
                              raw_a_yaw_deg_s2,
                              raw_a_pitch_deg_s2,
                              protocol
                          )
                        : hold,
                    hold
                );
            } else {
                auto idle = VisionCommand::encode_idle(protocol);
                command_accepted = serial->set_latest_command(idle, idle);
            }

            static bool first_command_log = true;
            static bool last_command_accepted = false;
            static bool last_tracking = false;
            static bool last_fire_request = false;
            static int last_select_id = -1;
            static VisionCommandGuard::State last_guard_state =
                VisionCommandGuard::State::NoTarget;
            static TimePoint last_command_log;
            const bool fire_request = guarded.tracking && guarded.fire;
            tx_fire_flag = fire_request ? 1 : 0;
            const bool command_state_changed = first_command_log
                || command_accepted != last_command_accepted
                || guarded.tracking != last_tracking || fire_request != last_fire_request
                || cmd.select_id != last_select_id
                || guarded.state != last_guard_state;
            if (command_state_changed
                && Clock::now() - last_command_log >= std::chrono::milliseconds(100))
            {
                const Vec3 aim_pos = cmd.appear
                    ? cmd.aim_point.pose.translation()
                    : Vec3(0.0, 0.0, 0.0);
                const double aim_bearing_deg = cmd.appear
                    ? angles::to_degrees(std::atan2(aim_pos.y(), aim_pos.x()))
                    : 0.0;
                AWAKENING_INFO(
                    "Vision command: profile={} serial_ready={} raw_target={} tracking={} fire={} guard={} distance_m={} raw_yaw_deg={} raw_pitch_deg={} tx_yaw_deg={} tx_pitch_deg={} select_id={} match_id={} target_vyaw={} target_yaw_deg={} target_pitch_deg={} aim_x={} aim_y={} aim_z={} aim_bearing_deg={} match_count={} target_class={}",
                    command_guard_profile,
                    command_accepted,
                    raw_target,
                    guarded.tracking,
                    fire_request,
                    VisionCommandGuard::state_name(guarded.state),
                    target_distance_m,
                    raw_yaw_deg,
                    raw_pitch_deg,
                    guarded.yaw_deg,
                    guarded.pitch_deg,
                    cmd.select_id,
                    a_target.last_match_id,
                    a_target.get_target_state().vyaw(),
                    cmd.target_yaw,
                    cmd.target_pitch,
                    aim_pos.x(),
                    aim_pos.y(),
                    aim_pos.z(),
                    aim_bearing_deg,
                    a_target.last_match_count,
                    string_by_armor_class(a_target.target_number)
                );
                first_command_log = false;
                last_command_accepted = command_accepted;
                last_tracking = guarded.tracking;
                last_fire_request = fire_request;
                last_select_id = cmd.select_id;
                last_guard_state = guarded.state;
                last_command_log = Clock::now();
            }
        }

#ifdef USE_Daedalus
        if (daedalus_shm_client) {
            auto gimbal_in_gimbal_odom =
                tf->pose_a_in_b(SimpleFrame::GIMBAL, SimpleFrame::GIMBAL_ODOM, Clock::now());
            auto rpy =
                utils::matrix2rpy<double>(gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX);
            static TimePoint last_fire;
            bool fire = cmd.fire_advice
                && (std::abs(angles::shortest_angular_distance_degrees(
                        angles::to_degrees(rpy[2]),
                        cmd.target_yaw
                    )) < cmd.enable_yaw_diff
                    && std::abs(angles::shortest_angular_distance_degrees(
                           angles::to_degrees(-rpy[1]),
                           cmd.target_pitch
                       ))
                        < cmd.enable_pitch_diff);
            if (fire) {
                last_fire = Clock::now();
            }
            bool send_fire = false;
            if (Clock::now() - last_fire < std::chrono::milliseconds(100)) {
                send_fire = true;
            }
            daedalus_shm_client
                ->send_gimbal_cmd(cmd.yaw, -cmd.pitch, cmd.appear ? 1.0 : -1.0, send_fire);
            // daedalus_shm_client
            //     ->send_gimbal_cmd(cmd.yaw, -cmd.pitch, cmd.appear ? 1.0 : -1.0, false);
        }
#endif
        auto old_in_camera_cv = tf->pose_a_in_b(
            SimpleFrame(cmd.aim_point.frame_id),
            SimpleFrame::CAMERA_CV,
            cmd.timestamp - serial_tf_offset
        );
        cmd.aim_point.transform(old_in_camera_cv, std::to_underlying(SimpleFrame::CAMERA_CV));
        if (dbg) {
            // 仅开 --plot 时没有 Web 前端也必须更新，否则曲线里的 yaw/pitch/控制量全是常数。
            // Web/Plot 使用与下发/串口遥测一致的 pitch 符号，不再对 pitch 取反。
            // 不修改 cmd 本体，serial 的实际 yaw/pitch/v/a 下发保持原样。
            auto display_cmd = cmd;
            display_cmd.pitch = cmd.pitch;
            display_cmd.target_pitch = cmd.target_pitch;
            display_cmd.v_pitch = cmd.v_pitch;
            display_cmd.a_pitch = cmd.a_pitch;
            dbg->gimbal_cmd.set(display_cmd);
            dbg->cmd_fire_advice.set(cmd.fire_advice ? 1 : 0);
            dbg->cmd_fire_flag.set(tx_fire_flag);
        }
    };
    runtime::FramePlanLoop plan_loop(plan_signal);
    if (vision_d_plan_loop) {
        AWAKENING_INFO(
            "solver loop: vision_d dedicated frame-driven plan thread (1000 Hz rate source disabled)"
        );
    } else {
        s.add_rate_source<>("solver", 1000.0, [&]() { run_solver_step(); });
        AWAKENING_INFO(
            "solver loop: 1000 Hz rate source (type={}, mpc_mode={})",
            config["very_aimer"]["type"].as<std::string>("unknown"),
            auto_aim::VeryAimer::mpc_mode_name(very_aimer.mpc_mode())
        );
    }
    s.add_rate_source<>("logger", 1.0, [&]() {
        double avg_latency_ms = log_ctx.latency_ms_total / log_ctx.detect_count;
        const int serial_count =
            log_ctx.serial_count + serial_rx_counter->exchange(0, std::memory_order_relaxed);
        AWAKENING_INFO(
            "detect: {} track: {} found: {} ekf_frames: {} solve: {} serial: {} camera: {} avg_latency: {:.3} ms",
            log_ctx.detect_count,
            log_ctx.track_count,
            log_ctx.found_count,
            log_ctx.ekf_count,
            log_ctx.solve_count,
            serial_count,
            log_ctx.camera_count,
            avg_latency_ms
        );
        if (dbg) {
            dbg->avg_latency_ms.set(avg_latency_ms);
        }
        log_ctx.reset();
    });
    if (dbg) {
        s.add_rate_source<>("debug", 45.0, [&]() {
            auto __armor_target = armor_target.read();
            if (is_web_running() || plot_enabled) {
                static Web web;
                dbg->type =
                    (mode == Mode::AutoAim) ? VisionDebugCtx::AUTO_AIM : VisionDebugCtx::AUTO_BUFF;
                auto __rune_target = rune_target.read();
                int current_select_id = -1;
                if (dbg) current_select_id = dbg->gimbal_cmd.get().select_id;
                __armor_target.write_log(current_select_id);
                __rune_target.write_log();
                wheel_odometry.write_log();
                // 只有 Web 前端在跑时图像才会进 dbg->img_frame；否则用当前时间兜底，
                // 避免拿默认时间戳去查 TF。
                auto img_now =
                    is_web_running() ? dbg->img_frame.get().timestamp : Clock::now();
                dbg->armor_target.set(__armor_target);
                dbg->rune_target.set(__rune_target);
                dbg->auto_aim_fsm_state.set(auto_aim_fsm_controller.get_state());
                auto gimbal_in_gimbal_odom = tf->pose_a_in_b(
                    SimpleFrame::GIMBAL, SimpleFrame::GIMBAL_ODOM, Clock::now() - serial_tf_offset
                );
                auto rpy =
                    utils::matrix2rpy<double>(gimbal_in_gimbal_odom.linear(), utils::RPYOrder::ZYX);
                auto gimbal_yaw_pitch =
                    std::make_pair(angles::to_degrees(rpy[2]), -angles::to_degrees(rpy[1]));
                dbg->gimbal_yaw_pitch.set(gimbal_yaw_pitch);
                // 靶车中心瞄准角诊断：位置取预测后的 target_state.pos()，再按 VeryAimer 的
                // 弹道解算 + base offset + shoot->gimbal 变换，得到与 cmd.target_yaw/pitch 同口径的曲线。
                // 无有效解时用 NaN 占位，Web/Plot 显示为空缺而不是伪造的 0°。
                constexpr double invalid_center_angle =
                    std::numeric_limits<double>::quiet_NaN();
                std::pair<double, double> center_yaw_pitch {
                    invalid_center_angle,
                    invalid_center_angle
                };
                if (__armor_target.check()) {
                    auto center_state = __armor_target.get_target_state();
                    center_state.predict(Clock::now(), __armor_target.target_number);
                    const auto shoot_in_gimbal_odom = tf->pose_a_in_b(
                        SimpleFrame::SHOOT,
                        SimpleFrame::GIMBAL_ODOM,
                        Clock::now() - serial_tf_offset
                    );
                    const Vec3 p =
                        center_state.pos() - shoot_in_gimbal_odom.translation();
                    if (const auto pitch_opt =
                            center_ballistic->solve_pitch(p, bullet_speed);
                        pitch_opt.has_value())
                    {
                        const auto [yaw_offset, pitch_offset] =
                            very_aimer.get_yaw_pitch_offset();
                        const double desired_shoot_yaw =
                            std::atan2(p.y(), p.x()) + yaw_offset;
                        const auto desired_shoot = utils::rpy2matrix(Vec3(
                            0.0,
                            pitch_opt.value() + pitch_offset,
                            angles::normalize_angle(desired_shoot_yaw)
                        ));
                        const Mat3 R_gimbal_shoot =
                            gimbal_in_gimbal_odom.linear().transpose()
                            * shoot_in_gimbal_odom.linear();
                        const auto desired_gimbal =
                            desired_shoot * R_gimbal_shoot.transpose();
                        const auto center_rpy = utils::matrix2rpy<double>(
                            desired_gimbal, utils::RPYOrder::ZYX
                        );
                        center_yaw_pitch = {
                            angles::to_degrees(center_rpy[2]),
                            angles::to_degrees(center_rpy[1])
                        };
                    }
                }
                dbg->target_center_yaw_pitch.set(center_yaw_pitch);
                bullet_pick_up.update(
                    Clock::now(),
                    dbg->gimbal_cmd.get().appear ? dbg->gimbal_cmd.get().fly_time : 0.4
                );
                auto bullet_poss =
                    bullet_pick_up.get_bullet_positions(img_now, very_aimer.get_yaw_pitch_offset());
                auto odom_in_camera_cv =
                    tf->pose_a_in_b(SimpleFrame::ODOM, SimpleFrame::CAMERA_CV, img_now);
                for (auto& pos: bullet_poss) {
                    pos = odom_in_camera_cv * pos;
                }
                dbg->odom_in_camera_cv.set(odom_in_camera_cv);
                dbg->bullet_positions.set(bullet_poss);
                web.write_debug_data(dbg.value());
                // 只有 Web 前端在跑才需要调试图；仅开 --plot 时省掉克隆、绘制与 JPEG 编码。
                if (is_web_running()) {
                    auto img = dbg->img_frame.get();
                    auto debug_img = img.src_img.clone();
                    if (img.format == PixelFormat::RGB) {
                        cv::cvtColor(debug_img, debug_img, cv::COLOR_RGB2BGR);
                    }
                    if (!debug_img.empty()) {
                        web.draw(debug_img, dbg.value());
                        web.write_shm(debug_img);
                    }
                }
            }

#ifdef USE_ROS2
            auto armors = dbg->armors.get();
            rcl::pub_armor_target_marker(
                rcl_node,
                SimpleFrame_to_str(__armor_target.get_target_state().frame_id),
                __armor_target
            );
#endif
        });
#ifdef USE_ROS2
        if (debug) {
            s.add_rate_source<>("tf_pub", 100.0, [&]() {
                rcl_tf.pub_robot_tf(*tf, [](SimpleFrame frame) {
                    return SimpleFrame_to_str(frame);
                });
            });
        }

#endif
#ifdef USE_RERUN
        if (debug) {
            s.add_rate_source<>("rerun_tf", 15.0, [&]() {
                rerun_visual::log_robot_tf(*tf, [](SimpleFrame frame) {
                    return SimpleFrame_to_str(frame);
                });
            });
        }
#endif
    }

    if (camera) {
        camera->start<CameraTag>("hik");
    }
    if (serial) {
        serial->start<SerialTag>("serial");
    }
    s.build();
    if (vision_d_plan_loop) {
        plan_loop.start(run_solver_step);
    }
    s.run();

#ifdef USE_ROS2
    std::thread([&]() { rcl_node.spin(); }).detach();
#endif
    utils::SignalGuard::spin(std::chrono::milliseconds(1000));
    s.stop();
    plan_loop.stop();
    if (serial) {
        serial->stop();
    }
#ifdef USE_ROS2
    rcl_node.shutdown();
#endif
    for (int i = 0; i < 10; ++i) {
        AWAKENING_CRITICAL("改了东西记得同步其他有关的exe的src");
    }
    return 0;
}
