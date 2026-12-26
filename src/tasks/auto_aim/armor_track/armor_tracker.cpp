#include "armor_tracker.hpp"
#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/auto_aim/type.hpp"
#include "tasks/base/dta_utils.hpp"
#include "utils/logger.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>
namespace awakening::auto_aim {
struct ArmorTracker::Impl {
    Impl(const YAML::Node& config) {
        cfg_.load(config);
        AWAKENING_INFO("armor_tracker: ekf_update_stride={} (1=off)", cfg_.ekf_update_stride);
        if (cfg_.ekf_armor_pitch_filter != ArmorEkfPitchFilter::OFF) {
            AWAKENING_INFO(
                "armor_tracker: ekf_armor_pitch_filter={} threshold={:.3f} deg",
                cfg_.ekf_armor_pitch_filter == ArmorEkfPitchFilter::TALL ? "tall" : "short",
                cfg_.ekf_armor_pitch_threshold_rad * 180.0 / 3.14159265358979323846
            );
        }
    }

    double armor_los_pitch_rad(
        const Armor& armor,
        const ISO3& camera_cv_in_odom
    ) const noexcept {
        // vision-d 的 ypd_in_world[1] 是装甲板相对云台/相机世界系原点的仰角。
        // 这里使用相机在 odom 下的位置作为观测原点，避免机器人平移后 odom 原点漂移。
        const Vec3 delta = armor.pose.translation() - camera_cv_in_odom.translation();
        return std::atan2(delta.z(), std::hypot(delta.x(), delta.y()));
    }

    bool armor_pitch_allowed(double pitch_rad) const noexcept {
        if (cfg_.ekf_armor_pitch_filter == ArmorEkfPitchFilter::OFF) {
            return true;
        }
        if (!std::isfinite(pitch_rad)) {
            return false;
        }
        if (cfg_.ekf_armor_pitch_filter == ArmorEkfPitchFilter::TALL) {
            return pitch_rad >= cfg_.ekf_armor_pitch_threshold_rad;
        }
        return pitch_rad < cfg_.ekf_armor_pitch_threshold_rad;
    }

    void filter_armors_by_ekf_pitch(
        Armors& armors,
        const CameraInfo& camera_info,
        const ISO3& camera_cv_in_odom
    ) const {
        if (cfg_.ekf_armor_pitch_filter == ArmorEkfPitchFilter::OFF) {
            return;
        }
        for (auto it = armors.armors.begin(); it != armors.armors.end();) {
            Armor observed = *it;
            if (!ArmorTarget::armor_pnp(observed, camera_info, camera_cv_in_odom)
                || !armor_pitch_allowed(armor_los_pitch_rad(observed, camera_cv_in_odom)))
            {
                it = armors.armors.erase(it);
                continue;
            }
            ++it;
        }
    }
    ArmorTarget track(
        Armors& armors,
        const CameraInfo& camera_info,
        const ISO3& camera_cv_in_odom,
        int frame_id
    ) {
        // 可选高低板过滤：只允许指定 pitch 区间的装甲板进入后续关联与 EKF。
        filter_armors_by_ekf_pitch(armors, camera_info, camera_cv_in_odom);
        auto& cur = target_buf_[cur_target_idx_];
        auto& pre = target_buf_[pre_target_idx_];
        bool ekf_updated_this_frame = false;
        auto process = [&](int idx) {
            auto& t = target_buf_[idx];
            bool found = false;
            if (t.track_state.tracker_state == ArmorTarget::TrackState::LOST) {
                found = init_target(t, armors, frame_id, camera_info, camera_cv_in_odom);
            } else {
                found = update_target(t, armors, camera_info, camera_cv_in_odom);
                if (t.last_ekf_applied) {
                    ekf_updated_this_frame = true;
                }
            }
            update_fsm(found, idx, armors.timestamp);
            return found;
        };
        // 双缓冲，方便异常丢失恢复和操作手换目标。
        process(cur_target_idx_);

        if (cur.track_state.tracker_state == ArmorTarget::TrackState::TEMP_LOST) {
            process(pre_target_idx_);

            if (pre.track_state.tracker_state == ArmorTarget::TrackState::TRACKING) {
                std::swap(cur, pre);
                pre.track_state.tracker_state = ArmorTarget::TrackState::LOST;
            }
        } else if (cur.track_state.tracker_state == ArmorTarget::TrackState::TRACKING) {
            pre.track_state.tracker_state = ArmorTarget::TrackState::LOST;
        }
        armors.lights.erase(
            std::remove_if(
                armors.lights.begin(),
                armors.lights.end(),
                [](const Light& l) { return l.laji; }
            ),
            armors.lights.end()
        );

        if (ekf_updated_this_frame) {
            ++ekf_count_;
        }

        return target_buf_[cur_target_idx_].fast_copy_without_ekf(); //下游不让用ekf
    }
    bool init_target(
        ArmorTarget& target,
        Armors& armors,
        int frame_id,
        const CameraInfo& camera_info,
        const ISO3& camera_cv_in_odom
    ) noexcept {
        if (armors.armors.empty()) {
            return false;
        }
        const auto valid_target = [&](Armor& armor) {
            const bool valid_color =
                armor.color != ArmorColor::NONE && armor.color != ArmorColor::PURPLE;
            const bool keep_outpost =
                target_buf_[cur_target_idx_].target_number == ArmorClass::OUTPOST
                && armor.number != ArmorClass::OUTPOST && target_buf_[cur_target_idx_].check();
            const bool pnp_ok = ArmorTarget::armor_pnp(armor, camera_info, camera_cv_in_odom);
            return valid_color && !keep_outpost && pnp_ok;
        };
        Armor* selected_armor = nullptr;
        auto min_dis = std::numeric_limits<double>::max();
        for (auto& armor: armors.armors) {
            if (valid_target(armor)) {
                auto bbox = armor.key_points.bounding_box();
                auto dis = utils::calculate_distance_to_img_center(
                    (bbox.tl() + bbox.br()) / 2.0,
                    camera_info.camera_matrix
                );
                if (dis < min_dis) {
                    min_dis = dis;
                    selected_armor = &armor;
                }
            }
        }
        if (!selected_armor) {
            return false;
        }

        Armor init_target = *selected_armor;
        AWAKENING_INFO("init target: {}", string_by_armor_class(init_target.number));
        target.reset(init_target, cfg_, armors.timestamp, frame_id, camera_info, camera_cv_in_odom);
        target.track_state.tracker_state = ArmorTarget::TrackState::DETECTING;
        return true;
    }
    bool update_target(
        ArmorTarget& target,
        Armors& armors,
        const CameraInfo& camera_info,
        const ISO3& camera_cv_in_odom
    ) noexcept {
        std::vector<Armor> candidates;
        candidates.reserve(armors.armors.size());
        for (const auto& a: armors.armors) {
            if (a.number == target.target_number && a.color != ArmorColor::NONE
                && a.color != ArmorColor::PURPLE)
            {
                candidates.emplace_back(a);
            }
            // if (a.number == target.target_number)
            // {
            //     candidates.emplace_back(a);
            // }
        }
        target.predict_ekf(armors.timestamp);
        auto matched_armors =
            target.match_armor(candidates, armors.timestamp, camera_info, camera_cv_in_odom);
        std::vector<std::tuple<int, bool, Light>> matched_lights;
        if (cfg_.ekf_armor_pitch_filter == ArmorEkfPitchFilter::OFF) {
            matched_lights = target.match_light(
                armors.lights,
                matched_armors,
                armors.timestamp,
                camera_info,
                camera_cv_in_odom
            );
        }
        // 过滤开启时禁用独立灯条更新，避免未经高低判定的灯条绕过过滤进入 EKF。
        const int updated = target.update(
            matched_armors,
            matched_lights,
            armors.timestamp,
            camera_info,
            camera_cv_in_odom
        );
        return updated > 0;
    }
    void update_fsm(bool found, size_t i, const TimePoint& now) noexcept {
        auto& target = target_buf_[i];
        auto& s = target.track_state;
        if (found)
            ++found_count_;
        dta_utils::update_fsm(
            found,
            s,
            cfg_.tracking_thres,
            dta_utils::elapsed_sec(target.last_update, now),
            lost_time_thres(target)
        );
    }
    double lost_time_thres(const ArmorTarget& target) const noexcept {
        return (target.target_number == ArmorClass::OUTPOST) ? cfg_.lost_time_thres_outpost
                                                             : cfg_.lost_time_thres;
    }
    void set_sentry(bool is_sentry) {
        iam_sentry = is_sentry;
    }

    int found_count_ = 0;
    int ekf_count_ = 0;

    size_t cur_target_idx_ = 0;
    size_t pre_target_idx_ = 1;
    std::array<ArmorTarget, 2> target_buf_;
    ArmorTrackerCfg cfg_;
    bool iam_sentry = false;
};
ArmorTracker::ArmorTracker(const YAML::Node& config): _impl(std::make_unique<Impl>(config)) {}
ArmorTracker::~ArmorTracker() noexcept = default;

ArmorTarget ArmorTracker::track(
    Armors& armors,
    const CameraInfo& camera_info,
    const ISO3& camera_cv_in_odom,
    int frame_id
) {
    return _impl->track(armors, camera_info, camera_cv_in_odom, frame_id);
}
int ArmorTracker::get_count() {
    return _impl->found_count_;
}
void ArmorTracker::reset_count() {
    _impl->found_count_ = 0;
}
int ArmorTracker::get_ekf_count() {
    return _impl->ekf_count_;
}
void ArmorTracker::reset_ekf_count() {
    _impl->ekf_count_ = 0;
}
void ArmorTracker::set_sentry(bool is_sentry) {
    _impl->set_sentry(is_sentry);
}
} // namespace awakening::auto_aim
