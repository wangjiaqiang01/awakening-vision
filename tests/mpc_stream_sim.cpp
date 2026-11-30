#include "angles.h"
#include "tasks/auto_aim/armor_control/very_aimer.hpp"
#include "tasks/auto_aim/armor_track/armor_target.hpp"
#include "tasks/auto_aim/auto_aim_fsm.hpp"
#include "tasks/base/common.hpp"
#include "utils/common/type_common.hpp"
#include "utils/drivers/command_protocol.hpp"
#include "utils/utils.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace awakening;
using namespace awakening::auto_aim;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kObsHz = 120.0;
constexpr double kCmdHz = 100.0;
constexpr double kBulletSpeed = 22.0;

struct Scenario {
    std::string name;
    ArmorClass armor_class;
    double duration_s;
    // rotating: 3 m 处、半径 0.2 m、2 s 一圈
    double center_x;
    double radius;
    double period_s;
    // sweep: 3 m 处、±10° 正弦平扫
    double sweep_amplitude_deg;
};

struct GroundTruth {
    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;
    double vcx = 0.0;
    double vcy = 0.0;
    double vcz = 0.0;
    double yaw = 0.0;
    double vyaw = 0.0;
};

GroundTruth ground_truth(const Scenario& s, double t) {
    GroundTruth g;

    if (s.name == "rotating4") {
        const double omega = 2.0 * kPi / s.period_s;
        const double theta = omega * t;

        // 四块装甲板绕固定在 3 m 处的车体中心旋转；板心半径仍为 r。
        g.cx = s.center_x;
        g.cy = 0.0;
        g.cz = 0.0;
        g.vcx = 0.0;
        g.vcy = 0.0;
        g.vcz = 0.0;
        g.yaw = theta;
        g.vyaw = omega;
        return g;
    }

    if (s.name == "rotating") {
        const double omega = 2.0 * kPi / s.period_s;
        const double theta = omega * t;

        // 单块装甲板绕 3 m 处圆心、半径 r 的圆做匀速旋转。
        g.cx = s.center_x + s.radius * std::cos(theta);
        g.cy = s.radius * std::sin(theta);
        g.cz = 0.0;
        g.vcx = -s.radius * omega * std::sin(theta);
        g.vcy = s.radius * omega * std::cos(theta);
        g.vcz = 0.0;
        g.yaw = theta;
        g.vyaw = omega;
        return g;
    }

    if (s.name == "sweep") {
        const double amplitude = s.sweep_amplitude_deg * kPi / 180.0;
        const double omega = 2.0 * kPi / s.period_s;
        const double theta = amplitude * std::sin(omega * t);
        const double dtheta = amplitude * omega * std::cos(omega * t);

        // 沿 3 m 圆弧平扫：yaw 角就是 theta，距离保持 3 m。
        g.cx = s.center_x * std::cos(theta);
        g.cy = s.center_x * std::sin(theta);
        g.cz = 0.0;
        g.vcx = -s.center_x * std::sin(theta) * dtheta;
        g.vcy = s.center_x * std::cos(theta) * dtheta;
        g.vcz = 0.0;
        g.yaw = theta;
        g.vyaw = dtheta;
        return g;
    }

    throw std::runtime_error("unknown scenario: " + s.name);
}

ArmorTarget make_target(const Scenario& s, double obs_t, double obs_age_s) {
    ArmorTarget target;
    target.target_number = s.armor_class;
    target.cfg.lost_time_thres = 0.5;
    target.cfg.lost_time_thres_outpost = 0.5;
    target.track_state.tracker_state = ArmorTarget::TrackState::TRACKING;
    target.is_inited = true;
    target.last_match_count = 1;

    const GroundTruth g = ground_truth(s, obs_t);
    const auto now = Clock::now();
    const auto state_ts =
        now - std::chrono::duration_cast<TimePoint::duration>(
                  std::chrono::duration<double>(obs_age_s)
              );

    target.set_target_state([&](armor_point_motion_model::State& st) {
        namespace idx = armor_point_motion_model::idx;
        st.x.setZero();

        st.x[idx::CX] = g.cx;
        st.x[idx::VCX] = g.vcx;
        st.x[idx::CY] = g.cy;
        st.x[idx::VCY] = g.vcy;
        st.x[idx::CZ] = g.cz;
        st.x[idx::VCZ] = g.vcz;
        st.x[idx::C_ROT_Z] = g.yaw;
        st.x[idx::VYAW] = g.vyaw;

        // 旋转靶的装甲板半径 0.2 m；平扫的单板用 BASE，几何半径由模型置 0。
        const double r = (s.armor_class == ArmorClass::BASE) ? 0.001 : s.radius;
        st.x[idx::LOG_R1] = std::log(r);
        st.x[idx::LOG_R2] = std::log(r);
        st.x[idx::H] = 0.0;

        st.timestamp = state_ts;
        st.frame_id = 1; // GIMBAL_ODOM
    });

    target.last_update = state_ts;
    target.update_count = 1;
    return target;
}

ISO3 pose_from_cmd(double yaw_deg, double pitch_deg) {
    ISO3 pose = ISO3::Identity();
    pose.linear() = utils::rpy2matrix(
        Vec3(0.0, angles::from_degrees(pitch_deg), angles::from_degrees(yaw_deg)),
        utils::RPYOrder::XYZ
    );
    return pose;
}

void write_obs_header(std::ofstream& out) {
    out << "t_s,cx_m,cy_m,cz_m,target_yaw_deg,target_vyaw_deg_s,"
        << "armor0_x,armor0_y,armor0_z,armor1_x,armor1_y,armor1_z,"
        << "armor2_x,armor2_y,armor2_z,armor3_x,armor3_y,armor3_z\n";
}

void write_obs_row(std::ofstream& out, const Scenario& s, double t) {
    const auto target = make_target(s, t, 0.0);
    const auto state = target.get_target_state();
    const auto armors = state.get_armors_pose(s.armor_class);

    out << std::fixed << std::setprecision(9)
        << t << ',' << state.pos().x() << ',' << state.pos().y() << ',' << state.pos().z()
        << ',' << angles::to_degrees(state.yaw())
        << ',' << angles::to_degrees(state.vyaw());

    for (int i = 0; i < 4; ++i) {
        if (i < static_cast<int>(armors.size())) {
            const Vec3 p = armors[i].translation();
            out << ',' << p.x() << ',' << p.y() << ',' << p.z();
        } else {
            out << ",0,0,0";
        }
    }
    out << '\n';
}

void write_cmd_header(std::ofstream& out) {
    out << "t_s,obs_t_s,obs_age_ms,valid,appear,"
        << "yaw_deg,pitch_deg,v_yaw_deg_s,v_pitch_deg_s,a_yaw_deg_s2,a_pitch_deg_s2,"
        << "target_yaw_deg,target_pitch_deg,yaw_err_deg,pitch_err_deg,"
        << "fire,select_id,aim_x_m,aim_y_m,aim_z_m,"
        << "wire_yaw_deg,wire_pitch_deg,wire_v_pitch_deg_s,wire_a_pitch_deg_s2,frame_bytes\n";
}

struct RunStats {
    int obs_rows = 0;
    int cmd_rows = 0;
    int valid_cmds = 0;
    int fire_cmds = 0;
    int select_switches = 0;
    double max_abs_v_yaw = 0.0;
    double max_abs_v_pitch = 0.0;
    double max_abs_a_yaw = 0.0;
    double max_abs_a_pitch = 0.0;
    double max_abs_yaw_err = 0.0;
    double max_abs_pitch_err = 0.0;
    double mean_abs_yaw_err = 0.0;
};

RunStats run_scenario(
    const Scenario& s,
    const std::string& out_dir,
    double pitch_sign = -1.0
) {
    auto root = YAML::LoadFile("config/dong.yaml");
    YAML::Node cfg = YAML::Clone(root["very_aimer"]);
    // 测试用干净几何：去掉实车偏置，固定 100 Hz 对应的 10 ms MPC 步长。
    cfg["type"] = "mpc";
    cfg["mpc_mode"] = "vision_d";
    cfg["gimbal_response_delay_ms"] = 0.0;
    cfg["base_yaw_offset"] = 0.0;
    cfg["base_pitch_offset"] = 0.0;
    cfg["sample_total_time"] = 1.0;
    cfg["sample_horizon"] = 100; // dt = 10 ms, 2*dt = 20 ms
    cfg["max_yaw_acc"] = 50.0;
    cfg["max_pitch_acc"] = 100.0;
    cfg["ballistic_trajectory"]["gravity"] = 9.8;
    cfg["ballistic_trajectory"]["resistance"] = 0.001;

    VeryAimer aimer(cfg);

    const std::string prefix = out_dir + "/" + s.name;
    std::ofstream obs(prefix + "_observations.csv");
    std::ofstream cmd(prefix + "_commands.csv");
    std::ofstream bin(prefix + "_commands.bin", std::ios::binary);
    if (!obs || !cmd || !bin) {
        throw std::runtime_error("failed to open output files under " + out_dir);
    }

    write_obs_header(obs);
    write_cmd_header(cmd);

    RunStats stats;
    const int n_obs = static_cast<int>(std::floor(s.duration_s * kObsHz + 1e-9)) + 1;
    for (int k = 0; k < n_obs; ++k) {
        const double t = k / kObsHz;
        write_obs_row(obs, s, t);
        stats.obs_rows++;
    }

    ISO3 last_cmd_pose = ISO3::Identity();
    double last_yaw_deg = 0.0;
    double last_pitch_deg = 0.0;
    int last_select_id = -1;

    const int n_cmd = static_cast<int>(std::floor(s.duration_s * kCmdHz + 1e-9)) + 1;
    for (int k = 0; k < n_cmd; ++k) {
        const double t_cmd = k / kCmdHz;
        const double obs_t = std::floor(t_cmd * kObsHz + 1e-9) / kObsHz;
        const double obs_age_s = std::max(0.0, t_cmd - obs_t);

        // 理想观测：直接把 ground truth 写进 target state；VeryAimer 会再按
        // (now - state.timestamp) 预测到当前时刻，等效于用 120 Hz 最新观测。
        auto target = make_target(s, obs_t, obs_age_s);
        auto command = aimer.very_aim(
            target,
            kBulletSpeed,
            AutoAimFsm::AIM_SINGLE_ARMOR,
            last_cmd_pose, // shoot_in_gimbal_odom：假设发射器与云台同向
            last_cmd_pose  // gimbal_in_gimbal_odom：假设云台完美跟到上一帧
        );

        const bool valid = command.appear && command.is_valid();
        if (valid) {
            stats.valid_cmds++;
            last_yaw_deg = command.yaw;
            last_pitch_deg = command.pitch;
            last_cmd_pose = pose_from_cmd(command.yaw, command.pitch);
            if (command.fire_advice) stats.fire_cmds++;
            if (command.select_id != last_select_id) {
                if (last_select_id >= 0) stats.select_switches++;
                last_select_id = command.select_id;
            }
        }

        const double yaw_err = angles::shortest_angular_distance_degrees(
            command.yaw, command.target_yaw
        );
        const double pitch_err = std::abs(command.pitch - command.target_pitch);

        if (valid) {
            stats.max_abs_v_yaw = std::max(stats.max_abs_v_yaw, std::abs(command.v_yaw));
            stats.max_abs_v_pitch = std::max(stats.max_abs_v_pitch, std::abs(command.v_pitch));
            stats.max_abs_a_yaw = std::max(stats.max_abs_a_yaw, std::abs(command.a_yaw));
            stats.max_abs_a_pitch =
                std::max(stats.max_abs_a_pitch, std::abs(command.a_pitch));
            stats.max_abs_yaw_err = std::max(stats.max_abs_yaw_err, std::abs(yaw_err));
            stats.max_abs_pitch_err = std::max(stats.max_abs_pitch_err, pitch_err);
            stats.mean_abs_yaw_err += std::abs(yaw_err);
        }

        const float wire_yaw = static_cast<float>(valid ? command.yaw : last_yaw_deg);
        const float wire_pitch = static_cast<float>(
            pitch_sign * (valid ? command.pitch : last_pitch_deg)
        );
        const float wire_v_yaw = static_cast<float>(valid ? command.v_yaw : 0.0);
        const float wire_v_pitch = static_cast<float>(
            pitch_sign * (valid ? command.v_pitch : 0.0)
        );
        const float wire_a_yaw = static_cast<float>(valid ? command.a_yaw : 0.0);
        const float wire_a_pitch = static_cast<float>(
            pitch_sign * (valid ? command.a_pitch : 0.0)
        );

        std::vector<uint8_t> frame;
        if (valid) {
            frame = VisionCommand::encode(
                wire_yaw,
                wire_pitch,
                command.fire_advice,
                wire_v_yaw,
                wire_v_pitch,
                wire_a_yaw,
                wire_a_pitch
            );
        } else {
            frame = VisionCommand::encode_hold(wire_yaw, wire_pitch);
        }
        if (frame.size() != VisionCommand::kFrameSize) {
            throw std::runtime_error("VisionCommand frame size mismatch");
        }
        bin.write(reinterpret_cast<const char*>(frame.data()), frame.size());

        Vec3 aim = Vec3::Zero();
        if (valid) {
            aim = command.aim_point.pose.translation();
        }

        cmd << std::fixed << std::setprecision(9)
            << t_cmd << ',' << obs_t << ',' << (obs_age_s * 1000.0) << ','
            << (valid ? 1 : 0) << ',' << (command.appear ? 1 : 0) << ','
            << command.yaw << ',' << command.pitch << ','
            << command.v_yaw << ',' << command.v_pitch << ','
            << command.a_yaw << ',' << command.a_pitch << ','
            << command.target_yaw << ',' << command.target_pitch << ','
            << yaw_err << ',' << pitch_err << ','
            << (command.fire_advice ? 1 : 0) << ',' << command.select_id << ','
            << aim.x() << ',' << aim.y() << ',' << aim.z() << ','
            << wire_yaw << ',' << wire_pitch << ','
            << wire_v_pitch << ',' << wire_a_pitch << ','
            << frame.size() << '\n';

        stats.cmd_rows++;
    }

    if (stats.valid_cmds > 0) {
        stats.mean_abs_yaw_err /= static_cast<double>(stats.valid_cmds);
    }

    return stats;
}

void write_readme(
    const std::string& out_dir,
    const Scenario& rotating,
    const Scenario& sweep,
    const RunStats& rot_stats,
    const RunStats& sweep_stats
) {
    std::ofstream out(out_dir + "/README.txt");
    out << std::fixed << std::setprecision(3);
    out << "MPC stream simulation\n"
        << "=====================\n\n"
        << "Input assumptions:\n"
        << "- Camera / observation rate: 120 Hz\n"
        << "- Command / send rate: 100 Hz\n"
        << "- Bullet speed: " << kBulletSpeed << " m/s\n"
        << "- MPC: type=mpc, mpc_mode=vision_d, sample_horizon=100, dt=10 ms\n"
        << "- Gimbal: perfect tracking. The command pose is used as the next shoot/gimbal pose; no lag/noise.\n"
        << "- Observation: ideal ground truth written into ArmorTarget state, no detector noise and no EKF update noise.\n"
        << "- Ballistic trajectory: gravity=9.8, resistance=0.001.\n"
        << "- Base yaw/pitch offsets are forced to 0 for clean geometry.\n"
        << "- Binary frame: 38 bytes, little endian, pitch/v_pitch/a_pitch multiplied by pitch_sign=-1, "
        << "matching standard.cpp send path.\n\n"
        << "rotating scenario:\n"
        << "- Rotation center at x=" << rotating.center_x << " m, plate orbit radius=" << rotating.radius
        << " m, one revolution every " << rotating.period_s << " s.\n"
        << "- Continuous theta = 2*pi*t/period; single BASE armor plate orbiting the center.\n"
        << "- Duration=" << rotating.duration_s << " s; observations=" << rot_stats.obs_rows
        << ", commands=" << rot_stats.cmd_rows << ", valid=" << rot_stats.valid_cmds << ".\n"
        << "- max|v_yaw|=" << rot_stats.max_abs_v_yaw << " deg/s, max|a_yaw|="
        << rot_stats.max_abs_a_yaw << " deg/s^2, max|v_pitch|="
        << rot_stats.max_abs_v_pitch << " deg/s, max|a_pitch|="
        << rot_stats.max_abs_a_pitch << " deg/s^2.\n\n"
        << "sweep scenario:\n"
        << "- Target at 3 m, single BASE armor, yaw = " << sweep.sweep_amplitude_deg
        << " deg * sin(2*pi*t/" << sweep.period_s << "), moving on a 3 m arc.\n"
        << "- Duration=" << sweep.duration_s << " s; observations=" << sweep_stats.obs_rows
        << ", commands=" << sweep_stats.cmd_rows << ", valid=" << sweep_stats.valid_cmds << ".\n"
        << "- max|v_yaw|=" << sweep_stats.max_abs_v_yaw << " deg/s, max|a_yaw|="
        << sweep_stats.max_abs_a_yaw << " deg/s^2, max|v_pitch|="
        << sweep_stats.max_abs_v_pitch << " deg/s, max|a_pitch|="
        << sweep_stats.max_abs_a_pitch << " deg/s^2.\n\n"
        << "rotating4 scenario (four-armor NO3):\n"
        << "- Same 3 m center, 0.2 m armor radius, 2 s / revolution, but NO3 has four armors.\n"
        << "- select_armor switches plates; target_yaw is piecewise: slow drift within a plate + jump at a plate switch.\n"
        << "- Files: rotating4_observations.csv, rotating4_commands.csv, rotating4_commands.bin.\n\n"
        << "Files:\n"
        << "- *_observations.csv: 120 Hz ideal target/armor geometry.\n"
        << "- *_commands.csv: 100 Hz VeryAimer output and wire values. yaw_deg/pitch_deg are the position command p; "
        << "v_* is deg/s and a_* is deg/s^2.\n"
        << "- *_commands.bin: concatenated 38-byte VisionCommand frames at 100 Hz.\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir = "output/mpc_stream_sim";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--help") {
            std::cout << "usage: " << argv[0] << " [--out DIR]\n";
            return 0;
        }
    }

    std::filesystem::create_directories(out_dir);

    const Scenario rotating {
        .name = "rotating",
        .armor_class = ArmorClass::BASE,
        .duration_s = 2.5,
        .center_x = 3.0,
        .radius = 0.2,
        .period_s = 2.0,
        .sweep_amplitude_deg = 0.0,
    };
    const Scenario rotating4 {
        .name = "rotating4",
        .armor_class = ArmorClass::NO3,
        .duration_s = 2.5,
        .center_x = 3.0,
        .radius = 0.2,
        .period_s = 2.0,
        .sweep_amplitude_deg = 0.0,
    };
    const Scenario sweep {
        .name = "sweep",
        .armor_class = ArmorClass::BASE,
        .duration_s = 2.5,
        .center_x = 3.0,
        .radius = 0.0,
        .period_s = 2.0,
        .sweep_amplitude_deg = 10.0,
    };

    std::cout << "running rotating scenario...\n";
    const RunStats rot = run_scenario(rotating, out_dir);
    std::cout << "running rotating4 scenario...\n";
    const RunStats rot4 = run_scenario(rotating4, out_dir);
    std::cout << "running sweep scenario...\n";
    const RunStats swp = run_scenario(sweep, out_dir);

    write_readme(out_dir, rotating, sweep, rot, swp);

    auto print = [](const std::string& name, const RunStats& s) {
        std::cout << std::fixed << std::setprecision(3)
            << name << ": obs=" << s.obs_rows << " cmd=" << s.cmd_rows
            << " valid=" << s.valid_cmds << " fire=" << s.fire_cmds
            << " select_switches=" << s.select_switches << '\n'
            << "  max|v_yaw|=" << s.max_abs_v_yaw << " deg/s"
            << " max|v_pitch|=" << s.max_abs_v_pitch << " deg/s\n"
            << "  max|a_yaw|=" << s.max_abs_a_yaw << " deg/s^2"
            << " max|a_pitch|=" << s.max_abs_a_pitch << " deg/s^2\n"
            << "  yaw_err mean=" << s.mean_abs_yaw_err << " deg"
            << " max=" << s.max_abs_yaw_err << " deg"
            << " pitch_err max=" << s.max_abs_pitch_err << " deg\n";
    };
    print("rotating", rot);
    print("rotating4", rot4);
    print("sweep", swp);
    std::cout << "output: " << out_dir << '\n';
    return 0;
}
