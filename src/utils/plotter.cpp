#include "utils/plotter.hpp"

#include <arpa/inet.h>
#include <cmath>
#include <exception>
#include <memory>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>

namespace awakening::utils {
namespace {
    // PlotJuggler 的 UDP Server 单包远小于 64 KiB；超限直接丢弃，避免 IP 分片导致整帧丢失。
    constexpr std::size_t kMaxDatagram = 60 * 1024;

    std::string join_key(const std::string& prefix, const std::string& key) {
        return prefix.empty() ? key : prefix + "_" + key;
    }

    bool is_steady_ns_key(const std::string& key) {
        constexpr std::string_view kSuffix = "_steady_ns";
        return key.size() >= kSuffix.size()
            && key.compare(key.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
    }

    void flatten_into(const std::string& prefix, const nlohmann::json& value, nlohmann::json& out) {
        if (value.is_boolean()) {
            out[prefix] = value.get<bool>() ? 1 : 0;
        } else if (value.is_number()) {
            if (value.is_number_float() && !std::isfinite(value.get<double>())) {
                return;
            }
            out[prefix] = value;
        } else if (value.is_object()) {
            for (auto it = value.begin(); it != value.end(); ++it) {
                const auto key = join_key(prefix, it.key());
                if (is_steady_ns_key(key)) {
                    continue;
                }
                flatten_into(key, it.value(), out);
            }
        } else if (value.is_array()) {
            // 滚动窗口：只有最后一个元素代表当前状态。
            if (!value.empty() && value.back().is_number()) {
                flatten_into(prefix, value.back(), out);
            }
        }
    }
} // namespace

Plotter::Plotter(std::string host, uint16_t port) {
    socket_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (socket_ < 0) {
        return;
    }
    destination_.sin_family = AF_INET;
    destination_.sin_port = ::htons(port);
    // inet_pton 比 inet_addr 严格：能区分非法地址与 255.255.255.255。
    valid_target_ = ::inet_pton(AF_INET, host.c_str(), &destination_.sin_addr) == 1;
    if (!valid_target_) {
        ::close(socket_);
        socket_ = -1;
    }
}

Plotter::~Plotter() {
    if (socket_ >= 0) {
        ::close(socket_);
    }
}

void Plotter::plot(const nlohmann::json& curves) {
    if (!ok()) {
        return;
    }
    std::string payload;
    try {
        payload = curves.dump();
    } catch (const std::exception&) {
        return;
    }
    if (payload.size() > kMaxDatagram) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    // 目标端没启动或端口不通时不重试：调试可视化不能影响控制循环。
    (void)::sendto(
        socket_,
        payload.data(),
        payload.size(),
        0,
        reinterpret_cast<const sockaddr*>(&destination_),
        sizeof(destination_)
    );
}

nlohmann::json flatten_scalars(const nlohmann::json& input) {
    nlohmann::json curves = nlohmann::json::object();
    flatten_into(std::string {}, input, curves);
    return curves;
}

namespace {
    std::mutex& sink_mutex() {
        static std::mutex mutex;
        return mutex;
    }

    std::unique_ptr<Plotter>& sink() {
        static std::unique_ptr<Plotter> instance;
        return instance;
    }
} // namespace

Plotter* plot_sink() {
    std::lock_guard<std::mutex> lock(sink_mutex());
    return sink().get();
}

bool set_plot_target(const std::string& host, uint16_t port) {
    auto plotter = std::make_unique<Plotter>(host, port);
    const bool ok = plotter->ok();
    std::lock_guard<std::mutex> lock(sink_mutex());
    sink() = ok ? std::move(plotter) : nullptr;
    return ok;
}

void close_plot() {
    std::lock_guard<std::mutex> lock(sink_mutex());
    sink().reset();
}
} // namespace awakening::utils
