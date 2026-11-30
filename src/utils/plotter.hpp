#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <netinet/in.h>
#include <nlohmann/json.hpp>
#include <string>

namespace awakening::utils {
// 把逐帧标量曲线以 JSON 文本通过 UDP 发给 PlotJuggler 的 UDP Server 插件。
//
// 对应 vision-d 中 tools::Plotter 的能力：PlotJuggler 端添加 UDP Server 数据源并监听
// 9870（端口可配置），每个 UDP 包是一帧完整的 JSON 对象，JSON 的键就是曲线名。
// 发送失败/端口未监听时静默丢弃，绝不影响控制主流程。
class Plotter {
public:
    explicit Plotter(std::string host = "127.0.0.1", uint16_t port = 9870);
    ~Plotter();

    Plotter(const Plotter&) = delete;
    Plotter& operator=(const Plotter&) = delete;
    Plotter(Plotter&&) = delete;
    Plotter& operator=(Plotter&&) = delete;

    // 套接字与目标地址都初始化成功时为 true；否则 plot() 是空操作。
    bool ok() const noexcept {
        return socket_ >= 0 && valid_target_;
    }

    // 发送一帧曲线。
    void plot(const nlohmann::json& curves);

private:
    int socket_ { -1 };
    sockaddr_in destination_ {};
    bool valid_target_ { false };
    std::mutex mutex_;
};

// 把任意嵌套 JSON 展平成 "a_b_c" -> 标量 的曲线表。
//
// 规则与 Web/Rerun 侧的展平保持一致：数字保留；布尔转 1/0；对象递归且键用 '_' 连接；
// 数组只取最后一个数字元素（Web 侧是长度 100 的滚动窗口，只有最新值代表当前状态）；
// 字符串、空数组、非有限浮点丢弃；键名以 "_steady_ns" 结尾的绝对纳秒时间丢弃，
// 避免把曲线横轴拉爆（与 vision-d 的过滤规则相同）。
nlohmann::json flatten_scalars(const nlohmann::json& input);

// 进程级曲线接收器；未启用时返回 nullptr，调用方据此零开销跳过。
Plotter* plot_sink();

// 启用曲线发送（默认 127.0.0.1:9870），返回是否成功。重复调用会替换旧的接收器。
bool set_plot_target(const std::string& host = "127.0.0.1", uint16_t port = 9870);

// 关闭曲线发送。
void close_plot();
} // namespace awakening::utils
