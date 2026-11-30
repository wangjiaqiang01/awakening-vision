# 逐帧曲线导出（PlotJuggler）

## 来源

vision-d 里的 `tools::Plotter` 能把自瞄链路每帧的标量曲线用 UDP 发给 PlotJuggler（参数 `--debug-udp`）。本仓库把这套能力移植到 `src/utils/plotter.hpp`，并接进 `standard` / `sentry` 的调试数据源，所以**不需要 Web 前端在跑也能看曲线**。

## 启用

```bash
./bin/standard <robot_name> true --plot   # 第二参数 true 打开调试，--plot 再叠加曲线导出
./bin/standard <robot_name> --plot        # 只要曲线：--plot 自己就会创建 debug ctx
./bin/standard <robot_name> --plot=9871   # 换端口
./bin/sentry  <robot_name> true --plot
```

- `--plot` 等价于 vision-d 的 `--debug-udp`（两个名字都收）。
- 默认目标 `127.0.0.1:9870`，即 PlotJuggler 的 UDP Server 插件默认端口。
- 启动时会打一条 `plot: 逐帧曲线已发往 UDP 127.0.0.1:9870` 的日志确认生效。

## 接收端（PlotJuggler）

1. 启动 `plotjuggler`（本机已装：`/snap/bin/plotjuggler`，`ros-humble-plotjuggler` 3.17.x）。
2. 左侧 **Data sources** → 选 **UDP Server**，端口填 9870，点开始。
3. 曲线名就是 JSON 的键，层级用 `_` 连接，例如 `debug_yaw`、`log_armor_target_target_state_cx`。

## 曲线键

| 前缀 | 内容 | 出处 |
| --- | --- | --- |
| `debug_*` | 云台/目标/控制量/延迟诊断等 20 条曲线：`yaw`、`pitch`、`target_yaw`、`control_v_yaw`、`control_a_yaw`、`yaw_diff`、`fly_time` …… | `src/tasks/base/web.cpp` 里 `DebugDatas` 的 `DEBUG_LOG_LIST` |
| `log_*` | `/dev/shm/awakening_log.json` 那一份：`armor_target`、`rune_target`、`wheel_odometry`、`referee`、`robo`、`joint` | `Web::write_log()` |

## 展平规则（与 vision-d 一致）

| JSON 类型 | 处理 |
| --- | --- |
| 数字 | 原样发送 |
| 布尔 | 转 `1` / `0` |
| 对象 | 递归展开，键用 `_` 连接 |
| 数组 | 只取最后一个数字元素（Web 侧是长度 100 的滚动窗口，最新值才是当前状态） |
| 字符串、空数组 | 丢弃 |
| 键名以 `_steady_ns` 结尾 | 丢弃（绝对纳秒时间会把横轴拉爆） |
| 非有限浮点（nan/inf） | 丢弃 |

## 开销与安全性

- 没加 `--plot` 时 `plot_sink()` 返回 `nullptr`，热路径上只多一次空指针判断。
- 每帧只有一个 60 KB 以内的 UDP 包；`sendto` 失败（PlotJuggler 没开、端口不通）静默忽略，绝不拖慢控制循环。
- 加了 `--plot` 但没开 Web 前端时，不再克隆图像、绘制调试图和做 JPEG 编码，只发曲线。

## 与 Web 前端的关系

两者互不影响：`is_web_running()` 只决定要不要渲染调试图、要不要写共享内存；曲线导出只由 `--plot` 决定。
（`debug_*` / `log_*` 两份 JSON 现在在 Web 不在跑时也会生成，只是不落盘给前端看。）

## 相关文件

- `src/utils/plotter.hpp`、`src/utils/plotter.cpp`：`Plotter`、`flatten_scalars()`、全局 sink。
- `src/tasks/base/web.cpp`：`write_debug_data()` 末尾把 `debug` 与 `log` 两份 JSON 展平后发出。
- `src/runtime/standard.cpp`、`src/runtime/sentry.cpp`：`--plot` 参数解析与调试数据源门控。
