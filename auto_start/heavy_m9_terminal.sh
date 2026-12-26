#!/usr/bin/env bash
# heavy_m9 视觉程序 —— 桌面终端窗口自启入口
# 由 ~/.config/autostart/awakening-heavy-m9.desktop 调用

WORK_DIR="/home/srm/Desktop/vision-27/awakening-vision-heavy"
cd "$WORK_DIR" || exit 1

echo "============================================================"
echo "  AWAKENING heavy_m9 启动于 $(date '+%Y-%m-%d %H:%M:%S')"
echo "  目录: $WORK_DIR"
echo "  指令: ./bin/standard config/heavy_m9.yaml true --plot"
echo "============================================================"

# run.sh race 不重新编译，只负责加载 ROS/MVS 环境变量后启动 bin/standard，
# 并在程序异常退出时交给 guard.sh 自动重启
./run.sh race standard config/heavy_m9.yaml true --plot
RET=$?

echo
echo "============================================================"
echo "  程序已退出（退出码 $RET），按任意键关闭此窗口..."
echo "============================================================"
read -n 1 -s -r
