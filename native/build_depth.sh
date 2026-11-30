#!/usr/bin/env bash
# 编译 RGB-D 深度桥接（远程机器人主机上执行）
#   ./native/build_depth.sh          # 编译 native/orbbec_depth_bridge
#   ./native/build_depth.sh --all    # 顺带编译彩色桥接 native/orbbec_bridge（需 orbbec_bridge.cpp）
# 依赖：g++ >= 9（C++17）、libopencv-dev、OrbbecSDK v1.10.37
# 可用环境变量 ORBBEC_SDK_DIR 覆盖 SDK 根目录。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="${ORBBEC_SDK_DIR:-/home/mio/orbbec_v1/sdk/OrbbecSDK_v1.10.37}"
SDK_INC="$SDK_DIR/SDK/include"
SDK_LIB="$SDK_DIR/SDK/lib"

if [ ! -f "$SDK_INC/libobsensor/hpp/Filter.hpp" ]; then
  echo "[build_depth][error] 找不到 OrbbecSDK 头文件: $SDK_INC" >&2
  echo "[build_depth][hint] 请设置 ORBBEC_SDK_DIR 指向 OrbbecSDK_v1.10.37 根目录" >&2
  exit 1
fi
if ! command -v pkg-config >/dev/null || ! pkg-config --exists opencv4; then
  echo "[build_depth][error] 缺少 OpenCV 开发包（pkg-config opencv4 不可用）" >&2
  exit 1
fi

CXX="${CXX:-g++}"
# -isystem 抑制第三方 SDK 头文件里的告警，只对自己代码做 -Wall -Wextra
CXXFLAGS=(-O2 -std=c++17 -Wall -Wextra -Wpedantic -isystem "$SDK_INC")
# shellcheck disable=SC2207
OPENCV_FLAGS=($(pkg-config --cflags --libs opencv4))
LDFLAGS=(-L"$SDK_LIB" -lOrbbecSDK "-Wl,-rpath,$SDK_LIB")

mkdir -p "$HERE/build"
echo "[build_depth] SDK   : $SDK_DIR"
echo "[build_depth] OpenCV: $(pkg-config --modversion opencv4)"
echo "[build_depth] 编译 orbbec_depth_bridge ..."
"$CXX" "${CXXFLAGS[@]}" "$HERE/orbbec_depth_bridge.cpp" "${OPENCV_FLAGS[@]}" "${LDFLAGS[@]}" \
  -o "$HERE/build/orbbec_depth_bridge"

if [ "${1:-}" = "--all" ] && [ -f "$HERE/orbbec_bridge.cpp" ]; then
  echo "[build_depth] 编译 orbbec_bridge ..."
  "$CXX" "${CXXFLAGS[@]}" "$HERE/orbbec_bridge.cpp" "${OPENCV_FLAGS[@]}" "${LDFLAGS[@]}" \
    -o "$HERE/build/orbbec_bridge"
fi

echo "[build_depth][ok] 产物: $HERE/build/orbbec_depth_bridge"
echo "[build_depth][hint] 运行前设置: export LD_LIBRARY_PATH=$SDK_LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
