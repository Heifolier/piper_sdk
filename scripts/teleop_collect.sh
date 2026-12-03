#!/usr/bin/env bash
# =============================================================================
# 一键实时示教采集（右臂拖动示教 → 左臂跟随 → 分集保存数据）
#
# 用法：
#   bash scripts/teleop_collect.sh              # 一键启动（推荐）
#   bash scripts/teleop_collect.sh --no-camera  # 不录腕部相机
#   bash scripts/teleop_collect.sh --speed 20   # 更保守的跟随速度
#
# 启动后：
#   - 左臂自动回零点、对齐到右臂起点
#   - 屏幕提示按【回车】开始
#   - 拖动右臂，左臂实时跟随；捏合手柄控制左臂夹爪
#   - 【回车】= 结束当前集并开始下一集；【q 回车】/ Ctrl-C = 结束并保存
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CAMERA=1
ARGS=()
for a in "$@"; do
  case "$a" in
    --no-camera) CAMERA=0 ;;
    *) ARGS+=("$a") ;;
  esac
done

LEADER="${PIPER_LEADER_CAN:-can1}"
FOLLOWER="${PIPER_FOLLOWER_CAN:-can0}"

echo "=============================================================="
echo " PiPER 双臂实时示教采集"
echo "   leader:   ${LEADER}（示教臂，拖动）"
echo "   follower: ${FOLLOWER}（执行臂，带夹爪，实时跟随）"
echo "=============================================================="

# --- 环境检查 ---
for c in "$LEADER" "$FOLLOWER"; do
  if ! ip link show "$c" >/dev/null 2>&1; then
    echo "[错误] 找不到 CAN 接口 $c，请先接好两个 USB-CAN 适配器"; exit 1
  fi
  STATE=$(ip -details link show "$c" | awk '/can state/{print $3}')
  BR=$(ip -details link show "$c" | awk '/bitrate/{print $2}')
  echo "[检查] $c: state=$STATE bitrate=$BR"
  if [ "$STATE" != "ERROR-ACTIVE" ] && [ "$STATE" != "UP" ]; then
    echo "[警告] $c 未处于 ERROR-ACTIVE，可能没接机械臂或总线异常"
  fi
done

# --- 执行臂不能在示教模式 ---
SMODE=$(python3 - "$FOLLOWER" <<'PY_CAN'
import sys, time
from piper_sdk import C_PiperInterface_V2
p = C_PiperInterface_V2(can_name=sys.argv[1])
p.ConnectPort(piper_init=False)
time.sleep(0.6)
print(p.GetArmStatus().arm_status.ctrl_mode)
PY_CAN
)
if [ "$SMODE" = "2" ]; then
  echo
  echo "[错误] 执行臂(${FOLLOWER})仍处于示教模式(0x02)。"
  echo "       请把执行臂控制盒上的【示教开关】关掉（示教臂保持示教开关打开）。"
  exit 2
fi

# --- 相机占用清理（可选） ---
pkill -f "orbbec_[d]epth_bridge" 2>/dev/null || true
pkill -f "orbbec_[b]ridge" 2>/dev/null || true
sleep 1

# --- 启动 ---
# 没有 Orbbec 相机设备时自动不录像（避免启动失败）
if [ "$CAMERA" = "1" ] && ! lsusb 2>/dev/null | grep -qi orbbec; then
  echo "[提示] 未检测到 Orbbec 相机，改为不录像（--camera 已关闭）"
  CAMERA=0
fi
CMD=(python3 tools/teleop_mirror.py --oneclick --leader "$LEADER" --follower "$FOLLOWER")
if [ "$CAMERA" = "1" ]; then CMD+=(--camera); fi
if [ ${#ARGS[@]} -gt 0 ]; then CMD+=("${ARGS[@]}"); fi

echo
echo "[启动] ${CMD[*]}"
echo
exec "${CMD[@]}"
