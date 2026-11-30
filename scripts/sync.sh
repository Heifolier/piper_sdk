#!/usr/bin/env bash
# 本地 <-> 远程 同步脚本（源码唯一真源在本地，远程只跑）
# 用法:
#   scripts/sync.sh push                 # 推送全部源码
#   scripts/sync.sh push drivers/orbbec_camera.py native
#   scripts/sync.sh pull results         # 拉取结果
#   scripts/sync.sh shell                # 直接进远程工程目录
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="robot"
REMOTE_DIR="/home/mio/handeye_calibration"
EXCLUDES=(--exclude '__pycache__/' --exclude '*.pyc' --exclude 'native/build/' --exclude '.git/')

cmd="${1:-push}"; shift || true

case "$cmd" in
  push)
    mkdir -p "$LOCAL_DIR"
    if [ "$#" -eq 0 ]; then
      rsync -az "${EXCLUDES[@]}" \
        --exclude 'data/sessions/' --exclude 'results/' \
        "$LOCAL_DIR"/ "$REMOTE:$REMOTE_DIR"/
    else
      for p in "$@"; do
        rsync -az "${EXCLUDES[@]}" "$LOCAL_DIR/$p" "$REMOTE:$REMOTE_DIR/$(dirname "$p")"/
      done
    fi
    echo "[sync] pushed ${*:-ALL} -> $REMOTE:$REMOTE_DIR"
    ;;
  pull)
    if [ "$#" -eq 0 ]; then
      rsync -az "$REMOTE:$REMOTE_DIR"/ "$LOCAL_DIR"/
    else
      for p in "$@"; do
        mkdir -p "$LOCAL_DIR/$(dirname "$p")"
        rsync -az "$REMOTE:$REMOTE_DIR/$p" "$LOCAL_DIR/$(dirname "$p")"/
      done
    fi
    echo "[sync] pulled ${*:-ALL} <- $REMOTE:$REMOTE_DIR"
    ;;
  shell)
    exec ssh -t "$REMOTE" "cd $REMOTE_DIR && exec bash -l"
    ;;
  *)
    echo "用法: $0 {push|pull|shell} [paths...]" >&2
    exit 2
    ;;
esac
