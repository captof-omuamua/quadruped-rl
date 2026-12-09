#!/usr/bin/env bash
# Relaunch `qrl train` from its latest checkpoint if it dies (e.g. OOM on a shared machine).
# usage: scripts/train_supervised.sh <run> <total_minutes> [extra qrl train args]
cd "$(dirname "$0")/.."
RUN=${1:-main}; MIN=${2:-150}; shift 2 || true
for attempt in $(seq 1 30); do
  if [ -f "checkpoints/$RUN/latest.pt" ]; then RES="--resume checkpoints/$RUN/latest.pt"; else RES=""; fi
  OPENBLAS_NUM_THREADS=1 uv run --no-sync qrl train --run "$RUN" --minutes "$MIN" $RES "$@" && break
  echo "[supervisor] attempt $attempt died, restarting in 20 s" >&2
  sleep 20
done
