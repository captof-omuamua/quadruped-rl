#!/usr/bin/env bash
# Sparse-clone only the Unitree Go1 folder (+ LICENSE) from MuJoCo Menagerie.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=third_party/mujoco_menagerie
if [ -d "$DEST/unitree_go1" ]; then echo "already present"; exit 0; fi
mkdir -p third_party
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie "$DEST"
git -C "$DEST" sparse-checkout set unitree_go1
ls "$DEST/unitree_go1"
