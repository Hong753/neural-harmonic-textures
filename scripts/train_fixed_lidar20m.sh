#!/usr/bin/env bash
# Direct Orange4F run on a 16 GiB CUDA 12.8 GPU.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SOURCE="${SOURCE:-/data/colmap_scenes/orange4f}"
# Orange4F stores its aligned LiDAR samples in the native COLMAP points3D table.
unset LIDAR_PLY
export COLMAP_LIDAR=1
export INIT_CAP=20000000 CAP_MAX=20000000 POSITION_POLICY=fixed
export FEATURE_ADAM=host SCENE_PROFILE=large50 DATA_FACTOR=2
export TRAIN_VIEWS=300 STOP_STEP=30000 EVAL_VIEWS=16
export RESULT_DIR="${RESULT_DIR:-/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fixed_lidar20m_factor2_views300}"
exec bash "$root/scripts/probe_local_training.sh" no-opacity-reg
