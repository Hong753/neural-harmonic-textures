#!/usr/bin/env bash
# Direct Orange4F run on a 16 GiB CUDA 12.8 GPU.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SOURCE="${SOURCE:-/data/colmap_scenes/orange4f}"
cloud_args=(--source "$SOURCE")
[[ -z "${LIDAR_PLY:-}" ]] || cloud_args+=(--ply "$LIDAR_PLY")
lidar_path="$(python "$root/scripts/resolve_orange4f_lidar.py" "${cloud_args[@]}")"
export LIDAR_PLY="$lidar_path"
export INIT_CAP=20000000 CAP_MAX=20000000 POSITION_POLICY=fixed
export FEATURE_ADAM=host SCENE_PROFILE=large50 DATA_FACTOR=2
export TRAIN_VIEWS=300 STOP_STEP=30000 EVAL_VIEWS=16
export RESULT_DIR="${RESULT_DIR:-/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fixed_lidar20m_factor2_views300}"
exec bash "$root/scripts/probe_local_training.sh" no-opacity-reg
