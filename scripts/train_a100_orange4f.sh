#!/usr/bin/env bash
# Launch one member of the matched three-GPU Orange4F experiment.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
arm="${1:-}"
case "$arm" in
    fixed)      export GPU=0 POSITION_POLICY=fixed ;;
    discrete)   export GPU=1 POSITION_POLICY=fixed-split ;;
    continuous) export GPU=2 POSITION_POLICY=warmup-split ;;
    *) echo 'Usage: bash scripts/train_a100_orange4f.sh fixed|discrete|continuous' >&2; exit 2 ;;
esac

export SOURCE="${SOURCE:-/data/colmap_scenes/orange4f}"
out="${OUTPUT_ROOT:-/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k}"
export RESULT_DIR="${RESULT_DIR:-$out/$arm}"
unset LIDAR_PLY INIT_CAP CAP_MAX
export COLMAP_LIDAR=1 UNCAPPED=1
export FEATURE_ADAM=gpu SCENE_PROFILE=large50
export DATA_FACTOR=1 TRAIN_VIEWS=0 EVAL_VIEWS=16
export MAX_STEPS=120000 STOP_STEP=120000 COLOR_REFINE_STEPS=12000
export WARMUP_STEPS=7000 RAMP_STEPS=2000 REFINE_EVERY=2000 REFINE_STOP=80000
echo "GPU $GPU | $arm | all native LiDAR rows | $MAX_STEPS updates | $RESULT_DIR"
exec bash "$root/scripts/probe_local_training.sh" no-opacity-reg
