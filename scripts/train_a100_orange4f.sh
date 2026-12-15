#!/usr/bin/env bash
# Launch one A100 NHT experiment with a native COLMAP LiDAR cloud.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
arm="${1:-}"
usage='Usage: bash scripts/train_a100_orange4f.sh fixed|discrete|continuous|planar|planar-moge|surface|3dgs|3dgut [GPU_ID]'
if (( $# > 2 )); then echo "$usage" >&2; exit 2; fi
export NHT_LIDAR_PLANES=0 NHT_MOGE_SUPERVISION=0 NHT_SURFACE=0
unset NHT_SH_CONTROL
case "$arm" in
    fixed)      slot=0; export POSITION_POLICY=fixed ;;
    discrete)   slot=1; export POSITION_POLICY=fixed-split ;;
    continuous) slot=2; export POSITION_POLICY=warmup-split ;;
    3dgs|3dgut) slot=0; export POSITION_POLICY=warmup-split NHT_SH_CONTROL="$arm" ;;
    planar)     slot=0; export POSITION_POLICY=warmup-split NHT_LIDAR_PLANES=1 ;;
    planar-moge) slot=0; export POSITION_POLICY=warmup-split NHT_LIDAR_PLANES=1 NHT_MOGE_SUPERVISION=1 ;;
    surface)    slot=0; export POSITION_POLICY=warmup-split NHT_SURFACE=1 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

visible=(0 1 2)
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=, read -r -a visible <<< "$CUDA_VISIBLE_DEVICES"
fi
if (( ${#visible[@]} == 1 )); then slot=0; fi
gpu="${2-${GPU:-${visible[slot]:-}}}"
if [[ ! "$gpu" =~ ^([0-9]+|(GPU|MIG)-[[:alnum:]/-]+)$ ]]; then
    echo "Choose one visible GPU ID for $arm. $usage" >&2
    exit 2
fi
if [[ -v CUDA_VISIBLE_DEVICES && ",$CUDA_VISIBLE_DEVICES," != *",$gpu,"* ]]; then
    echo "GPU $gpu is outside CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES. Choose an ID from that list." >&2
    exit 2
fi
export GPU="$gpu"

export SOURCE="${SOURCE:-/data/colmap_scenes/orange4f}"
scene_name="$(basename "$SOURCE")"
out="${OUTPUT_ROOT:-/data/3dgs_outputs/$scene_name/3dgs_finetuning/a100_nht_native120k}"
if [[ "$arm" == surface ]]; then
    export SURFACE_TARGETS="${SURFACE_TARGETS:-$out/priors/planargs_all/surface_targets}"
fi
if [[ "$arm" == planar-moge ]]; then
    view_tag="${VIEWS:-0}"
    if [[ "$view_tag" == 0 ]]; then view_tag=all; fi
    prior_root="${PLANE_CACHE:-$out/priors/${PLANE_PROMPT_SET:-planargs}_${view_tag}}"
    export PLANE_PRIOR_DIR="${PLANE_PRIOR_DIR:-$prior_root/prior}"
fi
export MAX_STEPS=120000 STOP_STEP="${STOP_STEP:-120000}"
if [[ ! "$STOP_STEP" =~ ^[1-9][0-9]{0,5}$ ]] || (( STOP_STEP > MAX_STEPS )); then
    echo "STOP_STEP must be an integer between 1 and $MAX_STEPS." >&2
    exit 2
fi
run_name="$arm"
if [[ -n "${NHT_SH_CONTROL:-}" ]]; then
    out="${OUTPUT_ROOT:-/data/3dgs_outputs/$scene_name/nht}"
    run_name="${arm}_continuous"
fi
if (( STOP_STEP < MAX_STEPS )); then run_name="${arm}_probe${STOP_STEP}"; fi
export RESULT_DIR="${RESULT_DIR:-$out/$run_name}"
unset LIDAR_PLY INIT_CAP CAP_MAX
export COLMAP_LIDAR=1 UNCAPPED=1
export FEATURE_ADAM=gpu SCENE_PROFILE=large50
export DATA_FACTOR=1 TRAIN_VIEWS=0 EVAL_VIEWS=16
export COLOR_REFINE_STEPS=12000
export WARMUP_STEPS=7000 RAMP_STEPS=2000 REFINE_EVERY=2000 REFINE_STOP=80000
echo "GPU $GPU | $arm | all native LiDAR rows | $STOP_STEP of $MAX_STEPS updates | $RESULT_DIR"
exec bash "$root/scripts/probe_local_training.sh" no-opacity-reg
