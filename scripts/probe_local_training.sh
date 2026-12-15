#!/usr/bin/env bash
# Usage: bash scripts/probe_local_training.sh baseline|no-opacity-reg
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NHT_ROOT"
variant="${1:-}"
case "$variant" in
    baseline|no-opacity-reg) ;;
    *) echo 'Usage: bash scripts/probe_local_training.sh baseline|no-opacity-reg' >&2; exit 2 ;;
esac
source_scene="${SOURCE:-/data/colmap_scenes/orange4f}"
factor="${DATA_FACTOR:-2}"
cap="${CAP_MAX:-4000000}"
steps="${STOP_STEP:-3000}"
train_views="${TRAIN_VIEWS:-0}"
if [[ ! "$train_views" =~ ^[0-9]+$ ]]; then
    echo 'TRAIN_VIEWS must be a nonnegative integer (0 keeps all training views).' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1
if [[ -n "${NHT_LOG_ROOT:-}" ]]; then
    mkdir -p "$NHT_LOG_ROOT"
    log_dir="$(mktemp -d -- "$NHT_LOG_ROOT/live-log.XXXXXXXX")"
else
    log_dir="$(mktemp -d -t nht-probe.XXXXXXXX)"
fi
log_file="$log_dir/training.log"
echo "Live training log: $log_file"
export NHT_PROBE_RESULT_FILE="$log_dir/result-path"
extra_args=()
[[ -z "${NHT_SH_CONTROL:-}" ]] || extra_args+=(--sh-control "$NHT_SH_CONTROL")
if [[ "${NHT_SURFACE:-0}" == 1 ]]; then
    extra_args+=(--surface-targets "${SURFACE_TARGETS:?Missing surface targets directory}")
fi
if [[ "${NHT_LIDAR_PLANES:-0}" == 1 ]]; then
    extra_args+=(--lidar-planes)
    [[ -z "${PLANE_PRIOR_DIR:-}" ]] || extra_args+=(--plane-prior-dir "$PLANE_PRIOR_DIR")
    [[ "${DISCOVER_PLANES:-0}" != 1 ]] || extra_args+=(--discover-planes)
    [[ -z "${PLANE_VOXEL_FRACTION:-}" ]] || extra_args+=(--plane-voxel-fraction "$PLANE_VOXEL_FRACTION")
    [[ -z "${PLANE_TOLERANCE_FRACTION:-}" ]] || extra_args+=(--plane-tolerance-fraction "$PLANE_TOLERANCE_FRACTION")
    if [[ -n "${PLANE_EVIDENCE_DIRS:-}" ]]; then
        IFS=: read -r -a evidence_dirs <<< "$PLANE_EVIDENCE_DIRS"
        for evidence_dir in "${evidence_dirs[@]}"; do
            extra_args+=(--plane-evidence "$evidence_dir")
        done
    fi
fi
if [[ "${NHT_MOGE_SUPERVISION:-0}" == 1 ]]; then
    extra_args+=(--moge-supervision)
    [[ -z "${MOGE_CACHE:-}" ]] || extra_args+=(--moge-cache "$MOGE_CACHE")
    [[ -z "${MOGE_EVERY:-}" ]] || extra_args+=(--moge-every "$MOGE_EVERY")
    [[ -z "${MOGE_MAX_SIDE:-}" ]] || extra_args+=(--moge-max-side "$MOGE_MAX_SIDE")
    [[ -z "${MOGE_DEPTH_WEIGHT:-}" ]] || extra_args+=(--moge-depth-weight "$MOGE_DEPTH_WEIGHT")
    [[ -z "${MOGE_NORMAL_WEIGHT:-}" ]] || extra_args+=(--moge-normal-weight "$MOGE_NORMAL_WEIGHT")
fi
[[ -z "${RESULT_DIR:-}" ]] || extra_args+=(--result-dir "$RESULT_DIR")
[[ -z "${DATA_CACHE:-}" ]] || extra_args+=(--data-cache "$DATA_CACHE")
[[ -z "${INIT_CAP:-}" ]] || extra_args+=(--init-cap "$INIT_CAP")
[[ -z "${LIDAR_PLY:-}" ]] || extra_args+=(--lidar-ply "$LIDAR_PLY")
[[ "${COLMAP_LIDAR:-0}" != 1 ]] || extra_args+=(--colmap-lidar)
[[ -z "${SCENE_PROFILE:-}" ]] || extra_args+=(--scene-profile "$SCENE_PROFILE")
[[ -z "${REFINE_STOP:-}" ]] || extra_args+=(--refine-stop "$REFINE_STOP")
if [[ "${UNCAPPED:-0}" == 1 ]]; then
    extra_args+=(--uncapped)
else
    extra_args+=(--cap-max "$cap")
fi
set +e
python scripts/probe_local_training.py "$variant" \
    --source "$source_scene" --data-factor "$factor" \
    --feature-adam "${FEATURE_ADAM:-gpu}" \
    --max-steps "${MAX_STEPS:-30000}" --color-refine-steps "${COLOR_REFINE_STEPS:-3000}" \
    --warmup-steps "${WARMUP_STEPS:-7000}" --ramp-steps "${RAMP_STEPS:-2000}" \
    --refine-every "${REFINE_EVERY:-100}" \
    --position-policy "${POSITION_POLICY:-free}" "${extra_args[@]}" \
    --stop-step "$steps" --eval-views "${EVAL_VIEWS:-16}" \
    --train-views "$train_views" 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}
set -e
if [[ -s "$NHT_PROBE_RESULT_FILE" ]]; then
    IFS= read -r result < "$NHT_PROBE_RESULT_FILE"
    cp "$log_file" "$result/training.log"
    rm "$log_file" "$NHT_PROBE_RESULT_FILE"
    rmdir "$log_dir"
    echo "Probe outputs: $result"
else
    echo "Probe did not create an output directory; log: $log_file" >&2
fi
exit "$status"
