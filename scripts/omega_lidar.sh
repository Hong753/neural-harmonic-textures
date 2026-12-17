#!/usr/bin/env bash
# Run in the existing nht-a100 environment with its editable gsplat install.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
  echo "Usage: bash scripts/omega_lidar.sh {train|resume|view} {orange4f|orange_office} GPU [trainer flags | PORT [PUBLIC_HOST]]" >&2
  exit 2
}
[[ $# -ge 3 && "$3" =~ ^[0-9]+$ ]] || usage
mode=$1
scene=$2
export CUDA_VISIBLE_DEVICES="$3"
shift 3
case "$scene" in
  orange4f) port=8098 ;;
  orange_office) port=8099 ;;
  *) usage ;;
esac
output="${OUTPUT:-/data/3dgs_outputs/$scene/nht/omega_lidar_120k}"
echo "$scene | $mode | GPU $CUDA_VISIBLE_DEVICES | $output"
case "$mode" in
  train|resume)
    source="${SOURCE:-/data/colmap_scenes/$scene}"
    if [[ -z "${SOURCE:-}" && "$scene" == orange4f && ! -d "$source/images" ]]; then
      source=/data/gh_workspace/data/orange_4F_first_gs_input
    fi
    args=(--source "$source" --output "$output")
    if [[ "$mode" == resume ]]; then args+=(--resume); fi
    if [[ -n "${CONTINUOUS:-}" ]]; then args+=(--continuous "$CONTINUOUS"); fi
    exec python -u scripts/train_omega.py "$scene" "${args[@]}" "$@"
    ;;
  view)
    [[ $# -le 2 ]] || usage
    args=(--output "$output" --bind 0.0.0.0 --port "${1:-$port}")
    if [[ -n "${2:-}" ]]; then args+=(--public-host "$2"); fi
    exec python -u scripts/view_disk_nht.py "$scene" "${args[@]}"
    ;;
  *) usage ;;
esac
