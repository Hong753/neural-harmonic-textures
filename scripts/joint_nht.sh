#!/usr/bin/env bash
# Run in the existing nht-a100 environment. Each scene runs on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "Usage: bash scripts/joint_nht.sh {train|resume|view} {orange4f|orange_office} GPU [trainer flags | PORT [PUBLIC_HOST]]" >&2
  exit 2
}
[[ $# -ge 3 && "$3" =~ ^[0-9]+$ ]] || usage
mode=$1
scene=$2
export CUDA_VISIBLE_DEVICES="$3"
shift 3
case "$scene" in
  orange4f) port=8104 ;;
  orange_office) port=8105 ;;
  *) usage ;;
esac
root="/data/3dgs_outputs/$scene/nht"
output="${OUTPUT:-$root/joint_milo_layout_128k}"
echo "$scene | $mode | GPU $CUDA_VISIBLE_DEVICES | $output"
case "$mode" in
  train|resume)
    source="${SOURCE:-/data/colmap_scenes/$scene}"
    if [[ -z "${SOURCE:-}" && "$scene" == orange4f && ! -d "$source/images" ]]; then
      source=/data/gh_workspace/data/orange_4F_first_gs_input
    fi
    args=(--source "$source" --output "$output")
    if [[ "$mode" == resume ]]; then args+=(--resume); fi
    if [[ -n "${PLANE_CACHE:-}" ]]; then args+=(--plane-cache "$PLANE_CACHE"); fi
    exec python -u scripts/train_joint_nht.py "$scene" "${args[@]}" "$@"
    ;;
  view)
    [[ $# -le 2 ]] || usage
    args=(--output "$output" --bind 0.0.0.0 --port "${1:-$port}")
    if [[ -n "${2:-}" ]]; then args+=(--public-host "$2"); fi
    args+=(--baseline "$root/milo_dense_24k/final.pt" --baseline "$root/milo_lidar_12k/final.pt")
    exec python -u scripts/view_milo_nht.py "$scene" "${args[@]}"
    ;;
  *) usage ;;
esac
