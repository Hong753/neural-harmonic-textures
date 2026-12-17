#!/usr/bin/env bash
# Run in the existing nht-a100 environment with its editable gsplat install.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
  echo "Usage: bash scripts/milo_lidar.sh {train|resume|view|dense|resume-dense|view-dense} {orange4f|orange_office} GPU [trainer flags | PORT [PUBLIC_HOST]]" >&2
  exit 2
}
[[ $# -ge 3 && "$3" =~ ^[0-9]+$ ]] || usage
mode=$1
scene=$2
export CUDA_VISIBLE_DEVICES="$3"
shift 3
case "$scene" in
  orange4f) port=8100 ;;
  orange_office) port=8101 ;;
  *) usage ;;
esac
root="/data/3dgs_outputs/$scene/nht"
output="${OUTPUT:-$root/milo_lidar_12k}"
train_options=()
view_options=()
case "$mode" in
  dense|resume-dense|view-dense)
    output="${OUTPUT:-$root/milo_dense_24k}"
    train_options=(--dense --triangulator tetgenpy)
    view_options=(--baseline "$root/milo_lidar_12k/final.pt")
    port=$((port + 2))
    ;;
esac
echo "$scene | $mode | GPU $CUDA_VISIBLE_DEVICES | $output"
case "$mode" in
  train|resume|dense|resume-dense)
    source="${SOURCE:-/data/colmap_scenes/$scene}"
    if [[ -z "${SOURCE:-}" && "$scene" == orange4f && ! -d "$source/images" ]]; then
      source=/data/gh_workspace/data/orange_4F_first_gs_input
    fi
    args=(--source "$source" --output "$output")
    if [[ "$mode" == resume || "$mode" == resume-dense ]]; then args+=(--resume); fi
    if [[ -n "${CONTINUOUS:-}" ]]; then args+=(--continuous "$CONTINUOUS"); fi
    exec python -u scripts/train_milo.py "$scene" "${args[@]}" "${train_options[@]}" "$@"
    ;;
  view|view-dense)
    [[ $# -le 2 ]] || usage
    args=(--output "$output" --bind 0.0.0.0 --port "${1:-$port}")
    if [[ -n "${2:-}" ]]; then args+=(--public-host "$2"); fi
    exec python -u scripts/view_milo_nht.py "$scene" "${args[@]}" "${view_options[@]}"
    ;;
  *) usage ;;
esac
