#!/usr/bin/env bash
# Fresh NHT + MILo with WorldMirror normals, structural births and LiDAR-only mesh growth.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
  echo "Usage: bash scripts/joint_lidar.sh {train|resume|view} {orange4f|orange_office} GPU [trainer flags | PORT [PUBLIC_HOST]]" >&2
  exit 2
}
[[ $# -ge 3 && "$3" =~ ^[0-9]+$ ]] || usage
mode=$1
scene=$2
gpu=$3
shift 3
case "$scene" in
  orange4f) port=8108 ;;
  orange_office) port=8109 ;;
  *) usage ;;
esac
root="/data/3dgs_outputs/$scene/nht"
export WM_RUN_DIR="${LIDAR_RUN_DIR:-$root/joint_milo_lidar_pairs_128k}"
case "$mode" in
  train|resume)
    exec bash scripts/joint_wm.sh "$mode" "$scene" "$gpu" --adaptive-lidar "$@"
    ;;
  view)
    [[ $# -le 2 ]] || usage
    export CUDA_VISIBLE_DEVICES="$gpu"
    args=(--output "$WM_RUN_DIR" --bind 0.0.0.0 --port "${1:-$port}")
    if [[ -n "${2:-}" ]]; then args+=(--public-host "$2"); fi
    exec python -u scripts/view_milo_nht.py "$scene" "${args[@]}" \
      --baseline "$root/joint_milo_wm_spawn_128k/final.pt"
    ;;
  *) usage ;;
esac
