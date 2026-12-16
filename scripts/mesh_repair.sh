#!/usr/bin/env bash
# Use an active nht-a100 environment. The third argument selects a physical GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
usage() {
  echo "Usage: bash scripts/mesh_repair.sh {train|view} {orange4f|orange_office} GPU [viewer port [public host]]" >&2
  exit 2
}
[[ $# -ge 3 && $# -le 5 && "$3" =~ ^[0-9]+$ ]] || usage
scene=$2
case "$scene" in
  orange4f) port=8096 ;;
  orange_office) port=8097 ;;
  *) usage ;;
esac
root="/data/3dgs_outputs/$scene/nht"
run="$root/mesh_nht_wm20_repair120k"
seed="$root/meshes/wm32_lidar_20mm/mesh.ply"
export CUDA_VISIBLE_DEVICES="$3"
echo "$scene | GPU $3 | $run"
case "$1" in
  train)
    [[ $# == 3 ]] || usage
    # Follow nonstandard original PLY locations. On resume, keep the exact
    # input path stored by the repair run, even if the old run has moved.
    for config in "$run/config.json" "$root/mesh_nht_wm20_120k/config.json"; do
      [[ -s "$config" ]] || continue
      recorded=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("initial_mesh") or "")' "$config")
      if [[ -n "$recorded" && ( "$config" == "$run/config.json" || -s "$recorded" ) ]]; then
        seed="$recorded"
        break
      fi
    done
    if [[ ! -s "$seed" && ! -s "$run/checkpoint.pt" && ! -s "$run/final.pt" ]]; then
      echo "Missing fused 20 mm mesh at $seed. Restore it or run WorldMirror hybrid fusion first." >&2
      exit 1
    fi
    echo "Initial mesh: $seed"
    exec python -u scripts/train_disk_nht.py "$scene" \
      --mesh "$seed" --output "$run" --resume \
      --reuse-inputs "$root/mesh_nht_wm20_120k/inputs" \
      --init-faces 12000000 --max-faces 20000000 --max-disks 30000000 \
      --steps 120000 --warmup 7000 --refine-every 400 --save-every 3000 \
      --repair-surfaces --repair-views 16 --repair-budget 65536
    ;;
  view)
    args=(--bind 0.0.0.0 --port "${4:-$port}")
    if [[ -n "${5:-}" ]]; then args+=(--public-host "$5"); fi
    exec python -u scripts/view_disk_nht.py "$scene" --output "$run" "${args[@]}"
    ;;
  *) usage ;;
esac
