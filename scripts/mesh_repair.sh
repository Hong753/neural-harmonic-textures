#!/usr/bin/env bash
# Use an active nht-a100 environment. The third argument selects a physical GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
usage() {
  echo "Usage: bash scripts/mesh_repair.sh {train-v2|resume-v2|view-v2|train|view} {orange4f|orange_office} GPU [viewer port [public host]]" >&2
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
baseline="$root/mesh_nht_wm20_120k"
original="$root/mesh_nht_wm20_repair120k"
case "$1" in
  train-v2|resume-v2|view-v2) run="$root/mesh_nht_wm20_repair_v2_120k" ;;
  train|view) run="$original" ;;
  *) usage ;;
esac
seed="$root/meshes/wm32_lidar_20mm/mesh.ply"
export CUDA_VISIBLE_DEVICES="$3"
echo "$scene | GPU $3 | $run"
case "$1" in
  train|train-v2|resume-v2)
    [[ $# == 3 ]] || usage
    resume=(--resume)
    if [[ "$1" == train-v2 ]]; then
      if [[ -e "$run/checkpoint.pt" || -e "$run/final.pt" ]]; then
        echo "A v2 checkpoint already exists. Use resume-v2 $scene $3 to continue it." >&2
        exit 1
      fi
      resume=()
      echo "Fresh optimization from step 0. No checkpoint will be loaded."
    elif [[ "$1" == resume-v2 && ! -s "$run/checkpoint.pt" && ! -s "$run/final.pt" ]]; then
      echo "No v2 checkpoint yet. Use train-v2 $scene $3." >&2
      exit 1
    fi
    # Follow nonstandard original PLY locations. On resume, keep the exact
    # input path stored by the repair run, even if the old run has moved.
    for config in "$run/config.json" "$original/config.json" "$baseline/config.json"; do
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
    inputs="$baseline/inputs"
    if [[ "$run" != "$original" && ! -d "$inputs" ]]; then
      inputs="$original/inputs"
    fi
    # Copy only the untrained mesh cache. The trainer checks the source,
    # center, settings and SHA-256 of the copy before accepting it.
    if [[ "$1" == train-v2 && ! -e "$run" ]]; then
      for prior in "$original" "$baseline"; do
        [[ -s "$prior/initial_mesh.json" && -s "$prior/initial_mesh.ply" ]] || continue
        mkdir -p "$run"
        cp -n --reflink=auto "$prior/initial_mesh.ply" "$prior/initial_mesh.json" "$run/"
        break
      done
    fi
    echo "Initial mesh: $seed"
    exec python -u scripts/train_disk_nht.py "$scene" \
      --mesh "$seed" --output "$run" "${resume[@]}" \
      --reuse-inputs "$inputs" \
      --init-faces 12000000 --max-faces 20000000 --max-disks 30000000 \
      --steps 120000 --warmup 7000 --refine-every 400 --save-every 3000 \
      --repair-surfaces --repair-views 16 --repair-budget 65536
    ;;
  view|view-v2)
    args=(--bind 0.0.0.0 --port "${4:-$port}")
    if [[ -n "${5:-}" ]]; then args+=(--public-host "$5"); fi
    exec python -u scripts/view_disk_nht.py "$scene" --output "$run" "${args[@]}"
    ;;
  *) usage ;;
esac
