#!/usr/bin/env bash
# Export image evidence, discover measured 3D planes and write inspectable outputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "$("${CONDA_EXE:-conda}" info --base)/etc/profile.d/conda.sh"
if (( $# > 1 )); then echo 'Usage: bash scripts/prepare_office_planes.sh [GPU_ID]' >&2; exit 2; fi
if [[ -n "${1:-}" ]]; then export CUDA_VISIBLE_DEVICES="$1"; fi

scene="${SOURCE:-/data/colmap_scenes/orange_office}"
views="${VIEWS:-96}"
if ! [[ "$views" =~ ^[1-9][0-9]*$ ]]; then echo 'VIEWS must be a positive integer.' >&2; exit 2; fi
cache="${PLANE_CACHE:-/data/nht_cache/$(basename "$scene")/layout_${views}}"
prior="$cache/prior"
if [[ -e "$prior" ]]; then
    echo "Prior output already exists: $prior. Inspect it, or set PLANE_CACHE to a fresh directory." >&2
    exit 1
fi
sam_checkpoint="${SAM3_CHECKPOINT:-}"
if [[ -z "$sam_checkpoint" && -f /data/checkpoints/sam3.pt ]]; then sam_checkpoint=/data/checkpoints/sam3.pt; fi
sam_args=()
moge_args=()
if [[ -n "$sam_checkpoint" ]]; then sam_args+=(--model "$sam_checkpoint"); fi
if [[ -n "${MOGE_CHECKPOINT:-}" ]]; then moge_args+=(--model "$MOGE_CHECKPOINT"); fi

setup_model() {
    local model="$1" package="$2" env_name="nht-$1"
    if ! conda run -n "$env_name" python -c "import $package" >/dev/null 2>&1; then
        bash scripts/setup_nht_plane_model.sh "$model"
    fi
    conda activate "$env_name"
}

shared=(--source "$scene" --views "$views")
setup_model sam3 sam3.model.sam3_image_processor
python scripts/prepare_nht_plane_evidence.py --backend sam3 "${sam_args[@]}" "${shared[@]}" \
    --output "$cache/sam3" --previews
evidence=(--evidence "$cache/sam3")

setup_model moge3 moge.model.v3
python scripts/prepare_nht_plane_evidence.py --backend moge3 "${moge_args[@]}" "${shared[@]}" \
    --output "$cache/moge3"
evidence+=(--evidence "$cache/moge3")

if [[ "${WITH_PIXELWISE:-0}" == 1 ]]; then
    setup_model pixelwise pxwplanar.inference.planarity.moge_inference
    python scripts/prepare_nht_plane_evidence.py --backend pixelwise-planarity "${shared[@]}" \
        --output "$cache/pixelwise" --previews
    evidence+=(--evidence "$cache/pixelwise")
fi

conda activate nht-a100
python scripts/nht_planar_precompute.py --source "$scene" --output "$prior" --discover "${evidence[@]}"
python scripts/inspect_nht_planes.py --run "$prior" --source "$scene" --output "$cache/projections" --views 6
