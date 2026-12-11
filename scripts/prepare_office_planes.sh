#!/usr/bin/env bash
# Export image evidence, discover measured 3D planes and write inspectable outputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/nht_conda.sh
usage='Usage: bash scripts/prepare_office_planes.sh [GPU_ID [all|masks|geometry|surface-evidence]]'
if (( $# > 2 )); then echo "$usage" >&2; exit 2; fi
stage="${2:-all}"
case "$stage" in all|masks|geometry|surface-evidence) ;; *) echo "$usage" >&2; exit 2 ;; esac
if [[ -n "${1:-}" ]]; then export CUDA_VISIBLE_DEVICES="$1"; fi

scene="${SOURCE:-/data/colmap_scenes/orange_office}"
views="${VIEWS:-0}"
if ! [[ "$views" =~ ^(0|[1-9][0-9]*)$ ]]; then echo 'VIEWS must be a nonnegative integer (0 uses all training cameras).' >&2; exit 2; fi
view_tag="$views"
fit_args=()
previews=(--previews)
if [[ "$views" == 0 ]]; then
    view_tag=all
    fit_args+=(--all-evidence-views)
    # The all-camera gallery draws both mask overlays directly from the exported maps.
    previews=()
fi
prompt_set="${PLANE_PROMPT_SET:-planargs}"
case "$prompt_set" in
    planargs|mushroom|layout) ;;
    *) echo 'PLANE_PROMPT_SET must be planargs, mushroom, or layout.' >&2; exit 2 ;;
esac
out="${OUTPUT_ROOT:-/data/3dgs_outputs/$(basename "$scene")/3dgs_finetuning/a100_nht_native120k}"
cache_root="$out/priors"
cache="${PLANE_CACHE:-$cache_root/${prompt_set}_${view_tag}}"
echo "Prior exports and gallery: $cache"
# Geometry predictions do not depend on text prompts. The exporter rechecks
# the input fingerprint and model settings before reusing any cached frame.
geometry_root="$cache"
if [[ ! -v PLANE_CACHE && "$prompt_set" != layout ]]; then
    geometry_root="$cache_root/layout_${view_tag}"
fi
moge_cache="${MOGE_CACHE:-$cache/moge3}"
px_cache="${PIXELWISE_CACHE:-$cache/pixelwise}"
if [[ ! -v MOGE_CACHE && ! -e "$moge_cache" && -f "$geometry_root/moge3/manifest.json" ]]; then
    moge_cache="$geometry_root/moge3"
fi
if [[ ! -v PIXELWISE_CACHE && ! -e "$px_cache" && -f "$geometry_root/pixelwise/manifest.json" ]]; then
    px_cache="$geometry_root/pixelwise"
fi
prior="$cache/prior"
if [[ "$stage" == all && -e "$prior" ]]; then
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
    # Concurrent scene runs share the model environments. Release the setup
    # lock before either process starts inference on its own GPU.
    (
        flock -x 9
        if ! conda run -n "$env_name" python -c "import $package" >/dev/null 2>&1; then
            bash scripts/setup_nht_plane_model.sh "$model"
        fi
    ) 9<scripts/setup_nht_plane_model.sh
    nht_conda_activate "$env_name"
}

shared=(--source "$scene" --views "$views")
review_args=(--cache "$cache")
if [[ "$stage" != geometry && ( "$stage" != surface-evidence || ! -s "$cache/sam3/manifest.json" ) ]]; then
    setup_model sam3 sam3.model.sam3_image_processor
    python scripts/prepare_nht_plane_evidence.py --backend sam3 --prompt-set "$prompt_set" "${sam_args[@]}" "${shared[@]}" \
        --output "$cache/sam3" "${previews[@]}"
    if [[ "$views" != 0 ]]; then
        nht_conda_activate nht-a100
        python scripts/build_plane_review.py "${review_args[@]}"
    fi
fi

if [[ "$stage" == masks || ( "$stage" == surface-evidence && ! -s "$px_cache/manifest.json" ) ||
      ( "$stage" == all && "${WITH_PIXELWISE:-0}" == 1 ) ]]; then
    setup_model pixelwise pxwplanar.inference.planarity.moge_inference
    python scripts/prepare_nht_plane_evidence.py --backend pixelwise-planarity "${shared[@]}" \
        --output "$px_cache" "${previews[@]}"
fi
if [[ "$stage" == masks ]]; then
    nht_conda_activate nht-a100
    python scripts/build_plane_review.py "${review_args[@]}" --pixelwise "$px_cache"
    exit 0
fi

reuse=()
if [[ "$stage" == geometry ]]; then
    for mask_cache in "$cache/sam3" "$px_cache"; do
        if [[ ! -s "$mask_cache/manifest.json" ]]; then
            echo "Missing $mask_cache/manifest.json. Run the masks stage first." >&2
            exit 1
        fi
    done
    reuse+=(--reuse)
fi
if [[ "$stage" != surface-evidence || ! -s "$moge_cache/manifest.json" ]]; then
    setup_model moge3 moge.model.v3
    python scripts/prepare_nht_plane_evidence.py --backend moge3 "${moge_args[@]}" "${shared[@]}" \
        --output "$moge_cache"
fi
if [[ "$stage" == surface-evidence ]]; then exit 0; fi
evidence=(--evidence "$cache/sam3" --evidence "$moge_cache")
review_args+=(--moge "$moge_cache")
if [[ "$stage" == geometry || "${WITH_PIXELWISE:-0}" == 1 ]]; then
    evidence+=(--evidence "$px_cache")
    review_args+=(--pixelwise "$px_cache")
fi

nht_conda_activate nht-a100
python scripts/nht_planar_precompute.py --source "$scene" --output "$prior" --discover "${fit_args[@]}" "${reuse[@]}" "${evidence[@]}"
python scripts/inspect_nht_planes.py --run "$prior" --source "$scene" --output "$cache/projections" --views 6
python scripts/build_plane_review.py "${review_args[@]}"
