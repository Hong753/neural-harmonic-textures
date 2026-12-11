#!/usr/bin/env bash
# Run a single stage of the combined SAM 3, PixelwisePlanarity and MoGe-3 experiment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
usage='Usage: bash scripts/run_planar_nht_stage.sh orange4f|orange_office masks|geometry|train [GPU_ID]'
if (( $# < 2 || $# > 3 )); then echo "$usage" >&2; exit 2; fi
scene="$1"
stage="$2"
case "$stage" in masks|geometry|train) ;; *) echo "$usage" >&2; exit 2 ;; esac
case "$scene" in
    orange4f)
        gpu="${3:-0}"
        if [[ -z "${SOURCE:-}" ]]; then
            SOURCE=/data/colmap_scenes/orange4f
            if [[ ! -d "$SOURCE/images" ]]; then SOURCE=/data/gh_workspace/data/orange_4F_first_gs_input; fi
        fi
        ;;
    orange_office)
        gpu="${3:-1}"
        SOURCE=/data/colmap_scenes/orange_office
        ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
export SOURCE
# This is the full-scene recipe. Earlier interactive exports often leave
# subset sizes, early stops, and individual model directories in the environment.
export OUTPUT_ROOT="/data/3dgs_outputs/$scene/3dgs_finetuning/a100_nht_native120k"
export VIEWS=0 PLANE_PROMPT_SET=planargs STOP_STEP=120000
export PLANE_CACHE="$OUTPUT_ROOT/priors/planargs_all"
export PIXELWISE_CACHE="$PLANE_CACHE/pixelwise" MOGE_CACHE="$PLANE_CACHE/moge3"
export PLANE_PRIOR_DIR="$PLANE_CACHE/prior" RESULT_DIR="$OUTPUT_ROOT/planar-moge_all"
export DATA_CACHE="$OUTPUT_ROOT/inputs/factor1" NHT_LOG_ROOT="$OUTPUT_ROOT"
unset PLANE_EVIDENCE_DIRS DISCOVER_PLANES
echo "$scene | GPU $gpu | source: $SOURCE | all training views | priors: $PLANE_CACHE | training: $RESULT_DIR"
if [[ "$stage" != train ]]; then
    exec bash scripts/prepare_office_planes.sh "$gpu" "$stage"
fi

python - "$PLANE_PRIOR_DIR" <<'PY'
import json
import sys
from pathlib import Path

prior = Path(sys.argv[1])
if not (prior / "prior_manifest.json").is_file():
    raise SystemExit(f"Run the geometry stage first. Missing prepared prior in {prior}")
summary = json.loads((prior / "planar_summary.json").read_text())
if not summary.get("all_evidence_views"):
    raise SystemExit(f"Run the full geometry stage first. {prior} does not record an all-view fit.")
backends = {item["backend"] for item in summary["evidence_provenance"]}
missing = {"sam3", "pixelwise-planarity", "moge3"} - backends
if missing:
    raise SystemExit(f"{prior} lacks {sorted(missing)}. Expected both mask sources and MoGe-3.")
PY
exec bash scripts/train_a100_orange4f.sh planar-moge "$gpu"
