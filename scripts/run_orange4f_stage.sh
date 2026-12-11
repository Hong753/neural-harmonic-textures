#!/usr/bin/env bash
# Run a single stage of the combined SAM 3, PixelwisePlanarity and MoGe-3 experiment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
usage='Usage: bash scripts/run_orange4f_stage.sh masks|geometry|train [GPU_ID]'
if (( $# < 1 || $# > 2 )); then echo "$usage" >&2; exit 2; fi
stage="$1"
gpu="${2:-0}"
case "$stage" in masks|geometry|train) ;; *) echo "$usage" >&2; exit 2 ;; esac

if [[ -z "${SOURCE:-}" ]]; then
    SOURCE=/data/colmap_scenes/orange4f
    if [[ ! -d "$SOURCE/images" ]]; then SOURCE=/data/gh_workspace/data/orange_4F_first_gs_input; fi
fi
export SOURCE
export OUTPUT_ROOT="${OUTPUT_ROOT:-/data/3dgs_outputs/orange4f/3dgs_finetuning/a100_nht_native120k}"
if [[ "$stage" != train ]]; then
    exec bash scripts/prepare_office_planes.sh "$gpu" "$stage"
fi

cache="${PLANE_CACHE:-$OUTPUT_ROOT/priors/${PLANE_PROMPT_SET:-planargs}_${VIEWS:-96}}"
export PLANE_PRIOR_DIR="$cache/prior"
python - "$PLANE_PRIOR_DIR" <<'PY'
import json
import sys
from pathlib import Path

prior = Path(sys.argv[1])
if not (prior / "prior_manifest.json").is_file():
    raise SystemExit(f"Run the geometry stage first. Missing prepared prior in {prior}")
summary = json.loads((prior / "planar_summary.json").read_text())
backends = {item["backend"] for item in summary["evidence_provenance"]}
missing = {"sam3", "pixelwise-planarity", "moge3"} - backends
if missing:
    raise SystemExit(f"{prior} lacks {sorted(missing)}. Choose a fresh PLANE_CACHE and run masks and geometry.")
PY
exec bash scripts/train_a100_orange4f.sh planar-moge "$gpu"
