#!/usr/bin/env bash
# Build the pinned NHT stack and exercise its CUDA kernels on the selected A100.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --resume-extensions && "$1" != --gsplat-only ) ]]; then
    echo 'Usage: bash scripts/setup_a100.sh [--resume-extensions|--gsplat-only]' >&2
    exit 2
fi
if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-base}" == base ]]; then
    echo 'Activate a dedicated Python 3.11 conda environment (e.g. nht-a100) first.' >&2
    exit 1
fi
python - <<'PY'
import os
import sys
from pathlib import Path

if Path(sys.prefix).resolve() != Path(os.environ["CONDA_PREFIX"]).resolve() or sys.version_info[:2] != (3, 11):
    raise SystemExit("Use the Python 3.11 interpreter from the active conda environment.")
PY

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NHT_CUDA_VERSION="${NHT_CUDA_VERSION:-auto}"
if [[ "$NHT_CUDA_VERSION" == auto ]] && ! (source scripts/local_cuda128_env.sh) 2>/dev/null; then
    echo "No supported compiler found. Installing the CUDA 12.8.1 toolkit into $CONDA_PREFIX"
    "${CONDA_EXE:-conda}" install -y --prefix "$CONDA_PREFIX" -c nvidia/label/cuda-12.8.1 cuda=12.8.1
    export CUDA_HOME="$CONDA_PREFIX" NHT_CUDA_VERSION=12.8
fi
bash scripts/setup_local_cuda128.sh "$@"
python scripts/check_nht_cuda.py --output "$CONDA_PREFIX/nht_cuda_check.json"
echo "CUDA forward, backward and inference check completed. Report: $CONDA_PREFIX/nht_cuda_check.json"
