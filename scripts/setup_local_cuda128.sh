#!/usr/bin/env bash
# Install into an already activated, dedicated Anaconda Python 3.11 environment.
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NHT_ROOT"
rebuild_only=false
if [[ $# -gt 1 ]] || [[ $# -eq 1 && "$1" != --gsplat-only ]]; then
    echo 'Usage: bash scripts/setup_local_cuda128.sh [--gsplat-only]' >&2
    exit 2
fi
if [[ "${1:-}" == --gsplat-only ]]; then
    rebuild_only=true
fi

python - <<'PY'
import os
import sys
from pathlib import Path

prefix = os.environ.get("CONDA_PREFIX")
if not prefix or os.environ.get("CONDA_DEFAULT_ENV") == "base":
    raise SystemExit("First create and activate a dedicated conda environment: conda create -n nht python=3.11 pip; conda activate nht")
if Path(sys.prefix).resolve() != Path(prefix).resolve() or sys.version_info[:2] != (3, 11):
    raise SystemExit("The active Python must belong to the dedicated conda environment and be Python 3.11.")
print(f"Installing into {sys.prefix}", flush=True)
PY
source scripts/local_cuda128_env.sh
command -v gcc >/dev/null
command -v g++ >/dev/null
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
echo "Using existing toolkit: $CUDA_HOME"

# Keep the renderer at the superproject's recorded commit.
git submodule update --init --recursive
expected_gsplat="$(git ls-tree HEAD gsplat | awk '{print $3}')"
[[ "$(git -C gsplat rev-parse HEAD)" == "$expected_gsplat" ]] || {
    echo 'The gsplat checkout does not match the recorded submodule commit.' >&2
    exit 1
}

bash scripts/apply_local_patches.sh

if ! $rebuild_only; then
    python -m pip install 'setuptools==78.1.1' wheel ninja
    python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
fi
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Check nvidia-smi and the driver before compiling extensions.")
if torch.version.cuda != "12.8":
    raise SystemExit(f"Expected PyTorch CUDA 12.8, got {torch.version.cuda}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, SM {p.major}.{p.minor}")
PY
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
export TCNN_CUDA_ARCHITECTURES="$(python -c 'import torch; print(";".join(sorted({"%d%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
echo "Building for CUDA architectures: $TORCH_CUDA_ARCH_LIST; parallel jobs: $MAX_JOBS"

if ! $rebuild_only; then
    python -m pip install -r scripts/requirements-local.txt
    python -m pip install --no-build-isolation \
        'git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38' \
        'git+https://github.com/NVlabs/tiny-cuda-nn@3daa6e5b8b8e0fa17971a1a20acfbb3754494b38#subdirectory=bindings/torch'
fi
# Dependencies are installed explicitly above, including pinned tiny-cuda-nn.
# Check viewer imports before the expensive renderer build; nerfview imports
# splines even when the trainer's interactive viewer is disabled.
python -c 'import nerfview; import splines'
python -m pip install --no-build-isolation --no-deps -e ./gsplat
python -m pip check
python gsplat/examples/simple_trainer_nht.py default --help >/dev/null
python - <<'PY'
import torch
from gsplat.nht import DeferredShaderModule, nht_fused_supported
shader = DeferredShaderModule(feature_dim=48, enable_view_encoding=True).cuda()
ok, reason = nht_fused_supported(shader, for_training=True)
if not ok:
    raise SystemExit(reason)
print("NHT imports and CUDA neural decoder initialization passed.")
print("Next: python scripts/check_local_scene.py --source /data/colmap_scenes/orange4f")
PY
