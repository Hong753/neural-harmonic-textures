#!/usr/bin/env bash
# Install into an already activated, dedicated Anaconda Python 3.11 environment.
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NHT_ROOT"
mode="${1:-full}"
if [[ $# -gt 1 || ( "$mode" != full && "$mode" != --gsplat-only && "$mode" != --resume-extensions ) ]]; then
    echo 'Usage: bash scripts/setup_local_cuda128.sh [--gsplat-only|--resume-extensions]' >&2
    exit 2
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
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
command -v "$CC" >/dev/null
command -v "$CXX" >/dev/null
echo "Using existing CUDA $NHT_CUDA_VERSION toolkit: $CUDA_HOME"
echo "Host compilers: $CC ($("$CC" -dumpversion)), $CXX ($("$CXX" -dumpversion))"
if [[ -n "${CUDA_INC_PATH:-}" ]]; then
    echo "CUDA extension headers: $CUDA_INC_PATH"
fi

# Keep the renderer at the superproject's recorded commit.
git submodule update --init --recursive
expected_gsplat="$(git ls-tree HEAD gsplat | awk '{print $3}')"
[[ "$(git -C gsplat rev-parse HEAD)" == "$expected_gsplat" ]] || {
    echo 'The gsplat checkout does not match the recorded submodule commit.' >&2
    exit 1
}

bash scripts/apply_local_patches.sh

if [[ "$mode" == full ]]; then
    python -m pip install 'setuptools==78.1.1' wheel ninja
    cuda_tag="cu${NHT_CUDA_VERSION/./}"
    # A plain ==2.9.1 pin also matches a previously installed cu128 wheel.
    python -m pip install "torch==2.9.1+$cuda_tag" "torchvision==0.24.1+$cuda_tag" \
        --index-url "https://download.pytorch.org/whl/$cuda_tag"
fi
python - <<'PY'
import os
import torch

expected = os.environ["NHT_CUDA_VERSION"]
if torch.version.cuda != expected:
    raise SystemExit(
        f"The selected toolkit is CUDA {expected}, but torch {torch.__version__} uses "
        f"CUDA {torch.version.cuda}. Run the full setup without an extension-only flag "
        "to install matching PyTorch and torchvision wheels."
    )
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Check nvidia-smi and the driver before compiling extensions.")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, SM {p.major}.{p.minor}")
PY
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
export TCNN_CUDA_ARCHITECTURES="$(python -c 'import torch; print(";".join(sorted({"%d%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
echo "Building for CUDA architectures: $TORCH_CUDA_ARCH_LIST; parallel jobs: $MAX_JOBS"

if [[ "$mode" == full ]]; then
    python -m pip install -r scripts/requirements-local.txt
fi
# These wheels don't encode the PyTorch/CUDA build in their package version.
extension_args=(--no-build-isolation --no-cache-dir --force-reinstall --no-deps)
if [[ "$mode" != --gsplat-only ]]; then
    python -m pip install "${extension_args[@]}" \
        'git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38'
    tcnn_log="$(mktemp -t nht-tinycudann.XXXXXXXX.log)"
    echo "tinycudann build log: $tcnn_log"
    if python -m pip --log "$tcnn_log" install "${extension_args[@]}" \
        'git+https://github.com/NVlabs/tiny-cuda-nn@3daa6e5b8b8e0fa17971a1a20acfbb3754494b38#subdirectory=bindings/torch'; then
        rm -f "$tcnn_log"
    else
        echo "tinycudann failed. Compiler diagnostics from $tcnn_log:" >&2
        grep -im 10 -E 'FAILED: |fatal error|: error:| error #[0-9]+| error:|nvcc fatal|ptxas fatal|killed|no space left on device|cannot find -l' "$tcnn_log" >&2 || true
        exit 1
    fi
    if [[ -n "${CUDA_INC_PATH:-}" && ! -f "$CUDA_HOME/include/cuda_fp16.h" ]]; then
        # The pinned TCNN setup copies these CUDA headers from ../include
        # relative to nvcc. Supply the same RTC files for the split layout.
        python - <<'PY'
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil

include = Path(os.environ["CUDA_INC_PATH"])
rtc = distribution("tinycudann").locate_file("tinycudann/rtc/include")
for name in ("cuda_fp16.h", "vector_types.h"):
    if not (include / name).is_file():
        raise SystemExit(f"CUDA development header missing: {include / name}")
for pattern in ("cuda_fp16*", "vector*"):
    for header in include.glob(pattern):
        if header.is_file():
            shutil.copy2(header, rtc / header.name)
PY
    fi
fi
# Dependencies are installed explicitly above, including pinned tiny-cuda-nn.
# Check viewer imports before the expensive renderer build; nerfview imports
# splines even when the trainer's interactive viewer is disabled.
python -c 'import nerfview; import splines'
python -m pip install "${extension_args[@]}" -e ./gsplat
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
