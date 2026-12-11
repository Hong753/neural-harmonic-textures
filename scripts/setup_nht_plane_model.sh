#!/usr/bin/env bash
# Install one optional image-prior model in its own Anaconda environment.
set -euo pipefail

case "${1:-}" in
    moge3)
        env_name=nht-moge3
        source_url='moge @ git+https://github.com/microsoft/MoGe.git@085eb036a49278290eb3d00e8d0d7b53b0fce8dc'
        ;;
    pixelwise)
        env_name=nht-pixelwise
        source_url='pxwplanar @ git+https://github.com/alpayozkan/PixelwisePlanarity.git@6bdd3a5d334bd716faae515a48e4408336d29b47'
        ;;
    *) echo "Usage: bash scripts/setup_nht_plane_model.sh moge3|pixelwise" >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || { echo 'Specify one model per setup invocation.' >&2; exit 2; }

conda_exe="${CONDA_EXE:-conda}"
source "$("$conda_exe" info --base)/etc/profile.d/conda.sh"
if ! conda run -n "$env_name" python -V >/dev/null 2>&1; then
    conda create -y -n "$env_name" --override-channels -c conda-forge python=3.11 pip
fi
conda activate "$env_name"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python - <<'PY'
import os
import sys
from pathlib import Path

if sys.version_info[:2] != (3, 11) or Path(sys.prefix).resolve() != Path(os.environ["CONDA_PREFIX"]).resolve():
    raise SystemExit("Expected the dedicated Python 3.11 Conda environment")
PY
echo "Installing $1 into $CONDA_PREFIX"
constraints="$(mktemp)"
trap 'rm -f "$constraints"' EXIT
printf '%s\n' 'torch==2.9.1+cu126' 'torchvision==0.24.1+cu126' > "$constraints"
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    -c "$constraints" torch torchvision
python - <<'PY'
import torch

if torch.version.cuda != "12.6" or not torch.cuda.is_available():
    raise SystemExit("The cu126 PyTorch runtime could not initialize CUDA; check the selected GPU and driver.")
print(f"GPU: {torch.cuda.get_device_name()} | torch: {torch.__version__}", flush=True)
PY
# MoGe pins the all-Triton revision of FlexGEMM; its CUDA extension is optional.
env -u FLEX_GEMM_BUILD_CUDA -u BUILD_CUDA python -m pip install -c "$constraints" "$source_url"
if [[ "$1" == pixelwise ]]; then
    # Upstream pins its four-head MoGe dependency only to a branch name.
    python -m pip install --no-deps --force-reinstall \
        'moge @ git+https://github.com/Ahmetcanyvz/MoGe.git@8147f21883be489543e47e7a4d6134833ef992c7'
fi
python -m pip check
python - "$1" <<'PY'
import sys
import torch

if sys.argv[1] == "moge3":
    from moge.model.v3 import MoGeModel
    from flex_gemm.ops import submanifold_conv3d

    coords = torch.cartesian_prod(*(torch.arange(4, device="cuda", dtype=torch.int32) for _ in range(3)))
    coords = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)
    channels = 32
    feats = torch.ones((len(coords), channels), device="cuda", dtype=torch.float16)
    weight = torch.zeros((channels, 3, 3, 3, channels), device="cuda", dtype=torch.float16)
    weight[:, 1, 1, 1, :] = torch.eye(channels, device="cuda")
    for algorithm in ("implicit_gemm", "masked_implicit_gemm"):
        result, _ = submanifold_conv3d(feats, coords, torch.Size([1, 4, 4, 4, channels]),
                                       weight, algorithm=algorithm)
        torch.testing.assert_close(result, feats)
else:
    import numpy as np
    from pxwplanar.inference.planarity.moge_inference import MoGePlanarityInference
    from pxwplanar.shared.segmentation import compute_planar_segments

    depth = np.ones((32, 32), np.float32)
    normal = np.zeros((32, 32, 3), np.float32)
    normal[..., 2] = 1
    labels, count = compute_planar_segments(depth.astype(np.int16), normal, depth, np.deg2rad(5.), .025)
    if labels.shape != depth.shape or count != 1 or labels[16, 16] == 0:
        raise RuntimeError("PixelwisePlanarity GPU region growing failed its plane check")
print("Model import and GPU operator smoke check passed. Pretrained weights load on first export.")
PY
echo "Ready for prior export: conda activate $env_name"
