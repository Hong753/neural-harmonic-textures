#!/usr/bin/env bash
# Geometry-only WorldMirror 2.0 inference for the CUDA 12.6 A100 server.
set -euo pipefail
if (( $# > 1 )) || [[ ! ${1:-0} =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash scripts/setup_nht_worldmirror.sh [GPU_ID]' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="${1:-0}" PYTHONNOUSERSITE=1
unset PYTHONPATH
revision=df9988efb87bfc0f4947eb3889411cf957478b06
remote=https://github.com/Tencent-Hunyuan/HY-World-2.0.git
source_repo="$(realpath -m -- "${WM_REPO:-$HOME/HY-World-2.0}")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec 9<scripts/setup_nht_worldmirror.sh
flock -x 9
if [[ -z ${CONDA_EXE:-} && -x /opt/anaconda3/bin/conda ]]; then
    export CONDA_EXE=/opt/anaconda3/bin/conda
fi
source scripts/nht_conda.sh

# Read the pinned Git objects. Never switch, reset or edit an existing checkout.
if [[ ! -e "$source_repo" ]]; then
    git clone --no-checkout --filter=blob:none "$remote" "$source_repo"
    git -C "$source_repo" sparse-checkout set hyworld2/worldrecon/hyworldmirror
    git -C "$source_repo" checkout --detach "$revision"
elif [[ ! -e "$source_repo/.git" ]]; then
    echo "WM_REPO must be an HY-World-2.0 Git checkout or a new directory: $source_repo" >&2
    exit 1
fi
if ! git -C "$source_repo" cat-file -e "${revision}^{commit}" 2>/dev/null; then
    git -C "$source_repo" fetch --no-tags --depth=1 "$remote" "$revision"
fi
[[ "$(git -C "$source_repo" rev-parse --verify "${revision}^{commit}")" == "$revision" ]]
echo "WorldMirror source: $source_repo @ $revision"

if ! conda run -n nht-worldmirror python -V >/dev/null 2>&1; then
    conda create -n nht-worldmirror -y python=3.11 pip
fi
nht_conda_activate nht-worldmirror
python - <<'PY'
import os, sys
from pathlib import Path
if sys.version_info[:2] != (3, 11) or Path(sys.prefix).resolve() != Path(os.environ['CONDA_PREFIX']).resolve():
    raise SystemExit('Expected Python 3.11 in the nht-worldmirror Conda environment.')
PY
# Prebuilt wheel, no nvcc or changes to the installed toolkit.
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1+cu126'
python -m pip install 'numpy==1.26.4' 'scipy==1.14.1' 'Pillow>=10,<13' tqdm \
    'huggingface_hub==0.36.0' 'safetensors==0.6.2' 'omegaconf==2.3.0' 'einops==0.8.1' \
    'opencv-python-headless==4.10.0.84' 'PyYAML>=6' 'pybind11==2.13.6'
python -m pip check

# Stage a private model-only snapshot in this environment. The upstream
# checkout, nht-a100 and all existing result directories are untouched.
parent="$CONDA_PREFIX/share/nht"
mkdir -p "$parent"
stage="$(mktemp -d "$parent/.wm.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
git -C "$source_repo" archive "$revision" hyworld2/__init__.py hyworld2/worldrecon/__init__.py \
    hyworld2/worldrecon/hyworldmirror/{__init__.py,comm,models} | tar -x -C "$stage"
python - "$stage" "$revision" <<'PY'
from pathlib import Path
import sys

stage = Path(sys.argv[1])
models = stage / 'hyworld2/worldrecon/hyworldmirror/models'

# Geometry inference constructs WorldMirror(enable_gs=False). Delay the
# optional gsplat import until someone explicitly constructs that head.
model = models / 'models/worldmirror.py'
src = model.read_text()
imp = 'from .rasterization import GaussianSplatRenderer'
constructor = '            self.gs_renderer = GaussianSplatRenderer('
if src.count(imp) != 1 or src.count(constructor) != 1:
    raise RuntimeError('Unexpected WorldMirror renderer imports in the source snapshot')
model.write_text(src.replace(imp + '\n', '').replace(constructor, '            ' + imp + '\n' + constructor))

# Reuse the upstream [batch, heads, tokens, channels] PyTorch SDPA
# branch for all dtypes. PyTorch dispatches its own fused CUDA kernels.
attn = models / 'layers/attention.py'
src = attn.read_text()
start = src.index('try:\n    from flash_attn_interface import')
end = src.index('from ...comm.padding', start)
src = src[:start] + src[end:]
start = src.index('        if q.dtype==torch.bfloat16 or q.dtype==torch.float16:')
end = src.index('            x = F.scaled_dot_product_attention(q, k, v,', start)
attn.write_text(src[:start] + src[end+4:])
(stage / 'NHT_SOURCE.txt').write_text(
    'Tencent-Hunyuan/HY-World-2.0 ' + sys.argv[2] + '\n'
    'Local edits: lazy GaussianSplatRenderer import, torch SDPA for all dtypes.\n'
)
PY
PYTHONPATH="$stage" python - "$stage" <<'PY'
from pathlib import Path
import inspect, sys
import torch
from hyworld2.worldrecon.hyworldmirror.models.models.worldmirror import WorldMirror
from hyworld2.worldrecon.hyworldmirror.models.layers.attention import Attention

if not Path(inspect.getfile(WorldMirror)).resolve().is_relative_to(Path(sys.argv[1]).resolve()):
    raise SystemExit('An unrelated hyworld2 checkout shadowed the staged model.')
if torch.version.cuda != '12.6' or not torch.cuda.is_available():
    raise SystemExit('PyTorch cu126 needs an available GPU. Check the driver and GPU ID.')
with torch.inference_mode():
    layer = Attention(64, num_heads=2).to('cuda', dtype=torch.bfloat16).eval()
    x = torch.randn(1, 32, 64, device='cuda', dtype=torch.bfloat16)
    y = layer(x)
    if y.shape != x.shape or not torch.isfinite(y).all().item():
        raise SystemExit('WorldMirror BF16 attention check failed.')
print(f'WorldMirror imports and BF16 attention passed on {torch.cuda.get_device_name(0)} with torch {torch.__version__}')
PY

python - "$stage" <<'PY'
from pathlib import Path
import os, sys, sysconfig

stage = Path(sys.argv[1])
active = stage.parent / 'worldmirror'
if active.exists() and not active.is_symlink():
    raise SystemExit(f'Preserving existing path {active}. Expected a managed symlink.')
snapshot = stage.with_name('snapshot-' + stage.name[4:])
stage.rename(snapshot)
link = snapshot.with_name('.link-' + snapshot.name)
link.symlink_to(snapshot.name, target_is_directory=True)
os.replace(link, active)
pth = Path(sysconfig.get_path('purelib')) / 'nht_worldmirror.pth'
pth.write_text(str(active) + '\n')
print(f'Geometry runtime: {active}')
PY
python -c 'from hyworld2.worldrecon.hyworldmirror.models.models.worldmirror import WorldMirror'
python scripts/prepare_worldmirror.py --help >/dev/null
echo 'Ready. Activate with conda activate nht-worldmirror.'
