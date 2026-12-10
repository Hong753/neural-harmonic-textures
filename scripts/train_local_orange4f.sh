#!/usr/bin/env bash
# Upstream NHT training with a conservative population cap for a 16 GB GPU.
# Usage: bash scripts/train_local_orange4f.sh smoke|train
# Optional: GPU=0 PORT=8080 SOURCE=/path RESULT_DIR=/fresh/path CAP_MAX=1000000
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NHT_ROOT"
source scripts/local_cuda128_env.sh

mode="${1:-smoke}"
source_scene="${SOURCE:-/data/colmap_scenes/orange4f}"
cap="${CAP_MAX:-1000000}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1
case "$mode" in
    smoke) steps=700; color_refine=0; checkpoints=(700); viewer=(--disable_viewer) ;;
    train) steps=30000; color_refine=3000; checkpoints=(7000 15000 30000); viewer=(--port "${PORT:-8080}") ;;
    *) echo 'Usage: bash scripts/train_local_orange4f.sh smoke|train' >&2; exit 2 ;;
esac
result="${RESULT_DIR:-/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_${cap}_${mode}}"
if [[ -e "$result" ]]; then
    echo "Output already exists: $result" >&2
    echo 'Choose a fresh RESULT_DIR. Upstream --ckpt is evaluation-only, not training resume.' >&2
    exit 1
fi
python scripts/check_local_scene.py --source "$source_scene" --cap-max "$cap"
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.version.cuda != "12.8":
    raise SystemExit("Activate the nht conda environment configured by setup_local_cuda128.sh.")
free, total = torch.cuda.mem_get_info()
print(f"Visible GPU 0: {torch.cuda.get_device_name(0)}; {free/2**30:.1f}/{total/2**30:.1f} GiB free")
PY
mkdir -p "$result"
git rev-parse HEAD > "$result/source_commit.txt"
git submodule status --recursive > "$result/submodule_commits.txt"
python -m pip freeze > "$result/packages.txt"
args=(gsplat/examples/simple_trainer_nht.py default
    --data_dir "$source_scene" --data_factor 1 --test_every 8
    --result_dir "$result" --max_steps "$steps"
    --strategy.cap-max "$cap" --deferred_opt_feature_dim 48
    --color_refine_steps "$color_refine"
    --save_steps "${checkpoints[@]}" --eval_steps "${checkpoints[@]}"
    --num_workers 2 --disable_video --no-load_exposure "${viewer[@]}")
printf '%q ' python "${args[@]}" > "$result/command.sh"
printf '\n' >> "$result/command.sh"
python "${args[@]}" 2>&1 | tee "$result/training.log"
