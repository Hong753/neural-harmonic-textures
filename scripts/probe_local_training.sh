#!/usr/bin/env bash
# Usage: bash scripts/probe_local_training.sh baseline|no-opacity-reg
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$NHT_ROOT"
source scripts/local_cuda128_env.sh
variant="${1:-}"
case "$variant" in
    baseline|no-opacity-reg) ;;
    *) echo 'Usage: bash scripts/probe_local_training.sh baseline|no-opacity-reg' >&2; exit 2 ;;
esac
reference="${REFERENCE_RUN:-/data/3dgs_outputs/orange4f/3dgs_finetuning/nht_fused48_4000000_factor2_train}"
steps="${STOP_STEP:-3000}"
train_views="${TRAIN_VIEWS:-0}"
if [[ ! "$train_views" =~ ^[0-9]+$ ]]; then
    echo 'TRAIN_VIEWS must be a nonnegative integer (0 keeps all training views).' >&2
    exit 2
fi
subset_suffix=""
if [[ "$train_views" != 0 ]]; then
    subset_suffix="_views${train_views}"
fi
result="${RESULT_DIR:-${reference}_probe_${variant}_${steps}${subset_suffix}}"
if [[ -e "$result" ]]; then
    echo "Output exists; choose a fresh RESULT_DIR: $result" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONUNBUFFERED=1
log_file="$(mktemp -t nht-probe.XXXXXXXX.log)"
set +e
python scripts/probe_local_training.py "$variant" \
    --reference-run "$reference" --result-dir "$result" \
    --stop-step "$steps" --eval-views "${EVAL_VIEWS:-16}" \
    --train-views "$train_views" 2>&1 | tee "$log_file"
status=${PIPESTATUS[0]}
set -e
if [[ -d "$result" ]]; then
    cp "$log_file" "$result/training.log"
    rm "$log_file"
    echo "Probe outputs: $result"
else
    echo "Probe did not create an output directory; log: $log_file" >&2
fi
exit "$status"
