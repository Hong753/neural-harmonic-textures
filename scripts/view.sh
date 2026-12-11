#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launch the interactive NHT viewer for a trained checkpoint.
#
# Usage:
#   ./scripts/view.sh --ckpt results/benchmark_nht/garden/ckpts/ckpt_29999_rank0.pt
#   ./scripts/view.sh --ckpt results/benchmark_nht/garden/ckpts/ckpt_29999_rank0.pt --port 8082
#   ./scripts/view.sh --latest-run /path/to/continuous --gpu 7 --port 8086
#
# The viewer renders with the fully-fused rasterize+MLP kernel by default, which
# supports RGB and alpha through a pinhole camera only. Pass --no_fused for
# depth, normals, non-pinhole cameras, antialiasing or radius clipping.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIEWER="$REPO_ROOT/gsplat/examples/simple_viewer_nht.py"

CKPT=""
LATEST_RUN=""
OUTPUT_DIR=""
PORT=8080
GPU=0
NO_FUSED=0
PUBLIC_HOST=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ckpt)       CKPT="$2";       shift 2 ;;
        --latest-run) LATEST_RUN="$2"; shift 2 ;;
        --output_dir) OUTPUT_DIR="$2";  shift 2 ;;
        --port)       PORT="$2";        shift 2 ;;
        --gpu)        GPU="$2";         shift 2 ;;
        --public-host) PUBLIC_HOST="$2"; shift 2 ;;
        --no_fused)   NO_FUSED=1;       shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -n "$LATEST_RUN" && -n "$CKPT" ]]; then
    echo "Choose either --ckpt or --latest-run." >&2
    exit 1
elif [[ -n "$LATEST_RUN" ]]; then
    CKPT="$(python "$SCRIPT_DIR/nht_checkpoints.py" "$LATEST_RUN")"
elif [[ -z "$CKPT" ]]; then
    echo "Specify --ckpt FILE or --latest-run RUN_DIR." >&2
    exit 1
fi

if [[ -f "$CKPT" ]]; then
    CKPT="$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")"
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$(dirname "$(dirname "$CKPT")")"
fi

if [[ -z "$PUBLIC_HOST" ]]; then
    read -r _ _ PUBLIC_HOST _ <<< "${SSH_CONNECTION:-}"
    if [[ -z "$PUBLIC_HOST" || "$PUBLIC_HOST" == *:* ]]; then
        PUBLIC_HOST="$(hostname -I | awk '{for (i=1; i<=NF; i++) if ($i ~ /^[0-9.]+$/) {print $i; exit}}')"
    fi
fi
export NHT_VIEWER_PUBLIC_HOST="${PUBLIC_HOST:-$(hostname)}"
bash "$SCRIPT_DIR/apply_local_patches.sh"

args=(
    "$VIEWER"
    --ckpt "$CKPT"
    --output_dir "$OUTPUT_DIR"
    --port "$PORT"
)
if [[ "$NO_FUSED" == "1" ]]; then
    args+=(--no_fused)
fi

echo "============================================"
echo "NHT Viewer"
echo "  Checkpoint: $CKPT"
echo "  Port:       $PORT"
echo "  Output:     $OUTPUT_DIR"
echo "  Kernel:     $([[ "$NO_FUSED" == "1" ]] && echo "two-stage (rasterize + tcnn)" || echo "fused (RGB/alpha, pinhole)")"
echo "============================================"

CUDA_VISIBLE_DEVICES="$GPU" python "${args[@]}"
