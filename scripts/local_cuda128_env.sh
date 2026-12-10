#!/usr/bin/env bash
# Source this file in the dedicated conda environment before local NHT work.

nht_select_cuda128() {
    local candidate nvcc_path="" toolkit=""
    local candidates=("${CUDA_HOME:-}/bin/nvcc")
    if command -v nvcc >/dev/null 2>&1; then
        candidates+=("$(command -v nvcc)")
    fi
    candidates+=(/usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc)
    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate" ]] && "$candidate" --version | grep -q 'release 12\.8,'; then
            nvcc_path="$(readlink -f "$candidate")"
            toolkit="$(dirname "$(dirname "$nvcc_path")")"
            break
        fi
    done
    if [[ -z "$toolkit" ]]; then
        echo 'CUDA 12.8 nvcc was not found. Set CUDA_HOME to your existing CUDA 12.8 toolkit.' >&2
        return 1
    fi
    export CUDA_HOME="$toolkit"
    export PATH="$CUDA_HOME/bin:$PATH"
    # NVIDIA's Linux conda packages put development headers and libraries
    # under targets/, while torch CUDAExtension also searches CUDA_HOME/include.
    local target="$CUDA_HOME/targets/$(uname -m)-linux"
    if [[ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" && -f "$target/include/cuda_runtime_api.h" ]]; then
        export CUDA_INC_PATH="$target/include"
        if [[ -d "$target/include/cccl" && ! -f "$target/include/nv/target" ]]; then
            export CPATH="$target/include/cccl${CPATH:+:$CPATH}"
        fi
        # The driver stub is for the linker only. Runtime loads the real driver.
        export LIBRARY_PATH="$target/lib:$target/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    fi
    export MAX_JOBS="${MAX_JOBS:-2}"
    export BUILD_EXPERIMENTAL=0
}

nht_select_cuda128
