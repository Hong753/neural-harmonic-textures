#!/usr/bin/env bash
# Select the build toolkit. The local RTX 4080 workflow defaults to CUDA 12.8.

nht_select_cuda() {
    local requested="${NHT_CUDA_VERSION:-12.8}" candidate version_output release toolkit=""
    local target_layout="targets/$(uname -m)-linux"
    local candidates=()
    case "$requested" in
        12.6|12.8|auto) ;;
        *) echo "Unsupported NHT_CUDA_VERSION=$requested. Choose 12.6 or 12.8." >&2; return 1 ;;
    esac
    [[ -z "${CUDA_HOME:-}" ]] || candidates+=("$CUDA_HOME/bin/nvcc")
    if command -v nvcc >/dev/null 2>&1; then
        candidates+=("$(command -v nvcc)")
    fi
    [[ -z "${CONDA_PREFIX:-}" ]] || candidates+=("$CONDA_PREFIX/bin/nvcc")
    candidates+=(/usr/local/cuda/bin/nvcc /usr/local/cuda-12.6/bin/nvcc /usr/local/cuda-12.8/bin/nvcc)
    for candidate in "${candidates[@]}"; do
        [[ -x "$candidate" ]] || continue
        version_output="$("$candidate" --version 2>/dev/null)" || continue
        [[ "$version_output" =~ release[[:space:]]+(12\.(6|8)), ]] || continue
        release="${BASH_REMATCH[1]}"
        [[ "$requested" == auto || "$release" == "$requested" ]] || continue
        toolkit="$(cd "$(dirname "$candidate")/.." && pwd -P)"
        if [[ ! -f "$toolkit/include/cuda_runtime_api.h" && ! -f "$toolkit/$target_layout/include/cuda_runtime_api.h" ]]; then
            # A PATH entry can be a symlink to a compiler in another toolkit.
            toolkit="$(dirname "$(dirname "$(readlink -f "$candidate")")")"
        fi
        break
    done
    if [[ -z "$toolkit" ]]; then
        local expected="$requested"
        [[ "$expected" != auto ]] || expected="12.6 or 12.8"
        echo "CUDA $expected nvcc was not found. Set CUDA_HOME to the matching toolkit root." >&2
        return 1
    fi
    export CUDA_HOME="$toolkit" NHT_CUDA_VERSION="$release"
    export PATH="$CUDA_HOME/bin:$PATH"
    # NVIDIA's Linux conda packages put development headers and libraries
    # under targets/, while torch CUDAExtension also searches CUDA_HOME/include.
    local target="$CUDA_HOME/$target_layout"
    if [[ -f "$CUDA_HOME/include/cuda_runtime_api.h" ]]; then
        export CUDA_INC_PATH="$CUDA_HOME/include"
    elif [[ -f "$target/include/cuda_runtime_api.h" ]]; then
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

nht_select_cuda
