#!/usr/bin/env bash
# Source after selecting CUDA_HOME and before building C++ / CUDA extensions.

nht_select_host_compilers() {
    local flag_name flags cleaned cc cxx index build_dir version c_version cxx_version
    # Conda can inject a second -ccbin into nvcc, including after PyTorch's
    # explicit -ccbin. Drop that selector while preserving unrelated flags.
    for flag_name in NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS; do
        flags="${!flag_name-}"
        [[ "$flags" == *-ccbin* || "$flags" == *--compiler-bindir* ]] || continue
        cleaned="$(python - "$flags" <<'PY'
import shlex
import sys

tokens = iter(shlex.split(sys.argv[1]))
keep = []
for token in tokens:
    if token in ("-ccbin", "--compiler-bindir"):
        next(tokens, None)
    elif not token.startswith(("-ccbin=", "--compiler-bindir=")):
        keep.append(token)
print(shlex.join(keep))
PY
)" || return 1
        export "$flag_name=$cleaned"
    done

    local candidates=("${CC:-gcc}" "${CXX:-g++}" /usr/bin/gcc /usr/bin/g++ gcc g++)
    for version in 13 12 11 10 9; do candidates+=("gcc-$version" "g++-$version"); done
    local -A checked=()
    build_dir="$(mktemp -d -t nht-host-compiler.XXXXXXXX)" || return 1
    cat > "$build_dir/probe.cu" <<'CU'
#include <cuda_runtime.h>
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 9
#error "PyTorch requires GCC 9 or newer"
#endif
__global__ void probe() {}
CU
    for ((index = 0; index < ${#candidates[@]}; index += 2)); do
        cc="$(command -v "${candidates[index]}")" || continue
        cxx="$(command -v "${candidates[index + 1]}")" || continue
        [[ -z "${checked["$cc,$cxx"]:-}" ]] || continue
        checked["$cc,$cxx"]=1
        c_version="$("$cc" -dumpversion)" || continue
        cxx_version="$("$cxx" -dumpversion)" || continue
        [[ "${c_version%%.*}" == "${cxx_version%%.*}" ]] || continue
        if NVCC_CCBIN="$cc" "$CUDA_HOME/bin/nvcc" -ccbin "$cc" -std=c++17 \
            -c "$build_dir/probe.cu" -o "$build_dir/probe.o" > "$build_dir/compile.log" 2>&1; then
            export CC="$cc" CXX="$cxx" CUDAHOSTCXX="$cxx" NVCC_CCBIN="$cc"
            rm -r "$build_dir"
            return 0
        fi
        echo "CUDA $NHT_CUDA_VERSION host compile failed with $cc ($c_version):" >&2
        head -n 8 "$build_dir/compile.log" >&2
    done
    rm -r "$build_dir"
    echo "Set CC and CXX to a working GCC/G++ pair and retry setup." >&2
    echo "For an x86_64 Conda environment: conda install -c conda-forge 'gcc_linux-64=12' 'gxx_linux-64=12' and reactivate the environment." >&2
    return 1
}

nht_select_host_compilers
