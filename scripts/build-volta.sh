#!/usr/bin/env bash
# Build from a dedicated Volta toolchain. No system-wide installation changes.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${CUDA_ROOT:?Set CUDA_ROOT to your CUDA Toolkit 12.9 installation}"
nvcc="$CUDA_ROOT/bin/nvcc"
[[ -x "$nvcc" ]] || { echo "Missing nvcc under CUDA_ROOT" >&2; exit 2; }
version=$("$nvcc" --version)
grep -Eq 'release 12\.9([, ]|$)' <<<"$version" || { echo 'This profile requires CUDA Toolkit 12.9.x' >&2; exit 2; }
targets=$("$nvcc" --list-gpu-code)
grep -Eq '^[[:space:]]*sm_70[[:space:]]*$' <<<"$targets" || { echo 'Missing sm_70 code generation' >&2; exit 2; }
if [[ ${PROFILE_VOLTA:-0} == 1 ]]; then
    profiler=$("${NCU:-ncu}" --version)
    grep -Eq '(^|[^0-9])2025\.2\.1([^0-9]|$)' <<<"$profiler" || { echo 'Use Nsight Compute 2025.2 Update 1 for this profiling profile' >&2; exit 2; }
fi
case "${1:-}" in
    --check) echo 'Volta toolchain preflight OK'; exit 0 ;;
    '') ;;
    *) echo 'Usage: bash scripts/build-volta.sh [--check]' >&2; exit 2 ;;
esac
build="${VOLTA_BUILD:-$root/build-volta}"
cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_ARCHITECTURES=70-real -DGGML_CUDA_REQUIRE_ARCHS=70
cmake --build "$build" --config Release --target llama-cli llama-bench
