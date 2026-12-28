#!/usr/bin/env bash
# Generate two separate native builds, one stock and one experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${GPU_INDEX:=0}" "${LIMIT:=4}" "${JOBS:=4}"
[[ $GPU_INDEX =~ ^[0-9]+$ && $LIMIT =~ ^[1-7]$ && $JOBS =~ ^[1-9][0-9]*$ ]] || exit 2
sm=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
case "$sm" in 80|86) ;; *) echo "Detected sm_$sm. Experiment limited to 80/86." >&2; exit 2;; esac
compiler=$(command -v nvcc)
"$compiler" --list-gpu-code | grep -x "sm_$sm"
out=$(mktemp -d "$PWD/bench-sm$sm-XXXXXX")
echo "Build directory: $out"
for mode in stock candidate; do
    cap=
    if [[ $mode == candidate ]]; then cap=$LIMIT; fi
    cmake -S . -B "$out/$mode" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$compiler" -DCMAKE_CUDA_ARCHITECTURES="$sm-real" \
        -DGGML_CUDA=ON -DGGML_CUDA_REQUIRE_ARCHS="$sm" -DGGML_CUDA_AMPERE_MMVQ_LIMIT="$cap" \
        -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_NATIVE=ON \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$out/$mode" --config Release -j "$JOBS" --target llama-bench test-backend-ops
done
printf 'Stock and candidate ready under %s\n' "$out"
