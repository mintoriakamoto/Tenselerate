#!/usr/bin/env bash
# Use a pair from build-pair.sh. One visible GPU only. No changes to device settings.
set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: bash run-pair.sh build-directory model.gguf" >&2; exit 2; }
script=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
model=$(realpath "$2")
: "${GPU_INDEX:=0}" "${DEPTH:=4096}" "${REPS:=7}" "${THREADS:=8}" "${KV:=f16}"
[[ $GPU_INDEX =~ ^[0-9]+$ && $DEPTH =~ ^[1-9][0-9]*$ && $REPS =~ ^[1-9][0-9]*$ && $THREADS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $KV == f16 || $KV == q8_0 ]] || exit 2
[[ -f $model && -r $model ]] || exit 2
gpu=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader)
[[ $gpu == GPU-* && $gpu != *$'\n'* ]] || exit 2
export CUDA_VISIBLE_DEVICES="$gpu"
sm=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
[[ $sm == 80 || $sm == 86 ]] || exit 2
dir=$(mktemp -d "$PWD/results-$KV-XXXXXX")
echo "Output directory: $dir"
for mode in stock candidate; do
    cache=$root/$mode/CMakeCache.txt
    grep -Eq "^CMAKE_CUDA_ARCHITECTURES:[^=]+=$sm-real$" "$cache"
    if [[ $mode == stock ]]; then
        grep -Eq '^GGML_CUDA_AMPERE_MMVQ_LIMIT:[^=]+=$' "$cache"
    else
        grep -Eq '^GGML_CUDA_AMPERE_MMVQ_LIMIT:[^=]+=[1-7]$' "$cache"
    fi
    grep -E '^(CMAKE_CUDA_ARCHITECTURES|GGML_CUDA_AMPERE_MMVQ_LIMIT|GGML_CUDA_FORCE_MMQ|GGML_CUDA_FORCE_CUBLAS):' "$cache" > "$dir/$mode.flags"
    "$root/$mode/bin/test-backend-ops" -b CUDA0 -o MUL_MAT > "$dir/$mode.test" 2>&1
    grep -Eq 'MUL_MAT\(.*[qQ][2-6]_[kK].*OK' "$dir/$mode.test" || { echo 'No passing K-quant matmul observed' >&2; exit 1; }
done
sha256sum "$model" "$root"/{stock,candidate}/bin/llama-bench > "$dir/hashes.txt"
df -h "$dir" "$model" > "$dir/storage.txt"
nvidia-smi -i "$gpu" --query-gpu=name,compute_cap,driver_version,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max --format=csv > "$dir/device.csv"
for run in A1 B1 B2 A2; do
    mode=stock
    if [[ $run == B* ]]; then mode=candidate; fi
    echo "$run ($mode)"
    nvidia-smi -i "$gpu" --query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,memory.used,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -l 1 > "$dir/$run.gpu.csv" &
    monitor=$!
    stop_monitor(){ kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
    trap stop_monitor EXIT
    "$root/$mode/bin/llama-bench" -v -m "$model" -dev CUDA0 -ngl 999 -fa on -ctk "$KV" -ctv "$KV" \
        -t "$THREADS" -b 512 -ub 512 -p 1,2,4,6,8,512 -n 128 -d "0,$DEPTH" -r "$REPS" -o json \
        > "$dir/$run.json" 2> "$dir/$run.stderr"
    stop_monitor
    trap - EXIT
    [[ $(wc -l < "$dir/$run.gpu.csv") -gt 1 ]] || { echo 'No device telemetry' >&2; exit 1; }
    python3 -c 'import sys; sys.path.insert(0,sys.argv[1]); from compare import parse, Path; parse(Path(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))' "$script" "$dir" "$run" "$KV" "$DEPTH" "$REPS"
done
python3 "$script/compare.py" "$dir" "$KV" "$DEPTH" "$REPS" | tee "$dir/report.csv"
