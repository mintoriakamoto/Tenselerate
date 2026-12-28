#!/usr/bin/env bash
# Usage: bash run-gpu.sh /path/to/baseline/llama-bench /path/to/candidate/llama-bench model.gguf
set -euo pipefail
[[ $# == 3 && -x $1 && -x $2 && -r $3 ]] || { echo 'Need two llama-bench builds and one GGUF model' >&2; exit 2; }
dir=$(mktemp -d "$PWD/runtime-XXXXXX")
echo "Results in $dir"
exec > >(tee "$dir/environment.log") 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,pstate,memory.total --format=csv
nvcc --version
cat >"$dir/arch.cu" <<'CU'
#include <cuda_runtime.h>
#include <cstdio>
int main(){cudaDeviceProp d{};if(cudaGetDeviceProperties(&d,0)!=cudaSuccess)return 1;printf("%d%d",d.major,d.minor);}
CU
nvcc "$dir/arch.cu" -o "$dir/arch"
sm=$("$dir/arch")
[[ $sm =~ ^[0-9]+$ && $sm -ge 70 ]]
nvcc --list-gpu-code | grep -x "sm_$sm"
nvcc -O3 -std=c++17 -arch="sm_$sm" "$(dirname "$0")/probes.cu" -o "$dir/probes"
"$dir/probes"
sha256sum "$1" "$2" "$3"
for run in A1 B1 B2 A2; do
  exe=$1
  if [[ $run == B* ]]; then exe=$2; fi
  "$exe" -m "$3" -ngl 99 -p 512 -n 128 -r 7 -o json >"$dir/$run.json" 2>"$dir/$run.stderr"
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d and all(v["avg_ts"]>0 for v in d)' "$dir/$run.json"
done
if [[ ${PROFILE_MMVQ:-0} == 1 ]]; then
    for i in 1 2; do
        "${NCU:-ncu}" --kernel-name 'regex:.*(mul_mat_vec_q|mmvq).*' --launch-count 3 --section LaunchStats --csv --log-file "$dir/mmvq-$i.csv" "${!i}" -m "$3" -ngl 99 -p 0 -n 32 -r 1
        grep -Eiq '(mul_mat_vec_q|mmvq)' "$dir/mmvq-$i.csv" || { echo "MMVQ dispatch not proven"; exit 3; }
    done
fi
