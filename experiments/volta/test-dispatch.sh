#!/usr/bin/env bash
# Host-only validation with real ggml enums and the MMVQ limit from this checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
src=ggml/src/ggml-cuda
grep '^#define MMVQ_MAX_BATCH_SIZE ' "$src/mmvq.cuh" > "$tmp/limit.h"
cat > "$tmp/test.cpp" <<'CPP'
#include "ggml.h"
#include "limit.h"
#include "ampere-dispatch.cuh"
#include <cassert>
#include <initializer_list>
int main(){
#ifdef GGML_CUDA_AMPERE_MMVQ_LIMIT
    for(int arch : {700,750,800,860,870,890,900,1000}){
        for(int cols=0;cols<=12;cols++){
            for(ggml_type type: {GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K}){
                const bool active=(arch==800||arch==860) && cols>GGML_CUDA_AMPERE_MMVQ_LIMIT && cols<=8;
                assert(ggml_cuda_ampere_try_mmq(type,arch,cols)==active);
            }
            for(ggml_type type: {GGML_TYPE_F16,GGML_TYPE_IQ2_S,GGML_TYPE_Q4_0,GGML_TYPE_Q8_0}){
                assert(!ggml_cuda_ampere_try_mmq(type,arch,cols));
            }
        }
    }
#endif
}
CPP
run_test(){
    "${CXX:-c++}" -std=c++17 -Iggml/include -I"$src" "$@" "$tmp/test.cpp" -o "$tmp/check" && "$tmp/check"
}
run_test
for k in {1..8}; do run_test -DGGML_CUDA_AMPERE_MMVQ_LIMIT="$k"; done
for k in 0 9; do
    if run_test -DGGML_CUDA_AMPERE_MMVQ_LIMIT="$k" 2>"$tmp/fail"; then exit 1; fi
    grep -q 'invalid Ampere' "$tmp/fail"
done
echo 'PASS default, all 8 cutoffs across 7,488 cases and 2 negative builds'
