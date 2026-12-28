#pragma once
#include <cstdint>

// Include after mmvq.cuh. Disabled unless selected at configure time.
#ifdef GGML_CUDA_AMPERE_MMVQ_LIMIT
static_assert(GGML_CUDA_AMPERE_MMVQ_LIMIT >= 1 && GGML_CUDA_AMPERE_MMVQ_LIMIT <= MMVQ_MAX_BATCH_SIZE,
              "invalid Ampere MMVQ experiment cutoff");

static constexpr bool ggml_cuda_ampere_try_mmq(ggml_type type, int cc, int64_t columns) {
    return (cc == 800 || cc == 860) &&
           columns > GGML_CUDA_AMPERE_MMVQ_LIMIT && columns <= MMVQ_MAX_BATCH_SIZE &&
           (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K ||
            type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K);
}
#endif
