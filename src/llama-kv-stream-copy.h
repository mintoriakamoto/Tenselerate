#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

// Called only after the scheduler has synchronized. Compare the live bytes,
// including unused rows, on every drain. A raw GGML write can bypass metadata.
static inline size_t llama_kv_stream_copy(const ggml_tensor * src, ggml_tensor * dst) {
    constexpr size_t page = 4096;
    const size_t bytes = ggml_nbytes(src);
    const uintptr_t s = reinterpret_cast<uintptr_t>(src->data);
    const uintptr_t d = reinterpret_cast<uintptr_t>(dst->data);

    // Only direct CPU allocations have the required host write semantics.
    if (bytes < page || !s || !d || (s < d ? d - s : s - d) < bytes ||
            !src->buffer || !dst->buffer ||
            ggml_backend_buffer_get_type(src->buffer) != ggml_backend_cpu_buffer_type() ||
            ggml_backend_buffer_get_type(dst->buffer) != ggml_backend_cpu_buffer_type() ||
            src->type != dst->type || !ggml_are_same_shape(src, dst) ||
            !ggml_are_same_stride(src, dst) || !ggml_is_contiguous(src)) {
        ggml_backend_tensor_copy(src, dst);
        return src == dst ? 0 : bytes;
    }

    const auto * from = static_cast<const char *>(src->data);
    auto * to = static_cast<char *>(dst->data);
    size_t written = 0;
    size_t dirty = 0;
    for (size_t pos = 0; pos < bytes; ) {
        size_t n = std::min(page, bytes - pos);
        if (std::memcmp(from + pos, to + pos, n) == 0) {
            dirty = 0;
        } else {
            // Switch back to a bulk transfer for dense replacements.
            if (++dirty == 4) {
                n = bytes - pos;
            }
            std::memcpy(to + pos, from + pos, n);
            written += n;
        }
        pos += n;
    }
    return written;
}
