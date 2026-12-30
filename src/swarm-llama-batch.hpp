#pragma once
#include "swarm-scheduler.hpp"
#include "llama.h"
#include <stdexcept>

namespace tenselerate {
// For one full prompt pass in a fresh context with unified KV and sufficient
// sequence capacity. Do not reuse these local sequence IDs across live batches.
// The owner must outlive llama_decode. Output rows follow agent_ids order.
class SwarmLlamaBatch {
    std::vector<llama_token> tokens;
    std::vector<llama_pos> positions;
    std::vector<llama_seq_id> slots;
    std::vector<int32_t> counts;
    std::vector<llama_seq_id*> ids;
    std::vector<int8_t> outputs;
public:
    SwarmLlamaBatch(const SwarmLlamaBatch&) = delete;
    SwarmLlamaBatch& operator=(const SwarmLlamaBatch&) = delete;
    explicit SwarmLlamaBatch(const InferenceBatch& b) {
        const size_t n = b.agent_ids.size();
        if (!n || n > INT32_MAX || b.token_offsets.size()!=n ||
            b.total_tokens > INT32_MAX || b.composite_tokens.size()!=b.total_tokens)
            throw std::invalid_argument("Invalid batch shape");
        const auto prefix = b.token_offsets.front();
        for(size_t i=0;i<n;++i) {
            const auto end = i+1<n ? b.token_offsets[i+1] : b.total_tokens;
            if (b.token_offsets[i]>=end || end>b.total_tokens)
                throw std::invalid_argument("Invalid suffix offsets");
        }
        tokens=b.composite_tokens;
        positions.resize(tokens.size());
        counts.resize(tokens.size(),1);
        ids.resize(tokens.size());
        outputs.resize(tokens.size(),0);
        slots.resize(n);
        for(size_t i=0;i<n;++i) slots[i]=static_cast<llama_seq_id>(i);
        for(uint32_t j=0;j<prefix;++j) {
            positions[j]=j;
            counts[j]=static_cast<int32_t>(n);
            ids[j]=slots.data();
        }
        for(size_t i=0;i<n;++i) {
            const auto start=b.token_offsets[i];
            const auto end=i+1<n ? b.token_offsets[i+1] : b.total_tokens;
            for(auto j=start;j<end;++j) {
                positions[j]=prefix+(j-start);
                ids[j]=&slots[i];
            }
            outputs[end-1]=1;
        }
    }
    llama_batch view() & {
        return {static_cast<int32_t>(tokens.size()), tokens.data(), nullptr,
                positions.data(),counts.data(),ids.data(),outputs.data()};
    }
};
}
