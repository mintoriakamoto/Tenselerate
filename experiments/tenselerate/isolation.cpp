#include "swarm-llama-batch.hpp"
#include <cassert>
#include <thread>
#include <iostream>
using namespace tenselerate;
int main() {
    SwarmScheduler s(3,3,2);
    s.init_shared_prefix({11,12});
    for (auto id : {7,42,99}) s.register_agent(id);
    s.enqueue_agent(99,{77},1);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    s.enqueue_agent(7,{13,14},0);
    s.enqueue_agent(42,{15},0);
    auto b=s.dequeue_batch();
    assert(b && b->agent_ids==std::vector<uint32_t>({7,42}));
    SwarmLlamaBatch owner(*b);
    auto v=owner.view();
    assert(v.n_tokens==5);
    for(int i=0;i<5;++i) {
        assert(v.token[i]==11+i);
        assert(v.pos[i]==(i==4?2:i));
        assert(v.logits[i]==(i>=3));
        assert(v.n_seq_id[i]==(i<2?2:1));
        assert(v.seq_id[i][0]==(i==4?1:0));
        if(i<2) assert(v.seq_id[i][1]==1);
    }
    auto bad=*b;
    bad.token_offsets[1]=bad.token_offsets[0];
    try { SwarmLlamaBatch invalid(bad); assert(false); } catch(const std::invalid_argument&) {}
    float score;
    try { s.get_agent_output(99,score); assert(false); }
    catch(const std::runtime_error& e) { assert(std::string(e.what())=="Agent queue timeout"); }
    s.enqueue_agent(99,{88},0);
    assert(s.dequeue_batch()->agent_ids.front()==99);
    std::cout<<"queue expiry, retry, positions, ownership and logits passed\n";
}
