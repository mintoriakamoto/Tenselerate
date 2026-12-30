#include "swarm-scheduler.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace tenselerate;
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::runtime_error("unexpected success");
}
int main(){
    SwarmScheduler s(8,8,4000);
    s.init_shared_prefix(std::vector<int32_t>(4000,1));
    for(int i=0;i<8;i++){
        s.register_agent(i,i);
        s.enqueue_agent(i,std::vector<int32_t>(256,i));
    }
    auto b=s.dequeue_batch();
    if(!b){ std::cerr<<"FAIL: 8 pending agents, no batch\n"; return 1; }
    assert(b->total_tokens==6048 && b->agent_ids.size()==8);
    assert(b->agent_ids.front()==7 && b->token_offsets.back()==5792);
    rejects([&]{s.enqueue_agent(0,{1});});
    std::vector<std::vector<float>> logits(8,{0,1});
    logits.back().clear();
    rejects([&]{s.complete_batch(*b,logits);});
    assert(s.scheduler_stats().total_inferred==0);
    logits.back()={0,1};
    auto bad=*b;
    bad.agent_ids[0]=22;
    rejects([&]{s.complete_batch(bad,logits);});
    s.complete_batch(*b,logits);
    assert(std::isfinite(s.scheduler_stats().throughput_agents_per_sec));
    rejects([&]{s.complete_batch(*b,logits);});
    rejects([&]{s.enqueue_agent(0,{1});});
    float score;
    assert(s.get_agent_output(0,score)==std::vector<int32_t>{1});
    rejects([&]{s.enqueue_agent(0,std::vector<int32_t>(2049));});
    s.enqueue_agent(0,{2});
    rejects([&]{s.enqueue_agent(0,{3});});
    auto next=s.dequeue_batch();
    assert(next && next->batch_id>b->batch_id);
    rejects([&]{s.complete_batch(*b,logits);});
    s.complete_batch(*next,{{1,0}});
    assert(s.scheduler_stats().total_inferred==9);
    rejects([]{SwarmScheduler bad(0,1,1);});
    SwarmScheduler split(3,3,2,3);
    rejects([&]{split.init_shared_prefix({1,2,3});});
    split.init_shared_prefix({1,2});
    for(unsigned i=0;i<3;++i) {
        split.register_agent(i);
        split.enqueue_agent(i,{1,2});
    }
    auto a=split.dequeue_batch(), c=split.dequeue_batch(), d=split.dequeue_batch();
    assert(a && c && d && !split.dequeue_batch());
    assert(a->agent_ids.front()==0 && c->agent_ids.front()==1 && d->agent_ids.front()==2);
    split.complete_batch(*d,{{1}});
    split.complete_batch(*a,{{1}});
    split.complete_batch(*c,{{1}});
    assert(split.scheduler_stats().agents_active==0);
    std::cout<<"scheduler checks passed\n";
}
