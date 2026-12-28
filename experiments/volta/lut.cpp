#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
constexpr unsigned n=1u<<18;
array<uint8_t,n> plain{};
array<uint8_t,n/4> compact{};
inline unsigned lookup(unsigned i){return (compact[i>>2]>>((i&3)*2))&3;}
int main(){
    mt19937 rng(42);
    vector<unsigned> keys(n);
    iota(keys.begin(),keys.end(),0);
    for(auto i:keys){plain[i]=rng()&3;compact[i>>2]|=plain[i]<<((i&3)*2);}
    for(auto i:keys)if(plain[i]!=lookup(i))return 1;
    cout<<"PASS "<<n<<" exact comparisons. Bytes "<<plain.size()<<" and "<<compact.size()<<"\n";
    uint64_t expected=accumulate(plain.begin(),plain.end(),uint64_t{});
    for(int mode=0;mode<2;mode++){
        if(mode)shuffle(keys.begin(),keys.end(),rng);
        vector<double> trials[2];
        for(int trial=-2;trial<15;trial++){
            for(int step=0;step<2;step++){
                int packed=step^(trial&1);
                uint64_t total=0;
                auto begin=chrono::steady_clock::now();
                for(int rep=0;rep<16;rep++){
                    if(packed)for(auto i:keys)total+=lookup(i);
                    else for(auto i:keys)total+=plain[i];
                }
                auto end=chrono::steady_clock::now();
                if(total!=16*expected)return 2;
                if(trial>=0)trials[packed].push_back(chrono::duration<double,nano>(end-begin).count()/(n*16));
            }
        }
        for(int k=0;k<2;k++){
            auto &v=trials[k];sort(v.begin(),v.end());
            cout<<(mode?"shuffled":"linear")<<" "<<(k?"packed":"byte")<<" ns/lookup median="<<v[7]<<" range="<<v.front()<<"-"<<v.back()<<"\n";
        }
    }
}
