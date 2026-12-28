// Single-device latency baselines. Compile for the actual device with nvcc -O3 -std=c++17.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace nvcuda;
#define CUDA(call) do {auto s=(call); if(s!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(s)); exit(1);}}while(0)
constexpr int count=1<<20;
__host__ __device__ unsigned mix(unsigned x){
    for(int i=0;i<64;++i) x=(x*1664525u+1013904223u)^(x>>13);
    return x;
}
__global__ void ints(unsigned *out){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    out[i]=mix(i);
}
__global__ void gather(const unsigned *table,unsigned *out,unsigned mask){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    out[i]=table[(i*2654435761u)&mask];
}
__global__ void tensor(const half *a,float *out){
    using namespace wmma;
    fragment<matrix_a,16,16,16,half,row_major> A;
    fragment<matrix_b,16,16,16,half,col_major> B;
    fragment<accumulator,16,16,16,float> C;
    load_matrix_sync(A,a,16); load_matrix_sync(B,a,16); fill_fragment(C,0.f);
    for(int r=0;r<64;r++) mma_sync(C,A,B,C);
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    store_matrix_sync(out+256*warp,C,16,mem_row_major);
}
template<typename Fn> void measure(const char* name,Fn launch){
    cudaEvent_t a,b;CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
    for(int i=0;i<5;++i) launch();
    CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
    std::vector<float> times(15);
    for(auto& ms:times){
        CUDA(cudaEventRecord(a));for(int i=0;i<20;i++) launch();
        CUDA(cudaEventRecord(b));CUDA(cudaEventSynchronize(b));
        CUDA(cudaEventElapsedTime(&ms,a,b));ms/=20;
    }
    std::sort(times.begin(),times.end());
    printf("%s median_ms=%.6f min=%.6f max=%.6f\n",name,times[7],times.front(),times.back());
    CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));
}
int main(){
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
    printf("%s sm_%d%d SMs=%d L2=%d\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount,prop.l2CacheSize);
    if(prop.major<7)return 2;
    unsigned *x,*y;half *a;float *z;
    CUDA(cudaMalloc(&x,count*4));CUDA(cudaMalloc(&y,count*4));
    CUDA(cudaMalloc(&z,count*4));CUDA(cudaMalloc(&a,256*sizeof(half)));
    std::vector<unsigned> host(count),ref(count);
    for(unsigned i=0;i<count;++i)ref[i]=mix(i);
    for(int threads:{128,256,512}){
        printf("block=%d ",threads);
        measure("integer",[&](){ints<<<count/threads,threads>>>(x);});
        CUDA(cudaMemcpy(host.data(),x,count*4,cudaMemcpyDeviceToHost));
        if(host!=ref)return 3;
    }
    for(unsigned len:{8192u,16384u,65536u,1048576u}){
        printf("footprint_KiB=%u ",len/256);
        measure("gather",[&](){gather<<<count/256,256>>>(x,y,len-1);});
        CUDA(cudaMemcpy(host.data(),y,count*4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<count;i++)if(host[i]!=ref[(i*2654435761u)&(len-1)])return 4;
    }
    std::vector<half> one(256,__float2half(1.f));
    CUDA(cudaMemcpy(a,one.data(),256*sizeof(half),cudaMemcpyHostToDevice));
    measure("fp16_wmma",[&](){tensor<<<512,256>>>(a,z);});
    std::vector<float> result(count);
    CUDA(cudaMemcpy(result.data(),z,count*4,cudaMemcpyDeviceToHost));
    for(auto x:result)if(x!=1024.f)return 5;
    CUDA(cudaFree(x));CUDA(cudaFree(y));CUDA(cudaFree(z));CUDA(cudaFree(a));
    puts("PASS all device outputs checked");
}
