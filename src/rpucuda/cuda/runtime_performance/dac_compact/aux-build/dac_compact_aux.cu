#include <cuda_runtime.h>
#include "dac_compact_validation.hpp"
namespace sout_dac_compact {
// CUDA12.9/PTX8.8 coherent global load: L2 eviction priority is a hint.
// https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html#cache-operators
// Public API validates16byte alignment. Weights are immutable in this read.
__device__ __forceinline__ unsigned long long weight_keep_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ float4 weight_load_keep(const float* pointer,unsigned long long policy) {
  float4 value;
  const auto address=__cvta_generic_to_global(pointer);
  asm("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
      : "=f"(value.x),"=f"(value.y),"=f"(value.z),"=f"(value.w) : "l"(address),"l"(policy));
  return value;
}
template<int Features>
__global__ void compact_dot_l2hint_kernel(const float *wt,const int *indices,const float *values,
    const unsigned *counts,float *output,size_t batch,unsigned* flags) {
  if(*flags)return;
  constexpr unsigned ThreadsPerRow=Features/4,RowsPerBlock=256/ThreadsPerRow;
  const size_t row=static_cast<size_t>(blockIdx.x)*RowsPerBlock+threadIdx.x/ThreadsPerRow;
  if(row>=batch)return;
  const size_t base=row*Capacity;
  const unsigned feature=(threadIdx.x%ThreadsPerRow)*4;
  float sums[4]{};const int count=counts[row];int j=0;
  if(count<0||static_cast<size_t>(count)>Capacity){atomicOr(flags,64u);return;}
  // Four adjacent features share one index/value/address calculation.
  // Each accumulator still follows ascending K with serial RN FMA.
  const auto weight_cache_policy=weight_keep_policy();
  for(;j+3<count;j+=4) {
    float4 operands[4];float coefficients[4];
    #pragma unroll
    for(int q=0;q<4;++q) {
      const int k=indices[base+j+q];coefficients[q]=values[base+j+q];
      operands[q]=weight_load_keep(wt+static_cast<size_t>(k)*Features+feature,weight_cache_policy);
    }
    #pragma unroll
    for(int q=0;q<4;++q) {
      const float v[4]={operands[q].x,operands[q].y,operands[q].z,operands[q].w};
      #pragma unroll
      for(int f=0;f<4;++f)sums[f]=__fmaf_rn(v[f],coefficients[q],sums[f]);
    }
  }
  for(;j<count;++j) {
    const int k=indices[base+j];const float coefficient=values[base+j];
    const float4 packed=weight_load_keep(wt+static_cast<size_t>(k)*Features+feature,weight_cache_policy);
    const float v[4]={packed.x,packed.y,packed.z,packed.w};
    #pragma unroll
    for(int f=0;f<4;++f)sums[f]=__fmaf_rn(v[f],coefficient,sums[f]);
  }
  *reinterpret_cast<float4*>(output+row*Features+feature)=make_float4(
      __fmaf_rn(1.f,sums[0],0.f),__fmaf_rn(1.f,sums[1],0.f),
      __fmaf_rn(1.f,sums[2],0.f),__fmaf_rn(1.f,sums[3],0.f));
}

}
#include "dac_compact_aux.inc"
