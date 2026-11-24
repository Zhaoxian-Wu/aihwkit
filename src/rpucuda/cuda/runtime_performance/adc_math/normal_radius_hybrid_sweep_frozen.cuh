// Independent finite-domain qualification only. Never called by a simulator.
// Compare the pinned SDK's Box-Muller radius against the intrinsic-log radius
// for EVERY uint32 random input. This does not qualify returned ADC values.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdint>

struct RadiusSweep {
  unsigned long long visited, sum_x, nonfinite, sdk_radius_mismatch;
  unsigned long long original_zero, fast_zero, zero_disagreement;
  unsigned long long buckets[10]; // abs-radius ULP distance0..8,9=larger
  unsigned maximum_ulp, worst_x, maximum_original_bits, maximum_fast_bits, maximum_abs_error_bits;
};

__device__ __forceinline__ float sdk_uniform(unsigned x) {
  return x * CURAND_2POW32_INV + (CURAND_2POW32_INV/2);
}
__device__ __forceinline__ float fast_radius(unsigned x) {
  const float u=sdk_uniform(x);
  float logarithm;
  if(u>.99f) {
    const float t=1.f-u;
    float polynomial=__fmaf_rn(t,.25f,1.f/3.f);
    polynomial=__fmaf_rn(t,polynomial,.5f);
    polynomial=__fmaf_rn(t,polynomial,1.f);
    logarithm=-t*polynomial;
  } else logarithm=__logf(u);
  return sqrtf(-2.f*logarithm);
}
__global__ void sweep(RadiusSweep *result) {
  constexpr uint64_t count=uint64_t{1}<<32;
  const uint64_t first=uint64_t{blockIdx.x}*blockDim.x+threadIdx.x;
  const uint64_t stride=uint64_t{gridDim.x}*blockDim.x;
  uint64_t visited=0,sum=0,bad=0,mismatch=0,zr=0,zf=0,zd=0,buckets[10]{};
  unsigned largest=0,worst=0,max_r=0,max_f=0,max_abs=0;
  for(uint64_t index=first;index<count;index+=stride) {
    const unsigned x=static_cast<unsigned>(index);
    const float u=sdk_uniform(x);
    const float original=sqrtf(-2.f*logf(u));
    // At y=0 the SDK cosine is1, so its returned y is the radius including
    // signed zero. Check this identity for all inputs, not sampled inputs.
    const float sdk=_curand_box_muller(x,0u).y;
    const float fast=fast_radius(x);
    mismatch+=__float_as_uint(original)!=__float_as_uint(sdk);
    bad+=!isfinite(original)||!isfinite(fast)||original<0.f||fast<0.f;
    zr+=original==0.f;zf+=fast==0.f;zd+=(original==0.f)!=(fast==0.f);
    const unsigned a=__float_as_uint(fabsf(original)),b=__float_as_uint(fabsf(fast));
    const unsigned delta=a>b?a-b:b-a;
    ++buckets[delta<9?delta:9];
    if(delta>largest){largest=delta;worst=x;}
    max_r=max(max_r,a);max_f=max(max_f,b);
    const float difference=__fsub_ru(fmaxf(original,fast),fminf(original,fast));
    max_abs=max(max_abs,__float_as_uint(difference));++visited;sum+=index;
  }
  atomicAdd(&result->visited,visited);atomicAdd(&result->sum_x,sum);
  atomicAdd(&result->nonfinite,bad);atomicAdd(&result->sdk_radius_mismatch,mismatch);
  atomicAdd(&result->original_zero,zr);atomicAdd(&result->fast_zero,zf);atomicAdd(&result->zero_disagreement,zd);
  #pragma unroll
  for(int k=0;k<10;++k)atomicAdd(&result->buckets[k],buckets[k]);
  const unsigned previous=atomicMax(&result->maximum_ulp,largest);
  if(largest>previous)atomicExch(&result->worst_x,worst);
  atomicMax(&result->maximum_original_bits,max_r);atomicMax(&result->maximum_fast_bits,max_f);
  atomicMax(&result->maximum_abs_error_bits,max_abs);
}

extern "C" size_t sout_radius_sweep_bytes(){return sizeof(RadiusSweep);}
extern "C" int sout_radius_sweep(void *output,int blocks,int threads,void *stream) {
  if(!output||blocks<=0||blocks>4096||threads<32||threads>1024||threads%32)
    return cudaErrorInvalidValue;
  sweep<<<blocks,threads,0,static_cast<cudaStream_t>(stream)>>>(static_cast<RadiusSweep*>(output));
  return cudaGetLastError();
}
