// Private FP32 loss component. Reduction ordering follows PyTorch v2.11.0
// aten/src/ATen/native/cuda/{SoftMax.cu,block_reduce.cuh}.
// See LICENSE.pytorch and pinned upstream sources in the immutable probe pack.
// No model hook, analog IO, approximate exponential or reduced precision.
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cassert>
namespace sout_nll_row_stats {
// Same warp-down order and two-stage block reduction as cuda_utils::BlockReduce.
template<bool Maximum>
__device__ __forceinline__ float combine(float a,float b) {
  if constexpr(Maximum)return a<b?b:a;
  return a+b;
}
template<bool Maximum>
__device__ __forceinline__ float warp(float value) {
  #pragma unroll
  for(int offset=16;offset>0;offset>>=1)
    value=combine<Maximum>(value,__shfl_down_sync(0xffffffffu,value,offset));
  return value;
}
template<bool Maximum>
__device__ __forceinline__ float reduce(float value,float *shared) {
  const int tid=threadIdx.x,lane=tid%32,wid=tid/32;
  value=warp<Maximum>(value);
  __syncthreads();
  if(lane==0)shared[wid]=value;
  __syncthreads();
  value=tid<blockDim.x/32?shared[lane]:(Maximum?-FLT_MAX:0.f);
  if(wid==0)value=warp<Maximum>(value);
  if(tid==0)shared[0]=value;
  __syncthreads();return shared[0];
}
// Aligned ILP4, including original scalar-tail order. Threads fixed at1024.
template<bool Maximum>
__device__ __forceinline__ float local(const float *input,int columns,float maximum) {
  const int last=columns%(4*blockDim.x),stop=columns-last;
  float value=Maximum?-FLT_MAX:0.f;
  for(int offset=threadIdx.x;offset*4<stop;offset+=blockDim.x) {
    const float4 v=reinterpret_cast<const float4*>(input)[offset];
    const float a[4]={v.x,v.y,v.z,v.w};
    #pragma unroll
    for(int j=0;j<4;++j) {
      if constexpr(Maximum)value=::max(value,a[j]);
      else value=value+std::exp(a[j]-maximum);
    }
  }
  for(int offset=stop+threadIdx.x;offset<columns;offset+=blockDim.x) {
    if constexpr(Maximum)value=::max(value,input[offset]);
    else value=value+std::exp(input[offset]-maximum);
  }
  return value;
}
__global__ void forward(float2 *stats,float *target_logp,int64_t *mini_targets,
    const float *logits,const int64_t *targets,size_t rows,int columns,int64_t ignored) {
  const size_t row=blockIdx.x;if(row>=rows)return;
  __shared__ float cache[32];const float *input=logits+row*columns;
  const float maximum=reduce<true>(local<true>(input,columns,0),cache);
  const float sum=reduce<false>(local<false>(input,columns,maximum),cache);
  if(threadIdx.x==0) {
    const float logsum=std::log(sum);const int64_t target=targets[row];
    assert(target==ignored||(target>=0&&target<columns));
    stats[row]=make_float2(maximum,logsum);
    mini_targets[row]=target==ignored?ignored:0;
    // Ignored values do not enter the original NLL forward reduction.
    target_logp[row]=target==ignored?0.f:input[target]-maximum-logsum;
  }
}
template<bool Reconstruct>
__global__ void backward(float *out,const float *logits,const float2 *stats,const int64_t *targets,
    const float *gradient,const float *total,size_t rows,int columns,int64_t ignored) {
  const size_t row=blockIdx.x;if(row>=rows)return;
  const float2 stat=stats[row];const int64_t target=Reconstruct?ignored:targets[row];
  float value=0.f,sum=0.f;
  if constexpr(!Reconstruct) {
    value=target==ignored?0.f:-__fdiv_rn(*gradient,*total);
    sum=__fadd_rn(0.f,value);
  }
  const size_t base=row*columns;
  for(int col=threadIdx.x*4;col<columns;col+=blockDim.x*4) {
    const float4 v=*reinterpret_cast<const float4*>(logits+base+col);
    const float input[4]={v.x,v.y,v.z,v.w};float result[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
      const float logp=__fsub_rn(__fsub_rn(input[j],stat.x),stat.y);
      if constexpr(Reconstruct)result[j]=logp;
      else {
        const float d=static_cast<int64_t>(col+j)==target?value:0.f;
        result[j]=__fmaf_rn(-std::exp(logp),sum,d);
      }
    }
    *reinterpret_cast<float4*>(out+base+col)=make_float4(result[0],result[1],result[2],result[3]);
  }
}
bool valid(const float *input,const void *output,const float2 *stats,size_t rows,size_t columns) {
  return input&&output&&stats&&rows&&rows<=81920&&columns==128256&&
      (reinterpret_cast<uintptr_t>(input)|reinterpret_cast<uintptr_t>(output))%16==0;
}
}
extern "C" int sout_nll_row_stats_forward(void *stats,float *target_logp,int64_t *mini_targets,
    const float *logits,const int64_t *targets,size_t rows,size_t columns,int64_t ignored,void *stream) {
  if(!sout_nll_row_stats::valid(logits,target_logp,static_cast<float2*>(stats),rows,columns)||!mini_targets||!targets)
    return cudaErrorInvalidValue;
  sout_nll_row_stats::forward<<<rows,1024,0,static_cast<cudaStream_t>(stream)>>>(static_cast<float2*>(stats),target_logp,mini_targets,logits,targets,rows,columns,ignored);
  return cudaGetLastError();
}
extern "C" int sout_nll_row_stats_backward(float *output,const float *logits,const void *stats,
    const int64_t *targets,const float *gradient,const float *total,size_t rows,size_t columns,int64_t ignored,int reconstruct,void *stream) {
  if(!sout_nll_row_stats::valid(logits,output,static_cast<const float2*>(stats),rows,columns)||!targets||!gradient||!total||(reconstruct!=0&&reconstruct!=1))
    return cudaErrorInvalidValue;
  #define LAUNCH(R) sout_nll_row_stats::backward<R><<<rows,1024,0,static_cast<cudaStream_t>(stream)>>>(output,logits,static_cast<const float2*>(stats),targets,gradient,total,rows,columns,ignored)
  if(reconstruct){LAUNCH(true);}else{LAUNCH(false);}
  #undef LAUNCH
  return cudaGetLastError();
}
