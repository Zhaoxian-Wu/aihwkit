// Read-only raw FP32 bit comparison for an isolated native GEMM observer.
#include <cuda_runtime.h>
#include <cstddef>
__global__ void compare_raw(const unsigned *a,const unsigned *b,size_t count,unsigned long long *bad) {
  unsigned local=0;
  for(size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=static_cast<size_t>(gridDim.x)*blockDim.x)local+=a[i]!=b[i];
  __shared__ unsigned sums[256];sums[threadIdx.x]=local;__syncthreads();
  for(unsigned step=128;step;step/=2){if(threadIdx.x<step)sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
  if(!threadIdx.x&&sums[0])atomicAdd(bad,static_cast<unsigned long long>(sums[0]));
}
extern "C" int sout_raw_bits_compare(const float *a,const float *b,size_t count,unsigned long long *bad,void *stream_ptr) {
  if(!a||!b||!count||!bad)return cudaErrorInvalidValue;
  auto stream=static_cast<cudaStream_t>(stream_ptr);auto e=cudaMemsetAsync(bad,0,sizeof(*bad),stream);if(e!=cudaSuccess)return e;
  compare_raw<<<4096,256,0,stream>>>(reinterpret_cast<const unsigned*>(a),reinterpret_cast<const unsigned*>(b),count,bad);
  return cudaGetLastError();
}
