// Isolated research primitive. Bitwise prepared-input comparison only.
// Does not alter GEMM, physical IO, RNG or BM. No trainer caller.
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cstddef>

template<int Features>
__global__ void changed_rows(uint32_t *snapshot,const uint32_t *current,
    int *rows,int *count,size_t batch) {
  constexpr unsigned Rows=8;
  __shared__ unsigned changed[Rows],offsets[Rows],base;
  unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
  size_t row=static_cast<size_t>(blockIdx.x)*Rows+warp;
  bool different=false;
  if(row<batch) {
    #pragma unroll
    for(unsigned k=lane;k<Features;k+=32) {
      size_t index=row*Features+k;
      uint32_t value=current[index];
      different|=snapshot[index]!=value;
      snapshot[index]=value;
    }
  }
  bool any=__any_sync(0xffffffff,different);
  if(!lane)changed[warp]=any;
  __syncthreads();
  if(threadIdx.x==0) {
    unsigned total=0;
    #pragma unroll
    for(unsigned r=0;r<Rows;++r){offsets[r]=total;total+=changed[r];}
    base=total?atomicAdd(count,static_cast<int>(total)):0;
  }
  __syncthreads();
  if(!lane&&any)rows[base+offsets[warp]]=static_cast<int>(row);
}
extern "C" int sout_head_changed_rows(void *snapshot,const void *current,
    int *rows,int *count,size_t batch,int features,void *stream_ptr) {
  if(!snapshot||!current||snapshot==current||!rows||!count||!batch||batch>INT_MAX||
      (features!=128&&features!=256)||
      reinterpret_cast<uintptr_t>(snapshot)%4||reinterpret_cast<uintptr_t>(current)%4)
    return cudaErrorInvalidValue;
  auto stream=static_cast<cudaStream_t>(stream_ptr);
  auto error=cudaMemsetAsync(count,0,sizeof(int),stream);if(error!=cudaSuccess)return error;
  unsigned blocks=static_cast<unsigned>((batch+7)/8);
  if(features==128)changed_rows<128><<<blocks,256,0,stream>>>(
      static_cast<uint32_t*>(snapshot),static_cast<const uint32_t*>(current),rows,count,batch);
  else changed_rows<256><<<blocks,256,0,stream>>>(
      static_cast<uint32_t*>(snapshot),static_cast<const uint32_t*>(current),rows,count,batch);
  return cudaGetLastError();
}
