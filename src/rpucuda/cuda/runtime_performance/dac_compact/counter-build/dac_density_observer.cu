// Private read-only diagnostic. No RPU hook, RNG, packing or GEMM substitution.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace sout_dac_density_detail {
constexpr int DECLINE=-777;
static bool valid_range(const void* pointer,size_t bytes,size_t alignment) {
  const uintptr_t address=reinterpret_cast<uintptr_t>(pointer);
  return address && !(address%alignment) && bytes &&
      bytes<=std::numeric_limits<uintptr_t>::max()-address;
}
static bool disjoint(const void* a,size_t an,const void* b,size_t bn) {
  const uintptr_t x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
  return x+an<=y || y+bn<=x;
}
// Each CTA owns one entire native contiguous row. Values never leave registers.
// Flags describe the domain of old row-packed experiments; they do not admit
// or reject a native computation, which always remains the original GEMM.
__global__ __launch_bounds__(256) void count_rows(const float* input,size_t width,
    unsigned* nonzero,unsigned* negative_zero,unsigned* flags) {
  __shared__ unsigned nz_warp[8],negative_warp[8],bad_warp[8];
  const size_t row=blockIdx.x,groups=width/4;
  const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
  unsigned nz=0,negative=0,bad=0;
  for(size_t group=threadIdx.x;group<groups;group+=blockDim.x) {
    const float4 packed=reinterpret_cast<const float4*>(input+row*width)[group];
    const float values[4]={packed.x,packed.y,packed.z,packed.w};
    #pragma unroll
    for(unsigned j=0;j<4;++j) {
      const float value=values[j];const unsigned bits=__float_as_uint(value);
      const bool nonzero_value=(bits&0x7fffffffu)!=0;
      nz+=nonzero_value;negative+=(bits==0x80000000u);
      if((bits&0x7f800000u)==0x7f800000u)bad|=1u;
      if(fabsf(value)>1.f)bad|=2u;
      if(nonzero_value&&fabsf(value)<0x1p-16f)bad|=4u;
    }
  }
  nz=__reduce_add_sync(0xffffffffu,nz);
  negative=__reduce_add_sync(0xffffffffu,negative);
  bad=__reduce_or_sync(0xffffffffu,bad);
  if(lane==0){nz_warp[warp]=nz;negative_warp[warp]=negative;bad_warp[warp]=bad;}
  __syncthreads();
  if(warp==0) {
    nz=__reduce_add_sync(0xffffffffu,lane<8?nz_warp[lane]:0u);
    negative=__reduce_add_sync(0xffffffffu,lane<8?negative_warp[lane]:0u);
    bad=__reduce_or_sync(0xffffffffu,lane<8?bad_warp[lane]:0u);
    if(lane==0){nonzero[row]=nz;negative_zero[row]=negative;flags[row]=bad;}
  }
}
}
extern "C" int sout_dac_density_count(const float* input,size_t width,size_t batch,
    unsigned* nonzero,unsigned* negative_zero,unsigned* flags,void* stream_pointer) {
  using namespace sout_dac_density_detail;
  if(width!=128256||!batch||batch>81920)return DECLINE;
  const size_t input_bytes=width*batch*sizeof(float),output_bytes=batch*sizeof(unsigned);
  if(!valid_range(input,input_bytes,16)||!valid_range(nonzero,output_bytes,4)||
     !valid_range(negative_zero,output_bytes,4)||!valid_range(flags,output_bytes,4))return DECLINE;
  const void* outputs[]={nonzero,negative_zero,flags};
  for(unsigned i=0;i<3;++i) {
    if(!disjoint(input,input_bytes,outputs[i],output_bytes))return DECLINE;
    for(unsigned j=0;j<i;++j)if(!disjoint(outputs[i],output_bytes,outputs[j],output_bytes))return DECLINE;
  }
  auto stream=static_cast<cudaStream_t>(stream_pointer);
  cudaStreamCaptureStatus capture;int error=cudaStreamIsCapturing(stream,&capture);
  if(error)return error;
  if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  count_rows<<<static_cast<unsigned>(batch),256,0,stream>>>(input,width,nonzero,negative_zero,flags);
  return cudaGetLastError();
}
