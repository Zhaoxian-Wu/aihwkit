// Standalone test helpers only. The dot kernel body is generated from the
// qualified vector4 source before this file; no native BLAS symbol is replaced.
#include <cuda_runtime.h>
#include "dac_compact_validation.hpp"
namespace sout_dac_compact {
constexpr size_t Width=128256;
bool ranges(const Span* inputs,unsigned ni,const Span* outputs,unsigned no) {
  for(unsigned i=0;i<ni;++i)if(!valid_span(inputs[i],4))return false;
  for(unsigned i=0;i<no;++i) {
    if(!valid_span(outputs[i],4))return false;
    for(unsigned j=0;j<ni;++j)if(!disjoint(outputs[i],inputs[j]))return false;
    for(unsigned j=0;j<i;++j)if(!disjoint(outputs[i],outputs[j]))return false;
  }
  return true;
}
int capture_ok(cudaStream_t stream) {
  cudaStreamCaptureStatus capture;const int e=cudaStreamIsCapturing(stream,&capture);
  return e?e:(capture==cudaStreamCaptureStatusNone?0:Decline);
}
__global__ void transpose_finite(const float* weights,float* wt,unsigned* flags,unsigned features) {
  __shared__ float tile[32][33];
  const unsigned k=blockIdx.x*32+threadIdx.x,f=blockIdx.y*32+threadIdx.y;
  #pragma unroll
  for(unsigned j=0;j<32;j+=8) {
    const float value=weights[static_cast<size_t>(f+j)*Width+k];
    tile[threadIdx.y+j][threadIdx.x]=value;
    if(!isfinite(value))atomicOr(flags,32u);
  }
  __syncthreads();
  #pragma unroll
  for(unsigned j=0;j<32;j+=8) {
    const size_t row=blockIdx.x*32+threadIdx.y+j,col=blockIdx.y*32+threadIdx.x;
    wt[row*features+col]=tile[threadIdx.x][threadIdx.y+j];
  }
}
__global__ void unpack(const int* indices,const float* values,const unsigned* counts,
    unsigned* flags,float* output,size_t width) {
  const size_t row=blockIdx.x,base=row*Capacity;
  const unsigned count=counts[row];
  if(count>Capacity){if(!threadIdx.x)atomicOr(flags,64u);return;}
  for(unsigned j=threadIdx.x;j<count;j+=blockDim.x) {
    const int k=indices[base+j];
    if(k<0||static_cast<size_t>(k)>=width){atomicOr(flags,64u);continue;}
    output[row*width+k]=values[base+j];
  }
}
__global__ void generate(float* errors,const unsigned* counts,unsigned* flags,
    unsigned layout,float res) {
  const size_t row=blockIdx.x;
  const unsigned count=counts[row],limit=layout?65536:Width;
  if(count>limit){if(!threadIdx.x)atomicOr(flags,128u);return;}
  for(unsigned j=threadIdx.x;j<count;j+=blockDim.x) {
    const unsigned k=layout?(j+row*137)%65536:(j*9973+row*137)%Width;
    unsigned hash=static_cast<unsigned>(row)*747796405u+j*2891336453u;
    hash=(hash^(hash>>16))*2246822519u;
    int q=static_cast<int>(hash%16385u)-8192;if(q==0)q=1;
    errors[row*Width+k]=__fmul_rn(static_cast<float>(q),res);
  }
}
}
extern "C" int sout_dac_compact_transpose(const float* weights,float* wt,unsigned* flags,
    int features,void* pointer) {
  using namespace sout_dac_compact;
  if((features!=128&&features!=256)||(reinterpret_cast<uintptr_t>(weights)|reinterpret_cast<uintptr_t>(wt))%16)return Decline;
  const Span input[]={{reinterpret_cast<uintptr_t>(weights),Width*features*4}};
  const Span output[]={{reinterpret_cast<uintptr_t>(wt),Width*features*4},{reinterpret_cast<uintptr_t>(flags),4}};
  if(!ranges(input,1,output,2))return Decline;
  const auto stream=static_cast<cudaStream_t>(pointer);int e=capture_ok(stream);if(e)return e;
  transpose_finite<<<dim3(Width/32,features/32),dim3(32,8),0,stream>>>(weights,wt,flags,features);
  return cudaGetLastError();
}
extern "C" int sout_dac_compact_unpack(const int* indices,const float* values,const unsigned* counts,
    unsigned* flags,float* output,size_t width,size_t batch,void* pointer) {
  using namespace sout_dac_compact;
  if(width<4||width>Width||width%4||!batch||batch>81920||reinterpret_cast<uintptr_t>(output)%16)return Decline;
  const Span input[]={{reinterpret_cast<uintptr_t>(indices),batch*Capacity*4},
    {reinterpret_cast<uintptr_t>(values),batch*Capacity*4},{reinterpret_cast<uintptr_t>(counts),batch*4}};
  const Span out[]={{reinterpret_cast<uintptr_t>(output),width*batch*4},{reinterpret_cast<uintptr_t>(flags),4}};
  if(!ranges(input,3,out,2))return Decline;
  const auto stream=static_cast<cudaStream_t>(pointer);int e=capture_ok(stream);if(e)return e;
  e=cudaMemsetAsync(output,0,width*batch*4,stream);if(e)return e;
  unpack<<<batch,256,0,stream>>>(indices,values,counts,flags,output,width);return cudaGetLastError();
}
extern "C" int sout_dac_compact_dot(const float* wt,const int* indices,const float* values,
    const unsigned* counts,unsigned* flags,float* output,size_t batch,int features,void* pointer) {
  using namespace sout_dac_compact;
  if(!batch||batch>81920||(features!=128&&features!=256)||
    (reinterpret_cast<uintptr_t>(wt)|reinterpret_cast<uintptr_t>(output))%16)return Decline;
  const Span input[]={{reinterpret_cast<uintptr_t>(wt),Width*features*4},
    {reinterpret_cast<uintptr_t>(indices),batch*Capacity*4},{reinterpret_cast<uintptr_t>(values),batch*Capacity*4},
    {reinterpret_cast<uintptr_t>(counts),batch*4}};
  const Span out[]={{reinterpret_cast<uintptr_t>(output),batch*features*4},{reinterpret_cast<uintptr_t>(flags),4}};
  if(!ranges(input,4,out,2))return Decline;
  const auto stream=static_cast<cudaStream_t>(pointer);int e=capture_ok(stream);if(e)return e;
  if(features==128)compact_dot_l2hint_kernel<128><<<(batch+7)/8,256,0,stream>>>(wt,indices,values,counts,output,batch,flags);
  else compact_dot_l2hint_kernel<256><<<(batch+3)/4,256,0,stream>>>(wt,indices,values,counts,output,batch,flags);
  return cudaGetLastError();
}
extern "C" int sout_dac_compact_generate(float* errors,const unsigned* counts,unsigned* flags,
    size_t batch,int layout,float res,void* pointer) {
  using namespace sout_dac_compact;
  if(!batch||batch>81920||layout<0||layout>1||!std::isfinite(res)||res<=0||reinterpret_cast<uintptr_t>(errors)%16)return Decline;
  const Span input[]={{reinterpret_cast<uintptr_t>(counts),batch*4}};
  const Span out[]={{reinterpret_cast<uintptr_t>(errors),batch*Width*4},{reinterpret_cast<uintptr_t>(flags),4}};
  if(!ranges(input,1,out,2))return Decline;
  const auto stream=static_cast<cudaStream_t>(pointer);int e=capture_ok(stream);if(e)return e;
  e=cudaMemsetAsync(flags,0,4,stream);if(e)return e;
  e=cudaMemsetAsync(errors,0,batch*Width*4,stream);if(e)return e;
  generate<<<batch,256,0,stream>>>(errors,counts,flags,layout,res);return cudaGetLastError();
}
