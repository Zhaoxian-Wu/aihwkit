// Private component only; no training hook. Original log-softmax/NLL forward
// remains in PyTorch. A single nonzero NLL derivative per valid row makes
// its log-softmax backward reduction equal to that value plus positive zero.
// Reference (PyTorch v2.11.0): aten/src/ATen/native/cuda/{Loss,SoftMax}.cu.
// No approximate exp, reduced precision, or change to physical simulation.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

template<int Mode>
__global__ void nll_sparse_backward(float *out,const float *logp,const int64_t *targets,
    const float *grad,const float *total,size_t rows,size_t columns,int64_t ignored) {
  const size_t row=blockIdx.x;
  if(row>=rows)return;
  const int64_t target=targets[row];
  const float value=target==ignored?0.f:-__fdiv_rn(*grad,*total);
  const float sum=__fadd_rn(0.f,value);
  const size_t base=row*columns;
  for(size_t col=threadIdx.x*4;col<columns;col+=blockDim.x*4) {
    const float4 v=*reinterpret_cast<const float4*>(logp+base+col);
    float p[4]={v.x,v.y,v.z,v.w},r[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
      const float input=static_cast<int64_t>(col+j)==target?value:0.f;
      const float e=std::exp(p[j]);
      if constexpr(Mode==0)r[j]=input-e*sum;
      else if constexpr(Mode==1)r[j]=__fmaf_rn(-e,sum,input);
      else r[j]=__fsub_rn(input,__fmul_rn(e,sum));
    }
    *reinterpret_cast<float4*>(out+base+col)=make_float4(r[0],r[1],r[2],r[3]);
  }
}
extern "C" int sout_nll_sparse_backward(float *out,const float *logp,const int64_t *targets,
    const float *grad,const float *total,size_t rows,size_t columns,int64_t ignored,
    int threads,int mode,void *stream) {
  if(!out||!logp||!targets||!grad||!total||!rows||columns%4||!columns||
     (reinterpret_cast<uintptr_t>(out)|reinterpret_cast<uintptr_t>(logp))%16||
     (threads!=128&&threads!=256&&threads!=512&&threads!=1024)||mode<0||mode>2)
    return cudaErrorInvalidValue;
  #define LAUNCH(M) nll_sparse_backward<M><<<rows,threads,0,static_cast<cudaStream_t>(stream)>>>(out,logp,targets,grad,total,rows,columns,ignored)
  if(mode==0){LAUNCH(0);}else if(mode==1){LAUNCH(1);}else{LAUNCH(2);}
  #undef LAUNCH
  return cudaGetLastError();
}
