// Nonterminal continuation component. A sound known clip row proves the
// native any predicate is positive. Internal any becomes the positive logical
// sentinel; it is NOT the original owner COUNT. Rows/RNG math is unchanged.
// Caller integration/public MVM equivalence is not qualified by this build.
// Private component only. Certificates must be generated from the same native
// operands/RNG scope. No model or GEMM interposition is installed here.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
#include "sharded_repair_plan.hpp"
extern "C" float sout_j0_flag_only_threshold(float,float);
#include "bounded_sharded_math.cuh"
namespace sout_bounded_sharded_continuation {
constexpr int DECLINE=-777;
struct Plan {
  size_t width=0,batch=0,logical=0;int blocks=0,threads=0;unsigned low=0,limit=0;
  unsigned *powers=nullptr,*fixed=nullptr,*counts=nullptr,*host=nullptr;
  unsigned char *known=nullptr;int *ids=nullptr;
  const int *prepared_any=nullptr;bool bound=false,ready=false;cudaStream_t stream=nullptr;
};
__global__ void inspect_rows(const unsigned *known,size_t batch,unsigned char *copied,int *ids,unsigned *counts) {
  const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=batch)return;
  const unsigned value=known[i];if(value>1)atomicOr(counts+2,1u);copied[i]=value==1;
  if(!value){const unsigned j=atomicAdd(counts,1u);ids[j]=static_cast<int>(i);}
}
__global__ void inspect_control(const int *any,unsigned *counts) {
  if(!threadIdx.x&&!blockIdx.x)counts[1]=(*any!=0);
}
void destroy(Plan *p) {
  if(!p)return;cudaFree(p->powers);cudaFree(p->fixed);cudaFree(p->counts);cudaFree(p->known);cudaFree(p->ids);
  if(p->host)cudaFreeHost(p->host);delete p;
}
}
extern "C" void *sout_bounded_sharded_continuation_create(size_t width,size_t batch,int blocks,int threads,int bits,
    unsigned low,unsigned high,const unsigned *powers,const unsigned *fixed,unsigned limit) {
  using namespace sout_bounded_sharded_continuation;
  if(!width||batch<2||width>SIZE_MAX/batch||width>INT32_MAX||batch>81920||blocks<=0||threads<32||threads>1024||threads%32||
      bits<1||bits>31||!powers||!fixed||(!limit||limit>sout_sharded_repair::kRowsPerShard*sout_sharded_repair::kMaxShards))return nullptr;
  const size_t logical=static_cast<size_t>(blocks)*threads,total=width*batch;
  const size_t q=total/logical,max_length=(total-1)/logical+1;
  if(logical>INT32_MAX||q<2||max_length>UINT32_MAX-1||(1ull<<bits)<=((max_length+1)/2)||low!=2*((q-2)/2)||high!=2*(q/2))return nullptr;
  auto *p=new Plan;p->width=width;p->batch=batch;p->logical=logical;p->blocks=blocks;p->threads=threads;p->low=low;p->limit=limit;
  int error=cudaMalloc(&p->powers,static_cast<size_t>(bits)*800*sizeof(unsigned));
  if(!error)error=cudaMalloc(&p->fixed,1600*sizeof(unsigned));if(!error)error=cudaMalloc(&p->counts,3*sizeof(unsigned));
  if(!error)error=cudaMalloc(&p->known,batch);if(!error)error=cudaMalloc(&p->ids,batch*sizeof(int));
  if(!error)error=cudaMallocHost(&p->host,3*sizeof(unsigned));
  if(!error)error=cudaMemcpy(p->powers,powers,static_cast<size_t>(bits)*800*sizeof(unsigned),cudaMemcpyHostToDevice);
  if(!error)error=cudaMemcpy(p->fixed,fixed,1600*sizeof(unsigned),cudaMemcpyHostToDevice);
  if(error){destroy(p);return nullptr;}p->host[0]=p->host[1]=p->host[2]=UINT32_MAX;return p;
}
extern "C" void sout_bounded_sharded_continuation_destroy(void *pointer){sout_bounded_sharded_continuation::destroy(static_cast<sout_bounded_sharded_continuation::Plan*>(pointer));}
extern "C" int sout_bounded_sharded_continuation_prepare(void *pointer,const unsigned *rows,const int *any,void *stream_pointer) {
  using namespace sout_bounded_sharded_continuation;auto *p=static_cast<Plan*>(pointer);if(!p)return DECLINE;p->ready=false;p->prepared_any=nullptr;
  const auto stream=static_cast<cudaStream_t>(stream_pointer);
  if(!rows||!any||(p->bound&&p->stream!=stream))return DECLINE;
  cudaStreamCaptureStatus capture;auto error=cudaStreamIsCapturing(stream,&capture);if(error)return error;
  if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  if(!p->bound){p->stream=stream;p->bound=true;}
  error=cudaMemsetAsync(p->counts,0,3*sizeof(unsigned),stream);if(error)return error;
  inspect_rows<<<(p->batch+255)/256,256,0,stream>>>(rows,p->batch,p->known,p->ids,p->counts);
  inspect_control<<<1,1,0,stream>>>(any,p->counts);
  error=cudaGetLastError();if(error)return error;
  error=cudaMemcpyAsync(p->host,p->counts,3*sizeof(unsigned),cudaMemcpyDeviceToHost,stream);if(error)return error;
  error=cudaStreamSynchronize(stream);if(error)return error;
  sout_sharded_repair::Plan schedule;
  if(p->host[0]>p->limit||!sout_sharded_repair::make(p->host[0],p->batch,p->host[1],p->host[2],schedule))return DECLINE;
  p->ready=true;p->prepared_any=any;return 0;
}
extern "C" int sout_bounded_sharded_continuation_missing(void *pointer,unsigned *out) {
  auto *p=static_cast<sout_bounded_sharded_continuation::Plan*>(pointer);if(!p||!out)return -1;
  for(unsigned i=0;i<3;++i)out[i]=p->host[i];return 0;
}
extern "C" int sout_bounded_sharded_continuation_row_ids(void *pointer,const int **ids,size_t *count) {
  auto *p=static_cast<sout_bounded_sharded_continuation::Plan*>(pointer);if(!p||!p->ready||!ids||!count)return -1;
  *ids=p->ids;*count=p->host[0];return 0;
}
extern "C" int sout_bounded_sharded_continuation_finish(void *pointer,const float *partial_raw,int *rows,int *any,void *states,
    float noise,float bound,float resolution,float asymmetry,int options,int variant,void *stream_pointer) {
  using namespace sout_bounded_sharded_continuation;auto *p=static_cast<Plan*>(pointer);if(!p)return DECLINE;
  const bool ready=p->ready;const int *prepared_any=p->prepared_any;p->ready=false;p->prepared_any=nullptr;
  const auto stream=static_cast<cudaStream_t>(stream_pointer);const float threshold=sout_j0_flag_only_threshold(bound,resolution);
  if(!ready||!partial_raw||!rows||!any||any!=prepared_any||!states||!p->bound||p->stream!=stream||noise<=0||!std::isfinite(noise)||
      !std::isfinite(threshold)||asymmetry!=0.f||(options&~4)||variant!=0)return DECLINE;
  cudaStreamCaptureStatus capture;auto error=cudaStreamIsCapturing(stream,&capture);if(error)return error;
  if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  // Qualified v60 kernels copied byte-for-byte. Known rows return before any
  // partial_raw access; all other rows must have their complete original C.
  sout_bounded_sharded_continuation_math::resolve_rows<<<p->batch,256,0,stream>>>(partial_raw,static_cast<const curandState*>(states),rows,
      p->width,p->batch,p->logical,p->known,p->powers,noise,threshold,options&4);
  error=cudaGetLastError();if(error)return error;
  sout_bounded_sharded_continuation_math::commit_threads<<<p->blocks,p->threads,0,stream>>>(rows,any,static_cast<curandState*>(states),
      p->width*p->batch,p->batch,p->logical,p->fixed,p->low);
  return cudaGetLastError();
}
