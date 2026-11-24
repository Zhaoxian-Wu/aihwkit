#include <cstdint>
#include "gaussian_adc_higher_owner.cu"
#include "gaussian_adc_mapping_cache.inc"
namespace sout_gaussian_adc_mapping_cache_detail {
// Reject mapping overlap with every mutable launch operand before CUDA work.
// Input/output may still alias; this is not a restrict-qualified API.
static bool valid_range(const void *p,size_t bytes) {
  const uintptr_t address=reinterpret_cast<uintptr_t>(p);
  return address && !(address%alignof(float)) && bytes &&
      bytes<=std::numeric_limits<uintptr_t>::max()-address;
}
static bool mapping_disjoint(const float *mapping,const void *p,size_t bytes) {
  if(!valid_range(mapping,sizeof(float))||!valid_range(p,bytes))return false;
  const uintptr_t m=reinterpret_cast<uintptr_t>(mapping),a=reinterpret_cast<uintptr_t>(p);
  return m+sizeof(float)<=a || a+bytes<=m;
}
}
extern "C" int sout_adc_mapping_cache_run(void *pointer,float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,unsigned long long *counts,void *stream_pointer) {
  using namespace sout_gaussian_adc_owner_partitions_detail;
  constexpr int DECLINE=-777;
  if(!pointer||!output||!input||!scales||!rows||!any||!states||!mapping||width!=128256||
     (batch!=81920&&batch!=61440&&batch!=40960)||blocks<=0||threads<32||threads>1024||threads%32||
     size_t(blocks)*threads!=151552||!isfinite(noise)||noise<=0.f||!isfinite(bound)||bound<=0.f||
     (options&~4)||variant!=8)return DECLINE;
  using sout_gaussian_adc_mapping_cache_detail::mapping_disjoint;
  if(!mapping_disjoint(mapping,output,width*batch*sizeof(float))||
     !mapping_disjoint(mapping,rows,batch*sizeof(int))||
     !mapping_disjoint(mapping,any,sizeof(int))||
     !mapping_disjoint(mapping,states,size_t{151552}*sizeof(curandState))||
     (counts&&!mapping_disjoint(mapping,counts,14*sizeof(unsigned long long))))return DECLINE;
  auto *p=static_cast<Plan*>(pointer);int device=-1;
  if(p->creator!=std::this_thread::get_id()||p->busy||p->width!=width||p->batch!=batch||cudaGetDevice(&device)||device!=p->device)return DECLINE;
  if(p->parts!=8||
     !mapping_disjoint(mapping,p->tasks,size_t{8}*151552*sizeof(Task))||
     !mapping_disjoint(mapping,p->exceeded,size_t{151552}*sizeof(unsigned)))return DECLINE;
  auto stream=static_cast<cudaStream_t>(stream_pointer);
  if(p->bound&&p->stream!=stream)return DECLINE;
  cudaStreamCaptureStatus capture;int e=cudaStreamIsCapturing(stream,&capture);
  if(e)return e;if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  p->bound=true;p->stream=stream;p->busy=true;
  const size_t tasks=size_t(p->parts)*151552;
  prepare_tasks<<<(tasks+255)/256,256,0,stream>>>(p->tasks,static_cast<const curandState*>(states),p->matrices,p->slots,p->exceeded,width*batch,p->q,p->parts);
  e=cudaGetLastError();
  if(!e){
    #define RUN_PARTS(A,N) sout_gaussian_adc_mapping_cache_detail::convert<true,A,true,true,true,N><<<tasks/512,512,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts,p->tasks,p->exceeded)
    if(counts){RUN_PARTS(true,8);}else{RUN_PARTS(false,8);}
    #undef RUN_PARTS
    e=cudaGetLastError();
  }
  if(!e){finalize_any<<<(151552+255)/256,256,0,stream>>>(p->exceeded,any);e=cudaGetLastError();}
  p->busy=false;return e;
}
