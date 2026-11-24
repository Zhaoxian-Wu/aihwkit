// Isolated, default-off first-BM-attempt pipeline. The private positive control
// sentinel is not an exact clipped-owner COUNT. Public native integration must
// pin the audited Boolean consumers and enforce the next-full-C barrier.
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
#include <thread>
#include "sharded_repair_plan.hpp"
#include "bounded_sharded_policy.hpp"
extern "C" float sout_j0_flag_only_threshold(float,float);
extern "C" void *sout_int21_prefix_create(size_t,int);
extern "C" void sout_int21_prefix_destroy(void*);
extern "C" int sout_int21_prefix_sample(void*,const float*,const float*,const void*,size_t,size_t,size_t,int,unsigned,float,float,int,float*,unsigned*,unsigned*,unsigned*,void*);
extern "C" void *sout_bounded_sharded_continuation_create(size_t,size_t,int,int,int,unsigned,unsigned,const unsigned*,const unsigned*,unsigned);
extern "C" void sout_bounded_sharded_continuation_destroy(void*);
extern "C" int sout_bounded_sharded_continuation_prepare(void*,const unsigned*,const int*,void*);
extern "C" int sout_bounded_sharded_continuation_missing(void*,unsigned*);
extern "C" int sout_bounded_sharded_continuation_row_ids(void*,const int**,size_t*);
extern "C" int sout_bounded_sharded_continuation_finish(void*,const float*,int*,int*,void*,float,float,float,float,int,int,void*);
extern "C" int sout_head_rows_tiled(const float*,const float*,float*,const int*,size_t,size_t,size_t,int,int,void*);
namespace sout_bounded_sharded_pipeline {
constexpr int DECLINE=-777;
struct Plan {
  size_t width=0,batch=0,logical=0;int features=0;
  void *prefix=nullptr,*partial=nullptr;
  unsigned *rows=nullptr,*owners=nullptr,*invalid=nullptr,*host_invalid=nullptr;
  float *bounds=nullptr;
  bool bound=false,busy=false;cudaStream_t stream=nullptr;std::thread::id creator;
  // ABI-sized diagnostics: phase, missing rows, initial-any-nonzero, invalid
  // row mask, invalid prefix values, planned shards, issued shards, selected, accepted,
  // owner-sampler calls (always zero). No all-owner certificate is asserted.
  unsigned long long info[10]{};const int *last_ids=nullptr;size_t last_count=0;
};
struct Busy {bool &v;explicit Busy(bool &v):v(v){v=true;}~Busy(){v=false;}};
void release(Plan *p) {
  if(!p)return;if(p->bound)cudaStreamSynchronize(p->stream);
  sout_int21_prefix_destroy(p->prefix);sout_bounded_sharded_continuation_destroy(p->partial);
  void *buffers[]={p->rows,p->owners,p->invalid,p->bounds};
  for(void *v:buffers)if(v)cudaFree(v);
  if(p->host_invalid)cudaFreeHost(p->host_invalid);delete p;
}
bool separate(const float *w,const float *x,float *raw,int *rows,int *any,void *rng,const Plan *p) {
  const uintptr_t start[]={reinterpret_cast<uintptr_t>(w),reinterpret_cast<uintptr_t>(x),reinterpret_cast<uintptr_t>(raw),
    reinterpret_cast<uintptr_t>(rows),reinterpret_cast<uintptr_t>(any),reinterpret_cast<uintptr_t>(rng)};
  const size_t bytes[]={p->width*p->features*4,p->batch*p->features*4,p->width*p->batch*4,p->batch*4,4,p->logical*48};
  for(unsigned i=0;i<6;++i){if(!start[i]||start[i]>UINTPTR_MAX-bytes[i])return false;
    for(unsigned j=0;j<i;++j)if(start[i]<start[j]+bytes[j]&&start[j]<start[i]+bytes[i])return false;}
  return true;
}
}
extern "C" void *sout_bounded_sharded_pipeline_create(size_t width,size_t batch,int features,int blocks,int threads,int bits,
    unsigned low,unsigned high,const unsigned *powers,const unsigned *fixed) {
  using namespace sout_bounded_sharded_pipeline;
  if(width!=128256||batch<2||batch>81920||(features!=128&&features!=256)||blocks<=0||
     (threads!=512&&threads!=1024)||static_cast<size_t>(blocks)*threads>(1u<<20)||
     width*batch/(static_cast<size_t>(blocks)*threads)<4||bits<1||bits>31||!powers||!fixed)return nullptr;
  const size_t logical=static_cast<size_t>(blocks)*threads,total=width*batch,q=total/logical,max_length=(total-1)/logical+1;
  if((1ull<<bits)<=((max_length+1)/2)||low!=2*((q-2)/2)||high!=2*(q/2))return nullptr;
  auto *p=new Plan;p->creator=std::this_thread::get_id();p->width=width;p->batch=batch;p->features=features;p->logical=logical;
  p->partial=sout_bounded_sharded_continuation_create(width,batch,blocks,threads,bits,low,high,powers,fixed,sout_bounded_sharded_policy::total_limit(batch,features));
  if(!p->partial){release(p);return nullptr;}
  p->prefix=sout_int21_prefix_create(batch,features);if(!p->prefix){release(p);return nullptr;}
  int e=0;auto alloc=[&](auto &v,size_t bytes){if(!e)e=cudaMalloc(reinterpret_cast<void**>(&v),bytes);};
  alloc(p->rows,batch*4);alloc(p->owners,logical*4);alloc(p->invalid,4);alloc(p->bounds,batch*32*8);
  if(!e)e=cudaMallocHost(reinterpret_cast<void**>(&p->host_invalid),4);
  if(e){release(p);return nullptr;}return p;
}
extern "C" void sout_bounded_sharded_pipeline_destroy(void *pointer){sout_bounded_sharded_pipeline::release(static_cast<sout_bounded_sharded_pipeline::Plan*>(pointer));}
extern "C" int sout_bounded_sharded_pipeline_info(void *pointer,unsigned long long *out,size_t n) {
  auto *p=static_cast<sout_bounded_sharded_pipeline::Plan*>(pointer);if(!p||!out||n!=10||p->creator!=std::this_thread::get_id()||p->busy)return -1;
  for(size_t i=0;i<n;++i)out[i]=p->info[i];return 0;
}
extern "C" int sout_bounded_sharded_pipeline_row_ids(void *pointer,const int **ids,size_t *count) {
  auto *p=static_cast<sout_bounded_sharded_pipeline::Plan*>(pointer);if(!p||!ids||!count||p->creator!=std::this_thread::get_id()||p->busy||!p->info[8])return -1;
  *ids=p->last_ids;*count=p->last_count;return 0;
}
extern "C" int sout_bounded_sharded_pipeline_run(void *pointer,const float *weights,const float *input,float *partial_raw,
    int *rows,int *any,void *states,float noise,float bound,float resolution,int negative,void *stream_pointer) {
  using namespace sout_bounded_sharded_pipeline;auto *p=static_cast<Plan*>(pointer);
  if(!p||p->creator!=std::this_thread::get_id()||p->busy)return DECLINE;
  p->info[0]=1;for(unsigned i=1;i<7;++i)p->info[i]=UINT_MAX;
  p->info[7]=p->info[8]=p->info[9]=0;p->last_ids=nullptr;p->last_count=0;
  const float threshold=sout_j0_flag_only_threshold(bound,resolution);const auto stream=static_cast<cudaStream_t>(stream_pointer);
  if(!separate(weights,input,partial_raw,rows,any,states,p)||!std::isfinite(noise)||noise<=0||!std::isfinite(bound)||bound<=0||
     !std::isfinite(resolution)||resolution<=0||!std::isfinite(threshold)||threshold<=0||(negative!=0&&negative!=1)||
     (p->bound&&p->stream!=stream))return DECLINE;
  cudaStreamCaptureStatus capture;int e=cudaStreamIsCapturing(stream,&capture);if(e)return e;
  if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  p->bound=true;p->stream=stream;Busy busy(p->busy);
  e=cudaMemsetAsync(p->owners,0,p->logical*4,stream);if(!e)e=cudaMemsetAsync(p->invalid,0,4,stream);
  if(!e)e=sout_int21_prefix_sample(p->prefix,weights,input,states,p->width,p->batch,p->logical,p->features,32,noise,threshold,negative,
      p->bounds,p->rows,p->owners,p->invalid,stream_pointer);
  if(!e)e=cudaMemcpyAsync(p->host_invalid,p->invalid,4,cudaMemcpyDeviceToHost,stream);
  if(!e)e=cudaStreamSynchronize(stream);
  if(e){p->info[0]=6;return e;}
  p->info[4]=*p->host_invalid;
  if(*p->host_invalid){p->info[0]=2;return DECLINE;}
  // No caller C, row flag, control counter or RNG has been written. Prepare
  // checks initial any==0, a sound clipped row, binary masks and <=8 disjoint shards of <=4096 rows each.
  e=sout_bounded_sharded_continuation_prepare(p->partial,p->rows,any,stream_pointer);
  unsigned counts[3];int diagnostic=sout_bounded_sharded_continuation_missing(p->partial,counts);
  if(diagnostic){p->info[0]=6;return cudaErrorInvalidValue;}
  for(unsigned i=0;i<3;++i)p->info[1+i]=counts[i];
  if(e){p->info[0]=e==DECLINE?3:6;return e;}
  const int *ids=nullptr;size_t selected=0;e=sout_bounded_sharded_continuation_row_ids(p->partial,&ids,&selected);
  sout_sharded_repair::Plan schedule;
  if(e||selected>sout_bounded_sharded_policy::total_limit(p->batch,p->features)||selected!=counts[0]||(selected&&!ids)||
      !sout_sharded_repair::make(selected,p->batch,counts[1],counts[2],schedule)){p->info[0]=6;return cudaErrorInvalidValue;}
  // After the first selected-C write, errors must be fatal. Returning DECLINE
  // here would let a native fallback consume a partially initialized matrix.
  p->info[0]=4;p->info[5]=schedule.shards;p->info[6]=0;
  e=sout_sharded_repair::dispatch(schedule,[&](size_t offset,size_t count){
      ++p->info[6];
      return sout_head_rows_tiled(weights,input,partial_raw,ids+offset,p->width,p->batch,count,p->features,8,stream_pointer);
    },[&](){
      p->info[7]=selected;
      return sout_bounded_sharded_continuation_finish(p->partial,partial_raw,rows,any,states,
          noise,bound,resolution,0.f,negative?4:0,0,stream_pointer);
    });
  if(e){p->info[0]=6;return e==DECLINE?cudaErrorInvalidValue:e;}
  p->last_ids=ids;p->last_count=selected;p->info[8]=1;p->info[0]=5;return 0;
}
