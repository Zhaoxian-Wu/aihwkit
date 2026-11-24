// Default-off wrapper around an already qualified discarded-output flag call.
// Original BM control, IO, cache and native RNG allocation/commit stay untouched.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
extern "C" int sout_t256_try(void*,float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
extern "C" int sout_t256_sparse_last_fallback(void*);
namespace {
using Flags=int(*)(float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
using View=int(*)(const float*,size_t,size_t,void*,const int**,int*,unsigned long long*);
Flags original(){static auto f=reinterpret_cast<Flags>(dlsym(RTLD_NEXT,"sout_flag_certified"));return f;}
struct Scope {bool active=false;void *plan=nullptr,*stream=nullptr;size_t width=0,batch=0;};
thread_local Scope scope;
// active calls, first candidates, accepted, coverage declines, unsupported,
// original calls, CUDA errors, rejected controls, scopes.
thread_local unsigned long long counts[9]{};
}
extern "C" const char *sout_thread_rows_original_path() {
  Dl_info info{};return original()&&dladdr(reinterpret_cast<void*>(original()),&info)?info.dli_fname:nullptr;
}
extern "C" int sout_thread_rows_begin(void *plan,size_t width,size_t batch,void *stream) {
  if(scope.active||!plan||!width||batch<2||width>SIZE_MAX/batch||!original()) {++counts[7];return -1;}
  scope={true,plan,stream,width,batch};++counts[8];return 0;
}
extern "C" int sout_thread_rows_end() {
  if(!scope.active){++counts[7];return -1;}scope=Scope{};return 0;
}
extern "C" void *sout_thread_rows_state(){return scope.active?scope.plan:nullptr;}
extern "C" int sout_thread_rows_counts(unsigned long long *out,size_t count) {
  if(!out||count!=9)return -1;std::memcpy(out,counts,sizeof(counts));return 0;
}
extern "C" int sout_flag_certified(float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,void *stream) {
  auto f=original();if(!f)return cudaErrorInvalidValue;
  auto fallback=[&](){if(scope.active)++counts[5];return f(output,input,scales,rows,any,states,width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream);};
  if(!scope.active)return fallback();++counts[0];
  if(width!=scope.width||batch!=scope.batch||stream!=scope.stream){++counts[4];return fallback();}
  static auto view=reinterpret_cast<View>(dlsym(RTLD_DEFAULT,"sout_row_reuse_flags_view"));
  const int *changed_rows=nullptr;int changed=-1;unsigned long long round=0;
  if(!view){++counts[4];return fallback();}
  const int witness=view(input,width,batch,stream,&changed_rows,&changed,&round);
  if((witness!=0&&witness!=1)||round==0){++counts[4];return fallback();}
  if(round!=1)return fallback();
  ++counts[1];
  // The primitive declines before touching any caller buffer. An accepted
  // call produces the original row flags, logical-thread COUNT and RNG end.
  const int code=sout_t256_try(scope.plan,output,input,scales,rows,any,states,width,batch,
      noise,bound,resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream);
  if(code==0){++counts[2];return 0;}
  if(code==-777) {
    const int path=sout_t256_sparse_last_fallback(scope.plan);
    if(path==1)++counts[3];else if(path==2)++counts[4];else{++counts[6];return cudaErrorInvalidValue;}
    return fallback();
  }
  ++counts[6];return code;
}
