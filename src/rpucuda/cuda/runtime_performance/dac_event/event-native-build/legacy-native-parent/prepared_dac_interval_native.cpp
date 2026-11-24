// Frozen native1a only. Original host BM/NM/RNG work runs unchanged.
// At the original prepared-view callback, consume the actual native NM buffer,
// then make ONLY its returned local view empty. The original deterministic
// DAC launch still executes with zero elements; no private CUDArt TLS is touched.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <atomic>
#include "sout_prepared_head.h"
extern "C" void *sout_prepared_dac_interval_create(size_t,size_t);
extern "C" void sout_prepared_dac_interval_destroy(void*);
extern "C" int sout_prepared_dac_interval_run(void*,float*,const RPU::SoutPreparedHeadView*,const float*,float,float,float,int,int,int,int,unsigned long long*,void*);
namespace {
constexpr char SYMBOL[]="_ZN3RPU18InputOutputManagerIfE31applyToInputWithBoundManagementIPKfEEvT_";
using Original=void(*)(void*,const float*);
using Query=int(*)(const float*,size_t,size_t,void*,int,RPU::SoutPreparedHeadView*);
using Pointer=void*(*)(const void*);using Integer=int(*)(const void*);
using Data=void*(*)(void*);using Blocks=int(*)(const void*,int);using Gate=int(*)();
// Original1a layout, also independently frozen by the qualified BM adapter.
struct Manager {
  void *context;int in_size,out_size;void *noise_manager,*maximizer;
  int buffer_batch,batch;bool input_trans;float outscale;bool is_test;int temp_in;
  float gain,factor;int round;bool per_vector;int per_vector_batch;
  void *bm_gain,*bm_output,*bm_status,*bm_failures,*bm_completion;
  int *host_any;int threads,max_blocks;const void *io;
  float *prepared_input,*raw_output;void *scales_array,*rows_array,*any_array;
};
static_assert(sizeof(Manager)==184&&offsetof(Manager,io)==136&&offsetof(Manager,scales_array)==160);
// Native IOMetaParameter<float> prefix. std::vector occupies three pointers.
// Read with memcpy, never alias or modify a native object.
struct IOHead {
  bool initialized,perfect;int mv,weight_noise;float ir,ir_ratio,offset_std;
  void *offset_begin,*offset_end,*offset_capacity;
  float offset_min,series,series_max,inp_asym,out_asym,weight_asym;
  float inp_bound,inp_res,saved_inp_res;bool inp_sto_round;float inp_noise;
};
static_assert(sizeof(IOHead)==96&&offsetof(IOHead,inp_bound)==72&&offsetof(IOHead,inp_res)==76&&offsetof(IOHead,inp_noise)==88);
struct Entry {size_t width,batch;int device;void *stream,*plan;};
struct State {
  bool enabled=false,paused=false;int variant=1;void *owner=nullptr;const float *input=nullptr;
  std::string image;std::vector<Entry> plans;
  unsigned long long counts[9]{}; // wrappers,queries,eligible,launches,declines,neutralized,plans_created,cache_hits,fatal
};
thread_local State state;
struct Native {
  Original original=nullptr;Query query=nullptr;Pointer context=nullptr,buffer=nullptr,io=nullptr;
  Integer batch=nullptr,size=nullptr;Data data=nullptr;Blocks blocks=nullptr;Gate zero=nullptr;
};
thread_local Native native;
// Observe only requests that pass through the original public setter. The
// original sout_prepared_zero() query increments a launch counter, so it must
// remain called exactly once by the original native branch, never as a peek.
std::atomic<bool> zero_requested{false};
bool query_resolved() {
  if(!native.query)native.query=reinterpret_cast<Query>(dlsym(RTLD_NEXT,"sout_prepared_head_view"));
  return native.query;
}
bool resolve(const char *image=nullptr,const void *caller=nullptr) {
  if(!native.original) {
    Dl_info d{};
    if(!image&&caller&&dladdr(caller,&d))image=d.dli_fname;
    if(image&&std::strstr(image,"rpu_base")) {
      void *h=dlopen(image,RTLD_LAZY|RTLD_NOLOAD);
      auto f=reinterpret_cast<Original>(h?dlsym(h,SYMBOL):nullptr);Dl_info definition{};
      if(f&&dladdr(reinterpret_cast<void*>(f),&definition)&&definition.dli_fname&&!std::strcmp(image,definition.dli_fname))native.original=f;
      if(h)dlclose(h);
    }
  }
  query_resolved();
  return native.original&&native.query;
}
bool getters() {
  Dl_info d{};if(!resolve()||!dladdr(reinterpret_cast<void*>(native.original),&d)||!d.dli_fname||state.image!=d.dli_fname)return false;
  void *h=dlopen(d.dli_fname,RTLD_LAZY|RTLD_NOLOAD);if(!h)return false;
  #define GET(field,type,name) native.field=reinterpret_cast<type>(dlsym(h,name))
  GET(context,Pointer,"_ZNK3RPU18InputOutputManagerIfE10getContextEv");
  GET(buffer,Pointer,"_ZNK3RPU18InputOutputManagerIfE11getInBufferEv");
  GET(io,Pointer,"_ZNK3RPU18InputOutputManagerIfE5getIOEv");
  GET(batch,Integer,"_ZNK3RPU18InputOutputManagerIfE9getMBatchEv");
  GET(size,Integer,"_ZNK3RPU18InputOutputManagerIfE9getInSizeEv");
  GET(data,Data,"_ZN3RPU9CudaArrayIfE7getDataEv");
  GET(blocks,Blocks,"_ZNK3RPU18InputOutputManagerIfE16getInBlocksBatchEi");
  #undef GET
  dlclose(h);native.zero=reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT,"sout_prepared_zero"));
  return native.context&&native.buffer&&native.io&&native.batch&&native.size&&native.data&&native.blocks&&native.zero;
}
void clear() {
  for(auto&e:state.plans)sout_prepared_dac_interval_destroy(e.plan);
  state.plans.clear();
}
void *plan(size_t w,size_t b,void *stream) {
  int device=-1;if(cudaGetDevice(&device)!=cudaSuccess)return nullptr;
  for(auto&e:state.plans)if(e.width==w&&e.batch==b&&e.stream==stream&&e.device==device){++state.counts[7];return e.plan;}
  // Bound private row scratch independently of model/owner lifetime. No input,
  // output, metadata, native-buffer or owner pointer survives this call scope.
  if(state.plans.size()==4){sout_prepared_dac_interval_destroy(state.plans.front().plan);state.plans.erase(state.plans.begin());}
  void *p=sout_prepared_dac_interval_create(w,b);if(!p)return nullptr;
  state.plans.push_back({w,b,device,stream,p});++state.counts[6];return p;
}
}
extern "C" void sout_prepared_zero_enable(int value) {
  using Setter=void(*)(int);
  static auto original=reinterpret_cast<Setter>(dlsym(RTLD_NEXT,"sout_prepared_zero_enable"));
  if(!original)throw std::runtime_error("Missing original prepared zero setter");
  original(value);zero_requested.store(value!=0,std::memory_order_release);
}
extern "C" int sout_prepared_dac_native_zero_requested(){return zero_requested.load(std::memory_order_acquire);}
extern "C" int sout_prepared_dac_native_mode(int enabled,int variant,const char *image) {
  if(state.owner||enabled<0||enabled>1||variant<0||variant>1)return -777;
  if(enabled&&(!image||!std::strstr(image,"rpu_base")||!resolve(image)))return -777;
  if(enabled){const auto previous=state.image;state.image=image;if(!getters()){state.image=previous;return -777;}}
  else {clear();state.image.clear();}
  state.enabled=enabled;state.paused=false;state.variant=variant;return 0;
}
// Paired same-state qualification can run the original path without destroying
// cached scratch. Explicit mode(0) remains the complete cleanup operation.
extern "C" int sout_prepared_dac_native_pause(int pause) {
  if(state.owner||!state.enabled||pause<0||pause>1)return -777;
  state.paused=pause;return 0;
}
extern "C" size_t sout_prepared_dac_native_cached_plans(){return state.plans.size();}
extern "C" int sout_prepared_dac_native_counts(unsigned long long *out,size_t n) {
  if(!out||n!=9)return -777;std::memcpy(out,state.counts,sizeof(state.counts));return 0;
}
extern "C" void sout_prepared_dac_native_abi(size_t *out) {
  if(out){out[0]=sizeof(Manager);out[1]=offsetof(Manager,scales_array);out[2]=sizeof(IOHead);out[3]=offsetof(IOHead,inp_res);out[4]=sizeof(RPU::SoutPreparedHeadView);}
}
extern "C" void sout_prepared_dac_input(void*,const float*) asm("_ZN3RPU18InputOutputManagerIfE31applyToInputWithBoundManagementIPKfEEvT_");
extern "C" void sout_prepared_dac_input(void *owner,const float *input) {
  if(!resolve(nullptr,__builtin_return_address(0)))throw std::runtime_error("Missing original prepared DAC input method");
  if(!state.enabled||state.paused){native.original(owner,input);return;}
  if(state.owner)throw std::runtime_error("Reentrant prepared DAC input scope");
  state.owner=owner;state.input=input;++state.counts[0];
  try {native.original(owner,input);}catch(...){state.owner=nullptr;state.input=nullptr;throw;}
  state.owner=nullptr;state.input=nullptr;
}
extern "C" int sout_prepared_head_view(const float *input,size_t width,size_t batch,void *stream,int operation,RPU::SoutPreparedHeadView *view) {
  if(!query_resolved())throw std::runtime_error("Missing original prepared view callback");
  const int result=native.query(input,width,batch,stream,operation,view);
  if(!state.enabled||state.paused||result<=0||operation!=2)return result;
  ++state.counts[1];
  auto decline=[&](){++state.counts[4];return result;};
  if(!state.owner||state.input!=input||!view||!view->errors||view->errors!=input||view->channels!=1||view->width!=width||view->batch!=batch||
     width<4||width>128256||width%4||batch<2||batch>81920||!zero_requested.load(std::memory_order_acquire))return decline();
  Manager v{};std::memcpy(&v,state.owner,sizeof(v));
  if(!v.context||!v.io||!v.prepared_input||!v.scales_array||native.context(state.owner)!=v.context||native.buffer(state.owner)!=v.prepared_input||
     native.io(state.owner)!=v.io||native.batch(state.owner)!=v.batch||native.size(state.owner)!=v.temp_in||v.batch!=int(batch)||v.in_size!=int(width)||v.temp_in!=int(width)||
     v.input_trans||v.per_vector||v.threads!=512||v.max_blocks<1||v.factor!=2.f||v.round<1||v.round>31||v.gain!=std::ldexp(1.f,v.round-1))return decline();
  IOHead io{};std::memcpy(&io,v.io,sizeof(io));
  if(!io.initialized||io.perfect||io.mv!=1||io.inp_sto_round||io.inp_noise!=0.f||io.inp_asym!=0.f||
     !std::isfinite(io.inp_bound)||io.inp_bound<=0.f||!std::isfinite(io.inp_res)||io.inp_res<=0.f)return decline();
  const auto *nm=static_cast<const float*>(native.data(v.scales_array));const int blocks=native.blocks(state.owner,v.batch);
  if(!nm||blocks<1||blocks>65535)return decline();
  ++state.counts[2];void *p=plan(width,batch,stream);if(!p)return decline();
  const int e=sout_prepared_dac_interval_run(p,v.prepared_input,view,nm,io.inp_bound,io.inp_res,io.inp_asym,blocks,v.threads,state.variant,0,nullptr,stream);
  if(e==-777)return decline();
  if(e){++state.counts[8];throw std::runtime_error("Prepared DAC component CUDA failure after launch");}
  ++state.counts[3];view->batch=0;++state.counts[5];return result;
}
