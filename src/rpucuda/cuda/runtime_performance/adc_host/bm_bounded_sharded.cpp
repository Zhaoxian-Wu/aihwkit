/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Isolated exact-function wrapper for frozen native1a. No AIHWKit edits.
 * The 184-byte POD view is pinned to preserved io_manager.h, validated against
 * original native getters at runtime; unsupported objects call the original.
 */
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include "first_native_partial_api.h"
extern "C" int sout_flag_certified(float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
extern "C" int sout_flag_sparse(void*,float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
extern "C" int sout_sparse_last_fallback(void*);
extern "C" int sout_flag_cached(void*,float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*,const int*,int,uint64_t);
extern "C" int sout_cached_last_path(void*);
namespace {
struct ManagerView {
  void *context;int in_size,out_size;void *noise_manager,*maximizer;
  int buffer_batch,batch;bool input_trans;float outscale;bool is_test;int temp_in;
  float gain,factor;int round;bool per_vector;int per_vector_batch;
  void *bm_gain,*bm_output,*bm_status,*bm_failures,*bm_completion;
  int *host_any;int threads,max_blocks;const void *io;
  float *prepared_input,*raw_output;void *scales_array,*rows_array,*any_array;
};
static_assert(sizeof(ManagerView)==184 && offsetof(ManagerView,round)==64 &&
              offsetof(ManagerView,host_any)==120 && offsetof(ManagerView,io)==136 &&
              offsetof(ManagerView,raw_output)==152 && offsetof(ManagerView,any_array)==176);
struct Scope {
  bool active=false,inside=false,invalid=false,audit_only=false;
  void *private_rng=nullptr;size_t private_bytes=0;int *host_any=nullptr;
  size_t width=0,batch=0;cudaStream_t stream=nullptr;
  float noise=0,bound=0,res=0,asym=0,outscale=0;bool negative=false;
  unsigned terminal=0,attempt=0,queries=0,marks=0;const void *owner=nullptr;
  const float *mapping=nullptr;unsigned long long stats[9]{};
  std::string native_image;
  unsigned warm_limit=2;void *sparse_plan=nullptr,*cached_plan=nullptr;uint64_t cached_epoch=0;
};
thread_local Scope scope;
struct AccelerationOptions {unsigned warm_limit=2;void *plan=nullptr;};
thread_local AccelerationOptions options;
thread_local bool warm0_enabled=false;
// scopes, input-owner binds, rejected controls. Existing eight counters retain their ABI.
thread_local unsigned long long warm0_counts[3]{};
thread_local void *cached_option=nullptr;
thread_local uint64_t cached_epoch=0;
// scopes; full/incremental/unchanged/capacity/unsupported/invalid-row; control rejects.
thread_local unsigned long long cached_counts[8]{};
// warm1/warm2 scopes, sparse calls/success/overflow/unsupported, classic calls, rejected controls.
thread_local unsigned long long acceleration_counts[8]{};
using Original=bool (*)(void*,float*,bool,bool);
using PointerGetter=void *(*)(const void*);
using IntGetter=int (*)(const void*);
using DataGetter=void *(*)(void*);
using BlockGetter=int (*)(const void*,int);
using RandomGetter=void *(*)(void*,size_t);
struct Native {
  Original original=nullptr;PointerGetter context=nullptr,raw=nullptr,io=nullptr;
  IntGetter batch=nullptr;DataGetter data_float=nullptr,data_int=nullptr;
  BlockGetter blocks=nullptr;RandomGetter random=nullptr;std::string image;
};
thread_local Native native;
constexpr char SYMBOL[]="_ZN3RPU18InputOutputManagerIfE32applyToOutputWithBoundManagementIPfEEbT_bb";
void resolve(const void *caller_address) {
  if(native.original)return;
  Dl_info caller{},original{};dladdr(caller_address,&caller);
  if(!caller.dli_fname||!std::strstr(caller.dli_fname,"rpu_base"))
    throw std::runtime_error("Unknown original BM function caller");
  void *h=dlopen(caller.dli_fname,RTLD_LAZY|RTLD_NOLOAD);
  #define GET(field,type,name) native.field=reinterpret_cast<type>(h?dlsym(h,name):nullptr)
  GET(original,Original,SYMBOL);
  GET(context,PointerGetter,"_ZNK3RPU18InputOutputManagerIfE10getContextEv");
  GET(raw,PointerGetter,"_ZNK3RPU18InputOutputManagerIfE12getOutBufferEv");
  GET(io,PointerGetter,"_ZNK3RPU18InputOutputManagerIfE5getIOEv");
  GET(batch,IntGetter,"_ZNK3RPU18InputOutputManagerIfE9getMBatchEv");
  GET(data_float,DataGetter,"_ZN3RPU9CudaArrayIfE7getDataEv");
  GET(data_int,DataGetter,"_ZN3RPU9CudaArrayIiE7getDataEv");
  GET(blocks,BlockGetter,"_ZNK3RPU18InputOutputManagerIfE17getOutBlocksBatchEi");
  GET(random,RandomGetter,"_ZN3RPU11CudaContext15getRandomStatesEm");
  #undef GET
  if(!native.original||!dladdr(reinterpret_cast<void*>(native.original),&original)||
     !original.dli_fname||std::strcmp(original.dli_fname,caller.dli_fname))
    throw std::runtime_error("Original private BM function cannot be resolved");
  native.image=original.dli_fname;
}
bool view(void *owner,ManagerView &v) {
  if(!native.context||!native.raw||!native.io||!native.batch||!native.data_float||
     !native.data_int||!native.blocks||!native.random)return false;
  std::memcpy(&v,owner,sizeof(v));
  Scope &s=scope;
  return native.image==s.native_image && native.context(owner)==v.context &&
    native.raw(owner)==v.raw_output && native.io(owner)==v.io && native.batch(owner)==v.batch &&
    v.context && v.io && v.raw_output && v.prepared_input && v.scales_array && v.rows_array &&
    v.any_array && v.host_any && !v.per_vector && !v.input_trans && v.factor==2.f &&
    v.in_size==v.temp_in && (v.in_size==128||v.in_size==256) &&
    v.out_size==s.width && v.batch==s.batch && v.round==s.attempt &&
    v.gain==std::ldexp(1.f,v.round-1) && v.threads==512 && v.max_blocks>0 &&
    v.outscale==s.outscale;
}
}
#include "first_native_partial_host.inc"
#include "final_adc_native_host.inc"
extern "C" int sout_bm_cached_config(void *plan) {
  if(scope.active){++cached_counts[7];return -1;}cached_option=plan;return 0;
}
extern "C" void *sout_bm_cached_state(){return cached_option;}
extern "C" int sout_bm_cached_counts(unsigned long long *out,size_t count) {
  if(!out||count!=8)return -1;std::memcpy(out,cached_counts,sizeof(cached_counts));return 0;
}
extern "C" int sout_bm_warm0_config(int enabled) {
  if(scope.active||(enabled!=0&&enabled!=1)){++warm0_counts[2];return -1;}
  warm0_enabled=enabled;return 0;
}
extern "C" int sout_bm_warm0_state(){return warm0_enabled?1:0;}
extern "C" int sout_bm_warm0_counts(unsigned long long *out,size_t count) {
  if(!out||count!=3)return -1;std::memcpy(out,warm0_counts,sizeof(warm0_counts));return 0;
}
extern "C" int sout_bm_accel_config(int warm_limit,void *plan) {
  if(scope.active||(warm_limit!=1&&warm_limit!=2)){++acceleration_counts[7];return -1;}
  options.warm_limit=static_cast<unsigned>(warm_limit);options.plan=plan;return 0;
}
extern "C" int sout_bm_accel_config_get(int *warm_limit,void **plan) {
  if(!warm_limit||!plan)return -1;
  *warm_limit=options.warm_limit;*plan=options.plan;return 0;
}
extern "C" int sout_bm_accel_counts(unsigned long long *out,size_t count) {
  if(!out||count!=8)return -1;std::memcpy(out,acceleration_counts,sizeof(acceleration_counts));return 0;
}
extern "C" int sout_bm_flags_begin(void *private_rng,size_t private_bytes,int *host_any,
    size_t width,size_t batch,void *stream,const float *mapping,float noise,float bound,float res,
    float outscale,float asym,int negative,float max_factor,float max_res,float inp_res,
    const char *native_image,int audit_only) {
  if(scope.active||!private_rng||private_bytes<48||!host_any||!width||batch<2||
     width>SIZE_MAX/batch||!mapping||!native_image||!std::isfinite(noise)||noise<=0||
     !std::isfinite(bound)||bound<=0||!std::isfinite(res)||res<=0||!std::isfinite(asym)||
     !std::isfinite(outscale)||!std::isfinite(max_factor)||max_factor<=0||
     !std::isfinite(max_res)||max_res<=0||!std::isfinite(inp_res)||inp_res<=0||
     (negative!=0&&negative!=1))return -1;
  cudaStreamCaptureStatus status;
  if(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream),&status)!=cudaSuccess ||
     status!=cudaStreamCaptureStatusNone)return -1;
  float gain=.5f;unsigned terminal=0;
  const float res_limit=max_res/inp_res;
  for(unsigned r=1;r<32;++r){gain*=2.f;if(gain>max_factor||gain>res_limit){terminal=r;break;}}
  if(!terminal)return -1;
  scope=Scope{};scope.active=true;scope.audit_only=audit_only!=0;
  scope.private_rng=private_rng;scope.private_bytes=private_bytes;scope.host_any=host_any;
  scope.width=width;scope.batch=batch;scope.stream=static_cast<cudaStream_t>(stream);
  scope.mapping=mapping;scope.noise=noise;scope.bound=bound;scope.res=res;
  scope.outscale=outscale;scope.asym=asym;scope.negative=negative;scope.terminal=terminal;
  scope.native_image=native_image;scope.warm_limit=options.warm_limit;scope.sparse_plan=options.plan;
  if(warm0_enabled&&scope.warm_limit==1)scope.warm_limit=0;
  scope.cached_plan=cached_option;
  if(scope.cached_plan){scope.cached_epoch=++cached_epoch;if(!scope.audit_only)++cached_counts[0];}
  if(!scope.audit_only) {
    if(scope.warm_limit==0)++warm0_counts[0];
    else ++acceleration_counts[scope.warm_limit==1?0:1];
  }
  return 0;
}
extern "C" int sout_bm_flags_end(unsigned long long *stats,size_t count) {
  if(!scope.active||!stats||count!=9)return -1;
  std::memcpy(stats,scope.stats,sizeof(scope.stats));bool invalid=scope.invalid;
  scope=Scope{};return invalid?-1:0;
}
extern "C" void sout_bm_flags_host_abi(size_t *v) {
  if(v){v[0]=sizeof(ManagerView);v[1]=offsetof(ManagerView,round);
        v[2]=offsetof(ManagerView,host_any);v[3]=offsetof(ManagerView,raw_output);}
}
// The original native initWithInput binds its actual input and owner before
// NM, DAC, GEMM or the first ADC. The original CPU gate validates input pointer,
// dimensions and stream; no output query/mark is fabricated here.
extern "C" int sout_output_mapping_bind(const void *owner,const float *input,
    size_t in_size,size_t out_size,size_t batch,void *stream) {
  using Bind=int (*)(const void*,const float*,size_t,size_t,size_t,void*);
  static Bind original=reinterpret_cast<Bind>(dlsym(RTLD_NEXT,"sout_output_mapping_bind"));
  if(!original)throw std::runtime_error("Missing original mapping input bind");
  const int result=original(owner,input,in_size,out_size,batch,stream);Scope &s=scope;
  if(s.active&&s.warm_limit==0&&result==1) {
    if(!owner||(in_size!=128&&in_size!=256)||out_size!=s.width||batch!=s.batch||
       stream!=s.stream||s.owner||s.attempt||s.queries||s.marks) {
      s.invalid=true;++s.stats[6];
    } else {s.owner=owner;++warm0_counts[1];}
  }
  return result;
}
extern "C" const float *sout_output_mapping_query(const void *owner,size_t width,size_t batch,void *stream) {
  using Query=const float *(*)(const void*,size_t,size_t,void*);
  static Query original=reinterpret_cast<Query>(dlsym(RTLD_NEXT,"sout_output_mapping_query"));
  if(!original)throw std::runtime_error("Missing original mapping query");
  const float *mapping=original(owner,width,batch,stream);Scope &s=scope;
  if(s.active&&mapping) {
    if(width!=s.width||batch!=s.batch||stream!=s.stream||mapping!=s.mapping||
       (s.owner&&owner!=s.owner)){s.invalid=true;++s.stats[6];}
    else{s.owner=owner;++s.queries;}
  }
  return mapping;
}
extern "C" int sout_output_mapping_mark(const void *owner) {
  using Mark=int (*)(const void*);
  static Mark original=reinterpret_cast<Mark>(dlsym(RTLD_NEXT,"sout_output_mapping_mark"));
  if(!original)throw std::runtime_error("Missing original mapping mark");
  const int result=original(owner);
  if(scope.active&&result==0&&owner==scope.owner)++scope.marks;
  return result;
}
extern "C" bool sout_bm_io(void*,float*,bool,bool)
  asm("_ZN3RPU18InputOutputManagerIfE32applyToOutputWithBoundManagementIPfEEbT_bb");
extern "C" bool sout_bm_io(void *owner,float *output,bool trans,bool with_noise) {
  const void *caller=__builtin_return_address(0);
  resolve(caller);Scope &s=scope;
  if(sout_native_defer_note_reader(owner,caller))throw std::runtime_error("Unknown deferred BM reader");
  auto original_fallback=[&]() {
    if(partial_config.active)++partial_counts[6];restore_before_raw(owner);
    if(const int result=try_final_adc(owner,output,trans,with_noise);result>=0)return result!=0;
    return native.original(owner,output,trans,with_noise);
  };
  if(!s.active||s.inside)return original_fallback();
  ++s.stats[0];++s.attempt;
  if(s.audit_only)return original_fallback();
  if(s.attempt<=s.warm_limit){++s.stats[4];return original_fallback();}
  if(s.attempt>=s.terminal){++s.stats[3];return original_fallback();}
  // Native input binding or original warm rounds establish owner/stream proof.
  // The same original getters and per-attempt query/mark guards remain.
  ManagerView v{};
  if(s.invalid||trans||!with_noise||owner!=s.owner||s.queries!=s.attempt-1||
     s.marks!=s.attempt-1||!view(owner,v)||output==v.raw_output||output==v.prepared_input) {
    ++s.stats[5];return original_fallback();
  }
  const int blocks=native.blocks(owner,v.batch);
  const size_t logical=static_cast<size_t>(blocks)*v.threads;
  if(blocks<=0||logical>s.private_bytes/48||s.width*s.batch/logical<4) {
    ++s.stats[5];return original_fallback();
  }
  // Exact original allocation/observer call. Existing pool does not draw or
  // reinitialize when capacity suffices (preserved cuda_util.cu:786-824).
  void *rng=native.random(v.context,logical);
  auto *rows=static_cast<int*>(native.data_int(v.rows_array));
  auto *any=static_cast<int*>(native.data_int(v.any_array));
  auto *scales=static_cast<float*>(native.data_float(v.scales_array));
  if(!rng||rng==s.private_rng||!rows||!any||!scales)throw std::runtime_error("Invalid original BM buffers");
  const int threads=logical%1024==0?1024:512;
  s.inside=true;cudaError_t e=cudaMemcpyAsync(s.private_rng,rng,logical*48,cudaMemcpyDeviceToDevice,s.stream);
  bool partial_accepted=false;
  if(e==cudaSuccess) {
    SoutDeferredOperands captured{};const int pending=sout_first_defer_operands(owner,&captured);
    if(pending<0)throw std::runtime_error("Deferred operand owner mismatch");
    auto &p=partial_config;
    if(pending==1&&p.active)++partial_counts[1];
    if(pending==1&&p.active&&s.attempt==1&&p.width==s.width&&p.batch==s.batch&&p.logical==logical&&
       p.features==v.in_size&&p.stream==s.stream&&captured.width==s.width&&captured.batch==s.batch&&
       captured.features==v.in_size&&captured.stream==s.stream&&captured.raw==v.raw_output&&
       captured.input==v.prepared_input&&captured.handle&&captured.weights) {
      ++partial_counts[2];
      const int code=sout_bounded_sharded_pipeline_run(p.plan,captured.weights,captured.input,v.raw_output,rows,any,s.private_rng,
          s.noise,s.bound,s.res,s.negative?1:0,s.stream);
      if(code==0)partial_accepted=true;
      else if(code==-777){++partial_counts[4];restore_before_raw(owner);}
      else{++partial_counts[7];e=static_cast<cudaError_t>(code);}
    } else restore_before_raw(owner);
    if(e==cudaSuccess&&!partial_accepted&&sout_first_defer_raw_valid(v.raw_output,s.stream)!=1)
      throw std::runtime_error("Uninitialized C before original classifier");
  }
  if(e==cudaSuccess&&!partial_accepted) {
    if(s.cached_plan && s.sparse_plan && s.attempt==1) {
      ++acceleration_counts[2];
      e=static_cast<cudaError_t>(sout_flag_sparse(s.sparse_plan,output,v.raw_output,scales,rows,any,s.private_rng,
          s.width,s.batch,s.noise,s.bound,s.res,s.outscale,s.asym,s.mapping,s.negative?4:0,logical/threads,threads,0,s.stream));
      if(e==cudaSuccess) {
        const int fallback=sout_sparse_last_fallback(s.sparse_plan);
        if(fallback<0||fallback>2)throw std::runtime_error("Invalid sparse flags fallback state");
        ++acceleration_counts[3+fallback];
      }
    } else if(s.cached_plan) {
      // Only the qualified row scope can supply a complete changed-row set.
      // Missing, first/dense or mismatched proof forces a complete rebuild.
      using View=int (*)(const float*,size_t,size_t,void*,const int**,int*,unsigned long long*);
      static View changed_view=reinterpret_cast<View>(dlsym(RTLD_DEFAULT,"sout_row_reuse_flags_view"));
      const int *changed_rows=nullptr;int changed=-1;unsigned long long round=0;
      if(!changed_view||changed_view(v.raw_output,s.width,s.batch,s.stream,&changed_rows,&changed,&round)!=1||
         round!=s.attempt||changed<0||changed>4096||static_cast<size_t>(changed)>s.batch||
         (changed&&!changed_rows)){changed_rows=nullptr;changed=-1;}
      e=static_cast<cudaError_t>(sout_flag_cached(s.cached_plan,output,v.raw_output,scales,rows,any,s.private_rng,
          s.width,s.batch,s.noise,s.bound,s.res,s.outscale,s.asym,s.mapping,s.negative?4:0,logical/threads,threads,0,
          s.stream,changed_rows,changed,s.cached_epoch));
      if(e==cudaSuccess) {
        const int path=sout_cached_last_path(s.cached_plan);
        if(path<0||path>5)throw std::runtime_error("Invalid cached flags path");
        ++cached_counts[path+1];
      }
    } else if(s.sparse_plan) {
      ++acceleration_counts[2];
      e=static_cast<cudaError_t>(sout_flag_sparse(s.sparse_plan,output,v.raw_output,scales,rows,any,s.private_rng,
          s.width,s.batch,s.noise,s.bound,s.res,s.outscale,s.asym,s.mapping,s.negative?4:0,logical/threads,threads,0,s.stream));
      if(e==cudaSuccess) {
        const int fallback=sout_sparse_last_fallback(s.sparse_plan);
        if(fallback<0||fallback>2)throw std::runtime_error("Invalid sparse flags fallback state");
        ++acceleration_counts[3+fallback];
      }
    } else {
      ++acceleration_counts[6];
      e=static_cast<cudaError_t>(sout_flag_certified(output,v.raw_output,scales,rows,any,s.private_rng,
          s.width,s.batch,s.noise,s.bound,s.res,s.outscale,s.asym,s.mapping,s.negative?4:0,logical/threads,threads,0,s.stream));
    }
  }
  if(e==cudaSuccess)e=cudaMemcpyAsync(s.host_any,any,sizeof(int),cudaMemcpyDeviceToHost,s.stream);
  if(e==cudaSuccess)e=cudaStreamSynchronize(s.stream);
  ++s.stats[7];s.inside=false;
  if(e!=cudaSuccess)throw std::runtime_error("BM flags CUDA probe failed");
  // Separate Boolean-continuation contract: at least one sound clipped row
  // proves nonterminal. This private positive sentinel is NOT native owner
  // COUNT. Pinned consumers only test zero/nonzero; next input resets it.
  if(partial_accepted&&*s.host_any!=static_cast<int>(logical))
    throw std::runtime_error("Boolean continuation did not produce its positive sentinel");
  if(*s.host_any==0) {
    ++s.stats[2];
    // No RNGcommit, rowflags/any alreadyzero. OriginalfullADC still owns the
    // final output, IO scratch and endpointstate; extra allocationquery draws0.
    return original_fallback();
  }
  if(sout_output_mapping_query(owner,s.width,s.batch,s.stream)!=s.mapping)
    throw std::runtime_error("BM original mapping identity changed");
  e=cudaMemcpyAsync(rng,s.private_rng,logical*48,cudaMemcpyDeviceToDevice,s.stream);
  if(e!=cudaSuccess)throw std::runtime_error("BM flags RNGcommit failed");
  if(sout_output_mapping_mark(owner)!=0)throw std::runtime_error("BM original mapping mark failed");
  *v.host_any=*s.host_any; // Same original pinned CPU overflow counter.
  if(partial_accepted) {
    if(sout_first_defer_accept(owner,v.raw_output,s.stream))throw std::runtime_error("Partial transaction accept failed");
    ++partial_counts[3];
  }
  ++s.stats[1];++s.stats[8];
  // This attempt is strictly nonterminal; only its discarded output is omitted.
  // Native input-scaling and the next complete MVM execute in their old loop.
  return false;
}
