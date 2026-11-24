// Isolated, default-off, frozen-native-only BM discarded-output adapter.
// No AIHWKit source is edited. NativeprivateCUDArt consumes its own launch
// configuration; unrelated CUDA12/13 launches are never intercepted.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <stdexcept>
#include <unordered_map>

extern "C" int sout_flag_only(float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
namespace {
using Launch=cudaError_t (*)(const void*,dim3,dim3,void**,size_t,cudaStream_t);
using Name=cudaError_t (*)(const char**,const void*);
using Param=cudaError_t (*)(const void*,size_t,size_t*,size_t*);
struct Iterator {float *output;const float *mapping;};
static_assert(sizeof(Iterator)==16);
struct Scope {
  bool active=false,inside=false,invalid=false,audit_only=false;
  void *private_rng=nullptr;size_t private_bytes=0;int *host_any=nullptr;
  size_t width=0,batch=0;cudaStream_t stream=nullptr;
  float noise=0,bound=0,res=0,asym=0,outscale=0;bool negative=false;
  unsigned terminal=0,attempt=0;const float *mapping=nullptr;
  const void *raw=nullptr,*rng=nullptr,*rows=nullptr,*any=nullptr,*out=nullptr,*scales=nullptr;
  unsigned long long stats[9]{}; // seen, discarded, clean probes, terminal, warm, ABIreject, mismatch, allprobes, observedany
  unsigned queries=0;const void *owner=nullptr;std::string native_image;
};
thread_local Scope scope;
constexpr char STUB_SYMBOL[]="_ZN3RPU44kernelOutputBoundManagementBatchPairedMappedINS_24SoutMappedOutputIteratorEEEvT_PKfmmS4_PiS5_fffffbfP17curandStateXORWOW";
using Stub=void (*)(Iterator,const float*,size_t,size_t,const float*,int*,int*,float,float,float,float,float,bool,float,void*);
thread_local Stub original_stub=nullptr;
thread_local std::string original_image;
template<class T>T arg(void **args,size_t i){T value;std::memcpy(&value,args[i],sizeof(T));return value;}
int try_flags(Iterator iterator,const float *raw,size_t width,size_t batch,const float *scales,
    int *rows,int *any,float noise,float lower,float upper,float res,float outscale,
    bool negative,float asym,void *rng) {
  Scope &s=scope;
  ++s.stats[0];++s.attempt;
  if(width!=s.width || batch!=s.batch || noise!=s.noise || lower!=-s.bound || upper!=s.bound ||
     res!=s.res || outscale!=s.outscale || asym!=s.asym || negative!=s.negative ||
     iterator.mapping!=s.mapping || !raw || !rng || !rows || !any || !scales || !iterator.output ||
     raw==iterator.output || rng==s.private_rng || s.queries!=s.attempt ||
     original_image!=s.native_image) {
    s.invalid=true;++s.stats[6];return 0;
  }
  cudaStream_t stream=s.stream;
  if(s.attempt==1){s.raw=raw;s.rng=rng;s.rows=rows;s.any=any;s.out=iterator.output;s.scales=scales;}
  if(s.raw!=raw||s.rng!=rng||s.rows!=rows||s.any!=any||s.out!=iterator.output||s.scales!=scales) {
    s.invalid=true;++s.stats[6];return 0;
  }
  if(s.audit_only||s.invalid)return 0;
  if(s.attempt<=2){++s.stats[4];return 0;}
  if(s.attempt>=s.terminal){++s.stats[3];return 0;}
  // Frozen1a source getOutBlocksBatch caps at2*SM blocks of512. The
  // mapped-paired path requires >=4elements perlogicalID; otherwise fallback.
  const size_t logical=s.private_bytes/48;
  if(!logical || width*batch/logical<4){s.invalid=true;++s.stats[6];return 0;}
  const size_t states=std::min(logical,width*batch);
  if(!logical || states>s.private_bytes/48){s.invalid=true;++s.stats[6];return 0;}
  const int threads=logical%1024==0?1024:512;
  if(logical%threads || threads<32 || threads>1024){s.invalid=true;++s.stats[6];return 0;}
  s.inside=true;
  cudaError_t e=cudaMemcpyAsync(s.private_rng,rng,states*48,cudaMemcpyDeviceToDevice,stream);
  if(e==cudaSuccess)e=static_cast<cudaError_t>(sout_flag_only(iterator.output,raw,scales,rows,any,
      s.private_rng,width,batch,noise,upper,res,outscale,asym,iterator.mapping,
      negative?4:0,logical/threads,threads,0,stream));
  if(e==cudaSuccess)e=cudaMemcpyAsync(s.host_any,any,sizeof(int),cudaMemcpyDeviceToHost,stream);
  if(e==cudaSuccess)e=cudaStreamSynchronize(stream);
  ++s.stats[7];
  if(e==cudaSuccess && *s.host_any!=0) {
    ++s.stats[8];
    e=cudaMemcpyAsync(rng,s.private_rng,states*48,cudaMemcpyDeviceToDevice,stream);
    if(e==cudaSuccess)++s.stats[1];
    s.inside=false;return e==cudaSuccess?1:-static_cast<int>(e);
  }
  // Probe found a returning attempt: RNG is still untouched. The original full
  // ADC must produce the returned output and its final RNG state from S.
  if(e==cudaSuccess)++s.stats[2];
  s.inside=false;return e==cudaSuccess?0:-static_cast<int>(e);
}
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
  scope.native_image=native_image;return 0;
}
extern "C" int sout_bm_flags_end(unsigned long long *stats,size_t count) {
  if(!scope.active||!stats||count!=9)return -1;
  std::memcpy(stats,scope.stats,sizeof(scope.stats));bool invalid=scope.invalid;
  scope=Scope{};return invalid?-1:0;
}
extern "C" void sout_bm_flags_host_abi(size_t *values) {
  if(values){values[0]=sizeof(Iterator);values[1]=alignof(Iterator);values[2]=sizeof(size_t);values[3]=sizeof(bool);}
}
// The native output-mapping callback supplies its actual stream/owner BEFORE
// the exported hoststub. Keep the original control callback and all its counts.
extern "C" const float *sout_output_mapping_query(const void *owner,size_t width,size_t batch,void *stream) {
  using Query=const float *(*)(const void*,size_t,size_t,void*);
  static Query original=reinterpret_cast<Query>(dlsym(RTLD_NEXT,"sout_output_mapping_query"));
  if(!original)throw std::runtime_error("Missing original outputmapping control");
  const float *mapping=original(owner,width,batch,stream);
  Scope &s=scope;
  if(s.active && mapping) {
    if(width!=s.width||batch!=s.batch||stream!=s.stream||mapping!=s.mapping||
       (s.owner && owner!=s.owner)){s.invalid=true;++s.stats[6];}
    else {s.owner=owner;++s.queries;}
  }
  return mapping;
}
// Exact exported frozen-native hoststub ABI. Original library uses a static
// private CUDArt, so a broad external cudaLaunchKernel hook cannot intercept it.
// GNU ELF GLOB_DAT relocation of this weak symbol is the supported entry.
extern "C" void sout_bm_mapped_stub(Iterator,const float*,size_t,size_t,const float*,int*,int*,
    float,float,float,float,float,bool,float,void*)
  asm("_ZN3RPU44kernelOutputBoundManagementBatchPairedMappedINS_24SoutMappedOutputIteratorEEEvT_PKfmmS4_PiS5_fffffbfP17curandStateXORWOW");
extern "C" void sout_bm_mapped_stub(Iterator output,const float *raw,size_t width,size_t batch,
    const float *scales,int *rows,int *any,float noise,float lower,float upper,float res,
    float outscale,bool negative,float asym,void *rng) {
  if(!original_stub) {
    Dl_info caller{},definition{};
    dladdr(__builtin_return_address(0),&caller);
    if(!caller.dli_fname||!std::strstr(caller.dli_fname,"rpu_base"))
      throw std::runtime_error("Unknown native mapped-stub caller");
    void *handle=dlopen(caller.dli_fname,RTLD_LAZY|RTLD_NOLOAD);
    original_stub=reinterpret_cast<Stub>(handle?dlsym(handle,STUB_SYMBOL):nullptr);
    if(!original_stub||!dladdr(reinterpret_cast<void*>(original_stub),&definition)||
       !definition.dli_fname||std::strcmp(definition.dli_fname,caller.dli_fname))
      throw std::runtime_error("Cannot resolve original private mapped hoststub");
    original_image=definition.dli_fname;
  }
  int result=0;
  if(scope.active)result=try_flags(output,raw,width,batch,scales,rows,any,
      noise,lower,upper,res,outscale,negative,asym,rng);
  if(result==0) {
    original_stub(output,raw,width,batch,scales,rows,any,noise,lower,upper,res,outscale,negative,asym,rng);
    return;
  }
  // Consume the original private CUDArt's pending launch configuration through
  // its own originalstub. Width1/batch0 makes divisor1, totalstates0 and no
  // output/flags/RNG accesses in the preserved kernel. Never pop private TLS
  // through a different CUDArt registry. The noop launch cost remains in scope.
  original_stub(output,raw,1,0,scales,rows,any,noise,lower,upper,res,outscale,negative,asym,rng);
  if(result<0)throw std::runtime_error("Discarded-BM flag primitive CUDA failure");
}
