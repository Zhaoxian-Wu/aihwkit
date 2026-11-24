// Isolated, default-off, frozen-native-only BM discarded-output adapter.
// No AIHWKit source is edited. CUDA12 native and CUDA13 Torch launches retain
// their own runtime registry. Unsupported launches run the original kernel.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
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
  std::string native_image;
};
thread_local Scope scope;
struct Runtime {
  Launch launch=nullptr;Name name=nullptr;Param param=nullptr;
  void load(int major) {
    if(launch)return;
    void *h=dlopen(major==12?"libcudart.so.12":"libcudart.so.13",RTLD_LAZY|RTLD_NOLOAD);
    if(!h)return;
    launch=reinterpret_cast<Launch>(dlsym(h,"cudaLaunchKernel"));
    name=reinterpret_cast<Name>(dlsym(h,"cudaFuncGetName"));
    param=reinterpret_cast<Param>(dlsym(h,"cudaFuncGetParamInfo"));
  }
};
thread_local Runtime runtime12,runtime13;
thread_local std::unordered_map<const void*,int> native_kinds;
thread_local size_t last_offsets[15]{},last_sizes[15]{};
int classify(const void *f) {
  auto found=native_kinds.find(f);if(found!=native_kinds.end())return found->second;
  const char *name=nullptr;int kind=0;
  if(runtime12.name && runtime12.name(&name,f)==cudaSuccess && name &&
     std::strstr(name,"kernelOutputBoundManagementBatchPairedMapped") &&
     std::strstr(name,"SoutMappedOutputIterator")) {
    const size_t sizes[]={16,8,8,8,8,8,8,4,4,4,4,4,1,4,8};
    const size_t offsets[]={0,16,24,32,40,48,56,64,68,72,76,80,84,88,96};
    kind=1;
    for(size_t i=0;i<15;++i) {
      if(!runtime12.param || runtime12.param(f,i,&last_offsets[i],&last_sizes[i])!=cudaSuccess ||
         last_offsets[i]!=offsets[i] || last_sizes[i]!=sizes[i])kind=-1;
    }
  }
  native_kinds[f]=kind;return kind;
}
template<class T>T arg(void **args,size_t i){T value;std::memcpy(&value,args[i],sizeof(T));return value;}
int try_flags(const void *function,dim3 grid,dim3 block,void **args,size_t shared,cudaStream_t stream) {
  Scope &s=scope;int kind=classify(function);
  if(!kind)return 0;
  if(kind<0){++s.stats[5];return 0;}
  ++s.stats[0];++s.attempt;
  const auto iterator=arg<Iterator>(args,0);const float *raw=arg<const float*>(args,1);
  const size_t width=arg<size_t>(args,2),batch=arg<size_t>(args,3);
  const float *scales=arg<const float*>(args,4);int *rows=arg<int*>(args,5),*any=arg<int*>(args,6);
  const float noise=arg<float>(args,7),lower=arg<float>(args,8),upper=arg<float>(args,9);
  const float res=arg<float>(args,10),outscale=arg<float>(args,11),asym=arg<float>(args,13);
  const bool negative=arg<bool>(args,12);void *rng=arg<void*>(args,14);
  if(width!=s.width || batch!=s.batch || noise!=s.noise || lower!=-s.bound || upper!=s.bound ||
     res!=s.res || outscale!=s.outscale || asym!=s.asym || negative!=s.negative ||
     iterator.mapping!=s.mapping || stream!=s.stream || shared || grid.y!=1 || grid.z!=1 ||
     block.y!=1 || block.z!=1 || !raw || !rng || !rows || !any || !scales || !iterator.output ||
     raw==iterator.output || rng==s.private_rng) {
    s.invalid=true;++s.stats[6];return 0;
  }
  if(s.attempt==1){s.raw=raw;s.rng=rng;s.rows=rows;s.any=any;s.out=iterator.output;s.scales=scales;}
  if(s.raw!=raw||s.rng!=rng||s.rows!=rows||s.any!=any||s.out!=iterator.output||s.scales!=scales) {
    s.invalid=true;++s.stats[6];return 0;
  }
  if(s.audit_only||s.invalid)return 0;
  if(s.attempt<=2){++s.stats[4];return 0;}
  if(s.attempt>=s.terminal){++s.stats[3];return 0;}
  const size_t logical=static_cast<size_t>(grid.x)*block.x;
  const size_t states=std::min(logical,width*batch);
  if(!logical || states>s.private_bytes/48){s.invalid=true;++s.stats[6];return 0;}
  const int threads=logical%1024==0?1024:static_cast<int>(block.x);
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
extern "C" void sout_bm_flags_last_abi(size_t *offsets,size_t *sizes) {
  if(offsets&&sizes){std::memcpy(offsets,last_offsets,sizeof(last_offsets));std::memcpy(sizes,last_sizes,sizeof(last_sizes));}
}
extern "C" cudaError_t cudaLaunchKernel(const void *function,dim3 grid,dim3 block,
    void **arguments,size_t shared,cudaStream_t stream) {
  // A host stub belongs to its defining image. CUDA12 native/this new library
  // and CUDA13 Torch cannot share runtime function registries.
  Dl_info owner{},caller{};dladdr(function,&owner);dladdr(__builtin_return_address(0),&caller);
  const auto is12=[](const char *n){return n&&(std::strstr(n,"rpu_base")||
      std::strstr(n,"libsout_bm_flags_v24")||std::strstr(n,"libsout_flag_only_v24")||
      std::strstr(n,"cublas.so.12")||std::strstr(n,"cublasLt.so.12"));};
  const bool cuda12=is12(owner.dli_fname)||is12(caller.dli_fname);
  Runtime &runtime=cuda12?runtime12:runtime13;runtime.load(cuda12?12:13);
  if(!runtime.launch)return cudaErrorNotSupported;
  if(cuda12 && scope.active && !scope.inside && owner.dli_fname &&
     scope.native_image==owner.dli_fname) {
    const int result=try_flags(function,grid,block,arguments,shared,stream);
    if(result>0)return cudaSuccess;
    if(result<0)return static_cast<cudaError_t>(-result);
  }
  return runtime.launch(function,grid,block,arguments,shared,stream);
}
