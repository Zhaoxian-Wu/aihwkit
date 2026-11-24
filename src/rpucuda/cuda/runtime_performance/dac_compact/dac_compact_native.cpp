// Interpose the qualified event-pool entry, leaving the original e312 native
// wrapper byte-identical. It still observes every original BM/NM/DAC attempt.
// Only an explicitly scoped, full-shape request may defer its dense DAC store.
// The next native GEMM consumes compact data or FIRST materializes the exact
// saved original DAC request. No uninitialized dense B reaches original GEMM.
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <cstring>
#include <string>
#include "dac_compact_native.hpp"
#define DAC_ARGS float* output,const RPU::SoutPreparedHeadView* view,const float* nm, \
 float bound,float res,float asym,int blocks,int threads,int variant,int audit, \
 unsigned long long* stats,void* stream
#define DAC_VALUES output,view,nm,bound,res,asym,blocks,threads,variant,audit,stats,stream
extern "C" int sout_dac_compact_run(const RPU::SoutPreparedHeadView*,const float*,void*,size_t,
 int*,float*,size_t,unsigned*,unsigned*,unsigned*,size_t,float,float,float,int,int,unsigned long long*,void*);
extern "C" int sout_dac_compact_transpose(const float*,float*,unsigned*,int,void*);
extern "C" int sout_dac_compact_dot(const float*,const int*,const float*,const unsigned*,unsigned*,float*,size_t,int,void*);
extern "C" int sout_raw_bits_compare(const float*,const float*,size_t,unsigned long long*,void*);
extern "C" int sout_dac_density_count(const float*,size_t,size_t,unsigned*,unsigned*,unsigned*,void*);
namespace {
using namespace sout_dac_compact_native;
using Pool=int(*)(DAC_ARGS);
using Gemm=decltype(&cublasSgemm_v2);
Pool original_pool(){static auto p=reinterpret_cast<Pool>(dlsym(RTLD_NEXT,"sout_prepared_dac_pool_run"));return p;}
void* paired_image(){static void* p=dlopen("/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-native-sm103-v10/libsout_paired_v10.so",RTLD_LAZY|RTLD_NOLOAD);return p;}
Gemm native_gemm(){static auto p=reinterpret_cast<Gemm>(paired_image()?dlsym(paired_image(),"sout_sparse_sgemm"):nullptr);return p;}
Gemm next_gemm(){static auto p=reinterpret_cast<Gemm>(dlsym(RTLD_NEXT,"cublasSgemm_v2"));return p;}
using Info=int(*)(void*,int*,void**);
// This is the unchanged qualified CUDA12 getter; no private handle is created.
Info handle_info(){static auto p=reinterpret_cast<Info>(dlsym(RTLD_DEFAULT,"sout_backward_row_blas_info"));return p;}
struct Request {
 float* output=nullptr;RPU::SoutPreparedHeadView view{};const float* nm=nullptr;
 float bound=0,res=0,asym=0;int blocks=0,threads=0,variant=0;
};
struct Scope {
 bool active=false;int device=-1,error=0;Config c{};Flow flow{};Request request{};
 std::string native_image,event_image;
 unsigned long long entries=0,declines=0,seen=0,other_native=0,flag_bits=0,rejected=0;
 unsigned long long audit_calls=0,audit_elements=0,audit_bad=0,transposes=0;
 unsigned long long density_calls=0,density_bad_counts=0;
 int info[4]{-1,-1,-1,-1};
};
thread_local Scope scope;
int fill_dense() {
 auto& s=scope;auto& r=s.request;
 auto p=original_pool();if(!p)return Decline;
 return p(r.output,&r.view,r.nm,r.bound,r.res,r.asym,r.blocks,r.threads,r.variant,0,nullptr,s.c.stream);
}
int audit_density_counts() {
 auto& s=scope;if(!s.c.audit)return 0;
 // Reuse the now-disposable Torch-owned shadow output (40MiB) for the three
 // qualified density columns (<1MiB). Never borrow native memory after GEMM.
 auto* rows=reinterpret_cast<unsigned*>(s.c.reference);
 const auto stream=static_cast<cudaStream_t>(s.c.stream);
 int e=sout_dac_density_count(s.request.output,Width,Batch,rows,rows+Batch,rows+2*Batch,s.c.stream);
 if(!e)e=cudaMemsetAsync(s.c.bad,0,16,stream);
 if(!e)e=sout_raw_bits_compare(reinterpret_cast<const float*>(s.c.counts),
     reinterpret_cast<const float*>(rows),Batch,s.c.bad,s.c.stream);
 if(!e)e=cudaMemcpyAsync(s.c.host_bad,s.c.bad,16,cudaMemcpyDeviceToHost,stream);
 if(!e)e=cudaStreamSynchronize(stream);
 if(!e){++s.density_calls;s.density_bad_counts+=s.c.host_bad[0];}
 return e;
}
bool device_span(const void* p,int device,bool host=false) {
 cudaPointerAttributes a{};const int e=cudaPointerGetAttributes(&a,p);
 return !e&&(host?a.type==cudaMemoryTypeHost:(a.type==cudaMemoryTypeDevice&&a.device==device));
}
int fatal(int e){scope.error=e?e:Decline;scope.flow.fail();return scope.error;}
}
extern "C" size_t sout_dac_compact_native_config_bytes(){return sizeof(Config);}
extern "C" int sout_dac_compact_native_active(){return scope.active;}
extern "C" int sout_dac_compact_native_metadata_valid(const Config* c){return c&&valid(*c);}
extern "C" int sout_dac_compact_native_begin(const Config* config) {
 if(scope.active||!config||!valid(*config))return Decline;
 const auto& c=*config;
 if(!std::strstr(c.native_image,"rpu_base")||!std::strstr(c.event_image,"dac_event_native")||
    !original_pool()||!native_gemm()||!handle_info())return Decline;
 int device=-1;int e=cudaGetDevice(&device);if(e)return e;
 cudaStreamCaptureStatus capture;e=cudaStreamIsCapturing(static_cast<cudaStream_t>(c.stream),&capture);if(e)return e;
 if(capture!=cudaStreamCaptureStatusNone)return Decline;
 const void* gpu[]={c.errors,c.weights,c.rows,c.indices,c.values,c.counts,c.row_flags,c.flags,c.wt};
 for(auto p:gpu)if(!device_span(p,device))return Decline;
 if(!device_span(c.host_flags,device,true))return Decline;
 if(c.audit&&(!device_span(c.reference,device)||!device_span(c.bad,device)||!device_span(c.host_bad,device,true)))return Decline;
 scope=Scope{};scope.c=c;scope.device=device;scope.native_image=c.native_image;scope.event_image=c.event_image;
 // Config string pointers are replaced by owned copies; tensor pointers live
 // only until the synchronized scope end on this same actual read thread.
 scope.c.native_image=nullptr;scope.c.event_image=nullptr;scope.active=true;return 0;
}
extern "C" int sout_dac_compact_native_end(unsigned long long* out,size_t n) {
 auto& s=scope;if(!s.active||!out||n!=32)return Decline;
 int device=-1;const int query=cudaGetDevice(&device);
 const int select=(!query&&device!=s.device)?cudaSetDevice(s.device):0;
 const int sync=(!query&&!select)?cudaStreamSynchronize(static_cast<cudaStream_t>(s.c.stream)):0;
 const int restore=(!query&&!select&&device!=s.device)?cudaSetDevice(device):0;
 s.flow.close();
 const int error=s.error?s.error:(query?query:(select?select:(sync?sync:(restore?restore:
   ((device!=s.device||!s.flow.balanced())?Decline:0)))));
 std::memset(out,0,n*sizeof(*out));
 out[0]=s.entries;out[1]=s.declines;out[2]=s.flow.packed;out[3]=s.flow.fast;out[4]=s.flow.fallback;
 out[5]=s.seen;out[6]=s.rejected;out[7]=s.other_native;out[8]=s.flag_bits;out[9]=s.audit_calls;
 out[10]=s.audit_elements;out[11]=s.audit_bad;out[12]=s.transposes;
 for(unsigned i=0;i<4;++i)out[13+i]=static_cast<unsigned>(s.info[i]);
 out[17]=s.flow.orphans;out[18]=s.flow.pending;out[19]=s.flow.failed;out[20]=static_cast<unsigned>(error);
 out[21]=s.device;out[22]=s.c.width;out[23]=s.c.batch;out[24]=s.c.features;
 out[25]=s.density_calls;out[26]=s.density_bad_counts;
 // An unmatched pending request is a failed qualification. Never dereference
 // its borrowed view after the original native read has returned.
 s=Scope{};return error;
}
extern "C" int sout_prepared_dac_pool_run(DAC_ARGS) {
 auto p=original_pool();if(!p)return Decline;
 auto& s=scope;if(!s.active)return p(DAC_VALUES);
 ++s.entries;
 auto decline=[&](){++s.declines;return p(DAC_VALUES);};
 if(s.error)return s.error;
 // A second DAC before consuming the first implies an unsupported call order.
 if(s.flow.pending)return fatal(Decline);
 Dl_info caller{};
 if(!dladdr(__builtin_return_address(0),&caller)||!caller.dli_fname||caller.dli_fname!=s.event_image||
    !view||view->errors!=s.c.errors||view->width!=Width||view->batch!=Batch||view->channels!=1||
    stream!=s.c.stream||variant!=s.c.variant||audit||stats||threads!=512||blocks<1||blocks>65535)return decline();
 int device=-1;int e=cudaGetDevice(&device);if(e)return fatal(e);if(device!=s.device)return fatal(Decline);
 // Validate the eventual dense destination against every compact mutable span.
 // The core independently validates all its outputs against the live view/NM.
 const sout_dac_compact::Span dense{uintptr_t(output),Width*Batch*4};
 if(!sout_dac_compact::valid_span(dense,16))return decline();
 const sout_dac_compact::Span buffers[]={{uintptr_t(s.c.rows),Batch*32},
   {uintptr_t(s.c.indices),Batch*Capacity*4},{uintptr_t(s.c.values),Batch*Capacity*4},
   {uintptr_t(s.c.counts),Batch*4},{uintptr_t(s.c.row_flags),Batch*4},{uintptr_t(s.c.flags),4},
   {uintptr_t(s.c.wt),Width*Features*4},{uintptr_t(s.c.reference),s.c.audit?Batch*Features*4:0}};
 for(auto b:buffers)if(b.bytes&&!sout_dac_compact::disjoint(dense,b))return decline();
 const sout_dac_compact::Span live_inputs[]={{uintptr_t(view->errors),Width*Batch*4},
   {uintptr_t(view->scales),Batch*4},{uintptr_t(view->active),Batch},
   {uintptr_t(view->mapping),4},{uintptr_t(nm),Batch*4}};
 const size_t live_align[]={16,4,1,4,4};
 for(unsigned i=0;i<5;++i) {
   if(!sout_dac_compact::valid_span(live_inputs[i],live_align[i]))return decline();
   if(!sout_dac_compact::disjoint(dense,live_inputs[i]))return decline();
   for(auto b:buffers)if(b.bytes&&!sout_dac_compact::disjoint(b,live_inputs[i]))return decline();
 }
 e=sout_dac_compact_run(view,nm,s.c.rows,Batch*32,s.c.indices,s.c.values,Batch*Capacity,
   s.c.counts,s.c.row_flags,s.c.flags,Batch,bound,res,asym,variant,0,nullptr,stream);
 if(e==Decline)return decline();if(e)return fatal(e);
 s.request={output,*view,nm,bound,res,asym,blocks,threads,variant};
 if(!s.flow.pack())return fatal(Decline);
 return 0;
}
extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t h,cublasOperation_t ta,cublasOperation_t tb,
 int m,int n,int k,const float* alpha,const float* a,int lda,const float* b,int ldb,
 const float* beta,float* c,int ldc) {
 Dl_info caller{};const bool native=dladdr(__builtin_return_address(0),&caller)&&
   caller.dli_fname&&std::strstr(caller.dli_fname,"rpu_base");
 auto next=next_gemm();if(!next)return CUBLAS_STATUS_INTERNAL_ERROR;
 auto& s=scope;
 // A normal C++ forwarding call changes __builtin_return_address(0) observed
 // by the existing row-reuse/paired interposers. MUSTTAIL is a compiler-checked
 // requirement: all 14 arguments and the ORIGINAL caller return PC survive.
 // GCC must not compile this source silently without that guarantee.
 #ifndef __clang__
 #error Native compact passthrough requires compiler-checked musttail
 #endif
 if(!s.active||!native) {
   [[clang::musttail]] return next(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
 }
 if(s.error)return CUBLAS_STATUS_EXECUTION_FAILED;
 if(!s.flow.pending){++s.other_native;
   [[clang::musttail]] return next(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
 }
 ++s.seen;
 bool accepted=true;
 // Caller identity establishes this is the pinned native1a CUDA12 handle,
 // before querying it. Torch's CUDA13 handles never reach the CUDA12 getter.
 if(caller.dli_fname!=s.native_image||ta!=CUBLAS_OP_T||tb!=CUBLAS_OP_N||m!=Features||n!=Batch||
    k!=Width||lda!=k||ldb!=k||ldc!=m||a!=s.c.weights||b!=s.request.output||!c){++s.rejected;accepted=false;}
 int device=-1;int e=cudaGetDevice(&device);if(e||device!=s.device){fatal(e?e:Decline);return CUBLAS_STATUS_EXECUTION_FAILED;}
 void* stream=nullptr;const auto info=handle_info();
 if(accepted&&(!info||info(h,s.info,&stream)||stream!=s.c.stream||s.info[0]!=0||s.info[1]!=0||s.info[2]!=0||s.info[3]!=120804||
    !alpha||!beta||*alpha!=1.f||*beta!=0.f)){++s.rejected;accepted=false;}
 if(accepted) {
   e=sout_dac_compact_transpose(a,s.c.wt,s.c.flags,Features,stream);
   if(e==Decline){++s.rejected;accepted=false;}
   else {
     ++s.transposes;
     if(!e)e=cudaMemcpyAsync(s.c.host_flags,s.c.flags,4,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
     if(!e)e=cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
     if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
     s.flag_bits|=*s.c.host_flags;accepted=*s.c.host_flags==0;
   }
 }
 if(accepted) {
   e=sout_dac_compact_dot(s.c.wt,s.c.indices,s.c.values,s.c.counts,s.c.flags,c,Batch,Features,stream);
   if(e==Decline){++s.rejected;accepted=false;}
   else if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
 }
 if(!accepted) {
   e=fill_dense();if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
   e=audit_density_counts();if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
   if(!s.flow.consume(false)){fatal(Decline);return CUBLAS_STATUS_EXECUTION_FAILED;}
   [[clang::musttail]] return next(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
 }
 if(!s.flow.consume(true)){fatal(Decline);return CUBLAS_STATUS_EXECUTION_FAILED;}
 if(s.c.audit) {
   // Audit uses the actual original handle and original saved DAC request.
   // It consumes no RNG, and its cost is never included in a speed claim.
   e=fill_dense();if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
   // Only this accepted OP_T/N backward shadow bypasses the forward-only
   // row-reuse wrapper. Default-off, unsupported and fallback paths tailchain.
   const auto original=native_gemm();if(!original){fatal(Decline);return CUBLAS_STATUS_INTERNAL_ERROR;}
   const auto status=original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,s.c.reference,ldc);
   if(status!=CUBLAS_STATUS_SUCCESS){fatal(int(status));return status;}
   e=cudaMemsetAsync(s.c.bad,0,16,static_cast<cudaStream_t>(stream));
   if(!e)e=sout_raw_bits_compare(c,s.c.reference,Batch*Features,s.c.bad,stream);
   if(!e)e=cudaMemcpyAsync(s.c.host_bad,s.c.bad,16,cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream));
   if(!e)e=cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
   if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
   ++s.audit_calls;s.audit_elements+=Batch*Features;s.audit_bad+=s.c.host_bad[0];
   if(s.c.host_bad[0]){fatal(Decline);return CUBLAS_STATUS_EXECUTION_FAILED;}
   e=audit_density_counts();if(e){fatal(e);return CUBLAS_STATUS_EXECUTION_FAILED;}
 }
 return CUBLAS_STATUS_SUCCESS;
}
