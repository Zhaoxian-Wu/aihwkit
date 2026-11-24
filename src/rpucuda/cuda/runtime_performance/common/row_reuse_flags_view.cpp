// Default-off research scope. First/dense matrices retain original SGEMM.
// Sparse changed rows overwrite only their own raw output rows. Original
// pinned1a BM output kernels read raw C through const input; input BM only
// changes B. Exact raw retention/output/RNG gates precede any training use.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <cstring>
#include <cstddef>
extern "C" int sout_raw_bits_compare(const float*,const float*,size_t,unsigned long long*,void*);
extern "C" int sout_head_changed_rows(void*,const void*,int*,int*,size_t,int,void*);
extern "C" int sout_head_rows_tiled(const float*,const float*,float*,const int*,size_t,size_t,size_t,int,int,void*);
namespace {
using Sgemm=cublasStatus_t(*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,
    const float*,const float*,int,const float*,int,const float*,float*,int);
struct Scope {
  bool active=false,disabled=false;size_t width=0,batch=0;int features=0;
  void *stream=nullptr;float *snapshot=nullptr;int *rows=nullptr,*count=nullptr,*host_count=nullptr;
  const float *expected_w=nullptr,*w=nullptr,*x=nullptr;float *y=nullptr;const char *image=nullptr;
  float *reference=nullptr;unsigned long long *bad=nullptr,*host_bad=nullptr;
  unsigned long long audit_gemms=0,audit_values=0,audit_mismatches=0;
  void *handle=nullptr;int math=-1,pointer=-1,atomics=-1,version=-1;
  unsigned long long seen=0,original=0,subset=0,unchanged=0,unsupported=0,errors=0,total_changed=0,changed[64]{};
};
thread_local Scope scope;
void *blas12(){static void *p=dlopen("libcublas.so.12",RTLD_LAZY|RTLD_NOLOAD);return p;}
Sgemm sparse(){
  static void *p=dlopen("/home/zw868/Desktop/analog-transformer/outputs/2026-10-31-llama-sout-performance/candidate-native-sm103-v10/libsout_paired_v10.so",RTLD_LAZY|RTLD_NOLOAD);
  static auto f=p?reinterpret_cast<Sgemm>(dlsym(p,"sout_sparse_sgemm")):nullptr;return f;
}
Sgemm torch_blas(){
  static void *p=dlopen("libcublas.so.13",RTLD_LAZY|RTLD_NOLOAD);
  static auto f=p?reinterpret_cast<Sgemm>(dlsym(p,"cublasSgemm_v2")):nullptr;return f;
}
bool info(cublasHandle_t h,void *&stream,int &math,int &pointer,int &atomics,int &version){
  using Stream=cublasStatus_t(*)(cublasHandle_t,cudaStream_t*);
  using Math=cublasStatus_t(*)(cublasHandle_t,cublasMath_t*);
  using Pointer=cublasStatus_t(*)(cublasHandle_t,cublasPointerMode_t*);
  using Atomics=cublasStatus_t(*)(cublasHandle_t,cublasAtomicsMode_t*);
  using Version=cublasStatus_t(*)(cublasHandle_t,int*);
  auto p=blas12();if(!p)return false;
  static auto gs=reinterpret_cast<Stream>(dlsym(p,"cublasGetStream_v2"));
  static auto gm=reinterpret_cast<Math>(dlsym(p,"cublasGetMathMode"));
  static auto gp=reinterpret_cast<Pointer>(dlsym(p,"cublasGetPointerMode_v2"));
  static auto ga=reinterpret_cast<Atomics>(dlsym(p,"cublasGetAtomicsMode"));
  static auto gv=reinterpret_cast<Version>(dlsym(p,"cublasGetVersion_v2"));
  cudaStream_t st;cublasMath_t m;cublasPointerMode_t pm;cublasAtomicsMode_t am;
  if(!gs||!gm||!gp||!ga||!gv||gs(h,&st)||gm(h,&m)||gp(h,&pm)||ga(h,&am)||gv(h,&version))return false;
  stream=st;math=m;pointer=pm;atomics=am;return true;
}
}
extern "C" const char *sout_row_reuse_blas_path(int which){
  void *p=which?dlopen("libcublasLt.so.12",RTLD_LAZY|RTLD_NOLOAD):blas12();
  void *f=p?dlsym(p,which?"cublasLtMatmul":"cublasSgemm_v2"):nullptr;Dl_info d{};
  return f&&dladdr(f,&d)?d.dli_fname:nullptr;
}
extern "C" int sout_row_reuse_begin(size_t width,size_t batch,int features,void *stream,
    float *snapshot,int *rows,int *count,int *host_count,const float *expected_w,const char *image,float *reference,unsigned long long *bad,unsigned long long *host_bad){
  if(scope.active||width!=128256||!batch||(features!=128&&features!=256)||
      !snapshot||!rows||!count||!host_count||!expected_w||!image||!sparse()||
      ((reference||bad||host_bad)&&(!reference||!bad||!host_bad)))return -1;
  scope=Scope{};scope.active=true;scope.width=width;scope.batch=batch;scope.features=features;
  scope.stream=stream;scope.snapshot=snapshot;scope.rows=rows;scope.count=count;
  scope.host_count=host_count;scope.expected_w=expected_w;scope.image=image;
  scope.reference=reference;scope.bad=bad;scope.host_bad=host_bad;return 0;
}
extern "C" int sout_row_reuse_end(unsigned long long *out,size_t capacity){
  if(!scope.active||!out||capacity<78)return -1;
  out[0]=scope.seen;out[1]=scope.original;out[2]=scope.subset;out[3]=scope.unchanged;
  out[4]=scope.unsupported;out[5]=scope.errors;out[6]=scope.total_changed;
  out[7]=scope.math;out[8]=scope.pointer;out[9]=scope.atomics;out[10]=scope.version;
  for(unsigned i=0;i<64;++i)out[11+i]=scope.changed[i];
  out[75]=scope.audit_gemms;out[76]=scope.audit_values;out[77]=scope.audit_mismatches;
  scope=Scope{};return 0;
}
extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t h,cublasOperation_t ta,cublasOperation_t tb,
    int m,int n,int k,const float *alpha,const float *a,int lda,const float *b,int ldb,
    const float *beta,float *c,int ldc){
  Dl_info caller{};
  bool native=dladdr(__builtin_return_address(0),&caller)&&caller.dli_fname&&std::strstr(caller.dli_fname,"rpu_base");
  auto original=native?sparse():torch_blas();if(!original)return CUBLAS_STATUS_INTERNAL_ERROR;
  auto &s=scope;
  if(!native||!s.active||ta!=CUBLAS_OP_N||tb!=CUBLAS_OP_N||m!=s.width||n!=s.batch||
      k!=s.features||lda!=m||ldb!=k||ldc!=m)
    return original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
  void *stream=nullptr;int math=-1,pointer=-1,atomics=-1,version=-1;
  bool valid=!s.disabled&&std::strcmp(caller.dli_fname,s.image)==0&&a==s.expected_w&&
      info(h,stream,math,pointer,atomics,version)&&stream==s.stream&&math==0&&pointer==0&&atomics==0&&version==120804&&
      alpha&&beta&&*alpha==1.f&&*beta==0.f&&s.seen<64;
  if(s.seen)valid=valid&&a==s.w&&b==s.x&&c==s.y&&h==s.handle;
  if(!valid){s.disabled=true;++s.unsupported;return original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);}
  auto st=static_cast<cudaStream_t>(stream);int changed=n,error=0;cublasStatus_t status=CUBLAS_STATUS_SUCCESS;
  if(!s.seen){
    status=original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);++s.original;
    if(status!=CUBLAS_STATUS_SUCCESS)return status;
    error=cudaMemcpyAsync(s.snapshot,b,static_cast<size_t>(n)*k*sizeof(float),cudaMemcpyDeviceToDevice,st);
    s.w=a;s.x=b;s.y=c;s.handle=h;s.math=math;s.pointer=pointer;s.atomics=atomics;s.version=version;
  }else{
    error=sout_head_changed_rows(s.snapshot,b,s.rows,s.count,n,k,stream);
    if(!error)error=cudaMemcpyAsync(s.host_count,s.count,sizeof(int),cudaMemcpyDeviceToHost,st);
    if(!error)error=cudaStreamSynchronize(st);
    if(!error)changed=*s.host_count;
    if(changed<0||changed>n)error=cudaErrorInvalidValue;
    if(!error){
      if(!changed)++s.unchanged;
      else if(changed<=4096){
        error=sout_head_rows_tiled(a,b,c,s.rows,m,n,changed,k,8,stream);++s.subset;
      }else{
        status=original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);++s.original;
      }
    }
  }
  // Audit only: compare the replaced matrix to the original cuBLAS on the
  // same A/B/handle/stream. This extra GPU work is excluded from speed claims.
  if(!error&&status==CUBLAS_STATUS_SUCCESS&&s.reference&&s.seen&&changed<=4096){
    status=original(h,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,s.reference,ldc);++s.audit_gemms;
    if(status!=CUBLAS_STATUS_SUCCESS)return status;
    error=sout_raw_bits_compare(c,s.reference,static_cast<size_t>(m)*n,s.bad,stream);
    if(!error)error=cudaMemcpyAsync(s.host_bad,s.bad,sizeof(unsigned long long),cudaMemcpyDeviceToHost,st);
    if(!error)error=cudaStreamSynchronize(st);
    if(!error){s.audit_values+=static_cast<unsigned long long>(m)*n;s.audit_mismatches+=*s.host_bad;}
  }
  if(error){++s.errors;return CUBLAS_STATUS_EXECUTION_FAILED;}
  s.changed[s.seen]=changed;s.total_changed+=changed;++s.seen;return status;
}

// Read-only witness for a successful subset/unchanged native head MVM.
// A first or dense original GEMM intentionally supplies no incremental proof.
extern "C" int sout_row_reuse_flags_view(const float *raw,size_t width,size_t batch,
    void *stream,const int **rows,int *changed,unsigned long long *round) {
  if(!rows||!changed||!round)return -1;
  *rows=nullptr;*changed=-1;*round=0;const auto &s=scope;
  if(!s.active||s.disabled||s.unsupported||s.errors||s.audit_mismatches||
     !s.seen||s.seen>64||raw!=s.y||width!=s.width||batch!=s.batch||stream!=s.stream||
     !s.handle||s.math!=0||s.pointer!=0||s.atomics!=0||s.version!=120804)return 0;
  *round=s.seen;
  if(s.seen==1||s.changed[s.seen-1]>4096)return 0;
  *changed=static_cast<int>(s.changed[s.seen-1]);*rows=*changed?s.rows:nullptr;return 1;
}
