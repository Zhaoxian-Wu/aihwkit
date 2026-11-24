// Standalone component only; no native interposition or model hook.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include "prepared_dac_native_math.cuh"
namespace sout_prepared_dac_interval {
constexpr int DECLINE=-777;
struct alignas(16) Constants {float l2,nm,mapping,threshold,il2,inm,ires;unsigned flags;};
static_assert(sizeof(Constants)==32);
struct Plan {size_t width,batch;Constants* rows=nullptr;bool bound=false,busy=false;cudaStream_t stream=nullptr;std::thread::id creator;};
enum Flags:unsigned{ACTIVE=1,ZERO=2,HEALTHY=4,CERTIFICATE=8};
__global__ void prepare(Constants* rows,RPU::SoutPreparedHeadView view,const float* scales,float bl,float bu,float res){
  const size_t row=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(row>=view.batch)return;
  Constants c{};c.l2=view.scales[row];c.nm=scales[row];c.mapping=view.mapping[0];const float am=fabsf(c.mapping);
  const bool active=view.active[row];if(active)c.flags|=ACTIVE;
  const bool zero=isfinite(c.mapping)&&isfinite(res)&&bl<=0.f&&bu>=0.f;if(zero)c.flags|=ZERO;
  const bool healthy=zero&&res>=0x1p-30f&&res<=0x1p30f&&am>=0x1p-30f&&am<=0x1p30f&&
      c.l2>=0x1p-30f&&c.l2<=0x1p30f&&c.nm>=0x1p-30f&&c.nm<=0x1p30f;
  if(active&&healthy){c.flags|=HEALTHY;c.threshold=__fdiv_rn(__fmul_rn(__fmul_rn(__fmul_rn(c.l2,c.nm),res),.49f),am);}
  const bool cert=active&&isfinite(c.l2)&&isfinite(c.nm)&&isfinite(am)&&
      c.l2>=0x1p-30f&&c.l2<=0x1p30f&&c.nm>=0x1p-16f&&c.nm<=0x1p16f&&
      am>=0x1p-16f&&am<=1.f&&res>=0x1p-16f&&res<=0x1p8f;
  if(cert){c.flags|=CERTIFICATE;c.il2=__fdiv_rn(1.f,c.l2);c.inm=__fdiv_rn(1.f,c.nm);c.ires=__fdiv_rn(1.f,res);}
  rows[row]=c;
}
__device__ __forceinline__ float from_scaled(float value,float res,float bl,float bu){
  value=__fmul_rn(res,RPU_ROUNDFUN(value));
  value=value>bu?bu:value;value=value<bl?bl:value;return value;
}
__device__ __forceinline__ bool certificate(float input,const Constants&c,float res,float bl,float bu,float&out){
  const float a=fabsf(input);
  if(!(c.flags&CERTIFICATE)||!isfinite(a)||a<0x1p-50f||a>0x1p30f)return false;
  const float center=__fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(input,c.il2),c.mapping),c.inm),c.ires);
  const float error=__fmul_ru(fabsf(center),0x1p-20f);
  const float lo=__fsub_rd(center,error),hi=__fadd_ru(center,error);
  const float low=from_scaled(lo,res,bl,bu),high=from_scaled(hi,res,bl,bu);
  if(__float_as_uint(low)!=__float_as_uint(high))return false;
  out=low;return true;
}
template<bool Certify,bool Audit>
__global__ void convert(float* output,RPU::SoutPreparedHeadView view,const Constants* rows,float bu,float res,unsigned long long* counts){
  const size_t groups_per_row=view.width/4,total=groups_per_row*view.batch;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x,tid=static_cast<size_t>(blockDim.x)*blockIdx.x+threadIdx.x;
  IncrementalBatchIndex batch_index(tid,stride,groups_per_row,view.batch,false,true);
  unsigned long long zeros=0,certified=0,fallback=0,uncertain=0;
  for(size_t index=tid;index<total;index+=stride){
    const size_t row=batch_index.next(index);const Constants c=rows[row];const bool active=c.flags&ACTIVE;
    const float4 packed=reinterpret_cast<const float4*>(view.errors)[index];float values[4]={packed.x,packed.y,packed.z,packed.w};
    bool all_zero=(c.flags&ZERO)&&!active;
    if(c.flags&HEALTHY){all_zero=true;
      #pragma unroll
      for(int lane=0;lane<4;++lane)all_zero=all_zero&&fabsf(values[lane])<=c.threshold;
    }
    if(all_zero){
      #pragma unroll
      for(int lane=0;lane<4;++lane){const unsigned sign=(active?__float_as_uint(values[lane]):0u)^__float_as_uint(c.mapping);values[lane]=__uint_as_float(sign&0x80000000u);}
      if constexpr(Audit)zeros+=4;
    }else{
      #pragma unroll
      for(int lane=0;lane<4;++lane){
        float out;
        if constexpr(Certify){
          if(certificate(values[lane],c,res,-bu,bu,out)){values[lane]=out;if constexpr(Audit)++certified;continue;}
          if constexpr(Audit){const float a=fabsf(values[lane]);if((c.flags&CERTIFICATE)&&isfinite(a)&&a>=0x1p-50f&&a<=0x1p30f)++uncertain;}
        }
        values[lane]=native_dac_value(values[lane],c.l2,active,c.mapping,c.nm,res,-bu,bu,0.f);
        if constexpr(Audit)++fallback;
      }
    }
    reinterpret_cast<float4*>(output)[index]=make_float4(values[0],values[1],values[2],values[3]);
  }
  if constexpr(Audit){if(zeros)atomicAdd(counts,zeros);if(certified)atomicAdd(counts+1,certified);if(fallback)atomicAdd(counts+2,fallback);if(uncertain)atomicAdd(counts+3,uncertain);}
}
bool disjoint(uintptr_t a,size_t an,uintptr_t b,size_t bn){return a&&b&&a<=UINTPTR_MAX-an&&b<=UINTPTR_MAX-bn&&(a+an<=b||b+bn<=a);}
}
extern "C" void* sout_prepared_dac_interval_create(size_t width,size_t batch){
  using namespace sout_prepared_dac_interval;
  if(width<4||width>128256||width%4||!batch||batch>81920||width>SIZE_MAX/batch)return nullptr;
  auto*p=new Plan{width,batch};p->creator=std::this_thread::get_id();
  if(cudaMalloc(&p->rows,batch*sizeof(Constants))){delete p;return nullptr;}return p;
}
extern "C" void sout_prepared_dac_interval_destroy(void* pointer){
  auto*p=static_cast<sout_prepared_dac_interval::Plan*>(pointer);if(!p)return;
  if(p->bound)cudaStreamSynchronize(p->stream);cudaFree(p->rows);delete p;
}
extern "C" int sout_prepared_dac_interval_run(void* pointer,float* output,const RPU::SoutPreparedHeadView* view,const float* nm,
    float bound,float res,float asymmetry,int blocks,int threads,int variant,int audit,unsigned long long* counts,void* stream_pointer){
  using namespace sout_prepared_dac_interval;auto*p=static_cast<Plan*>(pointer);
  if(!p||p->creator!=std::this_thread::get_id()||p->busy||!output||!view||!nm||!view->errors||!view->scales||!view->active||!view->mapping||
     view->channels!=1||view->width!=p->width||view->batch!=p->batch||blocks<1||blocks>65535||threads<32||threads>1024||threads%32||
     variant<0||variant>1||audit<0||audit>1||(audit&&!counts)||!std::isfinite(bound)||bound<=0||!std::isfinite(res)||res<=0||asymmetry!=0.f)return DECLINE;
  const auto stream=static_cast<cudaStream_t>(stream_pointer);
  if((p->bound&&p->stream!=stream)||((reinterpret_cast<uintptr_t>(output)|reinterpret_cast<uintptr_t>(view->errors))%16))return DECLINE;
  const uintptr_t addresses[]={reinterpret_cast<uintptr_t>(view->errors),reinterpret_cast<uintptr_t>(view->scales),reinterpret_cast<uintptr_t>(view->active),
      reinterpret_cast<uintptr_t>(view->mapping),reinterpret_cast<uintptr_t>(nm),reinterpret_cast<uintptr_t>(p->rows)};
  const size_t bytes[]={p->width*p->batch*4,p->batch*4,p->batch,4,p->batch*4,p->batch*sizeof(Constants)};
  for(unsigned i=0;i<6;++i){if(!disjoint(reinterpret_cast<uintptr_t>(output),p->width*p->batch*4,addresses[i],bytes[i]))return DECLINE;
    if(audit&&!disjoint(reinterpret_cast<uintptr_t>(counts),32,addresses[i],bytes[i]))return DECLINE;}
  if(audit&&!disjoint(reinterpret_cast<uintptr_t>(counts),32,reinterpret_cast<uintptr_t>(output),p->width*p->batch*4))return DECLINE;
  cudaStreamCaptureStatus capture;int e=cudaStreamIsCapturing(stream,&capture);if(e)return e;if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  p->bound=true;p->stream=stream;p->busy=true;
  if(audit)e=cudaMemsetAsync(counts,0,32,stream);
  if(!e){prepare<<<(p->batch+255)/256,256,0,stream>>>(p->rows,*view,nm,-bound,bound,res);e=cudaGetLastError();}
  if(!e){
    #define LAUNCH(C,A) convert<C,A><<<blocks,threads,0,stream>>>(output,*view,p->rows,bound,res,counts)
    if(variant){if(audit){LAUNCH(true,true);}else{LAUNCH(true,false);}}
    else{if(audit){LAUNCH(false,true);}else{LAUNCH(false,false);}}
    #undef LAUNCH
    e=cudaGetLastError();
  }
  p->busy=false;return e;
}
