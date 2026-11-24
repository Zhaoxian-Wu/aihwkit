#include <thread>
#include <stdexcept>
// Private returned-value/RNG component. No simulator hook or native edits.
// This frozen include also exports the exhaustive radius sweep for THIS DSO.
#include "normal_radius_hybrid_sweep_frozen.cuh"
#include <cstddef>
#include <limits>

namespace sout_gaussian_adc_detail {
struct BatchIndex {
  size_t divisor,quotient,remainder,step_quotient,step_remainder;
  __device__ BatchIndex(size_t tid,size_t stride,size_t width)
      :divisor(width),quotient(tid/width),remainder(tid%width),
       step_quotient(stride/width),step_remainder(stride%width) {}
  __device__ size_t next() {
    const size_t row=quotient;quotient+=step_quotient;remainder+=step_remainder;
    if(remainder>=divisor){remainder-=divisor;++quotient;}
    return row;
  }
};

template<bool UniformMargin>
__device__ __forceinline__ bool certify(float input,float normal,float noise,
    float inverse,float base_margin,float resolution,float &quantized) {
  if(!isfinite(input)||fabsf(input)>8.f||!isfinite(normal))return false;
  const float value=__fmaf_rn(noise,normal,input);
  const float q=__fmul_rn(value,inverse);
  if(!isfinite(q)||fabsf(q)>=0x1p20f)return false;
  const float margin=UniformMargin?base_margin:
      __fadd_ru(__fadd_ru(base_margin,__fmul_ru(0x1p-20f,fabsf(q))),0x1p-100f);
  const float low=__fsub_rd(q,margin),high=__fadd_ru(q,margin),integer=rintf(q);
  if(!(low>integer-.5f&&high<integer+.5f&&(integer!=0.f||low>0.f||high<0.f)))return false;
  quantized=__fmul_rn(resolution,integer);
  return true;
}

template<bool Fast,bool Audit,bool UniformMargin=false>
__global__ void convert(float *output,const float *input,const float *scales,int *rows,int *any,
    curandState *states,size_t width,size_t batch,float noise,float bound,float res,
    float out_scale,float asymmetry,const float *mapping,bool negative,unsigned long long *counts) {
  const size_t total=width*batch,stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(tid>=total)return;
  curandState state=states[tid];BatchIndex index(tid,stride,width);int exceeded=0;
  unsigned long long stat[14]{};
  const bool eligible=Fast&&noise<=1.f&&res>=0x1p-16f&&res<=16.f&&asymmetry==0.f;
  float inverse=0.f,base=0.f;
  if(eligible) {
    inverse=__fdiv_rn(1.f,res);
    const float ev=__fadd_ru(__fmul_ru(noise,0x1p-18f),0x1p-19f);
    base=__fmul_ru(4.f,__fmul_ru(ev,inverse));
    if constexpr(UniformMargin) {
      // |input|<=8, |normal|<=16 gives |RN(input+noise*normal)|
      // <=RU(8+RU(16*noise)). RN is monotone, so this upward Q bound
      // dominates the old per-element |Q| term. The 2^20 guard still applies.
      const float value_limit=__fadd_ru(8.f,__fmul_ru(16.f,noise));
      const float q_limit=fminf(__fmul_ru(value_limit,inverse),0x1p20f);
      base=__fadd_ru(__fadd_ru(base,__fmul_ru(0x1p-20f,q_limit)),0x1p-100f);
    }
  }
  auto emit=[&](size_t position,float normal,bool certified,float quantized) {
    const size_t row=index.next();const float scale=scales[row];float value;
    if(certified) {
      value=quantized;
      if constexpr(Audit) {
        const float original=res*rintf(__fdiv_rn(__fmaf_rn(noise,normal,input[position]),res));
        stat[12]+=(__float_as_uint(original)!=__float_as_uint(quantized));
        const int original_category=original>bound?1:(original< -bound?-1:0);
        const int candidate_category=quantized>bound?1:(quantized< -bound?-1:0);
        stat[13]+=(original_category!=candidate_category);
      }
    }
    else {
      value=__fmaf_rn(noise,normal,input[position]);
      if(asymmetry!=0.f&&value<0.f)value=__fmul_rn(value,__fadd_rn(1.f,-asymmetry));
      if(res>0.f)value=__fmul_rn(res,rintf(__fdiv_rn(value,res)));
    }
    if(value>bound){value=bound;rows[row]=1;++exceeded;}
    if(value< -bound){value= -bound;if(negative){rows[row]=1;++exceeded;}}
    value=scale>0.f?__fmul_rn(value,scale):0.f;
    value=__fmul_rn(value,out_scale);output[position]=__fmul_rn(value,mapping[0]);
    if constexpr(Audit){++stat[0];++stat[certified?1:2];}
  };
  size_t position=tid;
  if(state.boxmuller_flag==EXTRA_FLAG_NORMAL) {
    emit(position,curand_normal(&state),false,0.f);position+=stride;
    if constexpr(Audit)++stat[6];
  }
  while(position<total&&total-1-position>=stride) {
    const bool final_pair=total-1-position<3*stride;
    // Exact SDK integer schedule: two draws, including in fallback. Recompute
    // uncertain normals from the saved integers, never from another draw.
    const unsigned x=curand(&state),y=curand(&state);
    float2 pair;float q0=0.f,q1=0.f;bool accepted0=false,accepted1=false;
    bool attempted=false;
    if(eligible&&!final_pair) {
      const float radius=fast_radius(x);
      const float angle=y*CURAND_2POW32_INV_2PI+(CURAND_2POW32_INV_2PI/2);
      float sn,cs;__sincosf(angle,&sn,&cs);
      if(radius>0.f&&radius<8.f&&isfinite(sn)&&isfinite(cs)&&fabsf(sn)<=2.f&&fabsf(cs)<=2.f) {
        pair=make_float2(__fmul_rn(sn,radius),__fmul_rn(cs,radius));attempted=true;
        accepted0=certify<UniformMargin>(input[position],pair.x,noise,inverse,base,res,q0);
        accepted1=certify<UniformMargin>(input[position+stride],pair.y,noise,inverse,base,res,q1);
      }
    }
    if(!accepted0||!accepted1) {
      pair=_curand_box_muller(x,y);
      if constexpr(Audit){++stat[3];if(final_pair)++stat[4];else ++stat[5];}
    }
    // Audit executes the SDK even for certified pairs, solely to compare the
    // pre-mapping quantized bits and clipping category. Timed calls pass NULL
    // counts and compile this entire branch out.
    if constexpr(Audit)pair=_curand_box_muller(x,y);
    // The final pair ALWAYS uses SDK math, even when an odd tail follows.
    // Intermediate extras are not consumed; the final named extra is exact.
    state.boxmuller_extra=pair.y;state.boxmuller_flag=0;
    emit(position,pair.x,accepted0,q0);emit(position+stride,pair.y,accepted1,q1);
    if constexpr(Audit){stat[8]+=attempted;stat[9]+=!attempted;stat[10]+=attempted&&(!accepted0||!accepted1);stat[11]+=2;}
    position+=2*stride;
  }
  if(position<total){emit(position,curand_normal(&state),false,0.f);if constexpr(Audit)++stat[7];}
  states[tid]=state;if(exceeded>0)atomicAdd(any,1);
  if constexpr(Audit){for(int k=0;k<14;++k)atomicAdd(counts+k,stat[k]);}
}
}

#include "gaussian_adc_wide_uniform.inc"
#include "gaussian_adc_branch_select.inc"

extern "C" size_t sout_gaussian_adc_state_bytes(){return sizeof(curandState);}
extern "C" int sout_gaussian_adc(float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,unsigned long long *counts,void *stream_pointer) {
  if(!output||!input||!scales||!rows||!any||!states||!mapping||!width||batch<2||
     width>INT32_MAX||batch>INT32_MAX||blocks<=0||threads<32||threads>1024||threads%32||
     static_cast<size_t>(blocks)*threads>INT32_MAX||!isfinite(noise)||noise<=0.f||
     !isfinite(bound)||bound<=0.f||(options&~4)||(variant<0||variant>8||variant==3||variant==5))return cudaErrorInvalidValue;
  auto stream=static_cast<cudaStream_t>(stream_pointer);
  #define RUN(F,A,U) sout_gaussian_adc_detail::convert<F,A,U><<<blocks,threads,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts)
  #define RUN_WIDE(A) sout_gaussian_adc_wide_uniform_detail::convert<true,A,true><<<blocks,threads,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts)
  #define RUN_BRANCH(A,R,C) sout_gaussian_adc_branch_detail::convert<true,A,true,R,C><<<blocks,threads,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts)
  if(variant==6){if(counts){RUN_BRANCH(true,true,false);}else{RUN_BRANCH(false,true,false);}}
  else if(variant==7){if(counts){RUN_BRANCH(true,false,true);}else{RUN_BRANCH(false,false,true);}}
  else if(variant==8){if(counts){RUN_BRANCH(true,true,true);}else{RUN_BRANCH(false,true,true);}}
  else if(variant==4){if(counts){RUN_WIDE(true);}else{RUN_WIDE(false);}}
  else if(variant==2){if(counts){RUN(true,true,true);}else{RUN(true,false,true);}}
  else if(variant){if(counts){RUN(true,true,false);}else{RUN(true,false,false);}}
  else{if(counts){RUN(false,true,false);}else{RUN(false,false,false);}}
  #undef RUN_BRANCH
  #undef RUN_WIDE
  #undef RUN
  return cudaGetLastError();
}

__global__ void selected_radius_sweep(RadiusSweep *result) {
  constexpr uint64_t count=uint64_t{1}<<32;
  const uint64_t first=uint64_t{blockIdx.x}*blockDim.x+threadIdx.x;
  const uint64_t stride=uint64_t{gridDim.x}*blockDim.x;
  uint64_t visited=0,sum=0,bad=0,mismatch=0,zr=0,zf=0,zd=0,buckets[10]{};
  unsigned largest=0,worst=0,max_r=0,max_f=0,max_abs=0;
  for(uint64_t index=first;index<count;index+=stride) {
    const unsigned x=static_cast<unsigned>(index);
    const float u=sdk_uniform(x);
    const float original=::fast_radius(x);
    // At y=0 the SDK cosine is1, so its returned y is the radius including
    // signed zero. Check this identity for all inputs, not sampled inputs.
    const float sdk=sout_gaussian_adc_branch_detail::selected_radius<true>(x);
    const float fast=sdk;
    mismatch+=__float_as_uint(original)!=__float_as_uint(sdk);
    bad+=!isfinite(original)||!isfinite(fast)||original<0.f||fast<0.f;
    zr+=original==0.f;zf+=fast==0.f;zd+=(original==0.f)!=(fast==0.f);
    const unsigned a=__float_as_uint(fabsf(original)),b=__float_as_uint(fabsf(fast));
    const unsigned delta=a>b?a-b:b-a;
    ++buckets[delta<9?delta:9];
    if(delta>largest){largest=delta;worst=x;}
    max_r=max(max_r,a);max_f=max(max_f,b);
    const float difference=__fsub_ru(fmaxf(original,fast),fminf(original,fast));
    max_abs=max(max_abs,__float_as_uint(difference));++visited;sum+=index;
  }
  atomicAdd(&result->visited,visited);atomicAdd(&result->sum_x,sum);
  atomicAdd(&result->nonfinite,bad);atomicAdd(&result->sdk_radius_mismatch,mismatch);
  atomicAdd(&result->original_zero,zr);atomicAdd(&result->fast_zero,zf);atomicAdd(&result->zero_disagreement,zd);
  #pragma unroll
  for(int k=0;k<10;++k)atomicAdd(&result->buckets[k],buckets[k]);
  const unsigned previous=atomicMax(&result->maximum_ulp,largest);
  if(largest>previous)atomicExch(&result->worst_x,worst);
  atomicMax(&result->maximum_original_bits,max_r);atomicMax(&result->maximum_fast_bits,max_f);
  atomicMax(&result->maximum_abs_error_bits,max_abs);
}

extern "C" size_t sout_selected_radius_sweep_bytes(){return sizeof(RadiusSweep);}
extern "C" int sout_selected_radius_sweep(void *output,int blocks,int threads,void *stream) {
  if(!output||blocks<=0||blocks>4096||threads<32||threads>1024||threads%32)return cudaErrorInvalidValue;
  selected_radius_sweep<<<blocks,threads,0,static_cast<cudaStream_t>(stream)>>>(static_cast<RadiusSweep*>(output));
  return cudaGetLastError();
}

#include "gaussian_adc_owner_partitions.inc"

namespace sout_gaussian_adc_owner_partitions_detail {
// Every task reads its initial state in this completed setup kernel. Main
// tasks never read states[owner], which the final task can later overwrite.
__global__ void prepare_tasks(Task *tasks,const curandState *states,const unsigned *matrices,
    const unsigned *slots,unsigned *owner_exceeded,size_t total,unsigned q,int parts) {
  constexpr size_t logical=151552;
  const size_t task=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(task>=logical*parts)return;
  const size_t owner=task%logical,part=task/logical;
  curandState state=states[owner];
  const unsigned n=static_cast<unsigned>((total-1-owner)/logical+1);
  const unsigned cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  const unsigned pairs=(n-cached)/2,first=pairs*part/parts,last=pairs*(part+1)/parts;
  const unsigned draws=2*first;
  if(part) {
    const unsigned slot=slots[((n-q)*2+cached)*parts+part];
    const unsigned *matrix=matrices+slot*800;unsigned next[5]{};
    #pragma unroll
    for(unsigned out=0;out<5;++out) {
      #pragma unroll
      for(unsigned in=0;in<5;++in) {
        unsigned value=state.v[in];
        while(value) {const unsigned bit=__ffs(value)-1;next[out]^=matrix[out*160+in*32+bit];value&=value-1;}
      }
    }
    #pragma unroll
    for(unsigned word=0;word<5;++word)state.v[word]=next[word];
    state.d+=362437u*draws;
    state.boxmuller_flag=0;
  }
  tasks[task].state=state;
  tasks[task].first=part?owner+(cached+2*size_t(first))*logical:owner;
  tasks[task].pairs=last-first;
  tasks[task].tail=(part+1==static_cast<size_t>(parts))&&((n-cached)%2);
  if(!part)owner_exceeded[owner]=0;
}
__global__ void finalize_any(const unsigned *owner_exceeded,int *any) {
  const unsigned owner=blockIdx.x*blockDim.x+threadIdx.x;
  if(owner<151552&&owner_exceeded[owner])atomicAdd(any,1);
}
#include "higher_owner_partition_tables.inc"
struct Plan {
  size_t width,batch;int parts,device;unsigned q;Task *tasks=nullptr;
  unsigned *matrices=nullptr,*slots=nullptr,*exceeded=nullptr;
  std::thread::id creator;cudaStream_t stream=nullptr;bool bound=false,busy=false;
};
void dispose(Plan *p) {
  if(!p)return;
  if(p->bound)cudaStreamSynchronize(p->stream);
  if(p->tasks)cudaFree(p->tasks);
  if(p->matrices)cudaFree(p->matrices);
  if(p->slots)cudaFree(p->slots);
  if(p->exceeded)cudaFree(p->exceeded);
  delete p;
}
}
extern "C" void *sout_adc_owner_partitions_create(size_t width,size_t batch,int parts) {
  using namespace sout_gaussian_adc_owner_partitions_detail;
  if(width!=128256||(batch!=81920&&batch!=61440&&batch!=40960)||(parts!=2&&parts!=4&&parts!=8&&parts!=16))return nullptr;
  const HostLayout *layout=nullptr;
  for(const auto &x:host_layouts)if(x.batch==batch&&x.parts==parts)layout=&x;
  if(!layout)return nullptr;
  auto *p=new Plan{};p->width=width;p->batch=batch;p->parts=parts;p->q=layout->q;p->creator=std::this_thread::get_id();
  int e=cudaGetDevice(&p->device);
  if(!e)e=cudaMalloc(&p->tasks,size_t(parts)*151552*sizeof(Task));
  if(!e)e=cudaMalloc(&p->matrices,sizeof(host_jumps));
  if(!e)e=cudaMalloc(&p->slots,4*parts*sizeof(unsigned));
  if(!e)e=cudaMalloc(&p->exceeded,151552*sizeof(unsigned));
  if(!e)e=cudaMemcpy(p->matrices,host_jumps,sizeof(host_jumps),cudaMemcpyHostToDevice);
  if(!e)e=cudaMemcpy(p->slots,layout->slots,4*parts*sizeof(unsigned),cudaMemcpyHostToDevice);
  if(e){dispose(p);return nullptr;}return p;
}
extern "C" void sout_adc_owner_partitions_destroy(void *pointer) {
  using namespace sout_gaussian_adc_owner_partitions_detail;
  auto *p=static_cast<Plan*>(pointer);if(!p)return;
  // Plans must close on their creating thread/device after the last call.
  int device=-1;if(p->creator!=std::this_thread::get_id()||p->busy||cudaGetDevice(&device)||device!=p->device)throw std::runtime_error("ADC partition plan ownership");
  dispose(p);
}
extern "C" int sout_adc_owner_partitions_run(void *pointer,float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,unsigned long long *counts,void *stream_pointer) {
  using namespace sout_gaussian_adc_owner_partitions_detail;
  constexpr int DECLINE=-777;
  if(!pointer||!output||!input||!scales||!rows||!any||!states||!mapping||width!=128256||
     (batch!=81920&&batch!=61440&&batch!=40960)||blocks<=0||threads<32||threads>1024||threads%32||
     size_t(blocks)*threads!=151552||!isfinite(noise)||noise<=0.f||!isfinite(bound)||bound<=0.f||
     (options&~4)||variant!=8)return DECLINE;
  auto *p=static_cast<Plan*>(pointer);int device=-1;
  if(p->creator!=std::this_thread::get_id()||p->busy||p->width!=width||p->batch!=batch||cudaGetDevice(&device)||device!=p->device)return DECLINE;
  auto stream=static_cast<cudaStream_t>(stream_pointer);
  if(p->bound&&p->stream!=stream)return DECLINE;
  cudaStreamCaptureStatus capture;int e=cudaStreamIsCapturing(stream,&capture);
  if(e)return e;if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  p->bound=true;p->stream=stream;p->busy=true;
  const size_t tasks=size_t(p->parts)*151552;
  prepare_tasks<<<(tasks+255)/256,256,0,stream>>>(p->tasks,static_cast<const curandState*>(states),p->matrices,p->slots,p->exceeded,width*batch,p->q,p->parts);
  e=cudaGetLastError();
  if(!e){
    #define RUN_PARTS(A,N) convert<true,A,true,true,true,N><<<tasks/512,512,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts,p->tasks,p->exceeded)
    if(p->parts==2){if(counts){RUN_PARTS(true,2);}else{RUN_PARTS(false,2);}}
    else if(p->parts==4){if(counts){RUN_PARTS(true,4);}else{RUN_PARTS(false,4);}}
    else if(p->parts==8){if(counts){RUN_PARTS(true,8);}else{RUN_PARTS(false,8);}}
    else{if(counts){RUN_PARTS(true,16);}else{RUN_PARTS(false,16);}}
    #undef RUN_PARTS
    e=cudaGetLastError();
  }
  if(!e){finalize_any<<<(151552+255)/256,256,0,stream>>>(p->exceeded,any);e=cudaGetLastError();}
  p->busy=false;return e;
}
