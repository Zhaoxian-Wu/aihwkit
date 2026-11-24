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

extern "C" size_t sout_gaussian_adc_state_bytes(){return sizeof(curandState);}
extern "C" int sout_gaussian_adc(float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,unsigned long long *counts,void *stream_pointer) {
  if(!output||!input||!scales||!rows||!any||!states||!mapping||!width||batch<2||
     width>INT32_MAX||batch>INT32_MAX||blocks<=0||threads<32||threads>1024||threads%32||
     static_cast<size_t>(blocks)*threads>INT32_MAX||!isfinite(noise)||noise<=0.f||
     !isfinite(bound)||bound<=0.f||(options&~4)||(variant<0||variant>4||variant==3))return cudaErrorInvalidValue;
  auto stream=static_cast<cudaStream_t>(stream_pointer);
  #define RUN(F,A,U) sout_gaussian_adc_detail::convert<F,A,U><<<blocks,threads,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts)
  #define RUN_WIDE(A) sout_gaussian_adc_wide_uniform_detail::convert<true,A,true><<<blocks,threads,0,stream>>>(output,input,scales,rows,any,static_cast<curandState*>(states),width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options&4,counts)
  if(variant==4){if(counts){RUN_WIDE(true);}else{RUN_WIDE(false);}}
  else if(variant==2){if(counts){RUN(true,true,true);}else{RUN(true,false,true);}}
  else if(variant){if(counts){RUN(true,true,false);}else{RUN(true,false,false);}}
  else{if(counts){RUN(false,true,false);}else{RUN(false,false,false);}}
  #undef RUN_WIDE
  #undef RUN
  return cudaGetLastError();
}
