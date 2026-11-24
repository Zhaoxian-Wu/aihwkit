namespace sout_gaussian_adc_trig_reuse_detail {
using Task=sout_gaussian_adc_owner_partitions_detail::Task;
static_assert(sizeof(Task)==64);
template<bool SelectRadius>
__device__ __forceinline__ float selected_radius(unsigned x) {
  if constexpr(!SelectRadius)return ::fast_radius(x);
  const float u=sdk_uniform(x);
  const float t=1.f-u;
  float polynomial=__fmaf_rn(t,.25f,1.f/3.f);
  polynomial=__fmaf_rn(t,polynomial,.5f);
  polynomial=__fmaf_rn(t,polynomial,1.f);
  const float near_logarithm=-t*polynomial;
  const float far_logarithm=__logf(u);
  const unsigned choose_near=static_cast<unsigned>(u>.99f);
  float logarithm;
  // Both original expression values are explicit PTX operands. Select only;
  // no arithmetic/rounding or extra RNG draw in the selection operation.
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0; selp.f32 %0, %1, %2, p; }"
      : "=f"(logarithm) : "f"(near_logarithm), "f"(far_logarithm), "r"(choose_near));
  return sqrtf(-2.f*logarithm);
}


struct BatchIndex {
  unsigned quotient,remainder;
  __device__ BatchIndex(size_t position,size_t,size_t)
      :quotient(static_cast<unsigned>(position/128256u)),remainder(static_cast<unsigned>(position%128256u)) {}
  __device__ size_t next() {
    const unsigned row=quotient;
    ++quotient;remainder+=23296u;
    if(remainder>=128256u){remainder-=128256u;++quotient;}
    return row;
  }
};

template<bool UniformMargin,bool PredicatedCertificate>
__device__ __forceinline__ bool certify(float input,float normal,float noise,
    float inverse,float base_margin,float resolution,float &quantized) {
  if constexpr(PredicatedCertificate) {
    const bool domain=isfinite(input)&(fabsf(input)<=32.f)&isfinite(normal);
    const float value=__fmaf_rn(noise,normal,input);
    const float q=__fmul_rn(value,inverse);
    const bool q_domain=isfinite(q)&(fabsf(q)<0x1p20f);
    const float margin=UniformMargin?base_margin:
        __fadd_ru(__fadd_ru(base_margin,__fmul_ru(0x1p-20f,fabsf(q))),0x1p-100f);
    const float low=__fsub_rd(q,margin),high=__fadd_ru(q,margin),integer=rintf(q);
    const bool bin=(low>integer-.5f)&(high<integer+.5f)&
        ((integer!=0.f)|(low>0.f)|(high<0.f));
    // This local result is ignored on a decline, just as the original
    // unassigned local was ignored. Supported accepted values use the exact
    // same explicit RN operations; inactive invalid values cannot trap CUDA.
    quantized=__fmul_rn(resolution,integer);
    return domain&q_domain&bin;
  } else {
  if(!isfinite(input)||fabsf(input)>32.f||!isfinite(normal))return false;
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
}

template<bool Fast,bool Audit,bool UniformMargin=false,bool SelectRadius=false,bool PredicatedCertificate=false,int Parts=2>
__global__ __launch_bounds__(512, Audit ? 1 : 3) void convert(float *output,const float *input,const float *scales,int *rows,int *any,
    curandState *states,size_t width,size_t batch,float noise,float bound,float res,
    float out_scale,float asymmetry,const float *mapping,bool negative,unsigned long long *counts,Task *tasks,unsigned *owner_exceeded) {
  static_assert(Fast&&UniformMargin,"Single32 mode requires the uniform certificate");
  constexpr size_t stride=151552;
  const size_t total=size_t{128256}*batch;
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(tid>=stride*Parts)return;
  const float output_mapping=mapping[0];
  const bool last_task=tid>=stride*(Parts-1);
  curandState state=tasks[tid].state;
  size_t position=tasks[tid].first;unsigned pairs_left=tasks[tid].pairs;const bool tail=tasks[tid].tail;
  BatchIndex index(position,stride,width);int exceeded=0;
  unsigned long long stat[14]{};
  const bool eligible=Fast&&noise<=1.f&&res>=0x1p-16f&&res<=16.f&&asymmetry==0.f;
  float inverse=0.f,base=0.f;
  if(eligible) {
    inverse=__fdiv_rn(1.f,res);
    const float ev=__fadd_ru(__fmul_ru(noise,0x1p-18f),0x1p-18f);
    base=__fmul_ru(4.f,__fmul_ru(ev,inverse));
    if constexpr(UniformMargin) {
      // |input|<=32, |normal|<=16 gives |RN(input+noise*normal)|
      // <=RU(32+RU(16*noise)). RN is monotone, so this upward Q bound
      // dominates the old per-element |Q| term. The 2^20 guard still applies.
      const float value_limit=__fadd_ru(32.f,__fmul_ru(16.f,noise));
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
    value=__fmul_rn(value,out_scale);output[position]=__fmul_rn(value,output_mapping);
    if constexpr(Audit){++stat[0];++stat[certified?1:2];}
  };
  if(state.boxmuller_flag==EXTRA_FLAG_NORMAL) {
    emit(position,curand_normal(&state),false,0.f);position+=stride;
    if constexpr(Audit)++stat[6];
  }
  while(pairs_left) {
    const bool final_pair=last_task&&pairs_left==1;
    // Exact SDK integer schedule: two draws, including in fallback. Recompute
    // uncertain normals from the saved integers, never from another draw.
    const unsigned x=curand(&state),y=curand(&state);
    float2 pair;float q0=0.f,q1=0.f;bool accepted0=false,accepted1=false;
    bool attempted=false;float sn=0.f,cs=0.f;
    if(eligible&&!final_pair) {
      const float radius=selected_radius<SelectRadius>(x);
      const float angle=y*CURAND_2POW32_INV_2PI+(CURAND_2POW32_INV_2PI/2);
      __sincosf(angle,&sn,&cs);
      if(radius>0.f&&radius<8.f&&isfinite(sn)&&isfinite(cs)&&fabsf(sn)<=2.f&&fabsf(cs)<=2.f) {
        pair=make_float2(__fmul_rn(sn,radius),__fmul_rn(cs,radius));attempted=true;
        accepted0=certify<UniformMargin,PredicatedCertificate>(input[position],pair.x,noise,inverse,base,res,q0);
        accepted1=certify<UniformMargin,PredicatedCertificate>(input[position+stride],pair.y,noise,inverse,base,res,q1);
      }
    }
    if(!accepted0||!accepted1) {
      // The accepted-attempt path has already evaluated the very same
      // unsigned-y SDK angle and __sincosf expression. Reuse their float bits,
      // while retaining the original SDK uniform/logf/sqrtf/multiplications.
      // All non-attempted/final/cache/tail paths keep the original SDK call.
      if(attempted) {
        float u = x * CURAND_2POW32_INV + (CURAND_2POW32_INV/2);
        float s = sqrtf(-2.0f * logf(u));
        pair.x = sn * s;
        pair.y = cs * s;
      } else pair=_curand_box_muller(x,y);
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
    position+=2*stride;--pairs_left;
  }
  if(tail){emit(position,curand_normal(&state),false,0.f);if constexpr(Audit)++stat[7];}
  if(last_task) {
    // Single-normal calls never change the double-normal cache fields.
    // Leave those original named bits in place, instead of keeping them
    // live across the entire loop solely to write identical bits back.
    auto &destination=states[tid%stride];destination.d=state.d;
    #pragma unroll
    for(unsigned word=0;word<5;++word)destination.v[word]=state.v[word];
    destination.boxmuller_flag=state.boxmuller_flag;
    destination.boxmuller_extra=state.boxmuller_extra;
  }
  if(exceeded>0)atomicOr(owner_exceeded+tid%stride,1u);
  if constexpr(Audit){for(int k=0;k<14;++k)atomicAdd(counts+k,stat[k]);}
}
}
