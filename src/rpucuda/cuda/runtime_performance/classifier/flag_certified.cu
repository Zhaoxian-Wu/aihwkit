/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Isolated discarded-output prototype. EVERY integer draw stays sequential.
 * Conditional BoxMuller omission requires the separate exhaustive SDK bound.
 */
#include "flag_only.cu"

struct NormalBound {
  unsigned radius_bits,trig_bits;
  unsigned long long visited,nonfinite;
  unsigned product_bits,padding;
};
static_assert(sizeof(NormalBound)==32);
__global__ void normal_bound_scan(NormalBound *out) {
  const unsigned long long tid=static_cast<unsigned long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  const unsigned long long stride=static_cast<unsigned long long>(blockDim.x)*gridDim.x;
  float mr=0.f,mt=0.f;unsigned long long visited=0,bad=0;
  for(unsigned long long i=tid;i<(1ull<<32);i+=stride) {
    const unsigned x=static_cast<unsigned>(i);
    // Exactly the SDK expressions, constants and target sincos implementation.
    const float u=x*CURAND_2POW32_INV+(CURAND_2POW32_INV/2);
    const float v=x*CURAND_2POW32_INV_2PI+(CURAND_2POW32_INV_2PI/2);
    const float radius=sqrtf(-2.f*logf(u));float sn,cs;__sincosf(v,&sn,&cs);
    mr=fmaxf(mr,fabsf(radius));mt=fmaxf(mt,fmaxf(fabsf(sn),fabsf(cs)));
    bad+=!isfinite(radius)||!isfinite(sn)||!isfinite(cs);++visited;
  }
  atomicMax(&out->radius_bits,__float_as_uint(mr));atomicMax(&out->trig_bits,__float_as_uint(mt));
  atomicAdd(&out->visited,visited);atomicAdd(&out->nonfinite,bad);
}
__global__ void normal_bound_finalize(NormalBound *out) {
  if(threadIdx.x==0&&blockIdx.x==0)out->product_bits=__float_as_uint(
      __fmul_ru(__uint_as_float(out->radius_bits),__uint_as_float(out->trig_bits)));
}
extern "C" int sout_normal_bound_exhaust(void *output,int blocks,int threads,void *stream) {
  if(!output||blocks<=0||threads<32||threads>1024)return cudaErrorInvalidValue;
  normal_bound_scan<<<blocks,threads,0,static_cast<cudaStream_t>(stream)>>>(static_cast<NormalBound*>(output));
  normal_bound_finalize<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(static_cast<NormalBound*>(output));
  return cudaGetLastError();
}

// 0=CLEAN, 1=CLIP, 2=UNCERTAIN. This is a deterministic containment bound,
// qualified over ALL SDK integer uniform inputs; never a noise tail cutoff.
__device__ __forceinline__ int flag_classify(float raw,float noise,float threshold,bool negative) {
  const float lower=__fmaf_rd(-noise,8.f,raw),upper=__fmaf_ru(noise,8.f,raw);
  if(upper<threshold && (!negative||lower> -threshold))return 0;
  if(lower>=threshold || (negative&&upper<=-threshold))return 1;
  return 2;
}
__global__ void flag_certified(const float *input,int *rows,int *any,curandState *states,
    size_t width,size_t batch,float noise,float threshold,bool negative) {
  const size_t total=width*batch;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(tid>=total)return;
  curandState state=states[tid];BatchIndex<size_t> index(tid,stride,width);bool exceeded=false;
  auto emit=[&](bool clipped) {
    const size_t row=index.next();if(clipped){rows[row]=1;exceeded=true;}
  };
  auto exact=[&](float raw,float normal) {
    const float value=__fmaf_rn(noise,normal,raw);
    return value>=threshold||(negative&&value<=-threshold);
  };
  size_t idx=tid;
  // Existing cached values are consumed exactly, without assuming a bound on
  // user-provided cachedextra. All newly generated pairs obey the SDK proof.
  if(state.boxmuller_flag==EXTRA_FLAG_NORMAL){emit(exact(input[idx],curand_normal(&state)));idx+=stride;}
  while(idx<total && total-1-idx>=stride) {
    const float first=input[idx],second=input[idx+stride];
    const int a=flag_classify(first,noise,threshold,negative),b=flag_classify(second,noise,threshold,negative);
    // curand_normal2 == curand_box_muller: exactly these two integer draws,
    // followed by _curand_box_muller. Keep every draw in its original order.
    const unsigned u=curand(&state),v=curand(&state);
    const bool last_pair=total-1-idx<2*stride;
    float2 pair{};
    if(a==2||b==2||last_pair) {
      pair=_curand_box_muller(u,v);state.boxmuller_extra=pair.y;
    }
    // A skipped intermediate extra is never read; finalpair or finalsingle
    // overwrites it. Force finalpair even when its two flags are certified.
    state.boxmuller_flag=0;
    emit(a==2?exact(first,pair.x):a==1);emit(b==2?exact(second,pair.y):b==1);
    idx+=2*stride;
  }
  if(idx<total)emit(exact(input[idx],curand_normal(&state)));
  states[tid]=state;if(exceeded)atomicAdd(any,1);
}
extern "C" int sout_flag_certified(float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,void *stream) {
  if(asymmetry!=0.f)return sout_flag_only(output,input,scales,rows,any,states,width,batch,noise,
      bound,resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream);
  float threshold;
  if(!input||!rows||!any||!states||!width||!batch||width>std::numeric_limits<size_t>::max()/batch||
     blocks<=0||threads<32||threads>1024||noise<=0.f||!std::isfinite(noise)||
     (options&~4)||variant!=0||!clip_threshold(bound,resolution,threshold))return cudaErrorInvalidValue;
  flag_certified<<<blocks,threads,0,static_cast<cudaStream_t>(stream)>>>(input,rows,any,
      static_cast<curandState*>(states),width,batch,noise,threshold,options&4);
  return cudaGetLastError();
}
