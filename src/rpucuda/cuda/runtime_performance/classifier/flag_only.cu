/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 *
 * Isolated research derivative of the preserved v17 mapped ADC kernel.
 * No simulator caller. Flags and named RNG fields only; no returned ADC values.
 * This primitive may only replace an attempt whose output will be discarded. Original logical RNG IDs/stride remain fixed.
 */
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

template <typename Counter> struct BatchIndex {
  Counter divisor,quotient,remainder,step_quotient,step_remainder;
  __device__ __forceinline__ BatchIndex(size_t tid,size_t stride,size_t size)
      :divisor(size),quotient(tid/size),remainder(tid-(tid/size)*size),
       step_quotient(stride/size),step_remainder(stride-(stride/size)*size) {}
  __device__ __forceinline__ Counter next() {
    const Counter result=quotient;
    quotient+=step_quotient;remainder+=step_remainder;
    if(remainder>=divisor){remainder-=divisor;++quotient;}
    return result;
  }
};

__global__ void flag_only(const float *input,int *rows,int *any,curandState *states,
    size_t width,size_t batch,float noise,float threshold,float asymmetry,bool test_negative) {
  const size_t total=width*batch;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(tid>=total)return;
  curandState state=states[tid];
  BatchIndex<size_t> index(tid,stride,width);
  int exceeded=0;
  auto emit=[&](size_t idx,float normal) {
    const size_t row=index.next();
    float value=__fmaf_rn(noise,normal,input[idx]);
    if(asymmetry!=0.f && value<0.f)value=__fmul_rn(value,__fadd_rn(1.f,-asymmetry));
    // Exact preimage of clipping AFTER RN divide / ties-even rint / RN multiply.
    // NaN comparisons remain false; signed infinities retain native decisions.
    if(value>=threshold || (test_negative && value<=-threshold)) {
      rows[row]=1;exceeded=1;
    }
  };
  size_t idx=tid;
  if(state.boxmuller_flag==EXTRA_FLAG_NORMAL){emit(idx,curand_normal(&state));idx+=stride;}
  while(idx<total && total-1-idx>=stride) {
    const float2 pair=curand_normal2(&state);
    state.boxmuller_extra=pair.y;state.boxmuller_flag=0;
    emit(idx,pair.x);emit(idx+stride,pair.y);idx+=2*stride;
  }
  if(idx<total)emit(idx,curand_normal(&state));
  states[tid]=state;
  if(exceeded>0)atomicAdd(any,1);
}

// Narrow host-side converter support. Derive the first positive FP32 input
// whose original two-stage ADC value exceeds the bound. No reciprocal shortcut.
static bool clip_threshold(float bound,float res,float &threshold) {
  if(!std::isfinite(bound)||bound<=0.f||!std::isfinite(res)||res<=0.f)return false;
  const double ratio=static_cast<double>(bound)/res;
  if(ratio<1.||ratio>65534.)return false;
  int code=static_cast<int>(ratio);
  while(code>0 && static_cast<float>(static_cast<double>(res)*code)>bound)--code;
  while(static_cast<float>(static_cast<double>(res)*code)<=bound)++code;
  const float half=static_cast<float>(code)-.5f;
  const float lower=(code%2)?half:std::nextafter(half,-INFINITY);
  const float upper=(code%2)?std::nextafter(half,INFINITY):half;
  const double edge=static_cast<double>(res)*((static_cast<double>(lower)+upper)*.5);
  threshold=static_cast<float>(edge);
  if(static_cast<double>(threshold)<edge || ((code%2) && static_cast<double>(threshold)==edge))
    threshold=std::nextafter(threshold,INFINITY);
  return std::isfinite(threshold);
}
extern "C" size_t sout_flag_only_state_bytes(){return sizeof(curandState);}
extern "C" float sout_flag_only_threshold(float bound,float res) {
  float t=NAN;clip_threshold(bound,res,t);return t;
}
// Same calling ABI as the native diagnostic oracle; output/scales/mapping are
// deliberately unused. This library does NOT intercept native kernel launches.
extern "C" int sout_flag_only(float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,void *stream_pointer) {
  float threshold;
  if(!input||!rows||!any||!states||!width||!batch||
     width>std::numeric_limits<size_t>::max()/batch||blocks<=0||threads<32||threads>1024||
     noise<=0.f||!std::isfinite(noise)||!std::isfinite(asymmetry)||
     (options&~4)||variant!=0||!clip_threshold(bound,resolution,threshold))
    return cudaErrorInvalidValue;
  flag_only<<<blocks,threads,0,reinterpret_cast<cudaStream_t>(stream_pointer)>>>(
      input,rows,any,static_cast<curandState *>(states),width,batch,noise,threshold,asymmetry,options&4);
  return cudaGetLastError();
}
__global__ void clip_decision(int *output,const float *input,size_t n,float bound,float res,
                            float threshold,int negative,int mode) {
  for(size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;
      i+=static_cast<size_t>(blockDim.x)*gridDim.x) {
    float value=input[i];
    if(mode==0) {
      value=__fmul_rn(res,rintf(__fdiv_rn(value,res)));
      output[i]=(value>bound)||(negative && value< -bound);
    } else output[i]=(value>=threshold)||(negative && value<=-threshold);
  }
}
extern "C" int sout_clip_decision(int *output,const float *input,size_t n,float bound,
    float res,int negative,int mode,void *stream) {
  float threshold;
  if(!output||!input||!n||(negative!=0&&negative!=1)||(mode!=0&&mode!=1)||
     !clip_threshold(bound,res,threshold))return cudaErrorInvalidValue;
  clip_decision<<<256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(output,input,n,bound,res,threshold,negative,mode);
  return cudaGetLastError();
}
