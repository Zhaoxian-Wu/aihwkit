/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Private discarded-flags proof. No returned ADC values or model caller.
 */
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <climits>
extern "C" float sout_j0_flag_only_threshold(float,float);
extern "C" int sout_j0_flag_certified(float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,void*);
namespace sout_thread_rows {
static_assert(sizeof(curandState)==48);
constexpr int DECLINE=-777;
// Identical CLIP sufficient condition from the qualified flag_classify.
__device__ __forceinline__ bool fresh_clip(float raw,float noise,float threshold,bool negative) {
  const float lower=__fmaf_rd(-noise,8.f,raw),upper=__fmaf_ru(noise,8.f,raw);
  return lower>=threshold || (negative&&upper<=-threshold);
}
__device__ __forceinline__ bool actual_cached_clip(float raw,float noise,float extra,float threshold,bool negative) {
  const float value=__fmaf_rn(noise,extra,raw);
  return value>=threshold || (negative&&value<=-threshold);
}
__global__ void prove_rows(const float *input,const curandState *states,size_t width,size_t batch,size_t logical,
    unsigned limit,float noise,float threshold,bool negative,unsigned char *known,int *missing) {
  const size_t row=blockIdx.x;const unsigned lane=threadIdx.x;
  if(row>=batch)return;
  const size_t stop=width<limit?width:limit;bool found=false;
  for(size_t base=0;base<stop;base+=32) {
    bool clipped=false;const size_t col=base+lane;
    if(col<stop) {
      const size_t idx=row*width+col;const float raw=input[idx];
      if(idx<logical && states[idx].boxmuller_flag==EXTRA_FLAG_NORMAL)
        clipped=actual_cached_clip(raw,noise,states[idx].boxmuller_extra,threshold,negative);
      else clipped=fresh_clip(raw,noise,threshold,negative);
    }
    if(__any_sync(0xffffffffu,clipped)){found=true;break;}
  }
  if(lane==0){known[row]=found;if(!found)atomicAdd(missing,1);}
}
__global__ void prove_threads(const float *input,const curandState *states,size_t total,size_t logical,
    unsigned limit,float noise,float threshold,bool negative,int *missing) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(tid>=logical)return;
  const bool cached=states[tid].boxmuller_flag==EXTRA_FLAG_NORMAL;bool found=false;
  const size_t length=1+(total-1-tid)/logical,stop=length<limit?length:limit;
  for(size_t ordinal=0;ordinal<stop;++ordinal) {
    const float raw=input[tid+ordinal*logical];
    const bool clipped=ordinal==0&&cached?actual_cached_clip(raw,noise,states[tid].boxmuller_extra,threshold,negative):fresh_clip(raw,noise,threshold,negative);
    if(clipped){found=true;break;}
  }
  if(!found)atomicAdd(missing+1,1);
}
// Qualified sparse_transform copied verbatim; only the function name changes.
__device__ __forceinline__ void fixed_transform(curandState &s,const unsigned *table) {
  unsigned y0=0,y1=0,y2=0,y3=0,y4=0;
  #pragma unroll
  for(int w=0;w<5;++w) {
    unsigned x=s.v[w];
    #pragma unroll
    for(int b=0;b<32;++b) {
      const unsigned mask=0u-(x&1u);x>>=1;
      const int i=w*32+b;
      y0^=__ldg(table+i)&mask;y1^=__ldg(table+160+i)&mask;
      y2^=__ldg(table+320+i)&mask;y3^=__ldg(table+480+i)&mask;
      y4^=__ldg(table+640+i)&mask;
    }
  }
  s.v[0]=y0;s.v[1]=y1;s.v[2]=y2;s.v[3]=y3;s.v[4]=y4;
}
__device__ __forceinline__ int row_classify(float raw,float noise,float threshold,bool negative) {
  const float lower=__fmaf_rd(-noise,8.f,raw),upper=__fmaf_ru(noise,8.f,raw);
  if(upper<threshold && (!negative||lower> -threshold))return 0;
  if(lower>=threshold || (negative&&upper<=-threshold))return 1;
  return 2;
}

__device__ __forceinline__ void sparse_jump(curandState &s,unsigned draws,const unsigned *powers) {
  // Integer-only SDK transition: Gaussian cache fields are untouched.
  // All training gaps are even; odd inputs retain the legacy GF2 behavior.
  if(!(draws&1u) && draws<=256u) {
    for(unsigned i=0;i<draws;++i)curand(&s);
    return;
  }
  unsigned pairs=draws/2,bit=0;
  while(pairs) {
    if(pairs&1u)fixed_transform(s,powers+bit*800);
    pairs>>=1;++bit;
  }
  s.d+=362437u*draws;
}


__device__ __forceinline__ float gaussian_at(const curandState *states,size_t idx,size_t logical,const unsigned *powers) {
  const size_t owner=idx%logical;curandState state=states[owner];
  const unsigned absolute=idx/logical,cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  if(absolute==0&&cached)return state.boxmuller_extra;
  const unsigned ordinal=absolute-cached,target=(ordinal/2)*2;
  sparse_jump(state,target,powers);
  const unsigned u=curand(&state),v=curand(&state);const float2 pair=_curand_box_muller(u,v);
  return ordinal&1u?pair.y:pair.x;
}
__global__ void resolve_rows(const float *input,const curandState *states,int *rows,size_t width,size_t batch,size_t logical,
    const unsigned char *known,const unsigned *powers,float noise,float threshold,bool negative) {
  const size_t row=blockIdx.x,col0=threadIdx.x;if(row>=batch)return;
  if(known[row]){if(col0==0)rows[row]=1;return;}
  bool uncertain=false;
  // First resolve all deterministic C/CLEAN evidence; no RNG calculations.
  for(size_t base=0;base<width;base+=blockDim.x) {
    const size_t col=base+col0;
    int decision=0;
    if(col<width) {
      const size_t idx=row*width+col;const float raw=input[idx];
      if(idx<logical&&states[idx].boxmuller_flag==EXTRA_FLAG_NORMAL)
        decision=actual_cached_clip(raw,noise,states[idx].boxmuller_extra,threshold,negative)?1:0;
      else decision=row_classify(raw,noise,threshold,negative);
      // NaN cannot satisfy either native clipping comparison.
      uncertain|=decision==2&&!isnan(raw);
    }
    if(__syncthreads_or(decision==1)){if(col0==0)rows[row]=1;return;}
  }
  if(!__syncthreads_or(uncertain))return;
  // Only unresolved rows need their original per-position Gaussian values.
  for(size_t base=0;base<width;base+=blockDim.x) {
    bool clipped=false;const size_t col=base+col0;
    if(col<width) {
      const size_t idx=row*width+col;const float raw=input[idx];
      if(idx<logical&&states[idx].boxmuller_flag==EXTRA_FLAG_NORMAL)
        clipped=actual_cached_clip(raw,noise,states[idx].boxmuller_extra,threshold,negative);
      else if(!isnan(raw)&&row_classify(raw,noise,threshold,negative)==2) {
        const float value=__fmaf_rn(noise,gaussian_at(states,idx,logical,powers),raw);
        clipped=value>=threshold||(negative&&value<=-threshold);
      }
    }
    if(__syncthreads_or(clipped)){if(col0==0)rows[row]=1;return;}
  }
  // No clip: preserve the caller's initial row value, as the native kernel does.
}
__global__ void gaussian_probe(float *actual,float *expected,const curandState *states,const unsigned long long *indices,
    size_t n,size_t logical,const unsigned *powers) {
  const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
  const size_t idx=indices[i],owner=idx%logical,absolute=idx/logical;
  curandState state=states[owner];float value=0;
  for(size_t j=0;j<=absolute;++j)value=curand_normal(&state);
  expected[i]=value;actual[i]=gaussian_at(states,idx,logical,powers);
}

__global__ void commit_threads(int *rows,int *any,curandState *states,size_t total,size_t batch,size_t logical,
    const unsigned *fixed,unsigned low) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(tid>=logical)return;
  curandState state=states[tid];const unsigned cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  if(cached)state.boxmuller_flag=0;
  const unsigned length=static_cast<unsigned>(1+(total-1-tid)/logical)-cached;
  if(length) {
    const unsigned target=((length-1)/2)*2;
    fixed_transform(state,fixed+(target==low?0:800));state.d+=362437u*target;
    const unsigned u=curand(&state),v=curand(&state);const float2 pair=_curand_box_muller(u,v);
    state.boxmuller_extra=pair.y;state.boxmuller_flag=length&1u;
  }
  states[tid]=state;atomicAdd(any,1);
}
struct Plan {
  size_t width=0,batch=0,logical=0;int blocks=0,threads=0,last_path=-1;
  unsigned limit=0,low=0;unsigned *fixed=nullptr,*powers=nullptr;unsigned char *known=nullptr;int *missing=nullptr,*host=nullptr;
  bool stream_bound=false;cudaStream_t stream=nullptr;
};
void destroy(void *pointer) {
  auto *p=static_cast<Plan*>(pointer);if(!p)return;
  cudaFree(p->fixed);cudaFree(p->powers);cudaFree(p->known);cudaFree(p->missing);if(p->host)cudaFreeHost(p->host);delete p;
}
void *create(size_t width,size_t batch,int blocks,int threads,int bits,unsigned low,unsigned high,
    const unsigned *powers,const unsigned *fixed,unsigned limit) {
  if(!width||!batch||width>SIZE_MAX/batch||batch>INT32_MAX||blocks<=0||threads<32||threads>1024||threads%32||
      bits<1||bits>31||!powers||!fixed||!limit)return nullptr;
  const size_t logical=static_cast<size_t>(blocks)*threads,total=width*batch;
  const size_t q=total/logical,max_length=(total-1)/logical+1;
  if(logical>INT32_MAX||q<2||max_length>UINT32_MAX-1||(1ull<<bits)<=((max_length+1)/2)||low!=2*((q-2)/2)||high!=2*(q/2))return nullptr;
  auto *p=new Plan;p->width=width;p->batch=batch;p->logical=logical;p->blocks=blocks;p->threads=threads;p->low=low;p->limit=limit;
  if(cudaMalloc(reinterpret_cast<void**>(&p->powers),bits*800*sizeof(unsigned))!=cudaSuccess||
      cudaMalloc(reinterpret_cast<void**>(&p->known),batch)!=cudaSuccess||
      cudaMalloc(reinterpret_cast<void**>(&p->fixed),1600*sizeof(unsigned))!=cudaSuccess||
      cudaMalloc(reinterpret_cast<void**>(&p->missing),2*sizeof(int))!=cudaSuccess||
      cudaHostAlloc(reinterpret_cast<void**>(&p->host),2*sizeof(int),cudaHostAllocDefault)!=cudaSuccess||
      cudaMemcpy(p->powers,powers,bits*800*sizeof(unsigned),cudaMemcpyHostToDevice)!=cudaSuccess||
      cudaMemcpy(p->fixed,fixed,1600*sizeof(unsigned),cudaMemcpyHostToDevice)!=cudaSuccess){destroy(p);return nullptr;}
  p->host[0]=p->host[1]=-1;return p;
}
int attempt(void *pointer,const float *input,int *rows,int *any,void *states,size_t width,size_t batch,
    float noise,float bound,float resolution,float asymmetry,int options,int blocks,int threads,int variant,void *stream_pointer) {
  auto *p=static_cast<Plan*>(pointer);const auto stream=static_cast<cudaStream_t>(stream_pointer);
  if(p){p->last_path=2;p->host[0]=p->host[1]=-1;}
  const float threshold=sout_j0_flag_only_threshold(bound,resolution);
  if(!p||p->width!=width||p->batch!=batch||p->blocks!=blocks||p->threads!=threads||!input||!rows||!any||!states||
      noise<=0||!std::isfinite(noise)||!std::isfinite(threshold)||asymmetry!=0.f||(options&~4)||variant!=0||
      (p->stream_bound&&p->stream!=stream))return DECLINE;
  cudaStreamCaptureStatus capture;auto error=cudaStreamIsCapturing(stream,&capture);if(error!=cudaSuccess)return error;
  if(capture!=cudaStreamCaptureStatusNone)return DECLINE;
  if(!p->stream_bound){p->stream=stream;p->stream_bound=true;}
  error=cudaMemsetAsync(p->missing,0,2*sizeof(int),stream);if(error!=cudaSuccess)return error;
  prove_rows<<<batch,32,0,stream>>>(input,static_cast<const curandState*>(states),width,batch,p->logical,p->limit,noise,threshold,options&4,p->known,p->missing);
  prove_threads<<<blocks,threads,0,stream>>>(input,static_cast<const curandState*>(states),width*batch,p->logical,p->limit,noise,threshold,options&4,p->missing);
  error=cudaGetLastError();if(error!=cudaSuccess)return error;
  error=cudaMemcpyAsync(p->host,p->missing,2*sizeof(int),cudaMemcpyDeviceToHost,stream);if(error!=cudaSuccess)return error;
  error=cudaStreamSynchronize(stream);if(error!=cudaSuccess)return error;
  if(p->host[1]){p->last_path=1;return DECLINE;}
  resolve_rows<<<batch,256,0,stream>>>(input,static_cast<const curandState*>(states),rows,width,batch,p->logical,p->known,p->powers,noise,threshold,options&4);
  error=cudaGetLastError();if(error!=cudaSuccess)return error;
  commit_threads<<<blocks,threads,0,stream>>>(rows,any,static_cast<curandState*>(states),width*batch,batch,p->logical,p->fixed,p->low);
  error=cudaGetLastError();if(error==cudaSuccess)p->last_path=0;return error;
}
}
#define COVER_ARGS void *pointer,float *output,const float *input,const float *scales,int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,float resolution,float out_scale,float asymmetry,const float *mapping,int options,int blocks,int threads,int variant,void *stream
#define COVER_PASS pointer,input,rows,any,states,width,batch,noise,bound,resolution,asymmetry,options,blocks,threads,variant,stream
#define DEFINE_COVER(PREFIX,LIMIT) \
extern "C" void *PREFIX##_sparse_create(size_t w,size_t b,int blocks,int threads,int bits,unsigned low,unsigned high,const unsigned *powers,const unsigned *fixed){return sout_thread_rows::create(w,b,blocks,threads,bits,low,high,powers,fixed,LIMIT);} \
extern "C" void PREFIX##_sparse_destroy(void *p){sout_thread_rows::destroy(p);} \
extern "C" int PREFIX##_sparse_last_fallback(void *p){return p?static_cast<sout_thread_rows::Plan*>(p)->last_path:-1;} \
extern "C" int PREFIX##_sparse_missing(void *p,int *values){if(!p||!values)return -1;auto *q=static_cast<sout_thread_rows::Plan*>(p);values[0]=q->host[0];values[1]=q->host[1];return 0;} \
extern "C" int PREFIX##_try(COVER_ARGS){return sout_thread_rows::attempt(COVER_PASS);} \
extern "C" int PREFIX##_flag_sparse(COVER_ARGS){const int code=sout_thread_rows::attempt(COVER_PASS);if(code!=sout_thread_rows::DECLINE)return code;return sout_j0_flag_certified(output,input,scales,rows,any,states,width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream);}
DEFINE_COVER(sout_t256,256)
DEFINE_COVER(sout_t8192,8192)

extern "C" int sout_t8192_gaussian_probe(void *pointer,float *actual,float *expected,const void *states,
    const unsigned long long *indices,size_t n,void *stream) {
  auto *p=static_cast<sout_thread_rows::Plan*>(pointer);
  if(!p||!actual||!expected||!states||!indices||!n)return cudaErrorInvalidValue;
  sout_thread_rows::gaussian_probe<<<(n+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(actual,expected,
      static_cast<const curandState*>(states),indices,n,p->logical,p->powers);
  return cudaGetLastError();
}
