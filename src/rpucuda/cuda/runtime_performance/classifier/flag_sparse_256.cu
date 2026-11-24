/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Private discarded-flags primitive. No simulator hook or training caller.
 */
#include "flag_certified.cu"

constexpr unsigned SPARSE_CAPACITY=256;
// Apply an exact 160-bit linear transform. All input words are read before
// replacing state; unsigned arithmetic is deliberate, including Weyl wrap.
__device__ __forceinline__ void sparse_transform(curandState &s,const unsigned *table) {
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
__device__ __forceinline__ void sparse_jump(curandState &s,unsigned draws,const unsigned *powers) {
  unsigned pairs=draws/2,bit=0;
  while(pairs) {
    if(pairs&1u)sparse_transform(s,powers+bit*800);
    pairs>>=1;++bit;
  }
  s.d+=362437u*draws;
}
__device__ __forceinline__ bool sparse_exact(float raw,float noise,float normal,float threshold,bool neg) {
  const float value=__fmaf_rn(noise,normal,raw);
  return value>=threshold||(neg&&value<=-threshold);
}

__global__ void sparse_classify(const float *input,int *rows,const curandState *states,
    size_t width,size_t total,float noise,float threshold,bool neg,
    unsigned *positions,unsigned *counts,unsigned char *clipped,int *overflow) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  if(tid>=total)return;
  const curandState state=states[tid];unsigned count=0;bool exceeded=false;
  const unsigned cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  if(cached && sparse_exact(input[tid],noise,state.boxmuller_extra,threshold,neg)) {
    rows[tid/width]=1;exceeded=true;
  }
  const size_t first=tid+cached*stride;
  const size_t length=first<total?1+(total-1-first)/stride:0;
  // Independent loads permit memory-level parallelism; scratch holds only
  // positions, rather than sixteen live registers per RNG thread.
  for(size_t base=0;base<length;base+=4) {
    float raw[4];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<length)raw[u]=input[first+(base+u)*stride];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<length) {
      const int decision=flag_classify(raw[u],noise,threshold,neg);
      if(decision==1){rows[(first+(base+u)*stride)/width]=1;exceeded=true;}
      if(decision==2) {
        if(count==SPARSE_CAPACITY){atomicExch(overflow,1);return;}
        positions[count*stride+tid]=static_cast<unsigned>(base+u);++count;
      }
    }
  }
  counts[tid]=count;clipped[tid]=exceeded;
}

__global__ void sparse_finalize(const float *input,int *rows,int *any,curandState *states,
    size_t width,size_t total,float noise,float threshold,bool neg,
    const unsigned *positions,const unsigned *counts,const unsigned char *clipped,
    const unsigned *powers,const unsigned *fixed,unsigned low) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  if(tid>=total)return;
  curandState state=states[tid];bool exceeded=clipped[tid];
  const unsigned cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  if(cached)state.boxmuller_flag=0;
  const size_t first=tid+cached*stride;
  const unsigned length=first<total?static_cast<unsigned>(1+(total-1-first)/stride):0;
  if(length) {
    const unsigned count=counts[tid];unsigned drawn=0;float2 pair{};
    for(unsigned i=0;i<count;++i) {
      const unsigned ordinal=positions[i*stride+tid],target=(ordinal/2)*2;
      if(drawn!=target+2) {
        sparse_jump(state,target-drawn,powers);
        const unsigned u=curand(&state),v=curand(&state);
        pair=_curand_box_muller(u,v);drawn=target+2;
      }
      const size_t idx=first+static_cast<size_t>(ordinal)*stride;
      if(sparse_exact(input[idx],noise,(ordinal&1)?pair.y:pair.x,threshold,neg)) {
        rows[idx/width]=1;exceeded=true;
      }
    }
    const unsigned final_target=((length-1)/2)*2;
    if(drawn!=final_target+2) {
      if(count==0) {
        sparse_transform(state,fixed+(final_target==low?0:800));
        state.d+=362437u*final_target;
      } else sparse_jump(state,final_target-drawn,powers);
      const unsigned u=curand(&state),v=curand(&state);
      pair=_curand_box_muller(u,v);
    }
    state.boxmuller_extra=pair.y;state.boxmuller_flag=length&1u;
  }
  states[tid]=state;if(exceeded)atomicAdd(any,1);
}

struct SparsePlan {
  size_t width,batch,logical;int blocks,threads;
  unsigned low;unsigned *powers=nullptr,*fixed=nullptr,*positions=nullptr,*counts=nullptr;
  unsigned char *clipped=nullptr;int *overflow=nullptr,*host=nullptr;
  int last_fallback=-1;
};
extern "C" void sout_sparse_destroy(void *pointer) {
  auto *p=static_cast<SparsePlan*>(pointer);if(!p)return;
  cudaFree(p->powers);cudaFree(p->fixed);cudaFree(p->positions);cudaFree(p->counts);
  cudaFree(p->clipped);cudaFree(p->overflow);if(p->host)cudaFreeHost(p->host);delete p;
}
extern "C" void *sout_sparse_create(size_t width,size_t batch,int blocks,int threads,
    int bits,unsigned low,unsigned high,const unsigned *powers,const unsigned *fixed) {
  if(!width||!batch||width>SIZE_MAX/batch||blocks<=0||threads<32||threads>1024||
      threads%32||bits<1||bits>31||!powers||!fixed)return nullptr;
  const size_t logical=static_cast<size_t>(blocks)*threads,total=width*batch;
  const size_t max_length=(total-1)/logical+1,q=total/logical;
  if(max_length>UINT32_MAX-1||low!=(q<2?0:2*((q-2)/2))||high!=2*(q/2)||
     (1ull<<bits)<=((max_length+1)/2))return nullptr;
  auto *p=new SparsePlan;p->width=width;p->batch=batch;p->logical=logical;
  p->blocks=blocks;p->threads=threads;p->low=low;
  #define ALLOC(ptr,bytes) if(cudaMalloc(reinterpret_cast<void**>(&ptr),bytes)!=cudaSuccess){sout_sparse_destroy(p);return nullptr;}
  ALLOC(p->powers,bits*800*sizeof(unsigned));ALLOC(p->fixed,1600*sizeof(unsigned));
  ALLOC(p->positions,logical*SPARSE_CAPACITY*sizeof(unsigned));ALLOC(p->counts,logical*sizeof(unsigned));
  ALLOC(p->clipped,logical);ALLOC(p->overflow,sizeof(int));
  #undef ALLOC
  if(cudaHostAlloc(reinterpret_cast<void**>(&p->host),sizeof(int),cudaHostAllocDefault)!=cudaSuccess||
     cudaMemcpy(p->powers,powers,bits*800*sizeof(unsigned),cudaMemcpyHostToDevice)!=cudaSuccess||
     cudaMemcpy(p->fixed,fixed,1600*sizeof(unsigned),cudaMemcpyHostToDevice)!=cudaSuccess) {
    sout_sparse_destroy(p);return nullptr;
  }
  return p;
}
extern "C" int sout_sparse_last_fallback(void *p){return p?static_cast<SparsePlan*>(p)->last_fallback:-1;}

extern "C" int sout_flag_sparse(void *pointer,float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,void *stream_pointer) {
  auto *p=static_cast<SparsePlan*>(pointer);float threshold;
  if(p)p->last_fallback=-1;
  if(!p||p->width!=width||p->batch!=batch||p->blocks!=blocks||p->threads!=threads||
     asymmetry!=0.f||variant!=0||!input||!rows||!any||!states||
     noise<=0.f||!std::isfinite(noise)||(options&~4)||!clip_threshold(bound,resolution,threshold)) {
    if(p)p->last_fallback=2;
    return sout_flag_certified(output,input,scales,rows,any,states,width,batch,noise,bound,
        resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream_pointer);
  }
  const auto stream=static_cast<cudaStream_t>(stream_pointer);
  cudaError_t e=cudaMemsetAsync(p->overflow,0,sizeof(int),stream);if(e!=cudaSuccess)return e;
  sparse_classify<<<blocks,threads,0,stream>>>(input,rows,static_cast<const curandState*>(states),
      width,width*batch,noise,threshold,options&4,p->positions,p->counts,p->clipped,p->overflow);
  e=cudaGetLastError();if(e!=cudaSuccess)return e;
  e=cudaMemcpyAsync(p->host,p->overflow,sizeof(int),cudaMemcpyDeviceToHost,stream);if(e!=cudaSuccess)return e;
  e=cudaStreamSynchronize(stream);if(e!=cudaSuccess)return e;
  p->last_fallback=*p->host?1:0;
  if(*p->host)return sout_flag_certified(output,input,scales,rows,any,states,width,batch,noise,bound,
      resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream_pointer);
  sparse_finalize<<<blocks,threads,0,stream>>>(input,rows,any,static_cast<curandState*>(states),
      width,width*batch,noise,threshold,options&4,p->positions,p->counts,p->clipped,p->powers,p->fixed,p->low);
  return cudaGetLastError();
}

// Qualification-only matrix oracle: preserve all Gaussian/cache fields and
// compare exact integer transitions with the original CUDA SDK skipahead.
__global__ void sparse_jump_test(curandState *out,const curandState *in,size_t n,
    const unsigned *gaps,const unsigned *powers,const unsigned *fixed,unsigned low,unsigned high,int mode) {
  const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
  curandState state=in[i];const unsigned gap=gaps[i];
  if(mode==0)skipahead(static_cast<unsigned long long>(gap),&state);
  else if(mode==1)sparse_jump(state,gap,powers);
  else {sparse_transform(state,fixed+(gap==low?0:800));state.d+=362437u*gap;}
  out[i]=state;
}
extern "C" int sout_sparse_test_jump(void *pointer,void *out,const void *in,size_t n,
    const unsigned *gaps,int mode,void *stream) {
  auto *p=static_cast<SparsePlan*>(pointer);
  if(!p||!out||!in||!gaps||!n||mode<0||mode>2)return cudaErrorInvalidValue;
  sparse_jump_test<<<(n+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(
      static_cast<curandState*>(out),static_cast<const curandState*>(in),n,gaps,p->powers,p->fixed,p->low,0,mode);
  return cudaGetLastError();
}
