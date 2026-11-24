/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Private primitive only. The caller must prove the complete changed-row set
 * within one epoch. No simulator hook or training caller is provided.
 */
#include "flag_sparse_256.cu"

constexpr unsigned CACHED_CAPACITY=16;
constexpr unsigned CACHED_CLIP=0x80000000u;
constexpr unsigned CACHED_ORDINAL=0x7fffffffu;

// Positions describe the raw array, independently of the current RNG cache
// phase. Keep certified clips as well as uncertainties to preserve the exact
// original per-logical-thread any-count, rather than just an overflow boolean.
__global__ void cached_full_classify(const float *input,size_t total,float noise,
    float threshold,bool neg,unsigned *positions,unsigned *counts,int *overflow) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  if(tid>=total)return;
  const size_t length=1+(total-1-tid)/stride;
  unsigned count=0;
  for(size_t base=0;base<length;base+=4) {
    float raw[4];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<length)raw[u]=input[tid+(base+u)*stride];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<length) {
      const int decision=flag_classify(raw[u],noise,threshold,neg);
      if(decision) {
        if(count==CACHED_CAPACITY){atomicExch(overflow,1);return;}
        positions[count*stride+tid]=static_cast<unsigned>(base+u)|(decision==1?CACHED_CLIP:0);
        ++count;
      }
    }
  }
  counts[tid]=count;
}

#include "cached_parallel_native.inc"
#include "cached_adjacent_native.inc"

__global__ void cached_changed_mask(const int *rows,unsigned char *mask,int count,
    size_t batch,int *overflow) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const int row=rows[i];
  if(row<0||static_cast<size_t>(row)>=batch){atomicExch(overflow,2);return;}
  mask[row]=1;
}

__global__ void cached_filter(unsigned *positions,unsigned *counts,
    const unsigned char *mask,size_t width,size_t total) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  if(tid>=total)return;
  const unsigned count=counts[tid];unsigned kept=0;
  for(unsigned i=0;i<count;++i) {
    const unsigned entry=positions[i*stride+tid];
    const size_t idx=tid+static_cast<size_t>(entry&CACHED_ORDINAL)*stride;
    if(!mask[idx/width])positions[kept++*stride+tid]=entry;
  }
  counts[tid]=kept;
}

// Advance compact-row/column coordinates without division in the scan loop.
struct CachedRowIndex {
  unsigned row,col,width,step_row,step_col;
  __device__ CachedRowIndex(size_t tid,size_t stride,size_t width_value):
      row(tid/width_value),col(tid%width_value),width(width_value),
      step_row(stride/width_value),step_col(stride%width_value) {}
  __device__ void next(){row+=step_row;col+=step_col;if(col>=width){col-=width;++row;}}
};

__global__ void cached_update_classify(const float *input,const int *rows,int count,
    size_t width,size_t batch,float noise,float threshold,bool neg,
    unsigned *positions,unsigned *counts,int *overflow) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  const size_t total=width*static_cast<size_t>(count);
  CachedRowIndex index(tid,stride,width);
  for(size_t compact=tid;compact<total;compact+=stride,index.next()) {
    const int row=rows[index.row];
    if(row<0||static_cast<size_t>(row)>=batch)continue;
    const size_t idx=static_cast<size_t>(row)*width+index.col;
    const int decision=flag_classify(input[idx],noise,threshold,neg);
    if(decision) {
      // Map only retained entries to their original logical RNG thread.
      const size_t owner=idx%stride;const unsigned ordinal=idx/stride;
      const unsigned slot=atomicAdd(counts+owner,1u);
      if(slot>=CACHED_CAPACITY){atomicExch(overflow,1);return;}
      positions[slot*stride+owner]=ordinal|(decision==1?CACHED_CLIP:0);
    }
  }
}

__global__ void cached_finalize(const float *input,int *rows,int *any,curandState *states,
    size_t width,size_t total,float noise,float threshold,bool neg,
    unsigned *positions,const unsigned *counts,const unsigned *powers,
    const unsigned *fixed,unsigned low) {
  const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t stride=static_cast<size_t>(blockDim.x)*gridDim.x;
  if(tid>=total)return;
  const unsigned count=counts[tid];
  // Each thread owns one scratch column. Global-memory insertion sort avoids
  // a dynamically indexed sixteen-register local array for mostly empty lists.
  for(unsigned i=1;i<count;++i) {
    const unsigned value=positions[i*stride+tid];unsigned j=i;
    while(j&&((positions[(j-1)*stride+tid]&CACHED_ORDINAL)>(value&CACHED_ORDINAL))) {
      positions[j*stride+tid]=positions[(j-1)*stride+tid];--j;
    }
    positions[j*stride+tid]=value;
  }
  curandState state=states[tid];bool exceeded=false;
  const unsigned cached=state.boxmuller_flag==EXTRA_FLAG_NORMAL;
  if(cached) {
    if(sparse_exact(input[tid],noise,state.boxmuller_extra,threshold,neg)) {
      rows[tid/width]=1;exceeded=true;
    }
    state.boxmuller_flag=0;
  }
  const unsigned length=static_cast<unsigned>(1+(total-1-tid)/stride)-cached;
  unsigned drawn=0;float2 pair{};
  for(unsigned i=0;i<count;++i) {
    const unsigned entry=positions[i*stride+tid],absolute=entry&CACHED_ORDINAL;
    // Arbitrary incoming cached extras need the exact check above, even when
    // the raw value is certified for every newly generated SDK normal.
    if(absolute<cached)continue;
    const size_t idx=tid+static_cast<size_t>(absolute)*stride;
    if(entry&CACHED_CLIP){rows[idx/width]=1;exceeded=true;continue;}
    const unsigned ordinal=absolute-cached,target=(ordinal/2)*2;
    if(drawn!=target+2) {
      sparse_jump(state,target-drawn,powers);
      const unsigned u=curand(&state),v=curand(&state);
      pair=_curand_box_muller(u,v);drawn=target+2;
    }
    if(sparse_exact(input[idx],noise,(ordinal&1)?pair.y:pair.x,threshold,neg)) {
      rows[idx/width]=1;exceeded=true;
    }
  }
  if(length) {
    const unsigned target=((length-1)/2)*2;
    if(drawn!=target+2) {
      if(drawn==0) {
        sparse_transform(state,fixed+(target==low?0:800));state.d+=362437u*target;
      } else sparse_jump(state,target-drawn,powers);
      const unsigned u=curand(&state),v=curand(&state);pair=_curand_box_muller(u,v);
    }
    state.boxmuller_extra=pair.y;state.boxmuller_flag=length&1u;
  }
  states[tid]=state;if(exceeded)atomicAdd(any,1);
}

struct CachedPlan {
  SparsePlan *base=nullptr;unsigned char *mask=nullptr;
  bool valid=false,stream_bound=false,negative=false;
  const float *input=nullptr;cudaStream_t stream=nullptr;
  float noise=0,threshold=0;uint64_t epoch=0;int last_path=-1;
};
extern "C" void sout_cached_destroy(void *pointer) {
  auto *p=static_cast<CachedPlan*>(pointer);if(!p)return;
  cudaFree(p->mask);sout_sparse_destroy(p->base);delete p;
}
extern "C" void *sout_cached_create(size_t width,size_t batch,int blocks,int threads,
    int bits,unsigned low,unsigned high,const unsigned *powers,const unsigned *fixed) {
  auto *base=static_cast<SparsePlan*>(sout_sparse_create(width,batch,blocks,threads,bits,low,high,powers,fixed));
  if(!base)return nullptr;
  if(width>INT32_MAX||batch>INT32_MAX||base->logical>INT32_MAX||
     (width*batch-1)/base->logical>=CACHED_ORDINAL) {
    sout_sparse_destroy(base);return nullptr;
  }
  auto *p=new CachedPlan;p->base=base;
  // The legacy sparse plan remains capacity16; only this cached owner
  // replaces its scratch with a larger list. Classification/RNG math is unchanged.
  cudaFree(base->positions);base->positions=nullptr;
  if(cudaMalloc(reinterpret_cast<void**>(&base->positions),base->logical*CACHED_CAPACITY*sizeof(unsigned))!=cudaSuccess) {
    sout_cached_destroy(p);return nullptr;
  }
  if(cudaMalloc(reinterpret_cast<void**>(&p->mask),batch)!=cudaSuccess){sout_cached_destroy(p);return nullptr;}
  return p;
}
extern "C" int sout_cached_reset(void *pointer) {
  auto *p=static_cast<CachedPlan*>(pointer);if(!p)return -1;
  p->valid=false;p->input=nullptr;p->epoch=0;return 0;
}
extern "C" int sout_cached_last_path(void *pointer) {
  auto *p=static_cast<CachedPlan*>(pointer);return p?p->last_path:-1;
}
extern "C" int sout_cached_last_fallback(void *pointer) {
  const int path=sout_cached_last_path(pointer);
  return path<0?-1:(path==4?2:((path==3||path==5)?1:0));
}
extern "C" int sout_cached_test_jump(void *pointer,void *out,const void *in,size_t n,
    const unsigned *gaps,int mode,void *stream) {
  auto *p=static_cast<CachedPlan*>(pointer);
  return sout_sparse_test_jump(p?p->base:nullptr,out,in,n,gaps,mode,stream);
}

// last_path:0full build,1changed rows,2unchanged,3capacity fallback,
// 4unsupported fallback,5invalid changed-row index fallback.
extern "C" int sout_flag_cached(void *pointer,float *output,const float *input,const float *scales,
    int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,
    float resolution,float out_scale,float asymmetry,const float *mapping,int options,
    int blocks,int threads,int variant,void *stream_pointer,const int *changed_rows,
    int changed_count,uint64_t epoch) {
  auto *p=static_cast<CachedPlan*>(pointer);float threshold=0;
  const auto stream=static_cast<cudaStream_t>(stream_pointer);
  auto fallback=[&](int path) {
    if(p){p->valid=false;p->last_path=path;}
    return sout_flag_certified(output,input,scales,rows,any,states,width,batch,noise,bound,
        resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,stream_pointer);
  };
  if(!p||p->base->width!=width||p->base->batch!=batch||p->base->blocks!=blocks||
     p->base->threads!=threads||asymmetry!=0.f||variant!=0||!input||!rows||!any||!states||
     noise<=0.f||!std::isfinite(noise)||(options&~4)||!clip_threshold(bound,resolution,threshold)||
     changed_count< -1||(changed_count>0&&(!changed_rows||static_cast<size_t>(changed_count)>batch))||
     (p->stream_bound&&stream!=p->stream))return fallback(4);
  cudaStreamCaptureStatus capture;
  auto error=cudaStreamIsCapturing(stream,&capture);if(error!=cudaSuccess)return error;
  if(capture!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
  if(!p->stream_bound){p->stream=stream;p->stream_bound=true;}
  auto *q=p->base;
  const bool reuse=p->valid&&epoch&&epoch==p->epoch&&input==p->input&&
      noise==p->noise&&threshold==p->threshold&&bool(options&4)==p->negative&&changed_count>=0;
  const int path=reuse?(changed_count?1:2):0;
  if(path!=2) {
    error=cudaMemsetAsync(q->overflow,0,sizeof(int),stream);if(error!=cudaSuccess)return error;
    if(path==0) {
      if(sout_cached_parallel::partitions==0) {
        cached_full_classify<<<blocks,threads,0,stream>>>(input,width*batch,noise,threshold,options&4,
            q->positions,q->counts,q->overflow);
      } else {
        error=cudaMemsetAsync(q->counts,0,q->logical*sizeof(unsigned),stream);if(error!=cudaSuccess)return error;
        ++sout_cached_parallel::calls;
        const size_t total=width*batch;
        if(sout_cached_adjacent::enabled&&sout_cached_parallel::partitions==8&&
           total<=size_t(128256)*81920&&total%4==0&&q->logical%4==0&&
           (reinterpret_cast<uintptr_t>(input)&15u)==0) {
          ++sout_cached_adjacent::calls;
          sout_cached_adjacent::adjacent<32><<<(q->logical/4*32+255)/256,256,0,stream>>>(
              input,total,q->logical,noise,threshold,options&4,q->positions,q->counts,q->overflow);
        } else {
          if(sout_cached_adjacent::enabled)++sout_cached_adjacent::declines;
          sout_cached_parallel::classify<<<blocks*sout_cached_parallel::partitions,threads,0,stream>>>(
              input,total,q->logical,sout_cached_parallel::partitions,noise,threshold,options&4,
              q->positions,q->counts,q->overflow);
        }
      }
    } else {
      error=cudaMemsetAsync(p->mask,0,batch,stream);if(error!=cudaSuccess)return error;
      cached_changed_mask<<<(static_cast<size_t>(changed_count)+255)/256,256,0,stream>>>(changed_rows,p->mask,changed_count,batch,q->overflow);
      cached_filter<<<blocks,threads,0,stream>>>(q->positions,q->counts,p->mask,width,width*batch);
      cached_update_classify<<<blocks,threads,0,stream>>>(input,changed_rows,changed_count,width,batch,
          noise,threshold,options&4,q->positions,q->counts,q->overflow);
    }
    error=cudaGetLastError();if(error!=cudaSuccess){p->valid=false;return error;}
    error=cudaMemcpyAsync(q->host,q->overflow,sizeof(int),cudaMemcpyDeviceToHost,stream);if(error!=cudaSuccess)return error;
    error=cudaStreamSynchronize(stream);if(error!=cudaSuccess)return error;
    if(*q->host)return fallback(*q->host==2?5:3);
  }
  cached_finalize<<<blocks,threads,0,stream>>>(input,rows,any,static_cast<curandState*>(states),
      width,width*batch,noise,threshold,options&4,q->positions,q->counts,q->powers,q->fixed,q->low);
  error=cudaGetLastError();p->valid=error==cudaSuccess;
  if(p->valid){p->input=input;p->noise=noise;p->threshold=threshold;p->negative=options&4;p->epoch=epoch;p->last_path=path;}
  return error;
}
