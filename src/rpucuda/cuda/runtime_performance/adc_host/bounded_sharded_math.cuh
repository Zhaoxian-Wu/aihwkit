// Qualified v60 mathematical functions. Byte-identical block below.
namespace sout_bounded_sharded_continuation_math {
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
}
