// Private full-cache scan only. Original decision math and RNG finalizer remain.
// Each original logical RNG owner is scanned in disjoint ordinal intervals.
// Retained entries use atomic scratch slots; original finalize sorts ordinals.
// Overflow goes through the unchanged full fallback before RNG/row mutation.
namespace sout_cached_parallel {
thread_local int partitions=0;
thread_local unsigned long long calls=0;
__global__ void classify(const float *input,size_t total,size_t logical,int parts,
    float noise,float threshold,bool neg,unsigned *positions,unsigned *counts,int *overflow) {
  const size_t physical=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t owner=physical%logical,part=physical/logical;
  if(owner>=total||part>=static_cast<size_t>(parts))return;
  const size_t length=1+(total-1-owner)/logical;
  const size_t first=length*part/parts,last=length*(part+1)/parts;
  for(size_t base=first;base<last;base+=4) {
    float raw[4];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<last)raw[u]=input[owner+(base+u)*logical];
    #pragma unroll
    for(int u=0;u<4;++u)if(base+u<last) {
      const int decision=flag_classify(raw[u],noise,threshold,neg);
      if(decision) {
        const unsigned slot=atomicAdd(counts+owner,1u);
        if(slot>=CACHED_CAPACITY){atomicExch(overflow,1);return;}
        positions[slot*logical+owner]=static_cast<unsigned>(base+u)|(decision==1?CACHED_CLIP:0);
      }
    }
  }
}
}
extern "C" int sout_cached_parallel_config(int parts) {
  if(parts!=0&&parts!=2&&parts!=4&&parts!=8)return -1;
  sout_cached_parallel::partitions=parts;return 0;
}
extern "C" int sout_cached_parallel_state(){return sout_cached_parallel::partitions;}
extern "C" unsigned long long sout_cached_parallel_calls(){return sout_cached_parallel::calls;}
