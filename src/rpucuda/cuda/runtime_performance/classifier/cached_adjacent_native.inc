// Qualified raw adjacent32 kernel, unchanged; unique private defaultOFF control.
namespace sout_cached_adjacent {
thread_local int enabled=0;
thread_local unsigned long long calls=0,declines=0;
template<int Parts>
__global__ void adjacent(const float* input,size_t total,size_t logical,
    float noise,float threshold,bool neg,unsigned* positions,unsigned* counts,int* overflow) {
  const size_t physical=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t groups=logical/4,group=physical%groups,part=physical/groups;
  const size_t owner=group*4;
  if(owner>=total||part>=Parts)return;
  // Dispatch admits total%4==0 and logical%4==0. The remainder boundary
  // lies between groups, so all four adjacent owners have this same length.
  const size_t length=1+(total-1-owner)/logical;
  const size_t first=length*part/Parts,last=length*(part+1)/Parts;
  bool disabled[4]={false,false,false,false};
  for(size_t ordinal=first;ordinal<last;++ordinal) {
    const size_t address=owner+ordinal*logical;
    // The plain C++ float4 expression was scalarized when its four consumers
    // were predicated independently. Preserve the actual single vector load.
    // Admission proves16-byte alignment and all four immutable input elements.
    float raw[4];
    const auto global=__cvta_generic_to_global(input+address);
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(raw[0]),"=f"(raw[1]),"=f"(raw[2]),"=f"(raw[3]) : "l"(global) : "memory");
    #pragma unroll
    for(int u=0;u<4;++u)if(!disabled[u]) {
      const int decision=flag_classify(raw[u],noise,threshold,neg);
      if(decision) {
        const unsigned slot=atomicAdd(counts+owner+u,1u);
        if(slot>=CACHED_CAPACITY){atomicExch(overflow,1);disabled[u]=true;}
        else positions[size_t(slot)*logical+owner+u]=unsigned(ordinal)|(decision==1?CACHED_CLIP:0);
      }
    }
    if(disabled[0]&&disabled[1]&&disabled[2]&&disabled[3])return;
  }
}

}
extern "C" int sout_cached_adjacent_native_enable(int value) {
 if(value!=0&&value!=1)return -1;
 sout_cached_adjacent::enabled=value;return 0;
}
extern "C" int sout_cached_adjacent_native_state(){return sout_cached_adjacent::enabled;}
extern "C" unsigned long long sout_cached_adjacent_native_calls(){return sout_cached_adjacent::calls;}
extern "C" unsigned long long sout_cached_adjacent_native_declines(){return sout_cached_adjacent::declines;}
