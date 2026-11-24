// Standalone component: no native interposer, retained owner or private allocation.
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include "dac_compact_validation.hpp"
namespace sout_dac_compact {
constexpr unsigned WarpRows=Threads/32;
static_assert(Threads==512 && Threads%32==0);
using Scan=cub::BlockScan<unsigned,Threads,cub::BLOCK_SCAN_WARP_SCANS>;
using Reduce32=cub::BlockReduce<unsigned,Threads>;
using Reduce64=cub::BlockReduce<unsigned long long,Threads>;
union Temp {Scan::TempStorage scan;Reduce32::TempStorage reduce32;Reduce64::TempStorage reduce64;};
struct BitOr {
  __device__ __forceinline__ unsigned operator()(unsigned a,unsigned b)const{return a|b;}
};
// convert_four<Certify,Audit> is generated from the unchanged original converter
// body, and is placed immediately before this file in the frozen translation unit.
template<bool Certify,bool Audit>
__global__ __launch_bounds__(Threads) void compact_ptxscan(RPU::SoutPreparedHeadView view,
    const sout_prepared_dac_interval::Constants* rows,float bound,float res,
    int* indices,float* values,unsigned* counts,unsigned* row_flags,unsigned* flags,
    unsigned long long* stats) {
  const unsigned lane=threadIdx.x&31u,warp=threadIdx.x>>5;
  const size_t row=static_cast<size_t>(blockIdx.x)*WarpRows+warp;
  // Every lane in an out-of-range warp exits together. No block collective
  // follows; partial final blocks cannot strand another warp at a barrier.
  if(row>=view.batch)return;
  const size_t groups=view.width/4,arena=row*Capacity;
  const auto c=rows[row];
  unsigned carry=0,bad=0;
  unsigned long long zeros=0,certified=0,fallback=0,uncertain=0;
  for(size_t first=0;first<groups;first+=32) {
    const size_t group=first+lane;
    float v[4]={0.f,0.f,0.f,0.f};
    unsigned n=0;
    if(group<groups) {
      const float4 packed=reinterpret_cast<const float4*>(view.errors)[row*groups+group];
      const float4 out=convert_four<Certify,Audit>(packed,c,bound,res,zeros,certified,fallback,uncertain);
      v[0]=out.x;v[1]=out.y;v[2]=out.z;v[3]=out.w;
      #pragma unroll
      for(unsigned q=0;q<4;++q) {
        const bool nonzero=v[q]!=0.f;
        const float magnitude=fabsf(v[q]);
        n+=nonzero;
        if(!isfinite(v[q]))bad|=Nonfinite;
        if(magnitude>1.f)bad|=AboveOne;
        if(nonzero&&magnitude<0x1p-16f)bad|=BelowQuantum;
        if(__float_as_uint(v[q])==0x80000000u)bad|=NegativeZero;
      }
    }
    // Warp-local inclusive integer scan. The shuffle reads the preceding
    // iteration's value in every active lane before the predicated addition.
    unsigned inclusive=n;
    // PTX8.8 shfl.sync.up with c=0: predicate iff lane>=offset.
    // Same unsigned-add pattern as CUDA12.9 CUB InclusiveScanStep<uint32>.
    asm volatile("{.reg .u32 other; .reg .pred valid; "
      "shfl.sync.up.b32 other|valid, %1, 1, 0, 0xffffffff; "
      "@valid add.u32 other, other, %1; mov.u32 %0, other;}"
      : "=r"(inclusive) : "r"(inclusive));
    asm volatile("{.reg .u32 other; .reg .pred valid; "
      "shfl.sync.up.b32 other|valid, %1, 2, 0, 0xffffffff; "
      "@valid add.u32 other, other, %1; mov.u32 %0, other;}"
      : "=r"(inclusive) : "r"(inclusive));
    asm volatile("{.reg .u32 other; .reg .pred valid; "
      "shfl.sync.up.b32 other|valid, %1, 4, 0, 0xffffffff; "
      "@valid add.u32 other, other, %1; mov.u32 %0, other;}"
      : "=r"(inclusive) : "r"(inclusive));
    asm volatile("{.reg .u32 other; .reg .pred valid; "
      "shfl.sync.up.b32 other|valid, %1, 8, 0, 0xffffffff; "
      "@valid add.u32 other, other, %1; mov.u32 %0, other;}"
      : "=r"(inclusive) : "r"(inclusive));
    asm volatile("{.reg .u32 other; .reg .pred valid; "
      "shfl.sync.up.b32 other|valid, %1, 16, 0, 0xffffffff; "
      "@valid add.u32 other, other, %1; mov.u32 %0, other;}"
      : "=r"(inclusive) : "r"(inclusive));
    const unsigned aggregate=__shfl_sync(0xffffffffu,inclusive,31);
    unsigned destination=carry+inclusive-n;
    #pragma unroll
    for(unsigned q=0;q<4;++q)if(v[q]!=0.f) {
      if(destination<Capacity) {
        indices[arena+destination]=static_cast<int>(group*4+q);
        values[arena+destination]=v[q];
      }
      ++destination;
    }
    carry+=aggregate;
  }
  const unsigned row_bad=__reduce_or_sync(0xffffffffu,bad);
  if(lane==0) {
    const unsigned result=row_bad|(carry>Capacity?Overflow:0u);
    counts[row]=carry;row_flags[row]=result;
    if(result)atomicOr(flags,result);
  }
  if constexpr(Audit) {
    const unsigned long long local[]={zeros,certified,fallback,uncertain};
    #pragma unroll
    for(unsigned q=0;q<4;++q) {
      unsigned long long total=local[q];
      #pragma unroll
      for(unsigned offset=16;offset;offset>>=1)
        total+=__shfl_down_sync(0xffffffffu,total,offset);
      if(lane==0&&total)atomicAdd(stats+q,total);
    }
  }
}
}

extern "C" int sout_dac_compact_run(const RPU::SoutPreparedHeadView* view,const float* nm,
    void* rows,size_t rows_bytes,int* indices,float* values,size_t arena_elements,
    unsigned* counts,unsigned* row_flags,unsigned* flags,size_t row_elements,
    float bound,float res,float asymmetry,int variant,int audit,unsigned long long* stats,void* pointer) {
  using namespace sout_dac_compact;
  if(!valid(view,nm,rows,rows_bytes,indices,values,arena_elements,counts,row_flags,flags,row_elements,
            bound,res,asymmetry,variant,audit,stats))return Decline;
  const auto stream=static_cast<cudaStream_t>(pointer);
  cudaStreamCaptureStatus capture;
  int e=cudaStreamIsCapturing(stream,&capture);
  if(e)return e;
  if(capture!=cudaStreamCaptureStatusNone)return Decline;
  e=cudaMemsetAsync(flags,0,4,stream);
  if(!e&&audit)e=cudaMemsetAsync(stats,0,32,stream);
  if(!e) {
    sout_prepared_dac_interval::prepare<<<(view->batch+255)/256,256,0,stream>>>(
        static_cast<sout_prepared_dac_interval::Constants*>(rows),*view,nm,-bound,bound,res);
    e=cudaGetLastError();
  }
  if(!e) {
    #define LAUNCH(C,A) compact_ptxscan<C,A><<<(view->batch+WarpRows-1)/WarpRows,Threads,0,stream>>>(*view,static_cast<const sout_prepared_dac_interval::Constants*>(rows),bound,res,indices,values,counts,row_flags,flags,stats)
    if(variant){if(audit){LAUNCH(true,true);}else{LAUNCH(true,false);}}
    else{if(audit){LAUNCH(false,true);}else{LAUNCH(false,false);}}
    #undef LAUNCH
    e=cudaGetLastError();
  }
  return e;
}
