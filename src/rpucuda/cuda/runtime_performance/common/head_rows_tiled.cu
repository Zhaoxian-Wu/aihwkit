/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE.aihwkit-kernel-reference.
 * Isolated rawmatrix prototype. Explicit sequential RN-FMA is ONLY a hypothesis
 * until rawbits pass. Original ADC/noise/RNG are not called or replaced here.
 */
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>

template<int Features,int KTile>
__global__ void head_rows_tiled(const float *__restrict__ w,const float *__restrict__ x,
    float *__restrict__ output,const int *__restrict__ row_ids,size_t width,
    size_t batch,size_t selected) {
  // 256threads: lane chooses 4 adjacent groups of32 vocabulary columns;
  // warp chooses 4 token rows spaced8. Each accumulator follows k0..C-1.
  __shared__ float sw[KTile][128];
  __shared__ float sx[KTile][32];
  const unsigned tid=threadIdx.x,lane=tid%32,warp=tid/32;
  const size_t col0=static_cast<size_t>(blockIdx.x)*128;
  const size_t row0=static_cast<size_t>(blockIdx.y)*32;
  float accum[4][4]{};
  #pragma unroll 1
  for(int k0=0;k0<Features;k0+=KTile) {
    for(unsigned i=tid;i<KTile*128;i+=256) {
      const unsigned k=i/128,col=i%128;
      sw[k][col]=col0+col<width?w[static_cast<size_t>(k0+k)*width+col0+col]:0.f;
    }
    for(unsigned i=tid;i<KTile*32;i+=256) {
      const unsigned row=i/KTile,k=i%KTile;
      const size_t p=row0+row;
      const size_t actual=p<selected?(row_ids?static_cast<size_t>(row_ids[p]):p):batch;
      sx[k][row]=actual<batch?x[actual*Features+k0+k]:0.f;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<KTile;++k) {
      float weights[4],inputs[4];
      #pragma unroll
      for(int v=0;v<4;++v)weights[v]=sw[k][lane+v*32];
      #pragma unroll
      for(int r=0;r<4;++r)inputs[r]=sx[k][warp+r*8];
      #pragma unroll
      for(int r=0;r<4;++r) {
        #pragma unroll
        for(int v=0;v<4;++v)accum[r][v]=__fmaf_rn(weights[v],inputs[r],accum[r][v]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int r=0;r<4;++r) {
    const size_t p=row0+warp+r*8;
    if(p<selected) {
      const size_t actual=row_ids?static_cast<size_t>(row_ids[p]):p;
      if(actual<batch) {
        #pragma unroll
        for(int v=0;v<4;++v) {
          const size_t col=col0+lane+v*32;
          if(col<width)__stcs(output+actual*width+col,__fmaf_rn(1.f,accum[r][v],0.f));
        }
      }
    }
  }
}
extern "C" int sout_head_rows_tiled(const float *weights,const float *input,float *output,
    const int *rows,size_t width,size_t batch,size_t selected,int features,int k_tile,void *stream) {
  if(!weights||!input||!output||!width||!batch||!selected||selected>batch||
     width>std::numeric_limits<size_t>::max()/batch||width>INT32_MAX||batch>INT32_MAX||
     (features!=128&&features!=256)||(k_tile!=8&&k_tile!=16)||(!rows&&selected!=batch))
    return cudaErrorInvalidValue;
  const dim3 grid((width+127)/128,(selected+31)/32);
  if(grid.y>65535)return cudaErrorInvalidValue;
  #define LAUNCH(C,K) head_rows_tiled<C,K><<<grid,256,0,static_cast<cudaStream_t>(stream)>>>(weights,input,output,rows,width,batch,selected)
  if(features==128){if(k_tile==8){LAUNCH(128,8);}else{LAUNCH(128,16);}}
  else {if(k_tile==8){LAUNCH(256,8);}else{LAUNCH(256,16);}}
  #undef LAUNCH
  return cudaGetLastError();
}
