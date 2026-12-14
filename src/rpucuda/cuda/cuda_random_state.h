/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <curand_kernel.h>

namespace RPU {

// The device kernels use cuRAND's float distribution functions even when the
// simulated weights are double. Keep the XORWOW stream and float normal cache
// in device memory and reconstruct the vendor state in each lane's registers.
struct alignas(16) CudaRandomState {
  unsigned int d;
  unsigned int v[5];
  int boxmuller_flag;
  float boxmuller_extra;

  __device__ __forceinline__ curandState_t load() const {
    return {d, {v[0], v[1], v[2], v[3], v[4]}, boxmuller_flag, 0, boxmuller_extra, 0.0};
  }

  __device__ __forceinline__ void store(const curandState_t &state) {
    d = state.d;
    v[0] = state.v[0];
    v[1] = state.v[1];
    v[2] = state.v[2];
    v[3] = state.v[3];
    v[4] = state.v[4];
    boxmuller_flag = state.boxmuller_flag;
    boxmuller_extra = state.boxmuller_extra;
  }
};

static_assert(sizeof(CudaRandomState) == 32);

} // namespace RPU
