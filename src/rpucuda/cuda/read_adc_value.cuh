/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_fp16_util.h"
#include <curand_kernel.h>

namespace RPU {

template <typename T>
__device__ __forceinline__ T readAdcValue(
    T value, T scale, T noise, T lower, T upper, T resolution, T asymmetry,
    bool stochastic_rounding, bool test_negative_bound, curandState &rng, int &crossings) {
  if (noise > (T)0.0) {
    value += noise * (T)curand_normal(&rng);
  }
  if (asymmetry != (T)0.0) {
    value = value < (T)0.0 ? value * ((T)1.0 - asymmetry) : value;
  }
  if (resolution > (T)0.0) {
    value /= resolution;
    if (stochastic_rounding) {
      const T sample = curand_uniform(&rng);
      value += sample - (T)0.5;
    }
    value = resolution * RPU_ROUNDFUN(value);
  }
  crossings = value > upper;
  if (crossings) {
    value = upper;
  }
  if (value < lower) {
    value = lower;
    crossings += test_negative_bound;
  }
  return scale > (T)0.0 ? value * scale : (T)0.0;
}

} // namespace RPU
