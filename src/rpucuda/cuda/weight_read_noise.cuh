/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_random_state.h"

namespace RPU {

template <typename T>
__device__ __forceinline__ void applyBatchedWeightReadNoise(
    T *output, const T *input, size_t width, size_t batch, bool transposed,
    const T *variance, CudaRandomState *random_states, size_t thread, size_t stride) {
  const size_t elements = width * batch;
  if (thread >= elements) {
    return;
  }
  curandState state = random_states[thread].load();
  for (size_t index = thread; index < elements; index += stride) {
    const size_t row = transposed ? index % batch : index / width;
    T value = input[index];
    const T draw = curand_normal(&state);
    value += draw * sqrt(variance[row]);
    output[index] = value;
  }
  random_states[thread].store(state);
}

} // namespace RPU
