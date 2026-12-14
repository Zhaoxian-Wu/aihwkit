/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <cuda_runtime_api.h>
#include "cuda_random_state.h"

namespace RPU {
constexpr int per_vector_read_group_limit = 32;
constexpr int per_vector_adc_group_limit = 4;

template <typename T> struct PerVectorReadPreparation {
  const T *nm;
  T *scale;
  T *gain;
  int *status;
  int *clipped;
  int *failures;
  int *completion_round;
  int batch;
  bool first_round;
  bool worst_case;
  bool scalar_nm;
};

template <typename T> struct PerVectorReadPreparationGroup {
  PerVectorReadPreparation<T> tiles[per_vector_read_group_limit];
};

template <typename T>
void preparePerVectorReadGroup(
    const PerVectorReadPreparationGroup<T> &group, int count, int max_batch, cudaStream_t stream);

// DAC descriptors carry the virtual grid and RNG ownership of each tile.
template <typename T> struct PerVectorReadDac {
  T *output;
  const T *input;
  const T *scale;
  CudaRandomState *rng;
  const int *completed;
  int width;
  int batch;
  int blocks;
  int threads;
  T lower;
  T upper;
  T resolution;
  T noise;
  T asymmetry;
  bool stochastic_rounding;
  bool transposed;
};

template <typename T> struct PerVectorReadDacGroup {
  PerVectorReadDac<T> tiles[per_vector_adc_group_limit];
};

template <typename T>
void applyPerVectorDacGroup(
    const PerVectorReadDacGroup<T> &group, int count, int max_blocks, cudaStream_t stream);

template <typename T> struct WeightNoiseScratch {
  T *squared_input = nullptr;
  T *variance = nullptr;
  bool fuse_adc = false;
};

// One launch can process multiple private ADC buffers. The original grid
// geometry determines which RNG state each sample advances.
template <typename T> struct PerVectorReadAdc {
  T *output;
  T *product;
  const T *scale;
  int *clipped;
  CudaRandomState *rng;
  const int *completed;
  int width;
  int batch;
  int blocks;
  int threads;
  T noise;
  T lower;
  T upper;
  T resolution;
  T out_scale;
  T asymmetry;
  bool stochastic_rounding;
  bool test_negative_bound;
  const T *weight_noise_variance = nullptr;
};

template <typename T> struct PerVectorReadAdcGroup {
  PerVectorReadAdc<T> tiles[per_vector_adc_group_limit];
};

template <typename T>
void applyPerVectorAdcGroup(
    const PerVectorReadAdcGroup<T> &group, int count, int max_blocks, cudaStream_t stream);

template <typename T> struct PerVectorReadFinish {
  const int *clipped;
  int *status;
  int *failures;
  int *completion_round;
  const T *gain;
  int *pending;
  int batch;
  int round;
  T max_factor;
  T resolution_limit;
};

template <typename T> struct PerVectorReadFinishGroup {
  PerVectorReadFinish<T> tiles[per_vector_read_group_limit];
};

template <typename T>
void finishPerVectorReadGroup(
    const PerVectorReadFinishGroup<T> &group, int count, int max_batch, cudaStream_t stream);
} // namespace RPU
