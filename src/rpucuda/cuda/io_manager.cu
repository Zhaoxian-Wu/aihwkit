/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "io_manager.h"
#include "read_adc_value.cuh"
#include "checkpoint_bm_diagnostics.h"
#include "tile_read_input.h"
#include "tile_read_reduction.h"
#include "weight_read_noise.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>

#include "cuda_fp16_util.h"
#include "cuda_math_util.h"
#include "cuda_util.h"
#include "forward_backward_pass.h"
#include "io_iterator.h"
#include "rpu_cub.h"

#define STOCH_DEFINITIONS(STOCHIF, SIZE)                                                           \
  const size_t total_threads = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);    \
  const size_t total_states = MIN(total_threads, SIZE);                                            \
  const size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) +           \
                     static_cast<size_t>(threadIdx.x);                                             \
  T bu = bound_upper;                                                                              \
  T bl = bound_lower;                                                                              \
  T stoch_value;                                                                                   \
  curandState local_state;                                                                         \
  if (STOCHIF && tid < total_states) {                                                             \
    local_state = random_states[tid].load();                                                       \
  }

#define STOCH_FINALIZE(STOCHIF)                                                                    \
  if (STOCHIF && tid < total_states) {                                                             \
    random_states[tid].store(local_state);                                                         \
  }

#define DISCRETIZE_VALUE_STOCH                                                                     \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    if (sr) {                                                                                      \
      stoch_value = curand_uniform(&local_state);                                                  \
      value += stoch_value - (T)0.5;                                                               \
    }                                                                                              \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define ADD_NOISE                                                                                  \
  if (std > (T)0.0) {                                                                              \
    value += std * (T)curand_normal(&local_state);                                                 \
  }

#define APPLY_ASYMMETRY                                                                            \
  if (asymmetry != (T)0.0) {                                                                       \
    value = value < (T)0.0 ? value * ((T)1.0 - asymmetry) : value;                                 \
  }

#define DISCRETIZE_VALUE                                                                           \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define BOUND_CHECK                                                                                \
  {                                                                                                \
    value = (value > bu) ? bu : value;                                                             \
    value = (value < bl) ? bl : value;                                                             \
  }

#define STRIDE_LOOP(SIZE, OUTVALUE, BODY)                                                          \
  T value;                                                                                         \
  for (size_t i_stride = 0; i_stride < SIZE; i_stride += total_threads) {                          \
    const size_t idx = i_stride + tid;                                                             \
                                                                                                   \
    if (idx < SIZE) {                                                                              \
      value = input[idx];                                                                          \
      BODY;                                                                                        \
      output[idx] = OUTVALUE;                                                                      \
    }                                                                                              \
  }

// if LOCAL_NM_SCALE is zero no need to scale up, since value is zero
#define APPLY_INPUT_NOISE_MANAGMENT(LOCAL_NM_SCALE)                                                \
  {                                                                                                \
    value = LOCAL_NM_SCALE > (T)0.0 ? value / LOCAL_NM_SCALE : value;                              \
  }

#define APPLY_OUTPUT_NOISE_MANAGMENT(LOCAL_NM_SCALE)                                               \
  {                                                                                                \
    value = (LOCAL_NM_SCALE > (T)0.0) ? value * LOCAL_NM_SCALE : (T)0.0;                           \
  }

namespace RPU {

thread_local bool checkpoint_bm_diagnostics = true;

/*********************************************************************************/
/*Input Management: shortcut for no SR (no noise needed)*/
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagement_noSR(
    T *output,
    InputIteratorT input,
    const size_t size,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const T asymmetry) {
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int total_threads = blockDim.x * gridDim.x;

  T bu = bound_upper;
  T bl = bound_lower;
  T res = resolution;

  T local_nm_scale = (T)0.0;

  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  STRIDE_LOOP(
      size, value,

      if (noise_management) { APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale); }

      DISCRETIZE_VALUE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );
}

/*********************************************************************************/
/*Input Management Single Batch */
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagement(
    T *output,
    InputIteratorT input,
    const size_t size,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    CudaRandomState *random_states) {
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, size);

  T local_nm_scale = (T)0.0;
  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  STRIDE_LOOP(
      size, value,

      if (noise_management) { APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale); }

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/*Input Management Batch*/
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputManagementBatch(
    T *output,
    InputIteratorT input,
    const size_t size,
    const size_t m_batch,
    const bool trans_in, // true if batch is the first dimension
    const T *nm_scale_values,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    CudaRandomState *random_states) {
  bool trans = trans_in;
  const size_t total_size = size * m_batch;

  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);

  STRIDE_LOOP(
      total_size, value,

      if (noise_management) {
        size_t bidx = (trans) ? (idx % m_batch) : (idx / size);
        T local_nm_scale = nm_scale_values[bidx];

        APPLY_INPUT_NOISE_MANAGMENT(local_nm_scale);
      }

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/*Input Management with bound check. Single Batch */
template <typename T, typename InputIteratorT, bool noise_management>
__global__ void kernelInputBoundManagement(
    T *output,
    InputIteratorT input,
    const size_t size,
    T *nm_scale_value,
    T *scale_value_out,
    const T bm_scale,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    CudaRandomState *random_states,
    int *bound_exceeded) {
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  T bms = bm_scale;
  T std = inp_noise_std;
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, size);

  T local_scale = 1.0;
  if (noise_management) {
    local_scale = *nm_scale_value;
  }

  local_scale *= bms;

  STRIDE_LOOP(
      size, value,

      APPLY_INPUT_NOISE_MANAGMENT(local_scale);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;

  );

  STOCH_FINALIZE(stoch_if);

  if (tid == total_threads - 1) {
    *scale_value_out = local_scale;
    *bound_exceeded = 0;
  }
}

/*********************************************************************************/
/*Helper for setting up the new bound management round*/
template <typename T>
__global__ void kernelUpdateScaleValuesAndInitialize(
    T *scale_values,
    int *exceeded_values,
    int *any_exceeded,
    const size_t m_batch,
    const T *nm_scale_values,
    const T reduction_due_to_bm_in) {

  // always called when round_number>1

  size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) +
               static_cast<size_t>(threadIdx.x);
  size_t total_threads =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  const T bm_scale = reduction_due_to_bm_in;
  bool reread_nm_scales = nm_scale_values != nullptr;

  for (size_t i_stride = 0; i_stride < m_batch; i_stride += total_threads) {
    size_t idx = i_stride + tid;

    if (idx < m_batch) {

      if (exceeded_values[idx] > 0) {
        if (reread_nm_scales) {
          T nmsc = nm_scale_values[idx];
          scale_values[idx] = nmsc > (T)0.0 ? nmsc * bm_scale : bm_scale;
        } else {
          scale_values[idx] *= bm_scale;
        }
      }
      exceeded_values[idx] = 0;
    }
  }
  if (tid == 0) {
    *any_exceeded = 0; // initialize
  }
}

// Per-vector retry state is updated only after a complete ADC attempt. Limits are
// intentionally strict >, matching legacy: metadata 1000 permits gain 1024.
template <typename T>
__device__ void finishPerVectorAttempt(const PerVectorReadFinish<T> &tile, int64_t i) {
  if (i >= tile.batch || tile.status[i] != 0) {
    return;
  }
  if (tile.clipped[i] == 0) {
    tile.status[i] = 1;
  } else {
    tile.failures[i]++;
    if (tile.gain[i] > tile.max_factor) {
      tile.status[i] = 2;
    } else if (tile.resolution_limit >= (T)0.0 && tile.gain[i] > tile.resolution_limit) {
      tile.status[i] = 3;
    } else {
      atomicAdd(tile.pending, 1);
    }
  }
  if (tile.status[i] != 0) {
    tile.completion_round[i] = tile.round;
  }
}

template <typename T>
__global__ void kernelFinishPerVectorAttempt(
    PerVectorReadFinish<T> tile, const int *full_product_required) {
  const auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (full_product_required && *full_product_required) {
    if (i == 0) {
      // Report the product fallback in the existing round-completion readback.
      *tile.pending = -1;
    }
    return;
  }
  finishPerVectorAttempt(tile, i);
}

template <typename T>
__global__ void kernelFinishPerVectorReadGroup(PerVectorReadFinishGroup<T> group) {
  const auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  finishPerVectorAttempt(group.tiles[blockIdx.y], i);
}

template <typename T>
void finishPerVectorReadGroup(
    const PerVectorReadFinishGroup<T> &group, int count, int max_batch, cudaStream_t stream) {
  constexpr int threads = 128;
  const dim3 grid(1 + (max_batch - 1) / threads, count);
  kernelFinishPerVectorReadGroup<<<grid, threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

template <typename T>
__device__ void preparePerVectorAttempt(const PerVectorReadPreparation<T> &tile, int64_t i) {
  if (i >= tile.batch) {
    return;
  }
  if (tile.first_round) {
    tile.status[i] = 0;
    tile.failures[i] = 0;
    tile.completion_round[i] = 0;
    tile.gain[i] = (T)1.0;
    tile.scale[i] = tile.nm ? tile.nm[tile.scalar_nm ? 0 : i] : (T)1.0;
  } else if (tile.status[i] != 0) {
    return;
  } else if (tile.worst_case) {
    // IterativeWorstCase changes NM on the first retry, as in legacy.
    tile.gain[i] = (T)1.0;
    tile.scale[i] = tile.nm[i];
  } else {
    tile.gain[i] *= (T)2.0;
    tile.scale[i] *= (T)2.0;
  }
  tile.clipped[i] = 0;
}

template <typename T>
__global__ void kernelPreparePerVectorAttempt(PerVectorReadPreparation<T> tile) {
  const auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  preparePerVectorAttempt(tile, i);
}

template <typename T>
__global__ void kernelPreparePerVectorReadGroup(PerVectorReadPreparationGroup<T> group) {
  const auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  preparePerVectorAttempt(group.tiles[blockIdx.y], i);
}

template <typename T>
void preparePerVectorReadGroup(
    const PerVectorReadPreparationGroup<T> &group, int count, int max_batch, cudaStream_t stream) {
  constexpr int threads = 128;
  const dim3 grid(1 + (max_batch - 1) / threads, count);
  kernelPreparePerVectorReadGroup<<<grid, threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

/*********************************************************************************/
/* Input management with bound management*/
constexpr size_t dac_vector_width = 4;

__host__ __device__ bool canVectorizeDac(const PerVectorReadDac<float> &dac) {
  const size_t elements = static_cast<size_t>(dac.width) * dac.batch;
  const size_t threads = static_cast<size_t>(dac.blocks) * dac.threads;
  return !dac.transposed && !dac.stochastic_rounding && dac.noise == 0.0f &&
         dac.width % dac_vector_width == 0 && elements / dac_vector_width >= threads &&
         reinterpret_cast<uintptr_t>(dac.input) % alignof(float4) == 0 &&
         reinterpret_cast<uintptr_t>(dac.output) % alignof(float4) == 0;
}

__device__ void inputBoundManagementVector4(const PerVectorReadDac<float> &dac) {
  using T = float;
  const size_t groups_per_row = dac.width / dac_vector_width;
  const size_t groups = groups_per_row * dac.batch;
  const size_t tid = static_cast<size_t>(dac.threads) * blockIdx.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(dac.threads) * dac.blocks;
  const size_t row_step = stride / groups_per_row;
  const size_t column_step = stride % groups_per_row;
  size_t row = tid / groups_per_row;
  size_t column = tid % groups_per_row;
  const T bu = dac.upper, bl = dac.lower, res = dac.resolution, asymmetry = dac.asymmetry;
  const auto *input = reinterpret_cast<const float4 *>(dac.input);
  auto *output = reinterpret_cast<float4 *>(dac.output);
  for (size_t idx = tid; idx < groups; idx += stride) {
    if (dac.completed[row] != 0) {
      // A completed row contributes zeros to a full product on later attempts.
      output[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
      const T scale = dac.scale[row];
      const float4 packed = input[idx];
      T values[dac_vector_width] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int lane = 0; lane < dac_vector_width; ++lane) {
        T value = values[lane];
        APPLY_INPUT_NOISE_MANAGMENT(scale);
        DISCRETIZE_VALUE;
        BOUND_CHECK;
        APPLY_ASYMMETRY;
        values[lane] = value;
      }
      output[idx] = make_float4(values[0], values[1], values[2], values[3]);
    }
    row += row_step;
    column += column_step;
    if (column >= groups_per_row) {
      column -= groups_per_row;
      ++row;
    }
  }
}

__global__ void kernelInputBoundManagementVector4(PerVectorReadDac<float> dac) {
  inputBoundManagementVector4(dac);
}

template <typename T, typename InputIteratorT>
__device__ void inputBoundManagementBatch(
    T *output,
    InputIteratorT input,
    const size_t size,
    const size_t m_batch,
    const bool trans_in,   // true if batch is the first dimension
    const T *scale_values, // already updated
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T inp_noise_std,
    const T asymmetry,
    CudaRandomState *random_states,
    const int *completed,
    const size_t tid,
    const size_t total_threads) {

  const bool trans = trans_in;
  const size_t total_size = size * m_batch;
  T std = inp_noise_std;
  T res = resolution;
  bool sr = sto_round && (res > (T)0.0);
  bool stoch_if = sr || std > (T)0.0;

  const size_t total_states = MIN(total_threads, total_size);
  const T bu = bound_upper;
  const T bl = bound_lower;
  T stoch_value;
  curandState local_state;
  if (stoch_if && tid < total_states) {
    local_state = random_states[tid].load();
  }

  STRIDE_LOOP(
      total_size, value,

      size_t sidx = trans ? (idx % m_batch) : (idx / size);
      if (completed && completed[sidx] != 0) {
        output[idx] = (T)0.0;
        continue;
      }
      T svalue = scale_values[sidx];

      APPLY_INPUT_NOISE_MANAGMENT(svalue);

      DISCRETIZE_VALUE_STOCH;

      ADD_NOISE;

      BOUND_CHECK;

      APPLY_ASYMMETRY;);

  STOCH_FINALIZE(stoch_if);
}

template <typename T, typename InputIteratorT>
__global__ void kernelInputBoundManagementBatch(
    T *output, InputIteratorT input, size_t size, size_t m_batch, bool trans,
    const T *scale_values, T lower, T upper, T resolution, bool stochastic_rounding,
    T noise, T asymmetry, CudaRandomState *random_states, const int *completed = nullptr) {
  inputBoundManagementBatch(
      output, input, size, m_batch, trans, scale_values, lower, upper, resolution,
      stochastic_rounding, noise, asymmetry, random_states, completed,
      static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x,
      static_cast<size_t>(blockDim.x) * gridDim.x);
}

template <typename T>
__device__ void applyPerVectorDacTile(const PerVectorReadDac<T> &tile) {
  if (blockIdx.x >= tile.blocks) {
    return;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (canVectorizeDac(tile)) {
      inputBoundManagementVector4(tile);
      return;
    }
  }
  inputBoundManagementBatch(
      tile.output, tile.input, tile.width, tile.batch, tile.transposed, tile.scale, tile.lower,
      tile.upper, tile.resolution, tile.stochastic_rounding, tile.noise, tile.asymmetry,
      tile.rng, tile.completed,
      static_cast<size_t>(tile.threads) * blockIdx.x + threadIdx.x,
      static_cast<size_t>(tile.threads) * tile.blocks);
}

template <typename T>
__global__ void kernelGroupPerVectorDac(PerVectorReadDacGroup<T> group) {
  applyPerVectorDacTile(group.tiles[blockIdx.y]);
}

template <typename T>
void applyPerVectorDacGroup(
    const PerVectorReadDacGroup<T> &group, int count, int max_blocks, cudaStream_t stream) {
  const dim3 grid(max_blocks, count);
  kernelGroupPerVectorDac<<<grid, group.tiles[0].threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

/*********************************************************************************/
/*Output management: single batch */
template <typename T, typename OutputIteratorT, bool noise_management>
__global__ void kernelOutputManagement(
    OutputIteratorT output,
    const T *input,
    const size_t size,
    const T std,
    const T *nm_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T res,
    const bool sto_round,
    const T out_scale,
    const T asymmetry,
    CudaRandomState *random_states) {
  bool sr = sto_round;
  bool stoch_if = sr || std > (T)0.0;
  STOCH_DEFINITIONS(stoch_if, size);

  T local_nm_scale = (T)0.0;
  if (noise_management) {
    local_nm_scale = *nm_scale_value;
  }

  RPU_CUDA_1D_KERNEL_LOOP(idx, size) {
    T value = input[idx];

    APPLY_ASYMMETRY;

    ADD_NOISE;

    DISCRETIZE_VALUE_STOCH;

    BOUND_CHECK;

    if (noise_management) {
      APPLY_OUTPUT_NOISE_MANAGMENT(local_nm_scale);
    }

    output[idx] = value * out_scale;
  }

  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/* output without bound management*/
template <typename T, typename OutputIteratorT, bool noise_management>
__global__ void kernelOutputManagementBatch(
    OutputIteratorT output,
    const T *input,
    const size_t size,
    const size_t m_batch,
    const bool trans, // true if batch is the first dimension
    const T *nm_scale_values,
    const T std, // out_noise
    const T bound_lower,
    const T bound_upper,
    const T res,
    const T sto_round,
    const T out_scale,
    const T asymmetry,
    CudaRandomState *random_states) {
  const size_t total_size = size * m_batch;
  const bool sr = sto_round;
  const bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);

  T local_nm_scale = (T)0.0;

  RPU_CUDA_1D_KERNEL_LOOP(idx, total_size) {

    T value = input[idx];

    if (noise_management) {
      size_t bidx = trans ? (idx % m_batch) : (idx / size);
      local_nm_scale = nm_scale_values[bidx];
    }

    ADD_NOISE;

    APPLY_ASYMMETRY;

    DISCRETIZE_VALUE_STOCH;

    BOUND_CHECK;

    if (noise_management) {
      APPLY_OUTPUT_NOISE_MANAGMENT(local_nm_scale);
    }

    output[idx] = value * out_scale;
  }
  STOCH_FINALIZE(stoch_if);
}

/*********************************************************************************/
/* output with bound management*/
template <typename T, typename OutputIteratorT>
__global__ void kernelOutputBoundManagement(
    OutputIteratorT output,
    const T *input,
    const size_t size,
    const T out_noise,
    const T *dev_scale_value,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T out_scale,
    const bool bm_test_negative_bound,
    const T asymmetry,
    CudaRandomState *random_states,
    int *bound_exceeded) {
  T std = out_noise;
  T res = resolution;
  T local_scale = *dev_scale_value; // set by input
  int exceeded = 0;
  const bool sr = sto_round;
  const T osc = out_scale;
  bool stoch_if = sr || std > (T)0.0;
  const bool test_neg = bm_test_negative_bound;

  STOCH_DEFINITIONS(stoch_if, size);

  STRIDE_LOOP(
      size, value * osc,

      ADD_NOISE;

      APPLY_ASYMMETRY;

      DISCRETIZE_VALUE_STOCH;

      if (value > bu) {
        value = bu;
        exceeded++;
      }

      if (value < bl) {
        value = bl;
        exceeded += test_neg ? 1 : 0;
      }

      APPLY_OUTPUT_NOISE_MANAGMENT(local_scale);

  );
  STOCH_FINALIZE(stoch_if);

  if (exceeded > 0) {
    atomicAdd(bound_exceeded, exceeded);
  }
}

/*********************************************************************************/
/*Output Bound Management: Batch */

template <typename T, typename OutputIteratorT>
__device__ void outputBoundManagementBatch(
    OutputIteratorT output,
    const T *input,
    const size_t size,
    const size_t m_batch,
    const bool trans_in, // true if batch is the first dimension
    const T *scale_values,
    int *exceeded_values_out, // ASSUMES TO BE INIT TO ZERO (InputBoundM)
    int *any_exceeded_out,    // should be zero
    const T out_noise,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T out_scale,
    const bool bm_test_negative_bound,
    const T asymmetry,
    CudaRandomState *random_states,
    const int *completed,
    const size_t tid,
    const size_t total_threads) {

  const bool trans = trans_in;
  const T std = out_noise;
  const size_t total_size = size * m_batch;
  const T res = resolution;
  const T osc = out_scale;
  const bool sr = sto_round;
  const bool stoch_if = sr || std > (T)0.0;
  const bool test_neg = bm_test_negative_bound;

  const size_t total_states = MIN(total_threads, total_size);
  curandState local_state;
  if (stoch_if && tid < total_states) {
    local_state = random_states[tid].load();
  }

  int exceeded = 0;
  // A warp of adjacent outputs belongs to one vector when the row and the
  // grid stride are warp-aligned. Then both the loop bound and the completed
  // row check are uniform within the warp.
  const bool combine_crossings = completed && !trans && !stoch_if &&
      size % warpSize == 0 && total_threads % warpSize == 0 &&
      (tid - threadIdx.x) % warpSize == 0 && blockDim.x % warpSize == 0;

  STRIDE_LOOP(
      total_size, value * osc,

      size_t sidx = trans ? (idx % m_batch) : (idx / size);
      if (completed && completed[sidx] != 0) {
        continue;
      }
      int crossings;
      value = readAdcValue(
          value, scale_values[sidx], std, bound_lower, bound_upper, res, asymmetry,
          sr, test_neg, local_state, crossings);
      if (combine_crossings) {
        const unsigned clipped = __ballot_sync(0xffffffffu, crossings != 0);
        if (clipped && threadIdx.x % warpSize == 0) {
          atomicAdd(&exceeded_values_out[sidx], __popc(clipped));
        }
        if (crossings > 1) {
          atomicAdd(&exceeded_values_out[sidx], crossings - 1);
        }
        exceeded += crossings;
      } else if (crossings) {
        if (completed) {
          atomicAdd(&exceeded_values_out[sidx], crossings);
        } else {
          exceeded_values_out[sidx] = 1;
        }
        exceeded += crossings;
      });

  STOCH_FINALIZE(stoch_if);

  if (any_exceeded_out && exceeded > 0) {
    atomicAdd(any_exceeded_out, 1);
  }
}

template <typename T, typename OutputIteratorT>
__global__ void kernelOutputBoundManagementBatch(
    OutputIteratorT output,
    const T *input,
    const size_t size,
    const size_t m_batch,
    const bool trans_in, // true if batch is the first dimension
    const T *scale_values,
    int *exceeded_values_out, // ASSUMES TO BE INIT TO ZERO (InputBoundM)
    int *any_exceeded_out,    // should be zero
    const T out_noise,
    const T bound_lower,
    const T bound_upper,
    const T resolution,
    const bool sto_round,
    const T out_scale,
    const bool bm_test_negative_bound,
    const T asymmetry,
    CudaRandomState *random_states,
    const int *completed = nullptr,
    const int *full_product_required = nullptr) {

  if (full_product_required && *full_product_required) {
    return;
  }

  outputBoundManagementBatch(
      output, input, size, m_batch, trans_in, scale_values, exceeded_values_out, any_exceeded_out,
      out_noise, bound_lower, bound_upper, resolution, sto_round, out_scale,
      bm_test_negative_bound, asymmetry, random_states, completed,
      static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x,
      static_cast<size_t>(blockDim.x) * gridDim.x);
}

template <typename T>
__global__ void kernelGroupPerVectorAdc(PerVectorReadAdcGroup<T> group) {
  const auto &tile = group.tiles[blockIdx.y];
  if (blockIdx.x >= tile.blocks) {
    return;
  }
  outputBoundManagementBatch(
      tile.output, tile.product, static_cast<size_t>(tile.width), static_cast<size_t>(tile.batch),
      false, tile.scale, tile.clipped, nullptr, tile.noise, tile.lower, tile.upper,
      tile.resolution, tile.stochastic_rounding, tile.out_scale, tile.test_negative_bound,
      tile.asymmetry, tile.rng, tile.completed,
      static_cast<size_t>(tile.threads) * blockIdx.x + threadIdx.x,
      static_cast<size_t>(tile.threads) * tile.blocks);
}

template <typename T>
void applyPerVectorAdcGroup(
    const PerVectorReadAdcGroup<T> &group, int count, int max_blocks, cudaStream_t stream) {
  const dim3 grid(max_blocks, count);
  kernelGroupPerVectorAdc<<<grid, group.tiles[0].threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

/********************************************************************/
/* INPUTOUTPUTMANAGER */
/********************************************************************/
#define RPU_IO_USE_SINGLE_BATCH_VERSION 1
#define RPU_IO_THREADS_PER_BLOCK 512

// Worst-case BM can enable NPSum after a first pass configured with no NM.
#define LAUNCH_NM_KERNEL(KNAME, TEMP, BLOCKS, ARGS)                                                \
  if (noise_manager_->getScaleValues() != nullptr) {                                               \
    KNAME<T, TEMP, true><<<BLOCKS, nthreads_, 0, s>>> ARGS;                                        \
  } else {                                                                                         \
    KNAME<T, TEMP, false><<<BLOCKS, nthreads_, 0, s>>> ARGS;                                       \
  }

template <typename T>
InputOutputManager<T>::InputOutputManager(CudaContextPtr c, int in_size, int out_size)
    : context_(c), in_size_(in_size), out_size_(out_size) {

  dev_any_exceeded_ = RPU::make_unique<CudaArray<int>>(context_, 1);
  output_maximizer_ = RPU::make_unique<Maximizer<T>>(context_, out_size_, false); // MAX
  noise_manager_ = RPU::make_unique<NoiseManager<T>>(context_, in_size_);

  CUDA_CALL(cudaMallocHost((void **)&h_exceeded_, sizeof(int)));

  // block & threads
  nthreads_ = RPU_IO_THREADS_PER_BLOCK;
  nblocks_batch_max_ = context_->getSMCount() * (context_->maxThreadsPerBlock() / nthreads_);

  bound_management_factor_ = 2.0;
  buffer_m_batch_ = 0;

  this->initializeBatchBuffer(1);
}

template <typename T> InputOutputManager<T>::~InputOutputManager() { cudaFreeHost(h_exceeded_); }

template <typename T> void InputOutputManager<T>::initializeBatchBuffer(int m_batch) {

  if (buffer_m_batch_ < m_batch) {
    buffer_m_batch_ = m_batch;
    (void)RPU::cuda::checkedPositiveSize(m_batch, "I/O manager batch buffer");

    dev_scale_values_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_bound_exceeded_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
    context_->synchronizeDevice();
  }
}

/* Inits the IO management for processing. Computed max values,
   adjusts m_batch and intializes buffers and returns the output
   buffer. It should be used as:

   iom->initWithInput(d_input,...);

   T * out_buffer = iom->getOutBuffer();
   T * in_buffer = iom->getInBuffer();

   bool success = false;
   while (!success) {
     int m_batch_current = iom->applyToInput(d_input);

     my_compute_routine(out_buffer,in_buffer,m_batch_current);

     success = iom->applyToOutput(d_output,...);
   }

*/
template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::initWithInput(
    InputIteratorT dev_input,
    const IOMetaParameter<T> &io,
    const int in_size,
    const int m_batch,
    const bool input_trans,
    const T add_out_scale,
    const bool is_test,
    T *input_scratch,
    T *output_scratch,
    const T *shared_abs_max,
    bool fused_abs_max) {

  // save for apply
  io_ = &io;
  per_vector_bm_ = io.usesPerVectorBoundManagement();
  rounds_from_completion_ = false;
  bm_direct_output_ = nullptr;
  temp_trans_ = input_trans;
  temp_m_batch_ = m_batch;
  temp_out_scale_ = add_out_scale * io.out_scale;
  temp_is_test_ = is_test;
  temp_in_size_ = in_size;
  (void)RPU::cuda::checkedPositiveSize(m_batch, "I/O manager batch");
  const size_t input_size = RPU::cuda::checkedPositiveSize(in_size, "input MVM size");
  const size_t output_size = RPU::cuda::checkedPositiveSize(out_size_, "output MVM size");
  const size_t input_elements =
      RPU::cuda::checkedSizeProduct(input_size, m_batch, "input MVM");
  const size_t output_elements =
      RPU::cuda::checkedSizeProduct(output_size, m_batch, "output MVM");
  DEBUG_OUT("Init with in size " << in_size << " and batch " << m_batch);
  // in_size can be changed momentarily but only when noise management etc. is turned off.
  if (in_size != in_size_ && (io.noise_management != NoiseManagementType::None ||
                              io.bound_management != BoundManagementType::None)) {
    RPU_FATAL("Changing in_size not supported in the current configuration!");
  }

  if (buffer_m_batch_ < m_batch) {
    // re-initialize batch buffer
    this->initializeBatchBuffer(m_batch);
  }
  external_scratch_ = input_scratch && output_scratch;
  if (external_scratch_) {
    temp_input_applied_ = input_scratch;
    temp_output_applied_ = output_scratch;
  } else {
    temp_input_applied_ = context_->template getSharedBuffer<T>(RPU_BUFFER_IN, input_elements);
    temp_output_applied_ = context_->template getSharedBuffer<T>(RPU_BUFFER_OUT, output_elements);
  }

  if (per_vector_bm_) {
    if (per_vector_buffer_batch_ < m_batch) {
      per_vector_buffer_batch_ = m_batch;
      dev_bm_gain_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
      dev_bm_status_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
      dev_bm_failures_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
      dev_bm_completion_round_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
    }
    if (!external_scratch_) {
      dev_bm_status_->setConst(0);
      dev_bm_failures_->setConst(0);
      dev_bm_completion_round_->setConst(0);
      dev_bound_exceeded_->setConst(0);
    }
  }

  // AbsMax has no running state. A shared scale is transient and is
  // consumed only by the first round of iterative per-vector BM.
  shared_abs_max_ = shared_abs_max;
  if (!shared_abs_max_ && !fused_abs_max) {
    noise_manager_->compute(dev_input, io.noise_management, io, m_batch, input_trans, is_test);
  }

  if (io.bound_management != BoundManagementType::None) {
    // add some logic for the bound management later
    bound_management_round_ = 0;
    reduction_due_to_bound_management_ = (T)1.0 / bound_management_factor_;
  }
}

template <typename T>
void InputOutputManager<T>::setPerVectorOutput(const T *input, const T *weights, T *output) {
  if (!per_vector_bm_ || io_->mv_type != AnalogMVType::OnePass) {
    return;
  }
  const size_t output_elements = static_cast<size_t>(temp_m_batch_) * out_size_;
  const size_t input_elements = static_cast<size_t>(temp_m_batch_) * temp_in_size_;
  const size_t weight_elements = static_cast<size_t>(temp_in_size_) * out_size_;
  const auto destination = reinterpret_cast<std::uintptr_t>(output);
  const auto overlaps_output = [destination, output_elements](const T *source, size_t size) {
    const auto address = reinterpret_cast<std::uintptr_t>(source);
    if (address < destination) {
      return (destination - address) / sizeof(T) < size;
    }
    return (address - destination) / sizeof(T) < output_elements;
  };

  if (!overlaps_output(input, input_elements) && !overlaps_output(weights, weight_elements) &&
      !overlaps_output(temp_input_applied_, input_elements) &&
      !overlaps_output(temp_output_applied_, output_elements)) {
    bm_direct_output_ = output;
  }
}

template <typename T> void InputOutputManager<T>::releaseBuffer() {
  if (!external_scratch_) {
    if (temp_input_applied_) {
      context_->template releaseSharedBuffer<T>(RPU_BUFFER_IN);
    }
    if (temp_output_applied_) {
      context_->template releaseSharedBuffer<T>(RPU_BUFFER_OUT);
    }
  }
  external_scratch_ = false;
  shared_abs_max_ = nullptr;
  temp_input_applied_ = nullptr;
  temp_output_applied_ = nullptr;
  bm_direct_output_ = nullptr;
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::advanceBoundManagement(InputIteratorT dev_input) {
  if (temp_in_size_ != in_size_) {
    RPU_FATAL("flexible in_size not suported");
  }

  // this will be called within a loop until all are not exceeded
  reduction_due_to_bound_management_ *= bound_management_factor_;
  bound_management_round_++;

  if (bound_management_round_ == 2 &&
      io_->bound_management == BoundManagementType::IterativeWorstCase) {

    if (io_->noise_management != NoiseManagementType::AbsMaxNPSum) {
      // recompute.
      this->noise_manager_->compute(
          dev_input, NoiseManagementType::AbsMaxNPSum, *io_, temp_m_batch_, temp_trans_,
          temp_is_test_);
    }
    reduction_due_to_bound_management_ = 1.0;
  }

  if (bound_management_round_ > 20) {
    std::cout << "Bound management already at " << reduction_due_to_bound_management_ << "\n";
  }

}

template <typename T>
PerVectorReadPreparation<T> InputOutputManager<T>::perVectorReadPreparation() const {
  const bool worst_case = io_->bound_management == BoundManagementType::IterativeWorstCase;
  const bool has_nm =
      io_->noise_management != NoiseManagementType::None ||
      (bound_management_round_ > 1 && worst_case);
  const T *nm_values = shared_abs_max_ ? shared_abs_max_ : noise_manager_->getScaleValues();
  return {
      has_nm ? nm_values : nullptr,
      dev_scale_values_->getData(), dev_bm_gain_->getData(), dev_bm_status_->getData(),
      dev_bound_exceeded_->getData(), dev_bm_failures_->getData(),
      dev_bm_completion_round_->getData(), temp_m_batch_, bound_management_round_ == 1,
      bound_management_round_ == 2 && worst_case,
      io_->noise_management == NoiseManagementType::AverageAbsMaxSingleValue ||
          io_->noise_management == NoiseManagementType::AbsMaxSingleValue};
}

template <typename T>
PerVectorReadDac<T> InputOutputManager<T>::perVectorDac() {
  const size_t input_size = RPU::cuda::checkedPositiveSize(in_size_, "input-bound size");
  const int m_batch = temp_m_batch_;
  const int nblocks = getInBlocksBatch(m_batch);
  // The tile retains the regular DAC's thread layout and private RNG ownership.
  auto *random_states = context_->getRandomStates(MIN(nblocks * nthreads_, m_batch * input_size));
  return {temp_input_applied_, nullptr, dev_scale_values_->getData(), random_states,
          dev_bm_status_->getData(), in_size_, m_batch, nblocks, nthreads_, -io_->inp_bound,
          io_->inp_bound, io_->inp_res, io_->inp_noise, io_->inp_asymmetry, io_->inp_sto_round,
          temp_trans_};
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyPerVectorDac(InputIteratorT dev_input, bool skip_dac) {
  auto dac = perVectorDac();
  if (!skip_dac) {
    if constexpr (std::is_same_v<T, float> && std::is_same_v<InputIteratorT, const float *>) {
      dac.input = dev_input;
      if (canVectorizeDac(dac)) {
        kernelInputBoundManagementVector4<<<dac.blocks, dac.threads, 0, context_->getStream()>>>(dac);
        return;
      }
    }
    kernelInputBoundManagementBatch<<<dac.blocks, dac.threads, 0, context_->getStream()>>>(
        dac.output, dev_input, dac.width, dac.batch, dac.transposed, dac.scale, dac.lower,
        dac.upper, dac.resolution, dac.stochastic_rounding, dac.noise, dac.asymmetry,
        dac.rng, dac.completed);
  }
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInputWithBoundManagement(
    InputIteratorT dev_input, bool prepare_only) {
  cudaStream_t s = context_->getStream();
  const int m_batch = temp_m_batch_;
  (void)RPU::cuda::checkedPositiveSize(m_batch, "input-bound batch");
  const size_t input_size = RPU::cuda::checkedPositiveSize(in_size_, "input-bound size");
  advanceBoundManagement(dev_input);

  if (per_vector_bm_) {
    const int blocks = context_->getNBlocks(m_batch, nthreads_);
    kernelPreparePerVectorAttempt<<<blocks, nthreads_, 0, s>>>(perVectorReadPreparation());
    applyPerVectorDac(dev_input, prepare_only);
    return;
  }

  const int in_size = in_size_;
  T *nm_scale_values = noise_manager_->getScaleValues();
  if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
    int nblocks_im = getInBlocks();
    LAUNCH_NM_KERNEL(
        kernelInputBoundManagement, InputIteratorT, nblocks_im,
        (temp_input_applied_, dev_input, in_size, nm_scale_values, dev_scale_values_->getData(),
         reduction_due_to_bound_management_, -io_->inp_bound, io_->inp_bound, io_->inp_res,
         io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
         context_->getRandomStates(MIN(nblocks_im * nthreads_, in_size)),
         dev_any_exceeded_->getData()));

  } else {
    // here we simply recompute every batch
    bool nm = io_->noise_management != NoiseManagementType::None;

    if (bound_management_round_ == 1) {
      dev_bound_exceeded_->setConst(0);
      dev_any_exceeded_->setConst(0);
      if (nm) {
        RPU::math::copy(context_, m_batch, nm_scale_values, 1, dev_scale_values_->getData(), 1);
      } else {
        dev_scale_values_->setConst((T)1.0);
      }
    } else {
      // first update the scale values according to the exceeded
      // information from outputBoundManagement
      int nblocks = min(context_->getNBlocks(m_batch, nthreads_), nblocks_batch_max_);

      kernelUpdateScaleValuesAndInitialize<T><<<nblocks, nthreads_, 0, s>>>(
          dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
          dev_any_exceeded_->getData(), m_batch, nm_scale_values,
          // With NM the kernel rebuilds the absolute scale from the NM value. Without NM it
          // multiplies the previous scale, so only the incremental factor must be applied.
          nm_scale_values ? reduction_due_to_bound_management_ : bound_management_factor_);
    }

    // run
    int nblocks_im_batch = getInBlocksBatch(m_batch);
    kernelInputBoundManagementBatch<<<nblocks_im_batch, nthreads_, 0, s>>>(
        temp_input_applied_, dev_input, input_size, m_batch, temp_trans_,
        dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound, io_->inp_res,
        io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
        context_->getRandomStates(nblocks_im_batch * nthreads_));
  }
}

template <typename T>
PerVectorReadPreparation<T>
InputOutputManager<T>::prepareBatchedPerVectorInput(const T *dev_input) {
  advanceBoundManagement(dev_input);
  return perVectorReadPreparation();
}

template <typename T>
void InputOutputManager<T>::applyBatchedPerVectorInput(
    const T *dev_input, bool shared_dac, bool prepared, PerVectorReadDac<T> *deferred) {
  if (deferred) {
    *deferred = perVectorDac();
    deferred->input = dev_input;
  } else if (prepared) {
    applyPerVectorDac(dev_input, shared_dac);
  } else {
    applyToInputWithBoundManagement(dev_input, shared_dac);
  }
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInput(InputIteratorT dev_input) {
  if (io_->isPerfect()) {
    // short-cut (still need to copy though to apply the iterator)
    const int m_batch = temp_m_batch_;
    RPU::math::copyWithIterator(
        context_, getInBuffer(), dev_input,
        RPU::cuda::checkedPositiveProduct(m_batch, temp_in_size_, "input copy"));
    return;
  }
  if (io_->bound_management != BoundManagementType::None) {
    applyToInputWithBoundManagement(dev_input, false);
  } else {
    cudaStream_t s = context_->getStream();
    const int m_batch = temp_m_batch_;
    (void)RPU::cuda::checkedPositiveSize(m_batch, "input batch");
    T *nm_scale_values = noise_manager_->getScaleValues();
    const int in_size = temp_in_size_; // here the in size is flexible
    const size_t input_size = RPU::cuda::checkedPositiveSize(in_size, "input size");

    // no bound management
    if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
      int nblocks_im = getInBlocks();

      if (io_->inp_sto_round || io_->inp_noise > (T)0.0) {
        LAUNCH_NM_KERNEL(
            kernelInputManagement, InputIteratorT, nblocks_im,
            (temp_input_applied_, dev_input, in_size, nm_scale_values, -io_->inp_bound,
             io_->inp_bound, io_->inp_res, io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
             context_->getRandomStates(MIN(nblocks_im * nthreads_, in_size))));
      } else {
        LAUNCH_NM_KERNEL(
            kernelInputManagement_noSR, InputIteratorT, nblocks_im,
            (temp_input_applied_, dev_input, in_size, nm_scale_values, -io_->inp_bound,
             io_->inp_bound, io_->inp_res, io_->inp_asymmetry));
      }
    } else {
      int nblocks_im_batch = getInBlocksBatch(m_batch);
      LAUNCH_NM_KERNEL(
          kernelInputManagementBatch, InputIteratorT, nblocks_im_batch,
          (temp_input_applied_, dev_input, input_size, m_batch, temp_trans_, nm_scale_values,
           -io_->inp_bound, io_->inp_bound, io_->inp_res, io_->inp_sto_round, io_->inp_noise,
           io_->inp_asymmetry,
           context_->getRandomStates(nblocks_im_batch * nthreads_)));
    }
  }
}

template <typename T>
void InputOutputManager<T>::applyPerVectorOutput(
    const bool out_trans, const bool with_out_noise, int *pending, T *output,
    PerVectorReadFinish<T> *deferred, PerVectorReadAdc<T> *deferred_adc,
    const int *full_product_required) {
  const int m_batch = temp_m_batch_;
  const size_t output_size = static_cast<size_t>(out_size_);
  const int nblocks_om_batch = getOutBlocksBatch(m_batch);
  cudaStream_t s = context_->getStream();
  auto *random = context_->getRandomStates(MIN(nblocks_om_batch * nthreads_, output_size * m_batch));
  const T noise = with_out_noise ? io_->out_noise : (T)0.0;
  // Completed rows are skipped before noise, ADC, flags, and writes.
  if (deferred_adc) {
    if (!deferred || out_trans) {
      RPU_FATAL("Batched per-vector ADC requires dense outputs and deferred BM completion");
    }
    *deferred_adc = {
        output, temp_output_applied_, dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
        random, dev_bm_status_->getData(), out_size_, m_batch, nblocks_om_batch, nthreads_,
        noise, -io_->out_bound, io_->out_bound, io_->out_res, temp_out_scale_, io_->out_asymmetry,
        io_->out_sto_round, io_->bm_test_negative_bound};
  } else {
    kernelOutputBoundManagementBatch<<<nblocks_om_batch, nthreads_, 0, s>>>(
        output, temp_output_applied_, out_size_, m_batch, out_trans, dev_scale_values_->getData(),
        dev_bound_exceeded_->getData(), nullptr, noise, -io_->out_bound, io_->out_bound,
        io_->out_res, io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound,
        io_->out_asymmetry, random, dev_bm_status_->getData(), full_product_required);
  }
  const PerVectorReadFinish<T> finish{
      dev_bound_exceeded_->getData(), dev_bm_status_->getData(), dev_bm_failures_->getData(),
      dev_bm_completion_round_->getData(), dev_bm_gain_->getData(), pending, m_batch,
      bound_management_round_, (T)io_->max_bm_factor,
      io_->inp_res > (T)0.0 ? io_->max_bm_res / io_->inp_res : (T)-1.0};
  if (deferred) {
    *deferred = finish;
    return;
  }
  if (pending == dev_any_exceeded_->getData()) {
    // The serial path uses a tile-local pending count.
    dev_any_exceeded_->setConst(0);
  }
  kernelFinishPerVectorAttempt<<<context_->getNBlocks(m_batch, nthreads_), nthreads_, 0, s>>>(
      finish, full_product_required);
}

template <typename T>
template <typename OutputIteratorT>
bool InputOutputManager<T>::applyToOutputWithBoundManagement(
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise,
    const int *full_product_required) {

  cudaStream_t s = context_->getStream();
  const int m_batch = temp_m_batch_;
  (void)RPU::cuda::checkedPositiveSize(m_batch, "output-bound batch");
  const size_t output_size = RPU::cuda::checkedPositiveSize(out_size_, "output-bound size");
  int nblocks_om_batch = getOutBlocksBatch(m_batch);

  if (per_vector_bm_) {
    const size_t output_elements = output_size * m_batch;
    T *output = bm_direct_output_;
    if (!output) {
      if (!dev_bm_output_ || dev_bm_output_->getSize() < output_elements) {
        dev_bm_output_ = RPU::make_unique<CudaArray<T>>(context_, output_elements);
      }
      output = dev_bm_output_->getData();
    }
    int *pending = dev_any_exceeded_->getData();
    applyPerVectorOutput(
        out_trans, with_out_noise, pending, output, nullptr, nullptr, full_product_required);
    dev_any_exceeded_->copyTo(h_exceeded_);
    if (*h_exceeded_ != 0) {
      return false;
    }
    if (!bm_direct_output_) {
      RPU::math::copyWithIterator(context_, dev_output, static_cast<const T *>(output),
                                  output_elements);
    }
    return true;
  }

  // actual bound management
  if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
    int nblocks_om = getOutBlocks();
    kernelOutputBoundManagement<<<nblocks_om, nthreads_, 0, s>>>(
        dev_output, temp_output_applied_, out_size_, with_out_noise ? io_->out_noise : (T)0.0,
        dev_scale_values_->getData(), -io_->out_bound, io_->out_bound, io_->out_res,
        io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
        context_->getRandomStates(MIN(nblocks_om * nthreads_, out_size_)),
        dev_any_exceeded_->getData());
  } else {

    kernelOutputBoundManagementBatch<<<nblocks_om_batch, nthreads_, 0, s>>>(
        dev_output, temp_output_applied_, output_size, m_batch, out_trans,
        dev_scale_values_->getData(),
        dev_bound_exceeded_->getData(), // out
        dev_any_exceeded_->getData(),   // out
        with_out_noise ? io_->out_noise : (T)0.0, -io_->out_bound, io_->out_bound, io_->out_res,
        io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
        context_->getRandomStates(nblocks_om_batch * nthreads_));
  }

  dev_any_exceeded_->copyTo(h_exceeded_);
  return (
      ((*h_exceeded_) == 0) || (reduction_due_to_bound_management_ > (T)io_->max_bm_factor) ||
      (io_->inp_res > (T)0.0 &&
       reduction_due_to_bound_management_ > io_->max_bm_res / io_->inp_res));
}

template <typename T>
template <typename OutputIteratorT>
bool InputOutputManager<T>::applyToOutput(
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise,
    const int *full_product_required) {

  if (io_->isPerfect()) {
    // short-cut (still need to copy though to apply the iterator)
    const int m_batch = temp_m_batch_;
    const T *tmp = getOutBuffer();
    RPU::math::copyWithIterator(
        context_, dev_output, tmp,
        RPU::cuda::checkedPositiveProduct(m_batch, out_size_, "output copy"));
    return true;
  }

  // do the bound/ noise management (and ADC/DAC + out noise)
  if (io_->bound_management != BoundManagementType::None) {

    // bound management
    return applyToOutputWithBoundManagement(
        dev_output, out_trans, with_out_noise, full_product_required);

  } else {

    cudaStream_t s = context_->getStream();
    const int m_batch = temp_m_batch_;
    (void)RPU::cuda::checkedPositiveSize(m_batch, "output batch");
    const size_t output_size = RPU::cuda::checkedPositiveSize(out_size_, "output size");
    int nblocks_om_batch = getOutBlocksBatch(m_batch);

    T *nm_scale_values = noise_manager_->getScaleValues();

    // no bound management
    if (m_batch == RPU_IO_USE_SINGLE_BATCH_VERSION) {
      int nblocks_om = MIN(context_->getNBlocks(out_size_, nthreads_), nblocks_batch_max_);
      LAUNCH_NM_KERNEL(
          kernelOutputManagement, OutputIteratorT, nblocks_om,
          (dev_output, temp_output_applied_, out_size_, with_out_noise ? io_->out_noise : (T)0.0,
           nm_scale_values, -io_->out_bound, io_->out_bound, io_->out_res, io_->out_sto_round,
           temp_out_scale_, io_->out_asymmetry,
           context_->getRandomStates(MIN(nblocks_om * nthreads_, out_size_))));

    } else {
      // batched
      LAUNCH_NM_KERNEL(
          kernelOutputManagementBatch, OutputIteratorT, nblocks_om_batch,
          (dev_output, temp_output_applied_, output_size, m_batch, out_trans, nm_scale_values,
           with_out_noise ? io_->out_noise : (T)0.0, -io_->out_bound, io_->out_bound, io_->out_res,
           io_->out_sto_round, temp_out_scale_, io_->out_asymmetry,
           context_->getRandomStates(nblocks_om_batch * nthreads_)));
    }

    return true; // no bound managment
  }
}

template <typename T>
void InputOutputManager<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  context_->synchronize();
  RPU::state_t state;

  noise_manager_->dumpExtra(state, "noise_manager");
  // output_maximizer_->dumpExtra(state, "output_maximizer");

  if (checkpoint_bm_diagnostics && per_vector_bm_ && dev_bm_gain_ && io_ &&
      !io_->isPerfect() && io_->bound_management != BoundManagementType::None) {
    // Diagnostics only: these fields do not resume an in-flight read.
    RPU::insert(state, "bm_batch", temp_m_batch_);
    RPU::insert(state, "bm_gain", dev_bm_gain_);
    RPU::insert(state, "bm_scale", dev_scale_values_);
    RPU::insert(state, "bm_status", dev_bm_status_);
    RPU::insert(state, "bm_failures", dev_bm_failures_);
    RPU::insert(state, "bm_completion_round", dev_bm_completion_round_);
    RPU::insert(state, "bm_final_clipped_coordinates", dev_bound_exceeded_);
    for (const auto *key : {"bm_gain", "bm_scale", "bm_status", "bm_failures",
                            "bm_completion_round", "bm_final_clipped_coordinates"}) {
      state[key].resize(temp_m_batch_);
    }
    const auto &rounds = state.at("bm_completion_round");
    RPU::insert(
        state, "bm_rounds",
        rounds_from_completion_ ? static_cast<int>(*std::max_element(rounds.begin(), rounds.end()))
                                : bound_management_round_);
  }

  // will not handle buffers in to store data between applyToInput and applyToOutput
  RPU::insertWithPrefix(extra, state, prefix);
}

template <typename T>
void InputOutputManager<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  context_->synchronize();

  auto state = RPU::selectWithPrefix(extra, prefix);

  noise_manager_->loadExtra(state, "noise_manager", strict);
  // output_maximizer_->loadExtra(state, "output_maximizer", strict);
}

namespace {

__global__ void kernelPackTileReadInputs(
    TileReadInputGroup group, float *packed, uint64_t *offsets) {
  const auto &tile = group.tiles[blockIdx.y];
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * blockDim.y;
  if (offsets && blockIdx.y + 1 == gridDim.y && blockIdx.x == 0 &&
      threadIdx.x == 0 && threadIdx.y == 0) {
    offsets[group.rows] = static_cast<uint64_t>(group.elements);
  }
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       row < tile.rows; row += row_step) {
    const auto base = tile.element_offset + row * tile.width;
    if (offsets && threadIdx.x == 0) {
      offsets[tile.row_offset + row] = static_cast<uint64_t>(base);
    }
    for (int col = threadIdx.x; col < tile.width; col += blockDim.x) {
      const float value = tile.values[row * tile.row_stride + col * tile.column_stride];
      packed[base + col] = __fmul_rn(value, tile.scale[col * tile.scale_stride]);
    }
  }
}

__device__ float tileReadValue(
    const TileReadTerm &term, int64_t index, int64_t row, int64_t col) {
  if (term.active && !term.active[row]) {
    return 0.0f;
  }
  const float value = term.values[index];
  const float mapped = term.scale ? __fmul_rn(value, term.scale[col * term.scale_stride]) : value;
  return term.row_scale ? __fmul_rn(term.row_scale[row], mapped) : mapped;
}

__global__ void kernelReduceTileReads(float *output, const TileReadReduction reduction) {
  const auto &band = reduction.bands[blockIdx.y];
  const int64_t row_step = static_cast<int64_t>(gridDim.x) * blockDim.y;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
       row < reduction.rows; row += row_step) {
    for (int64_t col = threadIdx.x; col < band.width; col += blockDim.x) {
      const int64_t index = row * band.width + col;
      auto &destination = output[row * reduction.output_width + band.offset + col];
      int term = band.first;
      float sum = band.overwrite ? tileReadValue(reduction.terms[term++], index, row, col) : destination;
      for (; term < band.first + band.count; ++term) {
        sum = __fadd_rn(sum, tileReadValue(reduction.terms[term], index, row, col));
      }
      destination = sum;
    }
  }
}

} // namespace

void packTileReadInputs(
    const TileReadInputGroup &group, int count, int max_batch, float *packed,
    uint64_t *offsets, cudaStream_t stream) {
  const dim3 threads(32, 4);
  const dim3 grid(std::min(4096, 1 + (max_batch - 1) / int(threads.y)), count);
  kernelPackTileReadInputs<<<grid, threads, 0, stream>>>(group, packed, offsets);
  CUDA_CALL(cudaGetLastError());
}

void reducePackedReadAbsMax(
    const float *packed, const uint64_t *offsets, float *scales, int segments,
    void *workspace, std::size_t &workspace_bytes, cudaStream_t stream) {
  // Match the native Maximizer's value type, segment offsets and reduction.
  CUDA_CALL(RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
      workspace, workspace_bytes, packed, scales, segments, offsets, offsets + 1,
      CustomMaxAbs{}, 0.0f, stream));
}

void reduceTileReads(
    float *output, const TileReadReduction &reduction, int bands, cudaStream_t stream) {
  const dim3 threads(32, 4);
  const dim3 grid(
      static_cast<unsigned int>(std::min<int64_t>(4096, 1 + (reduction.rows - 1) / threads.y)),
      bands);
  kernelReduceTileReads<<<grid, threads, 0, stream>>>(output, reduction);
  CUDA_CALL(cudaGetLastError());
}

// init necessary templates..
#define OARG(NUM_T) , const bool, const bool, const int *
#define IARG(NUM_T)                                                                                \
  , const IOMetaParameter<NUM_T> &, const int, const int, const bool, const NUM_T, const bool,        \
      NUM_T *, NUM_T *, const NUM_T *, bool

template void preparePerVectorReadGroup<float>(
    const PerVectorReadPreparationGroup<float> &, int, int, cudaStream_t);
template void applyPerVectorDacGroup<float>(
    const PerVectorReadDacGroup<float> &, int, int, cudaStream_t);
template void applyPerVectorAdcGroup<float>(
    const PerVectorReadAdcGroup<float> &, int, int, cudaStream_t);
template void finishPerVectorReadGroup<float>(
    const PerVectorReadFinishGroup<float> &, int, int, cudaStream_t);
template class InputOutputManager<float>;
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::initWithInput, IARG(float));
RPU_GEN_OITER_TEMPLATES(float, bool, InputOutputManager<float>::applyToOutput, OARG(float));

#ifdef RPU_USE_DOUBLE
template void preparePerVectorReadGroup<double>(
    const PerVectorReadPreparationGroup<double> &, int, int, cudaStream_t);
template void applyPerVectorAdcGroup<double>(
    const PerVectorReadAdcGroup<double> &, int, int, cudaStream_t);
template void finishPerVectorReadGroup<double>(
    const PerVectorReadFinishGroup<double> &, int, int, cudaStream_t);
template class InputOutputManager<double>;
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::initWithInput, IARG(double));
RPU_GEN_OITER_TEMPLATES(double, bool, InputOutputManager<double>::applyToOutput, OARG(double));
#endif
#ifdef RPU_USE_FP16
template void preparePerVectorReadGroup<half_t>(
    const PerVectorReadPreparationGroup<half_t> &, int, int, cudaStream_t);
template void applyPerVectorAdcGroup<half_t>(
    const PerVectorReadAdcGroup<half_t> &, int, int, cudaStream_t);
template void finishPerVectorReadGroup<half_t>(
    const PerVectorReadFinishGroup<half_t> &, int, int, cudaStream_t);
template class InputOutputManager<half_t>;
RPU_GEN_IITER_TEMPLATES(half_t, void, InputOutputManager<half_t>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(half_t, void, InputOutputManager<half_t>::initWithInput, IARG(half_t));
RPU_GEN_OITER_TEMPLATES(half_t, bool, InputOutputManager<half_t>::applyToOutput, OARG(half_t));
#endif

#undef OARG
#undef IARG

#undef RPU_IO_USE_SINGLE_BATCH_VERSION
#undef RPU_IO_THREADS_PER_BLOCK

#undef APPLY_OUTPUT_NOISE_MANAGMENT
#undef APPLY_INPUT_NOISE_MANAGMENT
#undef NOISE_MANAGEMENT_ZERO_VALUE

#undef STOCH_DEFINITIONS
#undef DISCRETIZE_VALUE
#undef DISCRETIZE_VALUE_STOCH
#undef STOCH_FINALIZE
#undef STRIDE_LOOP
#undef BOUND_CHECK
#undef ADD_NOISE

#undef LAUNCH_NM_KERNEL
} // namespace RPU

// Compile the archived I/O code with two additional launch geometries.
#include "wide_io.h"

namespace RPU {
namespace {

__global__ void kernelWideDac(WideDacGroup group) {
  applyPerVectorDacTile(group.tiles[blockIdx.y]);
}

constexpr size_t register_adc_samples = 4;
constexpr size_t register_adc_width = 64;

__global__ void kernelWideAdcRegisterNoise(WideAdcGroup group) {
  const auto &tile = group.tiles[blockIdx.y];
  if (blockIdx.x >= tile.blocks) {
    return;
  }
  const size_t thread = static_cast<size_t>(tile.threads) * blockIdx.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(tile.threads) * tile.blocks;
  const size_t elements = register_adc_width * tile.batch;
  if (thread >= elements) {
    return;
  }
  curandState state = tile.rng[thread].load();
  float noisy[register_adc_samples] = {};
  // Keep the original sequence of all weight-noise draws followed by ADC draws.
  // BM-completed rows still advance weight noise but never consume the product.
#pragma unroll
  for (size_t sample = 0; sample < register_adc_samples; ++sample) {
    const size_t index = thread + sample * stride;
    if (index < elements) {
      const float draw = curand_normal(&state);
      const size_t row = index / register_adc_width;
      if (tile.completed[row] == 0) {
        noisy[sample] = tile.product[index] + draw * sqrt(tile.weight_noise_variance[row]);
      }
    }
  }
#pragma unroll
  for (size_t sample = 0; sample < register_adc_samples; ++sample) {
    const size_t index = thread + sample * stride;
    const size_t row = index / register_adc_width;
    if (index < elements && tile.completed[row] == 0) {
      int crossings;
      const float value = readAdcValue(
          noisy[sample], tile.scale[row], tile.noise, tile.lower, tile.upper, tile.resolution,
          tile.asymmetry, tile.stochastic_rounding, tile.test_negative_bound, state, crossings);
      tile.output[index] = value * tile.out_scale;
      if (crossings) {
        atomicAdd(&tile.clipped[row], crossings);
      }
    }
  }
  tile.rng[thread].store(state);
}

template <bool WithWeightNoise, size_t Width = 0> __global__ void kernelWideAdc(WideAdcGroup group) {
  const auto &tile = group.tiles[blockIdx.y];
  if (blockIdx.x >= tile.blocks) {
    return;
  }
  const size_t width = Width ? Width : tile.width;
  const size_t thread = static_cast<size_t>(tile.threads) * blockIdx.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(tile.threads) * tile.blocks;
  if (WithWeightNoise && tile.weight_noise_variance) {
    // Each thread owns the same product elements and RNG state in both passes.
    // The first pass advances weight noise even for rows accepted by earlier BM rounds.
    applyBatchedWeightReadNoise(
        tile.product, tile.product, width, tile.batch, false, tile.weight_noise_variance,
        tile.rng, thread, stride);
  }
  outputBoundManagementBatch(
      tile.output, tile.product, width, tile.batch, false, tile.scale, tile.clipped, nullptr,
      tile.noise, tile.lower, tile.upper, tile.resolution, tile.stochastic_rounding, tile.out_scale,
      tile.test_negative_bound, tile.asymmetry, tile.rng, tile.completed, thread, stride);
}

template <bool Mapped, int BlockThreads, int MaxPasses>
__device__ void fusedBackwardRead64Chunk(
    const FusedRead64Tile &tile, const float (&transposed)[64][65], curandState &rng,
    int row_offset, bool diagnostics) {
  constexpr int width = fused_backward_read_width;
  constexpr int rows_per_block = BlockThreads / width;
  const auto &prep = tile.preparation;
  const auto &adc = tile.adc;
  const int column = threadIdx.x % width;
  const int local_row = threadIdx.x / width;
  const int first_row = blockIdx.x * rows_per_block;
  const int period = gridDim.x * rows_per_block;
  const int waves = 1 + (adc.batch - 1 - first_row) / period;

  __shared__ float projected[rows_per_block][width];
  __shared__ float warp_maxima[MaxPasses][rows_per_block * 2];
  __shared__ int warp_crossings[rows_per_block * 2];
  float inputs[MaxPasses] = {};
  float scales[MaxPasses] = {};
  unsigned finished = 0;
#pragma unroll
  for (int wave = 0; wave < MaxPasses; ++wave) {
    const int row = first_row + local_row + wave * period;
    const bool valid = wave < waves && row < adc.batch;
    if constexpr (Mapped) {
      if (wave < waves) {
        const float value = valid
            ? __fmul_rn(tile.input[(row_offset + row) * tile.row_stride + column * tile.column_stride],
                        tile.mapping[tile.channelwise_mapping ? column : 0])
            : 0.0f;
        inputs[wave] = value;
        float maximum = fabsf(value);
        for (int offset = 16; offset > 0; offset >>= 1) {
          maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        }
        if (column == 0 || column == 32) {
          warp_maxima[wave][2 * local_row + column / 32] = maximum;
        }
      }
    } else if (valid) {
      inputs[wave] = tile.input[row * width + column];
      scales[wave] = prep.nm[row];
    }
  }
  if constexpr (Mapped) {
    __syncthreads();
#pragma unroll
    for (int wave = 0; wave < MaxPasses; ++wave) {
      if (wave < waves) {
        scales[wave] =
            fmaxf(warp_maxima[wave][2 * local_row], warp_maxima[wave][2 * local_row + 1]);
      }
    }
  }

  // The strided positions of each virtual ADC thread run in the same
  // round-major order as the unfused read, including partially active rounds.
  int round = 1;
  float gain = 1.0f;
  bool pending;
  do {
    pending = false;
    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      const unsigned wave_bit = 1u << wave;
      const bool active = row < adc.batch && (finished & wave_bit) == 0;
      if (!__syncthreads_or(active)) {
        continue;
      }
      const float scale = scales[wave];
      int crossings = 0;
      if (active) {
        float x = scale > 0.0f ? inputs[wave] / scale : inputs[wave];
        if (tile.input_resolution > 0.0f) {
          x = tile.input_resolution * rintf(x / tile.input_resolution);
        }
        x = x > tile.input_bound ? tile.input_bound : x;
        projected[local_row][column] = x < -tile.input_bound ? -tile.input_bound : x;
      }
      __syncthreads();
      if (active) {
        float value = 0.0f;
#pragma unroll
        for (int k = 0; k < width; ++k) {
          value = __fmaf_rn(projected[local_row][k], transposed[k][column], value);
        }
        value = readAdcValue(
            value, scale, adc.noise, adc.lower, adc.upper, adc.resolution, adc.asymmetry,
            adc.stochastic_rounding, adc.test_negative_bound, rng, crossings);
        adc.output[static_cast<int64_t>(row_offset + row) * width + column] = value * adc.out_scale;
      }
      const unsigned mask = __ballot_sync(0xffffffffu, crossings != 0);
      if (column == 0 || column == 32) {
        warp_crossings[2 * local_row + column / 32] = __popc(mask);
      }
      __syncthreads();
      if (active) {
        const int clipped = warp_crossings[2 * local_row] + warp_crossings[2 * local_row + 1];
        int status = 0;
        if (clipped == 0) {
          status = 1;
        } else {
          if (gain > tile.max_factor) {
            status = 2;
          } else if (tile.resolution_limit >= 0.0f && gain > tile.resolution_limit) {
            status = 3;
          }
        }
        if (status) {
          finished |= wave_bit;
          if (diagnostics && column == 0) {
            prep.status[row] = status;
            prep.failures[row] = round - (clipped == 0);
            prep.completion_round[row] = round;
            prep.clipped[row] = clipped;
            prep.scale[row] = scale;
            prep.gain[row] = gain;
          }
        } else {
          scales[wave] *= 2.0f;
          pending = true;
        }
      }
    }
    ++round;
    gain *= 2.0f;
  } while (__syncthreads_or(pending));

}

template <bool Mapped, int BlockThreads, int MaxPasses, int MinBlocks>
__global__ __launch_bounds__(BlockThreads, MinBlocks) void kernelFusedBackwardRead64(
    FusedRead64Group group) {
  constexpr int width = fused_backward_read_width;
  const auto &tile = group.tiles[blockIdx.y];
  const int rng_index = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ float transposed[width][width + 1];
  for (int element = threadIdx.x; element < width * width; element += blockDim.x) {
    transposed[element % width][element / width] = tile.weights[element];
  }
  auto rng = tile.adc.rng[rng_index].load();
  for (int chunk = 0; chunk < group.chunks; ++chunk) {
    // Each virtual ADC lane sees the same chunk sequence and keeps its RNG
    // across chunks. Only the last chunk survives in the tile's diagnostics.
    fusedBackwardRead64Chunk<Mapped, BlockThreads, MaxPasses>(
        tile, transposed, rng, chunk * tile.adc.batch, chunk + 1 == group.chunks);
  }
  tile.adc.rng[rng_index].store(rng);
}

template <int BlockThreads, int MaxPasses, int MinBlocks>
__global__ __launch_bounds__(BlockThreads, MinBlocks) void kernelFusedForwardRead64(
    FusedRead64Group group) {
  constexpr int width = fused_backward_read_width;
  constexpr int rows_per_block = BlockThreads / width;
  const auto &tile = group.tiles[blockIdx.y];
  const auto &prep = tile.preparation;
  const auto &adc = tile.adc;
  const int column = threadIdx.x % width;
  const int local_row = threadIdx.x / width;
  const int first_row = blockIdx.x * rows_per_block;
  const int period = gridDim.x * rows_per_block;
  const int waves = 1 + (adc.batch - 1 - first_row) / period;
  const int rng_index = (first_row + local_row) * width + column;

  __shared__ float weights[width][width];
  __shared__ float projected[MaxPasses][rows_per_block][width];
  __shared__ float variance[MaxPasses][rows_per_block];
  __shared__ int warp_crossings[MaxPasses][2 * rows_per_block];
  for (int element = threadIdx.x; element < width * width; element += blockDim.x) {
    weights[element / width][element % width] = tile.weights[element];
  }
  auto rng = adc.rng[rng_index].load();
  float scales[MaxPasses] = {};
  float values[MaxPasses] = {};
  unsigned finished = 0;
  for (int wave = 0; wave < waves; ++wave) {
    const int row = first_row + local_row + wave * period;
    if (row < adc.batch) {
      scales[wave] = prep.nm[row];
    }
  }
  int round = 1;
  float gain = 1.0f;
  bool pending;
  do {
    pending = false;
    // Preserve the RNG order of DAC, weight noise, then ADC within a round.
    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      if (row < adc.batch && (finished & (1u << wave)) == 0) {
        const float scale = scales[wave];
        float input = tile.input[row * width + column];
        input = scale > 0.0f ? input / scale : input;
        if (tile.input_resolution > 0.0f) {
          input /= tile.input_resolution;
          if (tile.input_stochastic_rounding) {
            input += curand_uniform(&rng) - 0.5f;
          }
          input = tile.input_resolution * rintf(input);
        }
        if (tile.input_noise > 0.0f) {
          input += tile.input_noise * curand_normal(&rng);
        }
        input = input > tile.input_bound ? tile.input_bound : input;
        projected[wave][local_row][column] = input < -tile.input_bound ? -tile.input_bound : input;
      }
    }
    __syncthreads();

    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      const bool active = row < adc.batch && (finished & (1u << wave)) == 0;
      if (active && column < 4) {
        // Match the admitted vendor GEMV's 64-term square-sum order.
        float sum = 0.0f;
#pragma unroll
        for (int k = column; k < width; k += 4) {
          const float value = projected[wave][local_row][k];
          sum = __fadd_rn(sum, __fmul_rn(value, value));
        }
        sum = __fadd_rn(sum, __shfl_xor_sync(0xf, sum, 2, 4));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xf, sum, 1, 4));
        if (column == 0) {
          variance[wave][local_row] = sum * tile.weight_noise_variance_scale;
        }
      }
    }
    __syncthreads();

    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      if (row < adc.batch) {
        // Weight noise advances for completed rows as long as another row in the tile retries.
        const float draw = curand_normal(&rng);
        if ((finished & (1u << wave)) == 0) {
          float product = 0.0f;
#pragma unroll
          for (int k = 0; k < width; ++k) {
            product = __fmaf_rn(projected[wave][local_row][k], weights[k][column], product);
          }
          values[wave] = product + draw * sqrtf(variance[wave][local_row]);
        }
      }
    }

    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      const bool active = row < adc.batch && (finished & (1u << wave)) == 0;
      int crossings = 0;
      if (active) {
        const float value = readAdcValue(
            values[wave], scales[wave], adc.noise, adc.lower, adc.upper, adc.resolution,
            adc.asymmetry, adc.stochastic_rounding, adc.test_negative_bound, rng, crossings);
        adc.output[row * width + column] = value * adc.out_scale;
      }
      const unsigned mask = __ballot_sync(0xffffffffu, crossings != 0);
      if (column == 0 || column == 32) {
        warp_crossings[wave][2 * local_row + column / 32] = __popc(mask);
      }
    }
    __syncthreads();

    for (int wave = 0; wave < waves; ++wave) {
      const int row = first_row + local_row + wave * period;
      const unsigned wave_bit = 1u << wave;
      const bool active = row < adc.batch && (finished & wave_bit) == 0;
      if (active) {
        const int clipped =
            warp_crossings[wave][2 * local_row] + warp_crossings[wave][2 * local_row + 1];
        const int status = clipped == 0 ? 1 : (gain > tile.max_factor ? 2 :
            (tile.resolution_limit >= 0.0f && gain > tile.resolution_limit ? 3 : 0));
        if (status) {
          finished |= wave_bit;
          if (column == 0) {
            prep.status[row] = status;
            prep.failures[row] = round - (clipped == 0);
            prep.completion_round[row] = round;
            prep.clipped[row] = clipped;
            prep.gain[row] = gain;
            prep.scale[row] = scales[wave];
          }
        } else {
          scales[wave] *= 2.0f;
          pending = true;
        }
      }
    }
    ++round;
    gain *= 2.0f;
  } while (__syncthreads_or(pending));
  if (threadIdx.x == 0) {
    tile.tile_rounds[1 + blockIdx.x] = round - 1;
    if (round > 2) {
      atomicMax(tile.tile_rounds, round - 1);
    }
  }
  adc.rng[rng_index].store(rng);
}

template <int BlockThreads> __global__ void kernelFinishForwardRead64Rng(FusedRead64Group group) {
  const auto &tile = group.tiles[blockIdx.y];
  const int rounds = *tile.tile_rounds;
  if (rounds <= 1) {
    return;
  }
  const auto &adc = tile.adc;
  const int period = adc.blocks * adc.threads;
  const int elements = adc.batch * adc.width;
  for (int lane = blockIdx.x * blockDim.x + threadIdx.x; lane < period;
       lane += blockDim.x * gridDim.x) {
    const int extra_rounds = rounds - tile.tile_rounds[1 + lane / BlockThreads];
    if (extra_rounds > 0) {
      auto rng = adc.rng[lane].load();
      // Only weight noise consumes RNG after every row of a block completes.
      const int extra_draws = extra_rounds * (1 + (elements - 1 - lane) / period);
      for (int draw = 0; draw < extra_draws; ++draw) {
        curand_normal(&rng);
      }
      adc.rng[lane].store(rng);
    }
  }
}

} // namespace

void applyWideDac(const WideDacGroup &group, int count, int max_blocks, cudaStream_t stream) {
  const dim3 grid(max_blocks, count);
  kernelWideDac<<<grid, group.tiles[0].threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

void applyWideAdc(const WideAdcGroup &group, int count, int max_blocks, cudaStream_t stream) {
  const dim3 grid(max_blocks, count);
  const auto has_weight_noise = [](const auto &tile) { return tile.weight_noise_variance; };
  const auto noise_fits = [](const auto &tile) {
    return tile.weight_noise_variance && tile.completed &&
        tile.width == register_adc_width && (tile.noise > 0.0f || tile.stochastic_rounding) &&
        register_adc_width * tile.batch <=
            register_adc_samples * static_cast<size_t>(tile.blocks) * tile.threads;
  };
  if (std::all_of(group.tiles, group.tiles + count, noise_fits)) {
    kernelWideAdcRegisterNoise<<<grid, group.tiles[0].threads, 0, stream>>>(group);
  } else if (std::any_of(group.tiles, group.tiles + count, has_weight_noise)) {
    kernelWideAdc<true><<<grid, group.tiles[0].threads, 0, stream>>>(group);
  } else if (std::all_of(group.tiles, group.tiles + count,
                        [](const auto &tile) { return tile.width == register_adc_width; })) {
    // A fixed width lets CUDA derive the row index without a runtime division.
    kernelWideAdc<false, register_adc_width><<<grid, group.tiles[0].threads, 0, stream>>>(group);
  } else {
    kernelWideAdc<false><<<grid, group.tiles[0].threads, 0, stream>>>(group);
  }
  CUDA_CALL(cudaGetLastError());
}

void applyFusedBackwardRead(const FusedRead64Group &group, int count, cudaStream_t stream) {
  static_assert(sizeof(FusedRead64Group) < 4096);
  const auto &adc = group.tiles[0].adc;
  if (adc.batch * adc.width <= 3 * adc.blocks * adc.threads && group.tiles[0].mapping) {
    const dim3 grid(2 * adc.blocks, count);
    kernelFusedBackwardRead64<true, 256, 3, 3><<<grid, 256, 0, stream>>>(group);
  } else if (group.tiles[0].mapping) {
    const dim3 grid(adc.blocks, count);
    kernelFusedBackwardRead64<true, 512, 4, 1><<<grid, 512, 0, stream>>>(group);
  } else {
    const dim3 grid(adc.blocks, count);
    kernelFusedBackwardRead64<false, 512, 4, 1><<<grid, 512, 0, stream>>>(group);
  }
  CUDA_CALL(cudaGetLastError());
}

void applyFusedForwardRead(const FusedRead64Group &group, int count, cudaStream_t stream) {
  static_assert(sizeof(FusedRead64Group) < 4096);
  const auto &adc = group.tiles[0].adc;
  const dim3 repair_grid(8, count);
  if (adc.batch * adc.width <= 3 * adc.blocks * adc.threads) {
    kernelFusedForwardRead64<256, 3, 4><<<dim3(2 * adc.blocks, count), 256, 0, stream>>>(group);
    CUDA_CALL(cudaGetLastError());
    kernelFinishForwardRead64Rng<256><<<repair_grid, 256, 0, stream>>>(group);
  } else {
    kernelFusedForwardRead64<512, 4, 2><<<dim3(adc.blocks, count), 512, 0, stream>>>(group);
    CUDA_CALL(cudaGetLastError());
    kernelFinishForwardRead64Rng<512><<<repair_grid, 256, 0, stream>>>(group);
  }
  CUDA_CALL(cudaGetLastError());
}

} // namespace RPU

#include "one_hot_product.h"

namespace RPU {
namespace {

__global__ void kernelOneHotProduct(OneHotProductGroup group) {
  const auto &tile = group.tiles[blockIdx.y];
  const int first_row = blockIdx.x * blockDim.y + threadIdx.y;
  for (int row = first_row; row < tile.rows; row += gridDim.x * blockDim.y) {
    const int64_t address = tile.coordinates[row];
    const bool valid = address >= 0 && address < tile.inputs;
    const float input = valid ? tile.dac[row * tile.inputs + address] : 0.0f;
    for (int col = threadIdx.x; col < tile.outputs; col += blockDim.x) {
      auto &output = tile.result[row * tile.outputs + col];
      output = valid ? __fmaf_rn(tile.weights[col * tile.inputs + address], input, 0.0f) : 0.0f;
    }
  }
}

} // namespace

void computeOneHotProducts(
    const OneHotProductGroup &group, int count, int max_rows, cudaStream_t stream) {
  constexpr int rows = 4;
  const dim3 threads(32, rows);
  const dim3 grid(std::min(4096, (max_rows - 1) / rows + 1), count);
  kernelOneHotProduct<<<grid, threads, 0, stream>>>(group);
  CUDA_CALL(cudaGetLastError());
}

} // namespace RPU
