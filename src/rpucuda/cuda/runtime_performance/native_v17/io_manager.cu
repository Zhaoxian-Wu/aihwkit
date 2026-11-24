/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "io_manager.h"

#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <type_traits>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>

#include "cuda_fp16_util.h"
#include "cuda_math_util.h"
#include "cuda_util.h"
#include "forward_backward_pass.h"
#include "io_iterator.h"
#include "sout_prepared_head.h"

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
    local_state = random_states[tid];                                                              \
  }

#define STOCH_FINALIZE(STOCHIF)                                                                    \
  if (STOCHIF && tid < total_states) {                                                             \
    random_states[tid] = local_state;                                                              \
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

namespace {
// Integer-only: preserve each thread's element and random-draw sequence.
class IncrementalBatchIndex {
public:
  __device__ __forceinline__ IncrementalBatchIndex(
      size_t tid, size_t stride, size_t size, size_t batch, bool trans, bool enabled)
      : divisor_(trans ? batch : size), trans_(trans), enabled_(enabled) {
    if (enabled_) {
      quotient_ = tid / divisor_;
      remainder_ = tid - quotient_ * divisor_;
      step_quotient_ = stride / divisor_;
      step_remainder_ = stride - step_quotient_ * divisor_;
    }
  }
  __device__ __forceinline__ size_t next(size_t idx) {
    if (!enabled_) {
      return trans_ ? idx % divisor_ : idx / divisor_;
    }
    const size_t result = trans_ ? remainder_ : quotient_;
    // Advance before a completed-row continue. The positive int-sized
    // divisor bounds both remainders, so their sum cannot overflow size_t.
    quotient_ += step_quotient_;
    remainder_ += step_remainder_;
    if (remainder_ >= divisor_) {
      remainder_ -= divisor_;
      ++quotient_;
    }
    return result;
  }
private:
  size_t divisor_, quotient_ = 0, remainder_ = 0;
  size_t step_quotient_ = 0, step_remainder_ = 0;
  bool trans_, enabled_;
};

bool useIncrementalBatchIndex(size_t elements, int blocks, int threads, int operation) {
  if (blocks <= 0 || threads <= 0 ||
      elements / (static_cast<size_t>(blocks) * threads) < 4) {
    return false;
  }
  using IndexGate = int (*)(int);
  static auto gate = reinterpret_cast<IndexGate>(
      dlsym(RTLD_DEFAULT, "sout_incremental_batch_index"));
  // Absent or disabled adapter retains division-based indexing.
  return gate && gate(operation);
}
bool useStaticIO(int operation) {
  using StaticGate = int (*)(int);
  static auto gate = reinterpret_cast<StaticGate>(
      dlsym(RTLD_DEFAULT, "sout_static_io"));
  return gate && gate(operation);
}
} // namespace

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
    curandState *random_states) {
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
    curandState *random_states) {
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
    curandState *random_states,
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
__global__ void kernelFinishPerVectorAttempt(
    const int batch, const int round, const int *clipped, int *status, int *failures,
    int *completion_round, const T *gain, const T max_factor, const T res_limit,
    int *any_active) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch || status[i] != 0) {
    return;
  }
  if (clipped[i] == 0) {
    status[i] = 1;
  } else {
    failures[i]++;
    if (gain[i] > max_factor) {
      status[i] = 2;
    } else if (res_limit >= (T)0.0 && gain[i] > res_limit) {
      status[i] = 3;
    } else {
      atomicExch(any_active, 1);
    }
  }
  if (status[i] != 0) {
    completion_round[i] = round;
  }
}

template <typename T>
__global__ void kernelPreparePerVectorAttempt(
    const int batch, const bool first, const bool worst_case, const bool scalar_nm, const T *nm,
    T *scale, T *gain, const int *status, int *clipped) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch || status[i] != 0) {
    return;
  }
  if (first) {
    gain[i] = (T)1.0;
    scale[i] = nm ? nm[scalar_nm ? 0 : i] : (T)1.0;
  } else if (worst_case) {
    // IterativeWorstCase changes NM on the first retry, as in legacy.
    gain[i] = (T)1.0;
    scale[i] = nm[i];
  } else {
    gain[i] *= (T)2.0;
    scale[i] *= (T)2.0;
  }
  clipped[i] = 0;
}

/*********************************************************************************/
/* Input management with bound management*/
template <typename T, typename InputIteratorT, bool static_io = false>
__global__ void kernelInputBoundManagementBatch(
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
    curandState *random_states,
    const int *completed = nullptr,
    const bool incremental_batch_index = false) {

  const bool trans = static_io ? false : trans_in;
  const size_t total_size = size * m_batch;
  T std = static_io ? (T)0.0 : inp_noise_std;
  T res = resolution;
  bool sr = static_io ? false : (sto_round && (res > (T)0.0));
  bool stoch_if = sr || std > (T)0.0;

  STOCH_DEFINITIONS(stoch_if, total_size);
  IncrementalBatchIndex batch_index(
      tid, total_threads, size, m_batch, trans, static_io || incremental_batch_index);

  STRIDE_LOOP(
      total_size, value,

      size_t sidx = batch_index.next(idx);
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

// Deterministic row-major float DAC only. The original RNG allocation remains
// in the caller; no RNG is loaded, changed, skipped or redrawn by either path.
__global__ void kernelInputBoundManagementVector4(
    float *output, const float *input, size_t size, size_t batch,
    const float *scale_values, float bound_lower, float bound_upper,
    float resolution, float asymmetry) {
  using T = float;
  const size_t groups_per_row = size / 4;
  const size_t total_groups = groups_per_row * batch;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t tid = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  const T bu = bound_upper, bl = bound_lower, res = resolution;
  IncrementalBatchIndex batch_index(tid, stride, groups_per_row, batch, false, true);
  for (size_t idx = tid; idx < total_groups; idx += stride) {
    const T svalue = scale_values[batch_index.next(idx)];
    const float4 packed = reinterpret_cast<const float4 *>(input)[idx];
    T values[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      T value = values[lane];
      APPLY_INPUT_NOISE_MANAGMENT(svalue);
      DISCRETIZE_VALUE;
      BOUND_CHECK;
      APPLY_ASYMMETRY;
      values[lane] = value;
    }
    reinterpret_cast<float4 *>(output)[idx] =
        make_float4(values[0], values[1], values[2], values[3]);
  }
}


// The original vector4 DAC operations, preceded by identical RN preparation.
__global__ void kernelInputBoundManagementPrepared4(
    float *output, SoutPreparedHeadView input, const float *scale_values,
    float bound_lower, float bound_upper, float resolution, float asymmetry) {
  using T = float;
  const size_t groups_per_row = input.width / 4;
  const size_t count = groups_per_row * input.batch;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t tid = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  const T bu = bound_upper, bl = bound_lower, res = resolution;
  IncrementalBatchIndex batch_index(tid, stride, groups_per_row, input.batch, false, true);
  for (size_t index = tid; index < count; index += stride) {
    const size_t row = batch_index.next(index);
    const T svalue = scale_values[row], l2_scale = input.scales[row];
    const bool active = input.active[row];
    const float4 packed = reinterpret_cast<const float4 *>(input.errors)[index];
    T values[4] = {packed.x, packed.y, packed.z, packed.w};
    const size_t first_channel = (index - row * groups_per_row) * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      T value = preparedHeadValue(values[lane], l2_scale, active,
          input.mapping[input.channels == 1 ? 0 : first_channel + lane]);
      APPLY_INPUT_NOISE_MANAGMENT(svalue);
      DISCRETIZE_VALUE;
      BOUND_CHECK;
      APPLY_ASYMMETRY;
      values[lane] = value;
    }
    reinterpret_cast<float4 *>(output)[index] =
        make_float4(values[0], values[1], values[2], values[3]);
  }
}

// Primitive gate entry; no random state is touched by deterministic input DAC.
extern "C" int sout_prepared_head_dac_probe_v14(
    float *output, const SoutPreparedHeadView *view, const float *nm_scales,
    float bound, float resolution, float asymmetry, int blocks, int threads,
    void *stream_pointer) {
  if (!view || !view->width || !view->batch || blocks <= 0 || threads <= 0) {
    return cudaErrorInvalidValue;
  }
  const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (view->width % 4 == 0 && reinterpret_cast<std::uintptr_t>(view->errors) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(output) % 16 == 0) {
    kernelInputBoundManagementPrepared4<<<blocks, threads, 0, stream>>>(
        output, *view, nm_scales, -bound, bound, resolution, asymmetry);
  } else {
    kernelInputBoundManagementBatch<float, SoutPreparedHeadIterator, true>
        <<<blocks, threads, 0, stream>>>(output, SoutPreparedHeadIterator(*view),
        view->width, view->batch, false, nm_scales, -bound, bound, resolution,
        false, 0.0f, asymmetry, nullptr, nullptr, true);
  }
  return cudaPeekAtLastError();
}


// Only skip values proved to round to signed zero. Every other value executes
// the unchanged prepared/DAC operations. No RNG operation is removed.
template <bool audit = false>
__global__ void kernelInputBoundManagementPreparedZero4(
    float *output, SoutPreparedHeadView input, const float *scale_values,
    float bound_lower, float bound_upper, float resolution, float asymmetry,
    unsigned long long *shortcut_count = nullptr) {
  using T = float;
  const size_t groups_per_row = input.width / 4;
  const size_t count = groups_per_row * input.batch;
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t tid = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  const T bu=bound_upper, bl=bound_lower, res=resolution;
  const float mapping=input.mapping[0], abs_mapping=fabsf(mapping);
  const bool zero_periphery = input.channels == 1 && isfinite(mapping) &&
      isfinite(res) && bl <= 0.0f && bu >= 0.0f;
  const bool healthy_periphery = zero_periphery && res >= 0x1p-30f && res <= 0x1p30f &&
      abs_mapping >= 0x1p-30f && abs_mapping <= 0x1p30f;
  unsigned long long skipped=0;
  IncrementalBatchIndex batch_index(tid,stride,groups_per_row,input.batch,false,true);
  for (size_t index=tid; index<count; index+=stride) {
    const size_t row=batch_index.next(index);
    const T svalue=scale_values[row], l2_scale=input.scales[row];
    const bool active=input.active[row];
    const float4 packed=reinterpret_cast<const float4 *>(input.errors)[index];
    T values[4]={packed.x,packed.y,packed.z,packed.w};
    bool all_zero=zero_periphery && !active;
    if (active && healthy_periphery && l2_scale >= 0x1p-30f && l2_scale <= 0x1p30f &&
        svalue >= 0x1p-30f && svalue <= 0x1p30f) {
      const float threshold=__fdiv_rn(__fmul_rn(__fmul_rn(
          __fmul_rn(l2_scale,svalue),res),0.49f),abs_mapping);
      all_zero=true;
#pragma unroll
      for (int lane=0; lane<4; ++lane) {
        all_zero=all_zero && fabsf(values[lane]) <= threshold;
      }
    }
    if (all_zero) {
#pragma unroll
      for (int lane=0; lane<4; ++lane) {
        const unsigned int sign=(active ? __float_as_uint(values[lane]) : 0u) ^
            __float_as_uint(mapping);
        values[lane]=__uint_as_float(sign & 0x80000000u);
      }
      if constexpr (audit) { skipped+=4; }
    } else {
      const size_t first_channel=(index-row*groups_per_row)*4;
#pragma unroll
      for (int lane=0; lane<4; ++lane) {
        T value=preparedHeadValue(values[lane],l2_scale,active,
            input.mapping[input.channels==1 ? 0 : first_channel+lane]);
        APPLY_INPUT_NOISE_MANAGMENT(svalue);
        DISCRETIZE_VALUE;
        BOUND_CHECK;
        APPLY_ASYMMETRY;
        values[lane]=value;
      }
    }
    reinterpret_cast<float4 *>(output)[index]=
        make_float4(values[0],values[1],values[2],values[3]);
  }
  if constexpr (audit) {
    if (skipped) { atomicAdd(shortcut_count,skipped); }
  }
}

bool usePreparedZero() {
  using Gate=int (*)();
  static auto gate=reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT,"sout_prepared_zero"));
  return gate && gate();
}

extern "C" int sout_prepared_zero_probe_v16(
    float *output, const SoutPreparedHeadView *view, const float *nm_scales,
    float bound, float resolution, float asymmetry, int blocks, int threads,
    int request_zero, int *selected, unsigned long long *shortcut_count,
    void *stream_pointer) {
  if (!view || !view->width || !view->batch || blocks<=0 || threads<=0 || !selected) {
    return cudaErrorInvalidValue;
  }
  const auto stream=reinterpret_cast<cudaStream_t>(stream_pointer);
  *selected=request_zero && view->channels==1 && view->width%4==0 &&
      reinterpret_cast<std::uintptr_t>(view->errors)%16==0 &&
      reinterpret_cast<std::uintptr_t>(output)%16==0;
  if (*selected) {
    if (shortcut_count) {
      kernelInputBoundManagementPreparedZero4<true><<<blocks,threads,0,stream>>>(
          output,*view,nm_scales,-bound,bound,resolution,asymmetry,shortcut_count);
    } else {
      kernelInputBoundManagementPreparedZero4<false><<<blocks,threads,0,stream>>>(
          output,*view,nm_scales,-bound,bound,resolution,asymmetry);
    }
    return cudaPeekAtLastError();
  }
  return sout_prepared_head_dac_probe_v14(
      output,view,nm_scales,bound,resolution,asymmetry,blocks,threads,stream_pointer);
}

bool vectorInputSupported(
    const float *input, float *output, size_t size, bool trans, bool sr,
    float noise, const int *completed) {
  return size >= 4 && size % 4 == 0 && !trans && !sr && noise == 0.0f && !completed &&
         reinterpret_cast<std::uintptr_t>(input) % alignof(float4) == 0 &&
         reinterpret_cast<std::uintptr_t>(output) % alignof(float4) == 0;
}
bool useVectorInput() {
  using Gate = int (*)();
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_vector_input"));
  return gate && gate();
}

// Private direct entry for old/new actual native DAC arithmetic and fallback.
extern "C" int sout_vector_input_native_probe(
    float *output, const float *input, const float *scales, curandState *states,
    const int *completed, size_t size, size_t batch, float bound, float resolution,
    float asymmetry, int options, int blocks, int threads, int request_vector,
    int *selected, void *stream_pointer) {
  if (!size || !batch || blocks <= 0 || threads <= 0 || threads > 1024) {
    return cudaErrorInvalidValue;
  }
  const bool trans = options & 1, sr = options & 2;
  const float noise = options & 4 ? 0.06f : 0.0f;
  const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  *selected = request_vector && vectorInputSupported(input, output, size, trans, sr, noise, completed);
  if (*selected) {
    kernelInputBoundManagementVector4<<<blocks, threads, 0, stream>>>(
        output, input, size, batch, scales, -bound, bound, resolution, asymmetry);
  } else if (!trans && !sr && noise == 0.0f && !completed) {
    kernelInputBoundManagementBatch<float, const float *, true><<<blocks, threads, 0, stream>>>(
        output, input, size, batch, false, scales, -bound, bound, resolution,
        false, 0.0f, asymmetry, states, nullptr, true);
  } else {
    kernelInputBoundManagementBatch<float, const float *><<<blocks, threads, 0, stream>>>(
        output, input, size, batch, trans, scales, -bound, bound, resolution,
        sr, noise, asymmetry, states, completed, true);
  }
  return static_cast<int>(cudaGetLastError());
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
    curandState *random_states) {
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
    curandState *random_states) {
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
    curandState *random_states,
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

template <typename T, typename OutputIteratorT, bool static_io = false>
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
    curandState *random_states,
    const int *completed = nullptr,
    const bool incremental_batch_index = false) {

  const bool trans = static_io ? false : trans_in;
  const T std = out_noise;
  const size_t total_size = size * m_batch;
  const T res = resolution;
  const T osc = out_scale;
  const bool sr = static_io ? false : sto_round;
  const bool stoch_if = sr || std > (T)0.0;
  const bool test_neg = bm_test_negative_bound;

  STOCH_DEFINITIONS(stoch_if, total_size);
  IncrementalBatchIndex batch_index(
      tid, total_threads, size, m_batch, trans, static_io || incremental_batch_index);

  int exceeded = 0;

  STRIDE_LOOP(
      total_size, value * osc,

      size_t sidx = batch_index.next(idx);
      if (completed && completed[sidx] != 0) {
        continue;
      }
      T local_scale = scale_values[sidx];

      ADD_NOISE;

      APPLY_ASYMMETRY;

      DISCRETIZE_VALUE_STOCH;

      if (value > bu) {
        value = bu;
        if (completed) {
          atomicAdd(&exceeded_values_out[sidx], 1);
        } else {
          exceeded_values_out[sidx] = 1;
        }
        exceeded++;
      } if (value < bl) {
        value = bl;
        if (test_neg) {
          if (completed) {
            atomicAdd(&exceeded_values_out[sidx], 1);
          } else {
            exceeded_values_out[sidx] = 1;
          }
          exceeded++;
        }
      }

      APPLY_OUTPUT_NOISE_MANAGMENT(local_scale););

  STOCH_FINALIZE(stoch_if);

  if (exceeded > 0) {
    atomicAdd(any_exceeded_out, 1);
  }
}



// Forward-only research scope, bound to the actual input and I/O-manager owner.
inline void bindOutputMappingScope(const void *owner, const float *input,
    size_t input_size, size_t output_size, size_t batch, void *stream) {
  using Gate = int (*)(const void *, const float *, size_t, size_t, size_t, void *);
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_output_mapping_bind"));
  if (gate && gate(owner, input, input_size, output_size, batch, stream) < 0) {
    RPU_FATAL("Output mapping input scope mismatch");
  }
}
inline const float *queryOutputMappingScope(const void *owner, size_t size,
    size_t batch, void *stream) {
  using Gate = const float *(*)(const void *, size_t, size_t, void *);
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_output_mapping_query"));
  return gate ? gate(owner, size, batch, stream) : nullptr;
}
inline void markOutputMappingScope(const void *owner) {
  using Gate = int (*)(const void *);
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_output_mapping_mark"));
  if (!gate || gate(owner) != 0) {
    RPU_FATAL("Output mapping launch scope mismatch");
  }
}
struct SoutMappedOutputIterator {
  float *output;
  const float *mapping;
  struct Store {
    float *destination;
    const float *mapping;
    __device__ __forceinline__ void operator=(float value) const {
      // This is the additional RN multiplication of standard post_forward.
      // It must follow the original output-scale operation and all BM tests.
      *destination = __fmul_rn(value, mapping[0]);
    }
  };
  __device__ __forceinline__ Store operator[](size_t index) const {
    return {output + index, mapping};
  }
};

// Exact SDK pair generation for the row-major, no-SR, legacy-BM path only.
// All converter/BM operations retain the original source order. The old kernel
// remains byte-for-byte source-identical for every unsupported/disabled case.
__global__ void kernelOutputBoundManagementBatchPaired(
    float *output, const float *input, size_t size, size_t batch,
    const float *scale_values, int *exceeded_values_out, int *any_exceeded_out,
    float out_noise, float bound_lower, float bound_upper, float resolution,
    float out_scale, bool bm_test_negative_bound, float asymmetry,
    curandState *random_states) {
  using T = float;
  const size_t total_size = size * batch;
  const T std = out_noise, res = resolution, osc = out_scale;
  const bool test_neg = bm_test_negative_bound;
  const size_t total_threads = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t total_states = MIN(total_threads, total_size);
  const size_t tid = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  T bu = bound_upper, bl = bound_lower;
  curandState local_state;
  if (tid < total_states) {
    local_state = random_states[tid];
  }
  IncrementalBatchIndex batch_index(tid, total_threads, size, batch, false, true);
  int exceeded = 0;
  auto emit = [&](size_t idx, float noise) {
    const size_t sidx = batch_index.next(idx);
    const T local_scale = scale_values[sidx];
    T value = input[idx];
    value += std * noise;
    APPLY_ASYMMETRY;
    DISCRETIZE_VALUE;
    if (value > bu) {
      value = bu;
      exceeded_values_out[sidx] = 1;
      ++exceeded;
    }
    if (value < bl) {
      value = bl;
      if (test_neg) {
        exceeded_values_out[sidx] = 1;
        ++exceeded;
      }
    }
    APPLY_OUTPUT_NOISE_MANAGMENT(local_scale);
    output[idx] = value * osc;
  };
  if (tid < total_size) {
    size_t idx = tid;
    if (local_state.boxmuller_flag == EXTRA_FLAG_NORMAL) {
      emit(idx, curand_normal(&local_state));
      idx += total_threads;
    }
    while (idx < total_size && total_size - 1 - idx >= total_threads) {
      const float2 pair = curand_normal2(&local_state);
      local_state.boxmuller_extra = pair.y;
      local_state.boxmuller_flag = 0;
      emit(idx, pair.x);
      emit(idx + total_threads, pair.y);
      idx += 2 * total_threads;
    }
    if (idx < total_size) {
      emit(idx, curand_normal(&local_state));
    }
  }
  STOCH_FINALIZE(true);
  if (exceeded > 0) {
    atomicAdd(any_exceeded_out, 1);
  }
}

// Same SDK/ADC/BM body, with the additional mapped final store only.
template <typename OutputIteratorT>
__global__ void kernelOutputBoundManagementBatchPairedMapped(
    OutputIteratorT output, const float *input, size_t size, size_t batch,
    const float *scale_values, int *exceeded_values_out, int *any_exceeded_out,
    float out_noise, float bound_lower, float bound_upper, float resolution,
    float out_scale, bool bm_test_negative_bound, float asymmetry,
    curandState *random_states) {
  using T = float;
  const size_t total_size = size * batch;
  const T std = out_noise, res = resolution, osc = out_scale;
  const bool test_neg = bm_test_negative_bound;
  const size_t total_threads = static_cast<size_t>(blockDim.x) * gridDim.x;
  const size_t total_states = MIN(total_threads, total_size);
  const size_t tid = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  T bu = bound_upper, bl = bound_lower;
  curandState local_state;
  if (tid < total_states) {
    local_state = random_states[tid];
  }
  IncrementalBatchIndex batch_index(tid, total_threads, size, batch, false, true);
  int exceeded = 0;
  auto emit = [&](size_t idx, float noise) {
    const size_t sidx = batch_index.next(idx);
    const T local_scale = scale_values[sidx];
    T value = input[idx];
    value += std * noise;
    APPLY_ASYMMETRY;
    DISCRETIZE_VALUE;
    if (value > bu) {
      value = bu;
      exceeded_values_out[sidx] = 1;
      ++exceeded;
    }
    if (value < bl) {
      value = bl;
      if (test_neg) {
        exceeded_values_out[sidx] = 1;
        ++exceeded;
      }
    }
    APPLY_OUTPUT_NOISE_MANAGMENT(local_scale);
    output[idx] = value * osc;
  };
  if (tid < total_size) {
    size_t idx = tid;
    if (local_state.boxmuller_flag == EXTRA_FLAG_NORMAL) {
      emit(idx, curand_normal(&local_state));
      idx += total_threads;
    }
    while (idx < total_size && total_size - 1 - idx >= total_threads) {
      const float2 pair = curand_normal2(&local_state);
      local_state.boxmuller_extra = pair.y;
      local_state.boxmuller_flag = 0;
      emit(idx, pair.x);
      emit(idx + total_threads, pair.y);
      idx += 2 * total_threads;
    }
    if (idx < total_size) {
      emit(idx, curand_normal(&local_state));
    }
  }
  STOCH_FINALIZE(true);
  if (exceeded > 0) {
    atomicAdd(any_exceeded_out, 1);
  }
}

bool usePairedOutput() {
  using Gate = int (*)();
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_paired_output"));
  return gate && gate();
}

// Private research test entry: exercise the ACTUAL original/new native kernels
// on cloned SDK states, including clipping flags and unsupported-path fallback.
extern "C" int sout_pair_native_probe(
    float *output, const float *input, const float *scales, int *row_flags,
    int *any_flag, curandState *states, const int *completed, size_t size,
    size_t batch, float noise, float bound, float resolution, float out_scale,
    float asymmetry, int options, int blocks, int threads, int request_pair,
    int *selected, void *stream_pointer) {
  if (!size || !batch || blocks <= 0 || threads <= 0 || threads > 1024) {
    return cudaErrorInvalidValue;
  }
  const bool trans = options & 1, sr = options & 2, test_neg = options & 4;
  const bool static_ok = !trans && !sr &&
      size * batch / (static_cast<size_t>(blocks) * threads) >= 4;
  *selected = request_pair && static_ok && !completed && noise > 0 && std::isfinite(noise);
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (*selected) {
    kernelOutputBoundManagementBatchPaired<<<blocks, threads, 0, stream>>>(
        output, input, size, batch, scales, row_flags, any_flag, noise,
        -bound, bound, resolution, out_scale, test_neg, asymmetry, states);
  } else if (static_ok) {
    kernelOutputBoundManagementBatch<float, float *, true><<<blocks, threads, 0, stream>>>(
        output, input, size, batch, trans, scales, row_flags, any_flag, noise,
        -bound, bound, resolution, sr, out_scale, test_neg, asymmetry,
        states, completed, true);
  } else {
    kernelOutputBoundManagementBatch<float, float *><<<blocks, threads, 0, stream>>>(
        output, input, size, batch, trans, scales, row_flags, any_flag, noise,
        -bound, bound, resolution, sr, out_scale, test_neg, asymmetry,
        states, completed, true);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int sout_output_mapping_probe_v17(
    float *output, const float *input, const float *scales, int *rows, int *any,
    curandState *states, size_t size, size_t batch, float noise, float bound,
    float resolution, float out_scale, float asymmetry, const float *mapping,
    int options, int blocks, int threads, int request_mapping, void *stream_pointer) {
  if (!output || !input || !scales || !rows || !any || !states || !mapping ||
      !size || batch < 2 || blocks <= 0 || threads <= 0 || threads > 1024 ||
      (options & ~4) || noise < 0 || !std::isfinite(noise)) {
    return cudaErrorInvalidValue;
  }
  const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  const bool test_neg = options & 4;
  if (request_mapping) {
    SoutMappedOutputIterator mapped{output, mapping};
    if (noise > 0) {
      kernelOutputBoundManagementBatchPairedMapped<<<blocks, threads, 0, stream>>>(
          mapped, input, size, batch, scales, rows, any, noise, -bound, bound,
          resolution, out_scale, test_neg, asymmetry, states);
    } else {
      kernelOutputBoundManagementBatch<float, SoutMappedOutputIterator, true>
          <<<blocks, threads, 0, stream>>>(mapped, input, size, batch, false, scales,
              rows, any, noise, -bound, bound, resolution, false, out_scale,
              test_neg, asymmetry, states, nullptr, true);
    }
  } else if (noise > 0) {
    kernelOutputBoundManagementBatchPaired<<<blocks, threads, 0, stream>>>(
        output, input, size, batch, scales, rows, any, noise, -bound, bound,
        resolution, out_scale, test_neg, asymmetry, states);
  } else {
    kernelOutputBoundManagementBatch<float, float *, true><<<blocks, threads, 0, stream>>>(
        output, input, size, batch, false, scales, rows, any, noise, -bound, bound,
        resolution, false, out_scale, test_neg, asymmetry, states, nullptr, true);
  }
  return static_cast<int>(cudaGetLastError());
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
    const bool is_test) {

  // save for apply
  io_ = &io;
  per_vector_bm_ = io.bm_per_vector;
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
  temp_input_applied_ = context_->template getSharedBuffer<T>(RPU_BUFFER_IN, input_elements);
  temp_output_applied_ = context_->template getSharedBuffer<T>(RPU_BUFFER_OUT, output_elements);

  if (per_vector_bm_ && !io.isPerfect() && io.bound_management != BoundManagementType::None) {
    if (io.bound_management != BoundManagementType::Iterative &&
        io.bound_management != BoundManagementType::IterativeWorstCase) {
      RPU_FATAL("Per-vector BM requires iterative bound management");
    }
    if (io.mv_type != AnalogMVType::OnePass && io.mv_type != AnalogMVType::PosNegSeparate) {
      RPU_FATAL("Per-vector BM supports OnePass and PosNegSeparate MVMs");
    }
    if (per_vector_buffer_batch_ < m_batch) {
      per_vector_buffer_batch_ = m_batch;
      dev_bm_gain_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
      dev_bm_output_ = RPU::make_unique<CudaArray<T>>(context_, output_elements);
      dev_bm_status_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
      dev_bm_failures_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
      dev_bm_completion_round_ = RPU::make_unique<CudaArray<int>>(context_, m_batch);
    }
    dev_bm_status_->setConst(0);
    dev_bm_failures_->setConst(0);
    dev_bm_completion_round_->setConst(0);
    dev_bound_exceeded_->setConst(0);
  }

  if constexpr (std::is_same<T, float>::value &&
                std::is_same<InputIteratorT, const float *>::value) {
    SoutPreparedHeadView prepared;
    const int scoped = queryPreparedHead(dev_input, input_size, m_batch,
        reinterpret_cast<void *>(context_->getStream()), 0, &prepared);
    if (scoped < 0 || (scoped && (m_batch < 2 || input_trans || io.bm_per_vector ||
        io.isPerfect() || io.noise_management != NoiseManagementType::AbsMax ||
        io.bound_management != BoundManagementType::Iterative ||
        io.mv_type != AnalogMVType::OnePass || io.inp_sto_round || io.inp_noise != 0.0f))) {
      RPU_FATAL("Unsupported prepared head native input scope");
    }
  }

  if constexpr (std::is_same<T, float>::value &&
                std::is_same<InputIteratorT, const float *>::value) {
    if (m_batch >= 2 && !input_trans && !io.bm_per_vector && !io.isPerfect() &&
        io.noise_management == NoiseManagementType::AbsMax &&
        io.bound_management == BoundManagementType::Iterative &&
        io.mv_type == AnalogMVType::OnePass && !io.out_sto_round) {
      bindOutputMappingScope(this, dev_input, input_size, output_size, m_batch,
          reinterpret_cast<void *>(context_->getStream()));
    }
  }

  // noise management
  this->noise_manager_->compute(dev_input, io.noise_management, io, m_batch, input_trans, is_test);

  if (io.bound_management != BoundManagementType::None) {
    // add some logic for the bound management later
    bound_management_round_ = 0;
    reduction_due_to_bound_management_ = (T)1.0 / bound_management_factor_;
  }
}

template <typename T> void InputOutputManager<T>::releaseBuffer() {
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_IN);
  context_->template releaseSharedBuffer<T>(RPU_BUFFER_OUT);
  temp_input_applied_ = nullptr;
  temp_output_applied_ = nullptr;
}

template <typename T>
template <typename InputIteratorT>
void InputOutputManager<T>::applyToInputWithBoundManagement(InputIteratorT dev_input) {

  cudaStream_t s = context_->getStream();
  const int m_batch = temp_m_batch_;
  (void)RPU::cuda::checkedPositiveSize(m_batch, "input-bound batch");

  if (temp_in_size_ != in_size_) {
    RPU_FATAL("flexible in_size not suported");
  }
  const int in_size = in_size_;
  const size_t input_size = RPU::cuda::checkedPositiveSize(in_size, "input-bound size");

  // this will be called within a loop until all are not exceeded
  reduction_due_to_bound_management_ *= bound_management_factor_;
  bound_management_round_++;

  if (bound_management_round_ == 2 &&
      io_->bound_management == BoundManagementType::IterativeWorstCase) {

    if (io_->noise_management != NoiseManagementType::AbsMaxNPSum) {
      // recompute.
      this->noise_manager_->compute(
          dev_input, NoiseManagementType::AbsMaxNPSum, *io_, m_batch, temp_trans_, temp_is_test_);
    }
    reduction_due_to_bound_management_ = 1.0;
  }

  if (bound_management_round_ > 20) {
    std::cout << "Bound management already at " << reduction_due_to_bound_management_ << "\n";
  }

  T *nm_scale_values = noise_manager_->getScaleValues();

  if (per_vector_bm_) {
    const int blocks = context_->getNBlocks(m_batch, nthreads_);
    kernelPreparePerVectorAttempt<<<blocks, nthreads_, 0, s>>>(
        m_batch, bound_management_round_ == 1,
        bound_management_round_ == 2 &&
            io_->bound_management == BoundManagementType::IterativeWorstCase,
        io_->noise_management == NoiseManagementType::AverageAbsMaxSingleValue ||
            io_->noise_management == NoiseManagementType::AbsMaxSingleValue,
        io_->noise_management != NoiseManagementType::None ||
                (bound_management_round_ > 1 &&
                 io_->bound_management == BoundManagementType::IterativeWorstCase)
            ? nm_scale_values : nullptr,
        dev_scale_values_->getData(), dev_bm_gain_->getData(), dev_bm_status_->getData(),
        dev_bound_exceeded_->getData());
    dev_any_exceeded_->setConst(0);
    int nblocks = getInBlocksBatch(m_batch);
    kernelInputBoundManagementBatch<<<nblocks, nthreads_, 0, s>>>(
        temp_input_applied_, dev_input, in_size, m_batch, temp_trans_, dev_scale_values_->getData(),
        -io_->inp_bound, io_->inp_bound, io_->inp_res, io_->inp_sto_round, io_->inp_noise,
        io_->inp_asymmetry, context_->getRandomStates(MIN(nblocks * nthreads_, m_batch * input_size)),
        dev_bm_status_->getData());
    return;
  }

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
    // Preserve the original allocation and random-state initialization before
    // the opt-in experiment. No random draws occur in deterministic input DAC.
    auto *random_states = context_->getRandomStates(nblocks_im_batch * nthreads_);
    if constexpr (std::is_same<T, float>::value &&
                  std::is_same<InputIteratorT, const float *>::value) {
      SoutPreparedHeadView prepared;
      const int scoped = queryPreparedHead(dev_input, input_size, m_batch,
          reinterpret_cast<void *>(s), 2, &prepared);
      if (scoped < 0) {
        RPU_FATAL("Prepared head input identity changed");
      }
      if (scoped > 0) {
        if (input_size % 4 == 0 && reinterpret_cast<std::uintptr_t>(dev_input) % 16 == 0 &&
            reinterpret_cast<std::uintptr_t>(temp_input_applied_) % 16 == 0) {
          if (prepared.channels == 1 && usePreparedZero()) {
            kernelInputBoundManagementPreparedZero4<false><<<nblocks_im_batch, nthreads_, 0, s>>>(
                temp_input_applied_, prepared, dev_scale_values_->getData(),
                -io_->inp_bound, io_->inp_bound, io_->inp_res, io_->inp_asymmetry);
          } else {
          kernelInputBoundManagementPrepared4<<<nblocks_im_batch, nthreads_, 0, s>>>(
              temp_input_applied_, prepared, dev_scale_values_->getData(),
              -io_->inp_bound, io_->inp_bound, io_->inp_res, io_->inp_asymmetry);
          }
        } else {
          kernelInputBoundManagementBatch<float, SoutPreparedHeadIterator, true>
              <<<nblocks_im_batch, nthreads_, 0, s>>>(
              temp_input_applied_, SoutPreparedHeadIterator(prepared), input_size, m_batch,
              false, dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound,
              io_->inp_res, false, 0.0f, io_->inp_asymmetry, random_states, nullptr, true);
        }
        return;
      }
      // Research-only callback supplied by an isolated LD_PRELOAD adapter.
      // That adapter must prove that only one coordinate per vector is live in
      // the following matrix product. Without that proof it returns zero.
      // This is deliberately absent from the per-vector BM path.
      using PackInput = int (*)(float *, const float *, size_t, size_t, bool, bool, float,
                                const void *);
      static auto pack_input = reinterpret_cast<PackInput>(
          dlsym(RTLD_DEFAULT, "sout_pack_native_input"));
      const int packed = pack_input ? pack_input(
          temp_input_applied_, dev_input, input_size, m_batch, temp_trans_,
          io_->inp_sto_round, io_->inp_noise, nullptr) : 0;
      if (packed < 0) {
        RPU_FATAL("Experimental input packing failed");
      }
      if (packed) {
        // The SAME native DAC arithmetic runs on the live amplitudes. All
        // scale updates, output noise, ADC and BM loop control remain native.
        const int blocks = context_->getNBlocks(m_batch, nthreads_);
        kernelInputBoundManagementBatch<<<blocks, nthreads_, 0, s>>>(
            temp_input_applied_, static_cast<const float *>(temp_input_applied_ + m_batch),
            size_t{1}, m_batch, false, dev_scale_values_->getData(),
            -io_->inp_bound, io_->inp_bound, io_->inp_res,
            io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry, random_states);
        return;
      }
    }
    const bool incremental_index = std::is_same<T, float>::value && useIncrementalBatchIndex(
        input_size * static_cast<size_t>(m_batch), nblocks_im_batch, nthreads_, 0);
    if constexpr (std::is_same<T, float>::value &&
                  std::is_same<InputIteratorT, const float *>::value) {
      if (incremental_index && !temp_trans_ && io_->inp_noise == (T)0.0 &&
          !io_->inp_sto_round && useStaticIO(0)) {
        if (vectorInputSupported(dev_input, temp_input_applied_, input_size, temp_trans_,
                                 io_->inp_sto_round, io_->inp_noise, nullptr) && useVectorInput()) {
          kernelInputBoundManagementVector4<<<nblocks_im_batch, nthreads_, 0, s>>>(
              temp_input_applied_, dev_input, input_size, m_batch,
              dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound,
              io_->inp_res, io_->inp_asymmetry);
          return;
        }
        // Known row-major deterministic DAC: retain every original FP operation,
        // RNG allocation and element visit; elide only inactive branches.
        kernelInputBoundManagementBatch<T, InputIteratorT, true>
            <<<nblocks_im_batch, nthreads_, 0, s>>>(
                temp_input_applied_, dev_input, input_size, m_batch, temp_trans_,
                dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound, io_->inp_res,
                io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry,
                random_states, nullptr, true);
        return;
      }
    }
    kernelInputBoundManagementBatch<<<nblocks_im_batch, nthreads_, 0, s>>>(
        temp_input_applied_, dev_input, input_size, m_batch, temp_trans_,
        dev_scale_values_->getData(), -io_->inp_bound, io_->inp_bound, io_->inp_res,
        io_->inp_sto_round, io_->inp_noise, io_->inp_asymmetry, random_states,
        nullptr, incremental_index);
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
    applyToInputWithBoundManagement(dev_input);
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
template <typename OutputIteratorT>
bool InputOutputManager<T>::applyToOutputWithBoundManagement(
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise) {

  cudaStream_t s = context_->getStream();
  const int m_batch = temp_m_batch_;
  (void)RPU::cuda::checkedPositiveSize(m_batch, "output-bound batch");
  const size_t output_size = RPU::cuda::checkedPositiveSize(out_size_, "output-bound size");
  int nblocks_om_batch = getOutBlocksBatch(m_batch);

  if (per_vector_bm_) {
    // Always stage independently of shared MVM scratch and output iterators.
    // Completed rows are skipped before noise, ADC, flags, and writes.
    kernelOutputBoundManagementBatch<<<nblocks_om_batch, nthreads_, 0, s>>>(
        dev_bm_output_->getData(), temp_output_applied_, out_size_, m_batch, out_trans,
        dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
        dev_any_exceeded_->getData(), with_out_noise ? io_->out_noise : (T)0.0,
        -io_->out_bound, io_->out_bound, io_->out_res, io_->out_sto_round,
        temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
        context_->getRandomStates(MIN(nblocks_om_batch * nthreads_, output_size * m_batch)),
        dev_bm_status_->getData());
    dev_any_exceeded_->setConst(0);
    kernelFinishPerVectorAttempt<<<context_->getNBlocks(m_batch, nthreads_), nthreads_, 0, s>>>(
        m_batch, bound_management_round_, dev_bound_exceeded_->getData(),
        dev_bm_status_->getData(), dev_bm_failures_->getData(),
        dev_bm_completion_round_->getData(), dev_bm_gain_->getData(), (T)io_->max_bm_factor,
        io_->inp_res > (T)0.0 ? io_->max_bm_res / io_->inp_res : (T)-1.0,
        dev_any_exceeded_->getData());
    dev_any_exceeded_->copyTo(h_exceeded_);
    if (*h_exceeded_ != 0) {
      return false;
    }
    RPU::math::copyWithIterator(
        context_, dev_output, dev_bm_output_->getDataConst(), m_batch * output_size);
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

    auto *random_states = context_->getRandomStates(nblocks_om_batch * nthreads_);
    const bool incremental_index = std::is_same<T, float>::value && useIncrementalBatchIndex(
        output_size * static_cast<size_t>(m_batch), nblocks_om_batch, nthreads_, 1);
    bool launched = false;
    if constexpr (std::is_same<T, float>::value &&
                  std::is_same<OutputIteratorT, float *>::value) {
      const float *output_mapping = queryOutputMappingScope(
          this, output_size, m_batch, reinterpret_cast<void *>(s));
      if (incremental_index && !out_trans && !io_->out_sto_round && useStaticIO(1)) {
        // Noise/ADC/BM and random-state ordering are unchanged. Only the known
        // row-major index and inactive stochastic-rounding branch specialize.
        const float noise = with_out_noise ? io_->out_noise : 0.0f;
        const bool paired = noise > 0.0f && std::isfinite(noise) && usePairedOutput();
        if (output_mapping) {
          SoutMappedOutputIterator mapped{dev_output, output_mapping};
          if (paired) {
            kernelOutputBoundManagementBatchPairedMapped<<<nblocks_om_batch, nthreads_, 0, s>>>(
                mapped, temp_output_applied_, output_size, m_batch,
                dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
                dev_any_exceeded_->getData(), noise, -io_->out_bound, io_->out_bound,
                io_->out_res, temp_out_scale_, io_->bm_test_negative_bound,
                io_->out_asymmetry, random_states);
          } else {
            kernelOutputBoundManagementBatch<float, SoutMappedOutputIterator, true>
                <<<nblocks_om_batch, nthreads_, 0, s>>>(
                    mapped, temp_output_applied_, output_size, m_batch, false,
                    dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
                    dev_any_exceeded_->getData(), noise, -io_->out_bound, io_->out_bound,
                    io_->out_res, false, temp_out_scale_, io_->bm_test_negative_bound,
                    io_->out_asymmetry, random_states, nullptr, true);
          }
          markOutputMappingScope(this);
        } else if (paired) {
          kernelOutputBoundManagementBatchPaired<<<nblocks_om_batch, nthreads_, 0, s>>>(
              dev_output, temp_output_applied_, output_size, m_batch,
              dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
              dev_any_exceeded_->getData(), noise, -io_->out_bound, io_->out_bound,
              io_->out_res, temp_out_scale_, io_->bm_test_negative_bound,
              io_->out_asymmetry, random_states);
        } else {
          kernelOutputBoundManagementBatch<T, OutputIteratorT, true>
              <<<nblocks_om_batch, nthreads_, 0, s>>>(
                  dev_output, temp_output_applied_, output_size, m_batch, out_trans,
                  dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
                  dev_any_exceeded_->getData(), noise, -io_->out_bound, io_->out_bound,
                  io_->out_res, io_->out_sto_round, temp_out_scale_, io_->bm_test_negative_bound,
                  io_->out_asymmetry, random_states, nullptr, true);
        }
        launched = true;
      }
    }
    if (!launched) {
      kernelOutputBoundManagementBatch<<<nblocks_om_batch, nthreads_, 0, s>>>(
          dev_output, temp_output_applied_, output_size, m_batch, out_trans,
          dev_scale_values_->getData(), dev_bound_exceeded_->getData(),
          dev_any_exceeded_->getData(), with_out_noise ? io_->out_noise : (T)0.0,
          -io_->out_bound, io_->out_bound, io_->out_res, io_->out_sto_round,
          temp_out_scale_, io_->bm_test_negative_bound, io_->out_asymmetry,
          random_states, nullptr, incremental_index);
    }
  }

  // Private opt-in speculation only. A caller collects the REAL overflow flag
  // and must discard the whole speculative read/RNG unless all flags are zero.
  // Default and every unsupported path retain the original synchronous poll.
  if constexpr (std::is_same<T, float>::value &&
                std::is_same<OutputIteratorT, float *>::value) {
    if (!out_trans && m_batch >= 2 && bound_management_round_ == 1 &&
        io_->bound_management == BoundManagementType::Iterative) {
      using DeferredPoll = int (*)(void *, const int *, int, cudaStream_t);
      static auto defer = reinterpret_cast<DeferredPoll>(
          dlsym(RTLD_DEFAULT, "sout_defer_legacy_bm"));
      const int status = defer ? defer(context_, dev_any_exceeded_->getData(), m_batch, s) : 0;
      if (status < 0) {
        RPU_FATAL("Deferred BM flag collection failed");
      }
      if (status > 0) {
        return true;
      }
    }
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
    OutputIteratorT dev_output, const bool out_trans, const bool with_out_noise) {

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
    return applyToOutputWithBoundManagement(dev_output, out_trans, with_out_noise);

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

  if (per_vector_bm_ && dev_bm_gain_ && io_ &&
      !io_->isPerfect() && io_->bound_management != BoundManagementType::None) {
    // Diagnostics only: these fields do not resume an in-flight read.
    RPU::insert(state, "bm_rounds", bound_management_round_);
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

// init necessary templates..
#define OARG(NUM_T) , const bool, const bool
#define IARG(NUM_T)                                                                                \
  , const IOMetaParameter<NUM_T> &, const int, const int, const bool, const NUM_T, const bool

template class InputOutputManager<float>;
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(float, void, InputOutputManager<float>::initWithInput, IARG(float));
RPU_GEN_OITER_TEMPLATES(float, bool, InputOutputManager<float>::applyToOutput, OARG(float));

#ifdef RPU_USE_DOUBLE
template class InputOutputManager<double>;
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::applyToInput, );
RPU_GEN_IITER_TEMPLATES(double, void, InputOutputManager<double>::initWithInput, IARG(double));
RPU_GEN_OITER_TEMPLATES(double, bool, InputOutputManager<double>::applyToOutput, OARG(double));
#endif
#ifdef RPU_USE_FP16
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
