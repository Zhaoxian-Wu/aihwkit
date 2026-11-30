/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "bound_management_row_reuse.h"
#include "bound_management_row_reuse_policy.h"
#include "io_manager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace RPU {
namespace detail {
namespace {

constexpr int threads = 256;
constexpr int lanes = 32;
constexpr int max_changed_rows = 4096;
constexpr int max_features = 256;
constexpr size_t min_gemm_products = size_t{1} << 35;
constexpr size_t max_compact_elements = (32 * 1024 * 1024) / sizeof(float);
constexpr int changed_count = 0;
constexpr int invalid_data = 1;
constexpr int result_size = 2;

const BoundManagementRowReuseCalibration *calibration = nullptr;
size_t calibration_size = 0;

int calibratedRowLimit(
    const std::array<int, 3> &shape, const InputOutputManager<float> &iom, int fallback) {
  for (size_t i = 0; i < calibration_size; ++i) {
    const auto &candidate = calibration[i];
    if (candidate.shape != shape) {
      continue;
    }
    const auto &context = *iom.getContext();
    // The runtime and cuBLAS library are fixed for the lifetime of this process.
    thread_local int last_device = -1;
    thread_local BoundManagementRowReuseDevice device{};
    if (last_device != context.getGPUId()) {
      device = getBoundManagementRowReuseDevice(context);
      last_device = context.getGPUId();
    }
    if (candidate.device.uuid == device.uuid &&
        candidate.device.driver_version == device.driver_version &&
        candidate.device.cublas_version == device.cublas_version) {
      return candidate.row_limit;
    }
  }
  return fallback;
}

__device__ bool isOnExactGrid(float value) {
  // With at most 256 features and both operands in [-1, 1] on a 1/256 grid,
  // every product is an integer multiple of 2^-16. The absolute sum of the
  // integer products is at most 2^24, so any FP32 accumulation order is exact.
  const float scaled = fabsf(value) * 256.0f;
  return (__float_as_uint(value) & 0x7fffffffu) == 0 ||
         (scaled >= 1.0f && scaled <= 256.0f && scaled == truncf(scaled));
}

__global__ void checkWeightsAndCaptureInput(
    const float *weights,
    size_t weight_size,
    const float *input,
    size_t input_size,
    float *snapshot,
    int *invalid) {
  bool invalid_value = false;
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = gridDim.x * blockDim.x;
  for (size_t index = tid; index < weight_size; index += stride) {
    if (!isOnExactGrid(weights[index])) {
      invalid_value = true;
      break;
    }
  }
  for (size_t index = tid; index < input_size; index += stride) {
    const float value = input[index];
    snapshot[index] = value;
    invalid_value |= !isOnExactGrid(value);
  }
  if (__syncthreads_or(invalid_value) && threadIdx.x == 0) {
    atomicExch(invalid, 1);
  }
}

__global__ void findChangedRows(
    float *snapshot,
    const float *input,
    const int *candidates,
    int batch,
    int features,
    int *rows,
    int *result) {
  constexpr int rows_per_block = threads / lanes;
  __shared__ int changed[rows_per_block], offsets[rows_per_block], start;
  const int lane = threadIdx.x % lanes;
  const int warp = threadIdx.x / lanes;
  const int row = blockIdx.x * rows_per_block + warp;
  bool different = false;
  bool invalid_value = false;
  if (row < batch && candidates[row]) {
    for (int feature = lane; feature < features; feature += lanes) {
      const size_t index = static_cast<size_t>(row) * features + feature;
      const float previous = snapshot[index];
      const float current = input[index];
      different |= __float_as_uint(previous) != __float_as_uint(current);
      invalid_value |= !isOnExactGrid(current);
      snapshot[index] = current;
    }
  }
  const bool row_changed = __any_sync(0xffffffff, different);
  if (lane == 0) {
    changed[warp] = row_changed;
  }
  const bool block_invalid = __syncthreads_or(invalid_value);
  if (threadIdx.x == 0) {
    if (block_invalid) {
      atomicExch(result + invalid_data, 1);
    }
    int total = 0;
#pragma unroll
    for (int i = 0; i < rows_per_block; ++i) {
      offsets[i] = total;
      total += changed[i];
    }
    start = total ? atomicAdd(result + changed_count, total) : 0;
  }
  __syncthreads();
  if (lane == 0 && row_changed) {
    rows[start + offsets[warp]] = row;
  }
}

bool overlaps(const float *first, size_t first_size, const float *second, size_t second_size) {
  const auto first_address = reinterpret_cast<std::uintptr_t>(first);
  const auto second_address = reinterpret_cast<std::uintptr_t>(second);
  return first_address <= second_address
             ? (second_address - first_address) / sizeof(float) < first_size
             : (first_address - second_address) / sizeof(float) < second_size;
}

__global__ void gatherRows(
    const float *input, const int *rows, float *compact, int features, int elements) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
       i += gridDim.x * blockDim.x) {
    const size_t row = rows[i / features];
    compact[i] = input[row * features + i % features];
  }
}

__global__ void scatterRows(
    const float *compact, const int *rows, float *output, int width, int elements, int *invalid) {
  bool has_zero = false;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
       i += gridDim.x * blockDim.x) {
    const size_t row = rows[i / width];
    const float value = compact[i];
    output[row * width + i % width] = value;
    has_zero |= value == 0.0f;
  }
  // Let the full GEMM produce exact zeros so the sign bit follows its epilogue.
  if (__syncthreads_or(has_zero) && threadIdx.x == 0) {
    atomicExch(invalid, 1);
  }
}

} // namespace

BoundManagementRowReuseDevice getBoundManagementRowReuseDevice(const CudaContext &context) {
  BoundManagementRowReuseDevice device{};
  cudaDeviceProp properties;
  CUDA_CALL(cudaGetDeviceProperties(&properties, context.getGPUId()));
  static_assert(sizeof(properties.uuid.bytes) == sizeof(device.uuid));
  std::memcpy(device.uuid.data(), properties.uuid.bytes, device.uuid.size());
  CUDA_CALL(cudaDriverGetVersion(&device.driver_version));
  CUBLAS_CALL(cublasGetVersion(context.getBlasHandle(), &device.cublas_version));
  return device;
}

int getBoundManagementRowReuseMaxRows(const std::array<int, 3> &shape) {
  const auto [batch, features, width] = shape;
  const auto row_elements = static_cast<size_t>(width) + features;
  const int workspace_limit = static_cast<int>(max_compact_elements / row_elements);
  return std::min({batch / 8, max_changed_rows, workspace_limit});
}

int getPortableBoundManagementRowReuseLimit(const std::array<int, 3> &shape) {
  const auto [batch, features, width] = shape;
  const auto outputs = static_cast<size_t>(batch) * width;
  return outputs >= (min_gemm_products + features - 1) / features
             ? getBoundManagementRowReuseMaxRows(shape)
             : -1;
}

void setBoundManagementRowReuseCalibration(
    const BoundManagementRowReuseCalibration *entries, size_t size) {
  calibration = entries;
  calibration_size = size;
}

BoundManagementRowReuse::BoundManagementRowReuse(CudaContextPtr context)
    : context_(context), snapshot_(context), retry_candidates_(context), changed_rows_(context),
      result_(context, result_size) {
  CUDA_CALL(cudaMallocHost(reinterpret_cast<void **>(&host_result_), result_size * sizeof(int)));
}

BoundManagementRowReuse::~BoundManagementRowReuse() { cudaFreeHost(host_result_); }

int BoundManagementRowReuse::getRowLimit(
    const InputOutputManager<float> &iom, bool out_trans, const float *input, const float *output) {
  const auto &io = iom.getIO();
  const int features = iom.getInSize();
  if (iom.getMBatch() < 128 || features > max_features || iom.getOutSize() < 4096 ||
      iom.getInTrans() || out_trans || io.isPerfect() || io.mv_type != AnalogMVType::OnePass ||
      io.bound_management != BoundManagementType::Iterative || io.bm_per_vector ||
      io.inp_bound != 1.0f || io.inp_res <= 0.0f || io.inp_sto_round || io.inp_noise != 0.0f ||
      io.ir_drop != 0.0f || io.hasVoltageOffsets() || io.hasNLCalibration() ||
      io.out_noise_std != 0.0f ||
      io.w_noise_type != OutputWeightNoiseType::None || io.w_noise != 0.0f) {
    return -1;
  }

  // A DAC step off the grid would send most retries straight to the fallback.
  const float step = io.inp_res * 256.0f;
  if (!(step >= 1.0f && step <= 512.0f && step == std::trunc(step))) {
    return -1;
  }

  const std::array<int, 3> shape{iom.getMBatch(), features, iom.getOutSize()};
  const int fallback = getPortableBoundManagementRowReuseLimit(shape);
  const int row_limit = calibratedRowLimit(shape, iom, fallback);
  if (row_limit < 0) {
    return -1;
  }
  // Skipping the DAC comparison for an unscaled row requires stable source and cache buffers.
  const size_t input_size = static_cast<size_t>(shape[0]) * shape[1];
  const size_t output_size = static_cast<size_t>(shape[0]) * shape[2];
  if (overlaps(input, input_size, output, output_size) ||
      overlaps(input, input_size, iom.getInBuffer(), input_size) ||
      overlaps(input, input_size, iom.getOutBuffer(), output_size) ||
      overlaps(output, output_size, iom.getInBuffer(), input_size) ||
      overlaps(output, output_size, iom.getOutBuffer(), output_size)) {
    return -1;
  }
  const auto context = iom.getContext();
  const auto stream = context->getStream();
  cudaStreamCaptureStatus capture;
  CUDA_CALL(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) {
    return -1;
  }
  const auto handle = context->getBlasHandle();
  cublasMath_t math;
  CUBLAS_CALL(cublasGetMathMode(handle, &math));
  return math == CUBLAS_DEFAULT_MATH ? row_limit : -1;
}

void BoundManagementRowReuse::begin(
    const float *weights, const float *input, int batch, int features, int out_size,
    int row_limit) {
  batch_ = batch;
  features_ = features;
  out_size_ = out_size;
  row_limit_ = row_limit;
  disabled_ = false;
  const size_t size = static_cast<size_t>(batch) * features;
  if (snapshot_.getSize() < size) {
    CudaArray<float> snapshot(context_, size);
    swap(snapshot_, snapshot);
  }
  if (changed_rows_.getSize() < static_cast<size_t>(batch)) {
    CudaArray<int> retry_candidates(context_, batch);
    CudaArray<int> changed_rows(context_, batch);
    swap(retry_candidates_, retry_candidates);
    swap(changed_rows_, changed_rows);
  }
  const auto stream = context_->getStream();
  auto *invalid = result_.getData() + invalid_data;
  CUDA_CALL(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
  const size_t weight_size = static_cast<size_t>(out_size) * features;
  const int blocks = context_->getNStrideBlocks(std::max(weight_size, size), threads);
  checkWeightsAndCaptureInput<<<blocks, threads, 0, stream>>>(
      weights, weight_size, input, size, snapshot_.getData(), invalid);
  CUDA_CALL(cudaGetLastError());
}

bool BoundManagementRowReuse::tryCompute(const float *weights, const float *input, float *output) {
  if (disabled_) {
    return false;
  }

  const auto stream = context_->getStream();
  auto *result = result_.getData();
  CUDA_CALL(cudaMemsetAsync(result + changed_count, 0, sizeof(int), stream));
  const int blocks = context_->getNBlocks(batch_, threads / lanes);
  findChangedRows<<<blocks, threads, 0, stream>>>(
      snapshot_.getData(), input, retry_candidates_.getDataConst(), batch_, features_,
      changed_rows_.getData(), result);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaMemcpyAsync(
      host_result_, result, result_size * sizeof(int), cudaMemcpyDeviceToHost, stream));
  context_->synchronizeStream();

  disabled_ = host_result_[invalid_data] != 0;
  const int selected = host_result_[changed_count];
  const auto elements = static_cast<size_t>(selected) * (static_cast<size_t>(out_size_) + features_);
  // Stop scanning this read if every row changed or the compact workspace is too large.
  disabled_ |= selected == batch_ || elements > max_compact_elements;
  if (disabled_ || selected > row_limit_) {
    return false;
  }
  if (selected == 0) {
    return true;
  }

  const int input_elements = selected * features_;
  const int output_elements = selected * out_size_;
  const size_t snapshot_size = static_cast<size_t>(batch_) * features_;
  const size_t workspace_size = snapshot_size + elements;
  if (snapshot_.getSize() < workspace_size) {
    // Keep the bounded compact workspace next to the snapshot so a retry
    // never needs to acquire and release a shared I/O buffer for the GEMM.
    CudaArray<float> workspace(context_, workspace_size);
    CUDA_CALL(cudaMemcpyAsync(
        workspace.getData(), snapshot_.getDataConst(), snapshot_size * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    swap(snapshot_, workspace);
  }
  auto *compact_input = snapshot_.getData() + snapshot_size;
  auto *compact_output = compact_input + input_elements;
  const auto *rows = changed_rows_.getDataConst();
  gatherRows<<<context_->getNStrideBlocks(input_elements, threads), threads, 0, stream>>>(
      input, rows, compact_input, features_, input_elements);
  CUDA_CALL(cudaGetLastError());
  RPU::math::gemm<float>(
      context_, false, false, out_size_, selected, features_, 1.0f, weights, out_size_, compact_input,
      features_, 0.0f, compact_output, out_size_);
  scatterRows<<<context_->getNStrideBlocks(output_elements, threads), threads, 0, stream>>>(
      compact_output, rows, output, out_size_, output_elements, result + invalid_data);
  CUDA_CALL(cudaGetLastError());
  CUDA_CALL(cudaMemcpyAsync(
      host_result_ + invalid_data, result + invalid_data, sizeof(int), cudaMemcpyDeviceToHost,
      stream));
  context_->synchronizeStream();
  disabled_ = host_result_[invalid_data] != 0;
  return !disabled_;
}

} // namespace detail
} // namespace RPU
