/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#ifdef RPU_USE_CUDA
#define __RPU_CUDA_HALF_DEFINED
#include "cuda.h"
#include "cuda_util.h"
#include "rpu_base.h"

#include "rpucuda.h"
#include "rpucuda_pulsed.h"
#include "tile_read_input.h"
#include "tile_read_product.h"
#include "tile_read_reduction.h"
#include "wide_io.h"
#include "one_hot_product.h"
#include "checkpoint_bm_diagnostics.h"
#include <array>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_set>

#define CHECK_CUDA(x)                                                                              \
  TORCH_CHECK(                                                                                     \
      x.device().type() == torch::kCUDA, #x " must be a CUDA tensor. got ", x.device().type(),     \
      " versus ", torch::kCUDA)
#define CHECK_CUDA_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_CUDA_DTYPE(x)                                                                        \
  TORCH_CHECK(x.dtype() == DEFAULT_DTYPE, #x " must be of the right data type.")
#define CHECK_TORCH_CUDA_INPUT(x)                                                                  \
  CHECK_CUDA(x);                                                                                   \
  CHECK_CUDA_CONTIGUOUS(x);                                                                        \
  CHECK_CUDA_DTYPE(x)

#define NAME(S) (S + type_name_add).c_str()

namespace {

void accumulateReadOutputs(
    torch::Tensor output, const std::vector<torch::Tensor> &partials,
    const std::vector<int64_t> &offsets, const std::vector<bool> &overwrite,
    const std::vector<torch::Tensor> &mapping, const std::vector<torch::Tensor> &row_scales,
    const std::vector<torch::Tensor> &active) {
  const size_t count = partials.size();
  TORCH_CHECK(
      count && count <= RPU::tile_read_reduction_limit && count == offsets.size() &&
          count == overwrite.size() && (mapping.empty() || count == mapping.size()) &&
          row_scales.size() == active.size() && (active.empty() || count == active.size()),
      "Expected 1 to ", RPU::tile_read_reduction_limit, " read terms");
  TORCH_CHECK(
      output.is_cuda() && output.scalar_type() == torch::kFloat32 && output.is_contiguous() &&
          output.dim() == 2 && output.numel() > 0, "Expected a contiguous FP32 CUDA destination");
  const c10::cuda::CUDAGuard guard(output.device());
  const auto stream = at::cuda::getCurrentCUDAStream(output.device().index());
  RPU::TileReadReduction reduction{};
  reduction.rows = output.size(0);
  reduction.output_width = output.size(1);
  std::map<int64_t, std::vector<size_t>> by_band;
  for (size_t i = 0; i < count; ++i) {
    const auto &p = partials[i];
    TORCH_CHECK(
        p.device() == output.device() && p.scalar_type() == torch::kFloat32 &&
            p.is_contiguous() && p.dim() == 2 && p.size(0) == reduction.rows && p.size(1) > 0,
        "Expected contiguous FP32 CUDA partials with the same row count");
    TORCH_CHECK(
        offsets[i] >= 0 && offsets[i] <= reduction.output_width - p.size(1),
        "Partial exceeds destination width");
    TORCH_CHECK(!output.is_alias_of(p), "Partial aliases the reduction destination");
    by_band[offsets[i]].push_back(i);
  }

  int band_count = 0;
  int term_count = 0;
  int64_t previous_end = 0;
  for (const auto &[offset, members] : by_band) {
    const size_t first = members.front();
    const int64_t width = partials[first].size(1);
    TORCH_CHECK(offset >= previous_end, "Destination bands overlap");
    previous_end = offset + width;
    reduction.bands[band_count++] = {
        offset, width, term_count, static_cast<int>(members.size()), overwrite[first]};
    for (size_t i : members) {
      TORCH_CHECK(
          partials[i].size(1) == width && (i == first || !overwrite[i]),
          "All terms in a band must use the same width and only the first can overwrite");
      RPU::TileReadTerm term{partials[i].data_ptr<float>(), nullptr, nullptr, nullptr, 0};
      if (!mapping.empty()) {
        const auto &scale = mapping[i];
        TORCH_CHECK(
            scale.device() == output.device() && scale.scalar_type() == torch::kFloat32 &&
                scale.is_contiguous() && (scale.numel() == 1 || scale.numel() == width),
            "Expected a scalar or per-column FP32 CUDA mapping");
        TORCH_CHECK(!output.is_alias_of(scale), "Mapping aliases the reduction destination");
        term.scale = scale.data_ptr<float>();
        term.scale_stride = scale.numel() == 1 ? 0 : 1;
      }
      if (!row_scales.empty()) {
        const auto &scale = row_scales[i];
        const auto &mask = active[i];
        TORCH_CHECK(
            scale.device() == output.device() && mask.device() == output.device() &&
                scale.scalar_type() == torch::kFloat32 && mask.scalar_type() == torch::kBool &&
                scale.is_contiguous() && mask.is_contiguous() &&
                scale.numel() == reduction.rows && mask.numel() == reduction.rows &&
                !output.is_alias_of(scale) && !output.is_alias_of(mask),
            "Expected a contiguous FP32 CUDA scale and bool mask per row");
        term.row_scale = scale.data_ptr<float>();
        term.active = mask.data_ptr<bool>();
      }
      reduction.terms[term_count++] = term;
    }
  }
  RPU::reduceTileReads(output.data_ptr<float>(), reduction, band_count, stream);
}

bool knownGroupedProductPlatform(int device) {
  // The accumulation order below is calibrated against this SM/cuBLAS
  // combination. A different library or device uses its native GEMM.
  static const bool known_library = [] {
    int major = 0, minor = 0, patch = 0;
    return cublasGetProperty(MAJOR_VERSION, &major) == CUBLAS_STATUS_SUCCESS &&
           cublasGetProperty(MINOR_VERSION, &minor) == CUBLAS_STATUS_SUCCESS &&
           cublasGetProperty(PATCH_LEVEL, &patch) == CUBLAS_STATUS_SUCCESS &&
           major == 12 && minor == 9 && patch == 2;
  }();
  const auto *properties = at::cuda::getDeviceProperties(device);
  return known_library && properties->major == 12 && properties->minor == 0;
}

struct PackedTileInputs {
  std::vector<torch::Tensor> inputs;
  torch::Tensor scales;
  std::vector<int64_t> scale_offsets;
};

PackedTileInputs prepareMappedTileInputs(
    const std::vector<torch::Tensor> &inputs, const std::vector<torch::Tensor> &mapping,
    const std::vector<int> &batches, bool compute_abs_max, cudaStream_t stream) {
  const size_t count = inputs.size();
  RPU::TileReadInputGroup group{};
  int max_batch = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &input = inputs[i];
    const auto &scale = mapping[i];
    const int width = static_cast<int>(input.size(1));
    TORCH_CHECK(
        input.numel() <= std::numeric_limits<int64_t>::max() - group.elements,
        "Packed CUDA read input exceeds supported size");
    group.tiles[i] = {
        input.data_ptr<float>(), scale.data_ptr<float>(), input.stride(0), input.stride(1),
        group.elements, group.rows, batches[i], width, scale.numel() == 1 ? 0 : 1};
    group.elements += input.numel();
    group.rows += batches[i];
    max_batch = std::max(max_batch, batches[i]);
  }
  const auto options = inputs.front().options();
  auto packed = torch::empty({group.elements}, options);
  PackedTileInputs result;
  result.inputs.reserve(count);
  result.scale_offsets.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    result.inputs.emplace_back(
        packed.narrow(0, group.tiles[i].element_offset, inputs[i].numel()).view(inputs[i].sizes()));
    result.scale_offsets.push_back(group.tiles[i].row_offset);
  }
  compute_abs_max = compute_abs_max && group.rows <= std::numeric_limits<int>::max();
  torch::Tensor offsets;
  uint64_t *segment_offsets = nullptr;
  if (compute_abs_max) {
    result.scales = torch::empty({group.rows}, options);
    offsets = torch::empty({group.rows + 1}, options.dtype(torch::kInt64));
    segment_offsets = reinterpret_cast<uint64_t *>(offsets.data_ptr<int64_t>());
  }
  RPU::packTileReadInputs(
      group, static_cast<int>(count), max_batch, packed.data_ptr<float>(), segment_offsets, stream);
  if (compute_abs_max) {
    const int segments = static_cast<int>(group.rows);
    size_t workspace_bytes = 0;
    RPU::reducePackedReadAbsMax(
        packed.data_ptr<float>(), segment_offsets, result.scales.data_ptr<float>(), segments,
        nullptr, workspace_bytes, stream);
    auto workspace = torch::empty(
        {static_cast<int64_t>(workspace_bytes)}, options.dtype(torch::kUInt8));
    RPU::reducePackedReadAbsMax(
        packed.data_ptr<float>(), segment_offsets, result.scales.data_ptr<float>(), segments,
        workspace.data_ptr(), workspace_bytes, stream);
  }
  return result;
}

template <typename T, typename T_RPU>
std::vector<torch::Tensor> readTiles(
    const std::vector<RPU::RPUCudaPulsed<T_RPU> *> &tiles,
    const std::vector<torch::Tensor> &raw_inputs,
    bool backward,
    bool is_test,
    bool share_inputs,
    bool batch_finish,
    bool batch_prepare,
    const std::vector<torch::Tensor> &mapping,
    bool batch_mapped_abs_max,
    bool batch_adc,
    bool batch_gemm,
    bool fuse_gemm_adc,
    bool wide_io,
    const std::vector<torch::Tensor> &one_hot_ids,
    bool sparse_backward_retry,
    int fused_chunks = 1) {
  const size_t count = tiles.size();
  TORCH_CHECK(count > 0 && count == raw_inputs.size(), "Expected one input per CUDA tile");
  constexpr size_t max_read_group = 128;
  constexpr size_t descriptor_limit = RPU::per_vector_read_group_limit;
  const bool mapped = !mapping.empty();
  if (mapped) {
    TORCH_CHECK(
        backward && (std::is_same_v<T_RPU, float>) && count == mapping.size() &&
            count <= max_read_group,
        "Packed input mapping requires 1 to 128 FP32 backward reads");
  }
  const bool compute_abs_max = mapped && batch_mapped_abs_max && count > 1;
  bool compatible_abs_max = compute_abs_max;
  auto inputs = raw_inputs;
  TORCH_CHECK(inputs.front().is_cuda(), "Expected CUDA inputs");
  const auto device = inputs.front().device();
  const c10::cuda::CUDAGuard device_guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
  cudaStreamCaptureStatus capture;
  CUDA_CALL(cudaStreamIsCapturing(stream, &capture));
  TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "read_many checks BM completion on the host");

  std::unordered_set<RPU::RPUCudaPulsed<T_RPU> *> seen;
  std::vector<int> batches;
  std::vector<torch::Tensor> outputs;
  int64_t max_input = 0, max_output = 0;
  int max_out_width = 0;
  int max_noise_batch = 0;
  int64_t max_noise_input = 0;
  const bool can_group = batch_adc && batch_finish && count > 1 &&
      count <= max_read_group && std::is_same_v<T_RPU, float>;
  bool grouped_product = batch_gemm && can_group && knownGroupedProductPlatform(device.index());
  bool sparse_backward = sparse_backward_retry && backward && can_group &&
      knownGroupedProductPlatform(device.index()) &&
      std::string(at::cuda::getDeviceProperties(device.index())->name) == "NVIDIA GeForce RTX 5090";
  bool fuse_product = fuse_gemm_adc && grouped_product;
  const bool has_coordinates = !one_hot_ids.empty();
  TORCH_CHECK(!has_coordinates || (backward && one_hot_ids.size() == count),
              "Expected one coordinate tensor per backward read");
  bool use_addressed = has_coordinates && wide_io && std::is_same_v<T_RPU, float>;
  constexpr int fused_width = RPU::fused_backward_read_width;
  const auto &first_input = inputs.front();
  const int64_t first_batch = first_input.dim() > 0 && first_input.size(-1) == fused_width
      ? first_input.numel() / fused_width : 0;
  const int64_t rows_per_chunk = first_batch / fused_chunks;
  const int fused_batch = rows_per_chunk == 1024 || rows_per_chunk == 2048 || rows_per_chunk == 8192
      ? static_cast<int>(rows_per_chunk) : 0;
  int fused_blocks = 0;
  bool fused_read64 = fuse_gemm_adc && wide_io && batch_prepare && can_group && !has_coordinates &&
      fused_batch > 0;
  if (fused_read64) {
    const auto *properties = at::cuda::getDeviceProperties(device.index());
    int sm_count = 0, threads_per_block = 0;
    CUDA_CALL(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.index()));
    CUDA_CALL(cudaDeviceGetAttribute(&threads_per_block, cudaDevAttrMaxThreadsPerBlock, device.index()));
    fused_blocks = std::min(
        fused_batch * fused_width / RPU::fused_backward_read_threads,
        sm_count * (threads_per_block / RPU::fused_backward_read_threads));
    const bool supported_geometry = (properties->major == 10 && properties->minor == 3) ||
        (fused_batch != 2048 && properties->major == 12 && properties->minor == 0);
    fused_read64 = supported_geometry &&
        fused_batch * fused_width <= RPU::fused_backward_read_max_passes *
            fused_blocks * RPU::fused_backward_read_threads;
  }
  if (fused_read64 && !backward) {
    // The forward kernel reproduces the admitted vendor's 64-term noise norm.
    static const bool known_norm_order = [] {
      int major = 0, minor = 0, patch = 0;
      return cublasGetProperty(MAJOR_VERSION, &major) == CUBLAS_STATUS_SUCCESS &&
             cublasGetProperty(MINOR_VERSION, &minor) == CUBLAS_STATUS_SUCCESS &&
             cublasGetProperty(PATCH_LEVEL, &patch) == CUBLAS_STATUS_SUCCESS &&
             major == 12 && minor == 8 && patch == 4;
    }();
    fused_read64 = known_norm_order;
  }
  batches.reserve(count);
  outputs.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    TORCH_CHECK(tiles[i] && seen.insert(tiles[i]).second, "Expected distinct CUDA tiles");
    auto &tile = *tiles[i];
    const auto &input = inputs[i];
    CHECK_CUDA(input);
    CHECK_CUDA_DTYPE(input);
    if (mapped) {
      TORCH_CHECK(input.dim() == 2, "Packed input mapping expects matrices");
    } else {
      CHECK_CUDA_CONTIGUOUS(input);
    }
    TORCH_CHECK(input.device() == device && tile.getGPUId() == device.index(), "Device mismatch");
    const int in_size = backward ? tile.getDSize() : tile.getXSize();
    const int out_size = backward ? tile.getXSize() : tile.getDSize();
    TORCH_CHECK(input.dim() > 0 && input.size(-1) == in_size, "Tile read input width mismatch");
    if (mapped) {
      const auto &scale = mapping[i];
      TORCH_CHECK(
          scale.device() == input.device() && scale.scalar_type() == torch::kFloat32 &&
              scale.is_contiguous() && (scale.numel() == 1 || scale.numel() == in_size),
          "Expected a contiguous scalar or per-column FP32 CUDA input mapping");
    }
    const auto batch = input.numel() / in_size;
    TORCH_CHECK(batch > 0 && batch <= std::numeric_limits<int>::max(), "Invalid tile read batch");
    TORCH_CHECK(tile.supportsBatchedRead(backward), "Unsupported I/O configuration for read_many");
    batches.push_back(static_cast<int>(batch));
    const auto &io = backward ? tile.getMetaPar().b_io : tile.getMetaPar().f_io;
    if (fused_read64) {
      const bool compatible_noise = backward
          ? io.inp_noise == (T_RPU)0 && !io.inp_sto_round &&
              io.w_noise_type == RPU::OutputWeightNoiseType::None
          : io.w_noise_type == RPU::OutputWeightNoiseType::AdditiveConstant && io.w_noise > (T_RPU)0;
      fused_read64 = in_size == fused_width && out_size == fused_width &&
          batch == fused_batch * fused_chunks &&
          io.bound_management == RPU::BoundManagementType::Iterative &&
          io.noise_management == RPU::NoiseManagementType::AbsMax && compatible_noise &&
          io.inp_asymmetry == (T_RPU)0 && io.ir_drop <= (T_RPU)0 && !io.hasVoltageOffsets() &&
          !io.hasNLCalibration() && io.out_noise_std <= (T_RPU)0 && io.out_bound > (T_RPU)0;
    }
    if (io.w_noise_type == RPU::OutputWeightNoiseType::AdditiveConstant &&
        !(io.w_noise <= (T_RPU)0)) {
      max_noise_batch = std::max(max_noise_batch, batches.back());
      if (batch > 1 || sizeof(T_RPU) < 4) {
        max_noise_input = std::max(max_noise_input, input.numel());
      }
    }
    grouped_product = grouped_product && batch == batches.front() &&
        tile.supportsGroupedTileProduct(backward, static_cast<int>(batch));
    if (fuse_product || sparse_backward) {
      const bool supported = !io.hasNLCalibration() && io.out_noise_std <= (T_RPU)0;
      fuse_product = fuse_product && grouped_product && supported;
      sparse_backward = sparse_backward && supported && batch == batches.front() &&
          tile.supportsGroupedTileProduct(true, static_cast<int>(batch)) &&
          io.bound_management == RPU::BoundManagementType::Iterative;
    }
    if (has_coordinates) {
      const auto &addresses = one_hot_ids[i];
      TORCH_CHECK(addresses.device() == device && addresses.scalar_type() == torch::kInt64 &&
                  addresses.is_contiguous() && addresses.dim() == 1 && addresses.numel() == batch,
                  "Expected a contiguous CUDA int64 coordinate per vector");
      use_addressed = use_addressed && out_size <= 128 && in_size <= 128 &&
          tile.canShareBatchedInputWith(tile, true) && !io.hasNLCalibration() &&
          io.out_noise_std <= (T_RPU)0;
    }
    if (compatible_abs_max) {
      compatible_abs_max = batch > 1 && io.noise_management == RPU::NoiseManagementType::AbsMax &&
                           io.nm_thres <= 0 &&
                           io.bound_management == RPU::BoundManagementType::Iterative;
    }
    max_input = std::max(max_input, input.numel());
    max_output = std::max(max_output, batch * out_size);
    max_out_width = std::max(max_out_width, out_size);
  }
  const bool fused_mapping = fused_read64 && compatible_abs_max;
  if (fused_chunks > 1 && !fused_mapping) {
    // The caller will keep the original row-chunk schedule for unsupported tiles.
    return {};
  }
  if (fused_read64) {
    auto packed = torch::empty(
        {static_cast<int64_t>(count), fused_batch * fused_chunks, fused_width},
        inputs.front().options());
    outputs = packed.unbind(0);
  }
  for (size_t i = 0; i < count; ++i) {
    if (fused_read64 && inputs[i].dim() == 2) {
      continue;
    }
    auto shape = inputs[i].sizes().vec();
    shape.back() = backward ? tiles[i]->getXSize() : tiles[i]->getDSize();
    if (fused_read64) {
      outputs[i] = outputs[i].view(shape);
    } else {
      outputs.emplace_back(torch::empty(shape, inputs[i].options()));
    }
  }

  // Stable lock order also permits independent host callers that share tiles.
  auto lock_order = tiles;
  std::sort(lock_order.begin(), lock_order.end(), std::less<RPU::RPUCudaPulsed<T_RPU> *>{});
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(count);
  for (auto *tile : lock_order) {
    locks.emplace_back(tile->mutex_);
  }

  std::vector<torch::Tensor> scale_storage;
  std::vector<const T_RPU *> per_tile_scale(count, nullptr);
  if (mapped && !fused_mapping) {
    for (size_t first = 0; first < count; first += RPU::tile_read_input_limit) {
      const size_t last = std::min(count, first + RPU::tile_read_input_limit);
      const std::vector<torch::Tensor> operands(inputs.begin() + first, inputs.begin() + last);
      const std::vector<torch::Tensor> scales(mapping.begin() + first, mapping.begin() + last);
      const std::vector<int> rows(batches.begin() + first, batches.begin() + last);
      auto packed = prepareMappedTileInputs(operands, scales, rows, compatible_abs_max, stream);
      const auto *scale = packed.scales.defined()
          ? reinterpret_cast<const T_RPU *>(packed.scales.data_ptr<float>()) : nullptr;
      for (size_t offset = 0; offset < last - first; ++offset) {
        inputs[first + offset] = std::move(packed.inputs[offset]);
        if (scale) {
          per_tile_scale[first + offset] = scale + packed.scale_offsets[offset];
        }
      }
      scale_storage.push_back(std::move(packed.scales));
    }
  }

  torch::Tensor flags_device, flags_host;
  int *pending = nullptr, *completed = nullptr;
  if (!fused_read64) {
    flags_device = torch::empty(
        {static_cast<int64_t>(count)}, inputs.front().options().dtype(torch::kInt32));
    flags_host = torch::empty(
        {static_cast<int64_t>(count)}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    pending = flags_device.data_ptr<int>();
    completed = flags_host.data_ptr<int>();
  }
  std::vector<size_t> active(count);
  std::iota(active.begin(), active.end(), 0);
  // Match storage and input geometry as well as the effective DAC/NM settings.
  std::vector<size_t> input_owner(count);
  std::vector<torch::Tensor> retained_dac(count);
  std::iota(input_owner.begin(), input_owner.end(), 0);
  auto scale_owner = input_owner;
  // Packed operands occupy disjoint intervals even when raw inputs alias.
  if (share_inputs && !mapped) {
    for (size_t i = 1; i < count; ++i) {
      const auto &io = backward ? tiles[i]->getMetaPar().b_io : tiles[i]->getMetaPar().f_io;
      const bool stateless_scale = io.noise_management == RPU::NoiseManagementType::AbsMax &&
          io.bound_management == RPU::BoundManagementType::Iterative;
      const bool share_dac = tiles[i]->canShareBatchedInputWith(*tiles[i], backward);
      if (!stateless_scale) {
        continue;
      }
      for (size_t j = 0; j < i; ++j) {
        if (inputs[i].data_ptr() != inputs[j].data_ptr() ||
            inputs[i].numel() != inputs[j].numel() || batches[i] != batches[j]) {
          continue;
        }
        const auto &peer = backward ? tiles[j]->getMetaPar().b_io : tiles[j]->getMetaPar().f_io;
        // The pre-noise AbsMax does not depend on the tile's quantization, RNG or DAC buffer.
        if (scale_owner[i] == i && peer.noise_management == RPU::NoiseManagementType::AbsMax &&
            peer.bound_management == RPU::BoundManagementType::Iterative &&
            io.nm_thres == peer.nm_thres) {
          scale_owner[i] = scale_owner[j];
          if (!share_dac) {
            break;
          }
        }
        if (share_dac && tiles[i]->canShareBatchedInputWith(*tiles[j], backward)) {
          const size_t owner = input_owner[j];
          input_owner[i] = owner;
          if (!retained_dac[owner].defined()) {
            retained_dac[owner] = torch::empty_like(inputs[owner]);
          }
          break;
        }
      }
    }
  }
  // All attempts enqueue in order on one stream. Only a first-pass DAC
  // that has a later consumer must survive another tile's read.
  // Limit the prototype to small physical outputs, where collecting a few
  // extra MVM products fits the intended workspace budget.
  const bool can_batch_adc = batch_adc && batch_finish &&
      count <= max_read_group && max_out_width <= 128;
  const bool wide_vendor = wide_io && can_batch_adc && batch_prepare && !grouped_product &&
      std::is_same_v<T_RPU, float>;
  const int adc_limit = wide_vendor ? RPU::wide_io_limit : RPU::per_vector_adc_group_limit;
  const int adc_slots = can_batch_adc ? std::min<int>(count, adc_limit) : 1;
  // Fused reads use neither DAC nor product scratch. The descriptor setup
  // still requires non-null external storage to skip the context buffers.
  auto input_scratch = fused_read64 ? outputs.front() : torch::empty(
      {grouped_product || wide_vendor ? adc_slots : 1, max_input}, inputs.front().options());
  auto output_scratch = fused_read64 ? outputs.front()
      : torch::empty({fuse_product ? 1 : adc_slots, max_output}, inputs.front().options());
  // Squaring and the norm reduction can reuse the same scratch on the read stream.
  // Wide ADC keeps each tile's variance live until the group has been converted.
  torch::Tensor squared_noise_input, noise_variance;
  if (!fused_read64 && max_noise_input) {
    squared_noise_input = torch::empty({max_noise_input}, inputs.front().options());
  }
  if (!fused_read64 && max_noise_batch) {
    noise_variance = torch::empty(
        {wide_vendor ? adc_slots : 1, max_noise_batch}, inputs.front().options());
  }
  auto *squared_input = squared_noise_input.defined()
      ? reinterpret_cast<T_RPU *>(squared_noise_input.template data_ptr<T>()) : nullptr;
  auto *variance = noise_variance.defined()
      ? reinterpret_cast<T_RPU *>(noise_variance.template data_ptr<T>()) : nullptr;
  const auto weight_noise_scratch = [&](int slot, bool fuse_adc) {
    return RPU::WeightNoiseScratch<T_RPU>{
        squared_input, variance ? variance + static_cast<int64_t>(slot) * max_noise_batch : nullptr,
        fuse_adc};
  };
  const auto dac_scratch = [&](size_t tile) {
    const auto &buffer = retained_dac[tile].defined() ? retained_dac[tile] : input_scratch;
    return reinterpret_cast<T_RPU *>(buffer.template data_ptr<T>());
  };
  auto *product_scratch = reinterpret_cast<T_RPU *>(output_scratch.template data_ptr<T>());
  std::vector<bool> stream_set(count, false);
  std::vector<bool> initialized(count, false);
  bool rounds_from_completion = false;
  auto release = [&] {
    for (size_t i = 0; i < count; ++i) {
      if (initialized[i]) {
        tiles[i]->endBatchedRead(backward, rounds_from_completion);
      }
      if (stream_set[i]) {
        tiles[i]->releaseExternalStream();
      }
    }
  };

  try {
    for (size_t i = 0; i < count; ++i) {
      auto &tile = *tiles[i];
      tile.finishUpdateCalculations();
      tile.setExternalStream(stream);
      stream_set[i] = true;
      initialized[i] = true;
      const size_t owner = scale_owner[i];
      const auto *scale = per_tile_scale[owner];
      if (!scale && owner != i) {
        scale = tiles[owner]->getBatchedReadAbsMax(backward);
      }
      tile.beginBatchedRead(
          reinterpret_cast<const T_RPU *>(inputs[i].template data_ptr<T>()),
          fused_read64 ? fused_batch : batches[i], backward,
          is_test, dac_scratch(i), product_scratch, scale, fused_mapping);
    }
    int attempts = 0;
    if constexpr (std::is_same_v<T_RPU, float>) {
      if (fused_read64) {
        torch::Tensor tile_rounds;
        if (!backward) {
          const auto options = inputs.front().options().dtype(torch::kInt32);
          tile_rounds = torch::zeros({static_cast<int64_t>(count), 1 + 2 * fused_blocks}, options);
        }
        for (size_t first = 0; first < count; first += RPU::wide_io_limit) {
          const size_t last = std::min(count, first + RPU::wide_io_limit);
          RPU::FusedRead64Group group{};
          group.chunks = fused_chunks;
          for (size_t i = first; i < last; ++i) {
            auto &tile = *tiles[i];
            auto &descriptor = group.tiles[i - first];
            const auto &io = backward ? tile.getMetaPar().b_io : tile.getMetaPar().f_io;
            auto *input = inputs[i].template data_ptr<T>();
            descriptor.input = input;
            if (fused_mapping) {
              descriptor.mapping = mapping[i].data_ptr<float>();
              descriptor.row_stride = inputs[i].stride(0);
              descriptor.column_stride = inputs[i].stride(1);
              descriptor.channelwise_mapping = mapping[i].numel() != 1;
            }
            descriptor.weights = tile.getBatchedReadWeights(backward, is_test);
            descriptor.preparation = tile.prepareBatchedReadAttempt(input, backward);
            RPU::PerVectorReadFinish<float> finish;
            if (!backward) {
              descriptor.tile_rounds = tile_rounds.data_ptr<int>() + i * (1 + 2 * fused_blocks);
            }
            tile.enqueueBatchedReadOutput(
                product_scratch, outputs[i].template data_ptr<T>(), backward, descriptor.tile_rounds,
                &finish, &descriptor.adc);
            descriptor.input_bound = io.inp_bound;
            descriptor.input_resolution = io.inp_res;
            descriptor.max_factor = finish.max_factor;
            descriptor.resolution_limit = finish.resolution_limit;
            descriptor.input_noise = io.inp_noise;
            descriptor.weight_noise_variance_scale = io.w_noise * io.w_noise;
            descriptor.input_stochastic_rounding = io.inp_sto_round;
          }
          if (backward) {
            RPU::applyFusedBackwardRead(group, last - first, stream);
          } else {
            RPU::applyFusedForwardRead(group, last - first, stream);
          }
        }
        // A diagnostic dump recovers the round count from the completion records.
        rounds_from_completion = true;
        active.clear();
      }
    }
    torch::Tensor sparse_input;
    while (!active.empty()) {
      const bool first_attempt = attempts == 0;
      const bool use_sparse = sparse_backward && attempts >= 2;
      const bool use_grouped = grouped_product || use_sparse;
      const bool use_fused = fuse_product || use_sparse;
      CUDA_CALL(cudaMemsetAsync(pending, 0, count * sizeof(int), stream));
      const bool group_fits = active.size() > 1 && active.size() <= max_read_group;
      const bool prepare = batch_prepare && group_fits;
      const bool defer = batch_finish && group_fits;
      int max_batch = 0;
      if (prepare || defer) {
        for (size_t i : active) {
          max_batch = std::max(max_batch, batches[i]);
        }
      }
      if (prepare) {
        for (size_t first = 0; first < active.size(); first += descriptor_limit) {
          RPU::PerVectorReadPreparationGroup<T_RPU> preparation{};
          const size_t last = std::min(active.size(), first + descriptor_limit);
          for (size_t offset = first; offset < last; ++offset) {
            const auto i = active[offset];
            preparation.tiles[offset - first] = tiles[i]->prepareBatchedReadAttempt(
                reinterpret_cast<const T_RPU *>(inputs[i].template data_ptr<T>()), backward);
          }
          RPU::preparePerVectorReadGroup(preparation, last - first, max_batch, stream);
        }
      }
      const size_t group_count = (active.size() + descriptor_limit - 1) / descriptor_limit;
      std::vector<RPU::PerVectorReadFinishGroup<T_RPU>> finish(defer ? group_count : 0);
      size_t deferred_count = 0;
      const auto next_finish = [&] {
        const auto index = deferred_count++;
        return &finish[index / descriptor_limit].tiles[index % descriptor_limit];
      };
      const bool defer_adc = adc_slots > 1 && active.size() > 1;
      RPU::PerVectorReadAdcGroup<T_RPU> adcs{};
      int adc_count = 0;
      int max_adc_blocks = 0;
      const auto flush_adc = [&] {
        RPU::applyPerVectorAdcGroup(adcs, adc_count, max_adc_blocks, stream);
        adc_count = 0;
        max_adc_blocks = 0;
      };
      if constexpr (std::is_same_v<T_RPU, float>) {
        if (use_grouped && defer_adc) {
          if (use_sparse && !grouped_product && !sparse_input.defined()) {
            sparse_input = torch::empty({adc_slots, max_input}, inputs.front().options());
          }
          const auto &group_input = use_sparse && !grouped_product ? sparse_input : input_scratch;
          for (size_t start = 0; start < active.size(); start += adc_slots) {
            const int chunk = static_cast<int>(std::min<size_t>(adc_slots, active.size() - start));
            RPU::TileReadProductGroup products{};
            RPU::PerVectorReadDacGroup<T_RPU> dacs{};
            int dac_count = 0;
            int max_dac_blocks = 0;
            for (int slot = 0; slot < chunk; ++slot) {
              const size_t i = active[start + slot];
              const size_t owner = input_owner[i];
              auto *dac = first_attempt && retained_dac[i].defined() ? dac_scratch(i)
                  : group_input.template data_ptr<T>() + slot * max_input;
              const auto *shared_dac = first_attempt && owner != i ? dac_scratch(owner) : nullptr;
              auto *deferred_dac = use_fused && prepare && !shared_dac
                  ? &dacs.tiles[dac_count] : nullptr;
              const auto *values = tiles[i]->stageBatchedReadDac(
                  inputs[i].template data_ptr<T>(), backward, prepare, dac, shared_dac,
                  deferred_dac);
              if (deferred_dac) {
                max_dac_blocks = std::max(max_dac_blocks, deferred_dac->blocks);
                ++dac_count;
              }
              products.tiles[slot] = {tiles[i]->getBatchedReadWeights(backward, is_test), values,
                                     use_fused ? nullptr : product_scratch + slot * max_output};
            }
            if (dac_count) {
              RPU::applyPerVectorDacGroup(dacs, dac_count, max_dac_blocks, stream);
            }
            if (!use_fused) {
              RPU::computeGroupedTileProducts(products, chunk, batches.front(), backward, stream);
            }
            for (int slot = 0; slot < chunk; ++slot) {
              const size_t i = active[start + slot];
              tiles[i]->enqueueBatchedReadOutput(
                  products.tiles[slot].output, outputs[i].template data_ptr<T>(), backward,
                  pending + i, next_finish(), &adcs.tiles[slot]);
              max_adc_blocks = std::max(max_adc_blocks, adcs.tiles[slot].blocks);
            }
            if (use_fused) {
              RPU::computeFusedTileProducts(
                  products, adcs, chunk, batches.front(), backward, stream, !first_attempt);
            } else {
              adc_count = chunk;
              flush_adc();
            }
          }
        }
      }
      const bool use_wide = wide_vendor && defer_adc && !use_sparse;
      if constexpr (std::is_same_v<T_RPU, float>) {
        if (use_wide) {
          for (size_t start = 0; start < active.size(); start += adc_slots) {
            int chunk = static_cast<int>(std::min<size_t>(adc_slots, active.size() - start));
            RPU::WideDacGroup dac_group{};
            RPU::WideAdcGroup adc_group{};
            std::array<T_RPU *, RPU::wide_io_limit> prepared_dac{};
            int dac_count = 0;
            int max_dac_blocks = 0;
            int max_adc_blocks = 0;
            for (int slot = 0; slot < chunk; ++slot) {
              const size_t i = active[start + slot];
              const size_t owner = input_owner[i];
              if (first_attempt && owner != i) {
                prepared_dac[slot] = dac_scratch(owner);
                continue;
              }
              auto *dac = first_attempt && retained_dac[i].defined()
                  ? dac_scratch(i) : input_scratch.template data_ptr<T>() + slot * max_input;
              auto &descriptor = dac_group.tiles[dac_count++];
              tiles[i]->stageBatchedReadDac(inputs[i].template data_ptr<T>(), backward, true,
                                           dac, nullptr, &descriptor);
              max_dac_blocks = std::max(max_dac_blocks, descriptor.blocks);
              prepared_dac[slot] = dac;
            }
            if (dac_count) {
              RPU::applyWideDac(dac_group, dac_count, max_dac_blocks, stream);
            }
            if (use_addressed) {
              RPU::OneHotProductGroup products{};
              int max_rows = 0;
              for (int slot = 0; slot < chunk; ++slot) {
                const size_t i = active[start + slot];
                products.tiles[slot] = {
                    tiles[i]->getBatchedReadWeights(true, is_test), prepared_dac[slot],
                    one_hot_ids[i].data_ptr<int64_t>(), product_scratch + slot * max_output,
                    batches[i], tiles[i]->getDSize(), tiles[i]->getXSize()};
                max_rows = std::max(max_rows, batches[i]);
              }
              RPU::computeOneHotProducts(products, chunk, max_rows, stream);
            }
            for (int slot = 0; slot < chunk; ++slot) {
              const size_t i = active[start + slot];
              auto &descriptor = adc_group.tiles[slot];
              auto *product = product_scratch + slot * max_output;
              if (use_addressed) {
                tiles[i]->enqueueBatchedReadOutput(product, outputs[i].template data_ptr<T>(),
                    backward, pending + i, next_finish(), &descriptor);
              } else {
                tiles[i]->enqueueBatchedReadAttempt(
                    inputs[i].template data_ptr<T>(), outputs[i].template data_ptr<T>(), backward,
                    is_test, pending + i, prepared_dac[slot], next_finish(), true,
                    product, &descriptor, weight_noise_scratch(slot, true));
              }
              max_adc_blocks = std::max(max_adc_blocks, descriptor.blocks);
            }
            RPU::applyWideAdc(adc_group, chunk, max_adc_blocks, stream);
          }
        }
      }
      if ((!use_grouped && !use_wide) || !defer_adc) {
        for (size_t i : active) {
          tiles[i]->enqueueBatchedReadAttempt(
              reinterpret_cast<const T_RPU *>(inputs[i].template data_ptr<T>()),
              reinterpret_cast<T_RPU *>(outputs[i].template data_ptr<T>()), backward, is_test,
              pending + i,
              first_attempt && input_owner[i] != i ? dac_scratch(input_owner[i]) : nullptr,
              defer ? next_finish() : nullptr, prepare,
              defer_adc ? product_scratch + max_output * adc_count : nullptr,
              defer_adc ? &adcs.tiles[adc_count] : nullptr, weight_noise_scratch(0, false));
          if (defer_adc) {
            max_adc_blocks = std::max(max_adc_blocks, adcs.tiles[adc_count++].blocks);
            if (adc_count == adc_slots) {
              flush_adc();
            }
          }
        }
      }
      if (adc_count) {
        flush_adc();
      }
      if (defer) {
        for (size_t first = 0; first < deferred_count; first += descriptor_limit) {
          const auto local_count = std::min(descriptor_limit, deferred_count - first);
          RPU::finishPerVectorReadGroup(
              finish[first / descriptor_limit], local_count, max_batch, stream);
        }
      }
      ++attempts;
      CUDA_CALL(
          cudaMemcpyAsync(completed, pending, count * sizeof(int), cudaMemcpyDeviceToHost, stream));
      CUDA_CALL(cudaStreamSynchronize(stream));
      active.erase(
          std::remove_if(active.begin(), active.end(), [&](size_t i) { return completed[i] == 0; }),
          active.end());
    }
  } catch (...) {
    // If a flag transfer was enqueued, keep its pinned destination alive until it finishes.
    cudaStreamSynchronize(stream);
    release();
    throw;
  }
  release();
  return outputs;
}

template <typename T, typename T_RPU>
void readTilesInto(
    const std::vector<RPU::RPUCudaPulsed<T_RPU> *> &tiles,
    const std::vector<torch::Tensor> &inputs, torch::Tensor output,
    const std::vector<int64_t> &offsets, const std::vector<bool> &overwrite,
    const std::vector<torch::Tensor> &mapping, const std::vector<torch::Tensor> &row_scales,
    const std::vector<torch::Tensor> &active, int row_chunk, bool backward, bool is_test,
    bool fuse_gemm_adc) {
  const auto count = tiles.size();
  TORCH_CHECK(
      (std::is_same_v<T_RPU, float>) && count > 0 && count <= RPU::tile_read_reduction_limit &&
          count == inputs.size() && count == offsets.size() && count == overwrite.size() &&
          (mapping.empty() || count == mapping.size()) && row_scales.size() == active.size() &&
          (active.empty() || count == active.size()) && row_chunk > 0,
      "Expected 1 to ", RPU::tile_read_reduction_limit, " FP32 CUDA read terms and a positive row chunk");
  TORCH_CHECK(
      output.dim() == 2 && output.is_contiguous() && output.is_cuda() &&
          output.scalar_type() == torch::kFloat32 && output.numel() > 0,
      "Expected a contiguous FP32 CUDA destination");
  const int64_t rows = output.size(0);
  std::vector<torch::Tensor> scales, masks;
  scales.reserve(row_scales.size());
  masks.reserve(active.size());
  for (size_t index = 0; index < count; ++index) {
    const auto &input = inputs[index];
    TORCH_CHECK(
        input.dim() == 2 && input.size(0) == rows && input.device() == output.device() &&
            input.scalar_type() == torch::kFloat32 && !input.is_alias_of(output),
        "Expected a separate FP32 CUDA input matrix for each tile");
    if (!mapping.empty()) {
      TORCH_CHECK(!mapping[index].is_alias_of(output), "Mapping aliases the read destination");
    }
    if (!active.empty()) {
      TORCH_CHECK(
          row_scales[index].numel() == rows && active[index].numel() == rows &&
              row_scales[index].is_contiguous() && active[index].is_contiguous() &&
              !row_scales[index].is_alias_of(output) && !active[index].is_alias_of(output),
          "Expected a separate contiguous scale and mask per row and tile");
      scales.push_back(row_scales[index].view({rows}));
      masks.push_back(active[index].view({rows}));
    }
  }

  const std::vector<torch::Tensor> no_mapping;
  if (backward && fuse_gemm_adc && !mapping.empty() &&
      (row_chunk == 1024 || row_chunk == 8192) && rows > row_chunk && rows % row_chunk == 0 &&
      rows <= std::numeric_limits<int>::max()) {
    const auto partials = readTiles<T, T_RPU>(
        tiles, inputs, true, is_test, true, true, true, mapping, true, true, false, true, true, {},
        false, static_cast<int>(rows / row_chunk));
    if (!partials.empty()) {
      accumulateReadOutputs(output, partials, offsets, overwrite, no_mapping, scales, masks);
      return;
    }
  }
  std::vector<torch::Tensor> input_chunk(count), scale_chunk(scales.size()), mask_chunk(masks.size());
  for (int64_t start = 0; start < rows; start += row_chunk) {
    const int64_t span = std::min<int64_t>(row_chunk, rows - start);
    for (size_t index = 0; index < count; ++index) {
      input_chunk[index] = inputs[index].narrow(0, start, span);
    }
    for (size_t index = 0; index < scales.size(); ++index) {
      scale_chunk[index] = scales[index].narrow(0, start, span);
      mask_chunk[index] = masks[index].narrow(0, start, span);
    }
    const auto partials = readTiles<T, T_RPU>(
        tiles, input_chunk, backward, is_test, true, true, true, backward ? mapping : no_mapping,
        true, true, false, fuse_gemm_adc, true, {}, false);
    accumulateReadOutputs(
        output.narrow(0, start, span), partials, offsets, overwrite,
        backward ? no_mapping : mapping, scale_chunk, mask_chunk);
  }
}

template <typename T>
void submitTileUpdate(
    RPU::RPUCudaSimple<T> &tile, const T *x, const T *d, bool bias, int batch,
    bool x_trans, bool d_trans, bool non_blocking, cudaStream_t stream) {
  tile.finishUpdateCalculations();
  std::lock_guard<std::mutex> lock(tile.mutex_);
  tile.setExternalStream(stream);
  try {
    tile.update(x, d, bias, batch, x_trans, d_trans);
    if (!non_blocking) {
      tile.finishAllCalculations();
    }
  } catch (...) {
    tile.releaseExternalStream();
    throw;
  }
  tile.releaseExternalStream();
}

template <typename T, typename T_RPU>
void updateTiles(
    const std::vector<RPU::RPUCudaPulsed<T_RPU> *> &tiles, const torch::Tensor &input,
    const torch::Tensor &physical, double learning_rate, py::list completed) {
  TORCH_CHECK(completed.size() == 1, "Expected a one-element completion list");
  completed[0] = py::int_(0);
  CHECK_TORCH_CUDA_INPUT(input);
  CHECK_TORCH_CUDA_INPUT(physical);
  TORCH_CHECK(
      input.dim() == 2 && physical.dim() == 3 && physical.size(0) == static_cast<int64_t>(tiles.size()) &&
          input.size(0) > 0 && input.size(0) <= std::numeric_limits<int>::max() &&
          input.size(0) == physical.size(1),
      "Invalid common input or packed tile update shape");
  const auto device = input.device();
  TORCH_CHECK(physical.device() == device, "Packed write inputs must share a CUDA device");
  const c10::cuda::CUDAGuard device_guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
  const auto *x = reinterpret_cast<const T_RPU *>(input.template data_ptr<T>());
  const auto *d = reinterpret_cast<const T_RPU *>(physical.template data_ptr<T>());
  const auto batch = static_cast<int>(input.size(0));
  size_t submitted = 0;
  try {
    for (auto *tile : tiles) {
      TORCH_CHECK(tile && tile->getGPUId() == device.index(),
                  "Packed write tile device mismatch at index ", submitted);
      TORCH_CHECK(tile->getXSize() == input.size(1) && tile->getDSize() == physical.size(2),
                  "Packed write tile shape mismatch at index ", submitted);
      tile->setLearningRate(static_cast<T_RPU>(learning_rate));
      if (tile->getLearningRate() != (T_RPU)0.0) {
        submitTileUpdate<T_RPU>(
            *tile, x, d + submitted * physical.stride(0), false, batch, false, false, true, stream);
      }
      ++submitted;
    }
  } catch (...) {
    completed[0] = py::int_(submitted);
    throw;
  }
  completed[0] = py::int_(submitted);
}

} // namespace

template <typename T, typename T_RPU>
void declare_rpu_tiles_cuda(py::module &m, std::string type_name_add, bool add_utilities) {
  using Class = RPU::RPUCudaSimple<T_RPU>;
  using ClassPulsed = RPU::RPUCudaPulsed<T_RPU>;

  /*
   * RPU definitions.
   */

  if (add_utilities) {
    // Helper bindings.
    py::class_<cudaStream_t>(m, "cudaStream_t");
  }

  py::class_<Class, RPU::RPUSimple<T_RPU>>(
      m, NAME("CudaFloatingPointTile"),
      R"pbdoc(
    Floating point tile (CUDA).

    Args:
        tile: existing ``FloatingPointTile`` that will be copied.
    )pbdoc")
      .def(
          py::init([](RPU::RPUSimple<T_RPU> &rpu) {
            auto ret = std::unique_ptr<Class>(new Class(at::cuda::getCurrentCUDAStream(), rpu));
            return ret;
          }),
          py::arg("cpu_tile"))
      .def("__copy__", [](const Class &self) { return Class(self); })
      .def(
          "__deepcopy__", [](const Class &self, py::dict) { return Class(self); }, py::arg("memo"))
      .def(
          "dump_extra",
          [](Class &self) {
            RPU::state_t state;
            self.dumpExtra(state, "rpucuda");
            return state;
          },
          R"pbdoc(
           Return additional state variables for pickling. 
 
           Returns:
               state: dictionary of extra variables states
           )pbdoc")
      .def(
          "load_extra",
          [](Class &self, RPU::state_t state, bool strict) {
            self.loadExtra(state, "rpucuda", strict);
          },
          py::arg("state"), py::arg("strict"),
          R"pbdoc(
           Load the state dictionary generated by dump_extra.

           Args:
               strict: Whether to throw a runtime error when a field is not found. 
           )pbdoc")
      .def(
          "set_shared_weights",
          [](Class &self, torch::Tensor weights) {
            CHECK_TORCH_CUDA_INPUT(weights);
            // weight is d major for CUDA !
            if (weights.dim() != 2 || weights.size(1) != self.getDSize() ||
                weights.size(0) != self.getXSize()) {
              throw std::runtime_error(
                  "Invalid weights dimensions: expected [" + std::to_string(self.getXSize()) + "," +
                  std::to_string(self.getDSize()) + "] array");
            }
            if (weights.device().index() != self.getGPUId()) {
              throw std::runtime_error(
                  "Weights need to be on the same cuda device: expected " +
                  std::to_string(self.getGPUId()) + ", got " +
                  std::to_string(weights.device().index()));
            }

            std::lock_guard<std::mutex> lock(self.mutex_);
            return self.setSharedWeights(reinterpret_cast<T_RPU *>(weights.data_ptr<T>()));
          },
          py::arg("weights"))
      .def(
          "set_delta_weights",
          [](Class &self, torch::Tensor delta_weights) {
            CHECK_TORCH_CUDA_INPUT(delta_weights);
            // weight is d major for CUDA !
            if (delta_weights.dim() != 2 || delta_weights.size(1) != self.getDSize() ||
                delta_weights.size(0) != self.getXSize()) {
              throw std::runtime_error(
                  "Invalid delta weights dimensions: expected [" + std::to_string(self.getXSize()) +
                  "," + std::to_string(self.getDSize()) + "] array");
            }
            if (delta_weights.device().index() != self.getGPUId()) {
              throw std::runtime_error(
                  "Delta weights need to be on the same cuda device: expected " +
                  std::to_string(self.getGPUId()) + ", got " +
                  std::to_string(delta_weights.device().index()));
            }

            std::lock_guard<std::mutex> lock(self.mutex_);
            return self.setDeltaWeights(reinterpret_cast<T_RPU *>(delta_weights.data_ptr<T>()));
          },
          py::arg("delta_weights"))
      .def(
          "remap_weights",
          [](Class &self, ::RPU::WeightRemapParameter &wrmpar, torch::Tensor scales) {
            CHECK_TORCH_CUDA_INPUT(scales);
            if ((scales.numel() != self.getDSize()) || scales.dim() != 1) {
              throw std::runtime_error(
                  "Invalid scales dimensions: expected [" + std::to_string(self.getDSize()) +
                  "] tensor");
            }
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.remapWeights(wrmpar, reinterpret_cast<T_RPU *>(scales.data_ptr<T>()));
            return scales;
          },
          py::arg("weight_remap_params"), py::arg("scales"),
          R"pbdoc(
           Remaps the weights for use of hardware-aware training.

           Several remap types are available, see ``WeightRemapParameter``.

           Args:
               weight_remap_params: parameters of the remapping.
               scales: scales that will be used and updated during remapping

           Returns:
               torch::tensor: ``[d_size]`` of scales

           )pbdoc")

      .def(
          "forward",
          [](Class &self, const torch::Tensor &x_input_, bool bias = false, bool x_trans = false,
             bool d_trans = false, bool is_test = false, bool non_blocking = false) {
            auto x_input = x_input_.contiguous();
            CHECK_TORCH_CUDA_INPUT(x_input);

            if (x_input.dim() < 1) {
              throw std::runtime_error(
                  "Invalid x_input dimensions: expected at least 1 dimensional array");
            }
            int in_size = x_trans ? x_input.size(0) : x_input.size(-1);
            int expected_in_size = self.getXSize() - (bias ? 1 : 0);
            int m_batch = x_input.numel() / in_size;
            int out_size = self.getDSize();
            // Validate the x_input dimensions.
            if (in_size != expected_in_size) {
              std::string shape_str = x_trans ? ("[*, " + std::to_string(expected_in_size) + "]")
                                              : ("[" + std::to_string(expected_in_size) + ",*]");
              throw std::runtime_error(
                  "Invalid x_input dimensions: expected " + shape_str + " array");
            }

            // Build the buffers.
            std::vector<int64_t> dims(x_input.sizes().begin(), x_input.sizes().end());
            if (d_trans) {
              dims[0] = out_size;
            } else {
              dims[dims.size() - 1] = out_size;
            }
            torch::Tensor d_output = torch::empty(dims, x_input.options());

            // Call RPU function.
            self.finishUpdateCalculations();
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.setExternalStream(at::cuda::getCurrentCUDAStream());
            self.forward(
                reinterpret_cast<T_RPU *>(x_input.template data_ptr<T>()),
                reinterpret_cast<T_RPU *>(d_output.template data_ptr<T>()), bias, m_batch, x_trans,
                d_trans, is_test);

            if (!non_blocking) {
              self.finishAllCalculations();
            }
            self.releaseExternalStream();
            return d_output;
          },
          py::arg("x_input"), py::arg("bias") = false, py::arg("x_trans") = false,
          py::arg("d_trans") = false, py::arg("is_test") = false, py::arg("non_blocking") = false,
          R"pbdoc(
           Compute the dot product (forward pass).

           Compute the dot product:
           .. math:

               \mathbf{y} = W\mathbf{x} [+ \mathbf{b}]

           where :math:`\mathbf{x}` is the input and :math:`W` is the ``[d_size, x_size]``
           current weight matrix. If ``bias`` is True, then it is assumes that a
           bias row is added to the analog tile weights.  The input :math:`\mathbf{x}` is
           then  expected to be of size ``x_size -1`` , as internally it will be
           expanded by a 1, to match the bias row in the tile weights.

           An analog tile will have a possible non-ideal version of this forward pass.

           Args:
               x_input: ``[N,*, x_size (- 1)]`` input :math:`\mathbf{x}` torch::Tensor.
               bias: whether to use bias.
               x_trans: whether the ``x_input`` matrix is transposed. That is of size ``[x_size (- 1), *, N]``
               d_trans: whether the ``d`` matrix is transposed.
               is_test: whether inference (true) mode or training (false)
               non_blocking: whether to not sync the cuda execution

           Returns:
               torch::tensor: ``[N, *, d_size]`` or ``[d_size, *, N]`` matrix.
           )pbdoc")

      .def(
          "backward",
          [](Class &self, const torch::Tensor &d_input_, bool bias = false, bool d_trans = false,
             bool x_trans = false, bool non_blocking = false) {
            auto d_input = d_input_.contiguous();
            CHECK_TORCH_CUDA_INPUT(d_input);

            if (d_input.dim() < 1) {
              throw std::runtime_error(
                  "Invalid d_input dimensions: expected at least 1 dimensional array");
            }
            int in_size = d_trans ? d_input.size(0) : d_input.size(-1);
            int expected_in_size = self.getDSize();
            int m_batch = d_input.numel() / in_size;
            int out_size = self.getXSize() - (bias ? 1 : 0);

            // Validate the d_input dimensions.
            if (in_size != expected_in_size) {
              std::string shape_str = d_trans ? ("[*, " + std::to_string(expected_in_size) + "]")
                                              : ("[" + std::to_string(expected_in_size) + ", *]");
              throw std::runtime_error(
                  "Invalid d_input dimensions: expected " + shape_str + " array");
            }

            // Build the buffers.
            std::vector<int64_t> dims(d_input.sizes().begin(), d_input.sizes().end());
            if (x_trans) {
              dims[0] = out_size;
            } else {
              dims[dims.size() - 1] = out_size;
            }
            torch::Tensor x_output = torch::empty(dims, d_input.options());

            // Call RPU function.
            self.finishUpdateCalculations();
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.setExternalStream(at::cuda::getCurrentCUDAStream());
            self.backward(
                reinterpret_cast<T_RPU *>(d_input.template data_ptr<T>()),
                reinterpret_cast<T_RPU *>(x_output.template data_ptr<T>()), bias, m_batch, d_trans,
                x_trans);

            if (!non_blocking) {
              self.finishAllCalculations();
            }
            self.releaseExternalStream();
            return x_output;
          },
          py::arg("d_input"), py::arg("bias") = false, py::arg("d_trans") = false,
          py::arg("x_trans") = false, py::arg("non_blocking") = false,
          R"pbdoc(
           Compute the transposed dot product (backward pass).

           Compute the transposed dot product:
           .. math:

               \mathbf{y} = W\mathbf{d}

           where :math:`\mathbf{d}` is the input and :math:`W` is the  current
           weight matrix (of size ``[d_size, x_size]``).

           An analog tile will have a possible non-ideal version of this backward pass.

           Args:
               d_input: ``[N, *,  d_size]`` input :math:`\mathbf{d}` torch::Tensor.
               bias: whether to use bias.
               d_trans: whether the ``d_input`` matrix is transposed. That is of size ``[d_size, *, N]``
               x_trans: whether the ``x`` output matrix is transposed.
               non_blocking: whether to not sync the cuda execution

           Returns:
               torch::Tensor: ``[N, *, x_size (-1)]`` or ``[x_size (-1), *, N]`` torch::Tensor.
           )pbdoc")

      .def(
          "update",
          [](Class &self, const torch::Tensor &x_input_, const torch::Tensor &d_input_,
             bool bias = false, bool x_trans = false, bool d_trans = false,
             bool non_blocking = false) {
            T_RPU lr = self.getLearningRate();
            if (lr == (T_RPU)0.0) {
              return;
            }

            auto d_input = d_input_.contiguous();
            auto x_input = x_input_.contiguous();

            CHECK_TORCH_CUDA_INPUT(d_input);
            CHECK_TORCH_CUDA_INPUT(x_input);

            if ((x_input.dim() < 1) || (d_input.dim() < 1)) {
              throw std::runtime_error(
                  "Invalid x_input/d_input dimensions: expected at least 1 dimensional array");
            }

            int in_size = x_trans ? x_input.size(0) : x_input.size(-1);
            int expected_in_size = self.getXSize() - (bias ? 1 : 0);
            int m_batch = x_input.numel() / in_size;

            int out_size = d_trans ? d_input.size(0) : d_input.size(-1);
            int expected_out_size = self.getDSize();
            int m_batch_from_d = d_input.numel() / out_size;

            // Validate the x_input dimensions.
            if (in_size != expected_in_size) {
              std::string shape_str = x_trans ? ("[*, " + std::to_string(expected_in_size) + "]")
                                              : ("[" + std::to_string(expected_in_size) + ", *]");
              throw std::runtime_error(
                  "Invalid x_input dimensions: expected " + shape_str + " array");
            }
            // Validate the d_input dimensions.
            if (out_size != expected_out_size) {
              std::string shape_str = d_trans ? ("[*, " + std::to_string(expected_out_size) + "]")
                                              : ("[" + std::to_string(expected_out_size) + ", *]");
              throw std::runtime_error(
                  "Invalid d_input dimensions: expected " + shape_str + " array");
            }

            if (m_batch != m_batch_from_d) {
              throw std::runtime_error(
                  "Invalid x_input or d_input dimensions: batch dimensions mismatch!");
            }

            submitTileUpdate<T_RPU>(
                self, reinterpret_cast<const T_RPU *>(x_input.template data_ptr<T>()),
                reinterpret_cast<const T_RPU *>(d_input.template data_ptr<T>()), bias, m_batch,
                x_trans, d_trans, non_blocking, at::cuda::getCurrentCUDAStream());
          },
          py::arg("x_input"), py::arg("d_input"), py::arg("bias"), py::arg("d_trans") = false,
          py::arg("x_trans") = false, py::arg("non_blocking") = false,
          R"pbdoc(
           Compute an n-rank update.

           Compute an n-rank update:
           .. math:

               W \leftarrow W - \lambda \mathbf{x}\mathbf{d}^T

           where :math:`\lambda` is the learning rate.

           An analog tile will have a possible non-ideal version of this update pass.

           Note:
               The learning rate is always positive, and thus scaling is negative.

           Args:
               x_input: ``[N, *, x_size (-1)]`` input :math:`\mathbf{x}` torch::Tensor.
               d_input: ``[N, *, d_size]`` input :math:`\mathbf{d}` torch::Tensor.
               bias: whether to use bias.
               x_trans: whether the ``x_input`` matrix is transposed, ie. ``[x_size (-1), *, N]``
               d_trans: whether the ``d`` matrix is transposed, ie. ``[d_size, *, N]``
               non_blocking: Whether to not sync the cuda execution
           )pbdoc")
      .def(
          "forward_indexed",
          [](Class &self, const torch::Tensor &x_input_, const torch::Tensor &d_tensor_,
             bool is_test = false, bool non_blocking = false) {
            auto x_input = x_input_.contiguous();
            auto d_tensor = d_tensor_.contiguous();
            CHECK_TORCH_CUDA_INPUT(x_input);
            CHECK_TORCH_CUDA_INPUT(d_tensor);

            int N = x_input.size(0); // batch
            int d_image_size = ((d_tensor.numel() / d_tensor.size(0)) / d_tensor.size(1));

            // Call RPU function.
            self.finishUpdateCalculations();
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.setExternalStream(at::cuda::getCurrentCUDAStream());
            self.forwardIndexed(
                reinterpret_cast<T_RPU *>(x_input.template data_ptr<T>()),
                reinterpret_cast<T_RPU *>(d_tensor.template data_ptr<T>()), x_input.numel(),
                d_image_size, N, true, is_test);

            if (!non_blocking) {
              self.finishAllCalculations();
            }
            self.releaseExternalStream();
            return d_tensor;
          },
          py::arg("x_input"), py::arg("d_tensor"), py::arg("is_test") = false,
          py::arg("non_blocking") = false,
          R"pbdoc(
           Compute the dot product using an index matrix (forward pass).

           Caution:
               Internal use for convolutions only.

           Args:
               x_input: 4D torch::tensor in order N,C,H,W
               d_tensor: torch:tensor with convolution dimensions
               is_test: whether inference (true) mode or training (false)
               non_blocking: Whether to not sync the cuda execution

           Returns:
               d_output: 4D torch::tensor in order N,C,d_height,d_width
           )pbdoc")
      .def(
          "backward_indexed",
          [](Class &self, const torch::Tensor &d_input_, const torch::Tensor &x_tensor_,
             bool non_blocking = false) {
            auto d_input = d_input_.contiguous();
            auto x_tensor = x_tensor_.contiguous();
            CHECK_TORCH_CUDA_INPUT(d_input);
            CHECK_TORCH_CUDA_INPUT(x_tensor);

            int N = d_input.size(0); // batch
            int d_image_size = ((d_input.numel() / d_input.size(0)) / d_input.size(1));

            // Call RPU function.
            self.finishUpdateCalculations();
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.setExternalStream(at::cuda::getCurrentCUDAStream());
            self.backwardIndexed(
                reinterpret_cast<T_RPU *>(d_input.template data_ptr<T>()),
                reinterpret_cast<T_RPU *>(x_tensor.template data_ptr<T>()), x_tensor.numel(),
                d_image_size, N, true);

            if (!non_blocking) {
              self.finishAllCalculations();
            }
            self.releaseExternalStream();
            return x_tensor;
          },
          py::arg("d_input"), py::arg("x_tensor"), py::arg("non_blocking") = false,
          R"pbdoc(
           Compute the dot product using an index matrix (backward pass).

           Caution:
              Internal use for convolutions only.

           Args:
              d_input: 4D torch::tensor in order N,C,H,W
              x_tensor: torch:tensor with convolution dimensions
              non_blocking: Whether to not sync the cuda execution

           Returns:
              x_output: 4D torch::tensor in order N,C,x_height,x_width
           )pbdoc")
      .def(
          "update_indexed",
          [](Class &self, const torch::Tensor &x_input_, const torch::Tensor &d_input_,
             bool non_blocking = false) {
            auto x_input = x_input_.contiguous();
            auto d_input = d_input_.contiguous();
            CHECK_TORCH_CUDA_INPUT(x_input);
            CHECK_TORCH_CUDA_INPUT(d_input);

            int N = d_input.size(0); // batch
            int d_image_size = d_input.numel() / (d_input.size(0) * d_input.size(1));

            // Call RPU function.
            self.finishUpdateCalculations();
            std::lock_guard<std::mutex> lock(self.mutex_);
            self.setExternalStream(at::cuda::getCurrentCUDAStream());
            self.updateIndexed(
                reinterpret_cast<T_RPU *>(x_input.template data_ptr<T>()),
                reinterpret_cast<T_RPU *>(d_input.template data_ptr<T>()), x_input.numel(),
                d_image_size, N, true);

            if (!non_blocking) {
              self.finishAllCalculations();
            }
            self.releaseExternalStream();
          },
          py::arg("x_input"), py::arg("d_input"), py::arg("non_blocking") = false,
          R"pbdoc(
           Compute the dot product using an index matrix (backward pass).

           Caution:
               Internal use for convolutions only.

           Args:
               x_input: 4D torch::tensor input in order N,C,H,W
               d_input: 4D torch::tensor (grad_output) in order N,C,oH,oW
               non_blocking: Whether to not sync the cuda execution

           )pbdoc");

  py::class_<ClassPulsed, RPU::RPUCudaSimple<T_RPU>>(
      m, NAME("CudaAnalogTile"),
      R"pbdoc(
    Analog tile (CUDA).

    Args:
        tile: existing ``AnalogTile`` that will be copied.
    )pbdoc")
      .def(
          py::init([](RPU::RPUPulsed<T_RPU> &rpu) {
            // TODO: why does directly passing a stream is a problem?
            return std::unique_ptr<ClassPulsed>(
                new ClassPulsed(at::cuda::getCurrentCUDAStream(), rpu));
          }),
          py::arg("tile"))
      .def("__copy__", [](const ClassPulsed &self) { return ClassPulsed(self); })
      .def(
          "__deepcopy__", [](const ClassPulsed &self, py::dict) { return ClassPulsed(self); },
          py::arg("memo"))
      .def_static(
          "set_dump_bm_diagnostics",
          [](bool include) {
            const bool previous = RPU::checkpoint_bm_diagnostics;
            RPU::checkpoint_bm_diagnostics = include;
            return previous;
          },
          py::arg("include"))
      .def("get_meta_parameters", &ClassPulsed::getMetaPar)
      .def("supports_batched_read", &ClassPulsed::supportsBatchedRead, py::arg("backward") = false)
      .def_static(
          "update_many", &updateTiles<T, T_RPU>, py::arg("tiles"), py::arg("input"),
          py::arg("physical"), py::arg("learning_rate"), py::arg("completed"),
          "Queue bias-free CUDA updates in order and record the completed prefix even on failure.")
      .def_static(
          "read_many",
          [](const std::vector<ClassPulsed *> &tiles, const std::vector<torch::Tensor> &inputs,
             bool backward, bool is_test, bool share_inputs, bool batch_finish, bool batch_prepare,
             const std::vector<torch::Tensor> &mapping, bool batch_mapped_abs_max, bool batch_adc,
             bool batch_gemm, bool fuse_gemm_adc, bool wide_io,
             const std::vector<torch::Tensor> &one_hot_ids, bool sparse_backward_retry) {
            return readTiles<T, T_RPU>(
                tiles, inputs, backward, is_test, share_inputs, batch_finish, batch_prepare, mapping,
                batch_mapped_abs_max, batch_adc, batch_gemm, fuse_gemm_adc, wide_io, one_hot_ids,
                sparse_backward_retry);
          },
          py::arg("tiles"), py::arg("inputs"),
          py::arg("backward") = false, py::arg("is_test") = false, py::arg("share_inputs") = true,
          py::arg("batch_finish") = true, py::arg("batch_prepare") = true,
          py::arg("backward_mapping") = std::vector<torch::Tensor>{},
          py::arg("batch_mapped_abs_max") = true, py::arg("batch_adc") = false,
          py::arg("batch_gemm") = false, py::arg("fuse_gemm_adc") = false,
          py::arg("wide_io") = false,
          py::arg("one_hot_ids") = std::vector<torch::Tensor>{},
          py::arg("sparse_backward_retry") = false,
          "Read distinct bias-free CUDA tiles with independent I/O and bound management.")
      .def_static(
          "read_many_into", &readTilesInto<T, T_RPU>, py::arg("tiles"), py::arg("inputs"),
          py::arg("output"), py::arg("offsets"), py::arg("overwrite"), py::arg("mapping"),
          py::arg("row_scales"), py::arg("active"), py::arg("row_chunk"),
          py::arg("backward") = false, py::arg("is_test") = false,
          py::arg("fuse_gemm_adc") = false,
          "Read distinct CUDA tiles in row chunks and accumulate their mapped outputs in order.")
      .def_static(
          "accumulate_read_outputs", &accumulateReadOutputs, py::arg("output"),
          py::arg("partials"), py::arg("offsets"), py::arg("overwrite"), py::arg("mapping"),
          py::arg("row_scales"), py::arg("active"),
          "Reduce completed CUDA read terms in their original order into disjoint bands.");
};
#undef NAME

template void declare_rpu_tiles_cuda<float, float>(py::module &, std::string, bool);
#ifdef RPU_USE_DOUBLE
template void declare_rpu_tiles_cuda<double, double>(py::module &, std::string, bool);
#endif
#ifdef RPU_USE_FP16
template void declare_rpu_tiles_cuda<at::Half, half_t>(py::module &, std::string, bool);
#endif

#endif
