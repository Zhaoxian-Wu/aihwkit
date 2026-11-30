/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "bound_management_row_reuse_policy.h"
#include "forward_backward_pass.h"
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>

namespace {

using RPU::detail::BoundManagementRowReuseCalibration;
using RPU::detail::setBoundManagementRowReuseCalibration;

constexpr int samples = 7;
constexpr double required_speedup = 1.10;
constexpr std::array<std::array<int, 3>, 9> shapes{{
    {1024, 128, 32768}, {1024, 256, 32768}, {2048, 128, 32768}, {2048, 256, 32768},
    {4096, 128, 32768}, {4096, 256, 32768}, {1024, 128, 128256}, {1024, 256, 128256},
    {4096, 256, 32000},
}};

std::optional<int>
calibrateShape(RPU::CudaContext &context, BoundManagementRowReuseCalibration &entry) {
  const int batch = entry.shape[0];
  const int features = entry.shape[1];
  const int width = entry.shape[2];
  const size_t output_size = static_cast<size_t>(batch) * width;

  RPU::CudaArray<float> weights(&context, static_cast<size_t>(features) * width);
  weights.setConst(0.5f);
  RPU::CudaArray<float> input(&context, static_cast<size_t>(batch) * features);
  RPU::CudaArray<float> output(&context, output_size);
  RPU::InputOutputManager<float> iom(&context, features, width);
  RPU::ForwardBackwardPassIOManagedCuda<float> forward(&context, features, width);

  RPU::IOMetaParameter<float> io;
  io.bound_management = RPU::BoundManagementType::Iterative;
  io.noise_management = RPU::NoiseManagementType::AbsMax;
  io.inp_res = 1.0f / 128;
  io.max_bm_res = 4.0f;
  io.out_bound = 16.0f;
  io.out_res = io.out_noise = 0.0f;
  io.initializeForForward(features, width);

  const auto read = [&](int limit) {
    entry.row_limit = limit;
    const auto start = std::chrono::steady_clock::now();
    forward.forwardMatrixIterator(
        weights.getData(), input.getDataConst(), features, false, output.getData(), width, false,
        batch, 1.0f, iom, io, false);
    context.synchronizeStream();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
  };

  const auto check = [&] {
    float first, last;
    CUDA_CALL(cudaMemcpy(&first, output.getDataConst(), sizeof(first), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(
        &last, output.getDataConst() + output_size - 1, sizeof(last), cudaMemcpyDeviceToHost));
    if (first != features * 0.5f || last != 0.0f) {
      throw std::runtime_error("bound-management probe returned unexpected output");
    }
  };

  std::vector<float> host_input(static_cast<size_t>(batch) * features, 0.0f);
  std::optional<int> row_limit;
  const int max_rows = RPU::detail::getBoundManagementRowReuseMaxRows(entry.shape);
  const bool portable_enabled = RPU::detail::getPortableBoundManagementRowReuseLimit(entry.shape) >= 0;
  for (const int tier : {1, 8, 32, 128, max_rows}) {
    const int changed = std::min(tier, max_rows);
    if (changed == 0) {
      break;
    }
    std::fill(host_input.begin(), host_input.end(), 0.0f);
    for (int i = 0; i < changed; ++i) {
      const int row = i * (batch / changed);
      std::fill_n(host_input.begin() + row * features, features, 1.0f);
    }
    input.assign(host_input.data());
    read(-1);
    check();
    read(changed);
    check();

    // Keep the portable policy when the brackets do not agree on a gain or loss.
    int wins = 0;
    int losses = 0;
    for (int repeat = 0; repeat < 5; ++repeat) {
      std::array<double, samples> full{}, compact{};
      for (int i = 0; i < samples; ++i) {
        if ((i + repeat) % 2 == 0) {
          full[i] = read(-1);
          compact[i] = read(changed);
        } else {
          compact[i] = read(changed);
          full[i] = read(-1);
        }
      }
      auto sorted_full = full;
      auto sorted_compact = compact;
      std::sort(sorted_full.begin(), sorted_full.end());
      std::sort(sorted_compact.begin(), sorted_compact.end());
      const double reference = sorted_full[samples / 2];
      const double candidate = sorted_compact[samples / 2];
      // A wide middle range signals that the host or device was contended.
      constexpr int lower_quartile = samples / 4;
      constexpr int upper_quartile = samples - 1 - lower_quartile;
      const bool stable = sorted_full[upper_quartile] <= 1.20 * sorted_full[lower_quartile] &&
                          sorted_compact[upper_quartile] <= 1.20 * sorted_compact[lower_quartile];
      wins += stable && required_speedup * candidate <= reference;
      losses += stable && required_speedup * reference <= candidate;
      std::cout << "BM calibration " << batch << 'x' << features << 'x' << width << ", "
                << changed << " changed rows, bracket " << repeat + 1 << ": full "
                << reference << " ms, compact " << candidate << " ms"
                << (stable ? "" : " (noisy)") << "; samples (full, compact)";
      for (int i = 0; i < samples; ++i) {
        std::cout << ' ' << full[i] << ',' << compact[i];
      }
      std::cout << '\n';
      if (repeat >= 2 && (wins >= 2 || losses >= 2)) {
        break;
      }
    }

    if (wins < 2) {
      if (losses >= 2) {
        return row_limit.value_or(-1);
      }
      // An uncertain higher tier cannot justify lowering the existing limit.
      return portable_enabled ? std::nullopt : row_limit;
    }
    row_limit = changed;
    if (changed == max_rows) {
      break;
    }
  }
  return row_limit;
}

std::vector<BoundManagementRowReuseCalibration> probeDevices() {
  int count = 0;
  const cudaError_t result = cudaGetDeviceCount(&count);
  if (result != cudaSuccess || count == 0) {
    std::cout << "BM calibration skipped: no usable CUDA device (" << cudaGetErrorString(result)
              << ")\n";
    return {};
  }

  std::vector<BoundManagementRowReuseCalibration> table;
  for (int device_id = 0; device_id < count; ++device_id) {
    std::vector<BoundManagementRowReuseCalibration> measured;
    try {
      RPU::CudaContext context(device_id);
      const auto device = RPU::detail::getBoundManagementRowReuseDevice(context);
      std::cout << "BM calibration device " << device_id << ", cuBLAS " << device.cublas_version
                << ", driver API " << device.driver_version << '\n';
      for (const auto &shape : shapes) {
        const auto [batch, features, width] = shape;
        size_t available, total;
        CUDA_CALL(cudaMemGetInfo(&available, &total));
        // The probe holds the raw GEMM buffer and the published output.
        const size_t required =
            3 * static_cast<size_t>(batch) * width * sizeof(float) + (128u << 20);
        if (available < required) {
          std::cout << "BM calibration skipped " << batch << 'x' << features << 'x' << width
                    << ": insufficient free GPU memory\n";
          continue;
        }
        BoundManagementRowReuseCalibration entry{device, shape, -1};
        setBoundManagementRowReuseCalibration(&entry, 1);
        const auto limit = calibrateShape(context, entry);
        setBoundManagementRowReuseCalibration(nullptr, 0);
        if (!limit) {
          std::cout << "BM calibration inconclusive " << batch << 'x' << features << 'x' << width
                    << ": keeping portable policy\n";
          continue;
        }
        entry.row_limit = *limit;
        std::cout << "BM calibration row limit " << batch << 'x' << features << 'x' << width
                  << ": " << entry.row_limit << '\n';
        measured.push_back(entry);
      }
      table.insert(table.end(), measured.begin(), measured.end());
    } catch (const std::exception &error) {
      setBoundManagementRowReuseCalibration(nullptr, 0);
      std::cerr << "BM calibration discarded device " << device_id << ": " << error.what() << '\n';
    }
  }
  return table;
}

std::string calibrate() {
  const auto table = probeDevices();
  std::ostringstream header;
  header << "// Generated by the build-time CUDA probe.\n"
         << "#pragma once\n#include \"bound_management_row_reuse_policy.h\"\n\n"
         << "namespace RPU::detail {\n"
         << "inline constexpr std::array<BoundManagementRowReuseCalibration, " << table.size()
         << "> compiled_bm_row_reuse_calibration{{\n";
  for (const auto &entry : table) {
    header << "    {{{";
    for (const auto byte : entry.device.uuid) {
      header << static_cast<unsigned int>(byte) << ", ";
    }
    const auto [batch, features, width] = entry.shape;
    header << "}, " << entry.device.driver_version << ", " << entry.device.cublas_version << "}, {"
           << batch << ", " << features << ", " << width << "}, " << entry.row_limit << "},\n";
  }
  header << "}};\n} // namespace RPU::detail\n";
  return header.str();
}

} // namespace

PYBIND11_MODULE(_rpu_bm_row_reuse_probe, module) { module.def("calibrate", &calibrate); }
