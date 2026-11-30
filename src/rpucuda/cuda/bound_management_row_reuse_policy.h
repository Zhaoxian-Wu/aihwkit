/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <array>
#include <cstddef>

namespace RPU {

class CudaContext;

namespace detail {

struct BoundManagementRowReuseDevice {
  std::array<unsigned char, 16> uuid;
  int driver_version;
  int cublas_version;
};

struct BoundManagementRowReuseCalibration {
  BoundManagementRowReuseDevice device;
  std::array<int, 3> shape; // batch, input features, output width
  int row_limit;           // -1 disables reuse, 0 allows fully unchanged inputs
};

BoundManagementRowReuseDevice getBoundManagementRowReuseDevice(const CudaContext &context);
int getBoundManagementRowReuseMaxRows(const std::array<int, 3> &shape);
int getPortableBoundManagementRowReuseLimit(const std::array<int, 3> &shape);

// The production table has static storage and is installed before exposing CUDA tiles.
void setBoundManagementRowReuseCalibration(
    const BoundManagementRowReuseCalibration *entries, std::size_t size);

} // namespace detail
} // namespace RPU
