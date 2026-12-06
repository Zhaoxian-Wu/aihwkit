/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_util.h"

namespace RPU {

template <typename T> class InputOutputManager;

namespace detail {

class BoundManagementRowReuse {
public:
  explicit BoundManagementRowReuse(CudaContextPtr context);

  BoundManagementRowReuse(const BoundManagementRowReuse &) = delete;
  BoundManagementRowReuse &operator=(const BoundManagementRowReuse &) = delete;

  static int getRowLimit(
      const InputOutputManager<float> &iom, bool out_trans, const float *input, const float *output);
  // Capture the prepared input after the first full GEMM in this forward.
  void begin(
      const float *weights, const float *input, int batch, int features, int out_size, int row_limit);

  // Queue an update of the raw output. The device result requests a full GEMM
  // when the sparse product cannot be used. A null result bypasses row reuse.
  const int *tryCompute(const float *weights, const float *input, const int *status, float *output);
  void disable() { disabled_ = true; }

private:
  CudaContextPtr context_;
  CudaArray<float> snapshot_;
  CudaArray<int> changed_rows_;
  CudaArray<int> result_;
  int batch_ = 0;
  int features_ = 0;
  int out_size_ = 0;
  int row_limit_ = 0;
  bool disabled_ = false;
};

} // namespace detail
} // namespace RPU
