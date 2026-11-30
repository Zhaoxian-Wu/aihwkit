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
  ~BoundManagementRowReuse();

  BoundManagementRowReuse(const BoundManagementRowReuse &) = delete;
  BoundManagementRowReuse &operator=(const BoundManagementRowReuse &) = delete;

  static int getRowLimit(
      const InputOutputManager<float> &iom, bool out_trans, const float *input, const float *output);
  // Capture the prepared input after the first full GEMM in this forward.
  void begin(
      const float *weights, const float *input, int batch, int features, int out_size, int row_limit);

  int *getRetryCandidates() { return disabled_ ? nullptr : retry_candidates_.getData(); }

  // Returns false when the caller must compute a full GEMM. The raw output
  // stays in the I/O manager's buffer for the duration of the forward read.
  bool tryCompute(const float *weights, const float *input, float *output);

private:
  CudaContextPtr context_;
  CudaArray<float> snapshot_;
  CudaArray<int> retry_candidates_;
  CudaArray<int> changed_rows_;
  CudaArray<int> result_;
  int *host_result_ = nullptr;
  int batch_ = 0;
  int features_ = 0;
  int out_size_ = 0;
  int row_limit_ = 0;
  bool disabled_ = false;
};

} // namespace detail
} // namespace RPU
