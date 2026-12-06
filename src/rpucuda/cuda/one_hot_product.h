#pragma once

#include <cstdint>
#include "wide_io.h"

namespace RPU {

struct OneHotProduct {
  const float *weights;
  const float *dac;
  const int64_t *coordinates;
  float *result;
  int rows;
  int inputs;
  int outputs;
};

struct OneHotProductGroup {
  OneHotProduct tiles[wide_io_limit];
};

void computeOneHotProducts(
    const OneHotProductGroup &group, int count, int max_rows, cudaStream_t stream);

} // namespace RPU
