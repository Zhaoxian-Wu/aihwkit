#pragma once

#include "per_vector_read.h"

namespace RPU {

constexpr int wide_io_limit = 16;

struct WideDacGroup {
  PerVectorReadDac<float> tiles[wide_io_limit];
};

struct WideAdcGroup {
  PerVectorReadAdc<float> tiles[wide_io_limit];
};

void applyWideDac(const WideDacGroup &group, int count, int max_blocks, cudaStream_t stream);
void applyWideAdc(const WideAdcGroup &group, int count, int max_blocks, cudaStream_t stream);

} // namespace RPU
