/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace RPU {

constexpr int tile_read_reduction_limit = 32;

struct TileReadTerm {
  const float *values;
  const float *scale;
  const float *row_scale;
  const bool *active;
  int scale_stride;
};

struct TileReadBand {
  int64_t offset;
  int64_t width;
  int first;
  int count;
  bool overwrite;
};

struct TileReadReduction {
  TileReadTerm terms[tile_read_reduction_limit];
  TileReadBand bands[tile_read_reduction_limit];
  int64_t rows;
  int64_t output_width;
};

void reduceTileReads(
    float *output, const TileReadReduction &reduction, int bands, cudaStream_t stream);

} // namespace RPU
