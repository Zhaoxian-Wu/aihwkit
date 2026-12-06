/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace RPU {
constexpr int tile_read_input_limit = 32;

struct TileReadInput {
  const float *values;
  const float *scale;
  int64_t row_stride;
  int64_t column_stride;
  int64_t element_offset;
  int64_t row_offset;
  int rows;
  int width;
  int scale_stride;
};

struct TileReadInputGroup {
  TileReadInput tiles[tile_read_input_limit];
  int64_t elements;
  int64_t rows;
};

void packTileReadInputs(
    const TileReadInputGroup &group, int count, int max_batch, float *packed,
    uint64_t *offsets, cudaStream_t stream);

void reducePackedReadAbsMax(
    const float *packed, const uint64_t *offsets, float *scales, int segments,
    void *workspace, std::size_t &workspace_bytes, cudaStream_t stream);
} // namespace RPU
