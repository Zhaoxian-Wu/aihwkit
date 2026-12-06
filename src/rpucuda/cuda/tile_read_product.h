/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "per_vector_read.h"

namespace RPU {

struct TileReadProduct {
  const float *weights;
  const float *input;
  float *output;
};

struct TileReadProductGroup {
  TileReadProduct tiles[per_vector_adc_group_limit];
};

void computeGroupedTileProducts(
    const TileReadProductGroup &group, int count, int batch, bool backward, cudaStream_t stream);

void computeFusedTileProducts(
    const TileReadProductGroup &group, const PerVectorReadAdcGroup<float> &adc,
    int count, int batch, bool backward, cudaStream_t stream, bool retry);

} // namespace RPU
