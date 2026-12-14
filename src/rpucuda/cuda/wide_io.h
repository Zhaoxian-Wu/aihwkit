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

constexpr int fused_backward_read_width = 64;
constexpr int fused_backward_read_threads = 512;
constexpr int fused_backward_read_max_passes = 4;

struct FusedRead64Tile {
  const float *input;
  const float *weights;
  const float *mapping;
  int64_t row_stride;
  int64_t column_stride;
  PerVectorReadPreparation<float> preparation;
  PerVectorReadAdc<float> adc;
  int *tile_rounds;
  float input_bound;
  float input_resolution;
  float max_factor;
  float resolution_limit;
  float input_noise;
  float weight_noise_variance_scale;
  bool input_stochastic_rounding;
  bool channelwise_mapping;
};

struct FusedRead64Group {
  FusedRead64Tile tiles[wide_io_limit];
  int chunks = 1;
};

void applyFusedBackwardRead(const FusedRead64Group &group, int count, cudaStream_t stream);
void applyFusedForwardRead(const FusedRead64Group &group, int count, cudaStream_t stream);

} // namespace RPU
