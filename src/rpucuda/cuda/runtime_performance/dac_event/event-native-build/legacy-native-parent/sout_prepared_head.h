// Research-only prepared head input. Absent scope leaves all old paths unchanged.
#pragma once
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <iterator>

namespace RPU {
struct SoutPreparedHeadView {
  const float *errors;
  const float *scales;
  const bool *active;
  const float *mapping;
  size_t width, batch, channels;
};

inline int queryPreparedHead(const float *input, size_t width, size_t batch,
                             void *stream, int operation, SoutPreparedHeadView *view) {
  using Gate = int (*)(const float *, size_t, size_t, void *, int, SoutPreparedHeadView *);
  static auto gate = reinterpret_cast<Gate>(dlsym(RTLD_DEFAULT, "sout_prepared_head_view"));
  return gate ? gate(input, width, batch, stream, operation, view) : 0;
}

#ifdef __CUDACC__
__device__ __forceinline__ float preparedHeadValue(
    float error, float scale, bool active, float mapping) {
  const float bare = active ? __fdiv_rn(error, scale) : 0.0f;
  return __fmul_rn(bare, mapping);
}

class SoutPreparedHeadIterator {
public:
  using self_type = SoutPreparedHeadIterator;
  using difference_type = int64_t;
  using value_type = float;
  using pointer = float *;
  using reference = float;
  using iterator_category = std::input_iterator_tag;
  __host__ __device__ explicit SoutPreparedHeadIterator(SoutPreparedHeadView view)
      : view_(view), offset_(0) {}
  __device__ __forceinline__ float operator[](difference_type relative) const {
    const size_t index = static_cast<size_t>(offset_ + relative);
    const size_t row = index / view_.width;
    return preparedHeadValue(view_.errors[index], view_.scales[row], view_.active[row],
        view_.mapping[view_.channels == 1 ? 0 : index % view_.width]);
  }
  __host__ __device__ __forceinline__ self_type operator+(difference_type n) const {
    self_type result(*this);
    result.offset_ += n;
    return result;
  }
private:
  SoutPreparedHeadView view_;
  difference_type offset_;
};
class SoutPreparedHeadSegmentIterator {
public:
  using self_type = SoutPreparedHeadSegmentIterator;
  using difference_type = int64_t;
  using value_type = float;
  using pointer = float *;
  using reference = float;
  using iterator_category = std::input_iterator_tag;
  __host__ __device__ explicit SoutPreparedHeadSegmentIterator(SoutPreparedHeadView view)
      : view_(view), offset_(0) {}
  __device__ __forceinline__ float operator[](difference_type relative) const {
    const size_t index = static_cast<size_t>(offset_ + relative);
    // CUDA12.9/CUB2.8 DeviceSegmentedReduceKernel assigns one block to each segment.
    const size_t row = blockIdx.x;
    return preparedHeadValue(view_.errors[index], view_.scales[row], view_.active[row],
        view_.mapping[view_.channels == 1 ? 0 : index - row * view_.width]);
  }
  __host__ __device__ __forceinline__ self_type operator+(difference_type n) const {
    self_type result(*this);
    result.offset_ += n;
    return result;
  }
private:
  SoutPreparedHeadView view_;
  difference_type offset_;
};
#endif
} // namespace RPU
