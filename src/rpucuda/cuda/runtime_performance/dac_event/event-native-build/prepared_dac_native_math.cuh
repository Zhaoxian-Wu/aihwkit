#pragma once
#include "sout_prepared_head.h"
#define RPU_ROUNDFUN rint
#define APPLY_ASYMMETRY                                                                            \
  if (asymmetry != (T)0.0) {                                                                       \
    value = value < (T)0.0 ? value * ((T)1.0 - asymmetry) : value;                                 \
  }

#define DISCRETIZE_VALUE                                                                           \
  if (res > (T)0.0) {                                                                              \
    value /= res;                                                                                  \
    value = res * RPU_ROUNDFUN(value);                                                             \
  }

#define BOUND_CHECK                                                                                \
  {                                                                                                \
    value = (value > bu) ? bu : value;                                                             \
    value = (value < bl) ? bl : value;                                                             \
  }

#define APPLY_INPUT_NOISE_MANAGMENT(LOCAL_NM_SCALE)                                                \
  {                                                                                                \
    value = LOCAL_NM_SCALE > (T)0.0 ? value / LOCAL_NM_SCALE : value;                              \
  }


namespace sout_prepared_dac_interval {
class IncrementalBatchIndex {
public:
  __device__ __forceinline__ IncrementalBatchIndex(
      size_t tid, size_t stride, size_t size, size_t batch, bool trans, bool enabled)
      : divisor_(trans ? batch : size), trans_(trans), enabled_(enabled) {
    if (enabled_) {
      quotient_ = tid / divisor_;
      remainder_ = tid - quotient_ * divisor_;
      step_quotient_ = stride / divisor_;
      step_remainder_ = stride - step_quotient_ * divisor_;
    }
  }
  __device__ __forceinline__ size_t next(size_t idx) {
    if (!enabled_) {
      return trans_ ? idx % divisor_ : idx / divisor_;
    }
    const size_t result = trans_ ? remainder_ : quotient_;
    // Advance before a completed-row continue. The positive int-sized
    // divisor bounds both remainders, so their sum cannot overflow size_t.
    quotient_ += step_quotient_;
    remainder_ += step_remainder_;
    if (remainder_ >= divisor_) {
      remainder_ -= divisor_;
      ++quotient_;
    }
    return result;
  }
private:
  size_t divisor_, quotient_ = 0, remainder_ = 0;
  size_t step_quotient_ = 0, step_remainder_ = 0;
  bool trans_, enabled_;
};
__device__ __forceinline__ float native_dac_value(float error,float l2_scale,bool active,float mapping,float svalue,float res,float bl,float bu,float asymmetry) {
  using T=float;
  T value=RPU::preparedHeadValue(error,l2_scale,active,mapping);
  APPLY_INPUT_NOISE_MANAGMENT(svalue);
  DISCRETIZE_VALUE;
  BOUND_CHECK;
  APPLY_ASYMMETRY;
  return value;
}
}
