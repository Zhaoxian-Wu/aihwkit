/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */
#pragma once
#include "utility_functions.h"
#include <algorithm>
#include <cstring>
#include <utility>

namespace RPU {
enum class HiddenStateKind { Dense = 0, Constant = 1, Forbidden = 2 };
template <typename T> struct HiddenStateInfo {
  HiddenStateKind kind = HiddenStateKind::Dense;
  T value = (T)0;
  size_t allocated_bytes = 0;
};

// Owns either an exact scalar or a row-major matrix. Reading a scalar does not
// allocate; legacy pointer access explicitly materializes the matrix.
template <typename T> class HiddenField {
public:
  HiddenField() = default;
  ~HiddenField() { Array_2D_Free(data_); }
  HiddenField(const HiddenField &other)
      : rows_(other.rows_), cols_(other.cols_), scalar_(other.scalar_),
        forbidden_(other.forbidden_) {
    if (other.data_) {
      materialize();
      std::copy(other.data_[0], other.data_[0] + rows_ * cols_, data_[0]);
    }
  }
  HiddenField(HiddenField &&other) noexcept { swap(*this, other); }
  HiddenField &operator=(HiddenField other) { swap(*this, other); return *this; }
  friend void swap(HiddenField &a, HiddenField &b) noexcept {
    using std::swap;
    swap(a.rows_, b.rows_); swap(a.cols_, b.cols_); swap(a.scalar_, b.scalar_);
    swap(a.forbidden_, b.forbidden_); swap(a.data_, b.data_);
  }
  void reset(int rows, int cols, T value, bool forbidden = false) {
    Array_2D_Free(data_); data_ = nullptr;
    rows_ = rows; cols_ = cols; scalar_ = value; forbidden_ = forbidden;
  }
  void materialize() const {
    checkReadable();
    if (!data_) {
      data_ = Array_2D_Get<T>(rows_, cols_);
      std::fill(data_[0], data_[0] + rows_ * cols_, scalar_);
    }
  }
  T value(int i) const { checkReadable(); return data_ ? data_[0][i] : scalar_; }
  // Construction only: consume the draw at the caller even for discarded state.
  void initializeValue(int i, T value) {
    if (forbidden_) { return; }
    if (!data_ && std::memcmp(&scalar_, &value, sizeof(T)) == 0) { return; }
    materialize(); data_[0][i] = value;
  }
  void importValue(const T *values, bool compact = false) {
    checkReadable();
    if (compact && std::all_of(values, values + rows_ * cols_, [&](const T &x) {
          return std::memcmp(values, &x, sizeof(T)) == 0;
        })) {
      importScalar(values[0]); return;
    }
    materialize();
    std::copy(values, values + rows_ * cols_, data_[0]);
  }
  void importScalar(T value) { checkReadable(); reset(rows_, cols_, value); }
  T *operator[](int row) const { materialize(); return data_[row]; }
  operator T **() const { materialize(); return data_; }
  HiddenStateInfo<T> info() const {
    return {forbidden_ ? HiddenStateKind::Forbidden :
            data_ ? HiddenStateKind::Dense : HiddenStateKind::Constant,
            scalar_, data_ ? sizeof(T) * rows_ * cols_ : 0};
  }
private:
  void checkReadable() const {
    if (forbidden_) { throw std::runtime_error("Hidden state is forbidden by the training contract"); }
  }
  int rows_ = 0, cols_ = 0;
  T scalar_ = (T)0;
  bool forbidden_ = false;
  mutable T **data_ = nullptr;
};
} // namespace RPU
