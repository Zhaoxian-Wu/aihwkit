/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "pwu_kernel_parameter.h"
#include "rpu_pulsed_meta_parameter.h"
#include "rpucuda_pulsed_device.h"
#include <memory>

namespace RPU {

/******************************************************************************************/
/* PulsedRPUDeviceCuda

   Base class which maintains the basic hard bounds and dw_min
   up/down and decays etc for the pulsed updates.

   Note that it is still Abstract. Need to implement the getUpdateKernels in derived.
*/

template <typename T>
PulsedRPUDeviceCuda<T>::PulsedRPUDeviceCuda(CudaContextPtr c, int x_size, int d_size)
    : PulsedRPUDeviceCudaBase<T>(c, x_size, d_size){};

template <typename T> void PulsedRPUDeviceCuda<T>::initialize() {

  dev_4params_ = RPU::make_unique<CudaArray<param_t>>(this->context_, 4 * this->size_);
  dev_decay_scale_ = nullptr;
  dev_diffusion_rate_ = nullptr; // on the fly
  dev_reset_bias_ = nullptr;
  dev_persistent_weights_ = nullptr;
  dev_neg_pulse_counter_ = nullptr;
  dev_pos_pulse_counter_ = nullptr;

  this->context_->synchronize();
};

template <typename T>
PulsedRPUDeviceCuda<T>::PulsedRPUDeviceCuda(const PulsedRPUDeviceCuda<T> &other)
    : PulsedRPUDeviceCudaBase<T>(other) {
  initialize();

  dev_4params_->assign(*other.dev_4params_);
  decay_scalar_ = other.decay_scalar_; reset_scalar_ = other.reset_scalar_;
  if (other.dev_decay_scale_) {
    dev_decay_scale_ = RPU::make_unique<CudaArray<T>>(this->context_, this->size_);
    dev_decay_scale_->assign(*other.dev_decay_scale_);
  }

  if (other.dev_diffusion_rate_ != nullptr) {
    dev_diffusion_rate_ = RPU::make_unique<CudaArray<T>>(this->context_, this->size_);
    dev_diffusion_rate_->assign(*other.dev_diffusion_rate_);
  }
  if (other.dev_reset_bias_ != nullptr) {
    dev_reset_bias_ = RPU::make_unique<CudaArray<T>>(this->context_, this->size_);
    dev_reset_bias_->assign(*other.dev_reset_bias_);
  }
  if (other.dev_persistent_weights_ != nullptr) {
    dev_persistent_weights_ = RPU::make_unique<CudaArray<T>>(this->context_, this->size_);
    dev_persistent_weights_->assign(*other.dev_persistent_weights_);
  }
  if (other.dev_neg_pulse_counter_ != nullptr) {
    dev_neg_pulse_counter_ = RPU::make_unique<CudaArray<uint64_t>>(this->context_, this->size_);
    dev_neg_pulse_counter_->assign(*other.dev_neg_pulse_counter_);
  }
  if (other.dev_pos_pulse_counter_ != nullptr) {
    dev_pos_pulse_counter_ = RPU::make_unique<CudaArray<uint64_t>>(this->context_, this->size_);
    dev_pos_pulse_counter_->assign(*other.dev_pos_pulse_counter_);
  }

  this->context_->synchronize();
};

template <typename T>
PulsedRPUDeviceCuda<T> &PulsedRPUDeviceCuda<T>::operator=(const PulsedRPUDeviceCuda<T> &other) {
  PulsedRPUDeviceCudaBase<T> tmp(other);
  swap(*this, tmp);
  return *this;
};

template <typename T> PulsedRPUDeviceCuda<T>::PulsedRPUDeviceCuda(PulsedRPUDeviceCuda<T> &&other) {
  *this = std::move(other);
};

template <typename T>
PulsedRPUDeviceCuda<T> &PulsedRPUDeviceCuda<T>::operator=(PulsedRPUDeviceCuda<T> &&other) {

  PulsedRPUDeviceCudaBase<T>::operator=(std::move(other));

  dev_4params_ = std::move(other.dev_4params_);
  dev_diffusion_rate_ = std::move(other.dev_diffusion_rate_);
  dev_reset_bias_ = std::move(other.dev_reset_bias_);
  dev_decay_scale_ = std::move(other.dev_decay_scale_);
  decay_scalar_ = other.decay_scalar_; reset_scalar_ = other.reset_scalar_;
  dev_persistent_weights_ = std::move(other.dev_persistent_weights_);
  dev_pos_pulse_counter_ = std::move(other.dev_pos_pulse_counter_);
  dev_neg_pulse_counter_ = std::move(other.dev_neg_pulse_counter_);
  return *this;
};

template <typename T>
void PulsedRPUDeviceCuda<T>::populateFrom(const AbstractRPUDevice<T> &rpu_device_in) {

  const auto &rpu_device = dynamic_cast<const PulsedRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("populateFrom expects PulsedRPUDevice.");
  }

  initialize();

  PulsedRPUDeviceCudaBase<T>::populateFrom(rpu_device_in);

  copyParametersFrom(rpu_device);
}

template <typename T>
void PulsedRPUDeviceCuda<T>::setDeviceParameterFrom(
    const AbstractRPUDevice<T> &rpu_device_in, T *dev_weights) {

  const auto &rpu_device = dynamic_cast<const PulsedRPUDevice<T> &>(rpu_device_in);
  if (&rpu_device == nullptr) {
    RPU_FATAL("setDeviceParameterFrom expects PulsedRPUDevice.");
  }

  PulsedRPUDeviceCudaBase<T>::setDeviceParameterFrom(rpu_device_in, dev_weights);

  // buffers are re-used, pulse counters are kept
  copyParametersFrom(rpu_device);
}

template <typename T>
void PulsedRPUDeviceCuda<T>::copyParametersFrom(const PulsedRPUDevice<T> &rpu_device) {

  int x_size = rpu_device.getXSize();
  int d_size = rpu_device.getDSize();
  int size = x_size * d_size;

  T *mn = rpu_device.getMinBound()[0];
  T *mx = rpu_device.getMaxBound()[0];
  T *su = rpu_device.getScaleUp()[0];
  T *sd = rpu_device.getScaleDown()[0];

  // Required update arrays retain the packed hot-path layout.
  std::vector<param_t> tmp(4 * size);
  for (int i = 0; i < d_size; ++i) {
    for (int j = 0; j < x_size; ++j) {
      const int l = i * x_size + j, k = j * (d_size * 4) + 4 * i;
      tmp[k] = mn[l]; tmp[k + 1] = sd[l]; tmp[k + 2] = mx[l]; tmp[k + 3] = su[l];
    }
  }
  dev_4params_->assign(tmp.data());
  auto copy_optional = [&](const HiddenField<T> &field, std::unique_ptr<CudaArray<T>> &target,
                           bool constant_supported, bool skip_zeros, T &scalar) {
    auto info = field.info();
    if (info.kind == HiddenStateKind::Forbidden) { target = nullptr; return; }
    scalar = info.value;
    if (info.kind == HiddenStateKind::Constant &&
        (constant_supported || (skip_zeros && info.value == (T)0))) {
      target = nullptr; return;
    }
    std::vector<T> host(size);
    for (int i = 0; i < d_size; ++i) {
      for (int j = 0; j < x_size; ++j) { host[j * d_size + i] = field.value(i * x_size + j); }
    }
    if (skip_zeros && std::all_of(host.begin(), host.end(), [](T x) { return x == (T)0; })) {
      target = nullptr; return;
    }
    if (!target) { target = RPU::make_unique<CudaArray<T>>(this->context_, size); }
    target->assign(host.data());
  };
  T ignored = (T)0;
  // Only the neutral decay constant uses the scalar kernel. Other imported
  // constants use the legacy dense arithmetic to retain exact rounding/signs.
  copy_optional(rpu_device.decayField(), dev_decay_scale_,
      rpu_device.decayField().info().value == (T)1, false, decay_scalar_);
  copy_optional(rpu_device.diffusionField(), dev_diffusion_rate_, false, true, ignored);
  copy_optional(rpu_device.resetField(), dev_reset_bias_, true, true, reset_scalar_);
  // Reset and legacy dense decay kernels accept a bias pointer. Keep a nonzero
  // scalar bias available to either allowed consumer, even when reset is forbidden.
  if (!dev_reset_bias_ && reset_scalar_ != (T)0 &&
      (!(getPar().forbidden_operations & 8) ||
       (dev_decay_scale_ && !(getPar().forbidden_operations & 1)))) {
    std::vector<T> host(size, reset_scalar_);
    dev_reset_bias_ = RPU::make_unique<CudaArray<T>>(this->context_, size);
    dev_reset_bias_->assign(host.data());
  }
  if (getPar().usesPersistentWeight()) {
    copy_optional(rpu_device.persistentField(), dev_persistent_weights_, false, false, ignored);
  } else { dev_persistent_weights_ = nullptr; }
  this->context_->synchronize();
}

template <typename T>
void PulsedRPUDeviceCuda<T>::dumpExtra(RPU::state_t &extra, const std::string prefix) {
  PulsedRPUDeviceCudaBase<T>::dumpExtra(extra, prefix);

  RPU::state_t state;

  RPU::insert(state, "dev_pos_pulse_counter", dev_pos_pulse_counter_);
  RPU::insert(state, "dev_neg_pulse_counter", dev_neg_pulse_counter_);

  RPU::insertWithPrefix(extra, state, prefix);
};

template <typename T>
void PulsedRPUDeviceCuda<T>::loadExtra(
    const RPU::state_t &extra, const std::string prefix, bool strict) {
  PulsedRPUDeviceCudaBase<T>::loadExtra(extra, prefix, strict);

  auto state = RPU::selectWithPrefix(extra, prefix);

  RPU::load(this->context_, state, "dev_pos_pulse_counter", dev_pos_pulse_counter_, strict);
  RPU::load(this->context_, state, "dev_neg_pulse_counter", dev_neg_pulse_counter_, strict);
};

template <typename T>
void PulsedRPUDeviceCuda<T>::applyWeightUpdate(T *weights, T *dw_and_current_weight_out) {

  if (getPar().usesPersistentWeight()) {
    RPU_FATAL("ApplyWeightUpdate is not supported with write_noise_std>0!");
  }
  RPU::math::elemaddcopysat<T>(
      this->context_, weights, dw_and_current_weight_out, this->size_,
      dev_4params_->getDataConst());
}

template <typename T>
void PulsedRPUDeviceCuda<T>::decayWeights(T *weights, T alpha, bool bias_no_decay) {
  getPar().checkOperation(1);

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  if (dev_decay_scale_) {
    RPU::math::elemscalealpha<T>(
        this->context_, w, bias_no_decay ? MAX(this->size_ - this->d_size_, 0) : this->size_,
        dev_decay_scale_->getData(), dev_4params_->getData(), alpha,
        dev_reset_bias_ ? dev_reset_bias_->getData() : nullptr);
  } else {
  RPU::math::elemdecay<T>(
      this->context_, w, bias_no_decay ? MAX(this->size_ - this->d_size_, 0) : this->size_,
      dev_decay_scale_ ? dev_decay_scale_->getData() : nullptr, dev_4params_->getData(),
      alpha, dev_reset_bias_ ? dev_reset_bias_->getData() : nullptr,
      decay_scalar_, reset_scalar_);
  }

  applyUpdateWriteNoise(weights);
}

template <typename T> void PulsedRPUDeviceCuda<T>::decayWeights(T *weights, bool bias_no_decay) {
  getPar().checkOperation(1);

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  if (dev_decay_scale_) {
    RPU::math::elemscale<T>(
        this->context_, w, bias_no_decay ? MAX(this->size_ - this->d_size_, 0) : this->size_,
        dev_decay_scale_->getData(), dev_4params_->getData(), dev_reset_bias_ ? dev_reset_bias_->getData() : nullptr);
  } else {
  RPU::math::elemdecay<T>(
      this->context_, w, bias_no_decay ? MAX(this->size_ - this->d_size_, 0) : this->size_,
      dev_decay_scale_ ? dev_decay_scale_->getData() : nullptr, dev_4params_->getData(),
      (T)1, dev_reset_bias_ ? dev_reset_bias_->getData() : nullptr,
      decay_scalar_, reset_scalar_);
  }

  applyUpdateWriteNoise(weights);
}

template <typename T>
void PulsedRPUDeviceCuda<T>::driftWeights(T *weights, T time_since_last_call) {
  getPar().checkOperation(4);

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  if (!this->wdrifter_cuda_) { return; }
  PulsedRPUDeviceCudaBase<T>::driftWeights(w, time_since_last_call);
  this->wdrifter_cuda_->saturate(w, dev_4params_->getData());

  applyUpdateWriteNoise(weights);
}

template <typename T> void PulsedRPUDeviceCuda<T>::diffuseWeights(T *weights) {
  getPar().checkOperation(2);

  if (dev_diffusion_rate_ == nullptr) {
    return; // no diffusion
  }

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  if (this->dev_diffusion_nrnd_ == nullptr) {
    this->initDiffusionRnd();
    this->rnd_context_->randNormal(
        this->dev_diffusion_nrnd_->getData(), this->dev_diffusion_nrnd_->getSize());
  }
  this->rnd_context_->synchronize();

  RPU::math::elemasb02<T>(
      this->context_, w, this->size_, this->dev_diffusion_nrnd_->getData(),
      dev_diffusion_rate_->getData(), dev_4params_->getData());

  this->rnd_context_->recordWaitEvent(this->context_->getStream());
  this->rnd_context_->randNormal(
      this->dev_diffusion_nrnd_->getData(), this->dev_diffusion_nrnd_->getSize());

  // Note: write noise will use the same rand to save memory. If
  // diffusion + writenoise is often needed one might want to add an
  // extra variable for the random numbers
  applyUpdateWriteNoise(weights);
}

template <typename T> void PulsedRPUDeviceCuda<T>::clipWeights(T *weights, T clip) {

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  RPU::math::elemsat<T>(this->context_, w, this->size_, dev_4params_->getData());
  if (clip >= (T)0.0) {
    RPU::math::aclip<T>(this->context_, w, this->size_, clip);
  }
  applyUpdateWriteNoise(weights);
}

template <typename T> std::vector<T> PulsedRPUDeviceCuda<T>::getHiddenWeights() const {
  std::vector<T> data;
  if (!getPar().usesPersistentWeight()) {
    return data;
  }
  int offset = 0;

  std::vector<T> w_vec(this->size_);
  data.resize(this->size_);
  if (dev_persistent_weights_) {
    dev_persistent_weights_->copyTo(w_vec.data());
    for (int i = 0; i < this->size_; i++) {
      // transpose d_size maj -> x_size maj
      data[offset + i] = w_vec[TRANSPOSE_X2D(i, this->x_size_, this->d_size_)];
    }
  }
  return data;
}

template <typename T> std::vector<uint64_t> PulsedRPUDeviceCuda<T>::getPulseCounters() const {
  std::vector<uint64_t> data;
  if (!dev_neg_pulse_counter_) {
    return data;
  }
  int offset = 0;

  std::vector<uint64_t> counter_vec(this->size_);
  data.resize(2 * this->size_);

  if (dev_pos_pulse_counter_ != nullptr) {
    dev_pos_pulse_counter_->copyTo(counter_vec.data());
    for (int i = 0; i < this->size_; i++) {
      // transpose d_size maj -> x_size maj
      data[offset + i] = counter_vec[TRANSPOSE_X2D(i, this->x_size_, this->d_size_)];
    }
  }
  offset = this->size_;
  if (dev_neg_pulse_counter_ != nullptr) {
    dev_neg_pulse_counter_->copyTo(counter_vec.data());
    for (int i = 0; i < this->size_; i++) {
      // transpose d_size maj -> x_size maj
      data[offset + i] = counter_vec[TRANSPOSE_X2D(i, this->x_size_, this->d_size_)];
    }
  }
  return data;
}

template <typename T> void PulsedRPUDeviceCuda<T>::applyUpdateWriteNoise(T *dev_weights) {

  const auto &par = getPar();

  if (!par.usesPersistentWeight() || !par.implementsWriteNoise()) {
    return;
  }

  // re-uses the diffusion rnd
  if (this->dev_diffusion_nrnd_ == nullptr) {
    this->initDiffusionRnd();
    this->rnd_context_->randNormal(
        this->dev_diffusion_nrnd_->getData(), this->dev_diffusion_nrnd_->getSize());
  }
  this->rnd_context_->synchronize();

  RPU::math::elemweightedsum<T, float>(
      this->context_, dev_weights, this->size_, dev_persistent_weights_->getData(), (T)1.0,
      this->dev_diffusion_nrnd_->getData(), par.write_noise_std);

  this->rnd_context_->recordWaitEvent(this->context_->getStream());
  this->rnd_context_->randNormal(
      this->dev_diffusion_nrnd_->getData(), this->dev_diffusion_nrnd_->getSize());
}

template <typename T>
void PulsedRPUDeviceCuda<T>::resetAt(T *dev_weights, const char *dev_non_zero_msk) {
  getPar().checkOperation(8);

  const auto &par = getPar();

  if (par.usesPersistentWeight()) {
    RPU_FATAL("ResetAt is not supported with write_noise_std>0!");
  }

  RPU::math::elemresetsatmsk<T>(
      this->context_, dev_weights, this->size_, dev_non_zero_msk,
      dev_reset_bias_ == nullptr ? nullptr : dev_reset_bias_->getDataConst(), par.reset_std,
      dev_4params_->getData());
}

template <typename T>
void PulsedRPUDeviceCuda<T>::resetCols(T *weights, int start_col, int n_cols_in, T reset_prob) {
  getPar().checkOperation(8);
  // col-major in CUDA.

  T *w = getPar().usesPersistentWeight() ? dev_persistent_weights_->getData() : weights;

  int n_cols = (n_cols_in >= 0) ? n_cols_in : this->x_size_;

  int n = n_cols * this->d_size_;
  int offset = start_col * this->d_size_;
  bool with_bias = dev_reset_bias_ != nullptr;
  bool with_flag = false;
  bool with_nrnd = false;

  if (getPar().reset_std > (T)0.0) {
    if (this->dev_reset_nrnd_ == nullptr) {
      this->initResetRnd();
    }
    this->rnd_context_->randNormal(
        this->dev_reset_nrnd_->getData(), n_cols * this->d_size_, 0.0, getPar().reset_std);
    with_nrnd = true;
  }
  if (reset_prob < (T)1.0) {
    if (this->dev_reset_flag_ == nullptr) {
      this->initResetRnd();
    }
    this->rnd_context_->randUniform(this->dev_reset_flag_->getData(), n_cols * this->d_size_);
    with_flag = true;
  }
  if (with_flag || with_nrnd) {
    this->context_->recordWaitEvent(this->rnd_context_->getStream());
  }

  if (n >= this->size_) {
    // reset whole matrix
    RPU::math::elemresetsat<T>(
        this->context_, w, this->size_, with_bias ? dev_reset_bias_->getDataConst() : nullptr,
        with_nrnd ? this->dev_reset_nrnd_->getDataConst() : nullptr,
        with_flag ? this->dev_reset_flag_->getDataConst() : nullptr, reset_prob,
        dev_4params_->getData());

  } else if (offset + n <= this->size_) {
    // one pass enough
    RPU::math::elemresetsat<T>(
        this->context_, w + offset, n,
        with_bias ? dev_reset_bias_->getDataConst() + offset : nullptr,
        with_nrnd ? this->dev_reset_nrnd_->getDataConst() : nullptr,
        with_flag ? this->dev_reset_flag_->getDataConst() : nullptr, reset_prob,
        dev_4params_->getData() + 4 * offset);
  } else {
    // two passes
    int m = this->size_ - offset;

    RPU::math::elemresetsat<T>(
        this->context_, w + offset, m,
        with_bias ? dev_reset_bias_->getDataConst() + offset : nullptr,
        with_nrnd ? this->dev_reset_nrnd_->getDataConst() : nullptr,
        with_flag ? this->dev_reset_flag_->getDataConst() : nullptr, reset_prob,
        dev_4params_->getData() + 4 * offset);

    RPU::math::elemresetsat<T>(
        this->context_, w, n - m, with_bias ? dev_reset_bias_->getDataConst() : nullptr,
        with_nrnd ? this->dev_reset_nrnd_->getDataConst() + m : nullptr,
        with_flag ? this->dev_reset_flag_->getDataConst() + m : nullptr, reset_prob,
        dev_4params_->getData());
  }
  applyUpdateWriteNoise(weights);
}

template <typename T> uint64_t *PulsedRPUDeviceCuda<T>::getNegPulseCountData() {
  if (dev_neg_pulse_counter_ == nullptr) {
    dev_neg_pulse_counter_ = RPU::make_unique<CudaArray<uint64_t>>(this->context_, this->size_);
    dev_neg_pulse_counter_->setConst(0);
  }
  return dev_neg_pulse_counter_->getData();
}

template <typename T> uint64_t *PulsedRPUDeviceCuda<T>::getPosPulseCountData() {
  if (dev_pos_pulse_counter_ == nullptr) {
    dev_pos_pulse_counter_ = RPU::make_unique<CudaArray<uint64_t>>(this->context_, this->size_);
    dev_pos_pulse_counter_->setConst(0);
  }
  return dev_pos_pulse_counter_->getData();
}

template <typename T>
void PulsedRPUDeviceCuda<T>::runUpdateKernel(
    pwukp_t<T> kpars,
    CudaContextPtr c,
    T *dev_weights,
    int m_batch,
    const BitLineMaker<T> *blm,
    const PulsedUpdateMetaParameter<T> &up,
    const T lr,
    CudaRandomState *dev_states,
    int one_sided,
    uint32_t *x_counts_chunk,
    uint32_t *d_counts_chunk,
    const ChoppedWeightOutput<T> *cwo) {

  if (this->getPar().count_pulses) {
    PWUKernelParameterPulseCounter<T> pulse_counter(
        c, this->x_size_, this->d_size_, m_batch, kpars->getnK32(), kpars->getUseBo64(),
        kpars->getOutTrans(), up, "PulseCounter");
    pulse_counter.run(
        c->getStream(), nullptr, m_batch, blm, this, up, nullptr, one_sided, x_counts_chunk,
        d_counts_chunk);
  }

  kpars->run(
      c->getStream(), dev_weights, m_batch, blm, this, up, dev_states, one_sided, x_counts_chunk,
      d_counts_chunk, cwo);
}

/*********************************************************************************/
/* infinite granularity update — default (ConstantStep) */

template <typename T>
void PulsedRPUDeviceCuda<T>::doInfiniteGranularityUpdate(
    T *dev_weights, const T *grad_matrix, CudaRandomState *dev_states) {
  UNUSED(dev_weights);
  UNUSED(grad_matrix);
  UNUSED(dev_states);
  RPU_FATAL("Infinite granularity update not available for this device!");
}

template class PulsedRPUDeviceCuda<float>;
#ifdef RPU_USE_DOUBLE
template class PulsedRPUDeviceCuda<double>;
#endif
#ifdef RPU_USE_FP16
template class PulsedRPUDeviceCuda<half_t>;
#endif

} // namespace RPU
