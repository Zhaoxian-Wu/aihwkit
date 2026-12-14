/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#pragma once

#include "cuda_math_util.h"
#include "cuda_util.h"
#include "maximizer.h"
#include "noise_manager.h"
#include "per_vector_read.h"
#include "rpu_pulsed.h"

namespace RPU {

template <typename T> class ForwardBackwardPassIOManagedCuda;

template <typename T> class InputOutputManager {

public:
  explicit InputOutputManager(CudaContextPtr c, int in_size, int out_size);
  ~InputOutputManager();

  /* Note the in_size is usually fixed to that given during
     instantiation. However, for some configuration (no noise
     managment / no bound management) it can be given as
     input. Otherwise a change will result in an error.*/

  template <typename InputIteratorT>
  void initWithInput(
      InputIteratorT dev_input,
      const IOMetaParameter<T> &io,
      const int in_size,
      const int m_batch = 1,
      const bool trans = false,
      const T add_out_scale = 1.0,
      const bool is_test = false,
      T *input_scratch = nullptr,
      T *output_scratch = nullptr,
      const T *shared_abs_max = nullptr,
      bool fused_abs_max = false);

  template <typename InputIteratorT>
  void applyToInput(InputIteratorT dev_input);

  PerVectorReadPreparation<T> prepareBatchedPerVectorInput(const T *dev_input);
  void applyBatchedPerVectorInput(
      const T *dev_input, bool shared_dac, bool prepared, PerVectorReadDac<T> *deferred = nullptr);
  const T *getAbsMaxScale() const {
    return shared_abs_max_ ? shared_abs_max_ : noise_manager_->getScaleValues();
  }
  void setBatchedReadRounds(int rounds) { bound_management_round_ = rounds; }
  void setBatchedReadRoundsFromCompletion() { rounds_from_completion_ = true; }

  template <typename OutputIteratorT>
  bool applyToOutput(
      OutputIteratorT dev_output, const bool trans = false, const bool with_out_noise = true,
      const int *full_product_required = nullptr);

  // The caller clears pending on the same stream before the batched round.
  void applyPerVectorOutput(
      bool trans, bool with_out_noise, int *pending, T *output,
      PerVectorReadFinish<T> *deferred = nullptr, PerVectorReadAdc<T> *deferred_adc = nullptr,
      const int *full_product_required = nullptr);

  // only valid after init
  inline T *getInBuffer() const { return temp_input_applied_; };
  inline T *getOutBuffer() const { return temp_output_applied_; };

  // careful, no checks, mem not owned or deleted!
  inline void setInBuffer(T *in_buffer) { temp_input_applied_ = in_buffer; };
  inline void setOutBuffer(T *out_buffer) { temp_output_applied_ = out_buffer; };

  // needs to be called at end to release buffer
  void releaseBuffer();

  // for testing
  void copyTempArrayToHost(T *host_array) {
    CudaArray<T> tmp(
        context_, RPU::cuda::checkedPositiveProduct(getMBatch(), getInSize(), "input buffer"));
    tmp.assignFromDevice(getInBuffer());
    tmp.copyTo(host_array);
    context_->synchronize();
  }
  void copyExceededArrayToHost(int *host_array) { dev_bound_exceeded_->copyTo(host_array); }

  bool
  applyToOutputInPlace(T *dev_output, const bool trans = false, const bool with_out_noise = true) {
    RPU::math::copyWithIterator(
        context_, getOutBuffer(), dev_output,
        RPU::cuda::checkedPositiveProduct(getMBatch(), getOutSize(), "output buffer"));
    return applyToOutput(dev_output, trans, with_out_noise);
  }
  void dumpExtra(RPU::state_t &extra, const std::string prefix);
  void loadExtra(const RPU::state_t &extra, const std::string prefix, bool strict);

  NoiseManager<T> *getNM() { return &*noise_manager_; };

  inline int getInSize() const { return temp_in_size_; };
  inline int getOutSize() const { return out_size_; };
  inline bool getInTrans() const { return temp_trans_; };
  inline int getMBatch() const { return temp_m_batch_; };
  inline T getOutScale() const { return temp_out_scale_; };
  inline CudaContextPtr getContext() const { return context_; };
  inline int getInBlocks() const {
    return MIN(context_->getNBlocks(temp_in_size_, nthreads_), nblocks_batch_max_);
  };
  inline int getInBlocksBatch(int m_batch) const {
    return MIN(
        nblocks_batch_max_,
        this->context_->getNBlocks(
            RPU::cuda::checkedPositiveProduct(temp_in_size_, m_batch, "input MVM"), nthreads_));
  };
  inline int getOutBlocks() const {
    return MIN(context_->getNBlocks(out_size_, nthreads_), nblocks_batch_max_);
  };
  inline int getOutBlocksBatch(int m_batch) const {
    return MIN(
        nblocks_batch_max_,
        this->context_->getNBlocks(
            RPU::cuda::checkedPositiveProduct(out_size_, m_batch, "output MVM"), nthreads_));
  };
  inline int getNThreads() const { return nthreads_; };
  inline const IOMetaParameter<T> &getIO() const { return *io_; };

private:
  friend class ForwardBackwardPassIOManagedCuda<T>;

  // Bind a dense destination that remains valid throughout this read's retries.
  void setPerVectorOutput(const T *input, const T *weights, T *output);
  bool needsFullProduct() const { return *h_exceeded_ < 0; }
  int getPendingBmVectors() const { return *h_exceeded_; }

  void applyOutputWeightNoise(const bool out_trans);
  void applyOutputNonIdealities(const T *dev_weights, const bool out_trans);
  void applyOutputPCMReadNoise(const T *dev_weights, const bool out_trans);
  void applyIrDrop(const T *dev_weights, const bool out_trans);
  void initializeBatchBuffer(int m_batch);
  void setInSize(int in_size);
  void setOutSize(int out_size);

  template <typename InputIteratorT>
  void advanceBoundManagement(InputIteratorT dev_input);
  PerVectorReadPreparation<T> perVectorReadPreparation() const;
  PerVectorReadDac<T> perVectorDac();

  template <typename InputIteratorT>
  void applyPerVectorDac(InputIteratorT dev_input, bool skip_dac);

  template <typename InputIteratorT>
  void applyToInputWithBoundManagement(InputIteratorT dev_input, bool prepare_only);

  template <typename OutputIteratorT>
  bool applyToOutputWithBoundManagement(
      OutputIteratorT dev_output, const bool trans, const bool with_out_noise,
      const int *full_product_required);

  CudaContextPtr context_ = nullptr;
  int in_size_ = 0;
  int out_size_ = 0;
  std::unique_ptr<NoiseManager<T>> noise_manager_ = nullptr;
  std::unique_ptr<Maximizer<T>> output_maximizer_ = nullptr;

  int buffer_m_batch_ = 0;
  int temp_m_batch_ = 0;
  bool temp_trans_ = false;
  T temp_out_scale_ = 1.0;
  bool temp_is_test_ = false;
  int temp_in_size_ = 0;

  T reduction_due_to_bound_management_ = 0;
  T bound_management_factor_ = 2.0;
  int bound_management_round_ = 0;
  bool rounds_from_completion_ = false;
  bool per_vector_bm_ = false;
  int per_vector_buffer_batch_ = 0;
  // Transient read state. Status: 0 active, 1 success, 2 factor limit, 3 resolution limit.
  std::unique_ptr<CudaArray<T>> dev_bm_gain_ = nullptr;
  std::unique_ptr<CudaArray<T>> dev_bm_output_ = nullptr;
  T *bm_direct_output_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_bm_status_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_bm_failures_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_bm_completion_round_ = nullptr;
  int *h_exceeded_ = nullptr;

  int nthreads_ = 0;
  int nblocks_batch_max_ = 0;

  const IOMetaParameter<T> *io_;
  T *temp_input_applied_ = nullptr;
  T *temp_output_applied_ = nullptr;
  bool external_scratch_ = false;
  const T *shared_abs_max_ = nullptr;

  std::unique_ptr<CudaArray<T>> dev_scale_values_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_bound_exceeded_ = nullptr;
  std::unique_ptr<CudaArray<int>> dev_any_exceeded_ = nullptr;
};

} // namespace RPU
