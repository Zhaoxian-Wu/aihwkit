/**
 * (C) Copyright 2026 IBM. All Rights Reserved.
 *
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 */

#include "maximizer.h"

#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <iostream>
#include <limits>
#include <memory>
#include <random>

#include "cuda_math_util.h"
#include "cuda_util.h"
#include "io_iterator.h"
#include "sout_prepared_head.h"
#include "rpu_cub.h"

namespace RPU {

// For scalar mapping, RN division by a positive scale and RN multiplication
// by abs(mapping) are monotone on abs(error). Keep both rounded operations;
// select max(abs(error)) first, then apply those same operations once per row.
__global__ void kernelPreparedHeadScalarMaximum(float *values, SoutPreparedHeadView view) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < view.batch) {
    values[row] = view.active[row]
        ? fabsf(preparedHeadValue(values[row], view.scales[row], true, fabsf(view.mapping[0])))
        : 0.0f;
  }
}

cudaError_t reducePreparedHead(
    void *temporary, size_t &bytes, const SoutPreparedHeadView &view,
    float *output, const uint64_t *offsets, cudaStream_t stream) {
  if (view.channels == 1) {
    const auto status = RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
        temporary, bytes, view.errors, output, static_cast<int>(view.batch),
        offsets, offsets+1, CustomMaxAbs{}, 0.0f, stream);
    if (temporary && status == cudaSuccess) {
      kernelPreparedHeadScalarMaximum<<<(view.batch+255)/256, 256, 0, stream>>>(output, view);
      return cudaPeekAtLastError();
    }
    return status;
  }
  return RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
      temporary, bytes, SoutPreparedHeadSegmentIterator(view), output,
      static_cast<int>(view.batch), offsets, offsets+1, CustomMaxAbs{}, 0.0f, stream);
}


namespace {
template <typename T> __forceinline__ __device__ T atomicMaxFP(T *addr, T value);

template <> __forceinline__ __device__ float atomicMaxFP(float *addr, float value) {
  int *address_as_i = (int *)addr;
  int old = *address_as_i, assumed;
  do {
    assumed = old;
    old =
        ::atomicCAS(address_as_i, assumed, __float_as_int(::fmaxf(value, __int_as_float(assumed))));
  } while (assumed != old);
  return __int_as_float(old);
}

#ifdef RPU_USE_DOUBLE
template <> __forceinline__ __device__ double atomicMaxFP(double *addr, double value) {
  longlong *address_as_i = (longlong *)addr;
  longlong old = *address_as_i, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(
        address_as_i, assumed, __double_as_longlong(::fmaxf(value, __longlong_as_double(assumed))));
  } while (assumed != old);
  return __longlong_as_double(old);
}
#endif

#ifdef RPU_USE_FP16
#ifdef RPU_BFLOAT_AS_FP16
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  short *address_as_i = (short *)addr;
  short old = *address_as_i, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(
        address_as_i, assumed, __bfloat16_as_short(::fmaxf(value, __short_as_bfloat16(assumed))));
  } while (assumed != old);
  return __short_as_bfloat16(old);
}
#else
template <> __forceinline__ __device__ half_t atomicMaxFP(half_t *addr, half_t value) {
  short *address_as_i = (short *)addr;
  short old = *address_as_i, assumed;
  do {
    assumed = old;
    old = ::atomicCAS(
        address_as_i, assumed, __half_as_short(::fmaxf(value, __short_as_half(assumed))));
  } while (assumed != old);
  return __short_as_half(old);
}
#endif
#endif
} // namespace

template <typename InputIteratorT, typename T, bool abs_if = true>
__global__ void kernelMaximizeBatchTrans(
    InputIteratorT input,
    const size_t total_size_in,
    const size_t m_batch,
    T *max_values,
    T *max_values0,
    const T min_value) {

  // -- only use this version if m_batch < blockDim.x !!!
  // -- probably: strided version would be faster...

  size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) +
               static_cast<size_t>(threadIdx.x);
  extern __shared__ float
      block_max_values[]; // assumes that shared is of size nthreads*sizeof(float)

  const size_t size = total_size_in;
  block_max_values[threadIdx.x] = (float)min_value;
  __syncthreads();

  if (tid < m_batch) {
    max_values0[tid] = min_value;
  }

  if (tid < size) {

    T value = (T)input[tid];
    size_t midx = tid % m_batch;

    if (abs_if) {
      value = (value >= (T)0.0) ? value : -value;
    }

    atomicMaxFP(&(block_max_values[midx]), (float)value);
  }
  __syncthreads();

  size_t bidx = threadIdx.x;
  if (bidx < m_batch) {
    atomicMaxFP(&(max_values[bidx]), (T)block_max_values[bidx]);
  }
}

template <typename InputIteratorT, typename T, bool abs_if = true>
__global__ void kernelMaximizeBatchTrans_LargeBatch(
    InputIteratorT input,
    const size_t total_size_in,
    const size_t m_batch,
    T *max_values,
    T *max_values0,
    const T min_value) {

  // -- use this version if m_batch >= blockDim.x
  // -- just uses atomic on global memory

  size_t tid = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) +
               static_cast<size_t>(threadIdx.x);

  const size_t size = total_size_in;
  if (tid < m_batch) {
    max_values0[tid] = min_value;
  }

  if (tid < size) {

    T value = input[tid];

    size_t midx = tid % m_batch;

    if (abs_if) {
      value = (value >= (T)0.0) ? value : -value;
    }

    atomicMaxFP(&max_values[midx], value);
  }
}

template <typename T> struct IndexReader {
  __host__ __device__ IndexReader(T *data_in) { data = data_in; }
  __host__ __device__ __forceinline__ T operator()(const uint64_t &idx) const {
    return (idx > 0) ? data[idx - 1] : (T)0.0;
  }

  __host__ __device__ __forceinline__ void setData(T *data_in) { data = data_in; }

  T *data;
};

template <typename T> struct BatchTransposer {
  __host__ __device__ BatchTransposer(T *data_in, size_t size_in, size_t m_batch_in) {
    m_batch = m_batch_in;
    size = size_in;
    data = data_in;
  }
  __host__ __device__ __forceinline__ T operator()(const uint64_t &idx) const {
    return data[(idx / size) + (idx % size) * m_batch];
  }

  __host__ __device__ __forceinline__ void
  setSizeAndBatch(size_t size_in, size_t m_batch_in) {
    m_batch = m_batch_in;
    size = size_in;
  }

  __host__ __device__ __forceinline__ void setData(T *data_in) { data = data_in; }

  T *data;
  size_t size;
  size_t m_batch;
};

namespace test_helper {

template <typename T>
void debugMaxBatched(const T *indata, int size, int m_batch, bool trans, T *max_values) {

  const size_t total_size =
      RPU::cuda::checkedPositiveProduct(size, m_batch, "debug maximizer input");
  const size_t input_size = RPU::cuda::checkedPositiveSize(size, "debug maximizer size");
  const size_t offset_count =
      RPU::cuda::checkedPositiveSize(m_batch, "debug maximizer batch") + 1;
  uint64_t *offsets = new uint64_t[offset_count];

  for (size_t i = 0; i < offset_count; i++) {
    offsets[i] = static_cast<uint64_t>(i * input_size);
  }
  auto c_container = CudaContext(-1, false);
  CudaContextPtr c = &c_container;
  CudaArray<T> dev_in(c, total_size, indata);
  CudaArray<T> dev_max_values(c, m_batch);
  dev_max_values.setConst(0);
  CudaArray<T> dev_max_values0(c, m_batch);

  CudaArray<uint64_t> dev_offsets(c, offset_count, offsets);

  CUDA_CALL(cudaPeekAtLastError());
  CUDA_CALL(cudaDeviceSynchronize());

  // test transform input iterator
  uint64_t *tmp = new uint64_t[total_size];
  for (size_t i = 0; i < total_size; i++) {
    tmp[i] = i + 1;
  }
  CudaArray<uint64_t> dev_in_index(c, total_size, tmp);
  CUDA_CALL(cudaDeviceSynchronize());

  IndexReader<T> idx_reader(dev_in.getData());
  RPU_CUB_NS_QUALIFIER TransformInputIterator<T, IndexReader<T>, uint64_t *> in_itr(
      dev_in_index.getData(), idx_reader);

  RPU_CUB_NS_QUALIFIER CountingInputIterator<uint64_t> index(0);
  BatchTransposer<T> batch_transposer(dev_in.getData(), input_size, m_batch);
  RPU_CUB_NS_QUALIFIER
  TransformInputIterator<T, BatchTransposer<T>, RPU_CUB_NS_QUALIFIER CountingInputIterator<uint64_t>>
      in_trans_itr(index, batch_transposer);

  IndexReader<uint64_t> idx_reader_host(tmp);
  RPU_CUB_NS_QUALIFIER TransformInputIterator<uint64_t, IndexReader<uint64_t>, uint64_t *> test_host(
      tmp, idx_reader_host);
  std::cout << test_host[0] << std::endl;

  CustomMaxAbs max_abs;
  // Determine temporary device storage requirements
  void *d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
      d_temp_storage, temp_storage_bytes, in_itr, dev_max_values.getData(), m_batch,
      dev_offsets.getData(), dev_offsets.getData() + 1, max_abs, (T)0.0, c->getStream());
  // Allocate temporary storage
  cudaMalloc(&d_temp_storage, temp_storage_bytes);
  CUDA_CALL(cudaDeviceSynchronize());

  int nthreads = c->getNThreads();
  int nblocks = c->getNBlocks(total_size, nthreads);
  cudaStream_t s = c->getStream();

  CUDA_TIMING_INIT;
  CUDA_TIMING_START(c);

  if (trans) {

    // this works, too, but has some performance hit, because of non-aligned memory reads
    // RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(d_temp_storage, temp_storage_bytes,
    // 				   in_trans_itr, dev_max_values.getData(),
    // 				   m_batch, dev_offsets.getData(),
    // 				   dev_offsets.getData()+1, max_abs,0,c.getStream());

    if (m_batch > nthreads) {
      kernelMaximizeBatchTrans_LargeBatch<<<nblocks, nthreads, 0, s>>>(
          in_itr, total_size, m_batch, dev_max_values.getData(), dev_max_values0.getData(),
          (T)0.0);

    } else {
      kernelMaximizeBatchTrans<<<nblocks, nthreads, nthreads * sizeof(float), s>>>(
          in_itr, total_size, m_batch, dev_max_values.getData(), dev_max_values0.getData(),
          (T)0.0);
    }

  } else {
    // only trans==false
    // Fast Segmented reduction (much faster than loop from outside)
    RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
        d_temp_storage, temp_storage_bytes, in_itr, dev_max_values.getData(), m_batch,
        dev_offsets.getData(), dev_offsets.getData() + 1, max_abs, (T)0.0, c->getStream());
  }

  CUDA_TIMING_STOP(c, "Max Batch");

  CUDA_CALL(cudaPeekAtLastError());
  CUDA_CALL(cudaDeviceSynchronize());
  dev_max_values.copyTo(max_values);
  CUDA_CALL(cudaDeviceSynchronize());
  cudaFree(d_temp_storage);
  delete[] offsets;
  delete[] tmp;
}
template void debugMaxBatched<float>(float const *, int, int, bool, float *);
#ifdef RPU_USE_DOUBLE
template void debugMaxBatched<double>(double const *, int, int, bool, double *);
#endif
#ifdef RPU_USE_FP16
template void debugMaxBatched<half_t>(half_t const *, int, int, bool, half_t *);
#endif

} // namespace test_helper

/****************************************************************************************************************/
/* MAXIMIZER */
/******************************************************************************************************************/
#define LAUNCH_MAX_KERNEL(KNAME, SHARED_MEM, ARGS)                                                 \
  if (abs_if_) {                                                                                   \
    T min_value = 0.0;                                                                             \
    KNAME<InputIteratorT, T, true><<<nblocks, nthreads, SHARED_MEM, s>>> ARGS;                     \
  } else {                                                                                         \
    T min_value = std::numeric_limits<T>::lowest();                                                \
    KNAME<InputIteratorT, T, false><<<nblocks, nthreads, SHARED_MEM, s>>> ARGS;                    \
  }

template <typename T>
Maximizer<T>::Maximizer(CudaContextPtr c, int size, bool abs_if)
    : size_{RPU::cuda::checkedPositiveSize(size, "maximizer size")}, context_{c},
      buffer_m_batch_{0}, abs_if_{abs_if} {
  // initialize for m_batch=1
  dev_max_values_ = RPU::make_unique<CudaArray<T>>(context_, 1);
  size_t temp_storage_bytes = 0;
  if (abs_if_) {
    RPU_CUB_NS_QUALIFIER DeviceReduce::Reduce(
        nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(), size_,
        max_abs_op_, (T)0, context_->getStream());
  } else {
    RPU_CUB_NS_QUALIFIER DeviceReduce::Max(
        nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(), size_,
        context_->getStream());
  }

  dev_v_temp_storage_ = RPU::make_unique<CudaArray<char>>(context_, temp_storage_bytes);
}

template <typename T> void Maximizer<T>::initializeBatchBuffer(int m_batch) {

  if ((m_batch > 1) && (buffer_m_batch_ < m_batch)) {
    buffer_m_batch_ = m_batch;
    const size_t offset_count =
        RPU::cuda::checkedPositiveSize(m_batch, "maximizer batch buffer") + 1;

    dev_max_values_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_max_values0_ = RPU::make_unique<CudaArray<T>>(context_, m_batch);
    dev_max_values0_->setConst(abs_if_ ? (T)0.0 : std::numeric_limits<T>::lowest());

    uint64_t *offsets = new uint64_t[offset_count];

    // not trans
    for (size_t i = 0; i < offset_count; i++) {
      offsets[i] = static_cast<uint64_t>(i * size_);
    }

    dev_offsets_ = RPU::make_unique<CudaArray<uint64_t>>(context_, offset_count, offsets);

    size_t temp_storage_bytes = 0;
    if (abs_if_) {
      RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
          nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(),
          m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, max_abs_op_, (T)0.0,
          context_->getStream());
    } else {
      RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Max(
          nullptr, temp_storage_bytes, dev_max_values_->getData(), dev_max_values_->getData(),
          m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, context_->getStream());
    }
    dev_m_temp_storage_ = RPU::make_unique<CudaArray<char>>(context_, temp_storage_bytes);

    context_->synchronize();
    delete[] offsets;
  }
}

template <typename T> void Maximizer<T>::setZeroBelow(T thres) {
  RPU::math::elemsetbelowzero(
      context_, dev_max_values_->getData(), dev_max_values_->getSize(), (T)thres);
}

template <typename T> void Maximizer<T>::saturateAbove(T thres) {
  RPU::math::elemmin(context_, dev_max_values_->getData(), dev_max_values_->getSize(), (T)thres);
}

template <typename T>
template <typename InputIteratorT>
void Maximizer<T>::compute(InputIteratorT dev_input, int m_batch, bool trans) {

  // does not check for positive m_batch!
  cudaStream_t s = context_->getStream();

  if (m_batch == 1) {
    size_t ssz = dev_v_temp_storage_->getSize();
    if (abs_if_) {
      RPU_CUB_NS_QUALIFIER DeviceReduce::Reduce(
          (void *)dev_v_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(), size_,
          max_abs_op_, (T)0, s);
    } else {
      RPU_CUB_NS_QUALIFIER DeviceReduce::Max(
          (void *)dev_v_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(), size_,
          s);
    }

  } else {

    if (buffer_m_batch_ < m_batch) {
      this->initializeBatchBuffer(m_batch);
    }

    if constexpr (std::is_same<T, float>::value &&
                  std::is_same<InputIteratorT, const float *>::value) {
      if (abs_if_ && !trans) {
        SoutPreparedHeadView prepared;
        const int scoped = queryPreparedHead(dev_input, size_, m_batch,
            reinterpret_cast<void *>(s), 1, &prepared);
        if (scoped < 0) {
          RPU_FATAL("Prepared head absmax input identity changed");
        }
        if (scoped > 0) {
          // The adapter requires all prepared values finite. Thus max(abs(x))
          // has the same result even if iterator loading changes CUB's tree.
          size_t required = 0;
          CUDA_CALL((reducePreparedHead(nullptr, required, prepared,
              dev_max_values_->getData(), dev_offsets_->getData(), s)));
          if (required > dev_m_temp_storage_->getSize()) {
            dev_m_temp_storage_ = RPU::make_unique<CudaArray<char>>(context_, required);
          }
          size_t available = dev_m_temp_storage_->getSize();
          CUDA_CALL((reducePreparedHead(dev_m_temp_storage_->getData(), available, prepared,
              dev_max_values_->getData(), dev_offsets_->getData(), s)));
          return;
        }
        // The opt-in adapter must prove exact +zero/positive-onehot inputs.
        // Allocation and the caller's threshold/EMA processing stay unchanged.
        using ScopedAbsMax = int (*)(float *, const float *, size_t, size_t, bool, void *);
        static auto scoped_absmax = reinterpret_cast<ScopedAbsMax>(
            dlsym(RTLD_DEFAULT, "sout_scoped_absmax"));
        const int result = scoped_absmax ? scoped_absmax(
            dev_max_values_->getData(), dev_input, size_, m_batch, trans,
            reinterpret_cast<void *>(s)) : 0;
        if (result < 0) {
          RPU_FATAL("Experimental scoped absmax failed");
        }
        if (result > 0) {
          return;
        }
      }
    }

    if (trans) {

      std::swap(dev_max_values_, dev_max_values0_);
      int nthreads = context_->getNThreads();
      (void)RPU::cuda::checkedPositiveSize(m_batch, "maximizer batch");
      size_t n = RPU::cuda::checkedSizeProduct(size_, m_batch, "maximizer input");
      int nblocks = context_->getNBlocks(n, nthreads);
      if (m_batch <= nthreads) {
        int shared_mem = nthreads * sizeof(float);
        LAUNCH_MAX_KERNEL(
            kernelMaximizeBatchTrans, shared_mem,
            (dev_input, n, m_batch, dev_max_values_->getData(), dev_max_values0_->getData(),
             min_value));

      } else {
        // simple atomic global memory version
        LAUNCH_MAX_KERNEL(
            kernelMaximizeBatchTrans_LargeBatch, 0,
            (dev_input, n, m_batch, dev_max_values_->getData(), dev_max_values0_->getData(),
             min_value));
      }

    } else {

      // Fast Segmented reduction (much faster than loop from outside)
      size_t ssz = dev_m_temp_storage_->getSize();
      if (abs_if_) {
        RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(
            (void *)dev_m_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(),
            m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, max_abs_op_, (T)0.0, s);
      } else {
        RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Max(
            (void *)dev_m_temp_storage_->getData(), ssz, dev_input, dev_max_values_->getData(),
            m_batch, dev_offsets_->getData(), dev_offsets_->getData() + 1, s);
      }
    }
  }
}


// Exactly the same CUB reduction as the actual prepared/original NM branches.
extern "C" int sout_prepared_head_max_probe_v14(
    void *temporary, size_t *bytes, int prepared, const float *input,
    const SoutPreparedHeadView *view, float *output, const uint64_t *offsets,
    void *stream_pointer) {
  const auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (!bytes || !view || view->batch > INT_MAX) {
    return cudaErrorInvalidValue;
  }
  if (prepared) {
    return reducePreparedHead(temporary, *bytes, *view, output, offsets, stream);
  }
  return RPU_CUB_NS_QUALIFIER DeviceSegmentedReduce::Reduce(temporary, *bytes,
      input, output, static_cast<int>(view->batch), offsets, offsets+1,
      CustomMaxAbs{}, 0.0f, stream);
}

#define ARGS1 , int, bool

template class Maximizer<float>;
RPU_GEN_IITER_TEMPLATES(float, void, Maximizer<float>::compute, ARGS1);
template void Maximizer<float>::compute(NegateInputIterator<float> ARGS1);

#ifdef RPU_USE_DOUBLE
template class Maximizer<double>;
RPU_GEN_IITER_TEMPLATES(double, void, Maximizer<double>::compute, ARGS1);
template void Maximizer<double>::compute(NegateInputIterator<double> ARGS1);
#endif

#ifdef RPU_USE_FP16
template class Maximizer<half_t>;
RPU_GEN_IITER_TEMPLATES(half_t, void, Maximizer<half_t>::compute, ARGS1);
template void Maximizer<half_t>::compute(NegateInputIterator<half_t> ARGS1);
#endif

#undef RPU_MX_TEMPLATE
#undef LAUNCH_MAX_KERNEL
#undef ARGS1

} // namespace RPU
