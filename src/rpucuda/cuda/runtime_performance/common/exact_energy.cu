// Experimental internal FP32 backward helper, not a general autograd operator.
// Reuse ATen's exact TensorIterator reduction policy and reduction tree. Only
// replace the input load by an explicitly rounded square, saving its tensor.
#include <ATen/ATen.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace at::native {
struct SoutSquareSumOps {
  __device__ float reduce(float accumulator, float value, int64_t) const {
    return accumulator + __fmul_rn(value, value);
  }
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ float project(float value) const { return value; }
  __device__ float warp_shfl_down(float value, int offset) const {
    return WARP_SHFL_DOWN(value, offset);
  }
  __device__ float translate_idx(float value, int64_t) const { return value; }
};
}

namespace {
at::Tensor square_sum_cuda(const at::Tensor &input) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat &&
      input.is_contiguous() && input.numel() > 0 && input.dim() > 0,
      "Exact energy prototype requires nonempty contiguous CUDA FP32 input");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 16 == 0,
      "Input alignment must match the original freshly allocated square tensor");
  c10::cuda::CUDAGuard guard(input.device());
  auto output_shape = input.sizes().vec();
  output_shape.back() = 1;
  at::Tensor result = at::empty(output_shape, input.options());
  const int64_t axis = input.dim() - 1;
  const at::IntArrayRef dimensions(&axis, 1);
  auto iterator = at::native::make_reduction(
      "sout_exact_energy", result, input, dimensions, true, at::kFloat, at::kFloat);
  at::native::gpu_reduce_kernel<float, float, 4, 4>(
      iterator, at::native::SoutSquareSumOps{}, 0.0f);
  return result;
}
}

TORCH_LIBRARY(sout_exact_energy, module) {
  module.def("square_sum(Tensor input) -> Tensor");
}
TORCH_LIBRARY_IMPL(sout_exact_energy, CUDA, module) {
  module.impl("square_sum", &square_sum_cuda);
}
