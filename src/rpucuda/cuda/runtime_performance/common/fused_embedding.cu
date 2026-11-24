// Private research prototype. No trainer integration or AIHWKit source changes.
// Each logical thread retains the original per-chunk scalar cuRAND sequence.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstddef>

struct SoutEmbeddingIO {
  float input_bound, input_resolution, noise, output_bound;
  float output_resolution, output_scale;
  int test_negative;
};

__global__ void fused_embedding_prefix(
    float *output, const float *weights, const long long *ids,
    const float *mapping, int channels, size_t vocab, size_t width,
    size_t chunks, size_t chunk_size, size_t logical_threads,
    curandState *states, int *overflow, SoutEmbeddingIO io) {
  const size_t tid = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  const size_t elements = width*chunk_size;
  if (tid >= logical_threads || tid >= elements) return;
  curandState state;
  if (io.noise > 0.f) state = states[tid];
  bool clipped = false;
  for (size_t chunk=0; chunk<chunks; ++chunk) {
    for (size_t idx=tid; idx<elements; idx+=logical_threads) {
      const size_t row=idx/width, feature=idx-row*width;
      const long long id=ids[chunk*chunk_size+row];
      if (id<0 || static_cast<size_t>(id)>=vocab) {
        atomicOr(overflow,2);
        continue;
      }
      // Original positive one-hot preparation: 1*m, AbsMax=m, then DAC.
      const float scale=mapping[channels==1 ? 0 : id];
      float value=__fdiv_rn(scale, scale);
      if (io.input_resolution > 0.f) {
        value=__fmul_rn(io.input_resolution,
            rintf(__fdiv_rn(value,io.input_resolution)));
      }
      value=value>io.input_bound ? io.input_bound : value;
      value=value < -io.input_bound ? -io.input_bound : value;
      // This is the original validated sparse physical SGEMM's RN product.
      value=__fmul_rn(weights[feature*vocab+id],value);
      // Do not pre-scale the noise or reassociate this operation.
      if (io.noise > 0.f) value=__fmaf_rn(io.noise,curand_normal(&state),value);
      if (io.output_resolution > 0.f) {
        value=__fmul_rn(io.output_resolution,
            rintf(__fdiv_rn(value,io.output_resolution)));
      }
      if (value > io.output_bound) { value=io.output_bound; clipped=true; }
      if (value < -io.output_bound) {
        value=-io.output_bound;
        if (io.test_negative) clipped=true;
      }
      // Preserve two separate RN operations in native ADC output processing.
      value=__fmul_rn(value,scale);
      output[chunk*elements+idx]=__fmul_rn(value,io.output_scale);
    }
  }
  if (io.noise > 0.f) states[tid]=state;
  if (clipped) atomicOr(overflow,1);
}

extern "C" size_t sout_fused_embedding_state_bytes() { return sizeof(curandState); }
extern "C" int sout_fused_embedding_prefix(
    float *output, const float *weights, const long long *ids,
    const float *mapping, int channels, size_t vocab, size_t width,
    size_t chunks, size_t chunk_size, size_t logical_threads,
    void *states, int *overflow, SoutEmbeddingIO io, int physical_threads,
    void *stream_pointer) {
  if (!output || !weights || !ids || !mapping || !states || !overflow ||
      !vocab || !width || !chunks || chunk_size<2 || !logical_threads ||
      (channels!=1 && static_cast<size_t>(channels)!=vocab) ||
      physical_threads<32 || physical_threads>1024 ||
      logical_threads%physical_threads || io.input_bound!=1.f ||
      !std::isfinite(io.noise) || io.noise<0.f ||
      !std::isfinite(io.output_bound) || io.output_bound<=0.f ||
      !std::isfinite(io.output_scale)) return cudaErrorInvalidValue;
  const auto stream=reinterpret_cast<cudaStream_t>(stream_pointer);
  fused_embedding_prefix<<<logical_threads/physical_threads,physical_threads,0,stream>>>(
      output,weights,ids,mapping,channels,vocab,width,chunks,chunk_size,
      logical_threads,static_cast<curandState *>(states),overflow,io);
  return static_cast<int>(cudaGetLastError());
}
