/** (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 * Deterministic IO-manager regression driver, built by report/.../build_driver.py.
 */
#include "forward_backward_pass.h"
#include "io_manager.h"
#include "wide_io.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace RPU;

static void check(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

int run() {
  CudaContext context(0, false);
  InputOutputManager<float> iom(&context, 1, 1);
  IOMetaParameter<float> io;
  io.bound_management = BoundManagementType::Iterative;
  io.noise_management = NoiseManagementType::AbsMax;
  io.inp_res = io.out_res = io.out_noise = 0;
  io.out_bound = 1;
  const float inputs[] = {1, 1, 1};
  CudaArray<float> input(&context, 3, inputs), output(&context, 3);
  CudaArray<int> full_product_required(&context, 1);
  full_product_required.setConst(1);
  output.setConst(-99);
  iom.initWithInput(input.getDataConst(), io, 1, 3);
  // Row 0 passes once. Inject late clipping into it at round 10; row 1
  // really needs ten retries. Row 2 first fails at round 1, then succeeds.
  for (int round = 1; round <= 11; ++round) {
    iom.applyToInput(input.getDataConst());
    float raw[] = {round <= 9 ? .25f : 2.f, round <= 10 ? 2.f : .5f,
                   round == 1 ? 2.f : .375f};
    CUDA_CALL(cudaMemcpyAsync(iom.getOutBuffer(), raw, sizeof(raw), cudaMemcpyHostToDevice,
                              context.getStream()));
    if (round == 1) {
      check(!iom.applyToOutput(output.getData(), false, true, full_product_required.getDataConst()),
            "a rejected raw product completed the read");
      state_t rejected;
      iom.dumpExtra(rejected, "io");
      check(rejected.at("io.bm_status") == std::vector<double>({0, 0, 0}) &&
                rejected.at("io.bm_failures") == std::vector<double>({0, 0, 0}),
            "a rejected raw product changed retry state before the full product");
    }
    bool done = iom.applyToOutput(output.getData());
    check(done == (round == 11), "unexpected global termination");
    float published[3];
    output.copyTo(published);
    if (!done) {
      check(published[0] == -99, "an intermediate attempt was published");
    }
  }
  float published[3];
  output.copyTo(published);
  check(published[0] == .25f, "completed row overwritten by a later attempt");
  check(published[1] == 512.f, "difficult row has the wrong restored gain");
  check(published[2] == .75f, "one failure did not produce gain two");
  state_t state;
  iom.dumpExtra(state, "io");
  check(state.at("io.bm_gain") == std::vector<double>({1, 1024, 2}), "wrong gains");
  check(state.at("io.bm_failures") == std::vector<double>({0, 10, 1}), "wrong failures");
  check(state.at("io.bm_status") == std::vector<double>({1, 1, 1}), "wrong status");
  check(state.at("io.bm_completion_round") == std::vector<double>({1, 11, 2}),
        "wrong completion rounds");
  for (const auto &entry : state) {
    if (entry.first.find("io.bm_") == 0) {
      std::cout << entry.first << ':';
      for (double v : entry.second) { std::cout << ' ' << v; }
      std::cout << '\n';
    }
  }
  iom.releaseBuffer();
  std::cout << "PASS: completed vectors ignore injected late first hits\n";
  return 0;
}

static void checkLayouts() {
  for (bool in_trans : {false, true}) {
    for (bool out_trans : {false, true}) {
      CudaContext context(0, false);
      InputOutputManager<float> iom(&context, 2, 2);
      IOMetaParameter<float> io;
      io.bound_management = BoundManagementType::Iterative;
      io.noise_management = NoiseManagementType::AbsMax;
      io.inp_res = io.out_res = io.out_noise = 0;
      io.out_bound = 1;
      float x[6];
      for (int b = 0; b < 3; ++b) {
        x[in_trans ? b : b * 2] = 1;
        x[in_trans ? b + 3 : b * 2 + 1] = 0;
      }
      CudaArray<float> input(&context, 6, x), output(&context, 6);
      iom.initWithInput(input.getDataConst(), io, 2, 3, in_trans);
      for (int round = 1; round <= 3; ++round) {
        iom.applyToInput(input.getDataConst());
        float applied[6];
        iom.copyTempArrayToHost(applied);
        const float expected_input[] = {round == 1 ? 1.f : 0.f,
                                       round == 1 ? 1.f : round == 2 ? .5f : .25f,
                                       round == 1 ? 1.f : round == 2 ? .5f : 0.f};
        for (int b = 0; b < 3; ++b) {
          check(applied[in_trans ? b : b * 2] == expected_input[b],
                "wrong active input scale or completed row mask");
        }
        const float first[] = {.25f, round < 3 ? 2.f : .5f, round == 1 ? 2.f : .375f};
        float raw[6];
        for (int b = 0; b < 3; ++b) {
          raw[out_trans ? b : b * 2] = first[b];
          raw[out_trans ? b + 3 : b * 2 + 1] = first[b] / 2;
        }
        CUDA_CALL(cudaMemcpyAsync(iom.getOutBuffer(), raw, sizeof(raw), cudaMemcpyHostToDevice,
                                  context.getStream()));
        check(iom.applyToOutput(output.getData(), out_trans) == (round == 3),
              "wrong layout retry termination");
      }
      float y[6];
      output.copyTo(y);
      const float expected[] = {.25f, 2.f, .75f};
      for (int b = 0; b < 3; ++b) {
        check(y[out_trans ? b : b * 2] == expected[b], "wrong transposed frozen result");
        check(y[out_trans ? b + 3 : b * 2 + 1] == expected[b] / 2,
              "wrong transposed second coordinate");
      }
      iom.releaseBuffer();
    }
  }
  std::cout << "PASS: four independent native input/output layouts\n";
}

static void checkOverlappingForwardBuffers() {
  CudaContext context(0, false);
  InputOutputManager<float> iom(&context, 2, 2);
  ForwardBackwardPassIOManagedCuda<float> pass(&context, 2, 2);
  IOMetaParameter<float> io;
  io.bound_management = BoundManagementType::Iterative;
  io.noise_management = NoiseManagementType::AbsMax;
  io.inp_res = io.out_res = io.out_noise = 0;
  io.out_bound = 1;
  const float inputs[] = {1, -1, 1, 1, 0, 0};
  const float weights[] = {.75f, .25f, .75f, -.25f};
  CudaArray<float> input(&context, 6, inputs), output(&context, 6);
  CudaArray<float> weight_buffer(&context, 4, weights);
  pass.forwardMatrixIterator(
      weight_buffer.getData(), input.getDataConst(), 2, false, output.getData(), 2, false, 3,
      1.0f, iom, io, false);
  const auto expected = output.cpu();
  check(expected == std::vector<float>({0, .5f, 1.5f, 0, 0, 0}), "wrong dense forward");

  for (int input_offset : {0, 1}) {
    CudaArray<float> storage(&context, 7);
    auto *input_view = storage.getData() + input_offset;
    auto *output_view = storage.getData() + 1 - input_offset;
    CUDA_CALL(cudaMemcpyAsync(
        input_view, inputs, sizeof(inputs), cudaMemcpyHostToDevice, context.getStream()));
    pass.forwardMatrixIterator(
        weight_buffer.getData(), static_cast<const float *>(input_view), 2, false, output_view, 2,
        false, 3, 1.0f, iom, io, false);
    const auto actual = storage.cpu();
    check(std::equal(expected.begin(), expected.end(), actual.begin() + 1 - input_offset),
          "overlapping output changed a subsequent BM attempt");
  }
  std::cout << "PASS: overlapping dense buffers preserve per-vector BM results\n";
}

static void checkWideAdc(int batch, int out_size, bool noisy = true) {
  constexpr int in_size = 64;
  CudaContext context(0, false);
  InputOutputManager<float> iom(&context, in_size, out_size);
  ForwardBackwardPassIOManagedCuda<float> pass(&context, in_size, out_size);
  IOMetaParameter<float> io;
  io.bound_management = BoundManagementType::Iterative;
  io.noise_management = NoiseManagementType::AbsMax;
  io.inp_res = io.out_res = 1.0f / 126.0f;
  if (noisy) {
    io.inp_noise = .0125f;
    io.out_noise = .0175f;
    io.inp_sto_round = io.out_sto_round = true;
    io.w_noise_type = OutputWeightNoiseType::AdditiveConstant;
    io.w_noise = .025f;
  }
  io.out_bound = .5f;

  std::vector<float> x(batch * in_size), w(in_size * out_size, .125f);
  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i < in_size; ++i) {
      x[b * in_size + i] = b % 2 == 1 && i % 2 == 0 ? -1.f : 1.f;
    }
  }
  CudaArray<float> input(&context, x.size(), x.data());
  CudaArray<float> weights(&context, w.size(), w.data());
  CudaArray<float> dac(&context, x.size()), raw(&context, batch * out_size);
  CudaArray<float> output(&context, batch * out_size);
  CudaArray<float> squared(&context, x.size()), variance(&context, batch);
  CudaArray<int> pending(&context, 1);
  const size_t rng_size = static_cast<size_t>(context.getSMCount()) * context.maxThreadsPerBlock();
  auto *rng = context.getRandomStates(rng_size);
  std::vector<CudaRandomState> initial_rng(rng_size), expected_rng(rng_size), actual_rng(rng_size);
  const size_t rng_bytes = rng_size * sizeof(CudaRandomState);
  CUDA_CALL(cudaMemcpy(initial_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));

  auto read = [&](bool use_wide, bool use_scratch, bool fuse_adc, state_t &state) {
    iom.initWithInput(input.getDataConst(), io, in_size, batch, false, 1.f, false,
                      dac.getData(), raw.getData());
    int remaining = 1;
    for (int attempt = 0; remaining; ++attempt) {
      check(attempt < 32, "batched noisy read did not finish");
      pending.setConst(0);
      iom.applyToInput(input.getDataConst());
      PerVectorReadFinishGroup<float> finish{};
      WideAdcGroup adc{};
      const WeightNoiseScratch<float> scratch = use_scratch
          ? WeightNoiseScratch<float>{squared.getData(), variance.getData(), fuse_adc}
          : WeightNoiseScratch<float>{};
      pass.computePerVectorReadAttempt(
          weights.getData(), output.getData(), iom, false, pending.getData(), &finish.tiles[0],
          &adc.tiles[0], scratch);
      check(!!adc.tiles[0].weight_noise_variance == (noisy && fuse_adc && batch > 1),
            "unexpected weight noise fusion in the fixture");
      if (use_wide) {
        applyWideAdc(adc, 1, adc.tiles[0].blocks, context.getStream());
      } else {
        PerVectorReadAdcGroup<float> reference{};
        reference.tiles[0] = adc.tiles[0];
        applyPerVectorAdcGroup(reference, 1, reference.tiles[0].blocks, context.getStream());
      }
      finishPerVectorReadGroup(finish, 1, batch, context.getStream());
      pending.copyTo(&remaining);
    }
    iom.dumpExtra(state, "io");
    iom.releaseBuffer();
    const auto &failures = state.at("io.bm_failures");
    check(std::any_of(failures.begin(), failures.end(), [](double count) { return count > 0; }),
          "the ADC fixture did not exercise BM retries");
    return output.cpu();
  };

  state_t expected_state;
  const auto expected = read(false, false, false, expected_state);
  CUDA_CALL(cudaMemcpy(expected_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));
  for (bool fuse_adc : {false, true}) {
    CUDA_CALL(cudaMemcpy(rng, initial_rng.data(), rng_bytes, cudaMemcpyHostToDevice));
    state_t actual_state;
    const auto actual = read(true, noisy, fuse_adc, actual_state);
    CUDA_CALL(cudaMemcpy(actual_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));
    check(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0,
          "wide ADC changed the output");
    check(expected_state == actual_state, "wide ADC changed BM state");
    check(std::memcmp(expected_rng.data(), actual_rng.data(), rng_bytes) == 0,
          "wide ADC changed RNG state");
  }
  std::cout << "PASS: wide ADC matches output, BM and RNG bits at batch " << batch
            << ", output width " << out_size << ", noise " << noisy << '\n';
}

static void checkFusedRead64(
    bool backward, bool mapped = false, int chunks = 1, int bits = 7, int batch = 8192) {
  constexpr int width = fused_backward_read_width;
  CudaContext context(0, false);
  const size_t rng_count = static_cast<size_t>(context.getSMCount()) * context.maxThreadsPerBlock();
  if (rng_count * fused_backward_read_max_passes < width * batch) {
    return;
  }
  InputOutputManager<float> iom(&context, width, width);
  ForwardBackwardPassIOManagedCuda<float> pass(&context, width, width);
  IOMetaParameter<float> io;
  io.bound_management = BoundManagementType::Iterative;
  io.noise_management = NoiseManagementType::AbsMax;
  const float resolution_steps = (1 << bits) - 2;
  io.inp_res = 2.f / resolution_steps;
  io.out_res = 7.f / resolution_steps;
  io.out_bound = 3.5f;
  io.out_noise = backward ? .06f : .0182596948f;
  if (!backward) {
    int major = 0, minor = 0, patch = 0;
    cublasGetProperty(MAJOR_VERSION, &major);
    cublasGetProperty(MINOR_VERSION, &minor);
    cublasGetProperty(PATCH_LEVEL, &patch);
    if (major != 12 || minor != 8 || patch != 4) {
      return;
    }
    io.inp_noise = .0056875208f;
    io.w_noise_type = OutputWeightNoiseType::AdditiveConstant;
    io.w_noise = .008734093f;
  }
  io.max_bm_factor = 4;

  std::mt19937 generator(42617);
  std::normal_distribution<float> sample;
  std::vector<float> x(chunks * batch * width), w(width * width);
  std::generate(x.begin(), x.end(), [&] { return sample(generator); });
  std::generate(w.begin(), w.end(), [&] { return .36f * sample(generator); });
  std::vector<float> strided(mapped ? 2 * x.size() : 0, 0.0f);
  std::vector<float> mapping(mapped ? width : 0);
  if (mapped) {
    std::generate(mapping.begin(), mapping.end(), [&] { return .75f + .1f * sample(generator); });
    for (size_t i = 0; i < x.size(); ++i) {
      strided[2 * i] = x[i];
      x[i] *= mapping[i % width];
    }
  }
  CudaArray<float> input(&context, x.size(), x.data()), weights(&context, w.size(), w.data());
  std::unique_ptr<CudaArray<float>> unmapped, mapping_device;
  if (mapped) {
    unmapped = RPU::make_unique<CudaArray<float>>(&context, strided.size(), strided.data());
    mapping_device = RPU::make_unique<CudaArray<float>>(&context, mapping.size(), mapping.data());
  }
  CudaArray<float> dac(&context, x.size()), product(&context, x.size()), output(&context, x.size());
  CudaArray<int> pending(&context, 1);
  auto *rng = context.getRandomStates(rng_count);
  std::vector<CudaRandomState> initial_rng(rng_count), reference_rng(rng_count), actual_rng(rng_count);
  const size_t rng_bytes = rng_count * sizeof(CudaRandomState);
  CUDA_CALL(cudaMemcpy(initial_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));

  auto begin_read = [&](int start, bool fused_abs_max = false) {
    iom.initWithInput(input.getDataConst() + start, io, width, batch, false, 1.f, false,
                      dac.getData(), product.getData(), nullptr, fused_abs_max);
  };
  auto complete_read = [&](int start) {
    int remaining = 1;
    for (int round = 0; remaining; ++round) {
      check(round < 16, "unfused read did not finish");
      pending.setConst(0);
      iom.applyToInput(input.getDataConst() + start);
      WideAdcGroup adc{};
      PerVectorReadFinishGroup<float> finish{};
      pass.computePerVectorReadAttempt(weights.getData(), output.getData() + start, iom, backward,
                                       pending.getData(), &finish.tiles[0], &adc.tiles[0]);
      applyWideAdc(adc, 1, adc.tiles[0].blocks, context.getStream());
      finishPerVectorReadGroup(finish, 1, batch, context.getStream());
      pending.copyTo(&remaining);
    }
  };
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const int start = chunk * batch * width;
    begin_read(start);
    complete_read(start);
    iom.releaseBuffer();
  }
  const auto expected = output.cpu();
  state_t expected_state;
  iom.dumpExtra(expected_state, "io");
  check(expected_state.at("io.bm_rounds")[0] > 1, "expected BM retries");
  CUDA_CALL(cudaMemcpy(reference_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));

  CUDA_CALL(cudaMemcpy(rng, initial_rng.data(), rng_bytes, cudaMemcpyHostToDevice));
  begin_read(0, mapped);
  pending.setConst(0);
  FusedRead64Group fused{};
  fused.chunks = chunks;
  auto &descriptor = fused.tiles[0];
  descriptor.preparation = iom.prepareBatchedPerVectorInput(input.getDataConst());
  PerVectorReadFinish<float> finish;
  pass.completePerVectorReadAttempt(output.getData(), iom, backward, pending.getData(), &finish,
                                    &descriptor.adc);
  descriptor.input = mapped ? unmapped->getDataConst() : input.getDataConst();
  if (mapped) {
    descriptor.mapping = mapping_device->getDataConst();
    descriptor.row_stride = width * 2;
    descriptor.column_stride = 2;
    descriptor.channelwise_mapping = true;
  }
  descriptor.weights = weights.getDataConst();
  descriptor.tile_rounds = pending.getData();
  descriptor.input_bound = io.inp_bound;
  descriptor.input_resolution = io.inp_res;
  descriptor.max_factor = finish.max_factor;
  descriptor.resolution_limit = finish.resolution_limit;
  if (backward) {
    descriptor.tile_rounds = nullptr;
    applyFusedBackwardRead(fused, 1, context.getStream());
    iom.setBatchedReadRoundsFromCompletion();
  } else {
    CudaArray<int> rounds(&context, 1 + 2 * descriptor.adc.blocks);
    rounds.setConst(0);
    descriptor.tile_rounds = rounds.getData();
    descriptor.input_noise = io.inp_noise;
    descriptor.weight_noise_variance_scale = io.w_noise * io.w_noise;
    descriptor.input_stochastic_rounding = io.inp_sto_round;
    applyFusedForwardRead(fused, 1, context.getStream());
    check(rounds.cpu()[0] > 1, "expected fused forward to retry");
    iom.setBatchedReadRoundsFromCompletion();
  }
  state_t actual_state;
  iom.dumpExtra(actual_state, "io");
  const auto actual = output.cpu();
  CUDA_CALL(cudaMemcpy(actual_rng.data(), rng, rng_bytes, cudaMemcpyDeviceToHost));
  check(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0,
        "fused read changed ADC output");
  check(expected_state == actual_state, "fused read changed BM state");
  check(std::memcmp(reference_rng.data(), actual_rng.data(), rng_bytes) == 0,
        "fused read changed cuRAND state");
  iom.releaseBuffer();
  std::cout << "PASS: fused 64-wide " << (backward ? "backward" : "forward")
            << (mapped ? " with strided channelwise mapping" : "")
            << " retains ADC, BM and RNG bits across " << chunks << " chunk(s) at "
            << bits << " bits with " << batch << " rows per chunk\n";
}

int main() {
  try {
    run();
    checkLayouts();
    checkOverlappingForwardBuffers();
    checkWideAdc(1, 64);
    checkWideAdc(131, 17);
    checkWideAdc(8192, 64);
    checkWideAdc(8192, 64, false);
    checkFusedRead64(true);
    checkFusedRead64(true, true);
    checkFusedRead64(true, true, 3);
    checkFusedRead64(false);
    checkFusedRead64(true, true, 3, 8);
    checkFusedRead64(false, false, 1, 8);
    checkFusedRead64(true, false, 1, 8, 2048);
    checkFusedRead64(true, true, 1, 8, 2048);
    checkFusedRead64(false, false, 1, 8, 2048);
    checkFusedRead64(true, false, 1, 8, 1024);
    checkFusedRead64(true, true, 3, 8, 1024);
    checkFusedRead64(false, false, 1, 8, 1024);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "AssertionError: " << error.what() << '\n';
    return 1;
  }
}
