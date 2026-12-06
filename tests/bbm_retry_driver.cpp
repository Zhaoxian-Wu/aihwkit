/** (C) Copyright 2026 IBM. All Rights Reserved.
 * Licensed under the MIT license. See LICENSE file in the project root for details.
 * Deterministic IO-manager regression driver, built by report/.../build_driver.py.
 */
#include "forward_backward_pass.h"
#include "io_manager.h"
#include <algorithm>
#include <iostream>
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

int main() {
  try {
    run();
    checkLayouts();
    checkOverlappingForwardBuffers();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "AssertionError: " << error.what() << '\n';
    return 1;
  }
}
