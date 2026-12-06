# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Forward bound-management row reuse through the normal CUDA tile path."""

import pytest
import torch
from torch.testing import assert_close

from .helpers.testcases import SKIP_CUDA_TESTS
from .test_bound_management import NM, _io, _managed_tile


@pytest.mark.skipif(SKIP_CUDA_TESTS, reason="CUDA unavailable")
@pytest.mark.parametrize("width,offset", [(260, 0), (260, 1), (261, 0)])
def test_wide_deterministic_dac_preserves_per_vector_retries(width: int, offset: int) -> None:
    """Aligned DAC and scalar fallback agree when rows finish in different rounds."""
    io = _io()
    io.noise_management = NM.ABS_MAX
    io.inp_res = 1 / 128
    io.inp_asymmetry = 0.25
    io.max_bm_res = 4.0
    weights = torch.full((width, 8), 0.25)
    weights[1::2, 1::2] *= -1
    native = _managed_tile(weights, io, "forward", "cuda")
    reference = _managed_tile(weights, io, "forward", "cuda", trans=True)
    grouped = _managed_tile(weights, io, "forward", "cuda")

    batch = 4096
    inputs = torch.zeros(batch * width + offset, device=native.device)[offset:].view(batch, width)
    inputs[:, 0] = 0.5
    inputs[1::4, :16] = 0.5
    inputs[2::4, :32] = 0.5
    inputs[3::4] = 0.5
    inputs[:, 1::2] *= -1
    inputs[::3] *= 0.5

    expected = reference.joint_forward(inputs.T.contiguous()).T.contiguous()
    actual = native.joint_forward(inputs)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    key = "rpucuda.f_iom.bm_completion_round"
    rounds = reference.tile.dump_extra()[key]
    assert rounds[0] == 1 and rounds[0] < rounds[1] < rounds[2] < rounds[3]
    assert native.tile.dump_extra()[key] == rounds

    outputs = native.tile.read_many(
        [native.tile, grouped.tile], [inputs, inputs], batch_adc=True, wide_io=True
    )
    for output, tile in zip(outputs, (native, grouped)):
        assert torch.equal(output.view(torch.int32), expected.view(torch.int32))
        assert tile.tile.dump_extra()[key] == rounds


@pytest.mark.skipif(SKIP_CUDA_TESTS, reason="CUDA unavailable")
@pytest.mark.parametrize(
    "retry", ["sparse", "staggered", "dense", "unchanged", "zero_result", "off_grid"]
)
def test_forward_bm_row_reuse_preserves_retry_results(retry: str) -> None:
    """Automatic row reuse preserves the original GEMM and output processing."""
    io = _io()
    io.noise_management = NM.ABS_MAX
    io.inp_res = 0.375 if retry == "unchanged" else 1 / 128
    io.max_bm_res = 4.0
    io.out_bound = 16.0

    batch, width = 4096, 32901
    features = 256 if retry == "staggered" else 255
    weight_codes = 128 + (3 * torch.arange(features)[:, None] + torch.arange(width)) % 31
    weights = weight_codes.to(torch.float32) / 256
    weights[::4] *= -1
    weights[:, 1::3] *= -1
    if retry == "zero_result":
        weights[:, -1] = 0
    if retry == "off_grid":
        weights[0, 0] -= 2**-20
    candidate = _managed_tile(weights, io, "forward", "cuda")
    # The transposed layout uses the full GEMM on every attempt. With the
    # grid operands, the reference sums are independent of accumulation order.
    reference = _managed_tile(weights, io, "forward", "cuda", trans=True)

    signal = torch.ones(features)
    signal[4::4] = -1
    restored = (weights * signal[:, None]).sum(dim=0, dtype=torch.float64)
    restored = restored.to(device=candidate.device, dtype=torch.float32)
    if retry == "staggered":
        # The shorter rows finish on the first retry, leaving one pending row.
        short_features = 48
        short_restored = (weights[:short_features] * signal[:short_features, None]).sum(
            dim=0, dtype=torch.float64
        )
        short_restored = short_restored.to(device=candidate.device, dtype=torch.float32)
    signal = signal.to(candidate.device)
    inputs = torch.zeros((batch, features), device=candidate.device)
    if retry in ("dense", "unchanged"):
        active_rows = (slice(None),)
    elif retry == "sparse":
        active_rows = (slice(0, 1), slice(-1, None))
    else:
        active_rows = (slice(0, 1),)
    for active in active_rows:
        inputs.zero_()
        inputs[active] = signal
        if retry == "staggered":
            inputs[1, :4] = signal[:4]
            inputs[2:9, :short_features] = signal[:short_features]
            inputs[-1, :short_features] = signal[:short_features]
        expected = reference.joint_forward(inputs.T.contiguous()).T
        actual = candidate.joint_forward(inputs)
        if retry == "unchanged":
            assert torch.count_nonzero(actual) == 0
        else:
            assert_close(actual[active], restored.expand_as(actual[active]), rtol=0, atol=0)
        key = "rpucuda.f_iom.bm_completion_round"
        rounds = candidate.tile.dump_extra()[key]
        assert rounds == reference.tile.dump_extra()[key]
        if retry == "staggered":
            assert_close(actual[-1], short_restored, rtol=0, atol=0)
            assert torch.count_nonzero(actual[1]) == width
            assert rounds[0] > rounds[-1] == 2
            assert rounds[1] == 1
            assert rounds[2:9] == [2] * 7
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
