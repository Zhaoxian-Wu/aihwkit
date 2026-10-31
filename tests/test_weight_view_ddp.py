# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Distributed CUDA tests for the physical-weight synchronization view."""

import os
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist

from aihwkit.nn import AnalogLinear
from aihwkit.simulator.configs import FloatingPointRPUConfig, SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice

pytestmark = pytest.mark.skipif(
    "RANK" not in os.environ, reason="run with torchrun --nproc_per_node=2"
)


@pytest.fixture(scope="module", autouse=True)
def distributed_process_group():
    """Create one NCCL process group for the module."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        yield
    finally:
        dist.destroy_process_group()


def _broadcast_tile_weights(tile):
    """Synchronize physical storage as a whole, including any analog bias."""
    dist.broadcast(tile._shared_weight_tensor, src=0)
    if tile.digital_bias:
        dist.broadcast(tile.bias.detach(), src=0)


@pytest.mark.parametrize("bias_mode", [None, "analog", "digital"])
@pytest.mark.parametrize(
    "rpu_config",
    [FloatingPointRPUConfig(), SingleRPUConfig(device=ConstantStepDevice())],
    ids=("floating_point", "constant_step"),
)
def test_broadcast_updates_physical_weights_without_staging(rpu_config, bias_mode):
    """One physical-buffer broadcast updates both returned analog views."""
    rank = dist.get_rank()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    rpu_config = deepcopy(rpu_config)
    rpu_config.mapping.digital_bias = bias_mode == "digital"
    model = AnalogLinear(4, 6, bias=bias_mode is not None, rpu_config=rpu_config).to(device)
    tile = next(model.analog_tiles())
    native_weights, bias = tile.get_weights(as_ref=True, native_layout=True)
    authoritative_value = 0.125
    authoritative_bias = -0.25

    native_weights.fill_(authoritative_value + rank)
    if bias is not None:
        bias.fill_(authoritative_bias + rank)
    _broadcast_tile_weights(tile)

    assert native_weights.is_cuda
    assert native_weights.is_contiguous()
    torch.testing.assert_close(
        native_weights, torch.full_like(native_weights, authoritative_value), rtol=0.0, atol=0.0
    )
    physical_weights, physical_bias = tile.get_weights(apply_weight_scaling=False)
    torch.testing.assert_close(
        physical_weights, torch.full((6, 4), authoritative_value), rtol=0.0, atol=0.0
    )
    if bias_mode is not None:
        torch.testing.assert_close(
            bias, torch.full((6,), authoritative_bias, device=device), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            physical_bias, torch.full((6,), authoritative_bias), rtol=0.0, atol=0.0
        )
    else:
        assert bias is None
        assert physical_bias is None
