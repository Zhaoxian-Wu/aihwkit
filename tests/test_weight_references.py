# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for public references to physical tile weights."""

import pytest
import torch

from aihwkit.nn import AnalogConv2dMapped, AnalogLinear, AnalogLinearMapped
from aihwkit.simulator import rpu_base
from aihwkit.simulator.configs import FloatingPointRPUConfig, TorchInferenceRPUConfig
from aihwkit.simulator.parameters import MappingParameter


@pytest.fixture(params=["cpu", "cuda:0", "cuda:1"])
def tile_device(request):
    """Exercise CPU and each of the first two CUDA devices when available."""
    device = torch.device(request.param)
    if device.type == "cuda":
        if not rpu_base.cuda.is_compiled() or not torch.cuda.is_available():
            pytest.skip("CUDA extension and GPU required")
        if device.index >= torch.cuda.device_count():
            pytest.skip("second CUDA device required")
    return device


@pytest.mark.parametrize("bias_mode", [None, "analog", "digital"])
@pytest.mark.parametrize("native_layout", [False, True])
def test_reference_exposes_unscaled_physical_weights_and_bias(
    tile_device, bias_mode, native_layout
):
    """Both tuple entries are writable views, with scaling and bias separated."""
    config = FloatingPointRPUConfig(
        mapping=MappingParameter(digital_bias=bias_mode == "digital", weight_scaling_omega=1.0)
    )
    model = AnalogLinear(4, 6, bias=bias_mode is not None, rpu_config=config).to(tile_device)
    tile = next(model.analog_tiles())
    weight = torch.linspace(-3.0, 3.0, 24).reshape(6, 4)
    bias = torch.linspace(-2.0, 2.0, 6) if bias_mode is not None else None
    tile.set_weights(weight, bias)

    logical, logical_bias = tile.get_weights()
    unscaled, unscaled_bias = tile.get_weights(apply_weight_scaling=False)
    result = tile.get_weights(as_ref=True, native_layout=native_layout)
    assert isinstance(result, tuple)
    reference, bias_reference = result
    transposed = native_layout and tile_device.type == "cuda"

    torch.testing.assert_close(logical, weight)
    assert not torch.allclose(unscaled, logical)
    if bias is not None:
        torch.testing.assert_close(logical_bias, bias)
    assert reference.device == tile_device
    assert not reference.requires_grad
    assert reference.shape == ((4, 6) if transposed else (6, 4))
    assert reference.data_ptr() == tile._shared_weight_tensor.data_ptr()
    if transposed:
        assert reference.is_contiguous()
    physical_reference = reference.t() if transposed else reference
    torch.testing.assert_close(physical_reference.cpu(), unscaled)
    if bias_mode is None:
        assert bias_reference is None
    else:
        assert bias_reference.shape == (6,)
        assert bias_reference.device == tile_device
        assert not bias_reference.requires_grad
        torch.testing.assert_close(bias_reference.cpu(), unscaled_bias)
        if bias_mode == "analog":
            assert (
                reference.untyped_storage().data_ptr()
                == bias_reference.untyped_storage().data_ptr()
            )
        else:
            assert bias_reference.data_ptr() == tile.bias.data_ptr()

    # Layer-level forwarding retains tuple semantics, layout, and storage.
    layer_weight, layer_bias = model.get_weights(as_ref=True, native_layout=native_layout)
    assert layer_weight.data_ptr() == reference.data_ptr()
    assert layer_weight.shape == reference.shape
    if bias_reference is not None:
        assert layer_bias.data_ptr() == bias_reference.data_ptr()
    unscaled_reference, _ = tile.get_weights(as_ref=True, apply_weight_scaling=False)
    assert unscaled_reference.data_ptr() == reference.data_ptr()

    reference.fill_(0.25)
    if bias_reference is not None:
        bias_reference.fill_(-0.125)
    physical_weight, physical_bias = tile.get_weights(apply_weight_scaling=False)
    torch.testing.assert_close(physical_weight, torch.full((6, 4), 0.25))
    if bias_mode is not None:
        torch.testing.assert_close(physical_bias, torch.full((6,), -0.125))
    # A previous ordinary weight read remains a snapshot after the physical write.
    torch.testing.assert_close(logical, weight)
    # Verify that writes affect real computation, including the bias.
    effective_weight, effective_bias = tile.get_weights()
    expected = torch.nn.functional.linear(torch.ones(1, 4), effective_weight, effective_bias)
    torch.testing.assert_close(model(torch.ones(1, 4, device=tile_device)).cpu(), expected)


def test_reference_tracks_simulator_updates(tile_device):
    """A held reference observes subsequent updates without being reacquired."""
    model = AnalogLinear(4, 6, bias=False, rpu_config=FloatingPointRPUConfig()).to(tile_device)
    tile = next(model.analog_tiles())
    tile.set_weights(torch.zeros(6, 4))
    tile.set_learning_rate(0.1)
    reference, _ = tile.get_weights(as_ref=True)

    tile.update(torch.ones(1, 4, device=tile_device), torch.ones(1, 6, device=tile_device))

    torch.testing.assert_close(reference, torch.full((6, 4), -0.1, device=tile_device))


def test_ordinary_reads_remain_independent(tile_device):
    """Default and explicit copy reads retain the existing tuple semantics."""
    model = AnalogLinear(4, 6, bias=False, rpu_config=FloatingPointRPUConfig()).to(tile_device)
    tile = next(model.analog_tiles())
    tile.set_weights(torch.full((6, 4), 0.25))

    for kwargs in ({}, {"as_ref": False}, {"apply_weight_scaling": False}):
        weight, bias = tile.get_weights(**kwargs)
        assert weight.device.type == "cpu"
        assert not weight.requires_grad
        assert bias is None
        weight.zero_()
        torch.testing.assert_close(
            tile.get_weights(as_ref=True)[0], torch.full((6, 4), 0.25, device=tile_device)
        )
    weight, bias = tile.get_weights(False, False)
    torch.testing.assert_close(weight, torch.full((6, 4), 0.25))
    assert bias is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"native_layout": True},
        {"as_ref": True, "realistic": True},
        {"as_ref": True, "apply_weight_scaling": True},
    ],
)
def test_reference_rejects_incompatible_read_modes(tile_device, kwargs):
    """Invalid combinations must fail rather than silently allocate a copy."""
    model = AnalogLinear(4, 6, bias=False, rpu_config=FloatingPointRPUConfig()).to(tile_device)
    tile = next(model.analog_tiles())
    reference, _ = tile.get_weights(as_ref=True)
    before = reference.clone()

    with pytest.raises(ValueError):
        tile.get_weights(**kwargs)

    torch.testing.assert_close(tile.get_weights(as_ref=True)[0], before)


def test_reference_requires_shared_storage():
    """Unsupported tiles must report the missing guarantee instead of copying."""
    model = AnalogLinear(4, 6, bias=False, rpu_config=TorchInferenceRPUConfig())
    tile = next(model.analog_tiles())
    with pytest.raises(RuntimeError, match="shared physical-weight storage"):
        tile.get_weights(as_ref=True)


@pytest.mark.parametrize("mapped_convolution", [False, True])
def test_mapped_layers_reject_reference_requests(mapped_convolution):
    """Concatenated weights cannot be returned as a shared reference."""
    config = FloatingPointRPUConfig(mapping=MappingParameter(max_input_size=2, max_output_size=3))
    if mapped_convolution:
        model = AnalogConv2dMapped(4, 6, kernel_size=1, rpu_config=config)
    else:
        model = AnalogLinearMapped(4, 6, rpu_config=config)

    with pytest.raises(RuntimeError, match="each individual tile"):
        model.get_weights(as_ref=True, native_layout=True)
    weight, _ = model.get_weights()
    assert weight.numel() == 24
    for tile in model.analog_tiles():
        weight_reference, bias_reference = tile.get_weights(as_ref=True)
        assert isinstance(weight_reference, torch.Tensor)
        assert bias_reference is None
