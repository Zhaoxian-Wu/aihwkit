# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Indexed autograd keeps each forward's native convolution geometry."""

import pytest
import torch

from aihwkit.nn import AnalogConv1d, AnalogConv2d, AnalogConv3d
from aihwkit.simulator.configs import FloatingPointRPUConfig, SingleRPUConfig


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("reverse_backward", [False, True])
def test_cuda_indexed_backward_uses_forward_geometry(dimension, reverse_backward):
    """A shared convolution must use each forward's indices and input dimensions."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for native indexed reads")
    torch.manual_seed(42)
    config = FloatingPointRPUConfig()
    config.mapping.weight_scaling_omega = 0
    cls = (AnalogConv1d, AnalogConv2d, AnalogConv3d)[dimension - 1]
    layer = cls(
        1,
        1,
        3,
        stride=2,
        padding=1,
        bias=False,
        rpu_config=config,
        **({"use_indexed": True} if dimension == 2 else {}),
    ).cuda()
    weight, _ = layer.get_weights()
    weight = weight.reshape((1, 1) + (3,) * dimension).cuda()
    conv = (torch.nn.functional.conv1d, torch.nn.functional.conv2d, torch.nn.functional.conv3d)[
        dimension - 1
    ]
    jobs = []
    for size in (7, 8):
        x = torch.randn((1, 1) + (size,) * dimension, device="cuda", requires_grad=True)
        output = layer(x)
        error = torch.randn_like(output)
        reference_x = x.detach().clone().requires_grad_()
        with torch.backends.cudnn.flags(allow_tf32=False):
            reference = conv(reference_x, weight, stride=2, padding=1)
            reference.backward(error)
        jobs.append((output, error, x, reference_x.grad))
    latest_x = jobs[-1][2].detach()
    with torch.no_grad():
        latest_output = layer(latest_x).detach()
    if reverse_backward:
        jobs.reverse()
    for output, error, x, expected_gradient in jobs:
        with torch.backends.cudnn.flags(allow_tf32=False):
            output.backward(error)
        torch.testing.assert_close(x.grad, expected_gradient, rtol=2e-5, atol=2e-5)
        scratch = torch.zeros(4096, dtype=torch.int32, device="cuda")
        with torch.no_grad():
            torch.testing.assert_close(layer(latest_x), latest_output)
        del scratch


@pytest.mark.parametrize("reverse_backward", [False, True])
def test_cuda_indexed_digital_gradient_keeps_each_forward_geometry(reverse_backward):
    """Deferred digital gradients use each forward's stride and restore current metadata."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for native indexed reads")
    torch.manual_seed(81)
    config = FloatingPointRPUConfig()
    config.mapping.weight_scaling_omega = 0
    layer = AnalogConv2d(
        1, 1, 3, padding=1, bias=False, use_indexed=True, rpu_config=config
    ).cuda()
    tile = layer.analog_module
    context = tile.analog_ctx
    context.enable_buffer()
    context.set_digital_grad_accumulation()
    weight, _ = layer.get_weights()
    weight = weight.reshape(1, 1, 3, 3).cuda()
    expected_weight_gradient = torch.zeros((1, 9), device="cuda")
    jobs = []

    for size, stride in ((7, 1), (8, 2)):
        layer.stride = (stride, stride)
        x = torch.randn(1, 1, size, size, device="cuda", requires_grad=True)
        output = layer(x)
        error = torch.randn_like(output)
        reference_x = x.detach().clone().requires_grad_()
        reference_weight = weight.detach().clone().requires_grad_()
        with torch.backends.cudnn.flags(allow_tf32=False):
            reference = torch.nn.functional.conv2d(
                reference_x, reference_weight, padding=1, stride=stride
            )
            reference.backward(error)
        expected_weight_gradient += reference_weight.grad.flatten(1)
        jobs.append((output, error, x, reference_x.grad))

    latest_indices = tile._indexed_indices
    latest_image_sizes = list(tile.image_sizes)
    latest_parameters = tile.indexed_conv_parameters
    if reverse_backward:
        jobs.reverse()
    for output, error, x, expected_input_gradient in jobs:
        with torch.backends.cudnn.flags(allow_tf32=False):
            output.backward(error)
        torch.testing.assert_close(x.grad, expected_input_gradient, rtol=2e-5, atol=2e-5)
        assert tile._indexed_indices is latest_indices
        assert tile.image_sizes == latest_image_sizes
        assert tile.indexed_conv_parameters == latest_parameters

    torch.testing.assert_close(context.grad, expected_weight_gradient, rtol=2e-5, atol=2e-5)
    assert not context.analog_input and not context.analog_grad_output


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("contiguous", [False, True])
def test_set_indexed_retains_contiguous_int32_indices(device, dtype, contiguous):
    """Normalize valid indices and retain the exact tensor read by the native tile."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    layer = AnalogConv2d(1, 1, 1, bias=False, rpu_config=FloatingPointRPUConfig()).to(device)
    tile = layer.analog_module
    indices = torch.tensor([2, 3, 4, 5], dtype=dtype, device=device)
    if not contiguous:
        indices = indices.repeat_interleave(2)[::2]
    assert indices.is_contiguous() == contiguous
    tile.set_indexed(indices, [1, 1, 4, 1, 4])
    assert tile._indexed_indices.dtype == torch.int32
    assert tile._indexed_indices.is_contiguous()
    torch.testing.assert_close(tile._indexed_indices.long(), indices.long())
    if contiguous and dtype == torch.int32:
        assert tile._indexed_indices is indices
    # Read through the native pointer to verify the installed tensor's layout.
    x = torch.arange(4, dtype=torch.float32, device=device).reshape(1, 1, 1, 4)
    weight, _ = layer.get_weights()
    with torch.no_grad():
        output = tile.joint_forward_indexed(x)
    torch.testing.assert_close(output, x * weight.to(device).item())
    # Geometry-dependent caches must be rebuilt, not saved in checkpoints.
    state = tile.__getstate__()
    assert "_indexed_indices" not in state


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("config_cls", [FloatingPointRPUConfig, SingleRPUConfig])
def test_native_index_binding_requires_int32(device, config_cls):
    """Both floating and pulsed bindings read an int32 tensor through int*."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for the native CUDA tile")
    layer = AnalogConv2d(1, 1, 1, bias=False, rpu_config=config_cls()).to(device)
    native_tile = layer.analog_module.tile
    indices = torch.tensor([2], dtype=torch.int32, device=device)
    native_tile.set_matrix_indices(indices)
    with pytest.raises(RuntimeError):
        native_tile.set_matrix_indices(indices.long())


def test_cuda_indexed_geometry_is_restored_after_backward_error(monkeypatch):
    """A failed backward must leave the latest geometry installed."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for native indexed reads")
    layer = AnalogConv2d(
        2,
        3,
        3,
        padding=1,
        stride=2,
        bias=False,
        use_indexed=True,
        rpu_config=FloatingPointRPUConfig(),
    ).cuda()
    tile = layer.analog_module
    output = layer(torch.randn(2, 2, 7, 7, device="cuda"))
    latest_x = torch.randn(2, 2, 8, 8, device="cuda")
    expected = layer(latest_x).detach()
    latest_parameters = tile.indexed_conv_parameters

    def fail_backward(*_args, **_kwargs):
        raise RuntimeError("regression: failed backward")

    monkeypatch.setattr(tile, "post_backward", fail_backward)
    with pytest.raises(RuntimeError, match="regression: failed backward"):
        output.sum().backward()
    assert tile.indexed_conv_parameters == latest_parameters
    with torch.no_grad():
        torch.testing.assert_close(layer(latest_x), expected)
