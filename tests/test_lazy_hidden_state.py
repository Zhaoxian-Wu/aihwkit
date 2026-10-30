# -*- coding: utf-8 -*-
# (C) Copyright 2026 IBM. All Rights Reserved.
# Licensed under the MIT license. See LICENSE file in the project root for details.
"""Native allocation, physical behavior, and recovery with lazy hidden state."""

from copy import deepcopy
from io import BytesIO

import pytest
import torch

from aihwkit.exceptions import TileError
from aihwkit.nn import AnalogLinear, AnalogLinearMapped
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice, SoftBoundsReferenceDevice
from aihwkit.simulator.parameters import (
    HiddenStateParameter,
    HiddenStatePolicy,
    IOParameters,
    PulseType,
)
from aihwkit.simulator.presets.devices import EcRamPresetDevice
from aihwkit.simulator.tiles import AnalogTile

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable"),
    ),
]
OPTIONAL = ("decay_scales", "diffusion_rates", "reset_bias", "drift_nu")


def config(lazy=True, factory=EcRamPresetDevice, forbidden=()):
    """Preserve device variation but eliminate runtime pulse noise for exact comparison."""
    result = SingleRPUConfig(
        device=factory(construction_seed=431, dw_min_std=0.0),
        forward=IOParameters(is_perfect=True),
        backward=IOParameters(is_perfect=True),
    )
    result.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    result.update.desired_bl = 1
    if lazy:
        result.runtime.hidden_state = HiddenStateParameter(
            policy=HiddenStatePolicy.AUTO,
            checkpoint_format="compact",
            forbidden_operations=forbidden,
        )
    return result


def tile(cfg, device="cpu"):
    """Create a small tile with deterministic weights and native learning rate."""
    result = AnalogTile(7, 11, rpu_config=cfg, bias=False).to(device)
    result.set_weights(torch.linspace(-0.2, 0.2, 77).reshape(7, 11))
    result.set_learning_rate(0.01)
    return result


def round_trip(value, map_location="cpu"):
    """Serialize through the real torch checkpoint path."""
    stream = BytesIO()
    torch.save(value, stream)
    size = stream.tell()
    stream.seek(0)
    return torch.load(stream, weights_only=False, map_location=map_location), size


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factory", [ConstantStepDevice, EcRamPresetDevice])
def test_active_variation_and_updates_match_eager(device, factory):
    eager, lazy = tile(config(False, factory), device), tile(config(True, factory), device)
    torch.testing.assert_close(
        lazy.tile.get_hidden_parameters(), eager.tile.get_hidden_parameters(), rtol=0, atol=0
    )
    x = torch.linspace(-1, 1, 33, device=device).reshape(3, 11)
    d = torch.linspace(-0.3, 0.3, 21, device=device).reshape(3, 7)
    for _ in range(3):
        # cuBLAS reduction choices can depend on allocation alignment.
        torch.testing.assert_close(
            lazy.tile.forward(x, False, False, False, False),
            eager.tile.forward(x, False, False, False, False),
            rtol=1e-6,
            atol=1e-7,
        )
        # One pulse/sample avoids autotuned kernels grouping floating-point sums
        # differently while keeping realized device variation fully active.
        for sample in range(x.size(0)):
            lazy.update(x[sample : sample + 1], d[sample : sample + 1])
            eager.update(x[sample : sample + 1], d[sample : sample + 1])
    torch.testing.assert_close(lazy.tile.get_weights(), eager.tile.get_weights(), rtol=0, atol=0)
    for name in OPTIONAL:
        info = lazy.get_hidden_state_info()[name]
        assert info["kind"] == "constant"
        assert info["allocated_bytes"] == info["cuda_allocated_bytes"] == 0
    if factory == EcRamPresetDevice:
        assert lazy.get_hidden_state_info()["slope_up"]["kind"] == "dense"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hidden_state", ["constant", "varying", "forbidden"])
def test_parallel_init_preserves_lazy_state_and_infinite_granularity(
    monkeypatch, device, hidden_state
):
    """Large parallel construction keeps the lazy contract and IG unit scale."""
    monkeypatch.setenv("AIHWKIT_PARALLEL_DEVICE_INIT", "1")
    forbidden = ("decay", "diffusion", "drift", "reset") if hidden_state == "forbidden" else ()
    cfg = config(True, ConstantStepDevice, forbidden)
    cfg.device.dw_min = 0.0
    cfg.device.dw_min_dtod = 0.2
    cfg.device.up_down = 0.0
    cfg.device.up_down_dtod = 0.0
    if hidden_state != "constant":
        cfg.device.diffusion = 0.01
        cfg.device.diffusion_dtod = 0.1
        cfg.device.reset = 0.03
        cfg.device.reset_dtod = 0.02
        cfg.device.lifetime = 100.0
        cfg.device.lifetime_dtod = 0.1

    lazy = AnalogTile(256, 256, rpu_config=cfg, bias=False).to(device)
    info = lazy.get_hidden_state_info()
    expected = {"constant": "constant", "varying": "dense", "forbidden": "forbidden"}
    for name in OPTIONAL[:3]:
        assert info[name]["kind"] == expected[hidden_state]
        if hidden_state != "varying":
            assert info[name]["allocated_bytes"] == 0

    if hidden_state == "forbidden":
        assert all(lazy.export_hidden_state()["fields"][name] is None for name in OPTIONAL)
        return

    eager_cfg = deepcopy(cfg)
    eager_cfg.runtime.hidden_state = HiddenStateParameter()
    eager = AnalogTile(256, 256, rpu_config=eager_cfg, bias=False).to(device)
    lazy_parameters = lazy.get_hidden_parameters()
    eager_parameters = eager.get_hidden_parameters()
    for name in lazy_parameters:
        if "weights" not in name:
            torch.testing.assert_close(
                lazy_parameters[name], eager_parameters[name], rtol=0, atol=0
            )
    torch.testing.assert_close(
        lazy_parameters["dwmin_up"], torch.ones_like(lazy_parameters["dwmin_up"]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        lazy_parameters["dwmin_down"],
        torch.ones_like(lazy_parameters["dwmin_down"]),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compact_clone_restore_and_device_moves_keep_constants_unallocated(device):
    original = tile(config(), device)
    original.analog_ctx.enable_buffer()
    original.analog_ctx.data.copy_(torch.linspace(-0.001, 0.001, 77, device=device).reshape(7, 11))
    state, _ = round_trip(original.__getstate__())
    assert state["analog_ctx"].numel() == 0
    assert state["analog_context_buffer"].numel() == 77
    fields = state["analog_tile_hidden_parameters"]["fields"]
    assert all(fields[name].ndim == 0 for name in OPTIONAL)
    for resumed in (deepcopy(original), tile(config())):
        if resumed is not original:
            resumed.__setstate__(state)
        torch.testing.assert_close(resumed.analog_ctx.data.cpu(), original.analog_ctx.data.cpu())
        for moved_device in ("cpu", device):
            resumed = resumed.to(moved_device)
            resumed.export_hidden_state()
            resumed.tile.get_hidden_parameters()  # Explicit dense read is temporary.
            assert all(resumed.get_hidden_state_info()[n]["allocated_bytes"] == 0 for n in OPTIONAL)
            assert all(
                resumed.get_hidden_state_info()[n]["cuda_allocated_bytes"] == 0 for n in OPTIONAL
            )
        torch.testing.assert_close(resumed.tile.get_weights(), original.tile.get_weights())


@pytest.mark.parametrize("device", DEVICES)
def test_model_optimizer_checkpoint_residual_and_next_update(device):
    layer = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    native = next(layer.analog_tiles())
    native.analog_ctx.enable_buffer()
    native.analog_ctx.data.fill_(0.0003)
    optimizer = AnalogSGD(layer.parameters(), lr=0.01)
    optimizer.regroup_param_groups()
    x = torch.linspace(-1, 1, 33, device=device).reshape(3, 11)

    def step(model, opt):
        opt.zero_grad()
        model(x).square().mean().backward()
        opt.step()

    step(layer, optimizer)
    payload, _ = round_trip(
        {"model": layer.state_dict(), "optimizer": optimizer.state_dict()}, device
    )
    tile_state = next(v for k, v in payload["model"].items() if k.endswith("analog_tile_state"))
    assert tile_state["analog_ctx"].numel() == 0
    assert not any(k.endswith("analog_ctx") for k in payload["model"])
    restored = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    restored.load_state_dict(payload["model"])
    restored_opt = AnalogSGD(restored.parameters(), lr=0.01)
    restored_opt.regroup_param_groups()
    restored_opt.load_state_dict(payload["optimizer"])
    resumed_native = next(restored.analog_tiles())
    torch.testing.assert_close(resumed_native.analog_ctx.data, native.analog_ctx.data)
    step(layer, optimizer)
    step(restored, restored_opt)
    torch.testing.assert_close(
        resumed_native.tile.get_weights(), native.tile.get_weights(), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
def test_legacy_import_preserves_custom_optional_fields(device):
    source = tile(config(False), device)
    state = source.__getstate__()
    fields = state["analog_tile_hidden_parameters"]
    fields[5] = torch.arange(77, dtype=fields.dtype).reshape(7, 11) * 1e-6
    # Load through the legacy format while requesting AUTO for the new tile.
    state["rpu_config"].runtime.hidden_state = config().runtime.hidden_state
    restored = tile(config())
    restored.__setstate__(state)
    actual = restored.tile.get_hidden_parameters()
    torch.testing.assert_close(actual[5], fields[5], rtol=0, atol=0)
    assert restored.get_hidden_state_info()["diffusion_rates"]["kind"] == "dense"
    assert restored.get_hidden_state_info()["decay_scales"]["allocated_bytes"] == 0
    assert restored.get_hidden_state_info()["reset_bias"]["allocated_bytes"] == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,value", [("decay_scales", 0.91), ("reset_bias", -0.03)])
def test_scalar_import_signed_zero_and_promotion(device, name, value):
    original = tile(config(), device)
    state = original.export_hidden_state()
    state["fields"][name] = torch.tensor(value)
    state["fields"]["diffusion_rates"] = torch.tensor(-0.0)
    original.import_hidden_state(state)
    loaded, _ = round_trip(original.export_hidden_state())
    assert torch.signbit(loaded["fields"]["diffusion_rates"]).item()
    assert loaded["fields"][name].item() == pytest.approx(value)
    state["fields"][name] = torch.arange(77, dtype=torch.float32).reshape(7, 11) * 0.001
    original.import_hidden_state(state)
    assert original.get_hidden_state_info()[name]["kind"] == "dense"


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_decay_clipping_and_zero_bias_reset_noise(device):
    cfg = config()
    cfg.device.lifetime = 100.0
    cfg.device.lifetime_dtod = 0.0
    eager_cfg = deepcopy(cfg)
    eager_cfg.runtime.hidden_state = HiddenStateParameter()
    eager, lazy = tile(eager_cfg, device), tile(cfg, device)
    for alpha in (0.3, 1.0):
        eager.tile.decay_weights(alpha)
        lazy.tile.decay_weights(alpha)
        torch.testing.assert_close(
            lazy.tile.get_weights(), eager.tile.get_weights(), rtol=0, atol=0
        )
    assert lazy.get_hidden_state_info()["reset_bias"]["allocated_bytes"] == 0
    reset_tile = AnalogTile(8, 10, rpu_config=config(), bias=False).to(device)
    reset_tile.tile.reset_columns(0, 10, 1.0)
    assert reset_tile.tile.get_weights().abs().sum().item() > 0  # reset_std remains active.


@pytest.mark.parametrize("device", DEVICES)
def test_forbidden_effects_are_unallocated_and_native_calls_fail_atomically(device):
    cfg = config(forbidden=("decay", "diffusion", "drift", "reset"))
    cfg.device.lifetime, cfg.device.diffusion = 100.0, 0.01
    cfg.device.reset_dtod, cfg.device.drift.nu = 0.1, 0.05
    original = tile(cfg, device)
    state = original.export_hidden_state()
    assert all(state["fields"][n] is None for n in OPTIONAL)
    assert all(original.get_hidden_state_info()[n]["allocated_bytes"] == 0 for n in OPTIONAL)
    assert all(original.get_hidden_state_info()[n]["cuda_allocated_bytes"] == 0 for n in OPTIONAL)
    before = original.tile.get_weights()
    operations = [
        lambda: original.tile.decay_weights(),
        lambda: original.tile.diffuse_weights(),
        lambda: original.tile.drift_weights(1.0),
        lambda: original.tile.reset_columns(0, 1, 1.0),
        lambda: original.tile.get_hidden_parameters(),
    ]
    for operation in operations:
        with pytest.raises(RuntimeError, match="forbidden"):
            operation()
        torch.testing.assert_close(original.tile.get_weights(), before, rtol=0, atol=0)
    original.post_update_step()  # Explicit contract suppresses automatic effects.
    recovered = deepcopy(original)
    assert all(recovered.export_hidden_state()["fields"][n] is None for n in OPTIONAL)


@pytest.mark.parametrize("device", DEVICES)
def test_malformed_import_is_atomic(device):
    original = tile(config(), device)
    before = original.export_hidden_state()
    for mutation in ("version", "shape", "dtype", "missing", "contract", "required_scalar"):
        state = deepcopy(before)
        if mutation == "version":
            state["format_version"] = 99
        elif mutation == "shape":
            state["shape"] = (1, 2)
        elif mutation == "dtype":
            state["fields"]["decay_scales"] = torch.tensor(0.5, dtype=torch.float64)
        elif mutation == "missing":
            state["fields"].pop("slope_up")
        elif mutation == "contract":
            state["forbidden_operations"] = ("reset",)
        else:
            state["fields"]["slope_up"] = torch.tensor(0.1)
        with pytest.raises((RuntimeError, ValueError, TileError)):
            original.import_hidden_state(state)
        after = original.export_hidden_state()
        for name, value in before["fields"].items():
            torch.testing.assert_close(after["fields"][name], value, rtol=0, atol=0)


def test_unsupported_device_and_invalid_policy_rejected():
    cfg = config(factory=SoftBoundsReferenceDevice)
    with pytest.raises(ValueError, match="only ConstantStep and LinearStep"):
        tile(cfg)
    for policy in (
        HiddenStateParameter(forbidden_operations=("reset",)),
        HiddenStateParameter(policy=HiddenStatePolicy.AUTO, forbidden_operations=("update",)),
        HiddenStateParameter(checkpoint_format="unknown"),
    ):
        cfg = config()
        cfg.runtime.hidden_state = policy
        with pytest.raises(ValueError):
            tile(cfg)


def test_compact_checkpoint_reduces_tensor_payload():
    cfg = config()
    lazy = AnalogTile(96, 128, rpu_config=cfg, bias=False)
    eager = AnalogTile(96, 128, rpu_config=config(False), bias=False)
    compact_state, dense_state = {}, {}
    lazy.state_dict(destination=compact_state)
    eager.state_dict(destination=dense_state)
    _, compact_size = round_trip(compact_state)
    _, dense_size = round_trip(dense_state)
    print(f"CHECKPOINT_BYTES compact={compact_size} dense={dense_size}")
    assert compact_size < dense_size * 0.7


@pytest.mark.parametrize("device", DEVICES)
def test_compact_save_never_materializes_placeholder(device):
    layer = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    native = next(layer.analog_tiles())

    def fail():
        raise AssertionError("Checkpoint materialized a public context placeholder")

    native.analog_ctx._placeholder_data = fail
    state = layer.state_dict()
    assert not any(key.endswith("analog_ctx") for key in state)


@pytest.mark.parametrize("device", DEVICES)
def test_forbidden_drift_draws_preserve_active_variation(device):
    cfg = config(forbidden=("decay", "diffusion", "drift", "reset"))
    cfg.device.drift.nu = 0.03
    cfg.device.diffusion = 0.01
    cfg.device.reset_dtod = 0.1
    eager_cfg = deepcopy(cfg)
    eager_cfg.runtime.hidden_state = HiddenStateParameter()
    eager, restricted = tile(eager_cfg, device), tile(cfg, device)
    dense = eager.tile.get_hidden_parameters()
    fields = restricted.export_hidden_state()["fields"]
    for i, name in enumerate(eager.tile.get_hidden_parameter_names()):
        if name not in OPTIONAL:
            torch.testing.assert_close(fields[name], dense[i], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_optimizer_moments_and_pending_residual_resume(device):
    layer = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    native = next(layer.analog_tiles())
    native.analog_ctx.enable_buffer()
    opt = torch.optim.Adam([native.analog_ctx], lr=1e-4, foreach=False)

    def step(ctx, optimizer):
        ctx.grad = torch.linspace(-0.02, 0.02, 77, device=device).reshape(7, 11)
        optimizer.step()

    step(native.analog_ctx, opt)
    saved, _ = round_trip({"model": layer.state_dict(), "optimizer": opt.state_dict()}, device)
    resumed = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    resumed.load_state_dict(saved["model"])
    new_native = next(resumed.analog_tiles())
    new_opt = torch.optim.Adam([new_native.analog_ctx], lr=1e-4, foreach=False)
    new_opt.load_state_dict(saved["optimizer"])
    step(native.analog_ctx, opt)
    step(new_native.analog_ctx, new_opt)
    torch.testing.assert_close(new_native.analog_ctx.data, native.analog_ctx.data, rtol=0, atol=0)
    for name in ("exp_avg", "exp_avg_sq", "step"):
        torch.testing.assert_close(
            new_opt.state[new_native.analog_ctx][name].cpu(),
            opt.state[native.analog_ctx][name].cpu(),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [-0.0, 0.01, 1.0])
def test_scalar_decay_preserves_legacy_arithmetic(device, value):
    eager, lazy = tile(config(False), device), tile(config(), device)
    dense = eager.tile.get_hidden_parameters()
    dense[4].fill_(value)
    eager.tile.set_hidden_parameters(dense)
    state = lazy.export_hidden_state()
    state["fields"]["decay_scales"] = torch.tensor(value)
    lazy.import_hidden_state(state)
    eager.tile.decay_weights()
    lazy.tile.decay_weights()
    assert torch.equal(
        eager.tile.get_weights().view(torch.int32), lazy.tile.get_weights().view(torch.int32)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factory", [ConstantStepDevice, EcRamPresetDevice])
@pytest.mark.parametrize("decay_kind", ["scalar", "dense"])
@pytest.mark.parametrize("alpha", [None, 0.3])
def test_scalar_reset_bias_is_used_by_decay_when_reset_is_forbidden(
    device, factory, decay_kind, alpha
):
    cfg = config(factory=factory, forbidden=("reset",))
    cfg.device.lifetime = 100.0
    cfg.device.lifetime_dtod = 0.1
    lazy = tile(cfg, device)
    lazy.set_weights(torch.full((7, 11), 0.2))
    state = lazy.export_hidden_state()
    if decay_kind == "scalar":
        state["fields"]["decay_scales"] = torch.tensor(0.99)
    state["fields"]["reset_bias"] = torch.tensor(0.03)
    lazy.import_hidden_state(state)

    eager_cfg = deepcopy(cfg)
    eager_cfg.runtime.hidden_state = HiddenStateParameter()
    eager = tile(eager_cfg, device)
    eager.set_weights(torch.full((7, 11), 0.2))
    eager.tile.set_hidden_parameters(lazy.tile.get_hidden_parameters())
    before = lazy.tile.get_weights()
    scales = lazy.tile.get_hidden_parameters()[4]
    if alpha is None:
        eager.tile.decay_weights()
        lazy.tile.decay_weights()
        effective_scales = scales
    else:
        eager.tile.decay_weights(alpha)
        lazy.tile.decay_weights(alpha)
        effective_scales = 1.0 + alpha * (scales - 1.0)
    torch.testing.assert_close(lazy.tile.get_weights(), eager.tile.get_weights(), rtol=0, atol=0)
    torch.testing.assert_close(
        lazy.tile.get_weights(),
        (before - 0.03) * effective_scales + 0.03,
        rtol=1e-6,
        atol=1e-7,
    )
    assert lazy.get_hidden_state_info()["reset_bias"]["allocated_bytes"] == 0
    with pytest.raises(RuntimeError, match="forbidden"):
        lazy.tile.reset_columns(0, 1, 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_eager_restore_materializes_scalar_fields_when_requested(device):
    original = tile(config(), device)
    eager = tile(config(False), device)
    eager.import_hidden_state(original.export_hidden_state())
    assert all(eager.get_hidden_state_info()[n]["kind"] == "dense" for n in OPTIONAL[:3])
    torch.testing.assert_close(
        eager.tile.get_hidden_parameters(), original.tile.get_hidden_parameters(), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
def test_mapped_tiles_and_tied_module_recovery(device):
    cfg = config()
    cfg.mapping.max_input_size, cfg.mapping.max_output_size = 4, 3

    def model():
        root = torch.nn.Module()
        root.head = AnalogLinearMapped(11, 7, bias=False, rpu_config=cfg).to(device)
        root.embedding_projection = root.head
        return root

    original = model()
    for native in original.head.analog_tiles():
        native.analog_ctx.enable_buffer()
        native.analog_ctx.data.fill_(0.0002)
    state, _ = round_trip(original.state_dict(), device)
    recovered = model()
    recovered.load_state_dict(state)
    assert recovered.head is recovered.embedding_projection
    assert len(list(recovered.head.analog_tiles())) > 1
    for reference, resumed in zip(original.head.analog_tiles(), recovered.head.analog_tiles()):
        torch.testing.assert_close(
            resumed.tile.get_weights(), reference.tile.get_weights(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            resumed.analog_ctx.data, reference.analog_ctx.data, rtol=0, atol=0
        )
        assert all(resumed.get_hidden_state_info()[n]["allocated_bytes"] == 0 for n in OPTIONAL)
        assert all(
            resumed.get_hidden_state_info()[n]["cuda_allocated_bytes"] == 0 for n in OPTIONAL
        )


@pytest.mark.parametrize("device", DEVICES)
def test_legacy_buffer_entry_is_preserved_until_role_is_explicit(device):
    source = AnalogLinear(11, 7, bias=False, rpu_config=config(False)).to(device)
    source_native = next(source.analog_tiles())
    source_native.analog_ctx.enable_buffer()
    source_native.analog_ctx.data.fill_(0.0007)
    state, _ = round_trip(source.state_dict(), device)
    target = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    target.load_state_dict(state, load_rpu_config=False)
    native = next(target.analog_tiles())
    assert native.analog_legacy_context is not None
    compact, _ = round_trip(target.state_dict(), device)
    recovered = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    recovered.load_state_dict(compact)
    recovered_native = next(recovered.analog_tiles())
    recovered_native.restore_legacy_context_buffer()
    torch.testing.assert_close(
        recovered_native.analog_ctx.data, source_native.analog_ctx.data, rtol=0, atol=0
    )
    assert recovered_native.analog_legacy_context is None


@pytest.mark.parametrize("device", DEVICES)
def test_legacy_buffer_restores_when_target_already_declares_buffer(device):
    source = AnalogLinear(11, 7, bias=False, rpu_config=config(False)).to(device)
    source_native = next(source.analog_tiles())
    source_native.analog_ctx.enable_buffer()
    source_native.analog_ctx.data.fill_(0.0009)
    state, _ = round_trip(source.state_dict(), device)
    target = AnalogLinear(11, 7, bias=False, rpu_config=config()).to(device)
    native = next(target.analog_tiles())
    native.analog_ctx.enable_buffer()
    target.load_state_dict(state, load_rpu_config=False)
    torch.testing.assert_close(
        native.analog_ctx.data, source_native.analog_ctx.data, rtol=0, atol=0
    )
    assert native.analog_legacy_context is None


@pytest.mark.parametrize("device", DEVICES)
def test_full_tile_pickle_preserves_buffer_without_raw_parameter_copy(device):
    original = tile(config(), device)
    original.analog_ctx.enable_buffer()
    original.analog_ctx.data.fill_(0.0006)
    state = original.__getstate__()
    assert "analog_ctx" not in state["_parameters"]
    recovered, _ = round_trip(original, device)
    torch.testing.assert_close(
        recovered.tile.get_weights(), original.tile.get_weights(), rtol=0, atol=0
    )
    torch.testing.assert_close(recovered.analog_ctx.data, original.analog_ctx.data, rtol=0, atol=0)
    assert all(recovered.get_hidden_state_info()[n]["allocated_bytes"] == 0 for n in OPTIONAL)
