# -*- coding: utf-8 -*-
# (C) Copyright 2026 IBM. All Rights Reserved.
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Shared CUDA forward/backward BM: frozen results and independent retry budgets."""

from copy import deepcopy

import pytest
import torch
from torch.testing import assert_close

from aihwkit.nn import AnalogConv2d
from aihwkit.simulator import rpu_base
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs.devices import ConstantStepDevice
from aihwkit.simulator.parameters import AnalogMVType, IOParameters

from .helpers.testcases import SKIP_CUDA_TESTS
from .test_bound_management import BM, NM, _io, _managed_tile, _run

pytestmark = pytest.mark.skipif(SKIP_CUDA_TESTS, reason="CUDA unavailable")


def _enable(io):
    # Allow exactly this regression code to exercise the unchanged baseline.
    if hasattr(io, "bm_per_vector"):
        io.bm_per_vector = True


def _stats(tile, direction="backward"):
    state = tile.tile.dump_extra()
    prefix = "rpucuda." + ("f_iom." if direction == "forward" else "b_iom.")
    assert prefix + "bm_gain" in state, "per-vector retry state is missing"
    batch = int(state[prefix + "bm_batch"][0])
    return {
        key[len(prefix) :]: value[:batch]
        for key, value in state.items()
        if key.startswith(prefix + "bm_")
    }


def test_per_vector_is_the_python_and_native_default():
    assert IOParameters().bm_per_vector is True
    assert rpu_base.devices.AnalogTileInputOutputParameter().bm_per_vector is True


@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize(
    "nm", [NM.NONE, NM.ABS_MAX, NM.CONSTANT, NM.MAX, NM.AVERAGE_ABS_MAX, NM.ABS_MAX_NP_SUM]
)
@pytest.mark.parametrize("mv_type", [AnalogMVType.ONE_PASS, AnalogMVType.POS_NEG_SEPARATE])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_mixed_difficulty_and_batch_reuse(trans, nm, mv_type, direction):
    """Easy, difficult and zero rows have independent completion and reset state."""
    matrix = torch.zeros(8, 2)
    matrix[:, 0] = 0.75
    matrix[:, 1] = -0.5
    io = _io()
    io.noise_management = nm
    io.mv_type = mv_type
    tile = _managed_tile(matrix, io, direction, "cuda", trans)
    # Cancellation keeps an easy nonzero vector easy even under AbsMax NM.
    inputs = torch.stack([torch.tensor([1.0, -1.0] * 4), torch.ones(8), torch.zeros(8)])
    for batch in (inputs.repeat(73, 1), inputs, inputs[1:2], inputs * 0, inputs):
        actual = _run(tile, batch, direction, trans)
        assert_close(actual, batch @ matrix, atol=2e-6, rtol=0)
        stats = _stats(tile, direction)
        assert len(stats["bm_gain"]) == len(batch)
        assert set(stats["bm_status"]) == {1.0}
        if len(batch) > 1 and batch.any():
            assert stats["bm_completion_round"][0] == 1
            assert stats["bm_failures"][0] == 0
            assert stats["bm_gain"][0] == 1
            assert stats["bm_completion_round"][1] > 1


@pytest.mark.parametrize(
    "limit,status,gain", [("factor", 2, 4), ("resolution", 3, 4), ("zero_resolution", 3, 1)]
)
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_limit_status_and_strict_comparison(limit, status, gain, batch, direction):
    """Limit termination publishes the final clipped attempt, separately from success."""
    io = _io()
    _enable(io)
    if limit == "factor":
        io.max_bm_factor = 2
    else:
        io.inp_res = 1 / 32
        io.max_bm_res = 0 if limit == "zero_resolution" else 1 / 8
    tile = _managed_tile(torch.full((16, 2), 0.75), io, direction, "cuda")
    actual = _run(tile, torch.ones(batch, 16), direction)
    assert_close(actual, torch.full((batch, 2), float(gain)), atol=0, rtol=0)
    stats = _stats(tile, direction)
    assert stats["bm_status"] == [status] * batch
    assert stats["bm_gain"] == [gain] * batch
    assert stats["bm_final_clipped_coordinates"] == [2] * batch
    assert stats["bm_failures"] == stats["bm_completion_round"]


@pytest.mark.parametrize("nm", [NM.NONE, NM.ABS_MAX])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_worst_case_switches_nm_for_only_active_rows(nm, direction):
    io = _io(BM.ITERATIVE_WORST_CASE)
    _enable(io)
    io.noise_management = nm
    io.max_bm_factor = 1
    matrix = torch.full((8, 2), 0.5)
    tile = _managed_tile(matrix, io, direction, "cuda")
    inputs = torch.stack([torch.tensor([1.0, -1.0] * 4), torch.ones(8)])
    assert_close(_run(tile, inputs, direction), inputs @ matrix, atol=1e-6, rtol=0)
    stats = _stats(tile, direction)
    assert stats["bm_gain"] == [1, 1]
    assert stats["bm_completion_round"] == [1, 2]
    assert stats["bm_failures"] == [0, 1]


@pytest.mark.parametrize("indexed", [False, True])
def test_indexed_scatter_publishes_once(indexed):
    config = SingleRPUConfig(
        device=ConstantStepDevice(w_min=-1.0, w_max=1.0, w_min_dtod=0.0, w_max_dtod=0.0),
        forward=_io(BM.NONE),
        backward=_io(),
    )
    _enable(config.backward)
    layer = AnalogConv2d(1, 8, 2, bias=False, rpu_config=config, use_indexed=indexed).cuda()
    layer.set_weights(torch.full((8, 1, 2, 2), 0.75))
    inputs = torch.zeros(2, 1, 3, 3, device="cuda", requires_grad=True)
    layer(inputs).sum().backward()
    expected = torch.tensor([[6.0, 12.0, 6.0], [12.0, 24.0, 12.0], [6.0, 12.0, 6.0]])
    assert_close(inputs.grad.cpu(), expected.expand(2, 1, 3, 3), atol=1e-6, rtol=0)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_disabled_strategy_matches_legacy(direction):
    matrix = torch.full((8, 2), 0.75)
    inputs = torch.ones(4, 8)
    io = _io()
    io.bm_per_vector = False
    legacy = _managed_tile(matrix, io, direction, "cuda")
    selected = _managed_tile(matrix, deepcopy(io), direction, "cuda")
    assert_close(
        _run(legacy, inputs, direction), _run(selected, inputs, direction), atol=0, rtol=0
    )


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_noise_does_not_create_late_first_hit_gain_tail(direction):
    """A large batch must not amplify newly noisy easy rows by the global round.

    No native random draws are claimed paired. The wide bound on all 4096
    outputs separates the legacy global-round tail from independent retries.
    """
    io = _io()
    _enable(io)
    io.out_noise = 0.3
    io.noise_management = NM.ABS_MAX
    matrix = torch.tensor([[0.9]])
    tile = _managed_tile(matrix, io, direction, "cuda")
    actual = _run(tile, torch.ones(4096, 1), direction)
    assert actual.abs().max() < 20, "late first hits acquired a global-round gain"
    stats = _stats(tile, direction)
    assert max(stats["bm_gain"]) <= 16
    assert set(stats["bm_status"]) == {1.0}


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_metadata_1000_still_allows_1024(batch, direction):
    io = _io()
    _enable(io)
    io.out_bound = 0.0005
    tile = _managed_tile(torch.tensor([[0.75]]), io, direction, "cuda")
    actual = _run(tile, torch.ones(batch, 1), direction)
    assert_close(actual, torch.full((batch, 1), 0.512), atol=1e-7, rtol=0)
    stats = _stats(tile, direction)
    assert stats["bm_gain"] == [1024] * batch
    assert stats["bm_status"] == [2] * batch
    assert stats["bm_failures"] == [11] * batch


@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_dense_transposes(trans, direction):
    matrix = torch.full((8, 3), 0.5)
    io = _io()
    _enable(io)
    tile = _managed_tile(matrix, io, direction, "cuda", trans)
    inputs = torch.stack([torch.tensor([1.0, -1.0] * 4), torch.ones(8)])
    assert_close(_run(tile, inputs, direction, trans), inputs @ matrix, atol=1e-6, rtol=0)


def test_deterministic_finite_ecram_write_parity():
    from aihwkit.simulator.presets.devices import EcRamPresetDevice
    from aihwkit.simulator.parameters import PulseType
    from aihwkit.simulator.tiles import AnalogTile

    # This finite-write fixture disables device randomness so equality has a
    # deterministic meaning. The real-checkpoint campaign retains original noise.
    device = EcRamPresetDevice(
        dw_min_dtod=0,
        dw_min_std=0,
        up_down_dtod=0,
        w_max_dtod=0,
        w_min_dtod=0,
        gamma_up_dtod=0,
        gamma_down_dtod=0,
    )
    config = SingleRPUConfig(device=device, forward=_io(), backward=_io())
    config.update.pulse_type = PulseType.DETERMINISTIC_IMPLICIT
    tiles = []
    for enabled in [False, True]:
        config.forward.bm_per_vector = config.backward.bm_per_vector = enabled
        tile = AnalogTile(4, 2, deepcopy(config)).cuda()
        tile.set_weights(torch.full((4, 2), 0.75))
        tile.set_learning_rate(0.1)
        tiles.append(tile)
    values = torch.ones(4, 2, device="cuda")
    assert_close(tiles[0].joint_forward(values), tiles[1].joint_forward(values), atol=0, rtol=0)
    errors = torch.ones(4, 4, device="cuda")
    assert_close(tiles[0].backward(errors), tiles[1].backward(errors), atol=0, rtol=0)
    initial = tiles[0].tile.get_weights().clone()
    for tile in tiles:
        tile.update(torch.ones(4, 2, device="cuda"), errors)
    assert_close(tiles[0].tile.get_weights(), tiles[1].tile.get_weights(), atol=0, rtol=0)
    assert not torch.equal(initial, tiles[0].tile.get_weights())


@pytest.mark.parametrize(
    "nm", [NM.NONE, NM.ABS_MAX, NM.CONSTANT, NM.MAX, NM.AVERAGE_ABS_MAX, NM.ABS_MAX_NP_SUM]
)
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("bm", [BM.ITERATIVE, BM.ITERATIVE_WORST_CASE])
def test_forward_backward_share_retry_state(nm, trans, bm):
    """Matching IO settings yield identical accepted outputs and complete retry state."""
    io = _io(bm)
    _enable(io)
    io.noise_management = nm
    io.inp_res = 1 / 64
    io.out_res = 1 / 1024
    matrix = torch.full((8, 3), 0.75)
    inputs = torch.stack([torch.tensor([1.0, -1.0] * 4), torch.ones(8), torch.zeros(8)])
    results, states = [], []
    for direction in ["forward", "backward"]:
        tile = _managed_tile(matrix, io, direction, "cuda", trans)
        results.append(_run(tile, inputs, direction, trans))
        states.append(_stats(tile, direction))
    assert_close(results[0], results[1], atol=0, rtol=0)
    assert states[0] == states[1]


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_unsupported_adc_split_uses_the_existing_policy(direction):
    io = _io()
    io.mv_type = AnalogMVType.POS_NEG_SEPARATE_DIGITAL_SUM
    explicit_legacy = deepcopy(io)
    explicit_legacy.bm_per_vector = False
    matrix = torch.full((8, 2), 0.5)
    selected = _managed_tile(matrix, io, direction, "cuda")
    legacy = _managed_tile(matrix, explicit_legacy, direction, "cuda")
    inputs = torch.ones(3, 8)
    assert_close(_run(selected, inputs, direction), _run(legacy, inputs, direction), atol=0, rtol=0)
    prefix = "f_iom" if direction == "forward" else "b_iom"
    assert f"rpucuda.{prefix}.bm_gain" not in selected.tile.dump_extra()


@pytest.mark.parametrize("forward_enabled", [False, True])
@pytest.mark.parametrize("backward_enabled", [False, True])
def test_direction_policies_are_selected_independently(forward_enabled, backward_enabled):
    from aihwkit.simulator.tiles import AnalogTile

    conf = SingleRPUConfig(
        device=ConstantStepDevice(w_min=-1.0, w_max=1.0, w_min_dtod=0.0, w_max_dtod=0.0),
        forward=_io(),
        backward=_io(),
    )
    conf.forward.out_bound = conf.backward.out_bound = 0.4
    conf.forward.bm_per_vector = forward_enabled
    conf.backward.bm_per_vector = backward_enabled
    tile = AnalogTile(1, 1, conf)
    tile.set_weights(torch.tensor([[0.75]]))
    tile = tile.cuda()
    values = torch.ones(4, 1, device="cuda")
    assert_close(tile.joint_forward(values), torch.full_like(values, 0.75), atol=0, rtol=0)
    assert_close(tile.backward(values), torch.full_like(values, 0.75), atol=0, rtol=0)
    state = tile.tile.dump_extra()
    assert ("rpucuda.f_iom.bm_gain" in state) == forward_enabled
    assert ("rpucuda.b_iom.bm_gain" in state) == backward_enabled


@pytest.mark.parametrize("indexed", [False, True])
def test_indexed_forward_and_backward_use_shared_bm(indexed):
    conf = SingleRPUConfig(
        device=ConstantStepDevice(w_min=-1.0, w_max=1.0, w_min_dtod=0.0, w_max_dtod=0.0),
        forward=_io(),
        backward=_io(),
    )
    conf.forward.noise_management = NM.ABS_MAX
    _enable(conf.forward)
    _enable(conf.backward)
    layer = AnalogConv2d(1, 8, 2, bias=False, rpu_config=conf, use_indexed=indexed).cuda()
    weights = torch.full((8, 1, 2, 2), 0.75)
    layer.set_weights(weights)
    values = torch.stack(
        [
            torch.ones(1, 3, 3),
            torch.tensor([[[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]]]),
        ]
    )
    # AbsMax NM=.125 still forces raw forward ADC retries; restored output
    # stays below the separate Python autograd clipping threshold.
    values = (values * 0.125).cuda().requires_grad_()
    output = layer(values)
    assert_close(output, torch.nn.functional.conv2d(values, weights.cuda()), atol=0, rtol=0)
    output.sum().backward()
    expected = torch.tensor([[6.0, 12.0, 6.0], [12.0, 24.0, 12.0], [6.0, 12.0, 6.0]])
    assert_close(values.grad.cpu(), expected.expand(2, 1, 3, 3), atol=0, rtol=0)
    state = next(layer.analog_tiles()).tile.dump_extra()
    assert state["rpucuda.f_iom.bm_gain"].count(4.0) == 4
    assert state["rpucuda.f_iom.bm_gain"].count(1.0) == 4
    assert state["rpucuda.b_iom.bm_gain"] == [8.0] * 8
