"""Default-off head forward: retain every ADC operation and append RN mapping."""
import ctypes
import hashlib
import os
from pathlib import Path

import torch

_enabled = False
_installed = False
_library = None
_reads = 0
_rounds = 0
_fallbacks = 0


def set_enabled(enabled):
    global _enabled, _library
    if enabled and _library is None:
        path = Path(os.environ['SOUT_OUTPUT_MAPPING_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == 'ce2a3902f85d850d09725c2669dfe571b4374f6ec4afc9a1cd30e58bf870c6b7'
        _library = ctypes.CDLL(None)
        _library.sout_output_mapping_begin.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_size_t]*3 + [ctypes.c_void_p]
        _library.sout_output_mapping_end.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]*3
    _enabled = bool(enabled)


def counters():
    return dict(reads=_reads, mapped_rounds=_rounds, fallbacks=_fallbacks)


def read(tile, inputs):
    global _reads, _rounds, _fallbacks
    from aihwkit.simulator.tiles.periphery import TileWithPeriphery
    from aihwkit.simulator.tiles.rpucuda import RPUCudaSimulatorTileWrapper
    # Reject a custom getter before calling it: the original fallback owns
    # that call, including any side effects of an overridden implementation.
    if getattr(tile.get_mapping_scales, '__func__', None) is not TileWithPeriphery.get_mapping_scales:
        _fallbacks += 1
        return None
    mapping = tile.get_mapping_scales()
    supported = (inputs.is_cuda and inputs.dtype == torch.float32 and inputs.is_contiguous()
                 and inputs.dim() >= 2 and inputs.shape[-1] == tile.in_size
                 and inputs.numel()//inputs.shape[-1] >= 2
                 and not tile.in_trans and not tile.out_trans and not tile.analog_bias
                 and tile.input_range is None
                 and (not tile.handle_output_bound or getattr(tile.get_forward_out_bound,'__func__',None)
                      is RPUCudaSimulatorTileWrapper.get_forward_out_bound)
                 and getattr(tile.get_mapping_scales,'__func__',None) is TileWithPeriphery.get_mapping_scales
                 and getattr(tile.pre_forward, '__func__', None) is TileWithPeriphery.pre_forward
                 and getattr(tile.post_forward, '__func__', None) is TileWithPeriphery.post_forward
                 and mapping is not None and mapping.numel() == 1 and mapping.is_contiguous()
                 and mapping.device == inputs.device and mapping.dtype == inputs.dtype
                 and not hasattr(tile.rpu_config.pre_post, 'periph_quant')
                 and not torch.cuda.is_current_stream_capturing())
    if supported:
        io = tile.tile.get_meta_parameters().forward_io
        supported = (str(io.noise_management).lower().endswith('absmax')
                     and str(io.bound_management).lower().endswith('iterative')
                     and 'onepass' in str(io.mv_type).lower().replace('_', '')
                     and not io.bm_per_vector and not io.out_sto_round
                     and io.w_noise == io.ir_drop == io.r_series == io.w_read_asymmetry_dtod == io.v_offset_std == 0)
    if supported:
        supported = bool((torch.isfinite(mapping) & (mapping > 0) & (mapping <= 1)).all())
    if not supported:
        _fallbacks += 1
        return None
    is_test = not tile.training
    prepared = tile.pre_forward(inputs, inputs.dim()-1, is_test, None)
    assert prepared.data_ptr() == inputs.data_ptr()
    stream = torch.cuda.current_stream(inputs.device).cuda_stream
    assert _library.sout_output_mapping_begin(prepared.data_ptr(), mapping.data_ptr(),
        tile.in_size, tile.out_size, prepared.numel()//prepared.shape[-1], stream) == 0
    binds, queries, rounds = (ctypes.c_ulonglong(0) for _ in range(3))
    try:
        output = tile.tile.forward(prepared, tile.analog_bias, tile.in_trans, tile.out_trans,
                                   is_test, tile.non_blocking)
    finally:
        assert _library.sout_output_mapping_end(ctypes.byref(binds), ctypes.byref(queries),
                                                ctypes.byref(rounds)) == 0
    if rounds.value:
        # Standard post_forward queries the physical bound, but inserts a
        # gradient-clamp mask only with ctx!=None. This path always uses None.
        # Preserve the standard pure metadata query; native BM stays unchanged.
        if tile.handle_output_bound:
            tile.get_forward_out_bound()
        assert binds.value == 1 and queries.value == rounds.value
        _reads += 1
        _rounds += rounds.value
        return output
    _fallbacks += 1
    return tile.post_forward(output, output.dim()-1, is_test, None)


def install():
    global _installed
    if _installed:
        return
    from scaled_analog_linear import _ScalingMVM
    original = _ScalingMVM.forward

    def forward(ctx, context, inputs, tile, normalize_backward):
        if _enabled and normalize_backward:
            ctx.context = context
            ctx.tile = tile
            ctx.normalize_backward = normalize_backward
            ctx.save_for_backward(inputs)
            result = read(tile, inputs)
            if result is not None:
                return result
        return original(ctx, context, inputs, tile, normalize_backward)

    _ScalingMVM.forward = staticmethod(forward)
    _installed = True
