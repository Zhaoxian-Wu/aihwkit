"""Prepare the same mapped native embedding input with fewer dense temporaries.

Every chunk still executes its original native backward, including NM/BM,
DAC/ADC and output noise. No digital weight lookup is performed here.
"""
import ctypes
import torch

_mode = 0
_hits = 0
_chunks = 0


def set_mode(mode):
    global _mode
    assert mode in [0, 1, 2]
    _mode = int(mode)


def mode():
    return _mode


def counters():
    return dict(forwards=_hits, chunks=_chunks)


def try_forward(ctx, context, token_ids, tile, chunk_size, library, weights):
    """Return None for unsupported periphery/mapping; caller retains fallback.

    The caller already proved the original scoped path's zero-preserving IO
    conditions and finite physical weights. mode1 maps the sparse nonzero
    entries directly; mode2 also reuses one zero-filled input buffer.
    """
    global _hits, _chunks
    from aihwkit.simulator.tiles.periphery import TileWithPeriphery
    if (getattr(tile.pre_backward, '__func__', None) is not TileWithPeriphery.pre_backward
            or getattr(tile.post_backward, '__func__', None) is not TileWithPeriphery.post_backward
            or not token_ids.numel() or chunk_size <= 0):
        return None
    mapping = tile.get_mapping_scales()
    if mapping is not None:
        if (not mapping.is_cuda or mapping.dtype != torch.float32 or not mapping.is_contiguous()
                or mapping.numel() not in [1, tile.out_size]):
            return None
        # Positive, finite normal numbers make 0*m exactly +0 and 1*m exactly
        # m. Other cases retain the original dense Torch multiply/fallback.
        normal = torch.finfo(torch.float32).tiny
        if not bool((torch.isfinite(mapping) & (mapping >= normal)).all()):
            return None
        mapping = mapping.reshape(-1)
    from fused_embedding_manager import try_forward as try_fused
    fused_result = try_fused(ctx, context, token_ids, tile, chunk_size, weights)
    if fused_result is not None:
        _hits += 1
        _chunks += (token_ids.numel()+chunk_size-1)//chunk_size
        return fused_result
    from embedding_graph import try_forward as try_graph
    graph_result = try_graph(ctx, context, token_ids, tile, chunk_size, weights)
    if graph_result is not None:
        _hits += 1
        _chunks += (token_ids.numel()+chunk_size-1)//chunk_size
        return graph_result
    ids = token_ids.reshape(-1)
    scratch = None
    if _mode == 2:
        scratch = torch.zeros(min(chunk_size, ids.numel()), tile.out_size,
                              device=ids.device, dtype=context.dtype)
    outputs = []
    previous = None
    if hasattr(library, 'sout_input_weight_hint'):
        library.sout_input_weight_hint.argtypes = [ctypes.c_void_p]
        library.sout_input_weight_hint(weights.data_ptr())
    # Only this validated preparation can prove the exact maximum of its input.
    if hasattr(library, 'sout_absmax_proof'):
        library.sout_absmax_proof.argtypes = [ctypes.c_void_p]
    try:
        for chunk in ids.split(chunk_size):
            if scratch is None:
                prepared = torch.zeros(chunk.numel(), tile.out_size,
                                       device=ids.device, dtype=context.dtype)
            else:
                if previous is not None:
                    scratch[:previous.numel()].scatter_(1, previous[:, None], 0.)
                prepared = scratch[:chunk.numel()]
            if mapping is None:
                prepared.scatter_(1, chunk[:, None], 1.)
            else:
                active = mapping.view(1, 1).expand(chunk.numel(), 1) if mapping.numel() == 1 else mapping[chunk, None]
                prepared.scatter_(1, chunk[:, None], active)
            if hasattr(library, 'sout_absmax_proof'):
                library.sout_absmax_proof(prepared.data_ptr())
            library.sout_scoped_hint(chunk.data_ptr(), chunk.numel(), tile.out_size, tile.in_size)
            try:
                result = tile.tile.backward(prepared, tile.analog_bias, tile.out_trans,
                                            tile.in_trans, tile.non_blocking)
                outputs.append(tile.post_backward(result, result.dim()-1, ctx=None))
            finally:
                library.sout_scoped_hint(None, 0, 0, 0)
                if hasattr(library, 'sout_absmax_proof'):
                    library.sout_absmax_proof(None)
            previous = chunk
            _chunks += 1
    finally:
        if hasattr(library, 'sout_absmax_proof'):
            library.sout_absmax_proof(None)
        if hasattr(library, 'sout_input_weight_hint'):
            library.sout_input_weight_hint(None)
    ctx.context = context
    ctx.vocab_size = tile.out_size
    ctx.width = tile.in_size
    ctx.save_for_backward(ids)
    _hits += 1
    return torch.cat(outputs).reshape(*token_ids.shape, tile.in_size)
