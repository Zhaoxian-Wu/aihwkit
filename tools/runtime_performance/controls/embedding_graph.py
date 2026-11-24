"""Process-local opt-in embedding graph manager; default off."""
import torch
import weakref

_enabled = False
_maximum_rows = 0
_variant = 0
_stats = dict(constructed=0, fast=0, overflow_fallback=0, invalidated=0,
              graph_absmax_kernel_replays=0, retained_graph_scratch_forwards=0)
_caches = weakref.WeakKeyDictionary()


def configure(maximum_backward_rows):
    global _maximum_rows
    assert maximum_backward_rows > 0
    _maximum_rows = int(maximum_backward_rows)


def set_enabled(value):
    global _enabled
    _enabled = bool(value)


def set_variant(value):
    """Separate captured kernels for performance flags varied by a diagnostic."""
    global _variant
    _variant = int(value)


def counters():
    return dict(_stats)


def try_forward(ctx, context, token_ids, tile, chunk_size, weights):
    if not _enabled:
        return None
    if (token_ids.numel() > _maximum_rows or chunk_size < 2 or
            token_ids.numel() % chunk_size == 1 or not token_ids.is_contiguous() or
            not tile.non_blocking or tile.get_mapping_scales() is None):
        return None
    from speculative_embedding import SpeculativeEmbedding
    owner = (id(tile.tile), weights.data_ptr(), _maximum_rows)
    cache = _caches.get(tile)
    if cache is None or cache['owner'] != owner:
        if cache is not None:
            _stats['invalidated'] += 1
        cache = dict(owner=owner, entries={})
        # Weak tile keys plus weak tile proxies inside each entry avoid retaining
        # dead models. No graph/cache attribute enters AIHWKit's __getstate__.
        _caches[tile] = cache
    key = (tuple(token_ids.shape), token_ids.device.index,
           torch.cuda.current_stream(token_ids.device).cuda_stream, chunk_size, _variant)
    candidate = cache['entries'].get(key)
    if candidate is None:
        candidate = SpeculativeEmbedding(tile, token_ids,
            maximum_backward_rows=_maximum_rows, chunk_size=chunk_size)
        cache['entries'][key] = candidate
        result, candidate.first_output = candidate.first_output, None
        _stats['constructed'] += 1
    else:
        fast, fallback = candidate.fast_reads, candidate.fallback_reads
        result = candidate(token_ids)
        _stats['fast'] += candidate.fast_reads-fast
        _stats['overflow_fallback'] += candidate.fallback_reads-fallback
        replayed = candidate.fast_reads-fast
        _stats['graph_absmax_kernel_replays'] += replayed*candidate.capture_features['absmax']
        if candidate.capture_features['retained_scratch']:
            _stats['retained_graph_scratch_forwards'] += replayed
    ids = token_ids.reshape(-1)
    ctx.context = context
    ctx.vocab_size = tile.out_size
    ctx.width = tile.in_size
    ctx.save_for_backward(ids)
    return result.reshape(*token_ids.shape, tile.in_size)
