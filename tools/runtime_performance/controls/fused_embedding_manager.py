"""Default-off research cache for the frozen C35 single-worker synchronous recipe.

The research embedding-preparation adapter calls this only when enabled.
Kernel/IO proof is114321; lifetime, cached RNG and retiled geometry proof is114354. No generic async or
concurrent RPU support is claimed.
"""
import hashlib
import math
import os
from pathlib import Path
import weakref

import torch

from fused_embedding import FusedEmbedding, f32, resolution

_enabled=False
_maximum_rows=0
_threads=512
_library_path=None
_caches=weakref.WeakKeyDictionary()
_stats=dict(constructed=0,fast=0,overflow_fallback=0,unsupported=0,invalidated=0)

ZERO_IO_FIELDS=('inp_noise','inp_asymmetry','out_asymmetry','out_noise_std',
    'out_nonlinearity','out_nonlinearity_std','slope_calibration','w_noise',
    'ir_drop','r_series','w_read_asymmetry_dtod','v_offset_std')
NUMERIC_IO_FIELDS=('inp_bound','out_bound','out_noise','out_scale','nm_thres',
                   'max_bm_factor','max_bm_res',*ZERO_IO_FIELDS)
BOOL_IO_FIELDS=('is_perfect','bm_per_vector','inp_sto_round','out_sto_round',
                'bm_test_negative_bound')


def enum_name(value):
    return str(value).split('.')[-1].replace('_','').lower()


def io_signature(config,native):
    """Return None before any native read if a physical setting is unsupported.

    AIHWKit native metadata stores initialized physical converter resolutions;
    Python config stores normalized resolutions. Compare after the exact FP32
    conversion proved in V18_IO_METADATA_PREFLIGHT.json.
    """
    for obj in (config,native):
        if (enum_name(obj.bound_management)!='iterative' or obj.bm_per_vector
                or enum_name(obj.noise_management)!='absmax' or obj.nm_thres!=0
                or enum_name(obj.mv_type)!='onepass' or obj.is_perfect
                or obj.inp_bound!=1 or obj.inp_sto_round or obj.out_sto_round
                or any(getattr(obj,name)!=0 for name in ZERO_IO_FIELDS)
                or not math.isfinite(obj.out_noise) or obj.out_noise<0
                or not math.isfinite(obj.out_bound) or obj.out_bound<=0
                or not math.isfinite(obj.out_scale)
                or getattr(obj,'v_offset_vec',[])):
            return None
    for name in NUMERIC_IO_FIELDS:
        if f32(getattr(config,name))!=f32(getattr(native,name)):
            return None
    for name in BOOL_IO_FIELDS:
        if bool(getattr(config,name))!=bool(getattr(native,name)):
            return None
    if (native.inp_res!=resolution(config.inp_res,config.inp_bound)
            or native.out_res!=resolution(config.out_res,config.out_bound)):
        return None
    return tuple(getattr(native,name) for name in (*NUMERIC_IO_FIELDS,*BOOL_IO_FIELDS,
                                                  'inp_res','out_res'))


def configure(maximum_rows,physical_threads=512):
    global _maximum_rows,_threads
    assert maximum_rows>0 and physical_threads in (64,128,256,512)
    _maximum_rows=int(maximum_rows)
    _threads=int(physical_threads)


def set_enabled(value):
    global _enabled,_library_path
    if value and _library_path is None:
        path=Path(os.environ['SOUT_FUSED_EMBEDDING_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='8d6ca3bfff16ff77cdb17b3b5f4f6dc56f7d14c0f1cdf1e6eef7590ad8ce58f4'
        _library_path=path
    _enabled=bool(value)


def counters():
    return dict(_stats)


def try_forward(ctx,context,token_ids,tile,chunk_size,weights):
    if not _enabled:
        return None
    from aihwkit.simulator.tiles.periphery import TileWithPeriphery
    from aihwkit.simulator.configs import SingleRPUConfig
    from aihwkit.simulator.presets.devices import EcRamPresetDevice
    # These checks precede getter calls, preserving custom fallback side effects.
    if (getattr(tile.get_mapping_scales,'__func__',None) is not TileWithPeriphery.get_mapping_scales
            or getattr(tile.pre_backward,'__func__',None) is not TileWithPeriphery.pre_backward
            or getattr(tile.post_backward,'__func__',None) is not TileWithPeriphery.post_backward):
        _stats['unsupported']+=1
        return None
    supported=(type(tile.rpu_config) is SingleRPUConfig
        and type(tile.rpu_config.device) is EcRamPresetDevice
        and type(tile.tile).__module__.startswith('aihwkit.simulator.rpu_base')
        and tile.non_blocking and not tile.in_trans and not tile.out_trans and not tile.analog_bias
        and tile.input_range is None and not hasattr(tile.rpu_config.pre_post,'periph_quant')
        and chunk_size==128 and 2*chunk_size<=token_ids.numel()<=_maximum_rows
        and token_ids.numel()%chunk_size==0 and token_ids.dtype==torch.int64
        and token_ids.is_cuda and token_ids.is_contiguous() and context.dtype==torch.float32
        and weights.is_cuda and weights.device==token_ids.device and weights.dtype==torch.float32
        and tuple(weights.shape)==(tile.out_size,tile.in_size) and weights.stride()==(1,tile.out_size))
    if not supported:
        _stats['unsupported']+=1
        return None
    if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(token_ids.device)!=(10,3):
        _stats['unsupported']+=1
        return None
    native=tile.tile.get_meta_parameters().backward_io
    signature=io_signature(tile.rpu_config.backward,native)
    mapping=tile.get_mapping_scales()
    if (signature is None or mapping is None or mapping.dtype!=torch.float32
            or mapping.device!=token_ids.device or not mapping.is_contiguous()
            or mapping.numel() not in (1,tile.out_size)):
        _stats['unsupported']+=1
        return None
    # Keep the original finite-physical-weight proof and positive-normal mapping.
    if (not bool(torch.isfinite(weights).all())
            or not bool((torch.isfinite(mapping)&(mapping>=torch.finfo(torch.float32).tiny)).all())):
        _stats['unsupported']+=1
        return None
    elements=tile.in_size*chunk_size
    props=torch.cuda.get_device_properties(token_ids.device)
    # sm103 B300 maxThreadsPerBlock1024, verified by the standalone ABI gate.
    logical=512*min((elements+511)//512,props.multi_processor_count*2)
    if elements//logical>=4 or logical%_threads:
        _stats['unsupported']+=1
        return None
    owner=(id(tile.tile),weights.data_ptr(),signature,repr(tile.rpu_config.backward),
           mapping.numel(),_maximum_rows,_threads)
    cache=_caches.get(tile)
    if cache is None or cache['owner']!=owner:
        if cache is not None:_stats['invalidated']+=1
        cache=dict(owner=owner,entries={})
        _caches[tile]=cache
    key=(tuple(token_ids.shape),token_ids.device.index,
         torch.cuda.current_stream(token_ids.device).cuda_stream,chunk_size)
    candidate=cache['entries'].get(key)
    if candidate is None:
        candidate=FusedEmbedding(tile,token_ids,_library_path,chunk_size)
        assert candidate.logical_threads==logical
        # Same C API used by the frozen complementary geometry gate. Preserve
        # logical IDs/stride; only the physical CTA shape is varied.
        launch=candidate.launch
        threads=_threads
        def retiled(*arguments):
            arguments=list(arguments)
            arguments[-2]=threads
            return launch(*arguments)
        candidate.launch=retiled
        cache['entries'][key]=candidate
        output,candidate.first_output=candidate.first_output,None
        _stats['constructed']+=1
    else:
        fast,fallback=candidate.fast_reads,candidate.fallback_reads
        output=candidate(token_ids)
        _stats['fast']+=candidate.fast_reads-fast
        _stats['overflow_fallback']+=candidate.fallback_reads-fallback
    ctx.context=context
    ctx.vocab_size=tile.out_size
    ctx.width=tile.in_size
    ctx.save_for_backward(token_ids.reshape(-1))
    return output.reshape(*token_ids.shape,tile.in_size)
