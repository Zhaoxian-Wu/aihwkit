"""Default-off scalar mapping read; native NM and DAC share exact prepared values."""
import ctypes
import hashlib
import os
from pathlib import Path

import torch
from strict_head import normalization


class View(ctypes.Structure):
    _fields_=[('errors',ctypes.c_void_p),('scales',ctypes.c_void_p),
              ('active',ctypes.c_void_p),('mapping',ctypes.c_void_p),
              ('width',ctypes.c_size_t),('batch',ctypes.c_size_t),('channels',ctypes.c_size_t)]


_enabled=False
_library=None
_hits=0
_rounds=0
_fallbacks=0


def set_enabled(enabled):
    global _enabled,_library
    if enabled and _library is None:
        path=Path(os.environ['SOUT_PREPARED_CONTROL_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='09395ec1a56ae74126832c889373dd32ff67fc408cf42620e17d1a5c6a1c13ee'
        _library=ctypes.CDLL(None)
        _library.sout_prepared_head_begin.argtypes=[ctypes.POINTER(View),ctypes.c_void_p]
        _library.sout_prepared_head_end.argtypes=[ctypes.POINTER(ctypes.c_ulonglong)]*2
    _enabled=bool(enabled)


def counters():
    return dict(reads=_hits,dac_rounds=_rounds,fallbacks=_fallbacks)


def read(tile,errors,mapping):
    global _hits,_rounds,_fallbacks
    if not _enabled:
        return None
    # Only the scalar path has a measured benefit. Keep channel mapping and
    # unsupported configurations on the original materialized implementation.
    supported=(errors.dtype==torch.float32 and errors.is_cuda and errors.is_contiguous()
               and not errors.requires_grad and errors.numel()>0 and errors.shape[-1]>0
               and errors.numel()//errors.shape[-1]>=2 and mapping.numel()==1
               and mapping.dtype==errors.dtype and mapping.is_cuda and mapping.is_contiguous()
               and not tile.analog_bias and not tile.in_trans and not tile.out_trans
               and not torch.cuda.is_current_stream_capturing())
    if supported:
        io=tile.tile.get_meta_parameters().backward_io
        supported=(str(io.noise_management).lower().endswith('absmax')
                   and str(io.bound_management).lower().endswith('iterative')
                   and 'onepass' in str(io.mv_type).lower().replace('_','')
                   and not io.bm_per_vector and io.inp_noise==0 and not io.inp_sto_round)
    if not supported:
        _fallbacks+=1
        return None
    scale,active=normalization(errors)
    # These tiny row/scalar checks establish finite prepared values. With
    # positive finite original L2 scale, |error/scale| is bounded; |m|<=1
    # cannot overflow. Inactive rows select +zero before mapping, even for NaN.
    if not bool((torch.isfinite(scale)&(scale>0)).all()) or not bool((torch.isfinite(mapping)&(mapping.abs()<=1)).all()):
        _fallbacks+=1
        return None
    view=View(errors.data_ptr(),scale.data_ptr(),active.data_ptr(),mapping.data_ptr(),
              errors.shape[-1],errors.numel()//errors.shape[-1],1)
    stream=torch.cuda.current_stream(errors.device).cuda_stream
    assert _library.sout_prepared_head_begin(ctypes.byref(view),stream)==0
    maximum,dac=ctypes.c_ulonglong(0),ctypes.c_ulonglong(0)
    try:
        gradient=tile.tile.backward(errors,tile.analog_bias,tile.out_trans,tile.in_trans,tile.non_blocking)
    finally:
        assert _library.sout_prepared_head_end(ctypes.byref(maximum),ctypes.byref(dac))==0
    assert maximum.value==1 and dac.value>=1,'Prepared head NM/DAC did not both activate'
    _hits+=1
    _rounds+=dac.value
    return scale,gradient,active
