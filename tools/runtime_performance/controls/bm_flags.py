"""Default-off, single-worker frozen head BM adapter; research only."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import weakref
import torch
from fused_embedding_manager import io_signature

_enabled=False
_audit_only=False
_installed=False
_library=None
_caches=weakref.WeakKeyDictionary()
_stats=dict(reads=0,unsupported=0,seen=0,discarded=0,clean_probes=0,terminal=0,
            warm=0,ABI_rejected=0,mismatch=0,probes=0,observed_any=0)
_FIELDS=['seen','discarded','clean_probes','terminal','warm','ABI_rejected','mismatch','probes','observed_any']
LIBRARY_SHA='3daf06bc98532a8247f59508433b2c40cc9e3573ff7f125f48646418696ac854'


def set_enabled(enabled,*,audit_only=False):
    global _enabled,_audit_only,_library
    if enabled and _library is None:
        path=Path(os.environ['SOUT_BM_FLAGS_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==LIBRARY_SHA
        proof=json.loads((Path(__file__).resolve().parent/'certified-flags-audit.json').read_text())
        assert proof['independent_saved_receipt_audit_passed']
        assert proof['library_sha256']=='4f401a435992fe45f0f4a4d418a54359bc4071480a2ec55b56ac897ef7267dbb'
        bound=proof['universal_SDK_normal_bound']
        assert bound['visited_each_factor']==2**32 and bound['nonfinite']==0
        assert bound['RN_product_upper_bound']<8
        _library=ctypes.CDLL(None)
        _library.sout_bm_flags_begin.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,
            ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p]+[ctypes.c_float]*5+[
            ctypes.c_int]+[ctypes.c_float]*3+[ctypes.c_char_p,ctypes.c_int]
        _library.sout_bm_flags_end.argtypes=[ctypes.POINTER(ctypes.c_ulonglong),ctypes.c_size_t]
        _library.sout_bm_flags_host_abi.argtypes=[ctypes.POINTER(ctypes.c_size_t)]
    _enabled=bool(enabled);_audit_only=bool(audit_only)


def counters():return dict(_stats)


def last_abi():
    values=(ctypes.c_size_t*4)()
    _library.sout_bm_flags_host_abi(values)
    return dict(kind='native BM method via PLT; pinned layout checked against original getters',
        manager_bytes=values[0],round_offset=values[1],host_any_offset=values[2],raw_output_offset=values[3])


def read(original,tile,inputs):
    if not _enabled:return original(tile,inputs)
    from aihwkit.simulator import rpu_base
    from aihwkit.simulator.configs import SingleRPUConfig
    from aihwkit.simulator.presets.devices import EcRamPresetDevice
    from aihwkit.simulator.tiles.periphery import TileWithPeriphery
    supported=(type(tile.rpu_config) is SingleRPUConfig and type(tile.rpu_config.device) is EcRamPresetDevice
        and type(tile.tile).__module__.startswith('aihwkit.simulator.rpu_base')
        and getattr(tile.get_mapping_scales,'__func__',None) is TileWithPeriphery.get_mapping_scales
        and tile.non_blocking and not tile.in_trans and not tile.out_trans and not tile.analog_bias
        and tile.input_range is None and not hasattr(tile.rpu_config.pre_post,'periph_quant')
        and inputs.is_cuda and inputs.dtype==torch.float32 and inputs.is_contiguous()
        and inputs.dim()>=2 and inputs.shape[-1]==tile.in_size
        and tile.in_size in (128,256) and tile.out_size>=4096
        and inputs.numel()//tile.in_size>=2)
    if not supported or torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(inputs.device)!=(10,3):
        _stats['unsupported']+=1;return original(tile,inputs)
    native=tile.tile.get_meta_parameters().forward_io
    signature=io_signature(tile.rpu_config.forward,native)
    mapping=tile.get_mapping_scales()
    if (signature is None or native.out_noise<=0 or mapping is None or mapping.numel()!=1
        or not mapping.is_contiguous() or mapping.device!=inputs.device or mapping.dtype!=inputs.dtype
        or not bool((torch.isfinite(mapping)&(mapping>0)&(mapping<=1)).all())):
        _stats['unsupported']+=1;return original(tile,inputs)
    image=Path(rpu_base.__file__)
    stream=torch.cuda.current_stream(inputs.device).cuda_stream
    key=(id(tile.tile),signature,inputs.device.index,stream)
    cache=_caches.get(tile)
    if cache is None or cache['key']!=key:
        assert hashlib.sha256(image.read_bytes()).hexdigest()=='1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475'
        logical=512*torch.cuda.get_device_properties(inputs.device).multi_processor_count*2
        cache=dict(key=key,private=torch.empty(logical*48,device=inputs.device,dtype=torch.uint8),
            host=torch.empty(1,dtype=torch.int32,pin_memory=True),image=str(image).encode())
        _caches[tile]=cache
    private,host=cache['private'],cache['host']
    code=_library.sout_bm_flags_begin(private.data_ptr(),private.numel(),host.data_ptr(),
        tile.out_size,inputs.numel()//tile.in_size,stream,mapping.data_ptr(),native.out_noise,
        native.out_bound,native.out_res,native.out_scale,native.out_asymmetry,int(native.bm_test_negative_bound),
        native.max_bm_factor,native.max_bm_res,native.inp_res,cache['image'],int(_audit_only))
    assert code==0,code
    stats=(ctypes.c_ulonglong*9)()
    try:
        result=original(tile,inputs)
    finally:
        code=_library.sout_bm_flags_end(stats,9)
        _stats['reads']+=1
        for k,v in zip(_FIELDS,stats,strict=True):_stats[k]+=v
        assert code==0,(code,list(stats))
    return result


def install():
    global _installed
    if _installed:return
    import output_mapping
    original=output_mapping.read
    def wrapped(tile,inputs):return read(original,tile,inputs)
    output_mapping.read=wrapped
    _installed=True
