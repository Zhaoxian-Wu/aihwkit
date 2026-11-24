"""Default-off frozen SingleRPU head-row reuse; no precision/IO/RNG changes."""
import ctypes,hashlib,json,os,time,weakref
from pathlib import Path
import torch
from fused_embedding_manager import io_signature
_enabled=False
_audit=False
_installed=False
_library=None
_caches=weakref.WeakKeyDictionary()
_stats=dict(reads=0,unsupported=0,created=0,invalidated=0,seen=0,original=0,subset=0,unchanged=0,native_unsupported=0,cuda_errors=0,changed_rows=0)
_FIELDS=['seen','original','subset','unchanged','native_unsupported','cuda_errors','changed_rows']
_last={}
_setup_seconds=0.
LIBRARY_SHA='4d5239eb1724a4530b3be74925e1256ed82323fab17ec6a9f468de6360103602'
_BLAS_SHA=['031ce6c2cbfbb9468f040527cab5c599069ce5609e73e28f87503881063eac21','10b5e6631cf8115c661eb895ed1533826308b58f7956466f53d236a40c9b622c']

def set_enabled(value):
    global _enabled,_library,_setup_seconds
    if value and _library is None:
        from aihwkit.simulator import rpu_base
        started=time.perf_counter();path=Path(os.environ['SOUT_ROW_REUSE_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==LIBRARY_SHA
        proof=json.loads((Path(__file__).resolve().parent/'native-row-parent-audit.json').read_text())
        assert proof['independent_actual_native_rows_observer_audit_passed'] and proof['job']==116740
        assert proof['all_native_handle_raw_candidates_exact']
        _library=ctypes.CDLL(None)
        _library.sout_row_reuse_begin.argtypes=[ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int]+[ctypes.c_void_p]*6+[ctypes.c_char_p]+[ctypes.c_void_p]*3
        _library.sout_row_reuse_end.argtypes=[ctypes.POINTER(ctypes.c_ulonglong),ctypes.c_size_t]
        _library.sout_row_reuse_blas_path.argtypes=[ctypes.c_int];_library.sout_row_reuse_blas_path.restype=ctypes.c_char_p
        for which,digest in enumerate(_BLAS_SHA):
            name=_library.sout_row_reuse_blas_path(which);assert name
            assert hashlib.sha256(Path(name.decode()).read_bytes()).hexdigest()==digest
        _setup_seconds=time.perf_counter()-started
    _enabled=bool(value)

def set_audit_enabled(value):
    global _audit
    _audit=bool(value)

def counters():return dict(_stats)
def last():return dict(_last)
def setup_seconds():return _setup_seconds

def read(original,tile,inputs):
    global _last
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
        and tile.in_size in (128,256) and tile.out_size==128256
        and (tile.in_size,inputs.numel()//tile.in_size) in {(128,1024),(128,40960),(128,81920),(256,1024),(256,40960),(256,61440)})
    if not supported or torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(inputs.device)!=(10,3):
        _stats['unsupported']+=1;return original(tile,inputs)
    modifier=getattr(tile.rpu_config,'modifier',None)
    if modifier is not None and str(modifier.type).split('.')[-1].lower()!='none':
        _stats['unsupported']+=1;return original(tile,inputs)
    native=tile.tile.get_meta_parameters().forward_io
    signature=io_signature(tile.rpu_config.forward,native);mapping=tile.get_mapping_scales()
    if (signature is None or native.inp_res<2**-16 or mapping is None or mapping.numel()!=1
        or mapping.device!=inputs.device or mapping.dtype!=inputs.dtype or not mapping.is_contiguous()
        or not bool((torch.isfinite(mapping)&(mapping>0)&(mapping<=1)).all())
        or not bool(torch.isfinite(inputs).all())):
        _stats['unsupported']+=1;return original(tile,inputs)
    weights=tile._get_tile_weights_ref()
    if not bool((torch.isfinite(weights)&((weights==0)|(weights.abs()>=2**-60))&(weights.abs()<=16)).all()):
        _stats['unsupported']+=1;return original(tile,inputs)
    stream=torch.cuda.current_stream(inputs.device).cuda_stream;batch=inputs.numel()//tile.in_size
    image=Path(rpu_base.__file__)
    key=(id(tile.tile),signature,inputs.device.index,stream,batch,tile.in_size,_audit)
    cache=_caches.get(tile)
    if cache is None or cache['key']!=key:
        assert hashlib.sha256(image.read_bytes()).hexdigest()=='1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475'
        if cache is not None:_stats['invalidated']+=1
        cache=dict(key=key,snapshot=torch.empty((batch,tile.in_size),device=inputs.device,dtype=torch.float32),
            rows=torch.empty(batch,device=inputs.device,dtype=torch.int32),
            count=torch.empty(1,device=inputs.device,dtype=torch.int32),
            host=torch.empty(1,pin_memory=True,dtype=torch.int32),image=str(image).encode())
        if _audit:
            cache.update(reference=torch.empty((batch,tile.out_size),device=inputs.device),
                bad=torch.empty(1,device=inputs.device,dtype=torch.int64),
                host_bad=torch.empty(1,pin_memory=True,dtype=torch.int64))
        _caches[tile]=cache;_stats['created']+=1
    code=_library.sout_row_reuse_begin(tile.out_size,batch,tile.in_size,stream,cache['snapshot'].data_ptr(),
        cache['rows'].data_ptr(),cache['count'].data_ptr(),cache['host'].data_ptr(),weights.data_ptr(),cache['image'],
        cache['reference'].data_ptr() if _audit else None,cache['bad'].data_ptr() if _audit else None,
        cache['host_bad'].data_ptr() if _audit else None)
    assert code==0,code
    stats=(ctypes.c_ulonglong*78)()
    try:result=original(tile,inputs)
    finally:
        code=_library.sout_row_reuse_end(stats,78);assert code==0
        _stats['reads']+=1
        for k,v in zip(_FIELDS,stats,strict=False):_stats[k]+=v
        _last=dict(seen=stats[0],original=stats[1],subset=stats[2],unchanged=stats[3],
            unsupported=stats[4],cuda_errors=stats[5],total_changed=stats[6],
            CUBLAS_math=stats[7],CUBLAS_pointer=stats[8],CUBLAS_atomics=stats[9],CUBLAS_version=stats[10],
            changed_rows=list(stats)[11:11+stats[0]],
            audit_GEMMs=stats[75],raw_audit_values=stats[76],raw_bit_mismatches=stats[77])
    return result

def install():
    global _installed
    if _installed:return
    import output_mapping
    original=output_mapping.read
    def wrapped(tile,inputs):return read(original,tile,inputs)
    output_mapping.read=wrapped;_installed=True
