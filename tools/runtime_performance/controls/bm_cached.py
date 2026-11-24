"""Default-off exact flag-classification plans, owned weakly by native tiles."""
from collections import OrderedDict
from functools import lru_cache
import ctypes as C
import threading
import weakref
import torch
from rng_jump_plan import build

LIBRARY_SHA='3daf06bc98532a8247f59508433b2c40cc9e3573ff7f125f48646418696ac854'
_library=None
_enabled=False
_installed=False
_reading=False
_caches=weakref.WeakKeyDictionary()
_stats=dict(controlled_reads=0,unsupported=0,plan_creations=0)
_fields=['scopes','full','incremental','unchanged','capacity_fallback',
         'unsupported_fallback','invalid_rows_fallback','control_rejected']


def _load():
    global _library
    if _library is None:
        import bm_acceleration
        assert bm_acceleration.LIBRARY_SHA==LIBRARY_SHA
        lib=bm_acceleration._load()
        lib.sout_bm_cached_config.argtypes=[C.c_void_p]
        lib.sout_bm_cached_state.argtypes=[]
        lib.sout_bm_cached_state.restype=C.c_void_p
        lib.sout_bm_cached_counts.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
        lib.sout_cached_create.argtypes=[C.c_size_t]*2+[C.c_int]*3+[C.c_uint]*2+[C.c_void_p]*2
        lib.sout_cached_create.restype=C.c_void_p
        lib.sout_cached_destroy.argtypes=[C.c_void_p]
        _library=lib
    return _library


def state():
    return _load().sout_bm_cached_state() or 0


def counters():
    native=dict.fromkeys(_fields,0)
    if _library is not None:
        out=(C.c_ulonglong*8)()
        assert _library.sout_bm_cached_counts(out,8)==0
        native=dict(zip(_fields,out))
    return dict(**_stats,**native)


def set_enabled(value):
    global _enabled
    assert threading.current_thread() is threading.main_thread() and not _reading
    if value:assert state()==0
    _enabled=bool(value)


@lru_cache(maxsize=16)
def _tables(width,batch,logical):
    return build(width,batch,logical)


class _Plan:
    def __init__(self,width,batch,logical,threads):
        self._pointer=0
        lib=_load();self._destroy=lib.sout_cached_destroy
        meta,powers,fixed=_tables(width,batch,logical);self.meta=meta
        pointer=lib.sout_cached_create(width,batch,logical//threads,threads,
            meta['power_count'],*meta['fixed_skips'],powers.buffer_info()[0],fixed.buffer_info()[0])
        if not pointer:raise RuntimeError('Cached flags plan allocation/geometry failed')
        self._pointer=pointer;_stats['plan_creations']+=1

    def close(self):
        pointer=self._pointer;self._pointer=0
        if pointer:self._destroy(pointer)

    def __del__(self):
        self.close()


def _plan(tile,inputs):
    logical=512*torch.cuda.get_device_properties(inputs.device).multi_processor_count*2
    width,batch=tile.out_size,inputs.numel()//tile.in_size
    if width*batch//logical<4:return None
    threads=1024 if logical%1024==0 else 512
    stream=torch.cuda.current_stream(inputs.device).cuda_stream
    owner=(id(tile.tile),inputs.device.index,stream,logical)
    entry=_caches.get(tile)
    if entry is None or entry['owner']!=owner:
        entry=dict(owner=owner,plans=OrderedDict());_caches[tile]=entry
    plans=entry['plans'];key=(width,batch,threads)
    plan=plans.get(key)
    if plan is None:
        while len(plans)>=2:plans.popitem(last=False)
        with torch.cuda.device(inputs.device):plan=_Plan(width,batch,logical,threads)
        plans[key]=plan
    plans.move_to_end(key)
    return plan


def read(original,callback,tile,inputs):
    global _reading
    import bm_flags,bm_acceleration
    if not _enabled or not bm_flags._enabled:return original(callback,tile,inputs)
    supported=(not _reading and threading.current_thread() is threading.main_thread()
        and bm_acceleration._warm_one and isinstance(inputs,torch.Tensor)
        and inputs.is_cuda and inputs.dtype==torch.float32 and inputs.is_contiguous()
        and inputs.dim()>=2 and getattr(tile,'in_size',0) in (128,256)
        and getattr(tile,'out_size',0)>=4096 and inputs.shape[-1]==tile.in_size
        and inputs.numel()//tile.in_size>=2 and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(inputs.device)==(10,3))
    if not supported:
        _stats['unsupported']+=1;return original(callback,tile,inputs)
    lib=_load();plan=_plan(tile,inputs)
    if plan is None:
        _stats['unsupported']+=1;return original(callback,tile,inputs)
    assert state()==0
    old=(bm_acceleration._warm_one,bm_acceleration._sparse)
    bm_acceleration.set_enabled(warm_one=True,sparse=False)
    _reading=True
    try:
        assert lib.sout_bm_cached_config(plan._pointer)==0
        _stats['controlled_reads']+=1
        return original(callback,tile,inputs)
    finally:
        try:assert lib.sout_bm_cached_config(None)==0
        finally:
            _reading=False
            bm_acceleration.set_enabled(warm_one=old[0],sparse=old[1])


def install():
    global _installed
    if _installed:return
    import bm_flags
    original=bm_flags.read
    def wrapped(callback,tile,inputs):return read(original,callback,tile,inputs)
    bm_flags.read=wrapped
    _installed=True
