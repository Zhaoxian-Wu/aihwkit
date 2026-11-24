"""Default-off native BM options; weak plan ownership, one main worker only."""
from collections import OrderedDict
import ctypes as C
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import threading
import weakref

import torch
from rng_jump_plan import build

LIBRARY_SHA='3daf06bc98532a8247f59508433b2c40cc9e3573ff7f125f48646418696ac854'
_library=None
_installed=False
_warm_one=False
_sparse=False
_reading=False
_caches=weakref.WeakKeyDictionary()
_python_counts=dict(controlled_reads=0,unsupported=0,plan_creations=0)
_fields=['warm1_scopes','warm2_scopes','sparse_calls','sparse_success',
         'sparse_overflow','sparse_unsupported','classic_calls','control_rejected']


def _load():
    global _library
    if _library is None:
        path=Path(os.environ['SOUT_BM_FLAGS_LIBRARY'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==LIBRARY_SHA
        lib=C.CDLL(None)
        lib.sout_bm_accel_config.argtypes=[C.c_int,C.c_void_p]
        lib.sout_bm_accel_config_get.argtypes=[C.POINTER(C.c_int),C.POINTER(C.c_void_p)]
        lib.sout_bm_accel_counts.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
        lib.sout_sparse_create.argtypes=[C.c_size_t]*2+[C.c_int]*3+[C.c_uint]*2+[C.c_void_p]*2
        lib.sout_sparse_create.restype=C.c_void_p
        lib.sout_sparse_destroy.argtypes=[C.c_void_p]
        _library=lib
    return _library


def state():
    lib=_load();warm=C.c_int();pointer=C.c_void_p()
    assert lib.sout_bm_accel_config_get(C.byref(warm),C.byref(pointer))==0
    return dict(warm_limit=warm.value,plan=pointer.value or 0)


def set_enabled(*,warm_one=False,sparse=False):
    global _warm_one,_sparse
    assert threading.current_thread() is threading.main_thread() and not _reading
    if warm_one or sparse:assert state()==dict(warm_limit=2,plan=0)
    _warm_one=bool(warm_one);_sparse=bool(sparse)


def counters():
    native=dict.fromkeys(_fields,0)
    if _library is not None:
        result=(C.c_ulonglong*8)()
        assert _library.sout_bm_accel_counts(result,8)==0
        native=dict(zip(_fields,result))
    return dict(**_python_counts,**native)


@lru_cache(maxsize=16)
def _tables(width,batch,logical):
    return build(width,batch,logical)


class _Plan:
    def __init__(self,width,batch,logical,threads):
        self._pointer=0
        lib=_load();self._destroy=lib.sout_sparse_destroy
        meta,powers,fixed=_tables(width,batch,logical);self.meta=meta
        pointer=lib.sout_sparse_create(width,batch,logical//threads,threads,
            meta['power_count'],*meta['fixed_skips'],powers.buffer_info()[0],fixed.buffer_info()[0])
        if not pointer:raise RuntimeError('Sparse BM plan allocation or geometry validation failed')
        self._pointer=pointer;_python_counts['plan_creations']+=1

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
    key=(width,batch,threads);plans=entry['plans']
    plan=plans.get(key)
    if plan is None:
        # Keep training and evaluation shapes; old read scopes have already
        # synchronized before the main worker can evict their scratch.
        while len(plans)>=2:plans.popitem(last=False)
        with torch.cuda.device(inputs.device):plan=_Plan(width,batch,logical,threads)
        plans[key]=plan
    plans.move_to_end(key)
    return plan


def read(original,*args):
    global _reading
    import bm_flags
    if not (_warm_one or _sparse) or not bm_flags._enabled:return original(*args)
    callback,tile,inputs=args
    supported=(not _reading and threading.current_thread() is threading.main_thread()
        and isinstance(inputs,torch.Tensor) and inputs.is_cuda and inputs.dtype==torch.float32
        and inputs.is_contiguous() and inputs.dim()>=2
        and getattr(tile,'in_size',0) in (128,256) and getattr(tile,'out_size',0)>=4096
        and inputs.shape[-1]==tile.in_size and inputs.numel()//tile.in_size>=2
        and not torch.cuda.is_current_stream_capturing() and torch.cuda.device_count()==1
        and torch.cuda.get_device_capability(inputs.device)==(10,3))
    if not supported:
        _python_counts['unsupported']+=1;return original(*args)
    lib=_load();plan=_plan(tile,inputs) if _sparse else None
    assert state()==dict(warm_limit=2,plan=0)
    _reading=True
    try:
        assert lib.sout_bm_accel_config(1 if _warm_one else 2,plan._pointer if plan else None)==0
        _python_counts['controlled_reads']+=1
        return original(callback,tile,inputs)
    finally:
        try:assert lib.sout_bm_accel_config(2,None)==0
        finally:_reading=False


def install():
    global _installed
    if _installed:return
    import bm_flags
    original=bm_flags.read
    def wrapped(callback,tile,inputs):return read(original,callback,tile,inputs)
    bm_flags.read=wrapped
    _installed=True
