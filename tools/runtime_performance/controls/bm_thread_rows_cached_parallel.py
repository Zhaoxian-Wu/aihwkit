"""Default-off first-round flags replacement; original v51 cache remains intact."""
from collections import OrderedDict
from functools import lru_cache
import ctypes as C,hashlib,os,threading,weakref
from pathlib import Path
import torch
from rng_jump_plan import build

LIBRARY_SHA='77145010e8da3dac8afa0f7a85fdd219612ebf906be450de4a926de33fd268e9'
PRIMITIVE_SHA='465062bbb4d0afff77dbac14fbac0f7e5ba9d3cf92d854aaa43a673ce3e40aff'
_library=None;_enabled=False;_installed=False;_reading=False
_caches=weakref.WeakKeyDictionary()
_stats=dict(controlled_reads=0,unsupported_reads=0,plan_creations=0)
_fields=['active_calls','first_candidates','accepted','coverage_declines','unsupported',
    'original_calls','cuda_errors','control_rejected','scopes']

def _load():
    global _library
    if _library is None:
        import bm_flags
        here=Path(__file__).resolve().parent
        path=Path(os.environ.get('SOUT_THREAD_ROWS_LIBRARY',here/'libsout_thread_rows_bm_v63.so'))
        assert LIBRARY_SHA and hashlib.sha256(path.read_bytes()).hexdigest()==LIBRARY_SHA
        primitive=Path(os.environ.get('SOUT_THREAD_ROWS_PRIMITIVE_LIBRARY',here/'libsout_thread_rows_v60.so'))
        assert hashlib.sha256(primitive.read_bytes()).hexdigest()==PRIMITIVE_SHA
        lib=C.CDLL(None)
        lib.sout_thread_rows_original_path.restype=C.c_char_p
        original=Path(lib.sout_thread_rows_original_path().decode())
        assert hashlib.sha256(original.read_bytes()).hexdigest()=='eb058d840e8c40b0889a8061a46fa0b9118ec2641936d4d9d05a0a0e938274f6'
        lib.sout_thread_rows_begin.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p]
        lib.sout_thread_rows_end.argtypes=[]
        lib.sout_thread_rows_state.restype=C.c_void_p
        lib.sout_thread_rows_counts.argtypes=[C.c_void_p,C.c_size_t]
        lib.sout_t256_sparse_create.argtypes=[C.c_size_t]*2+[C.c_int]*3+[C.c_uint]*2+[C.c_void_p]*2
        lib.sout_t256_sparse_create.restype=C.c_void_p
        lib.sout_t256_sparse_destroy.argtypes=[C.c_void_p]
        _library=lib
    return _library

def state():return _load().sout_thread_rows_state() or 0
def counters():
    native=dict.fromkeys(_fields,0)
    if _library is not None:
        result=(C.c_ulonglong*9)();assert _library.sout_thread_rows_counts(result,9)==0
        native=dict(zip(_fields,result))
    return dict(**_stats,**native)
def set_enabled(value):
    global _enabled
    assert threading.current_thread() is threading.main_thread() and not _reading
    if value:assert state()==0
    _enabled=bool(value)

@lru_cache(maxsize=16)
def _tables(width,batch,logical):return build(width,batch,logical)
class _Plan:
    def __init__(self,width,batch,logical,threads):
        self.pointer=0;lib=_load();self.destroy=lib.sout_t256_sparse_destroy
        meta,powers,fixed=_tables(width,batch,logical)
        pointer=lib.sout_t256_sparse_create(width,batch,logical//threads,threads,meta['power_count'],*meta['fixed_skips'],powers.buffer_info()[0],fixed.buffer_info()[0])
        if not pointer:raise RuntimeError('Thread proof plan allocation/geometry failed')
        self.pointer=pointer;_stats['plan_creations']+=1
    def __del__(self):
        pointer=self.pointer;self.pointer=0
        if pointer:self.destroy(pointer)
def _plan(tile,inputs):
    logical=512*torch.cuda.get_device_properties(inputs.device).multi_processor_count*2
    width,batch=tile.out_size,inputs.numel()//tile.in_size
    if width*batch//logical<4:return None
    threads=1024 if logical%1024==0 else 512
    stream=torch.cuda.current_stream(inputs.device).cuda_stream
    owner=(id(tile.tile),inputs.device.index,stream,logical)
    entry=_caches.get(tile)
    if entry is None or entry['owner']!=owner:entry=dict(owner=owner,plans=OrderedDict());_caches[tile]=entry
    key=(width,batch,threads);plans=entry['plans']
    if key not in plans:
        while len(plans)>=2:plans.popitem(last=False)
        with torch.cuda.device(inputs.device):plans[key]=_Plan(width,batch,logical,threads)
    plans.move_to_end(key);return plans[key]
def read(original,callback,tile,inputs):
    global _reading
    import bm_flags
    if not _enabled or not bm_flags._enabled:return original(callback,tile,inputs)
    supported=(not _reading and threading.current_thread() is threading.main_thread()
        and isinstance(inputs,torch.Tensor) and inputs.is_cuda and inputs.dtype==torch.float32
        and inputs.is_contiguous() and inputs.dim()>=2 and getattr(tile,'in_size',0) in (128,256)
        and getattr(tile,'out_size',0)==128256 and inputs.shape[-1]==tile.in_size
        and inputs.numel()//tile.in_size>=2 and torch.cuda.device_count()==1
        and torch.cuda.get_device_capability(inputs.device)==(10,3) and not torch.cuda.is_current_stream_capturing())
    if not supported:_stats['unsupported_reads']+=1;return original(callback,tile,inputs)
    lib=_load();plan=_plan(tile,inputs)
    if plan is None:_stats['unsupported_reads']+=1;return original(callback,tile,inputs)
    assert state()==0;stream=torch.cuda.current_stream(inputs.device).cuda_stream
    _reading=True
    try:
        assert lib.sout_thread_rows_begin(plan.pointer,tile.out_size,inputs.numel()//tile.in_size,stream)==0
        _stats['controlled_reads']+=1
        return original(callback,tile,inputs)
    finally:
        try:assert lib.sout_thread_rows_end()==0
        finally:_reading=False
def install():
    global _installed
    if _installed:return
    import bm_flags
    original=bm_flags.read
    def wrapped(callback,tile,inputs):return read(original,callback,tile,inputs)
    bm_flags.read=wrapped;_installed=True
