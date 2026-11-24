"""Default-off Boolean BM continuation; original fallback and next-full-C barrier."""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import ctypes as C,hashlib,json,threading,time,weakref
import torch
from rng_jump_plan import build
_enabled=False;_installed=False;_reading=False;_lib=None;_image=None
_records=[];_caches=weakref.WeakKeyDictionary();_setup_seconds=0.
_fields=['scopes','pending_first','pipeline_calls','accepted','proof_declines','restored','native_fallbacks','errors']
def _load():
    global _lib
    if _lib is None:
        h=Path(__file__).resolve().parent
        for n,d in json.loads((h/'branch-final-adc-artifact-sha.json').read_text()).items():assert hashlib.sha256((h/n).read_bytes()).hexdigest()==d,n
        lib=C.CDLL(None);lib.sout_native_defer_output_original_path.restype=C.c_char_p
        assert Path(lib.sout_native_defer_output_original_path().decode()).resolve()==(h/'branch-final-build/libsout_bm_bounded_sharded_v1.so').resolve()
        lib.sout_native_defer_begin.argtypes=[C.c_size_t,C.c_size_t,C.c_int,C.c_void_p,C.c_void_p,C.c_char_p]
        lib.sout_native_defer_info.argtypes=[C.c_void_p,C.c_size_t];lib.sout_native_defer_end.argtypes=[]
        lib.sout_first_native_begin.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_int,C.c_size_t,C.c_void_p]
        lib.sout_first_native_end.argtypes=[];lib.sout_first_native_counts.argtypes=[C.c_void_p,C.c_size_t]
        lib.sout_first_native_state.restype=C.c_void_p
        lib.sout_bounded_sharded_pipeline_create.restype=C.c_void_p
        lib.sout_bounded_sharded_pipeline_create.argtypes=[C.c_size_t]*2+[C.c_int]*4+[C.c_uint]*2+[C.c_void_p]*2
        lib.sout_bounded_sharded_pipeline_destroy.argtypes=[C.c_void_p];lib.sout_bounded_sharded_pipeline_info.argtypes=[C.c_void_p]*2+[C.c_size_t]
        _lib=lib
    return _lib
def set_enabled(value):
    global _enabled
    assert not _reading and threading.current_thread() is threading.main_thread()
    if value:assert not _load().sout_first_native_state()
    _enabled=bool(value)
def records():return list(_records)
def setup_seconds():return _setup_seconds
def counters():
    if _lib is None:return dict.fromkeys(_fields,0)
    v=(C.c_ulonglong*8)();assert _lib.sout_first_native_counts(v,8)==0;return dict(zip(_fields,v))
@lru_cache(maxsize=16)
def _tables(width,batch,logical):return build(width,batch,logical)
class _Plan:
    def __init__(self,width,batch,features,logical):
        self.pointer=0;lib=_load();self.destroy=lib.sout_bounded_sharded_pipeline_destroy
        meta,powers,fixed=_tables(width,batch,logical);threads=1024 if logical%1024==0 else 512
        self.pointer=lib.sout_bounded_sharded_pipeline_create(width,batch,features,logical//threads,threads,meta['power_count'],*meta['fixed_skips'],powers.buffer_info()[0],fixed.buffer_info()[0])
        if not self.pointer:raise RuntimeError('First native partial plan allocation/geometry failed')
    def __del__(self):
        p=self.pointer;self.pointer=0
        if p:self.destroy(p)
def _plan(tile,inputs,batch,stream):
    global _setup_seconds
    start=time.perf_counter();logical=512*torch.cuda.get_device_properties(inputs.device).multi_processor_count*2
    if tile.out_size*batch//logical<4:return None,logical
    owner=(id(tile.tile),inputs.device.index,stream,logical);entry=_caches.get(tile)
    if entry is None or entry['owner']!=owner:entry=dict(owner=owner,plans=OrderedDict());_caches[tile]=entry
    key=(tile.out_size,batch,tile.in_size);plans=entry['plans']
    if key not in plans:
        while len(plans)>=2:plans.popitem(last=False)
        with torch.cuda.device(inputs.device):plans[key]=_Plan(tile.out_size,batch,tile.in_size,logical)
        _setup_seconds+=time.perf_counter()-start
    plans.move_to_end(key);return plans[key],logical
def install():
    global _installed
    if _installed:return
    import row_reuse
    original=row_reuse.read
    def read(callback,tile,inputs):
        global _reading,_image
        if not _enabled or not row_reuse._enabled:return original(callback,tile,inputs)
        from fused_embedding_manager import io_signature,enum_name
        from aihwkit.simulator import rpu_base
        native=tile.tile.get_meta_parameters().forward_io
        if (not inputs.is_cuda or inputs.dtype!=torch.float32 or not inputs.is_contiguous() or inputs.dim()<2 or
            inputs.shape[-1]!=tile.in_size or tile.out_size!=128256 or tile.in_size not in [128,256] or
            io_signature(tile.rpu_config.forward,native) is None or enum_name(native.w_noise_type)!='none' or
            torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(inputs.device)!=(10,3)):
            return original(callback,tile,inputs)
        image=Path(rpu_base.__file__)
        if _image is None:
            assert hashlib.sha256(image.read_bytes()).hexdigest()=='1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475';_image=image
        assert image==_image and not _reading and threading.current_thread() is threading.main_thread()
        batch=inputs.numel()//tile.in_size;stream=torch.cuda.current_stream(inputs.device).cuda_stream
        if batch<2 or batch>81920:return original(callback,tile,inputs)
        lib=_load();plan,logical=_plan(tile,inputs,batch,stream)
        if plan is None:return original(callback,tile,inputs)
        weights=tile._get_tile_weights_ref();before=counters()
        assert lib.sout_first_native_begin(plan.pointer,tile.out_size,batch,tile.in_size,logical,stream)==0
        assert lib.sout_native_defer_begin(tile.out_size,batch,tile.in_size,weights.data_ptr(),stream,str(image).encode())==0
        _reading=True
        try:result=original(callback,tile,inputs)
        finally:
            v=(C.c_ulonglong*9)();assert lib.sout_native_defer_info(v,9)==0
            status=lib.sout_native_defer_end();end=lib.sout_first_native_end();_reading=False
            after=counters();delta={k:after[k]-before[k] for k in before};pinfo=None
            if delta['pipeline_calls']:
                values=(C.c_ulonglong*10)();assert lib.sout_bounded_sharded_pipeline_info(plan.pointer,values,10)==0;pinfo=list(values)
            rec=dict(width=tile.out_size,batch=batch,features=tile.in_size,phase=v[0],captured=v[1],restored=v[2],accepted=v[3],full_barriers=v[4],
                control_rejected=v[5],native_binds=v[6],bind_rejected=v[7],native_output_entries=v[8],scope_end=status,configuration_end=end,
                pipeline=delta,pipeline_info=pinfo)
            _records.append(rec)
            assert status==end==0 and v[1]==v[2]+v[3] and v[3]==v[4] and delta['accepted']==v[3] and delta['errors']==0,rec
        return result
    row_reuse.read=read;_installed=True
