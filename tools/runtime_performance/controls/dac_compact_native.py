"""Explicit, synchronized private study scope; no automatic training hook."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as C
import hashlib
import threading

class Config(C.Structure):
    _fields_=[(k,C.c_size_t) for k in ['bytes','width','batch','features','capacity']]+[
        ('variant',C.c_int),('audit',C.c_int),('stream',C.c_void_p)]+[
        (k,C.c_void_p) for k in ['errors','weights','rows','indices','values','counts',
            'row_flags','flags','host_flags','wt','reference','bad','host_bad']]+[
        ('native_image',C.c_char_p),('event_image',C.c_char_p)]

FIELDS='entries declines packed fast fallback seen rejected other_native flags audit_calls audit_elements audit_bad transposes math pointer atomics version orphans pending failed error device width batch features reserved25 reserved26 reserved27 reserved28 reserved29 reserved30 reserved31'.split()

def physical_weight_layout(weights):
    # Native CUDA storage is [features,width] contiguous. The real periphery
    # getter returns its zero-copy .t(): logical[width,features], stride[1,width].
    # Both descriptions address the SAME physical k+feature*width buffer.
    shape=tuple(weights.shape);stride=tuple(weights.stride())
    return ((shape==(128256,128) and stride==(1,128256)) or
            (shape==(128,128256) and stride==(128256,1) and weights.is_contiguous()))

class Workspace:
    def __init__(self, event_image, device='cuda'):
        import torch
        from aihwkit.simulator import rpu_base
        self.native_image=str(Path(rpu_base.__file__)).encode()
        assert hashlib.sha256(Path(rpu_base.__file__).read_bytes()).hexdigest()=='1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475'
        self.event_image=str(Path(event_image).resolve()).encode()
        assert hashlib.sha256(Path(event_image).read_bytes()).hexdigest()=='e312c1068db02cf91ee1b305ffd083e3af9a611ac607ca1698f7c5dcdfe4011d'
        self.lib=C.CDLL(None)
        self.begin=self.lib.sout_dac_compact_native_begin;self.begin.argtypes=[C.POINTER(Config)]
        self.end=self.lib.sout_dac_compact_native_end;self.end.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
        self.lib.sout_dac_compact_native_config_bytes.restype=C.c_size_t
        assert self.lib.sout_dac_compact_native_config_bytes()==C.sizeof(Config)
        self.device=torch.device(device)
        if self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.tensors={};self.lock=threading.Lock();self.records=[];self.closed=False
        for key,size,dtype in [('rows',81920*32,torch.uint8),('indices',81920*32768,torch.int32),
                ('values',81920*32768,torch.float32),('counts',81920,torch.int32),
                ('row_flags',81920,torch.int32),('flags',1,torch.int32),
                ('wt',128256*128,torch.float32),('reference',81920*128,torch.float32),
                ('bad',2,torch.int64)]:
            self.tensors[key]=torch.empty(size,device=self.device,dtype=dtype)
        self.tensors['host_flags']=torch.empty(1,pin_memory=True,dtype=torch.int32)
        self.tensors['host_bad']=torch.empty(2,pin_memory=True,dtype=torch.int64)

    @contextmanager
    def scope(self, errors, weights, audit=False, variant=1, native_image=None):
        import torch
        assert self.lock.acquire(blocking=False),'Workspace already in use'
        entered=False;record=(C.c_ulonglong*32)()
        try:
            assert not self.closed and errors.device==weights.device==self.device
            assert errors.dtype==weights.dtype==torch.float32 and errors.is_contiguous() and physical_weight_layout(weights)
            assert errors.shape[-1]==128256 and errors.numel()==81920*128256 and weights.numel()==128*128256
            assert torch.cuda.current_device()==self.device.index and not torch.cuda.is_current_stream_capturing()
            cfg=Config();cfg.bytes=C.sizeof(Config);cfg.width=128256;cfg.batch=81920;cfg.features=128;cfg.capacity=32768
            cfg.variant=variant;cfg.audit=int(audit);cfg.stream=torch.cuda.current_stream(self.device).cuda_stream
            cfg.errors=errors.data_ptr();cfg.weights=weights.data_ptr()
            for k,t in self.tensors.items():
                if not audit and k in ['reference','bad','host_bad']:continue
                setattr(cfg,k,t.data_ptr())
            cfg.native_image=self.native_image if native_image is None else native_image
            cfg.event_image=self.event_image
            assert self.begin(C.byref(cfg))==0
            entered=True;yield
        finally:
            try:
                if entered:
                    code=self.end(record,32)
                    self.records.append(dict(zip(FIELDS,list(record),strict=True)))
                    assert self.lib.sout_dac_compact_native_active()==0
                    assert code==0,self.records[-1]
            finally:self.lock.release()

    def close(self):
        assert self.lock.acquire(blocking=False),'Workspace still in use'
        try:
            assert self.lib.sout_dac_compact_native_active()==0
            self.tensors.clear();self.closed=True
        finally:self.lock.release()
