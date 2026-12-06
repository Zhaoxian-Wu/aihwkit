"""Default-off PyTorch loss adapter; no simulator/physical IO changes.

The original model forward code is retained verbatim in a private function
whose F global delegates to PyTorch except for this guarded cross_entropy.
Only first-order FP32 mean loss with integer targets is supported.
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import threading
import types
import torch
from torch.autograd.function import once_differentiable

LIBRARY_SHA='ea520dad44e39345af5aa39d1ff43b2bbe07c7e28d2ed09bace28c06e011b1c7'
_functional=torch.nn.functional
_original_cross_entropy=_functional.cross_entropy
_library=None
_enabled=False
_classes={}
_stats=dict(forwards=0,backwards=0,no_grad_reads=0,unsupported=0)

def _load():
    global _library
    if _library is None:
        p=Path(os.environ.get('SOUT_NLL_SPARSE_LIBRARY',str(Path(__file__).parent/'libsout_nll_sparse_v51.so')))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==LIBRARY_SHA
        lib=C.CDLL(str(p.resolve()))
        lib.sout_nll_sparse_backward.argtypes=[C.c_void_p]*5+[C.c_size_t]*2+[C.c_int64,C.c_int,C.c_int,C.c_void_p]
        _library=lib
    return _library

def counters():return dict(_stats)

def set_enabled(value):
    global _enabled
    assert threading.current_thread() is threading.main_thread()
    if value:_load()
    _enabled=bool(value)

class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,target):
        logp=torch.log_softmax(logits,dim=-1)
        loss,total=torch.ops.aten.nll_loss_forward(logp,target,None,1,-1)
        ctx.save_for_backward(logp,target,total)
        _stats['forwards']+=1
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        logp,target,total=ctx.saved_tensors
        assert gradient.is_cuda and gradient.dtype==torch.float32 and gradient.device==logp.device and gradient.numel()==1
        gradient=gradient.contiguous()
        output=torch.empty_like(logp)
        code=_load().sout_nll_sparse_backward(output.data_ptr(),logp.data_ptr(),target.data_ptr(),gradient.data_ptr(),total.data_ptr(),logp.shape[0],logp.shape[1],-1,1024,0,torch.cuda.current_stream(logp.device).cuda_stream)
        assert code==0,code
        _stats['backwards']+=1
        return output,None


ROW_STATS_LIBRARY_SHA='d2b73d80364d7c512d8d1c9b29f4702c8bd91588078247ecaa169896e58025ee'
_row_stats_library=None
_row_stats_enabled=False
_row_stats_calls=dict(forwards=0,backwards=0)

def row_stats_counters():return dict(_row_stats_calls)

def _load_row_stats():
    global _row_stats_library
    if _row_stats_library is None:
        p=Path(os.environ.get('SOUT_NLL_ROW_STATS_LIBRARY',str(Path(__file__).parent/'libsout_nll_row_stats_v62.so')))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==ROW_STATS_LIBRARY_SHA
        lib=C.CDLL(str(p.resolve()))
        lib.sout_nll_row_stats_forward.argtypes=[C.c_void_p]*5+[C.c_size_t]*2+[C.c_int64,C.c_void_p]
        lib.sout_nll_row_stats_backward.argtypes=[C.c_void_p]*6+[C.c_size_t]*2+[C.c_int64,C.c_int,C.c_void_p]
        _row_stats_library=lib
    return _row_stats_library

def set_row_stats(value):
    global _row_stats_enabled
    assert threading.current_thread() is threading.main_thread()
    if value:_load_row_stats()
    _row_stats_enabled=bool(value)

class _RowStatsLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,target):
        rows,columns=logits.shape
        stats=logits.new_empty((rows,2));target_logp=logits.new_empty((rows,1));mini_target=torch.empty_like(target)
        code=_load_row_stats().sout_nll_row_stats_forward(stats.data_ptr(),target_logp.data_ptr(),mini_target.data_ptr(),
            logits.data_ptr(),target.data_ptr(),rows,columns,-1,torch.cuda.current_stream(logits.device).cuda_stream)
        assert code==0,code
        loss,total=torch.ops.aten.nll_loss_forward(target_logp,mini_target,None,1,-1)
        ctx.save_for_backward(logits,target,total,stats)
        _stats['forwards']+=1;_row_stats_calls['forwards']+=1
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx,gradient):
        logits,target,total,stats=ctx.saved_tensors
        assert gradient.is_cuda and gradient.dtype==torch.float32 and gradient.device==logits.device and gradient.numel()==1
        gradient=gradient.contiguous();output=torch.empty_like(logits)
        code=_load_row_stats().sout_nll_row_stats_backward(output.data_ptr(),logits.data_ptr(),stats.data_ptr(),target.data_ptr(),
            gradient.data_ptr(),total.data_ptr(),*logits.shape,-1,0,torch.cuda.current_stream(logits.device).cuda_stream)
        assert code==0,code
        _stats['backwards']+=1;_row_stats_calls['backwards']+=1
        return output,None

def cross_entropy(input,target,weight=None,size_average=None,ignore_index=-100,reduce=None,reduction='mean',label_smoothing=0.):
    original=lambda:_original_cross_entropy(input,target,weight,size_average,ignore_index,reduce,reduction,label_smoothing)
    if not _enabled:return original()
    if not torch.is_grad_enabled():
        _stats['no_grad_reads']+=1;return original()
    supported=(threading.current_thread() is threading.main_thread()
        and isinstance(input,torch.Tensor) and isinstance(target,torch.Tensor)
        and input.is_cuda and input.dtype==torch.float32 and input.ndim==2
        and input.is_contiguous() and input.shape[1]==128256 and 0<input.shape[0]<=81920
        # A contiguous view can start at an unaligned storage offset.
        and (not _row_stats_enabled or input.data_ptr() % 16 == 0)
        and target.is_cuda and target.device==input.device and target.dtype==torch.int64
        and target.ndim==1 and target.shape[0]==input.shape[0] and target.is_contiguous()
        and weight is None and size_average is None and reduce is None
        and reduction=='mean' and ignore_index==-1 and label_smoothing==0.
        and input.requires_grad and torch.cuda.device_count()==1
        and torch.cuda.get_device_capability(input.device)==(10,3)
        and not torch.cuda.is_current_stream_capturing())
    if not supported:_stats['unsupported']+=1;return original()
    return (_RowStatsLoss if _row_stats_enabled else _Loss).apply(input,target)

class _FunctionalProxy:
    cross_entropy=staticmethod(cross_entropy)
    def __getattr__(self,name):return getattr(_functional,name)

def install(model_class):
    assert threading.current_thread() is threading.main_thread()
    if model_class in _classes:
        assert model_class.forward is _classes[model_class][1];return
    original=model_class.forward
    assert original.__globals__.get('F') is _functional
    globals_copy=dict(original.__globals__,F=_FunctionalProxy())
    clone=types.FunctionType(original.__code__,globals_copy,original.__name__,original.__defaults__,original.__closure__)
    clone.__kwdefaults__=original.__kwdefaults__
    clone.__annotations__=dict(original.__annotations__)
    clone.__module__=original.__module__;clone.__qualname__=original.__qualname__
    assert clone.__code__ is original.__code__
    _classes[model_class]=(original,clone);model_class.forward=clone

def installed_forward_code_unchanged(model_class):
    original,clone=_classes[model_class]
    return model_class.forward is clone and clone.__code__ is original.__code__
