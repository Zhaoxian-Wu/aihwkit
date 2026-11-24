"""Default-off bounded workspace on the actual autograd read thread.

Configure only after the v3 native audit. This wrapper encloses the existing
DAC-event read wrapper; it never changes native IO, model math or updates.
"""
from pathlib import Path
import ctypes as C
import hashlib
import json
import threading

_state=threading.RLock()
_execution=threading.Lock()
_enabled=False
_installed=False
_closed=True
_active=0
_workspace=None
_audit=False
_original=None
_wrapper=None
_records=[]
_stats=dict(considered=0,accepted=0,unsupported=0,busy=0,returned=0,errors=0,created=0,closed=0)
_library_sha='9bffc485f2ae54de7aff3dfc917dcd2b4c8d85821b76722b65e4c61b76dca3fd'
_native_gate_manifest='a4e1c23a0f867f132c69048e12a9b5d5f9db909f3453f3999311c6b055a2d14a'

def _supported(tile,errors,mapping):
    import torch
    # Small/other shapes decline before querying a native object or stream.
    if not (errors.is_cuda and errors.dtype==torch.float32 and errors.is_contiguous()
            and not errors.requires_grad and errors.dim()>=2 and errors.shape[-1]==128256
            and errors.numel()==81920*128256 and tile.in_size==128 and tile.out_size==128256
            and not tile.analog_bias and not tile.in_trans and not tile.out_trans and tile.non_blocking
            and tile.input_range is None and mapping is not None and mapping.numel()==1
            and mapping.dtype==errors.dtype and mapping.device==errors.device and mapping.is_contiguous()):return False
    from aihwkit.simulator.configs import SingleRPUConfig
    from aihwkit.simulator.presets.devices import EcRamPresetDevice
    if type(tile.rpu_config) is not SingleRPUConfig or type(tile.rpu_config.device) is not EcRamPresetDevice:return False
    if hasattr(tile.rpu_config.pre_post,'periph_quant'):return False
    modifier=getattr(tile.rpu_config,'modifier',None)
    if modifier is not None and str(modifier.type).split('.')[-1].lower()!='none':return False
    if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(errors.device)!=(10,3):return False
    io=tile.tile.get_meta_parameters().backward_io
    return (str(io.noise_management).lower().endswith('absmax')
            and str(io.bound_management).lower().endswith('iterative')
            and 'onepass' in str(io.mv_type).lower().replace('_','') and not io.bm_per_vector
            and io.inp_noise==0 and not io.inp_sto_round and io.inp_res>=2**-16
            and io.out_noise>0 and io.out_bound>0 and io.out_res>0)

def install():
    global _installed,_original,_wrapper
    with _state:
        if _installed:return
        import prepared_head
        _original=prepared_head.read
        assert _original.__module__=='dac_event_model_controls','Install after qualified DAC-event wrapper'
        def read(tile,errors,mapping):
            global _active
            with _state:
                enabled=_enabled and not _closed
                if enabled:_active+=1;_stats['considered']+=1
            if not enabled:return _original(tile,errors,mapping)
            owns=False
            try:
                if not _supported(tile,errors,mapping):
                    with _state:_stats['unsupported']+=1
                    return _original(tile,errors,mapping)
                if not _execution.acquire(blocking=False):
                    with _state:_stats['busy']+=1
                    return _original(tile,errors,mapping)
                owns=True
                ws=_workspace
                assert ws is not None and not ws.closed
                if errors.device!=ws.device:
                    with _state:_stats['unsupported']+=1
                    return _original(tile,errors,mapping)
                import torch
                from dac_compact_native import physical_weight_layout
                weights=tile._get_tile_weights_ref()
                # A bounded finite weight domain makes accumulator overflow
                # impossible (128256 inputs bounded by1, each |weight|<=16).
                # Guard cost/all temporaries belong to the timed read.
                if not (physical_weight_layout(weights) and weights.device==errors.device and weights.dtype==torch.float32
                        and bool((torch.isfinite(weights)&(weights.abs()<=16)).all())):
                    with _state:_stats['unsupported']+=1
                    return _original(tile,errors,mapping)
                before=len(ws.records);returned=False;completed=False
                try:
                    with ws.scope(errors,weights,audit=_audit):
                        result=_original(tile,errors,mapping);returned=True
                    completed=True
                    return result
                finally:
                    with _state:
                        _stats['accepted']+=1
                        _stats['returned' if completed else 'errors']+=1
                        record=dict(shape=[81920,128256,128],thread_ident=threading.get_ident(),
                            on_main_thread=threading.current_thread() is threading.main_thread(),
                            original_read_returned=returned,scope_completed=completed,scope=None,audit=_audit)
                        if len(ws.records)==before+1:record['scope']=dict(ws.records[-1])
                        _records.append(record)
            finally:
                if owns:_execution.release()
                with _state:_active-=1
        _wrapper=read;prepared_head.read=read;_installed=True

def configure(event_image,library,qualification,device='cuda'):
    global _workspace,_closed
    with _state:
        assert _closed and not _active and not _enabled and _workspace is None
        q=json.loads(Path(qualification).read_text())
        assert q['independent_dac_compact_native_audit_passed'] and q['manifest_sha256']==_native_gate_manifest
        assert q['core_library_sha256']=='ccf1c9c0314525e0a19caf9b364631e51d038ea79c8b4b362c23d46354af0bbc' and q['loaded_core_dependency_symbol_verified']
        assert q['independent_weightcache_native_audit_passed'] and q['aux_library_sha256']=='0a38058b7b9040e79f30ed0c1bab1e45d12e6ed424f5786c802e45e20b2d1c8d'
        assert q['new_native_records']==14 and q['reused_native_records']==0
        assert q['native_records']==14 and q['returned_output_and_IO_and_named_RNG_and_weights_exact'] and q['cleanup_passed']
        assert q['original_six_case_suite_completed'] and q['uniform_CE_fast_after_real_pulse']
        assert q['audited_actual_native_raw_values']>0 and q['fast_calls']>0 and q['fallback_calls']>0
        assert hashlib.sha256(Path(library).read_bytes()).hexdigest()==_library_sha
        exact=C.CDLL(str(Path(library).resolve()),mode=__import__('os').RTLD_NOLOAD)
        actual=C.CDLL(None)
        for symbol in ['sout_dac_compact_native_begin','sout_dac_compact_native_end']:
            assert C.cast(getattr(exact,symbol),C.c_void_p).value==C.cast(getattr(actual,symbol),C.c_void_p).value
        assert actual.sout_dac_compact_native_active()==0
        from dac_weightcache_native_dependency_proof import verify
        verify(Path(library).resolve().parent,'ccf1c9c0314525e0a19caf9b364631e51d038ea79c8b4b362c23d46354af0bbc')
        from dac_compact_native import Workspace
        install()
        _workspace=Workspace(event_image,device=device);_closed=False;_stats['created']+=1

def set_enabled(value):
    global _enabled
    with _state:
        assert type(value) is bool and not _active
        if value:assert not _closed and _workspace is not None
        _enabled=value

def set_audit_enabled(value):
    global _audit
    with _state:
        assert type(value) is bool and not _active
        _audit=value

def snapshot():
    with _state:
        return dict(enabled=_enabled,closed=_closed,active_reads=_active,stats=dict(_stats),
            records=[dict(x,scope=None if x['scope'] is None else dict(x['scope'])) for x in _records],
            workspace_owned=_workspace is not None,audit=_audit,library_sha256=_library_sha)

def close():
    global _enabled,_closed,_workspace
    with _state:
        assert not _active
        _enabled=False
        if _closed:return snapshot()
        assert _workspace is not None
        _workspace.close();_workspace=None;_closed=True;_stats['closed']+=1
        return snapshot()
