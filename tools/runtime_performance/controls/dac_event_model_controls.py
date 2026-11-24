"""Scope native TLS per actual read; explicitly own the process row pool.

No caller tensor, tile, metadata or CUDA stream is stored in the receipts.
The pool owns bounded scratch and completion events independently of workers.
"""
from pathlib import Path
import ctypes as C,hashlib,threading,time
from aihwkit.simulator import rpu_base
image=Path(rpu_base.__file__)
assert hashlib.sha256(image.read_bytes()).hexdigest()=='1a00f12e0f68cca6a659a0d6e70e80316d95e74e6819798f22d2ad9583ce3475'
lib=C.CDLL(None)
mode=lib.sout_prepared_dac_native_mode;mode.argtypes=[C.c_int,C.c_int,C.c_char_p]
counts_fn=lib.sout_prepared_dac_native_counts;counts_fn.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
cached_fn=lib.sout_prepared_dac_native_cached_plans;cached_fn.restype=C.c_size_t
pool_mode=lib.sout_prepared_dac_pool_mode;pool_mode.argtypes=[C.c_int]
pool_state=lib.sout_prepared_dac_pool_state
pool_flush=lib.sout_prepared_dac_pool_flush
pool_counts_fn=lib.sout_prepared_dac_pool_counts;pool_counts_fn.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
pool_entry_fn=lib.sout_prepared_dac_pool_entry_counts;pool_entry_fn.argtypes=[C.POINTER(C.c_ulonglong),C.c_size_t]
_pool_names='calls declines allocations reuses event_creates event_records event_waits evictions frees event_destroys dispatches dispatch_errors record_errors sync_fallbacks sync_errors flushes flush_errors live_bytes peak_bytes live_events live_slots active quarantined'.split()
_installed=False;_enabled=False;_paused=False;_active=0;_closed=True
_records=[];_inside=threading.local();_lock=threading.RLock();_cleanup=None
def _raw_counts():
    values=(C.c_ulonglong*9)();assert counts_fn(values,9)==0;return list(values)
def pool_counts():
    values=(C.c_ulonglong*23)();assert pool_counts_fn(values,23)==0
    return dict(zip(_pool_names,list(values),strict=True))
def entry_counts():
    values=(C.c_ulonglong*6)();assert pool_entry_fn(values,6)==0;return list(values)
def install():
    global _installed
    with _lock:
        if _installed:return
        import prepared_head
        original=prepared_head.read
        def read(tile,errors,mapping):
            global _active
            with _lock:
                accepted=_enabled and not _paused
                if accepted:
                    assert not getattr(_inside,'active',False),'Reentrant DAC read'
                    _active+=1
            if not accepted:return original(tile,errors,mapping)
            entered=False;result=None;ok=False;before=None
            try:
                before=_raw_counts();assert cached_fn()==0
                assert mode(1,1,str(image).encode())==0
                entered=True;_inside.active=True
                result=original(tile,errors,mapping);ok=True;return result
            finally:
                try:
                    if entered:
                        after=_raw_counts();plans=cached_fn()
                        assert mode(0,1,None)==0 and cached_fn()==0
                        _inside.active=False
                        delta=[b-a for a,b in zip(before,after)]
                        assert plans==delta[6]==delta[7]==0
                        record=dict(thread_ident=threading.get_ident(),on_main_thread=threading.current_thread() is threading.main_thread(),
                            shape=list(errors.shape),counts=delta,plans_before_cleanup=plans,plans_after_cleanup=0,
                            original_read_returned=ok,prepared_path_supported=result is not None,
                            native_TLS_disabled=True,pool_admission_retained=pool_state()==1)
                        with _lock:_records.append(record)
                finally:
                    _inside.active=False
                    with _lock:_active-=1
        prepared_head.read=read;_installed=True
def configure():
    global _enabled,_paused,_closed,_cleanup
    install()
    with _lock:
        assert _closed and not _active and not _enabled and pool_state()==0
        assert pool_mode(1)==0
        _enabled=True;_paused=False;_closed=False;_cleanup=None
def pause(value):
    global _paused
    with _lock:
        assert not _closed and not _active
        _paused=bool(value)
def counts():
    with _lock:return [sum(x['counts'][i] for x in _records) for i in range(9)]
def cached():
    with _lock:return sum(x['plans_after_cleanup'] for x in _records)
def records():
    with _lock:return list(_records)
def active():
    with _lock:return _active
def cleanup():
    with _lock:return _cleanup
def close():
    global _enabled,_paused,_closed,_cleanup
    with _lock:
        assert not _active and not getattr(_inside,'active',False)
        if _closed:return _cleanup
        _enabled=False;_paused=False
        before=pool_counts();assert pool_mode(0)==0
        start=time.perf_counter();assert pool_flush()==0
        after=pool_counts()
        assert pool_state()==0 and all(after[k]==0 for k in ['live_bytes','live_events','live_slots','active','quarantined'])
        assert after['allocations']==after['frees'] and after['event_creates']==after['event_destroys']
        _cleanup=dict(before=before,after=after,seconds=time.perf_counter()-start,explicit_stop_and_owned_event_flush=True)
        _closed=True;return _cleanup
