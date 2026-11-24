"""Private default-off native input-owner proof for first-attempt BM checks."""
from contextlib import contextmanager
import ctypes as C
import threading


def _load():
    import bm_acceleration
    lib = bm_acceleration._load()
    lib.sout_bm_warm0_config.argtypes = [C.c_int]
    lib.sout_bm_warm0_state.argtypes = []
    lib.sout_bm_warm0_counts.argtypes = [C.POINTER(C.c_ulonglong), C.c_size_t]
    return lib


def state():
    return _load().sout_bm_warm0_state()


def counters():
    values = (C.c_ulonglong*3)()
    assert _load().sout_bm_warm0_counts(values, 3) == 0
    return dict(zip(['scopes', 'input_owner_binds', 'control_rejected'], values))


@contextmanager
def controlled(enabled):
    assert threading.current_thread() is threading.main_thread() and state() == 0
    lib = _load()
    assert lib.sout_bm_warm0_config(int(bool(enabled))) == 0
    try:
        yield
    finally:
        assert lib.sout_bm_warm0_config(0) == 0
        assert state() == 0
