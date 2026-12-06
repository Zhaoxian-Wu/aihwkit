"""Default-OFF8partition cache scan in the actual native flag library."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as C,hashlib,os,threading
path=Path(os.environ['SOUT_CACHED_PARALLEL_LIBRARY'])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='eb058d840e8c40b0889a8061a46fa0b9118ec2641936d4d9d05a0a0e938274f6'
lib=C.CDLL(None);lib.sout_cached_parallel_config.argtypes=[C.c_int];lib.sout_cached_parallel_calls.restype=C.c_ulonglong
lib.sout_cached_adjacent_native_enable.argtypes=[C.c_int]
lib.sout_cached_adjacent_native_calls.restype=C.c_ulonglong
lib.sout_cached_adjacent_native_declines.restype=C.c_ulonglong
def adjacent_counts():return [lib.sout_cached_adjacent_native_calls(),lib.sout_cached_adjacent_native_declines()]
def adjacent_state():return lib.sout_cached_adjacent_native_state()
assert adjacent_state()==0 and adjacent_counts()==[0,0]
_adjacent_selected=__import__('os').environ['SOUT_ADJACENT_SELECTED']=='1'
assert __import__('os').environ['SOUT_ADJACENT_SELECTED'] in ['0','1']
def select_adjacent(value):
 global _adjacent_selected
 assert threading.current_thread() is threading.main_thread() and not _reading and state()==0
 _adjacent_selected=bool(value)

_reading=False
def state():return lib.sout_cached_parallel_state()
def calls():return lib.sout_cached_parallel_calls()
def _set(enabled):
    partitions = 8 if enabled else 0
    adjacent = int(bool(enabled) and _adjacent_selected)
    if lib.sout_cached_parallel_config(partitions) != 0 or state() != partitions:
        raise RuntimeError("Could not configure the cached classifier partitions")
    if lib.sout_cached_adjacent_native_enable(adjacent) != 0 or adjacent_state() != adjacent:
        raise RuntimeError("Could not configure the adjacent classifier")
def set_enabled(enabled):
 assert threading.current_thread() is threading.main_thread() and not _reading
 _set(enabled)
@contextmanager
def controlled(enabled=True):
    global _reading
    if threading.current_thread() is not threading.main_thread() or _reading or state() != 0:
        raise RuntimeError("Classifier control requires the idle main thread")
    _reading = True
    try:
        _set(enabled)
        yield
    finally:
        try:
            _set(False)
        finally:
            _reading = False
assert state()==0 and calls()==0
