"""Default-OFF8partition cache scan in the actual native flag library."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as C,hashlib,os,threading
path=Path(os.environ['SOUT_CACHED_PARALLEL_LIBRARY'])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='2fdbe24ec51336511cdaedb857fc4b0a5c3ae7d88476500d9121ab00ffd12f88'
lib=C.CDLL(None);lib.sout_cached_parallel_config.argtypes=[C.c_int];lib.sout_cached_parallel_calls.restype=C.c_ulonglong
_reading=False
def state():return lib.sout_cached_parallel_state()
def calls():return lib.sout_cached_parallel_calls()
def _set(enabled):
 assert lib.sout_cached_parallel_config(8 if enabled else 0)==0
 assert state()==(8 if enabled else 0)
def set_enabled(enabled):
 assert threading.current_thread() is threading.main_thread() and not _reading
 _set(enabled)
@contextmanager
def controlled(enabled=True):
 global _reading
 assert threading.current_thread() is threading.main_thread() and not _reading and state()==0
 _reading=True;_set(enabled)
 try:yield
 finally:_set(False);_reading=False
assert state()==0 and calls()==0
