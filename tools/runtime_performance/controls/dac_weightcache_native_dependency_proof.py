"""Check actual loaded native dependency symbols without allocating CUDA state."""
from pathlib import Path
import ctypes as C
import hashlib
import os

class DlInfo(C.Structure):
    _fields_=[('image',C.c_char_p),('base',C.c_void_p),('symbol',C.c_char_p),('address',C.c_void_p)]

def verify(build,core_sha256):
    build=Path(build).resolve()
    expected={
        'host':('libsout_dac_compact_native_v3.so','9bffc485f2ae54de7aff3dfc917dcd2b4c8d85821b76722b65e4c61b76dca3fd','sout_dac_compact_native_begin'),
        'core':('core-build/libsout_dac_compact_v1.so',core_sha256,'sout_dac_compact_run'),
        'aux':('aux-build/libsout_dac_compact_aux_v1.so','0a38058b7b9040e79f30ed0c1bab1e45d12e6ed424f5786c802e45e20b2d1c8d','sout_dac_compact_dot'),
        'counter':('counter-build/libsout_dac_density_counter_v1.so','02d7e371f752f3ed69dc3c144826fcbf06f75ba98ab605e5ba7b92d762a17454','sout_dac_density_count'),
    }
    global_image=C.CDLL(None)
    dladdr=global_image.dladdr;dladdr.argtypes=[C.c_void_p,C.POINTER(DlInfo)];dladdr.restype=C.c_int
    records={};handles={}
    for key,(relative,digest,symbol) in expected.items():
        path=build/relative;actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==digest,(key,actual)
        exact=C.CDLL(str(path),mode=os.RTLD_NOLOAD|os.RTLD_LAZY|os.RTLD_LOCAL);handles[key]=exact
        pointer=C.cast(getattr(global_image,symbol),C.c_void_p).value
        assert pointer==C.cast(getattr(exact,symbol),C.c_void_p).value,(key,'global symbol preempted')
        info=DlInfo();assert dladdr(pointer,C.byref(info))==1 and info.image
        assert Path(info.image.decode()).resolve()==path,(key,info.image)
        records[key]=dict(library_sha256=actual,loaded_image=str(path),symbol=symbol,global_and_exact_symbol_match=True,dladdr_image_exact=True)
    assert C.cast(handles['host'].sout_dac_compact_run,C.c_void_p).value==C.cast(handles['core'].sout_dac_compact_run,C.c_void_p).value
    assert all(C.cast(getattr(handles['host'],symbol),C.c_void_p).value==C.cast(getattr(handles[key],symbol),C.c_void_p).value for key,(_,_,symbol) in expected.items())
    return dict(host_all_dependency_symbols_match=True,passed=True,bindings=records,host_dependency_scope_and_global_core_symbol_match=True,CUDA_numeric_function_called=False)
