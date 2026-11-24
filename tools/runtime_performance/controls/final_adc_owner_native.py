"""Default-OFF native final ADC opt-in. No model/optimizer interception."""
from pathlib import Path
import ctypes as C,hashlib,os
H=Path(__file__).resolve().parent
math_path=Path(os.environ['SOUT_FINAL_ADC_LIBRARY'])
assert hashlib.sha256(math_path.read_bytes()).hexdigest()=='2a934e6fea44f87f64a265837f599507e45ca8dc4d329ff3065e50651d5bd235'
assert hashlib.sha256((math_path.parent/'libsout_gaussian_adc_owner_partitions_v3.so').read_bytes()).hexdigest()=='c34643f84aaaedf80e2053227f8df419e43b52c7ba536d423c7db27bfd91a616'
_math=C.CDLL(str(math_path));lib=C.CDLL(None)
lib.sout_final_adc_config.argtypes=[C.c_int,C.c_void_p]
lib.sout_final_adc_counts.argtypes=[C.c_void_p,C.c_size_t]
_fields=['eligible_calls','metadata_declines','gate_declines','launches','RNG_queries','mapping_queries','mapping_marks','native_polls','control_rejects','errors']
_partitioned=False
_math.sout_adc_owner_native_counts.argtypes=[C.c_void_p,C.c_size_t]
_math_fields=['calls','partitioned','original','plans_created','plans_destroyed','create_errors','run_errors','sync_errors','invalid_requests']
def math_counters():
 values=(C.c_ulonglong*9)();assert _math.sout_adc_owner_native_counts(values,9)==0
 return dict(zip(_math_fields,values))
def partitioned():return _partitioned
def set_partitioned(value):
 global _partitioned
 assert _math.sout_adc_owner_native_active()==0
 enabled=bool(lib.sout_final_adc_state())
 assert lib.sout_final_adc_config(0,C.cast(_math.sout_gaussian_adc,C.c_void_p))==0
 _partitioned=bool(value);set_enabled(enabled)
def reset_math_counters():
 assert lib.sout_final_adc_state()==0 and _math.sout_adc_owner_native_reset()==0
def math_active():return _math.sout_adc_owner_native_active()
def set_enabled(enabled):
 assert lib.sout_final_adc_config(int(enabled),C.cast(_math.sout_adc_owner_native_ephemeral4 if _partitioned else _math.sout_gaussian_adc,C.c_void_p))==0
 assert lib.sout_final_adc_state()==int(enabled)
def counters():
 v=(C.c_ulonglong*10)();assert lib.sout_final_adc_counts(v,10)==0
 return dict(zip(_fields,v))
lib.sout_final_adc_variant_config.argtypes=[C.c_int]
lib.sout_final_adc_variant_state.restype=C.c_int
def variant():return lib.sout_final_adc_variant_state()
def set_variant(value):
 assert value in [4,8]
 assert lib.sout_final_adc_variant_config(int(value))==0
 assert variant()==value
assert variant()==4
assert lib.sout_final_adc_state()==0

