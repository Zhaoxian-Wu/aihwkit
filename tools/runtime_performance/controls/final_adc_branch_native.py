"""Default-OFF native final ADC opt-in. No model/optimizer interception."""
from pathlib import Path
import ctypes as C,hashlib,os
H=Path(__file__).resolve().parent
math_path=Path(os.environ['SOUT_FINAL_ADC_LIBRARY'])
assert hashlib.sha256(math_path.read_bytes()).hexdigest()=='2df82cf976151f3dbe15dff11f56b509aa93d562fe195bef27f27f3499eb7d18'
_math=C.CDLL(str(math_path));lib=C.CDLL(None)
lib.sout_final_adc_config.argtypes=[C.c_int,C.c_void_p]
lib.sout_final_adc_counts.argtypes=[C.c_void_p,C.c_size_t]
_fields=['eligible_calls','metadata_declines','gate_declines','launches','RNG_queries','mapping_queries','mapping_marks','native_polls','control_rejects','errors']
def set_enabled(enabled):
 assert lib.sout_final_adc_config(int(enabled),C.cast(_math.sout_gaussian_adc,C.c_void_p))==0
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

