"""Run unchanged BM model tests with the qualified row-statistics loss module."""
from pathlib import Path
import hashlib,json,os,runpy,sys
import torch
import nll_row_stats_model as loss
from receipt_exit_observer import run_with_receipt

HERE=Path(__file__).resolve().parent
assert 'nll_sparse' not in sys.modules
original_cross_entropy=torch.nn.functional.cross_entropy
loss.set_row_stats(True)
sys.modules['nll_sparse']=loss
arguments=sys.argv[1:]
if arguments[:2]==['-m','pytest']:
    kind='Muon'
    expected=3
else:
    assert arguments and Path(arguments[0]).name=='probe_thread_rows_controlled_grad.py'
    kind='controlled'
    expected=2
def execute_original():
    if kind=='Muon':
        import pytest
        return int(pytest.main(arguments[2:]))
    sys.argv=arguments
    runpy.run_path(arguments[0],run_name='__main__')
    return 0
def record_gate(code):
    assert sys.modules['nll_sparse'] is loss
    assert torch.nn.functional.cross_entropy is original_cross_entropy
    calls=loss.row_stats_counters()
    assert calls==dict(forwards=expected,backwards=expected),calls
    assert loss._row_stats_enabled
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    path=Path(os.environ['SOUT_COMBINED_LOSS_GATE']);assert not path.exists()
    path.write_text(json.dumps(dict(combined_loss_gate_passed=True,kind=kind,child_exit_code=code,
        unchanged_original_test_executed=True,module_alias_exact=True,global_Torch_cross_entropy_unchanged=True,
        original_forward_code_preserved_by_parent_tests=True,row_stats_fixed_on=True,row_stats_calls=calls,
        total_loss_calls=loss.counters(),loss_module_sha256=sha(Path(loss.__file__)),
        loss_library_sha256=sha(Path(os.environ['SOUT_NLL_ROW_STATS_LIBRARY'])),
        original_test_filename='test_thread_rows_training.py' if kind=='Muon' else 'probe_thread_rows_controlled_grad.py',
        full_model_aggregate_qualified=False,whole_step_speed_verified=False),indent=2)+'\n')
code=run_with_receipt(execute_original,record_gate)
raise SystemExit(code)
