"""Record scheduler readbacks before importing any tensor library."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys
D=Path(__file__).resolve().parent;settings=json.loads(Path(sys.argv[1]).read_text());out=Path(settings['case_root'])
allowed=sorted(os.sched_getaffinity(0));assert allowed==settings['allocated_CPUs'] and len(allowed)==4
assert os.environ.get('CUDA_VISIBLE_DEVICES') not in [None,'','-1']
def inspect():
 result={}
 for cpu in allowed:
  p=Path('/sys/devices/system/cpu')/f'cpu{cpu}'
  result[str(cpu)]=dict(governor=(p/'cpufreq/scaling_governor').read_text().strip(),package=int((p/'topology/physical_package_id').read_text()),core=int((p/'topology/core_id').read_text()))
 return result
before=inspect();assert all(x['governor']==settings['governor'] for x in before.values()),before
receipt=dict(before=before,CPU_affinity=allowed,CPU_frequency_request=os.environ.get('SLURM_CPU_FREQ_REQ'),CUDA_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],SLURM_JOB_GPUS=os.environ.get('SLURM_JOB_GPUS'),SLURM_STEP_GPUS=os.environ.get('SLURM_STEP_GPUS'),expected_governor=settings['governor'])
(out/'governor-before.json').write_text(json.dumps(receipt,indent=2)+'\n')
env=dict(os.environ,**settings['public_environment']);command=settings['command']
# LD_PRELOAD applies only to the actual numeric child, never to srun itself.
command=[command[0],'-u',str(D/'cache_child.py'),*command[2:]]
print('exact_command='+shlex.join(command),flush=True);subprocess.run(command,check=True,env=env)
after=inspect();assert all(x['governor']==settings['governor'] for x in after.values())
receipt.update(after=after,complete=True);(out/'governor.json').write_text(json.dumps(receipt,indent=2)+'\n')
