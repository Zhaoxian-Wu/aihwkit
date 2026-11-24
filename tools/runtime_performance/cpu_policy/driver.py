from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys,time
D=Path(__file__).resolve().parent;read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n,h in read(D/'deployment.json')['files'].items():assert sha(D/n)==h,n
plan=read(D/'plan.json');H=Path(plan['qualified_adapter']);B=H.parent;root=B/'g3-dac-ptxscan-training'/os.environ['SLURM_JOB_ID'];admission=read(root/'admission.json')
assert admission['passed'] and admission['manifest_sha256']==plan['qualified_manifest_sha256']==sha(H/'deployment.json')
for n,h in admission['dependency_sha256'].items():assert sha(n)==h,n
for n,h in admission['CPU_output_sha256'].items():assert sha(root/n)==h,n
for n,h in read(H/'deployment.json')['files'].items():assert sha(H/n)==h,n
allocated=sorted(os.sched_getaffinity(0));assert len(allocated)==4
import torch
free,total=torch.cuda.mem_get_info();assert free>=260*2**30 and torch.cuda.get_device_capability()==(10,3)
(root/'CPU_GOVERNOR_PROTOCOL.json').write_text(json.dumps(dict(plan_sha256=sha(D/'plan.json'),adapter=D.name,manifest_sha256=sha(D/'deployment.json'),allocated_CPUs=allocated,GPU_free_bytes=free,GPU_total_bytes=total,science_unchanged=True),indent=2)+'\n')
for case in plan['cases']:
 label=case['label'];template=plan['templates'][case['template']];case_root=root/'cpu-governor-cases'/label;case_root.mkdir(parents=True,exist_ok=False)
 payload=case_root/case['template'];command=[v.replace(plan['old_output'],str(root)) for v in template['command']]
 command[command.index('--output')+1]=str(payload)
 if label!='candidate-pure':command=[x for x in command if x!='--profile']
 if label=='baseline-second':command=[x for x in command if x!='--fixed-evaluation']
 environment={k:v.replace(plan['old_output'],str(root)) for k,v in template['environment'].items()}
 settings=dict(case_root=str(case_root),payload=str(payload),command=command,public_environment=environment,allocated_CPUs=allocated,governor=case['governor'],label=label)
 path=case_root/'settings.json';path.write_text(json.dumps(settings,indent=2)+'\n')
 env=dict(os.environ);env.pop('LD_PRELOAD',None);env.pop('SLURM_CPU_FREQ_REQ',None)
 step=['srun','--nodes=1','--ntasks=1','--cpus-per-task=4','--gres=gpu:nvidia_b300_sxm6_ac:1','--exact']
 if case['governor']=='performance':step.append('--cpu-freq=Performance')
 step.extend([sys.executable,'-u',str(D/'step.py'),str(path)])
 print('exact_command='+shlex.join(step),flush=True);subprocess.run(step,check=True,env=env)
 for _readback_attempt in range(51):
  restored={str(cpu):(Path('/sys/devices/system/cpu')/f'cpu{cpu}/cpufreq/scaling_governor').read_text().strip() for cpu in allocated}
  if set(restored.values())=={'powersave'}:break
  time.sleep(0.1)
 assert set(restored.values())=={'powersave'},restored
 (case_root/'restored-governor.json').write_text(json.dumps(restored,indent=2)+'\n')
(root/'CPU_GOVERNOR_COMPLETE.json').write_text(json.dumps(dict(cases=5,original33_updates_per_arm=True,original_matched_evaluation_and_restore_preserved=True,only_CPU_governor_changed=True,all_governors_read_back_and_restored=True,whole_step_speed_verified=False,replication_required_before_selection=2,production_changed=False),indent=2)+'\n')
command=[sys.executable,str(D/'audit.py'),'--job',os.environ['SLURM_JOB_ID'],'--adapter',str(D),'--output',str(root/'cpu-governor-independent-audit.json')]
print('exact_command='+shlex.join(command),flush=True);subprocess.run(command,check=True)
