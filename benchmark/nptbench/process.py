"""Worker isolation, sampling, experiment fingerprints and persisted records."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .runtime import BENCHMARK_ROOT
from .validation import can_reuse, classify_failure

def run_with_timeout(cmd,timeout,**kwargs):
    proc=subprocess.Popen(cmd,start_new_session=os.name=='posix',**kwargs)
    try:
        code=proc.wait(timeout=timeout)
    except BaseException:
        if os.name=='posix':
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        else:proc.kill()
        proc.wait()
        raise
    if code:raise subprocess.CalledProcessError(code,cmd)

def experiment_fingerprint(args):
    import importlib.metadata
    versions={}
    for name in ('openmm','nv-openmm-plugin','numpy'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='missing'
    paths=[BENCHMARK_ROOT/name for name in ('benchmark.py','profile_case.py','trace_summary.py')]
    paths+=sorted((BENCHMARK_ROOT/'nptbench').rglob('*.py'))
    code={path.relative_to(BENCHMARK_ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
          for path in paths}
    runtime={}
    for path in (Path(sys.prefix)/'conda-meta').glob('*.json'):
        item=json.loads(path.read_text())
        runtime[item['name']]=[item['version'],item['build']]
    payload=dict(code=code,versions=versions,runtime=runtime,minimize=args.minimize,
                 com_frequency=getattr(args,'com_frequency',1),timestep_fs=args.timestep_fs,gpu=args.gpu,
                 energy_tolerance=getattr(args,'energy_tolerance',.01),
                 gpu_identity=getattr(args,'gpu_identity','unavailable'),
                 cuda_environment={k:v for k,v in os.environ.items() if k.startswith(('CUPO_','OPENMM_'))})
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

def worker_arguments(args,scenario,backend,cells,mode,fingerprint):
    values=['--data',args.data,'--scenario',scenario,'--backend',backend,'--cells',str(cells),
        '--mode',mode,'--steps',str(args.steps),'--warmup',str(args.warmup),
        '--repeats',str(args.repeats),'--timestep-fs',str(args.timestep_fs),
        '--gpu',str(args.gpu),'--experiment-fingerprint',fingerprint]
    values+=['--energy-tolerance',str(getattr(args,'energy_tolerance',.01))]
    values+=['--com-frequency',str(getattr(args,'com_frequency',1))]
    if args.minimize:values.append('--minimize')
    return values

def run_case(args,scenario,backend,cells,mode):
    fingerprint=experiment_fingerprint(args)
    cmd=[sys.executable,str(BENCHMARK_ROOT/'benchmark.py'),'worker']+worker_arguments(args,scenario,backend,cells,mode,fingerprint)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu))
    stem=Path(args.output)/f'{scenario}-{backend}-{cells}-{mode}'
    if args.resume and Path(str(stem)+'.json').exists():
        old=json.loads(Path(str(stem)+'.json').read_text())
        expected=dict(scenario=scenario,backend=backend,cells=cells,mode=mode,
            input_sha256=hashlib.sha256((Path(args.data)/scenario/'input.pdb.gz').read_bytes()).hexdigest(),
            provenance_sha256=hashlib.sha256((Path(args.data)/scenario/'provenance.json').read_bytes()).hexdigest(),
            steps=args.steps,warmup=args.warmup,repeats=args.repeats,timestep_fs=args.timestep_fs,
            experiment_fingerprint=fingerprint)
        if can_reuse(old,expected):
            print('Reused '+str(stem),flush=True)
            return old
    peak=0
    started=time.time()
    with open(str(stem)+'.log','w') as stream:
        proc=subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        timeout=False
        while proc.poll() is None:
            try:
                mem=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                    '--format=csv,noheader,nounits'],text=True,timeout=5)
                for line in mem.splitlines():
                    pid,used=line.split(',')
                    if int(pid)==proc.pid:
                        peak=max(peak,int(used))
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            if time.time()-started > args.timeout:
                proc.kill(); proc.wait(); timeout=True
                break
            time.sleep(0.2)
    log=Path(str(stem)+'.log').read_text(errors='replace')
    result=None
    if proc.returncode==0:
        for line in reversed(log.splitlines()):
            try:
                candidate=json.loads(line)
                if isinstance(candidate,dict) and candidate.get('status')=='ok':
                    result=candidate; break
            except ValueError:
                pass
    if result is None:
        result={'status':'timeout' if timeout else classify_failure(log,proc.returncode),
                'scenario':scenario,'backend':backend,'cells':cells,'mode':mode,
                'returncode':proc.returncode,'error_tail':log[-2000:]}
    result.update(peak_gpu_memory_mib_sampled=peak,elapsed_seconds=time.time()-started)
    Path(str(stem)+'.json').write_text(json.dumps(result,indent=2))
    with open(Path(args.output)/'results.jsonl','a') as stream:
        stream.write(json.dumps(result)+'\n')
    print(json.dumps(result),flush=True)
    return result
