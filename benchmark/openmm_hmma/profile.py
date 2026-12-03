"""Same-plugin paired kernel captures, rejecting observed external GPU work."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import signal
import statistics
import subprocess
import sys
import time
from openmm_optimization.sweep import ensure_idle


def read_trace(path,calls):
    with sqlite3.connect(path) as db:
        rows=db.execute('SELECT s.value,k.start,k.end,k.gridX,k.blockX,k.registersPerThread,k.staticSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start').fetchall()
    selected=[r for r in rows if 'computeNonbonded' in r[0]]
    if len(selected)!=calls: raise ValueError('Wrong computeNonbonded launch coverage')
    samples=[(r[2]-r[1])/1e6 for r in selected]
    return {'calls':calls,'median_ms':statistics.median(samples),'samples_ms':samples,
            'grid':sorted({r[3] for r in selected}),'block':sorted({r[4] for r in selected}),
            'registers':sorted({r[5] for r in selected}),'static_shared_bytes':sorted({r[6] for r in selected})}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--plugin',required=True);p.add_argument('--gpu',default='2')
    p.add_argument('--nsys',default='/usr/local/cuda-12.8/bin/nsys')
    p.add_argument('--rounds',type=int,default=3);p.add_argument('--calls',type=int,default=30)
    p.add_argument('--modes',nargs='+',choices=['off','hmma','scalar','compact','compact-reduce','compact-group'],default=['off','hmma','scalar'])
    p.add_argument('--cache-config',choices=['default','l1','equal','shared'],default='default')
    p.add_argument('--block-size',choices=['128','256','512'])
    p.add_argument('--scales',nargs='+',type=int,default=[45,90]);a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    records=[]
    for scale in a.scales:
        for repeat in range(a.rounds):
            for mode in (a.modes if repeat%2==0 else list(reversed(a.modes))):
                deadline=time.monotonic()+180
                while True:
                    try:
                        ensure_idle(a.gpu)
                        break
                    except RuntimeError:
                        if time.monotonic()>deadline: raise
                        time.sleep(1)
                stem=root/f'{mode}-{scale}-r{repeat}'
                env={k:v for k,v in os.environ.items() if not k.startswith('FASTPO_')}
                env.update(CUDA_VISIBLE_DEVICES=a.gpu,OPENMM_PLUGIN_DIR=str(Path(a.plugin).absolute().parent),FASTPO_FORCE_PREFILTER=mode)
                if a.cache_config!='default': env['FASTPO_FORCE_CACHE_CONFIG']=a.cache_config
                if a.block_size: env['FASTPO_FORCE_BLOCK_SIZE']=a.block_size
                command=[a.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none',
                         '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','-o',str(stem),
                         sys.executable,'-m','openmm_hmma.profile_case',str(Path(a.data_root)/f'dhfr-{scale}.bin'),
                         '--output',str(stem)+'.json','--plugin',a.plugin,'--gpu',a.gpu,'--calls',str(a.calls)]
                busy=False;polls=0
                for suffix in ('.pid','.phase'): stem.with_suffix(suffix).unlink(missing_ok=True)
                with stem.with_suffix('.log').open('w') as log:
                    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:
                        while proc.poll() is None:
                            phase=stem.with_suffix('.phase')
                            if phase.exists() and phase.read_text()=='capture':
                                try: ensure_idle(a.gpu,{proc.pid,int(stem.with_suffix('.pid').read_text())})
                                except RuntimeError: busy=True
                                polls+=1
                            time.sleep(.1)
                    finally:
                        if proc.poll() is None or proc.returncode:
                            try: os.killpg(proc.pid,signal.SIGTERM)
                            except ProcessLookupError: pass
                            try: proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                if proc.returncode or busy: raise RuntimeError('Rejected profile; see '+str(stem)+'.log')
                ensure_idle(a.gpu)
                subprocess.run([a.nsys,'export','--type=sqlite','--force-overwrite=true','-o',str(stem)+'.sqlite',str(stem)+'.nsys-rep'],check=True,stdout=subprocess.DEVNULL)
                trace=read_trace(str(stem)+'.sqlite',a.calls)
                item=json.loads(stem.with_suffix('.json').read_text())
                if any(r['plugin_sha256']!=item['plugin_sha256'] or
                       (r['scale']==scale and r['fixture_sha256']!=item['fixture_sha256']) for r in records):
                    raise ValueError('Fixture or plugin differs between modes')
                item.update(scale=scale,repeat=repeat,trace=trace,resource_polls=polls,
                            resource_policy='No external compute process observed before/during/after capture; sampled checks cannot exclude shorter activity')
                stem.with_suffix('.json').write_text(json.dumps(item,indent=2)+'\n')
                records.append(item);print(json.dumps({'mode':mode,'scale':scale,'repeat':repeat,'trace':trace}),flush=True)
                (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__': main()
