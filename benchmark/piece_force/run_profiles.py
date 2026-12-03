"""Capture complete native kernels only during checked idle GPU windows."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import time
from openmm_optimization.sweep import ensure_idle
from .trace import read_trace
from .summarize import validate_record
from cupo_repro.capture_case import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--data-root',required=True)
    p.add_argument('--hook',required=True);p.add_argument('--ptx',required=True);p.add_argument('--driver',required=True)
    p.add_argument('--gpu',default='7');p.add_argument('--nsys',required=True);p.add_argument('--python',default=sys.executable)
    p.add_argument('--calls',type=int,default=30);p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--scales',type=int,nargs='+',default=[45,90]);p.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    gpu_uuid=subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    for scale in a.scales:
        for repeat in range(a.rounds):
            for engine in (['original','own'] if repeat%2==0 else ['own','original']):
                stem=root/f'{engine}-{scale}-r{repeat}';deadline=time.monotonic()+a.timeout;attempt=0
                if Path(str(stem)+'.complete').exists() and Path(str(stem)+'.json').exists():
                    prior=json.loads(Path(str(stem)+'.json').read_text())
                    validate_record(prior,engine,scale)
                    if (prior['ptx_sha256']==sha(a.ptx) and prior['hook_sha256']==sha(a.hook)
                        and prior['fixture_sha256']==sha(Path(a.data_root)/f'dhfr-{scale}.bin')
                        and prior['gpu_uuid']==gpu_uuid and prior['calls']==a.calls
                        and prior['backend']['library_sha256']==sha(prior['backend']['library_path'])):
                        actual_trace=read_trace(str(stem)+'.sqlite',a.calls,{45:13600,90:27880}[scale])
                        if actual_trace!=prior['trace']:
                            raise ValueError('Cached JSON trace differs from actual SQLite capture')
                        print('REUSED '+stem.name,flush=True);continue
                while True:
                    if time.monotonic()>deadline:raise RuntimeError('No accepted profiling window for '+stem.name)
                    try:ensure_idle(a.gpu)
                    except RuntimeError:
                        if attempt%30==0:print('WAITING '+stem.name,flush=True)
                        attempt+=1;time.sleep(1);continue
                    attempt+=1;pidfile=Path(str(stem)+'.pid');pidfile.unlink(missing_ok=True)
                    phasefile=Path(str(stem)+'.phase');phasefile.unlink(missing_ok=True)
                    marker=Path(str(stem)+'.complete');marker.unlink(missing_ok=True)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu_uuid,FASTPO_PROFILE_PID_FILE=str(pidfile),FASTPO_PROFILE_PHASE_FILE=str(phasefile))
                    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
                    command=[a.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node',
                             '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','-o',str(stem),
                             'env','LD_PRELOAD='+a.hook+':'+a.driver,'CUPO_COUNT_PTX='+a.ptx,
                             'CUPO_COUNT_CUDART='+os.environ['CUPO_COUNT_CUDART'],a.python,'-m','piece_force.profile_case',
                             str(Path(a.data_root)/f'dhfr-{scale}.bin'),'--hook',a.hook,'--output',str(stem)+'.json',
                             '--engine',engine,'--calls',str(a.calls)]
                    busy=False;polls=0
                    with Path(str(stem)+'.log').open('w') as log:
                        proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        try:
                            while proc.poll() is None:
                                allowed={proc.pid}
                                if pidfile.exists():
                                    try:allowed.add(int(pidfile.read_text()))
                                    except (OSError,ValueError):pass
                                if phasefile.exists() and phasefile.read_text()=='capture':
                                    try:ensure_idle(a.gpu,allowed)
                                    except RuntimeError:busy=True
                                    polls+=1
                                time.sleep(.1)
                        finally:
                            if proc.poll() is None:
                                os.killpg(proc.pid,signal.SIGTERM)
                                try:proc.wait(timeout=10)
                                except subprocess.TimeoutExpired:
                                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    reason=None
                    if busy:reason='external_gpu_work'
                    elif proc.returncode:
                        log=Path(str(stem)+'.log').read_text()
                        if 'External GPU process during captured range' in log:reason='external_gpu_work'
                        elif 'UNMATCHED runtime piece' in log:reason='different_tuned_variant'
                        else:raise RuntimeError('Profile failed: '+str(stem)+'.log')
                    if reason is None:
                        subprocess.run([a.nsys,'export','--type=sqlite','--force-overwrite=true','-o',str(stem)+'.sqlite',str(stem)+'.nsys-rep'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                        try:trace=read_trace(str(stem)+'.sqlite',a.calls,{45:13600,90:27880}[scale])
                        except ValueError as error:
                            if 'tuned piece variant' in str(error):reason='different_tuned_variant'
                            else:raise
                    if reason:
                        rejected=root/'rejected';rejected.mkdir(exist_ok=True)
                        for suffix in ('.json','.log','.sqlite','.nsys-rep'):
                            path=Path(str(stem)+suffix)
                            if path.exists():path.rename(rejected/(stem.name+'-'+str(time.time_ns())+suffix))
                        print('REJECTED '+reason+' '+stem.name,flush=True);continue
                    item=json.loads(Path(str(stem)+'.json').read_text())
                    if not item['valid']:raise ValueError('Invalid full-force output')
                    if not item.get('timing_resource_checked'):raise ValueError('Missing in-process resource boundary checks')
                    item.update(trace=trace,gpu_uuid=gpu_uuid,resource_policy='No external compute process observed before/during/after capture; only the measurement range is gated; sampled checks cannot exclude shorter activity',resource_polls=polls+2,attempt=attempt)
                    Path(str(stem)+'.json').write_text(json.dumps(item,indent=2)+'\n')
                    marker.write_text('Validated full force, exact variant, launch coverage and sampled resource checks\n')
                    print('COMPLETED '+stem.name+' median_ms='+str(trace['median_ms']),flush=True);break


if __name__=='__main__':main()
