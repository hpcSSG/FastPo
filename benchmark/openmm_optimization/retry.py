"""Retry only resource-rejected work and reuse strictly compatible completed jobs."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from .sweep import ensure_idle


def compatible(target,expected):
    path=target.with_suffix('.json')
    if not target.with_suffix('.complete').exists() or not path.exists():return False
    try:
        data=json.loads(path.read_text())
        for key,value in expected.items():
            if key=='plugin_sha256':
                values=[v for k,v in data['library_sha256'].items() if Path(k).name=='libOpenMMCUDA.so']
                if values!=[value]:return False
            elif data.get(key)!=value:return False
        if not math.isfinite(data['post_accuracy']['nrmse']) or data['post_accuracy']['nrmse']>1e-4:return False
        if len(data.get('samples_ms',[]))!=data['calls']:return False
        if not data['profiled'] and data['engine']=='openmm':
            if data.get('combined_request') is None or len(data.get('rebuild_checks',[]))!=3:return False
        if data['profiled'] and not target.with_suffix('.sqlite').is_file():return False
    except (KeyError,ValueError,TypeError):return False
    return True


def run_checked(command,env,target,gpu,owner,expected,nsys=None,timeout=900):
    target=Path(target)
    if compatible(target,expected):print('REUSED',target.name,flush=True);return
    target.with_suffix('.complete').unlink(missing_ok=True)
    deadline=time.monotonic()+timeout
    while True:
        while True:
            try:ensure_idle(gpu,owner);break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                print('WAITING before '+target.name,flush=True);time.sleep(5)
        target.with_suffix('.complete').unlink(missing_ok=True)
        with target.with_suffix('.log').open('w') as log:
            result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        busy=False
        try:ensure_idle(gpu,owner)
        except RuntimeError:busy=True
        if busy:
            rejected=target.parent/'rejected';rejected.mkdir(exist_ok=True)
            if target.with_suffix('.json').exists():
                name=target.name+'-'+str(time.time_ns())+'.json'
                (rejected/name).write_bytes(target.with_suffix('.json').read_bytes())
            print('REJECTED external GPU work: '+target.name,flush=True)
            if time.monotonic()>deadline:raise RuntimeError('GPU contention retry deadline exceeded')
            continue
        if result.returncode:raise subprocess.CalledProcessError(result.returncode,command)
        if nsys:
            subprocess.run([nsys,'export','--type=sqlite','--force-overwrite=true','-o',str(target)+'.sqlite',
                            str(target)+'.nsys-rep'],stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,check=True)
        target.with_suffix('.complete').write_text('No external compute process observed before/after; metadata and export completed\n')
        if not compatible(target,expected):
            target.with_suffix('.complete').unlink(missing_ok=True)
            raise RuntimeError('Completed result does not match requested recipe')
        print('COMPLETED',target.name,flush=True);return
