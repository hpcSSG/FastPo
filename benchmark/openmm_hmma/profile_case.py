"""Profile native complete force calls, with resource checks at capture boundaries."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import subprocess
from dhfr_matched.fixture import read_fixture
from dhfr_matched.strict_bench import NativeDirect, force_metrics
from nptbench.runtime import cuda_runtime_path
from openmm_optimization.sweep import ensure_idle


def main():
    p=argparse.ArgumentParser()
    p.add_argument('input'); p.add_argument('--output',required=True)
    p.add_argument('--plugin',required=True); p.add_argument('--gpu',required=True)
    p.add_argument('--calls',type=int,default=30)
    a=p.parse_args(); out=Path(a.output)
    pidtemp=out.with_suffix('.pid.tmp')
    pidtemp.write_text(str(os.getpid()))
    pidtemp.replace(out.with_suffix('.pid'))
    particles, exceptions, reference, constants=read_fixture(a.input)
    backend=NativeDirect(particles,exceptions,constants)
    library=str(Path(a.plugin).resolve())
    if library not in {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()}:
        raise RuntimeError('Wrong CUDA plugin')
    for _ in range(30): backend.force()
    pre=force_metrics(backend.force(),reference)
    tolerance=1.e-6 if os.environ.get('FASTPO_FORCE_PREFILTER','').startswith('compact') else 1.e-4
    if tolerance==1.e-6:
        from .compact import validate_metrics
        validate_metrics(pre)
    elif pre['nrmse']>tolerance: raise RuntimeError('Reference mismatch')
    runtime=ctypes.CDLL(str(cuda_runtime_path(sys.prefix)))
    deadline=time.monotonic()+180
    while True:
        try:
            ensure_idle(a.gpu,{os.getpid()})
            break
        except RuntimeError:
            if time.monotonic()>deadline: raise
            time.sleep(.2)
    out.with_suffix('.phase').write_text('capture')
    if runtime.cudaProfilerStart()!=0: raise RuntimeError('Profiler start failed')
    for _ in range(a.calls): backend.force()
    if runtime.cudaProfilerStop()!=0: raise RuntimeError('Profiler stop failed')
    out.with_suffix('.phase').write_text('done')
    ensure_idle(a.gpu,{os.getpid()})
    post=force_metrics(backend.force(),reference)
    if tolerance==1.e-6: validate_metrics(post)
    elif post['nrmse']>tolerance: raise RuntimeError('Post reference mismatch')
    item={'mode':os.environ.get('FASTPO_FORCE_PREFILTER','off'),'atoms':len(particles),
          'settings':{k:v for k,v in os.environ.items() if k.startswith('FASTPO_')},
          'gpu_identity':subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip(),
          'calls':a.calls,'pre':pre,'post':post,'plugin_sha256':hashlib.sha256(Path(library).read_bytes()).hexdigest(),
          'fixture_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),
          'boundary_resource_checks':True}
    out.write_text(json.dumps(item,indent=2)+'\n')


if __name__=='__main__': main()
