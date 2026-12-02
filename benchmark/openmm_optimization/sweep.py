"""Bounded source-build tuning sweep; ranking uses separately captured kernels."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


CONFIGS=[('default',{}),('l1',{'CACHE_CONFIG':'l1'}),('equal',{'CACHE_CONFIG':'equal'}),
         ('l1-grid6',{'CACHE_CONFIG':'l1','BLOCKS_PER_SM':'6'}),
         ('l1-grid6-b128',{'CACHE_CONFIG':'l1','BLOCKS_PER_SM':'6','BLOCK_SIZE':'128'}),
         ('l1-b512',{'CACHE_CONFIG':'l1','BLOCK_SIZE':'512'}),
         ('l1-fine',{'CACHE_CONFIG':'l1','LARGE_BLOCKS':'0'}),
         ('l1-fine-grid6-b128',{'CACHE_CONFIG':'l1','LARGE_BLOCKS':'0','BLOCKS_PER_SM':'6','BLOCK_SIZE':'128'})]
ACCUM_CONFIGS=[('default',{}),('l1-b512',{'CACHE_CONFIG':'l1','BLOCK_SIZE':'512'}),
    ('accum',{'ACCUMULATE_TARGET':'1'}),
    ('accum-l1',{'ACCUMULATE_TARGET':'1','CACHE_CONFIG':'l1'}),
    ('accum-l1-b512',{'ACCUMULATE_TARGET':'1','CACHE_CONFIG':'l1','BLOCK_SIZE':'512'}),
    ('accum-l1-grid6-b128',{'ACCUMULATE_TARGET':'1','CACHE_CONFIG':'l1','BLOCKS_PER_SM':'6','BLOCK_SIZE':'128'})]
FOLLOW_CONFIGS=[('b512',{'BLOCK_SIZE':'512'}),
    ('l1-grid6-b512',{'CACHE_CONFIG':'l1','BLOCKS_PER_SM':'6','BLOCK_SIZE':'512'}),
    ('accum-l1-grid6-b256',{'ACCUMULATE_TARGET':'1','CACHE_CONFIG':'l1','BLOCKS_PER_SM':'6','BLOCK_SIZE':'256'})]


def ensure_idle(gpu,allowed_pids=()):
    uuid=subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True)
    if any(line.strip().endswith(uuid) and int(line.split(',')[0]) not in allowed_pids for line in rows.splitlines()):
        raise RuntimeError('External GPU process detected; refusing shared-card timing')


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--plugin',required=True);p.add_argument('--driver',required=True);p.add_argument('--gpu',default='2')
    p.add_argument('--experiment',choices=['launch','accum','follow'],default='launch')
    p.add_argument('--python',default=sys.executable);p.add_argument('--nsys',default='nsys');a=p.parse_args()
    out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    configs={'launch':CONFIGS,'accum':ACCUM_CONFIGS,'follow':FOLLOW_CONFIGS}
    for name,settings in configs[a.experiment]:
        ensure_idle(a.gpu)
        env={k:v for k,v in os.environ.items() if not k.startswith('FASTPO_')}
        env.update(CUDA_VISIBLE_DEVICES=a.gpu,OPENMM_PLUGIN_DIR=str(Path(a.plugin).parent),LD_PRELOAD=a.driver)
        env.update({'FASTPO_FORCE_'+k:v for k,v in settings.items()})
        target=out/name
        target.with_suffix('.complete').unlink(missing_ok=True)
        command=[a.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node',
                 '--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','-o',str(target),
                 a.python,'-m','openmm_optimization.case',str(Path(a.data_root)/'dhfr-90.bin'),
                 '--output',str(target)+'.json','--profile','--warmup','30','--calls','30',
                 '--expected-plugin',a.plugin]
        with target.with_suffix('.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        ensure_idle(a.gpu)
        subprocess.run([a.nsys,'export','--type=sqlite','--force-overwrite=true','-o',str(target)+'.sqlite',str(target)+'.nsys-rep'],check=True)
        target.with_suffix('.complete').write_text('GPU idle checks passed before/after; trace exported\n')
        print('COMPLETED',name,flush=True)


if __name__=='__main__':main()
