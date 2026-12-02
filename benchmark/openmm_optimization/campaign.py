"""Validate baseline/winner/cuPo sequentially while advertising GPU ownership."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from .reservation import Reservation
from .sweep import ensure_idle
from .retry import run_checked


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--plugin',required=True);p.add_argument('--driver',required=True);p.add_argument('--gpu',default='2')
    p.add_argument('--python',default=sys.executable);p.add_argument('--nsys',default='nsys');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    gpu_identity=subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
    with Reservation(a.gpu,a.driver):
        owner=(os.getpid(),)
        for cells in (45,90):
            gold=out/f'wheel-{cells}.json'
            configs=[('wheel',{},None),('default',{},a.plugin),
                ('best',{'CACHE_CONFIG':'l1','BLOCK_SIZE':'512'},a.plugin),
                ('aggregate',{'CACHE_CONFIG':'l1','BLOCK_SIZE':'512','ACCUMULATE_TARGET':'1'},a.plugin),
                ('cupo',{},None)]
            for name,settings,plugin in configs:
                env={k:v for k,v in os.environ.items() if not k.startswith('FASTPO_') and k!='OPENMM_PLUGIN_DIR'}
                env.update(CUDA_VISIBLE_DEVICES=a.gpu,LD_PRELOAD=a.driver)
                env.update({'FASTPO_FORCE_'+k:v for k,v in settings.items()})
                if plugin:env['OPENMM_PLUGIN_DIR']=str(Path(plugin).parent)
                engine='cupo' if name=='cupo' else 'openmm';target=out/f'{name}-{cells}'
                command=[a.python,'-m','openmm_optimization.case',str(Path(a.data_root)/f'dhfr-{cells}.bin'),
                         '--engine',engine,'--output',str(target)+'.json']
                if plugin:command+=['--expected-plugin',plugin]
                if name=='wheel':command+=['--emit-rebuild-reference']
                elif name!='cupo':command+=['--rebuild-reference',str(gold)]
                if name=='aggregate':command+=['--warmup','5','--calls','5']
                fixture=json.loads((Path(a.data_root)/f'dhfr-{cells}.json').read_text())
                expected={'engine':engine,'fixture_sha256':fixture['fixture_sha256'],'gpu_identity':gpu_identity,
                          'settings':{'FASTPO_FORCE_'+k:v for k,v in settings.items()},'calls':5 if name=='aggregate' else 60,
                          'warmup':5 if name=='aggregate' else 60,'profiled':False,'output_shape':[fixture['atoms'],3],
                          'output_dtype':'float64'}
                if plugin:expected['plugin_sha256']=hashlib.sha256(Path(plugin).read_bytes()).hexdigest()
                run_checked(command,env,target,a.gpu,owner,expected)
                print('API COMPLETED',name,cells,flush=True)
                if name in ('default','best','cupo'):
                    profile=out/f'{name}-{cells}-profile'
                    base=[a.python,'-m','openmm_optimization.case',str(Path(a.data_root)/f'dhfr-{cells}.bin'),
                          '--engine',engine,'--output',str(profile)+'.json','--profile','--warmup','30','--calls','30']
                    if plugin:base+=['--expected-plugin',plugin]
                    profile_expected=dict(expected,profiled=True,calls=30,warmup=30)
                    run_checked([a.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none',
                        '--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop',
                        '--force-overwrite=true','-o',str(profile),*base],env,profile,a.gpu,owner,profile_expected,nsys=a.nsys)
                    print('PROFILE COMPLETED',name,cells,flush=True)


if __name__=='__main__':main()
