"""Serialize normal API timing and separate complete-direct kernel captures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True)
    p.add_argument('--gpu',default='3');p.add_argument('--python',default=sys.executable)
    p.add_argument('--nsys',default='nsys');a=p.parse_args()
    root=Path(a.root);out=root/'strict';out.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu)
    for cells in (45,90):
        for engine in ('openmm','cupo'):
            stem=f'{engine}-{cells}'
            command=[a.python,'-m','dhfr_matched.strict_bench',str(root/f'dhfr-{cells}.bin'),
                     '--engine',engine,'--output',str(out/f'{stem}.json')]
            subprocess.run(command,env=env,check=True)
            print('TIMING COMPLETED',stem,flush=True)
            profile=out/(stem+'-profile')
            command[-1]=str(profile)+'.json'
            subprocess.run([a.nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none',
                '--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop',
                '--force-overwrite=true','-o',str(profile),*command,'--calls','5','--profile'],env=env,check=True)
            subprocess.run([a.nsys,'export','--type=sqlite','--force-overwrite=true',
                '-o',str(profile)+'.sqlite',str(profile)+'.nsys-rep'],check=True)
            print('CAPTURE COMPLETED',stem,flush=True)


if __name__=='__main__':main()
