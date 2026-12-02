"""Run serialized vendor captures, exporting auditable SQLite kernel traces."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--gpu',default='7')
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--nsys',default='nsys')
    a=p.parse_args();root=Path(a.root)
    python=a.python
    nsys=a.nsys
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu)
    for cells in (1,45,90):
        for engine in ('openmm','cupo-pme','cupo-prolate'):
            out=root/f'{engine}-{cells}'
            subprocess.run([nsys,'profile','--sample=none','--cpuctxsw=none','--trace=cuda',
                '--cuda-graph-trace=node',
                '--force-overwrite=true','--capture-range=cudaProfilerApi','--capture-range-end=stop',
                '-o',str(out),python,'-m','dhfr_matched.vendor_bench',str(root/f'dhfr-{cells}.bin'),
                '--engine',engine,'--profile','--output',str(out)+'.json'],env=env,check=True)
            subprocess.run([nsys,'export','--type=sqlite','--force-overwrite=true','-o',str(out)+'.sqlite',str(out)+'.nsys-rep'],check=True)
            print('COMPLETED',engine,cells,flush=True)


if __name__=='__main__':main()
