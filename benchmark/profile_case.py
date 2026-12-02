"""Capture the timed NPT region with Nsight Systems (separate profiling run)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--nsys',default='/usr/local/cuda-12.8/bin/nsys')
    p.add_argument('--gpu',default='7')
    p.add_argument('--output',required=True)
    args,worker_args=p.parse_known_args()
    target=Path(args.output).resolve()
    target.parent.mkdir(parents=True,exist_ok=True)
    cmd=[args.nsys,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
         '--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
         '--capture-range-end=stop','--force-overwrite=true','-o',str(target),
         sys.executable,str(Path(__file__).with_name('benchmark.py')),'worker',
         '--profile-cuda','--gpu',args.gpu,*worker_args]
    subprocess.run(cmd,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu))
    subprocess.run([args.nsys,'export','--type=sqlite','--force-overwrite=true',
                    '-o',str(target)+'.sqlite',str(target)+'.nsys-rep'],check=True)
    subprocess.run([args.nsys,'stats','--report','cuda_gpu_kern_sum','--format','csv',
                    str(target)+'.sqlite'],check=True)

if __name__=='__main__':main()
