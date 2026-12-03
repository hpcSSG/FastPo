"""Use the existing native-kernel capture contract for each worker ablation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--data-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--driver',required=True);p.add_argument('--cudart',required=True)
    p.add_argument('--gpu',default='7');p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--variants',nargs='+');p.add_argument('--scales',type=int,nargs='+',default=[45,90])
    p.add_argument('--nsys',default='/usr/local/cuda-12.8/bin/nsys');a=p.parse_args()
    metadata=json.loads((Path(a.build)/'build.json').read_text());root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUPO_COUNT_CUDART=a.cudart)
    for variant in metadata['variants']:
        name=variant['variant']
        if a.variants and name not in a.variants: continue
        command=[sys.executable,'-m','piece_force.run_profiles','--root',str(root/name),
                 '--data-root',a.data_root,'--hook',metadata['hook'],'--ptx',variant['ptx'],
                 '--driver',a.driver,'--gpu',a.gpu,'--nsys',a.nsys,'--rounds',str(a.rounds),
                 '--calls','30','--timeout','300','--scales',*[str(s) for s in a.scales]]
        with (root/(name+'.log')).open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Completed native worker campaign '+name,flush=True)


if __name__=='__main__': main()
