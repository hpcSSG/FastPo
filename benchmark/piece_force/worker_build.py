"""Build isolated SASS-inferred native worker ablations; no vendor device body."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from .prepare import bind


VARIANTS={
    'default':{},
    'baseline':{'FASTPO_QUEUE_CURSOR':2},
    'stream1':{'FASTPO_QUEUE_CURSOR':3},
    'stream2':{'FASTPO_QUEUE_CURSOR':4},
    'stream2-dispatch':{'FASTPO_QUEUE_CURSOR':4,'FASTPO_SKIP_EMPTY_RESERVATIONS':1,'FASTPO_WARP_CLASS_DISPATCH':1},
    'pipeline':{'FASTPO_QUEUE_CURSOR':2,'FASTPO_SKIP_EMPTY_RESERVATIONS':1,'FASTPO_PIPELINED_RESERVATIONS':1},
    'stream1-pipeline':{'FASTPO_QUEUE_CURSOR':3,'FASTPO_SKIP_EMPTY_RESERVATIONS':1,'FASTPO_PIPELINED_RESERVATIONS':1},
    'stream2-pipeline':{'FASTPO_QUEUE_CURSOR':4,'FASTPO_SKIP_EMPTY_RESERVATIONS':1,'FASTPO_WARP_CLASS_DISPATCH':1,'FASTPO_PIPELINED_RESERVATIONS':1},
}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--cuda',default='/usr/local/cuda-12.8')
    p.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    p.add_argument('--queue-limit',type=int,default=2048);a=p.parse_args()
    if not 0<a.queue_limit<=2048: raise ValueError('Queue capacity out of range')
    root=Path(a.output).resolve()
    if root.exists() and any(root.iterdir()): raise ValueError('Use a new empty build directory')
    root.mkdir(parents=True,exist_ok=True);here=Path(__file__).resolve().parent
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    records=[]
    for name in a.variants:
        defines=dict(VARIANTS[name])
        if a.queue_limit!=2048: defines['FASTPO_QUEUE_LIMIT']=a.queue_limit
        raw=root/(name+'-raw.ptx');out=root/(name+'.ptx')
        command=[str(Path(a.cuda)/'bin/nvcc'),'-O3','-std=c++17','--ptx','-arch=compute_90',
                 '--ftz=true','--fmad=false','--maxrregcount=64',
                 *['-D'+k+'='+str(v) for k,v in defines.items()],str(here/'kernel.cu'),'-o',str(raw)]
        with (root/(name+'-build.log')).open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        out.write_bytes(bind(raw.read_text()).encode())
        records.append({'variant':name,'defines':defines,'command':command,'ptx':str(out),'ptx_sha256':sha(out)})
    hook=root/'piece.so'
    subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC','-I'+str(Path(a.cuda)/'include'),
                    str(here/'intercept.cpp'),'-o',str(hook),'-ldl'],check=True)
    sources=[here/x for x in ('kernel.cu','worker_stream.cuh','staging.cuh','pair_math.cuh','intercept.cpp','prepare.py','worker_build.py')]
    sources+=[here.parent/'cupo_repro/screen.cuh',here.parent/'cupo_counts/intercept.cpp']
    sources+=sorted((here.parents[1]/'src/piece_force').glob('*.*'))
    metadata={'variants':records,'hook':str(hook),'hook_sha256':sha(hook),
              'sources':{str(p.relative_to(here.parents[1])):sha(p) for p in sources},
              'nvcc':subprocess.check_output([str(Path(a.cuda)/'bin/nvcc'),'--version'],text=True),
              'vendor_device_instructions_included':False}
    (root/'build.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__=='__main__': main()
