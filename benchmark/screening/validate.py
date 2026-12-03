"""GPU edge tests of screening only; their timings never enter performance tables."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from .prepare import HEADER,build_candidates
from .run import sha
from openmm_optimization.reservation import Reservation
from openmm_optimization.sweep import ensure_idle

def write(path,xyz,cutoff,box,arrays=None):
    if arrays is None:arrays,_=build_candidates(xyz,cutoff,box)
    pos,targets,offsets,neighbors,mo=arrays
    with path.open('wb') as f:
        f.write(HEADER.pack(b'SCRN0001',len(pos),len(targets),len(neighbors),cutoff,*box,int(mo[-1])))
        for a in arrays:a.tofile(f)

def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',required=True);p.add_argument('--output',required=True)
    p.add_argument('--driver',required=True);p.add_argument('--gpu',default='2');a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(20261203)
    xyz=rng.uniform(0,20,(160,3)).astype(np.float32)
    for i,delta in enumerate([np.nextafter(np.float32(1),np.float32(0)),np.float32(1),np.nextafter(np.float32(1),np.float32(2))]):
        xyz[i]=[0,2+i,2];xyz[64+i]=[delta,2+i,2]
    xyz[10]=[.05,.1,.1];xyz[100]=[19.95,.1,.1]
    cases=[('boundary',xyz,1.,[20.]*3,None),('small-pbc',xyz/8,1.,[2.5]*3,None),
           ('large-translation',xyz+2048,1.,[20.]*3,None),('small-scale',xyz*1.e-5,1.e-5,[20.e-5]*3,None),
           ('large-scale',xyz*1.e5,1.e5,[20.e5]*3,None)]
    for label,nneighbor,dx in [('empty-queue',32,3.),('full-queue',352,.1)]:
        pos=np.zeros((64+nneighbor,4),np.float32);pos[64:,0]=dx
        arrays=(pos,np.arange(64,dtype=np.int32).reshape(1,64),np.array([0,nneighbor],np.uint64),
                np.arange(64,64+nneighbor,dtype=np.int32),np.array([0,64*nneighbor//32],np.uint64))
        cases.append((label,pos[:,:3],1.,[20.]*3,arrays))
    records=[]
    with Reservation(a.gpu,a.driver):
        for label,coords,cutoff,box,arrays in cases:
            fixture=root/(label+'.bin');target=root/(label+'.json');write(fixture,coords,cutoff,box,arrays)
            env={k:v for k,v in os.environ.items() if k!='LD_PRELOAD'};env['CUDA_VISIBLE_DEVICES']=a.gpu
            ensure_idle(a.gpu,(os.getpid(),))
            subprocess.run([a.binary,str(fixture),str(target),'0','1'],env=env,check=True,stdout=subprocess.DEVNULL)
            ensure_idle(a.gpu,(os.getpid(),))
            d=json.loads(target.read_text());d['validation_only']=True;target.write_text(json.dumps(d,indent=2)+'\n')
            if len(d['records'])!=8 or any(r['false_negative_words'] for r in d['records']):raise ValueError('Incomplete edge validation')
            records.append({'case':label,'fixture_sha256':sha(fixture),'exact_mask_mismatches':0,'false_negative_words':0})
    result={'validation_only':True,'binary_sha256':sha(a.binary),'cases':records}
    (root/'validation-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
