'''Compare Ewald approximations at fixed geometry and layout per frame.'''
import argparse
import csv
import ctypes
import json
from pathlib import Path
from statistics import mean
import cupy as cp
import numpy as np
from bench_half import inputs
from jit.half import Schedule

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',required=True)
    parser.add_argument('--frames',type=Path,required=True)
    args=parser.parse_args()
    # Geometry and thread counts from the v0.6 H100 tuning run.
    configs=dict(dhfr=(160,768,384),bace=(96,512,256),
                 apoa1=(96,512,256))
    configs["1aki"]=(96,512,384)
    plans=[]
    for tag in ('1aki','dhfr','bace','apoa1'):
        m,x,L,ref=inputs(tag,args)
        L=L.astype("f")
        x=cp.asarray(x%L,dtype="f")
        layout="combined" if tag=="bace" else "queue_split"
        for ewald in ("legacy","rational"):
            s=Schedule(m,x,L,configs[tag],guarded=True,balanced=True,accumulation="compact",shared_layout=layout,ewald=ewald)
            s.launch(x)
            s.check()
            err=float(np.linalg.norm(s.output.get()-ref)/np.linalg.norm(ref))
            if not err<1e-4:
                raise RuntimeError((tag,layout,err))
            plans.append((s,x,dict(tag=tag,ewald=ewald,layout=layout,shared=s.shared,config=s.config,error=err,
                                  registers=s.force.num_regs,local_bytes=s.force.local_size_bytes)))
    trace=ctypes.CDLL(args.trace)
    trace.stamp.restype=ctypes.c_uint64
    trace.InitializeInjection()
    windows=[]
    for s,x,result in plans:
        for _ in range(20):
            s.launch(x)
        cp.cuda.runtime.deviceSynchronize()
        s.check()
        start=trace.stamp()
        for _ in range(200):
            s.launch(x)
        cp.cuda.runtime.deviceSynchronize()
        windows.append((start,trace.stamp(),result))
        s.check()
    trace.flushTrace()
    with open('events.csv') as f:
        events=list(csv.DictReader(f))
    results=[]
    for a,b,r in windows:
        rows=[e for e in events if a<=int(e['start_ns'])<int(e['end_ns'])<=b]
        def times(name):
            return [(int(e['end_ns'])-int(e['start_ns']))/1000 for e in rows
                    if name is None or e['name']==name]
        for name in ('reset_cells','bin_water','water_force'):
            vals=times(name)
            if len(vals)!=200:
                raise RuntimeError((name,len(vals)))
            r[name]=mean(vals) if vals else 0
        r['device_sum_us']=sum(times(None))/200
        results.append(r)
        print({k:v for k,v in r.items() if k!='report'},flush=True)
    Path('ewald.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
