'''Compare original and balanced sparse workers with identical precision on identical frames.'''
import argparse
import csv
import ctypes
import json
from pathlib import Path
from statistics import mean
import cupy as cp
import numpy as np
from bench_half import inputs
from jit import HalfPlan

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',required=True)
    parser.add_argument('--frames',type=Path,required=True)
    args=parser.parse_args()
    plans=[]
    for tag in ('1aki','dhfr','bace','apoa1'):
        m,x,L,ref=inputs(tag,args)
        for balanced in (False,True):
            p=HalfPlan(m,x,L,moving=True,global64=False,balanced=balanced,accumulation="legacy",retune=True)
            f=p.run().get()
            err=float(np.linalg.norm(f-ref)/np.linalg.norm(ref))
            if not err<1e-4 or p.report['replays'] or not p.guarded or p.report['balanced']!=balanced:
                raise RuntimeError((tag,p.report,err))
            print(tag,balanced,err,p.report['selected'],flush=True)
            plans.append((p,dict(tag=tag,global64=False,balanced=balanced,error=err,report=p.report)))
    trace=ctypes.CDLL(args.trace)
    trace.stamp.restype=ctypes.c_uint64
    trace.InitializeInjection()
    windows=[]
    for p,result in plans:
        s=p._schedule
        for _ in range(20):
            s.launch(p._x)
        cp.cuda.runtime.deviceSynchronize()
        s.check()
        start=trace.stamp()
        for _ in range(200):
            s.launch(p._x)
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
        for name in ('reset_cells','bin_water','water_force','decode64'):
            vals=times(name)
            if len(vals)!=(0 if name=='decode64' and not r['global64'] else 200):
                raise RuntimeError((name,len(vals)))
            r[name]=mean(vals) if vals else 0
        r['device_sum_us']=sum(times(None))/200
        results.append(r)
        print({k:v for k,v in r.items() if k!='report'},flush=True)
    Path('balanced.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
