"""Optional CUPTI validation of steady GPU work. See jit/README.md."""
import argparse
import csv
import ctypes
import json
import statistics
from pathlib import Path
import cupy as cp
from bench_half import inputs
from jit import HalfPlan

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--frames',type=Path)
    g.add_argument('--data',type=Path)
    p.add_argument('--trace',required=True)
    args=p.parse_args()
    plans={}
    for tag in ['ice','1aki','dhfr','bace','apoa1']:
        model,x,L,_=inputs(tag,args)
        for moving in [False,True]:
            plan=HalfPlan(model,x,L,moving=moving)
            plans[tag,moving]=plan
    trace=ctypes.CDLL(args.trace)
    trace.stamp.restype=ctypes.c_uint64
    trace.InitializeInjection()
    windows={}
    for key,plan in plans.items():
        s=plan._schedule
        for _ in range(10):
            s.launch(plan._x)
        cp.cuda.runtime.deviceSynchronize()
        start=trace.stamp()
        for _ in range(200):
            s.launch(plan._x)
        cp.cuda.runtime.deviceSynchronize()
        windows[key]=start,trace.stamp()
        s.check()
    trace.flushTrace()
    with open('events.csv') as f:
        events=list(csv.DictReader(f))
    for (tag,moving),(start,end) in windows.items():
        window=[r for r in events if start<=int(r['start_ns'])<int(r['end_ns'])<=end]
        def times(name):
            return [(int(r['end_ns'])-int(r['start_ns']))/1000 for r in window
                    if name is None or r['name']==name]
        result=dict(tag=tag,moving=moving,config=plans[tag,moving].report['selected'])
        for name in ('reset_cells','bin_water','water_force'):
            vals=times(name)
            if len(vals)!=200:
                raise RuntimeError((name,len(vals)))
            result[name]=statistics.mean(vals)
        result['sum_device_us']=sum(times(None))/200
        print(json.dumps(result),flush=True)
