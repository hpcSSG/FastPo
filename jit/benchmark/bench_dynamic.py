"""Compare moving-mode FP32 and checked fixed-point on the same snapshots."""
import argparse
import json
from pathlib import Path
import numpy as np
from jit import HalfPlan
from bench_half import inputs

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--frames',type=Path)
    g.add_argument('--data',type=Path)
    args=p.parse_args()
    for tag in ['dhfr','1aki','bace','apoa1','ice']:
        model,x,L,old=inputs(tag,args)
        results={}
        for guard in (False,True):
            plan=HalfPlan(model,x,L,moving=True,guarded=guard,retune=True)
            f=plan.run().get()
            if old is None:
                old=f
            err=float(np.linalg.norm(f-old)/np.linalg.norm(old))
            if not err<1.e-4:
                raise RuntimeError(f"force check failed for {tag}")
            results[str(guard)]=dict(plan.report,**plan.measure(),error=err)
        print(json.dumps(dict(tag=tag,data=results)),flush=True)
