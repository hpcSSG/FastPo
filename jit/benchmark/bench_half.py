"""v0.2 isolated GPU kernel and pipeline timings on identical v0.1 snapshots."""
import argparse
import json
from pathlib import Path
import numpy as np
import cupy as cp
from jit import Water,HalfPlan
from bench import lattice,snapshot


def inputs(tag,args):
    if args.frames:
        with np.load(args.frames/(tag+'.npz')) as d:
            model=Water('TIP4P/Ice' if tag=='ice' else 'TIP3P',tuple(map(float,d['q'])),
                        float(d['sig']),float(d['eps']),float(d['rc']),float(d['alpha']))
            return model,d['x'],d['L'],d['force']
    if tag=='ice':
        return (*lattice('TIP4P/Ice',23),None)
    return (*snapshot(args.data/tag/'input.pdb.gz'),None)


def main():
    p=argparse.ArgumentParser()
    paths=p.add_mutually_exclusive_group(required=True)
    paths.add_argument('--frames',type=Path)
    paths.add_argument('--data',type=Path)
    p.add_argument('--retune',action='store_true')
    p.add_argument('--moving',action='store_true')
    args=p.parse_args()
    for tag in ['ice','1aki','dhfr','bace','apoa1']:
        model,x,L,old=inputs(tag,args)
        plan=HalfPlan(model,x,L,retune=args.retune,moving=args.moving)
        f=plan.run().get()
        error=None
        if old is not None:
            error=float(np.linalg.norm(f-old)/np.linalg.norm(old))
            if not np.isfinite(error) or error>1e-4:
                raise ValueError(f"{tag} disagrees with v0.1")
        print(json.dumps(dict(tag=tag,**plan.report,**plan.measure(),vs_old=error),
                         allow_nan=False),flush=True)


if __name__=='__main__':
    main()
