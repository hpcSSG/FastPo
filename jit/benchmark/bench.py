"""Run from FastPo root with PYTHONPATH=.."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from jit import Water, Plan
from jit.model import MODELS


def lattice(name, side=10):
    oh,hh,*_ = MODELS[name]
    a = np.sqrt(oh**2-(hh/2)**2)
    sites = [[0,0,0],[a,hh/2,0],[a,-hh/2,0]]
    if name == 'TIP4P/Ice':
        sites.append([.01577,0,0])
    L = np.full(3,side*.314)
    centers = np.indices((side,)*3).reshape(3,-1).T*.314
    rng = np.random.default_rng(12)
    centers += rng.uniform(-.012,.012,centers.shape)
    return Water.preset(name),(centers[:,None,:]+sites)%L,L


def snapshot(path):
    from openmm import app,unit
    from jit import openmm_waters
    with gzip.open(path,'rt') as f:
        pdb = app.PDBFile(f)
    system = app.ForceField('amber14-all.xml','amber14/tip3p.xml').createSystem(
        pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=.9*unit.nanometer,
        ewaldErrorTolerance=5e-4,constraints=app.HBonds,rigidWater=True)
    model,groups = openmm_waters(pdb.topology,system)
    box = np.array(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    if np.any(box != np.diag(np.diag(box))):
        raise ValueError("tilted cell not supported")
    return model,np.array(pdb.positions.value_in_unit(unit.nanometer))[groups],np.diag(box)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path)
    p.add_argument('--retune',action='store_true')
    p.add_argument('--samples',type=int,default=64)
    args = p.parse_args()
    for name in list(MODELS)+(['1aki','dhfr','bace','apoa1'] if args.data else []):
        inputs = lattice(name) if name in MODELS else snapshot(args.data/name/'input.pdb.gz')
        plan = Plan(*inputs,retune=args.retune,samples=args.samples)
        report = dict(plan.report,scenario=name,us=float(np.median([plan.measure() for _ in range(5)])))
        print(json.dumps(report,allow_nan=False),flush=True)
