"""One GPU, native and FastPo NPT runs with matched OpenMM force checks."""
import argparse
import gzip
import json
from pathlib import Path
import statistics
import time
import numpy as np
import openmm as mm
from openmm import app,unit
from jit.openmm_adapter import install


def run(args):
    if args.tuning:
        with args.tuning.open() as stream:
            match, = [r for r in map(json.loads,stream) if r['tag']==args.case]
        args.config=match['data']['True']['selected']
    with gzip.open(args.data/args.case/'input.pdb.gz','rt') as f:
        pdb=app.PDBFile(f)
    base=app.ForceField('amber14-all.xml','amber14/tip3p.xml').createSystem(
        pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=.9*unit.nanometer,
        ewaldErrorTolerance=.0005,constraints=app.HBonds,rigidWater=True,hydrogenMass=1.5*unit.amu)
    for f in base.getForces():
        f.setForceGroup(0 if isinstance(f,mm.NonbondedForce) else 1)
    baro=mm.MonteCarloBarostat(1*unit.bar,300*unit.kelvin,25)
    baro.setRandomNumberSeed(2026)
    base.addForce(baro)
    xml=mm.XmlSerializer.serialize(base)
    def context(system):
        integ=mm.LangevinMiddleIntegrator(300*unit.kelvin,1/unit.picosecond,2*unit.femtosecond)
        integ.setRandomNumberSeed(2026)
        integ.setConstraintTolerance(1e-5)
        ctx=mm.Context(system,integ,mm.Platform.getPlatformByName('CUDA'),
                       {'Precision':'mixed','DeviceIndex':'0'})
        ctx.setPositions(pdb.positions)
        ctx.applyConstraints(1e-5)
        ctx.setVelocitiesToTemperature(300*unit.kelvin,2026)
        return ctx,integ
    def probe(ctx):
        state=ctx.getState(getForces=True,getEnergy=True,groups={0})
        return state.getForces(asNumpy=True)._value,state.getPotentialEnergy()._value
    def compare(ref,got):
        rf,re=ref
        f,e=got
        err=float(np.linalg.norm(f-rf)/np.linalg.norm(rf))
        result=dict(relative_force=err,energy=e,reference_energy=re,delta_kj_mol=e-re,
                    max_abs=float(abs(f-rf).max()))
        print('check',result,flush=True)
        if not (err<1e-4 and abs(e-re)<max(.1,1e-5*abs(re))):
            raise RuntimeError('nonbonded validation failed')
        return result
    def time_steps(ctx,integ):
        def sync():
            e=ctx.getState(getEnergy=True).getPotentialEnergy()._value
            if not np.isfinite(e):
                raise RuntimeError('nonfinite energy')
            return e
        integ.step(args.warm)
        sync()
        samples=[]
        for _ in range(args.rounds):
            t=time.perf_counter_ns()
            integ.step(args.steps)
            e=sync()
            samples.append((time.perf_counter_ns()-t)/1.e6/args.steps)
        print('timing',samples,flush=True)
        return dict(samples_ms=samples,median_ms=statistics.median(samples),energy=e)
    native,ni=context(base)
    ref=probe(native)
    def clash(ctx):
        from jit import openmm_waters
        _,groups=openmm_waters(pdb.topology,base)
        pos=ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        changed=pos.copy()
        changed[groups[1]]=pos[groups[0]]+np.array([.16,0.,0.])
        ctx.setPositions(changed)
        value=probe(ctx)
        ctx.setPositions(pos)
        return value
    if args.replay_test:
        clash_ref=clash(native)
    native_times=time_steps(native,ni)
    del native,ni
    system=mm.XmlSerializer.deserialize(xml)
    stats=install(system,pdb.topology,args.library,tuple(args.config))
    fast,fi=context(system)
    first=compare(ref,probe(fast))
    replay=None
    if args.replay_test:
        original=stats()['replays']
        replay=compare(clash_ref,clash(fast))
        assert stats()['replays']==original+1
        compare(ref,probe(fast))
    before=stats()
    fast_times=time_steps(fast,fi)
    after=stats()
    assert after['force_calls']-before['force_calls']>=args.warm+args.steps*args.rounds
    final=probe(fast)
    state=fast.getState(getPositions=True)
    coords,box=state.getPositions(),state.getPeriodicBoxVectors()
    if args.trace:
        import ctypes as C
        import csv
        trace=C.CDLL(str(args.trace.resolve()))
        trace.stamp.restype=C.c_uint64
        trace.InitializeInjection()
        begin=trace.stamp()
        fi.step(100)
        probe(fast)
        finish=trace.stamp()
        trace.flushTrace()
        profile={}
        with open('events.csv') as stream:
            for row in csv.DictReader(stream):
                a,b=int(row['start_ns']),int(row['end_ns'])
                if row['kind']=='kernel' and begin<=a<b<=finish:
                    name=row['name']
                    v=profile.setdefault(name,[0,0])
                    v[0]+=1
                    v[1]+=(b-a)/100000
        args.output.with_suffix('.profile.json').write_text(json.dumps(profile,indent=2))
    del fast,fi
    native,ni=context(base)
    native.setPeriodicBoxVectors(*box)
    native.setPositions(coords)
    last=compare(probe(native),final)
    result=dict(case=args.case,config=args.config,warm=args.warm,steps=args.steps,
                rounds=args.rounds,native=native_times,fastpo=fast_times,stats=after,
                first=first,last=last,forced_replay=replay,ratio=native_times['median_ms']/fast_times['median_ms'])
    print(json.dumps(result),flush=True)
    if args.output:
        args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('case')
    p.add_argument('--data',type=Path,default=Path('benchmark/data-prepared'))
    p.add_argument('--library',default='fastpo.so')
    p.add_argument('--config',nargs=3,type=int,default=[160,768,512])
    p.add_argument('--tuning',type=Path,help='schedule results from bench_dynamic.py')
    p.add_argument('--warm',type=int,default=200)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--output',type=Path)
    p.add_argument('--replay-test',action='store_true')
    p.add_argument('--trace',type=Path)
    args=p.parse_args()
    if args.trace and not args.output:
        p.error("--trace requires --output")
    run(args)
