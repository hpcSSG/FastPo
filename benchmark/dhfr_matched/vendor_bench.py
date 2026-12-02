"""Force-only vendor capture from the exact shared binary snapshot."""
import argparse
import ctypes
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from .fixture import read_fixture


def main():
    import numpy as np
    import openmm as mm
    from openmm import unit
    p=argparse.ArgumentParser()
    p.add_argument('input');p.add_argument('--engine',choices=['openmm','cupo-pme','cupo-prolate'],required=True)
    p.add_argument('--calls',type=int,default=60);p.add_argument('--profile',action='store_true')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    particles,exceptions,reference,constants=read_fixture(a.input)
    cutoff,alpha,lx,ly,lz=constants
    system=mm.System();nb=mm.NonbondedForce()
    nb.setNonbondedMethod(nb.PME);nb.setCutoffDistance(cutoff);nb.setEwaldErrorTolerance(5e-4)
    nb.setUseDispersionCorrection(False);nb.setUseSwitchingFunction(False)
    nb.setExceptionsUsePeriodicBoundaryConditions(False)
    for row in particles:
        system.addParticle(1);nb.addParticle(*map(float,row[3:]))
    for row in exceptions:nb.addException(int(row['i']),int(row['j']),float(row['q']),float(row['s']),float(row['e']))
    system.setDefaultPeriodicBoxVectors(mm.Vec3(lx,0,0),mm.Vec3(0,ly,0),mm.Vec3(0,0,lz))
    if a.engine=='openmm': nb.setReciprocalSpaceForceGroup(1)
    else:
        import nv_openmm_plugin as nv
        nb=nv.NonbondedForce(nb,1.15,nv.NonbondedForce.PME) if a.engine=='cupo-pme' else nv.NonbondedForce(nb)
    system.addForce(nb)
    integ=mm.VerletIntegrator(.002)
    ctx=mm.Context(system,integ,mm.Platform.getPlatformByName('CUDA'),{'Precision':'mixed','DeviceIndex':'0'})
    ctx.setPositions(particles[:,:3].astype(float))
    def force():return ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    for _ in range(10):force()
    full=force()
    if a.engine=='openmm':
        direct=ctx.getState(getForces=True,groups=1).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        direct_error=float(np.linalg.norm(direct-reference)/np.linalg.norm(reference))
    else:direct_error=None
    profiler=None
    if a.profile:
        from nptbench.runtime import cuda_runtime_path
        profiler=ctypes.CDLL(str(cuda_runtime_path(sys.prefix)))
        if profiler.cudaProfilerStart()!=0:raise RuntimeError('Profiler start failed')
    times=[]
    for _ in range(a.calls):
        start=time.perf_counter();force();times.append((time.perf_counter()-start)*1000)
    if profiler and profiler.cudaProfilerStop()!=0:raise RuntimeError('Profiler stop failed')
    post=force()
    pre_post_error=float(np.linalg.norm(post-full)/np.linalg.norm(full))
    full=post
    output=Path(a.output)
    np.save(output.with_suffix('.forces.npy'),full)
    result={'engine':a.engine,'atoms':len(particles),'calls':a.calls,'warmup':10,
            'fixture_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),
            'api_wall_median_ms':statistics.median(times),'api_wall_samples_ms':times,
            'direct_reference_nrmse':direct_error,'full_force_norm':float(np.linalg.norm(full)),
            'saved_force_execution':'after timed calls and profiler stop; includes final graph execution mode',
            'pre_post_force_nrmse':pre_post_error,
            'finite':bool(np.isfinite(full).all()),'openmm':mm.__version__,
            'semantics':'fixed snapshot, full nonbonded getForces including D2H; GPU kernels measured separately with nsys'}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
