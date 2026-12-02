"""Complete Ewald direct force: common resident input -> host float64 (N,3)."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from .fixture import read_fixture


class NativeDirect:
    def __init__(self,particles,exceptions,constants):
        import numpy as np
        import openmm as mm
        cutoff,alpha,lx,ly,lz=constants
        self.system=mm.System();nb=mm.NonbondedForce()
        nb.setNonbondedMethod(nb.PME);nb.setCutoffDistance(cutoff);nb.setEwaldErrorTolerance(5e-4)
        nb.setUseDispersionCorrection(False);nb.setUseSwitchingFunction(False)
        nb.setExceptionsUsePeriodicBoundaryConditions(False)
        nb.setForceGroup(0);nb.setReciprocalSpaceForceGroup(1)
        for row in particles:
            self.system.addParticle(1);nb.addParticle(*map(float,row[3:]))
        for row in exceptions:
            nb.addException(int(row['i']),int(row['j']),float(row['q']),float(row['s']),float(row['e']))
        self.system.setDefaultPeriodicBoxVectors(mm.Vec3(lx,0,0),mm.Vec3(0,ly,0),mm.Vec3(0,0,lz))
        self.system.addForce(nb)
        self.integrator=mm.VerletIntegrator(.002)
        self.context=mm.Context(self.system,self.integrator,mm.Platform.getPlatformByName('CUDA'),
                                {'Precision':'mixed','DeviceIndex':'0'})
        self.context.setPositions(particles[:,:3].astype(np.float64))
        self.metadata={'backend':'OpenMM native PME direct force group0; reciprocal group1 excluded',
                       'openmm':mm.__version__}

    def force(self):
        from openmm import unit
        return self.context.getState(getForces=True,groups=1).getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole/unit.nanometer)


def force_metrics(force,reference):
    import numpy as np
    if force.shape!=reference.shape or force.dtype!=np.float64 or not np.isfinite(force).all():
        raise ValueError('Expected finite float64 (N,3) force output')
    error=force-reference
    return {'nrmse':float(np.linalg.norm(error)/np.linalg.norm(reference)),
            'max_abs':float(np.max(np.abs(error))),
            'max_scaled':float(np.max(np.abs(error)/np.maximum(1,np.abs(reference))))}


def main():
    import numpy as np
    p=argparse.ArgumentParser()
    p.add_argument('input');p.add_argument('--engine',choices=['openmm','cupo'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--warmup',type=int,default=60)
    p.add_argument('--calls',type=int,default=60);p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    particles,exceptions,reference,constants=read_fixture(args.input)
    if args.engine=='openmm':backend=NativeDirect(particles,exceptions,constants)
    else:
        from .cupo_direct import CupoDirect
        backend=CupoDirect(particles,exceptions,constants)
    for _ in range(args.warmup):backend.force()
    before=backend.force();accuracy=force_metrics(before,reference)
    if accuracy['nrmse']>1e-4:raise RuntimeError('Direct force validation failed: '+str(accuracy))
    profiler=None
    if args.profile:
        from nptbench.runtime import cuda_runtime_path
        profiler=ctypes.CDLL(str(cuda_runtime_path(sys.prefix)))
        if profiler.cudaProfilerStart()!=0:raise RuntimeError('Profiler start failed')
    samples=[]
    for _ in range(args.calls):
        start=time.perf_counter();force=backend.force();samples.append((time.perf_counter()-start)*1000)
    if profiler and profiler.cudaProfilerStop()!=0:raise RuntimeError('Profiler stop failed')
    after=backend.force();post=force_metrics(after,reference)
    if post['nrmse']>1e-4:raise RuntimeError('Post-timing force validation failed')
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    np.save(output.with_suffix('.forces.npy'),after)
    result={'engine':args.engine,'atoms':len(particles),'exceptions':len(exceptions),
            'fixture_sha256':hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
            'input_particles_shape':list(particles.shape),'output_shape':list(after.shape),
            'output_dtype':str(after.dtype),'output_units':'kJ/mol/nm','warmup':args.warmup,
            'calls':args.calls,'profiled':args.profile,'samples_ms':samples,
            'median_ms':statistics.median(samples),'p95_ms':float(np.quantile(samples,.95,method='higher')),
            'reference_accuracy':accuracy,'post_accuracy':post,
            'pre_post_nrmse':float(np.linalg.norm(after-before)/np.linalg.norm(before)),
            'semantics':('PROFILED diagnostic wall time; do not use for performance comparisons. ' if args.profile else 'Unprofiled API wall time. ')+
                'Includes required neighbor maintenance, complete Ewald direct force, exceptions, output download and host float64 Nx3 conversion; fixed resident snapshot, setup and reciprocal mesh excluded',
            'backend_metadata':getattr(backend,'metadata',{})}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
