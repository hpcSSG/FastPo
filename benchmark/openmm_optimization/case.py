"""Measure and validate unchanged complete direct-force input/output contracts."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from dhfr_matched.fixture import read_fixture
from dhfr_matched.strict_bench import NativeDirect,force_metrics


def main():
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',required=True)
    p.add_argument('--engine',choices=['openmm','cupo'],default='openmm')
    p.add_argument('--warmup',type=int,default=60);p.add_argument('--calls',type=int,default=60)
    p.add_argument('--profile',action='store_true');p.add_argument('--expected-plugin')
    p.add_argument('--validation-only',action='store_true')
    p.add_argument('--rebuild-reference');p.add_argument('--emit-rebuild-reference',action='store_true')
    a=p.parse_args();particles,exceptions,reference,constants=read_fixture(a.input)
    if a.validation_only:
        if a.profile:raise ValueError('Validation-only runs cannot profile performance')
        a.calls=0
    if a.engine=='openmm':backend=NativeDirect(particles,exceptions,constants)
    else:
        from dhfr_matched.cupo_direct import CupoDirect
        backend=CupoDirect(particles,exceptions,constants)
    libraries=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                      if 'libOpenMM' in line or 'libcuda.so' in line or 'libnvrtc.so' in line})
    if a.expected_plugin and str(Path(a.expected_plugin).resolve()) not in libraries:
        raise RuntimeError('Expected isolated CUDA plugin not loaded: '+str(libraries))
    def energy():
        if a.engine!='openmm':return None
        from openmm import unit
        return float(backend.context.getState(getEnergy=True,groups=1).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    initial_energy=energy()
    for _ in range(a.warmup):backend.force()
    initial=backend.force();accuracy=force_metrics(initial,reference)
    if accuracy['nrmse']>1e-4:raise RuntimeError('Pre-timing reference force mismatch')
    profiler=None
    if a.profile:
        from nptbench.runtime import cuda_runtime_path
        profiler=ctypes.CDLL(str(cuda_runtime_path(sys.prefix)))
        if profiler.cudaProfilerStart()!=0:raise RuntimeError('Profiler start failed')
    samples=[]
    for _ in range(a.calls):
        start=time.perf_counter();value=backend.force();samples.append((time.perf_counter()-start)*1000)
    if profiler and profiler.cudaProfilerStop()!=0:raise RuntimeError('Profiler stop failed')
    final=backend.force();post=force_metrics(final,reference)
    if post['nrmse']>1e-4:raise RuntimeError('Post-timing reference force mismatch')
    fused=None
    def fused_check(expected_force,expected_energy):
        from openmm import unit
        state=backend.context.getState(getForces=True,getEnergy=True,groups=1)
        value=state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        potential=float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        result={'force_error':force_metrics(value,expected_force),'energy_kjmol':potential,
                'energy_relative_error':abs(potential-expected_energy)/max(1,abs(expected_energy))}
        if result['force_error']['nrmse']>1e-4 or result['energy_relative_error']>1e-5:
            raise RuntimeError('Combined force/energy request failed')
        return result
    if a.engine=='openmm':fused=fused_check(reference,initial_energy)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    np.save(out.with_suffix('.forces.npy'),final)
    checks=[]
    if (a.emit_rebuild_reference or a.rebuild_reference) and a.engine=='openmm':
        rng=np.random.default_rng(20261203)
        shots={'translated':np.asarray(particles[:,:3]+[.2,-.15,.17],dtype=np.float32),
               'jittered':np.asarray(particles[:,:3]+rng.normal(0,1e-4,(len(particles),3)),dtype=np.float32),
               'restored':particles[:,:3].copy()}
        goldmeta=json.loads(Path(a.rebuild_reference).read_text()) if a.rebuild_reference else None
        if goldmeta and goldmeta['fixture_sha256']!=hashlib.sha256(Path(a.input).read_bytes()).hexdigest():
            raise ValueError('Rebuild reference fixture mismatch')
        for name,xyz in shots.items():
            backend.context.setPositions(xyz.astype(np.float64));value=backend.force();potential=energy()
            np.save(out.with_suffix('.'+name+'.npy'),value)
            item={'snapshot':name,'positions_sha256':hashlib.sha256(xyz.tobytes()).hexdigest(),'energy_kjmol':potential}
            item['combined_request']=fused_check(value,potential)
            if goldmeta:
                prefix=Path(a.rebuild_reference)
                target=np.load(prefix.with_suffix('.'+name+'.npy'))
                gold=next(x for x in goldmeta['rebuild_checks'] if x['snapshot']==name)
                if gold['positions_sha256']!=item['positions_sha256']:raise ValueError('Snapshot mismatch')
                item['force_error']=force_metrics(value,target)
                item['energy_relative_error']=abs(potential-gold['energy_kjmol'])/max(1,abs(gold['energy_kjmol']))
                if item['force_error']['nrmse']>1e-4 or item['energy_relative_error']>1e-5:
                    raise RuntimeError('Changed snapshot validation failed')
            checks.append(item)
    result={'engine':a.engine,'atoms':len(particles),'exceptions':len(exceptions),
            'gpu_identity':subprocess.check_output(['nvidia-smi','--id='+os.environ.get('CUDA_VISIBLE_DEVICES','0'),
                '--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip(),
            'fixture_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),
            'output_shape':list(final.shape),'output_dtype':str(final.dtype),'output_units':'kJ/mol/nm',
            'profiled':a.profile,'warmup':a.warmup,'calls':a.calls,'samples_ms':samples,
            'median_ms':statistics.median(samples) if samples else None,
            'p95_ms':float(np.quantile(samples,.95,method='higher')) if samples else None,
            'validation_only':a.validation_only,
            'reference_accuracy':accuracy,'post_accuracy':post,'direct_energy_kjmol':initial_energy,
            'combined_request':fused,
            'rebuild_checks':checks,'libraries':libraries,'backend_metadata':getattr(backend,'metadata',{}),
            'settings':{k:v for k,v in os.environ.items() if k.startswith('FASTPO_')},
            'timing_semantics':'correctness only; no timing samples' if a.validation_only else 'complete direct resident-input to host float64 Nx3 API wall time; profiled runs diagnostic only',
            'library_sha256':{x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in libraries if Path(x).is_file() and 'libOpenMM' in x}}
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(out),'median_ms':result['median_ms'],'accuracy':post}),flush=True)


if __name__=='__main__':main()
