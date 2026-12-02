"""Isolated NPT execution, synchronized timing and energy checks."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from .backends import create_context
from .runtime import cuda_runtime_path
from .scenarios import read_input
from .systems import replicate_system
from .validation import validate_periodic_energy

def worker(args):
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    pdb,digest = read_input(args.data,args.scenario)
    metadata_path=Path(args.data)/args.scenario/'provenance.json'
    metadata=json.loads(metadata_path.read_text())
    metadata_digest=hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if args.mode!='integrator' and 'reference_energy_kj_mol' not in metadata:
        raise RuntimeError('Reference energy missing; prepare shared inputs with equilibrate.py')
    ff = app.ForceField('amber14-all.xml','amber14/tip3p.xml')
    base = ff.createSystem(pdb.topology,nonbondedMethod=app.PME,
        nonbondedCutoff=0.9*unit.nanometer,ewaldErrorTolerance=5e-4,
        constraints=app.HBonds,rigidWater=True,hydrogenMass=1.5*unit.amu)
    system,positions,shape=replicate_system(base,pdb.positions,args.cells)
    context,integ = create_context(system,args)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300*unit.kelvin,2026)
    context.applyConstraints(1e-5)
    maximum_energy_deviation=0.0
    def sync():
        nonlocal maximum_energy_deviation
        state = context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not math.isfinite(energy):
            raise RuntimeError('Nonfinite potential energy')
        if args.mode!='integrator':
            maximum_energy_deviation=max(maximum_energy_deviation,validate_periodic_energy(
                energy,args.cells,metadata['reference_energy_kj_mol'],args.energy_tolerance))
        return energy
    initial_energy = sync()
    deviation=None
    if args.mode!='integrator':
        if 'reference_energy_kj_mol' not in metadata:
            raise RuntimeError('Reference energy missing; prepare shared inputs with equilibrate.py')
        deviation=validate_periodic_energy(initial_energy,args.cells,
                    metadata['reference_energy_kj_mol'],args.energy_tolerance)
    if args.minimize:
        mm.LocalEnergyMinimizer.minimize(context,10,200)
    integ.step(args.warmup)
    sync()
    profiler=None
    if args.profile_cuda:
        import ctypes
        profiler=ctypes.CDLL(str(cuda_runtime_path(sys.prefix)))
        if profiler.cudaProfilerStart()!=0:
            raise RuntimeError('cudaProfilerStart failed')
    def timed(action):
        values=[]
        for _ in range(args.repeats):
            sync()
            start=time.perf_counter()
            action()
            sync()
            values.append((time.perf_counter()-start)*1000/args.steps)
        return {'median_ms':statistics.median(values),'samples_ms':values}
    result={'status':'ok','scenario':args.scenario,'backend':args.backend,
        'mode':args.mode,'cells':args.cells,'shape':shape,'atoms':system.getNumParticles(),
        'input_sha256':digest,'openmm':mm.__version__,'initial_energy_kj_mol':initial_energy,
        'steps':args.steps,'warmup':args.warmup,'repeats':args.repeats,'timestep_fs':args.timestep_fs,
        'com_frequency':args.com_frequency,'minimize':args.minimize,'experiment_fingerprint':args.experiment_fingerprint,
        'gpu_identity':args.gpu_identity,
        'initial_energy_relative_deviation':deviation,'energy_tolerance':args.energy_tolerance,
        'provenance_sha256':metadata_digest,
        'timing_semantics':'synchronized wall time; components are independent diagnostics, not additive trace',
        'step':timed(lambda:integ.step(args.steps))}
    if profiler is not None:
        if profiler.cudaProfilerStop()!=0:
            raise RuntimeError('cudaProfilerStop failed')
    if args.mode == 'forces':
        for name,group in [('nonbonded',0),('bonded',1)]:
            def action(group=group):
                for _ in range(args.steps):
                    context.getState(getForces=True,groups=1<<group)
            result[name]=timed(action)
    result['maximum_energy_relative_deviation']=maximum_energy_deviation
    print(json.dumps(result),flush=True)
