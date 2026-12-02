"""Export one quantized DHFR snapshot and native direct-space force oracle."""
import argparse
import hashlib
import json
from pathlib import Path
from .fixture import write_fixture


def main():
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    from nptbench.scenarios import read_input
    from nptbench.systems import replicate_system
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--cells',type=int,required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    pdb,digest=read_input(args.data,'dhfr')
    base=app.ForceField('amber14-all.xml','amber14/tip3p.xml').createSystem(
        pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=.9*unit.nanometer,
        ewaldErrorTolerance=5e-4,constraints=app.HBonds,rigidWater=True,hydrogenMass=1.5*unit.amu)
    source,positions,shape=replicate_system(base,pdb.positions,args.cells)
    nb=next(f for f in source.getForces() if isinstance(f,mm.NonbondedForce))
    def md(v): return v.value_in_unit_system(unit.md_unit_system) if unit.is_quantity(v) else v
    xyz=np.asarray(positions.value_in_unit(unit.nanometer),dtype=np.float32)
    params=np.array([[md(v) for v in nb.getParticleParameters(i)] for i in range(nb.getNumParticles())],dtype=np.float32)
    exceptions=[]
    for i in range(nb.getNumExceptions()):
        a,b,q,s,e=nb.getExceptionParameters(i)
        vals=np.asarray([md(q),md(s),md(e)],dtype=np.float32)
        nb.setExceptionParameters(i,a,b,*map(float,vals))
        exceptions.append([a,b,*map(float,vals)])
    for i,row in enumerate(params): nb.setParticleParameters(i,*map(float,row))
    nb.setUseDispersionCorrection(False);nb.setUseSwitchingFunction(False)
    nb.setCutoffDistance(float(np.float32(.9)))
    nb.setExceptionsUsePeriodicBoundaryConditions(False)
    nb.setForceGroup(0);nb.setReciprocalSpaceForceGroup(1)
    system=mm.System()
    for _ in xyz: system.addParticle(1)
    box=np.array([v.value_in_unit(unit.nanometer) for v in source.getDefaultPeriodicBoxVectors()],dtype=np.float32)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*map(float,row)) for row in box))
    system.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(nb)))
    integ=mm.VerletIntegrator(.002)
    ctx=mm.Context(system,integ,mm.Platform.getPlatformByName('CUDA'),{'Precision':'mixed','DeviceIndex':'0'})
    ctx.setPositions(xyz)
    alpha,*mesh=system.getForce(0).getPMEParametersInContext(ctx)
    alpha=float(md(alpha))
    forces=ctx.getState(getForces=True,groups=1).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    write_fixture(target,np.column_stack((xyz,params)).tolist(),exceptions,forces.tolist(),[.9,alpha,*box.diagonal()])
    meta={'atoms':len(xyz),'cells':args.cells,'shape':shape,'exceptions':len(exceptions),
          'input_sha256':digest,'fixture_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
          'alpha':alpha,'mesh':mesh,'openmm':mm.__version__,'reference_force_norm':float(np.linalg.norm(forces)),
          'quantization':'float32 coordinates, particle/exception parameters and orthorhombic box before all contexts',
          'scope':'Native PME direct force group; reciprocal exclusion correction and physical exceptions included'}
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)


if __name__=='__main__': main()
