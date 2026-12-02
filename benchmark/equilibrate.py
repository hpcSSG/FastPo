"""Prepare shared minimized, short NPT-relaxed base snapshots before scaling."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

def main():
    import openmm as mm
    from openmm import app,unit
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data')
    p.add_argument('--output',default='data-prepared')
    p.add_argument('--steps',type=int,default=2000)
    args=p.parse_args()
    for name in ('1aki','dhfr','bace','apoa1'):
        folder=Path(args.output)/name
        folder.mkdir(parents=True,exist_ok=True)
        source=Path(args.data)/name/'input.pdb.gz'
        with gzip.open(source,'rt') as f:pdb=app.PDBFile(f)
        system=app.ForceField('amber14-all.xml','amber14/tip3p.xml').createSystem(
            pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=0.9*unit.nanometer,
            ewaldErrorTolerance=5e-4,constraints=app.HBonds,rigidWater=True,hydrogenMass=1.5*unit.amu)
        baro=mm.MonteCarloBarostat(1*unit.bar,300*unit.kelvin,25)
        baro.setRandomNumberSeed(2026);system.addForce(baro)
        integ=mm.LangevinMiddleIntegrator(300*unit.kelvin,1/unit.picosecond,0.002*unit.picosecond)
        integ.setRandomNumberSeed(2026)
        integ.setConstraintTolerance(1e-5)
        context=mm.Context(system,integ,mm.Platform.getPlatformByName('CUDA'),{'Precision':'mixed'})
        context.setPositions(pdb.positions)
        mm.LocalEnergyMinimizer.minimize(context,10,2000)
        context.setVelocitiesToTemperature(300*unit.kelvin,2026)
        integ.step(args.steps)
        state=context.getState(getPositions=True,getEnergy=True)
        pdb.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
        target=folder/'input.pdb.gz'
        with gzip.open(target,'wt') as f:app.PDBFile.writeFile(pdb.topology,state.getPositions(),f)
        meta=json.loads((Path(args.data)/name/'provenance.json').read_text())
        meta.update(parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    preparation='OpenMM mixed, min 2000 max iterations, short NPT relaxation; not production equilibration',
                    preparation_steps=args.steps,preparation_timestep_fs=2)
        meta['reference_energy_kj_mol']=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        (folder/'provenance.json').write_text(json.dumps(meta,indent=2))
        print(name,state.getPotentialEnergy(),flush=True)
        del context,integ

if __name__=='__main__':main()
