"""Prepare reproducible scenario equivalents, retaining source provenance."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,help='NVIDIA/cuPotential checkout')
    p.add_argument('--output',default='data')
    args=p.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    from openmm import app, unit
    for name in ('dhfr','apoa1','bace','1aki'):
        folder=root/name
        folder.mkdir(exist_ok=True)
        target=folder/'input.pdb.gz'
        if target.exists():
            continue
        if name in ('dhfr','apoa1'):
            file='apoa1.pdb' if name=='apoa1' else '5dfr_solv-cube_equil.pdb'
            url='https://raw.githubusercontent.com/openmm/openmm/8.4.0/examples/benchmarks/'+file
            data=urllib.request.urlopen(url,timeout=120).read()
            with gzip.open(target,'wb') as f: f.write(data)
            description='OpenMM 8.4.0 benchmark snapshot'
        elif name=='bace':
            src=Path(args.source)/'data/bace/solvated.pdb.gz'
            shutil.copyfile(src,target)
            url='https://github.com/NVIDIA/cuPotential/tree/v0.3.5/data/bace'
            description='Official solvated BACE snapshot, Amber14/TIP3P-FB provenance; evaluated here with TIP3P'
        else:
            url='https://files.rcsb.org/download/1AKI.pdb'
            raw=folder/'source.pdb'
            raw.write_bytes(urllib.request.urlopen(url,timeout=120).read())
            pdb=app.PDBFile(str(raw))
            mod=app.Modeller(pdb.topology,pdb.positions)
            mod.deleteWater()
            ff=app.ForceField('amber14-all.xml','amber14/tip3p.xml')
            mod.addHydrogens(ff,pH=7.0)
            mod.addSolvent(ff,model='tip3p',padding=1.3*unit.nanometer,
                           ionicStrength=0.15*unit.molar)
            with gzip.open(target,'wt') as f:
                app.PDBFile.writeFile(mod.topology,mod.positions,f)
            description='New solvated 1AKI equivalent; not exact figure snapshot; minimize before production'
        with gzip.open(target,'rt') as f:
            atoms=app.PDBFile(f).topology.getNumAtoms()
        (folder/'provenance.json').write_text(json.dumps(dict(source=url,description=description,
            atoms=atoms,sha256=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2))
        print(name,atoms,flush=True)

if __name__=='__main__': main()
