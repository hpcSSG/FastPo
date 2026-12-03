"""Full native force/energy validation of changed pair reduction order."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    import numpy as np
    from dhfr_matched.strict_bench import force_metrics
    from .compact import validate_metrics
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',required=True);p.add_argument('--plugin',required=True)
    p.add_argument('--output',required=True);p.add_argument('--scales',type=int,nargs='+',default=[45,90])
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--modes',nargs='+',choices=['off','hmma','compact','compact-reduce','compact-group'],default=['off','hmma','compact'])
    a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    library=str(Path(a.plugin).resolve());sha=hashlib.sha256(Path(library).read_bytes()).hexdigest()
    records=[]
    for scale in a.scales:
        base=root/f'off-{scale}.json'
        for mode in a.modes:
            output=root/f'{mode}-{scale}.json'
            env={k:v for k,v in os.environ.items() if not k.startswith('FASTPO_')}
            env.update(OPENMM_PLUGIN_DIR=str(Path(a.plugin).absolute().parent),FASTPO_FORCE_PREFILTER=mode)
            command=[sys.executable,'-m','openmm_optimization.case',str(Path(a.data_root)/f'dhfr-{scale}.bin'),
                     '--output',str(output),'--validation-only','--warmup','2','--expected-plugin',library]
            command+=['--emit-rebuild-reference'] if mode=='off' else ['--rebuild-reference',str(base)]
            if not a.audit_only:
                with output.with_suffix('.log').open('w') as log:
                    subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            item=json.loads(output.read_text());gold=json.loads(base.read_text())
            if (item['library_sha256'][library]!=sha or item['fixture_sha256']!=gold['fixture_sha256'] or
                    item['settings']!={'FASTPO_FORCE_PREFILTER':mode}):
                raise ValueError('Input/plugin/settings mismatch')
            snapshots=[]
            for name,suffix in (('initial','.forces.npy'),('translated','.translated.npy'),
                                ('jittered','.jittered.npy'),('restored','.restored.npy')):
                value=np.load(output.with_suffix(suffix));reference=np.load(base.with_suffix(suffix))
                metrics=force_metrics(value,reference)
                validate_metrics(metrics)
                snapshots.append(dict(snapshot=name,**metrics,exact_components=int(np.count_nonzero(value==reference)),components=value.size))
            # Existing case checks energy-only/combined against baseline at all rebuilt snapshots.
            checks=[item['combined_request']]+[x['combined_request'] for x in item['rebuild_checks']]
            for check in checks: validate_metrics(check['force_error'])
            if any(not np.isfinite(x['energy_relative_error']) or x['energy_relative_error']>1.e-5 for x in checks):
                raise ValueError('Combined request tolerance exceeded')
            initial_error=abs(item['direct_energy_kjmol']-gold['direct_energy_kjmol'])/max(1,abs(gold['direct_energy_kjmol']))
            energies=[initial_error]+[x.get('energy_relative_error',0) for x in item['rebuild_checks']]
            if not all(np.isfinite(x) and x<=1.e-5 for x in energies): raise ValueError('Energy mismatch')
            record={'mode':mode,'scale':scale,'fixture_sha256':item['fixture_sha256'],'plugin_sha256':sha,
                    'snapshots':snapshots,'max_energy_relative_error':max(energies),
                    'precision_contract':'float64 Nx3 output; nrmse<=1e-6 and max_scaled<=2e-3; reordered float tile reductions, not bitwise equivalence'}
            records.append(record);print(json.dumps(record),flush=True)
    (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__': main()
