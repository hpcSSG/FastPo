"""Summarize diagnostics, preserving negative noisy barostat differences."""
import csv
import json
from pathlib import Path
import sys
from nptbench.validation import matching_measurement

def summarize(root):
    groups={}
    for path in Path(root).glob('*-*-*-*.json'):
        item=json.loads(path.read_text())
        if item.get('status')=='ok':
            key=item['scenario'],item['backend'],item['cells']
            groups.setdefault(key,{})[item['mode']]=item
    rows=[]
    for (scenario,backend,cells),modes in sorted(groups.items()):
        npt=modes.get('npt')
        if not npt: continue
        row=dict(scenario=scenario,backend=backend,cells=cells,atoms=npt['atoms'],
            npt_ms=npt['step']['median_ms'],peak_gpu_mib=npt['peak_gpu_memory_mib_sampled'])
        profile=Path(root)/'profiles'/f'{scenario}-{backend}-{cells}-operators.json'
        if profile.exists():
            trace=json.loads(profile.read_text())
            if matching_measurement(npt,trace):
                for name,value in trace['operator_ms_per_step'].items():
                    row[name+'_gpu_trace_ms']=value
        if 'nvt' in modes and matching_measurement(npt,modes['nvt']):
            row['barostat_incremental_ms']=row['npt_ms']-modes['nvt']['step']['median_ms']
        if 'integrator' in modes and matching_measurement(npt,modes['integrator']):
            row['integrator_force_free_ms']=modes['integrator']['step']['median_ms']
        if 'forces' in modes and matching_measurement(npt,modes['forces']):
            for name in ('nonbonded','bonded'):
                row[name+'_diagnostic_ms']=modes['forces'][name]['median_ms']
        rows.append(row)
    if rows:
        with open(Path(root)/'summary.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader();writer.writerows(rows)
    print(json.dumps(rows,indent=2))

if __name__=='__main__': summarize(sys.argv[1])
