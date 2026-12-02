"""Kernel and semantic-group ranks from complete captured windows."""
import csv
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
from nptbench.validation import matching_measurement


def semantic_group(name):
    if 'piece_list_force' in name or 'piece_list_energy' in name:return 'direct_pair'
    if 'cuda_matrix_' in name:return 'cell_list_update'
    if re.search(r'cuda_force_interpolate|cuda_charge2grid|cupo::compact|kspace|fft|cuda_build_influence',name,re.I):
        return 'reciprocal'
    if 'cuda_exclusion_' in name:return 'exclusions'
    if 'cuda_unsort_force' in name:return 'force_unsort'
    return 'other_nonbonded'


def aggregate(rows,steps):
    if steps<=0:raise ValueError('Captured integration steps must be positive')
    selected=[row for row in rows if row['category']=='nonbonded']
    total=sum(int(row['total_ns']) for row in selected)
    if total<=0:raise ValueError('No nonbonded kernel work in capture')
    kernels=[];groups={}
    for row in selected:
        ns=int(row['total_ns']);calls=int(row['launches'])
        if calls<=0:raise ValueError('Kernel call counts must be positive')
        group=semantic_group(row['kernel'])
        item=dict(kernel=row['kernel'],group=group,total_ms=ns/1e6,calls=calls,
                  mean_us=ns/calls/1e3,calls_per_step=calls/steps,
                  ms_per_step=ns/steps/1e6,nonbonded_percent=ns/total*100)
        kernels.append(item)
        groups.setdefault(group,dict(group=group,total_ms=0,calls=0))
        groups[group]['total_ms']+=item['total_ms'];groups[group]['calls']+=calls
    for item in groups.values():
        item['nonbonded_percent']=item['total_ms']/(total/1e6)*100
        item['ms_per_step']=item['total_ms']/steps
    return dict(capture_steps=steps,nonbonded_total_ms=total/1e6,
                kernels=sorted(kernels,key=lambda x:x['total_ms'],reverse=True),
                groups=sorted(groups.values(),key=lambda x:x['total_ms'],reverse=True))


def load_capture(root,stem):
    root=Path(root)
    npt=json.loads((root/(stem+'-npt.json')).read_text())
    profile=json.loads((root/'profiles'/(stem+'-operators.json')).read_text())
    if not matching_measurement(npt,profile):raise ValueError('Mismatched NPT/profile: '+stem)
    path=root/'profiles'/(stem+'-kernels.csv')
    with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
    report=aggregate(rows,npt['steps']*npt['repeats'])
    raw=path.read_bytes()
    canonical=raw.replace(b'\r\n',b'\n')
    report.update(scenario=npt['scenario'],backend=npt['backend'],atoms=npt['atoms'],cells=npt['cells'],
                  experiment_fingerprint=npt['experiment_fingerprint'],input_sha256=npt['input_sha256'],
                  kernel_csv_sha256=hashlib.sha256(canonical).hexdigest(),
                  original_kernel_csv_sha256=hashlib.sha256(raw).hexdigest(),
                  csv_hash_encoding='UTF-8 CSV, LF-normalized for portable Git checkouts')
    database=root/'profiles'/(stem+'.sqlite')
    if database.exists():
        with closing(sqlite3.connect(database)) as db:
            values={row['kernel']:[] for row in report['kernels']}
            for name,ns in db.execute('SELECT s.value,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName'):
                if name in values:values[name].append(ns)
        for row in report['kernels']:
            times=sorted(values[row['kernel']])
            if len(times)!=row['calls'] or abs(sum(times)/1e6-row['total_ms'])>1e-7:
                raise ValueError('SQLite/CSV capture mismatch: '+row['kernel'])
            row.update(min_us=times[0]/1e3,median_us=statistics.median(times)/1e3,
                       p95_us=times[math.ceil(.95*len(times))-1]/1e3,max_us=times[-1]/1e3)
        report['per_call_distribution']='exact capture; p95 nearest-rank'
    else:report['per_call_distribution']='aggregate CSV only; mean available, no median/p95'
    return report


def write_reports(directories,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    captures=[]
    for directory in directories:
        for path in sorted(Path(directory).glob('*-cupotential-*-npt.json')):
            if json.loads(path.read_text()).get('status')!='ok':continue
            captures.append(load_capture(directory,path.name.removesuffix('-npt.json')))
    if not captures:raise ValueError('No valid cuPotential captures found')
    (output/'hotspots.json').write_text(json.dumps(captures,indent=2)+'\n')
    for key,name in [('kernels','kernel-ranking.csv'),('groups','group-ranking.csv')]:
        rows=[]
        for capture in captures:
            for rank,item in enumerate(capture[key],1):
                rows.append(dict(scenario=capture['scenario'],atoms=capture['atoms'],rank=rank,**item))
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return captures
