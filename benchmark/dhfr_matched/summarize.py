"""Reduce exact Nsight capture launches without mixing API and kernel times."""
import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def kernels(path):
    rows={}
    with sqlite3.connect(path) as db:
        for name,duration in db.execute('SELECT s.value,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName'):
            rows.setdefault(name,[]).append(duration/1e6)
    return [dict(kernel=name,calls=len(values),mean_ms=statistics.mean(values),
                 median_ms=statistics.median(values),total_ms=sum(values))
            for name,values in sorted(rows.items(),key=lambda x:sum(x[1]),reverse=True)]


def validate_pair_capture(item):
    key='computeNonbonded' if item['engine']=='openmm' else 'piece_list_force'
    selected=[row for row in item['kernels'] if key in row['kernel']]
    if sum(row['calls'] for row in selected)!=item['calls']:
        raise ValueError('Incomplete pair capture: enable --cuda-graph-trace=node')


def main():
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();root=Path(a.root)
    summary=[]
    for cells in (1,45,90):
        fixture=json.loads((root/f'dhfr-{cells}.json').read_text())
        gold=np.load(root/f'openmm-{cells}.forces.npy')
        for engine in ('openmm','cupo-pme','cupo-prolate'):
            item=json.loads((root/f'{engine}-{cells}.json').read_text())
            if item['fixture_sha256']!=fixture['fixture_sha256'] or item['atoms']!=fixture['atoms']:
                raise ValueError('Vendor capture does not match final fixture')
            force=np.load(root/f'{engine}-{cells}.forces.npy')
            verification=root/f'{engine}-{cells}-postgraph.json'
            if verification.exists():
                check=json.loads(verification.read_text())
                if (check['fixture_sha256']!=item['fixture_sha256'] or check['engine']!=engine
                    or check['atoms']!=fixture['atoms'] or check['calls']<item['calls']
                    or 'saved_force_execution' not in check):
                    raise ValueError('Post-graph validation input mismatch')
                force=np.load(verification.with_suffix('.forces.npy'))
                item['postgraph_validation']=check
            elif item['engine']!='openmm' and 'saved_force_execution' not in item:
                raise ValueError('cuPo requires force validation after graph replay')
            if force.shape!=gold.shape or not np.isfinite(force).all():
                raise ValueError('Invalid force vector')
            item['full_force_nrmse_vs_openmm']=float(np.linalg.norm(force-gold)/np.linalg.norm(gold))
            item['full_force_max_abs_vs_openmm']=float(np.max(np.abs(force-gold)))
            item['kernels']=kernels(root/f'{engine}-{cells}.sqlite')
            validate_pair_capture(item)
            item['kernel_total_ms_per_call']=sum(x['total_ms'] for x in item['kernels'])/item['calls']
            item['kernel_total_semantics']='sum of GPU kernel durations per call; overlapping streams mean this is not elapsed GPU latency'
            summary.append(item)
    (root/'vendor-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    for item in summary:
        print(item['engine'],item['atoms'],'error',item['full_force_nrmse_vs_openmm'],flush=True)
        for row in item['kernels'][:12]:print(row['calls'],round(row['mean_ms'],6),row['kernel'][:200])


if __name__=='__main__':main()
