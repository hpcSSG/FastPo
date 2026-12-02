"""Join only complete same-GPU, same-input final measurements."""
import argparse
import json
from pathlib import Path
import sqlite3
import statistics
from dhfr_matched.summarize import kernels


def main():
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--data-root',required=True);a=p.parse_args()
    root=Path(a.root);all_results=[];gpu=None
    for cells in (45,90):
        fixture=json.loads((Path(a.data_root)/f'dhfr-{cells}.json').read_text())
        group={'cells':cells,'atoms':fixture['atoms'],'fixture_sha256':fixture['fixture_sha256'],'backends':{}}
        wheel=np.load(root/f'wheel-{cells}.forces.npy')
        for name in ('wheel','default','best','aggregate','cupo'):
            target=root/f'{name}-{cells}'
            if not target.with_suffix('.complete').exists():raise ValueError('Incomplete final case '+target.name)
            row=json.loads(target.with_suffix('.json').read_text())
            if row['fixture_sha256']!=fixture['fixture_sha256'] or row['profiled']:
                raise ValueError('Wrong input or timing mode')
            if gpu is None:gpu=row['gpu_identity']
            if row['gpu_identity']!=gpu:raise ValueError('Final GPU differs')
            if row['calls']!=(5 if name=='aggregate' else 60):raise ValueError('Wrong sample count')
            value=np.load(target.with_suffix('.forces.npy'))
            if value.shape!=(fixture['atoms'],3) or value.dtype!=np.float64 or not np.isfinite(value).all():
                raise ValueError('Output contract violated')
            row['paired_force_nrmse_vs_wheel']=float(np.linalg.norm(value-wheel)/np.linalg.norm(wheel))
            if row['paired_force_nrmse_vs_wheel']>1e-4:raise ValueError('Force accuracy mismatch')
            if name in ('default','best','aggregate'):
                if len(row['rebuild_checks'])!=3 or row['combined_request'] is None:
                    raise ValueError('Missing changed-snapshot or force/energy check')
            if name in ('default','best','cupo'):
                profile=root/f'{name}-{cells}-profile'
                if not profile.with_suffix('.complete').exists():raise ValueError('Incomplete profile')
                meta=json.loads(profile.with_suffix('.json').read_text())
                if meta['fixture_sha256']!=row['fixture_sha256'] or meta['gpu_identity']!=gpu or not meta['profiled']:
                    raise ValueError('Mismatched profile provenance')
                ks=kernels(profile.with_suffix('.sqlite'));key='piece_list_force' if name=='cupo' else 'computeNonbonded'
                pair=[k for k in ks if key in k['kernel']]
                if len(pair)!=1 or pair[0]['calls']!=30 or meta['calls']!=30:raise ValueError('Incomplete pair launches')
                if any(any(word in k['kernel'] for word in ('regular_fft','transform_x','gridSpreadCharge','cuda_charge2grid','gridInterpolateForce','cuda_force_interpolate')) for k in ks):
                    raise ValueError('Reciprocal work in direct measurement')
                with sqlite3.connect(profile.with_suffix('.sqlite')) as db:
                    times=[x[0]/1e6 for x in db.execute('SELECT k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE s.value=?',(pair[0]['kernel'],))]
                    launch=db.execute('SELECT DISTINCT gridX,blockX,registersPerThread,staticSharedMemory,dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE s.value=?',(pair[0]['kernel'],)).fetchall()
                row['profile']={'pair_median_ms':statistics.median(times),'pair_p95_ms':float(np.quantile(times,.95,method='higher')),
                    'pair_samples_ms':times,'kernel_work_ms':sum(k['total_ms'] for k in ks)/30,'kernels':ks,'launch':launch,
                    'semantics':'sum of kernel durations excludes memcpy/memset and CPU work; not elapsed operator latency'}
            group['backends'][name]=row
        def cuda_hash(r):return next(v for k,v in r['library_sha256'].items() if Path(k).name=='libOpenMMCUDA.so')
        if len({cuda_hash(group['backends'][x]) for x in ('default','best','aggregate')})!=1:
            raise ValueError('Source builds differ')
        base=group['backends']['default'];best=group['backends']['best']
        group['kernel_speedup']=base['profile']['pair_median_ms']/best['profile']['pair_median_ms']
        group['api_speedup']=base['median_ms']/best['median_ms']
        all_results.append(group)
    result={'gpu_identity':gpu,'results':all_results}
    (root/'final-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for g in all_results:
        print(g['atoms'],'kernel_speedup',g['kernel_speedup'],'API_speedup',g['api_speedup'])


if __name__=='__main__':main()
