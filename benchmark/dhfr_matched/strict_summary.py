"""Validate the common direct-force contract and reduce independent captures."""
import argparse
import json
from pathlib import Path
from .summarize import kernels


def main():
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();root=Path(a.root)
    results=[]
    for cells in (45,90):
        fixture=json.loads((root.parent/f'dhfr-{cells}.json').read_text())
        pair={}
        arrays={}
        for engine in ('openmm','cupo'):
            stem=f'{engine}-{cells}'
            item=json.loads((root/f'{stem}.json').read_text())
            if (item['fixture_sha256']!=fixture['fixture_sha256'] or item['profiled'] or
                item['output_shape']!=[fixture['atoms'],3] or item['output_dtype']!='float64' or
                item['warmup']!=60 or item['calls']!=60 or item['post_accuracy']['nrmse']>1e-4):
                raise ValueError('Incompatible strict direct result '+stem)
            array=np.load(root/f'{stem}.forces.npy')
            if array.shape!=(fixture['atoms'],3) or array.dtype!=np.float64 or not np.isfinite(array).all():
                raise ValueError('Actual force output violates contract')
            arrays[engine]=array
            profile=json.loads((root/f'{stem}-profile.json').read_text())
            if profile['fixture_sha256']!=item['fixture_sha256'] or not profile['profiled']:
                raise ValueError('Mismatched profile input')
            rows=kernels(root/f'{stem}-profile.sqlite')
            if any(any(word in r['kernel'] for word in ('regular_fft','transform_x','gridSpreadCharge','cuda_charge2grid','gridInterpolateForce','cuda_force_interpolate')) for r in rows):
                raise ValueError('Unexpected reciprocal work in strict direct capture')
            key='computeNonbonded' if engine=='openmm' else 'piece_list_force'
            if sum(r['calls'] for r in rows if key in r['kernel'])!=profile['calls']:
                raise ValueError('Incomplete strict direct capture')
            item['kernel_work_ms_per_call']=sum(r['total_ms'] for r in rows)/profile['calls']
            item['kernel_work_semantics']='sum of complete direct pipeline kernel durations; excludes memcpy/memset activity and host work, not elapsed latency'
            item['profile_kernels']=rows
            pair[engine]=item
        pair['cells']=cells
        pair['paired_force_nrmse']=float(np.linalg.norm(arrays['cupo']-arrays['openmm'])/np.linalg.norm(arrays['openmm']))
        pair['api_speedup']=pair['openmm']['median_ms']/pair['cupo']['median_ms']
        results.append(pair)
    (root/'strict-summary.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:print(r['cells'],r['openmm']['median_ms'],r['cupo']['median_ms'],r['api_speedup'],r['paired_force_nrmse'])


if __name__=='__main__':main()
