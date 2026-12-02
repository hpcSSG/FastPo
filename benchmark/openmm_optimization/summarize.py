"""Validate and rank same-build direct-space kernel experiments."""
import argparse
import json
from pathlib import Path
import sqlite3
import statistics
from dhfr_matched.summarize import kernels


def summarize(root):
    root=Path(root);result=[];fingerprint=None;plugin_identity=None
    for path in sorted(root.glob('*.json')):
        if path.name=='summary.json':continue
        if not path.with_suffix('.complete').exists():continue
        record=json.loads(path.read_text())
        if not record.get('profiled') or record.get('post_accuracy',{}).get('nrmse',1)>1e-4:
            raise ValueError('Invalid sweep record: '+str(path))
        if record.get('output_shape')!=[record['atoms'],3] or record.get('output_dtype')!='float64':
            raise ValueError('Incompatible force output')
        plugin=[v for k,v in record.get('library_sha256',{}).items() if Path(k).name=='libOpenMMCUDA.so']
        if len(plugin)!=1:raise ValueError('Missing CUDA plugin identity')
        if plugin_identity is None:plugin_identity=plugin[0]
        if plugin[0]!=plugin_identity:raise ValueError('Sweep builds differ')
        if fingerprint is None:fingerprint=record['fixture_sha256']
        if record['fixture_sha256']!=fingerprint:raise ValueError('Sweep inputs differ')
        rows=kernels(path.with_suffix('.sqlite'))
        pair=[r for r in rows if r['kernel']=='computeNonbonded']
        if len(pair)!=1 or pair[0]['calls']!=record['calls']:raise ValueError('Incomplete force capture')
        if any('regular_fft' in r['kernel'] or 'gridSpread' in r['kernel'] for r in rows):
            raise ValueError('Reciprocal work in direct capture')
        with sqlite3.connect(path.with_suffix('.sqlite')) as db:
            launch=db.execute("SELECT DISTINCT k.gridX,k.blockX,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName WHERE s.value='computeNonbonded'").fetchall()
        record.update(case=path.stem,pair_mean_ms=pair[0]['mean_ms'],pair_median_ms=pair[0]['median_ms'],
                      kernel_work_ms=sum(r['total_ms'] for r in rows)/record['calls'],launches=launch,kernels=rows)
        result.append(record)
    if not result:raise ValueError('No captures')
    result.sort(key=lambda r:r['pair_median_ms'])
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args()
    for r in summarize(a.root):print(r['case'],round(r['pair_median_ms'],6),round(r['kernel_work_ms'],6),r['launches'],r['post_accuracy']['nrmse'])


if __name__=='__main__':main()
