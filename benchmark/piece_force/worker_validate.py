"""Run native cuPo pipeline validations for the independently rebuilt worker variants."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


COMMON=('entry_ctas','raw_geometry_pairs','retained_pairs','strict_cutoff_passes',
        'nonempty_records','zero_class_pairs','lj_class_pairs')


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--data-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--driver',required=True);p.add_argument('--cudart',required=True)
    p.add_argument('--gpu',default='2');p.add_argument('--scales',type=int,nargs='+',default=[45,90])
    p.add_argument('--variants',nargs='+');p.add_argument('--expect-fallback',action='store_true');a=p.parse_args()
    build=json.loads((Path(a.build)/'build.json').read_text());root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    records=[]
    for scale in a.scales:
        baseline=None
        for variant in build['variants']:
            name=variant['variant']
            if a.variants and name not in a.variants: continue
            out=root/f'{name}-{scale}.json'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,CUPO_COUNT_CUDART=a.cudart,
                     CUPO_COUNT_PTX=variant['ptx'],LD_PRELOAD=build['hook']+':'+a.driver)
            with out.with_suffix('.log').open('w') as log:
                subprocess.run([sys.executable,'-m','piece_force.case',str(Path(a.data_root)/f'dhfr-{scale}.bin'),
                                '--hook',build['hook'],'--output',str(out),'--tolerance','0'],
                                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            item=json.loads(out.read_text());c=item['counters']
            overflow_ok=(c['queue_overflow_ctas']==c['entry_ctas']) if a.expect_fallback else c['queue_overflow_ctas']==0
            if not item['valid'] or item['different_force_components'] or not overflow_ok:
                raise ValueError('Native exact-force/queue coverage failed')
            if baseline and any(c[k]!=baseline[k] for k in COMMON): raise ValueError('Variant changed common counters')
            if baseline is None: baseline=c
            if name.startswith('stream') and not a.expect_fallback:
                if c['worker_consumed_candidates']!=c['retained_pairs']:
                    raise ValueError('Worker omitted or duplicated candidates')
                if not 0<c['worker_initial_searches']<=c['worker_record_loads'] or c['worker_target_reloads']>c['worker_record_loads']:
                    raise ValueError('Streaming cursor contract failed')
            if name.startswith('stream2') and not a.expect_fallback and 2*c['worker_double_iterations']+c['worker_odd_tails']!=c['worker_consumed_candidates']:
                raise ValueError('Even/odd loop coverage mismatch')
            records.append(dict(variant=name,scale=scale,**item))
            (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps({'variant':name,'scale':scale,'force_differences':item['different_force_components'],'counters':c}),flush=True)


if __name__=='__main__': main()
