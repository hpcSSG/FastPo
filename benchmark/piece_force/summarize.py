"""Compare only complete, matching native-kernel captures with full-force checks."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def validate_record(item, engine, scale):
    if not item.get('valid'):
        raise ValueError('Invalid full force')
    n=23558*scale
    if item['engine']!=engine or item['atoms']!=n or item['force_shape']!=[n,3] or item['force_components']!=n*3:
        raise ValueError('Different force dimensions')
    error=item['force_error_vs_original_cupo']['nrmse']
    if item['nonfinite_force_components'] or not math.isfinite(error) or error>1e-5:
        raise ValueError('Force mismatch')
    reference_error=item['force_error_vs_openmm']['nrmse']
    if not math.isfinite(reference_error) or reference_error>1e-4:
        raise ValueError('Independent OpenMM reference mismatch')
    if engine=='own' and (item['matched_launches']!=item['calls'] or item.get('timed_unsupported_ctas',0) or item.get('timed_unsupported_status_bits',0)):
        raise ValueError('Native launch coverage or unsupported state')
    trace=item['trace'];samples=trace['samples_ms']
    if trace['calls']!=item['calls'] or len(samples)!=item['calls'] or any(not math.isfinite(x) or x<=0 for x in samples):
        raise ValueError('Incomplete timing samples')
    if trace['grid']!=[{45:13600,90:27880}[scale],1,1] or trace['block']!=[512,1,1] or 'ca_piece_352_force::piece_list_force' not in trace['kernel']:
        raise ValueError('Different native kernel variant/dimensions')
    if 'actual GPU kernel body' not in trace['timing'] or not item['resource_polls'] or 'before/during/after' not in item['resource_policy']:
        raise ValueError('Missing timing/resource evidence')
    if abs(median(samples)-trace['median_ms'])>1e-12:
        raise ValueError('Stale trace statistics')


def summarize(root):
    root=Path(root);cases=[]
    for scale in (45,90):
        groups={}
        for engine in ('original','own'):
            items=[]
            for repeat in range(3):
                stem=root/f'{engine}-{scale}-r{repeat}'
                if not stem.with_suffix('.complete').is_file():raise ValueError('Missing capture completion marker')
                item=json.loads(stem.with_suffix('.json').read_text());validate_record(item,engine,scale);items.append(item)
            groups[engine]=items
        all_items=groups['original']+groups['own']
        for key in ('fixture_sha256','hook_sha256','ptx_sha256','gpu_uuid'):
            if len({x[key] for x in all_items})!=1:raise ValueError('Incompatible capture fingerprint: '+key)
        if len({x['backend']['library_sha256'] for x in all_items})!=1:raise ValueError('Different installed cuPo library')
        times={engine:[x['trace']['median_ms'] for x in groups[engine]] for engine in groups}
        own=median(times['own']);original=median(times['original'])
        cases.append(dict(atoms=23558*scale,fixture_sha256=all_items[0]['fixture_sha256'],
                          ptx_sha256=all_items[0]['ptx_sha256'],gpu_uuid=all_items[0]['gpu_uuid'],
                          original_ms=original,own_ms=own,own_over_original=own/original,
                          run_medians_ms=times,full_force_nrmse=max(x['force_error_vs_original_cupo']['nrmse'] for x in groups['own']),
                          different_force_components=max(x['different_force_components'] for x in groups['own']),
                          counters=groups['own'][0]['diagnostic_counters'],
                          original_resources={k:groups['original'][0]['trace'][k] for k in ('registers_per_thread','static_shared_bytes','dynamic_shared_bytes')},
                          own_resources={k:groups['own'][0]['trace'][k] for k in ('registers_per_thread','static_shared_bytes','dynamic_shared_bytes')}))
    return dict(boundary='complete native piece_list_force: native cell gather, source encoding, HMMA, compaction, strict cutoff, Ewald/LJ, shared/global force accumulation; excludes separate cell-list construction, prepare/finish and exception kernels',
                timing='median of three run medians, each thirty Nsight actual GPU kernel durations',cases=cases)


def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--output',required=True);a=p.parse_args()
    data=summarize(a.root);Path(a.output).write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2))


if __name__=='__main__':main()
