"""Audit paired profile evidence before ranking any experimental mode."""
import argparse
import json
import math
from pathlib import Path
import statistics


def audit_profiles(records,modes,rounds,calls=30):
    if not records or 'off' not in modes: raise ValueError('Need an off control')
    scales=sorted({r['scale'] for r in records})
    if len(records)!=len(scales)*len(modes)*rounds: raise ValueError('Incomplete paired campaign')
    if len({r['plugin_sha256'] for r in records})!=1: raise ValueError('Plugin mismatch')
    result={}
    for scale in scales:
        rows=[r for r in records if r['scale']==scale]
        for key in ('fixture_sha256','gpu_identity'):
            if len({r[key] for r in rows})!=1: raise ValueError('Unmatched '+key)
        settings={tuple(sorted((k,v) for k,v in r.get('settings',{}).items() if k!='FASTPO_FORCE_PREFILTER')) for r in rows}
        if len(settings)!=1: raise ValueError('Unmatched launch/cache configuration')
        summary={}
        for mode in modes:
            group=[r for r in rows if r['mode']==mode]
            if len(group)!=rounds or {r['repeat'] for r in group}!=set(range(rounds)):
                raise ValueError('Missing/duplicate repeat')
            for record in group:
                trace=record['trace'];samples=trace['samples_ms']
                if (not record.get('boundary_resource_checks') or
                    'No external compute process' not in record.get('resource_policy','') or
                    trace['calls']!=calls or record['calls']!=calls or len(samples)!=calls or
                    not all(math.isfinite(x) and x>0 for x in samples) or
                    trace['median_ms']!=statistics.median(samples)):
                    raise ValueError('Invalid trace/resource evidence')
            medians=[r['trace']['median_ms'] for r in sorted(group,key=lambda r:r['repeat'])]
            summary[mode]={'median_ms':statistics.median(medians),'round_medians_ms':medians,
                           'rounds':rounds,'calls_per_round':calls}
        for value in summary.values(): value['relative_to_off']=value['median_ms']/summary['off']['median_ms']
        result[str(scale)]=summary
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',required=True)
    p.add_argument('--modes',nargs='+',required=True);p.add_argument('--rounds',type=int,default=3)
    a=p.parse_args();value=audit_profiles(json.loads(Path(a.input).read_text()),a.modes,a.rounds)
    Path(a.output).write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__': main()
