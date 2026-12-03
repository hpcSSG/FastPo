"""Count candidate evaluations and actual warp loop steps, never timing instrumentation."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess


FIELDS = ('ordinary_tiles','screened_tiles','candidate_slots_before','candidate_slots_after',
          'valid_pairs_before','valid_pairs_after','exact_pairs_before','exact_pairs_after',
          'warp_steps_before','predicted_steps_after','actual_steps_after','empty_tiles',
          'fallback_tiles','false_negatives')


def mask_metrics(masks, valid_a=0xffffffff, valid_b=0xffffffff):
    if len(masks)!=32 or any(not 0<=m<=0xffffffff for m in masks):
        raise ValueError('Expected 32 unsigned row masks')
    pop=lambda x: bin(x).count('1')
    offsets=0
    for lane,mask in enumerate(masks):
        offsets |= (mask>>lane)|((mask<<((32-lane)&31))&0xffffffff)
    return {'candidate_slots_after':sum(pop(m) for m in masks),
            'valid_pairs_before':pop(valid_a)*pop(valid_b),
            'valid_pairs_after':sum(pop(m&valid_b) for lane,m in enumerate(masks) if valid_a&(1<<lane)),
            'predicted_steps_after':pop(offsets)}


def summarize(c):
    if any(type(c[k]) is not int or c[k]<0 for k in FIELDS):
        raise ValueError('Nonnegative integer counters required')
    if not (0<c['screened_tiles']<=c['ordinary_tiles'] and
            c['candidate_slots_before']==1024*c['screened_tiles'] and
            c['warp_steps_before']==32*c['screened_tiles'] and
            c['predicted_steps_after']==c['actual_steps_after']<=c['warp_steps_before'] and
            0<=c['exact_pairs_before']==c['exact_pairs_after']<=c['valid_pairs_after']<=c['valid_pairs_before']<=c['candidate_slots_before'] and
            c['valid_pairs_after']<=c['candidate_slots_after']<=c['candidate_slots_before'] and
            c['empty_tiles']<=c['screened_tiles'] and c['fallback_tiles']<=c['screened_tiles'] and
            c['false_negatives']==0 and c['candidate_slots_after']<=32*c['actual_steps_after']):
        raise ValueError('Inconsistent counts or false-negative screening')
    ratio=lambda x,y:x/y if y else None
    return dict(c,
                screened_ordinary_tile_fraction=ratio(c['screened_tiles'],c['ordinary_tiles']),
                pair_reduction_fraction=1-ratio(c['valid_pairs_after'],c['valid_pairs_before']) if c['valid_pairs_before'] else None,
                empty_step_fraction=1-ratio(c['actual_steps_after'],c['warp_steps_before']),
                empty_tile_fraction=ratio(c['empty_tiles'],c['screened_tiles']),
                fallback_tile_fraction=ratio(c['fallback_tiles'],c['screened_tiles']),
                active_lane_fraction_in_executed_steps=ratio(c['candidate_slots_after'],32*c['actual_steps_after']),
                valid_active_lane_fraction_in_executed_steps=ratio(c['valid_pairs_after'],32*c['actual_steps_after']))


def main():
    import numpy as np
    from dhfr_matched.fixture import read_fixture
    from dhfr_matched.strict_bench import NativeDirect, force_metrics
    from .validate import compare_forces
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',required=True);p.add_argument('--plugin',required=True)
    p.add_argument('--output',required=True);p.add_argument('--gpu',default='2')
    p.add_argument('--scales',nargs='+',type=int,default=[45,90]);p.add_argument('--calls',type=int,default=3)
    p.add_argument('--modes',nargs='+',choices=['hmma','scalar','compact','compact-reduce','compact-group'],default=['hmma','scalar'])
    a=p.parse_args()
    if a.calls<2: raise ValueError('Require at least two repeated count calls')
    root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    plugin=Path(a.plugin).resolve()
    for key in list(os.environ):
        if key.startswith('FASTPO_'): del os.environ[key]
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,OPENMM_PLUGIN_DIR=str(Path(a.plugin).absolute().parent))
    identity=subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
    records=[]
    for scale in a.scales:
        fixture=Path(a.data_root)/f'dhfr-{scale}.bin'
        particles,exceptions,reference,constants=read_fixture(fixture)
        os.environ['FASTPO_FORCE_PREFILTER']='off'
        os.environ.pop('FASTPO_FORCE_PREFILTER_STATS',None)
        baseline=NativeDirect(particles,exceptions,constants)
        baseline.force();gold=np.asarray(baseline.force()).copy()
        if force_metrics(gold,reference)['nrmse']>1.e-4: raise ValueError('Off baseline reference mismatch')
        del baseline;gc.collect()
        for mode in a.modes:
            raw=root/f'{mode}-{scale}.jsonl';raw.write_text('')
            os.environ.update(FASTPO_FORCE_PREFILTER=mode,FASTPO_FORCE_PREFILTER_STATS=str(raw))
            backend=NativeDirect(particles,exceptions,constants)
            mapped={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()}
            if str(plugin) not in mapped: raise ValueError('Wrong diagnostic CUDA plugin')
            for _ in range(2): backend.force()
            raw.write_text('')
            comparisons=[]
            for _ in range(a.calls):
                value=np.asarray(backend.force())
                if mode.startswith('compact'):
                    from .compact import validate_metrics
                    comparison=force_metrics(value,gold)
                    validate_metrics(comparison)
                    comparison['exact_components']=int(np.count_nonzero(value==gold))
                    comparison['components']=value.size
                else:
                    comparison=compare_forces(value,gold)
                comparisons.append(comparison)
            launches=[json.loads(line) for line in raw.read_text().splitlines()]
            if len(launches)!=a.calls or any(not x['include_forces'] or x['include_energy'] or len(x['counts'])!=len(FIELDS) for x in launches):
                raise ValueError('Unexpected force-only launch coverage')
            summaries=[summarize(dict(zip(FIELDS,x['counts']))) for x in launches]
            if any(x!=summaries[0] for x in summaries): raise ValueError('Counts changed on identical repeated input')
            item={'mode':mode,'scale':scale,'atoms':len(particles),'gpu_identity':identity,
                  'fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  'plugin_sha256':hashlib.sha256(plugin.read_bytes()).hexdigest(),
                  'calls':a.calls,'identical_counts_on_repeats':True,'force_checks':comparisons,
                  'counts':summaries[0],'scope':'ordinary neighbor tiles in singlePeriodicCopy branch; pair evaluations, not globally deduplicated physical pairs',
                  'timing':'diagnostic atomics, extra oracle work, and synchronization; no performance timing'}
            previous=next((r for r in records if r['scale']==scale),None)
            if previous:
                keys=FIELDS if not any(m.startswith('compact') for m in (mode,previous['mode'])) else (
                    'ordinary_tiles','screened_tiles','valid_pairs_before','valid_pairs_after',
                    'exact_pairs_before','exact_pairs_after','fallback_tiles','false_negatives')
                if any(previous['counts'][k]!=item['counts'][k] for k in keys) or previous['plugin_sha256']!=item['plugin_sha256']:
                    raise ValueError('Survivor counts or plugin differ')
            records.append(item)
            (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(item),flush=True)
            del backend;gc.collect()
    os.environ.pop('FASTPO_FORCE_PREFILTER_STATS',None)


if __name__=='__main__': main()
