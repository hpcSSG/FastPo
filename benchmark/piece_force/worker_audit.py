"""Audit native-worker evidence against raw SQLite and the measured module bytes."""
import argparse
import hashlib
import json
from pathlib import Path
from .summarize import summarize,validate_record
from .trace import read_trace


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('build*/*.ptx') if not p.name.endswith('-raw.ptx')}
    accepted=set(hashes.values());library=set();profile_count=0
    for family in ('pilot','pipeline-pilot','confirm'):
        for path in (root/family).glob('*/*.json'):
            name=path.stem
            if not name.startswith(('own-','original-')): continue
            engine,scale,_=name.split('-');scale=int(scale)
            item=json.loads(path.read_text());validate_record(item,engine,scale)
            if item['ptx_sha256'] not in accepted: raise ValueError('Unknown measured PTX')
            if read_trace(path.with_suffix('.sqlite'),30,{45:13600,90:27880}[scale])!=item['trace']:
                raise ValueError('Raw SQLite differs from recorded trace')
            if not path.with_suffix('.complete').is_file(): raise ValueError('Unfinished sample')
            library.add(item['backend']['library_sha256']);profile_count+=1
    if library!={'471726f73edf597face70d314ad4d702a4d2de004110abe7ba9c89dfd282dd3e'}:
        raise ValueError('Wrong installed cuPo library')
    for family in ('validation','pipeline-validation','best-validation','pipeline-fallback-validation'):
        for item in json.loads((root/family/'summary.json').read_text()):
            c=item['counters']
            if not item['valid'] or item['different_force_components'] or item['force_error_vs_original_cupo']['nrmse']!=0:
                raise ValueError('Force equality failed')
            if c['retained_pairs']!=c['zero_class_pairs']+c['lj_class_pairs']:
                raise ValueError('Class coverage mismatch')
            if family=='pipeline-fallback-validation':
                if c['queue_overflow_ctas']!=c['entry_ctas']: raise ValueError('Fallback coverage mismatch')
            elif c['queue_overflow_ctas']: raise ValueError('Unexpected fallback')
            if item['variant'].startswith('stream') and not c['queue_overflow_ctas']:
                if c['worker_consumed_candidates']!=c['retained_pairs']: raise ValueError('Candidate coverage mismatch')
                if item['variant'].startswith('stream2') and 2*c['worker_double_iterations']+c['worker_odd_tails']!=c['retained_pairs']:
                    raise ValueError('Even/odd coverage mismatch')
    data={name:summarize(root/'confirm'/name) for name in ('baseline','stream1','stream1-pipeline')}
    alias=json.loads((root/'default-equivalence.json').read_text())
    actual=hashes[root/'build-default/default.ptx']
    if not alias['byte_identical'] or actual!=alias['measured_stream1_ptx_sha256'] or actual!=alias['default_ptx_sha256']:
        raise ValueError('Default differs from measured implementation')
    data['audit']={'raw_profile_records':profile_count,'default_ptx_sha256':actual,'library_sha256':next(iter(library))}
    (root/'audited-summary.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Passed native full-force, overflow, candidate, module and raw SQLite audits: '+str(profile_count)+' captures',flush=True)


if __name__=='__main__': main()
