"""Audit saved paired traces, diagnostic counts and full output snapshots without rerunning GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .packed_summary import audit_profiles
from .profile import read_trace
from .counts import FIELDS,summarize
from .compact import validate_metrics


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--data-root',required=True)
    a=p.parse_args();root=Path(a.root)
    fixtures={scale:sha(Path(a.data_root)/f'dhfr-{scale}.bin') for scale in (45,90)}
    campaigns=[('profiles','plugin',['off','hmma','compact'],3),
               ('profiles-shared','plugin',['off','compact'],1),
               ('profiles-reduce','plugin-reduce',['off','compact-reduce'],1),
               ('profiles-owner','plugin-owner',['off','compact-reduce'],3),
               ('profiles-owner-b128','plugin-owner',['off','compact-reduce'],1),
               ('profiles-group','plugin-group',['off','compact-group'],1)]
    out={}
    for name,build,modes,rounds in campaigns:
        rows=json.loads((root/name/'summary.json').read_text())
        aggregate=audit_profiles(rows,modes,rounds)
        if set(aggregate)!={'45','90'}: raise ValueError('Missing scale')
        expected=sha(root/build/'build/libOpenMMCUDA.so')
        for row in rows:
            if row['plugin_sha256']!=expected or row['fixture_sha256']!=fixtures[row['scale']]:
                raise ValueError('Plugin/fixture does not match recorded bytes')
            stem=root/name/f"{row['mode']}-{row['scale']}-r{row['repeat']}"
            if read_trace(str(stem)+'.sqlite',30)!=row['trace']: raise ValueError('JSON differs from actual SQLite')
        out[name]=aggregate
    for name,build,modes in [('validation','plugin',['off','hmma','compact']),
                             ('reduce-validation','plugin-reduce',['off','compact-reduce']),
                             ('owner-validation','plugin-owner',['off','compact-reduce']),
                             ('group-validation','plugin-group',['off','compact-group'])]:
        with (root/(name+'-audit.log')).open('w') as log:
            subprocess.run([sys.executable,'-m','openmm_hmma.packed_validate','--data-root',a.data_root,
                            '--plugin',str(root/build/'plugins/libOpenMMCUDA.so'),'--output',str(root/name),
                            '--audit-only','--modes',*modes],stdout=log,stderr=subprocess.STDOUT,check=True)
    for name,build in [('counts','plugin'),('owner-counts','plugin-owner'),('group-counts','plugin-group')]:
        rows=json.loads((root/name/'summary.json').read_text())
        for row in rows:
            if row['plugin_sha256']!=sha(root/build/'build/libOpenMMCUDA.so') or row['fixture_sha256']!=fixtures[row['scale']]:
                raise ValueError('Count identity mismatch')
            raw=root/name/f"{row['mode']}-{row['scale']}.jsonl"
            launches=[json.loads(line) for line in raw.read_text().splitlines()]
            if len(launches)!=row['calls']: raise ValueError('Count coverage mismatch')
            for launch in launches:
                if summarize(dict(zip(FIELDS,launch['counts'])))!=row['counts']: raise ValueError('Count summary mismatch')
            for check in row['force_checks']:
                if row['mode'].startswith('compact'): validate_metrics(check)
                elif check['exact_components']!=check['components']: raise ValueError('HMMA force not exact')
    (root/'audited-aggregates.json').write_text(json.dumps(out,indent=2)+'\n')
    print('All saved SQLite captures, count launches, snapshots and byte identities passed audit',flush=True)


if __name__=='__main__': main()
