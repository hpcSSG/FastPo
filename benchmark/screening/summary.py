"""Summarize only matching completed screening runs; preserve output contracts."""
import argparse
import json
import math
from pathlib import Path
import statistics

NAMES=['openmm-warp','piece-fp32','piece-scalar-mask','piece-hmma-shuffle','piece-hmma-packed',
       'scalar-prescreen-only','hmma-prescreen-only','piece-hmma-pair-workers']

def validate_run(data,policy):
    for key in ['binary_sha256','gpu_identity','calls','warmup']:
        if data[key]!=policy[key]:raise ValueError('Mismatched '+key)
    if [r['name'] for r in data['records']]!=NAMES:raise ValueError('Missing/reordered method')
    reference=data['records'][0]['accepted_pairs']
    for row in data['records']:
        coarse=row['name'] in ['scalar-prescreen-only','hmma-prescreen-only']
        if row['output_contract']!=('conservative-prescreen-mask' if coarse else 'exact-cutoff-mask'):raise ValueError('Changed output contract')
        if row['false_negative_words'] or (not coarse and row['mismatch_words']):raise ValueError('Invalid mask')
        if row['accepted_pairs']<reference or (not coarse and row['accepted_pairs']!=reference):raise ValueError('Wrong selected pairs')
        if len(row['samples_ms'])!=policy['calls'] or not all(math.isfinite(x) and x>0 for x in row['samples_ms']):raise ValueError('Incomplete/nonfinite samples')

def summarize(root):
    root=Path(root);policy=json.loads((root/'policy.json').read_text());results=[]
    for scale in [45,90]:
        runs=[]
        for repeat in range(policy['repeats']):
            p=root/f'dhfr-{scale}-r{repeat}.json'
            if not p.with_suffix('.complete').exists():raise ValueError('Missing completed run: '+p.name)
            d=json.loads(p.read_text());validate_run(d,policy);runs.append(d)
        for key in ['atoms','pieces','masks','fixture_sha256','original_fixture_sha256']:
            if len({r[key] for r in runs})!=1:raise ValueError('Changed '+key)
        rows=[]
        for i,name in enumerate(NAMES):
            records=[r['records'][i] for r in runs]
            if len({r['accepted_pairs'] for r in records})!=1:raise ValueError('Nondeterministic mask counts')
            medians=[statistics.median(r['samples_ms']) for r in records]
            rows.append({'name':name,'contract':records[0]['output_contract'],'median_of_run_medians_ms':statistics.median(medians),
                         'run_medians_ms':medians,'accepted_pairs':records[0]['accepted_pairs'],
                         'grid':records[0]['grid'],'block':records[0]['block'],'dynamic_shared':records[0]['dynamic_shared'],
                         'false_negative_words':0,'mismatch_words':records[0]['mismatch_words'],
                         'cpu_checked_pairs_per_run':records[0]['cpu_checked_pairs']})
        results.append({'scale':scale,'atoms':runs[0]['atoms'],'pieces':runs[0]['pieces'],'masks':runs[0]['masks'],
                        'fixture_sha256':runs[0]['fixture_sha256'],'fixture_metadata':runs[0]['fixture_metadata'],'records':rows})
    return {'policy':policy,'scales':results}

def main():
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();result=summarize(a.root)
    (Path(a.root)/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for scale in result['scales']:
        print(scale['atoms'],scale['pieces'])
        for row in scale['records']:print(row['name'],round(row['median_of_run_medians_ms'],6),row['accepted_pairs'])

if __name__=='__main__':main()
