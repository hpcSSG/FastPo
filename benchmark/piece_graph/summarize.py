"""Recheck the CUPTI windows in an exported run and report paired L2 medians."""
from collections import Counter
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median
import tarfile

CASES = ('1aki','dhfr','bace','apoa1')
TAGS = ('cupo','lib','lib_opt','jit')


def audit(data, stream):
    rows = sorted((int(z['start_ns']), int(z['end_ns']), z['graph'],z['node'],z['name'])
                  for z in csv.DictReader(stream) if z['kind']=='kernel')
    other = None
    samples = {t:[] for t in TAGS}
    for t,a,b in data['windows']:
        hit = 'piece_list_force' if t=='cupo' else data['checks'][data['winner'] if t=='jit' else t]['name']
        current = Counter()
        piece = []
        for x,y,graph,node,k in rows:
            if not a<=x<y<=b:
                continue
            if hit in k:
                assert [graph,node]==data['target_ids'][0] and int(graph)>0 and int(node)>0
                piece.append(y-x)
            else:
                current[graph,node,k]+=1
        assert len(piece)==100
        if other is None:
            other=current
        assert current==other and all(v%100==0 for v in current.values())
        samples[t].append(sum(piece)/100000.)
    assert other == Counter({(g,n,k):v for g,n,k,v in data['other_nodes']})
    for t in TAGS:
        assert len(samples[t])==3 and samples[t]==data['pieces'][t]
    assert data['checked_replays']-data['replays']==3*len(TAGS)*130
    assert data['restored'][1]<1e-7


def save(folder, name, rows):
    with (folder/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(archive):
    folder=archive.with_suffix('')
    folder.mkdir(exist_ok=True)
    summary,checks,variants,raw=[],[],[],[]
    with tarfile.open(archive) as tf:
        for case in CASES:
            file=folder.name+'/'+case
            d=json.load(tf.extractfile(file+'.json'))
            assert case==d['case'] and len(d['order'])==12
            assert d['winner']==min(d['tune'],key=lambda k:median(d['tune'][k]))
            audit(d,io.TextIOWrapper(tf.extractfile(file+'_events.csv')))
            for t in TAGS:
                f,split=(d['wall'][t+'_'+key] for key in ['F','split'])
                assert len(f)==len(split)==12
                errors=d['errors'][t+'_F']+d['errors'][t+'_split']
                assert max(x for x,y in errors)<1e-4
                c=d['checks'].get(d['winner'] if t=='jit' else t)
                if c:
                    assert c['counts'][0]==d['meta'][0] and not c['counts'][1] and not c['counts'][11]
                    assert c['counts'][3:7]==d['checks']['lib']['counts'][3:7]
                summary.append(dict(system=case,atoms=d['n'],backend=t,
                    piece_F_us=round(median(d['pieces'][t]),4),L2_F_us=round(median(f),4),
                    L2_split_E_then_F_us=round(median(split),4),
                    F_extra_pct_vs_cupo=round(100*(median(f)/median(d['wall']['cupo_F'])-1),3),
                    F_saved_pct_vs_lib=round(100*(1-median(f)/median(d['wall']['lib_F'])),3),
                    F_mad_us=round(median(abs(x-median(f)) for x in f),4),
                    split_mad_us=round(median(abs(x-median(split)) for x in split),4),
                    faster_F_batches_vs_lib=sum(x<y for x,y in zip(f,d['wall']['lib_F']))))
                checks.append(dict(system=case,backend=t,gpu=d['gpu'],graph_id=d['target_ids'][0][0],
                    piece_node_id=d['target_ids'][0][1],nodes=d['meta'][5],edges=d['meta'][6],
                    other_kernel_counts_and_ids_equal=True,profiled_piece_calls=300,
                    grid=d['meta'][0],force_graph_replays_across_run=d['checked_replays'],
                    max_rel_force_vs_cupo=max(x for x,y in errors),max_abs_energy_delta=max(y for x,y in errors),
                    kernel=c['name'] if c else d['native'],dynamic_smem_bytes=c['shared'] if c else d['meta'][1],
                    queue_capacity=c['queue'] if c else None,peak_records=c['counts'][9] if c else None,
                    fallback_blocks=c['counts'][2] if c else None))
                for i,(a,b) in enumerate(zip(f,split)):
                    raw.append(dict(system=case,backend=t,round=i+1,slot=d['order'][i].index(t)+1,
                                    F_us=a,split_us=b))
            for key,series in d['tune'].items():
                variants.append(dict(system=case,candidate=key,tuning_F_median_us=round(median(series),4),
                    selected=key==d['winner'],compile_sec=round(d['compiled'][key]['seconds'],4),
                    rel_force=d['checks'][key]['relative'],code_sha256=d['compiled'][key]['source_sha256']))
    save(folder,'summary.csv',summary)
    save(folder,'audit.csv',checks)
    save(folder,'candidates.csv',variants)
    save(folder,'batches.csv',raw)
    for row in summary:
        print(row['system'],row['backend'],row['piece_F_us'],row['L2_F_us'],row['L2_split_E_then_F_us'],
              row['F_extra_pct_vs_cupo'],row['F_mad_us'],row['faster_F_batches_vs_lib'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    summarize(p.parse_args().archive)
