"""Scientific plots for summed nonbonded work shares and kernel rankings."""
import argparse
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser();p.add_argument('hotspots');p.add_argument('--output',required=True)
    args=p.parse_args();records=json.loads(Path(args.hotspots).read_text());out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    order=['direct_pair','reciprocal','cell_list_update','exclusions','force_unsort','other_nonbonded']
    colors=['#197c83','#4b95b5','#ce7949','#8576a9','#999999','#cccccc']
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');bottom=[0]*len(records)
    for group,color in zip(order,colors):
        values=[next((g['nonbonded_percent'] for g in r['groups'] if g['group']==group),0) for r in records]
        ax.bar(range(len(records)),values,bottom=bottom,label=group,color=color)
        bottom=[a+b for a,b in zip(bottom,values)]
    ax.set_xticks(range(len(records)),[r['scenario'].upper()+'\n'+f'{r["atoms"]/1e6:.2f}M' for r in records])
    ax.set(ylabel='Share of summed nonbonded GPU kernel time (%)',ylim=(0,100))
    fig.legend(loc='outside upper center',ncol=3,fontsize=9)
    fig.savefig(out/'nonbonded-shares.png',dpi=180);fig.savefig(out/'nonbonded-shares.pdf');plt.close(fig)
    chosen=next(r for r in records if r['scenario']=='dhfr' and r['atoms']<1500000)
    rows=chosen['kernels'][:10]
    names=[f'{i+1}. '+r['kernel'].split('(')[0].split('<')[0].removeprefix('void ')
           for i,r in enumerate(rows)]
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    ax.barh(names[::-1],[r['nonbonded_percent'] for r in rows][::-1],color='#197c83')
    ax.set(xlabel='Share of summed nonbonded kernel time (%)',title='DHFR / ~1.06M atoms: individual kernels')
    fig.savefig(out/'kernel-ranking.png',dpi=180);fig.savefig(out/'kernel-ranking.pdf');plt.close(fig)


if __name__=='__main__':main()
