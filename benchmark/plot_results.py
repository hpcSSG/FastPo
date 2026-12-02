"""Scientific scale plots from successful NPT measurements."""
import argparse
import json
from pathlib import Path
from nptbench.validation import matching_measurement


def operator_points(directories,scenario,backend,category):
    """Return chart points only for traces matching complete NPT identity."""
    records=[]
    for directory in directories:
        for file in (Path(directory)/'profiles').glob(f'{scenario}-{backend}-*-operators.json'):
            trace=json.loads(file.read_text())
            name=file.name.removesuffix('-operators.json')
            npt_path=Path(directory)/(name+'-npt.json')
            if not npt_path.exists():continue
            npt=json.loads(npt_path.read_text())
            if not matching_measurement(npt,trace):continue
            value=trace['operator_ms_per_step'].get(category)
            if value is not None and value>0:records.append((npt['atoms'],value))
    return sorted(records)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser()
    p.add_argument('directories',nargs='+')
    p.add_argument('--output',default='figures')
    args=p.parse_args()
    points={}
    for directory in args.directories:
        for file in Path(directory).glob('*-npt.json'):
            row=json.loads(file.read_text())
            if row.get('status')=='ok':
                points.setdefault((row['scenario'],row['backend']),[]).append(row)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    for metric,label,name in [('time','NPT wall time (ms/step)','npt-scale'),
                              ('memory','Sampled peak GPU memory (GiB)','memory-scale')]:
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        for ax,scenario in zip(axes.flat,['1aki','dhfr','bace','apoa1']):
            total_mib=None
            for backend,color in [('openmm','#197c83'),('cupotential','#ce7949')]:
                rows=sorted(points.get((scenario,backend),[]),key=lambda x:x['atoms'])
                if rows:
                    try:total_mib=float(rows[0]['gpu_identity'].split(',')[-1])
                    except (KeyError,ValueError):pass
                x=[r['atoms'] for r in rows]
                y=[r['step']['median_ms'] if metric=='time' else r['peak_gpu_memory_mib_sampled']/1024 for r in rows]
                if rows:ax.plot(x,y,'o-',label=backend,color=color,markersize=4)
            if metric=='memory' and total_mib:
                ax.axhline(.9*total_mib/1024,color='#777777',linestyle='--',linewidth=1,label='90% GPU memory target')
                ax.set_ylim(0,total_mib/1024)
            ax.set(title=scenario.upper(),xlabel='Atoms',ylabel=label,xscale='log')
            if metric=='time':ax.set_yscale('log')
            ax.grid(alpha=.25)
            if ax.lines:ax.legend()
        fig.savefig(out/(name+'.png'),dpi=180)
        fig.savefig(out/(name+'.pdf'))
        plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(12,15),layout='constrained',sharex='row',sharey='row')
    colors={'nonbonded':'#197c83','bonded':'#4b95b5','integrator':'#8576a9','barostat':'#ce7949','other':'#666666'}
    for i,scenario in enumerate(['1aki','dhfr','bace','apoa1']):
        for j,backend in enumerate(['openmm','cupotential']):
            ax=axes[i,j]
            for category,color in colors.items():
                records=operator_points(args.directories,scenario,backend,category)
                if records:ax.plot(*zip(*records),marker='o',markersize=3,color=color,label=category)
            ax.set(title=f'{scenario.upper()} / {backend}',xlabel='Atoms',ylabel='Summed GPU kernel time (ms/step)',xscale='log',yscale='log')
            ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=5,fontsize=10)
    fig.savefig(out/'operator-scale.png',dpi=180)
    fig.savefig(out/'operator-scale.pdf')
    plt.close(fig)

if __name__=='__main__':main()
