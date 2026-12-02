"""Capture selected cuPotential kernels with NCU; keep throughput ranking separate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from nptbench.process import run_with_timeout
from profiling_tools.ncu import compact_launches

TARGETS={'pair':'piece_list_force','interpolate':'cuda_force_interpolate',
         'rowsort':'cuda_matrix_rowsort','migrate':'cuda_matrix_migrate',
         'spread':'cuda_charge2grid'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ncu',required=True);p.add_argument('--python',required=True)
    p.add_argument('--benchmark-root',default=str(Path(__file__).resolve().parent))
    p.add_argument('--data',default='data-prepared');p.add_argument('--gpu',type=int,default=7)
    p.add_argument('--scenario',default='dhfr');p.add_argument('--cells',type=int,nargs='+',default=[45,90])
    p.add_argument('--targets',nargs='+',choices=TARGETS,default=list(TARGETS))
    p.add_argument('--launches',type=int,default=3);p.add_argument('--launch-skip',type=int,default=2)
    p.add_argument('--timeout',type=float,default=900)
    p.add_argument('--output',required=True);p.add_argument('--tmpdir',required=True)
    args=p.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    Path(args.tmpdir).mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,TMPDIR=str(Path(args.tmpdir).resolve()))
    root=Path(args.benchmark_root).resolve();data=Path(args.data).resolve()
    gconv=Path(args.python).resolve().parent.parent/'x86_64-conda-linux-gnu/sysroot/lib64/gconv'
    target_env=['LC_ALL=C.UTF-8','LANG=C.UTF-8','PYTHONUTF8=1']
    if gconv.is_dir():target_env.append('GCONV_PATH='+str(gconv))
    metadata=dict(ncu_version=subprocess.check_output([args.ncu,'--version'],text=True),
                  gpu=subprocess.check_output(['nvidia-smi','--id',str(args.gpu),
                      '--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).strip(),
                  replay='kernel',cache_control='all (NCU default)',clock_control='none',
                  sections=['SpeedOfLight','LaunchStats','Occupancy'],launch_skip=args.launch_skip,
                  launches=args.launches,scenario=args.scenario,cells=args.cells,targets=args.targets)
    (out/'capture-policy.json').write_text(json.dumps(metadata,indent=2)+'\n')
    selected=[]
    for cells in args.cells:
        for name in args.targets:
            prefix=out/f'{args.scenario}-{cells}-{name}'
            cmd=[args.ncu,'--profile-from-start','off','--graph-profiling','node','--target-processes','all',
                 '--kernel-name-base','demangled','--kernel-name','regex:.*'+TARGETS[name]+'.*',
                 '--launch-skip',str(args.launch_skip),'--launch-count',str(args.launches),
                 '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy',
                 '--clock-control','none','--force-overwrite','--export',str(prefix),
                 '/usr/bin/env',*target_env,args.python,str(root/'benchmark.py'),'worker',
                 '--data',str(data),'--scenario',args.scenario,'--backend','cupotential',
                 '--cells',str(cells),'--gpu',str(args.gpu),'--profile-cuda','--warmup','50',
                 '--steps','25','--repeats','1']
            with Path(str(prefix)+'.log').open('w') as log:
                run_with_timeout(cmd,args.timeout,env=env,stdout=log,stderr=subprocess.STDOUT)
            with Path(str(prefix)+'.csv').open('w') as stream:
                subprocess.run([args.ncu,'--import',str(prefix)+'.ncu-rep','--csv','--page','raw',
                                '--print-units','base'],stdout=stream,check=True)
            rows=compact_launches(str(prefix)+'.csv')
            if len(rows)!=args.launches:raise RuntimeError('Unexpected NCU capture count for '+str(prefix))
            for row in rows:row.update(scenario=args.scenario,cells=cells,target=name)
            selected+=rows
            (out/'metrics.json').write_text(json.dumps(selected,indent=2)+'\n')
            print(name,cells,rows[0]['sm_util_percent'],rows[0]['dram_util_percent'],flush=True)


if __name__=='__main__':main()
