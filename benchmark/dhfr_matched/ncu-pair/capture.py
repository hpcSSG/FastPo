import os
from pathlib import Path
import subprocess

root=Path('/public-data/malixian/npt-benchmark/dhfr-matched/final')
out=root/'ncu-pair';out.mkdir(exist_ok=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',
    PYTHONPATH='/home/malixian/workspace/FastPo-dhfr-matched/benchmark:/home/malixian/workspace/FastPo-modular/benchmark',
    TMPDIR='/public-data/malixian/npt-benchmark/cupo-hotspots/ncu-tmp',
    GCONV_PATH='/public-data/malixian/npt-benchmark/env/x86_64-conda-linux-gnu/sysroot/lib64/gconv',
    LC_ALL='C.UTF-8',LANG='C.UTF-8',PYTHONUTF8='1')
ncu='/usr/local/cuda-12.8/bin/ncu'
for engine,kernel in [('openmm','computeNonbonded'),('cupo-pme','regex:.*piece_list_force.*')]:
    target=out/engine
    with target.with_suffix('.log').open('w') as log:
        subprocess.run([ncu,'--target-processes','all','--profile-from-start','off',
            '--kernel-name',kernel,'--launch-skip','2','--launch-count','3',
            '--replay-mode','kernel','--cache-control','all','--clock-control','none',
            '--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy',
            '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum',
            '--force-overwrite','--export',str(target),
            '/public-data/malixian/npt-benchmark/env/bin/python-cupo','-m','dhfr_matched.vendor_bench',
            str(root/'dhfr-90.bin'),'--engine',engine,'--profile','--output',str(target)+'.json'],
            env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with target.with_suffix('.csv').open('w') as csv:
        subprocess.run([ncu,'--import',str(target)+'.ncu-rep','--page','raw','--csv',
            '--print-units','base'],stdout=csv,env=env,check=True)
    print('COMPLETED',engine,flush=True)
