"""Shared CLI options, validation and GPU identity discovery."""
import argparse
import math
import os
import subprocess
from .scenarios import SCENARIOS

def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['worker','scan'])
    parser.add_argument('--data',default='data-prepared')
    parser.add_argument('--output',default='results')
    parser.add_argument('--scenario',choices=SCENARIOS,default='dhfr')
    parser.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=list(SCENARIOS))
    parser.add_argument('--backend',choices=['openmm','cupotential'],default='openmm')
    parser.add_argument('--backends',nargs='+',default=['openmm','cupotential'],choices=['openmm','cupotential'])
    parser.add_argument('--cells',type=int,default=8)
    parser.add_argument('--mode',choices=['npt','nvt','forces','integrator'],default='npt')
    parser.add_argument('--minimize',action='store_true',help='200-iteration minimization before warmup')
    parser.add_argument('--profile-cuda',action='store_true',help='Nsight capture of measured integration window only')
    parser.add_argument('--experiment-fingerprint')
    parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--timestep-fs',type=float,default=2.0)
    parser.add_argument('--com-frequency',type=int,choices=(0,1),default=1,help='Common supported COM policy: every step (1), or disabled (0)')
    parser.add_argument('--energy-tolerance',type=float,default=.01,help='Maximum initial energy deviation from extensive periodic reference')
    parser.add_argument('--warmup',type=int,default=50)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--gpu',type=int,default=7)
    parser.add_argument('--start-atoms',type=int,default=1000000)
    parser.add_argument('--max-atoms',type=int,default=200000000)
    parser.add_argument('--near-oom-fraction',type=float,default=.9,help='Stop after a successful case observes this fraction of total GPU memory; use 1 for full OOM search')
    parser.add_argument('--timeout',type=float,default=3600)
    parser.add_argument('--components',action='store_true')
    parser.add_argument('--profile',action='store_true',help='Separate kernel trace and four-operator classification per successful scale')
    parser.add_argument('--resume',action='store_true',help='Reuse successful cases only when input hash and sampling settings match')
    args=parser.parse_args(argv)
    os.environ.setdefault('OPENMM_CPU_THREADS','8')
    if min(args.cells,args.steps,args.repeats,args.start_atoms,args.max_atoms)<=0 or args.warmup<0:
        parser.error('sizes, steps and repeats must be positive; warmup nonnegative')
    if not math.isfinite(args.timestep_fs) or args.timestep_fs<=0:parser.error('timestep must be finite and positive')
    if not math.isfinite(args.energy_tolerance) or args.energy_tolerance<=0:parser.error('energy tolerance must be finite and positive')
    if not 0<args.near_oom_fraction<=1:parser.error('near OOM fraction must be in (0,1]')
    try:
        args.gpu_identity=subprocess.check_output(['nvidia-smi','--id',str(args.gpu),
            '--query-gpu=uuid,driver_version,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
        args.gpu_memory_mib=float(args.gpu_identity.split(',')[-1])
    except (OSError,ValueError,subprocess.SubprocessError):
        args.gpu_identity='unavailable';args.gpu_memory_mib=0
    return args
