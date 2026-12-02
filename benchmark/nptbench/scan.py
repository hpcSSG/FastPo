"""Adaptive large-system scans and honest OOM/failure boundaries."""
import bisect
import json
import math
from pathlib import Path
from .scaling import admissible_cells
from .process import run_case
from .profiling import profile_case

def scan(args):
    Path(args.output).mkdir(parents=True,exist_ok=True)
    for scenario in args.scenarios:
        pdb_count = None
        import gzip
        with gzip.open(Path(args.data)/scenario/'input.pdb.gz','rt') as stream:
            pdb_count=sum(line.startswith(('ATOM  ','HETATM')) for line in stream)
        for backend in args.backends:
            candidates=[n for n in admissible_cells(args.max_atoms//pdb_count)
                        if n*pdb_count>=args.start_atoms]
            low_index,high_index=-1,None
            index=0
            reason='max_atoms_limit'
            memory_goal_reached=False
            while index<len(candidates):
                cells=candidates[index]
                result=run_case(args,scenario,backend,cells,'npt')
                if result['status']=='ok':
                    low_index=index
                    if args.profile:
                        profile_case(args,scenario,backend,cells)
                    if args.components:
                        for mode in ('nvt','forces','integrator'):
                            run_case(args,scenario,backend,cells,mode)
                    total_memory=getattr(args,'gpu_memory_mib',0)
                    peak=result.get('peak_gpu_memory_mib_sampled',0)
                    if total_memory and peak>=total_memory*args.near_oom_fraction:
                        memory_goal_reached=True
                        reason='memory_headroom_target'
                        break
                elif result['status']=='gpu_oom':
                    high_index=index
                    if low_index<0:
                        reason='gpu_oom_at_start'
                        break
                else:
                    reason=result['status']
                    break
                if high_index is not None:
                    if high_index-low_index<=1:
                        reason='gpu_oom_bracket'
                        break
                    index=(low_index+high_index)//2
                else:
                    if index==len(candidates)-1:break
                    growth=2.0
                    if total_memory and peak>.25*total_memory:
                        growth=min(growth,1.05*args.near_oom_fraction*total_memory/peak)
                    target=max(cells+1,math.ceil(cells*growth))
                    index=min(len(candidates)-1,bisect.bisect_left(candidates,target))
            low=candidates[low_index] if low_index>=0 else 0
            high=candidates[high_index] if high_index is not None else None
            boundary={'scenario':scenario,'backend':backend,'largest_success_cells':low,
                'first_oom_cells':high,'largest_success_atoms':low*pdb_count,
                'first_oom_atoms':high*pdb_count if high is not None else None,
                'boundary_confirmed':low_index>=0 and high_index is not None and high_index-low_index==1,
                'near_oom_target_reached':memory_goal_reached,
                'near_oom_fraction':getattr(args,'near_oom_fraction',.9),
                'stop_reason':reason,'grid_policy':'balanced integer supercells, aspect <= 2'}
            (Path(args.output)/f'{scenario}-{backend}-boundary.json').write_text(json.dumps(boundary,indent=2))
