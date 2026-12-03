"""Count one real cuPo piece kernel per force call and verify every force component."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from dhfr_matched.fixture import read_fixture
from dhfr_matched.cupo_direct import CupoDirect
from dhfr_matched.strict_bench import force_metrics
from .instrument import NAMES

def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--hook',required=True);p.add_argument('--output',required=True)
    p.add_argument('--calls',type=int,default=3);p.add_argument('--plain',action='store_true');p.add_argument('--profile',action='store_true');a=p.parse_args()
    particles,exceptions,reference,constants=read_fixture(a.input)
    backend=CupoDirect(particles,exceptions,constants)
    for _ in range(3):backend.force()
    baseline=backend.force();before=force_metrics(baseline,reference)
    hook=C.CDLL(a.hook);hook.fastpo_count_arm.argtypes=[C.c_int];hook.fastpo_count_arm.restype=C.c_int
    hook.fastpo_count_reset.restype=C.c_int;hook.fastpo_count_matches.restype=C.c_uint64;hook.fastpo_count_observed.restype=C.c_uint64
    hook.fastpo_count_read.argtypes=[C.POINTER(C.c_uint64),C.c_uint];hook.fastpo_count_read.restype=C.c_int
    def checked(status):
        if status:raise RuntimeError('Counter driver/JIT error '+str(status))
    checked(hook.fastpo_count_arm(1))
    records=[]
    try:
        for iteration in range(a.calls):
            checked(hook.fastpo_count_reset())
            if a.profile and iteration==0:checked(backend.rt.cudaProfilerStart())
            value=backend.force()
            if a.profile and iteration==0:checked(backend.rt.cudaProfilerStop())
            values=(C.c_uint64*32)();checked(hook.fastpo_count_read(values,32))
            launches=hook.fastpo_count_matches();observed=hook.fastpo_count_observed()
            if launches!=1:raise RuntimeError(f'Coverage failure: matched={launches}, intercepted={observed}')
            error=force_metrics(value,baseline)
            if not np.isfinite(error['nrmse']) or error['nrmse']>1.e-7:raise RuntimeError('Instrumented force mismatch: '+str(error))
            counters={name:int(values[i]) for i,name in enumerate(NAMES)}
            if not a.plain:
                if counters['entry_ctas']==0 or counters['fast_retained']+counters['general_retained']==0:raise ValueError('Empty counters')
                for prefix in ['fast','general']:
                    if counters[prefix+'_retained']!=counters[prefix+'_zero_class']+counters[prefix+'_lj_class']:raise ValueError('Class sums inconsistent')
                    if counters[prefix+'_distance_passes']>counters[prefix+'_retained']:raise ValueError('More distance passes than candidates')
                    if counters[prefix+'_retained']>counters[prefix+'_geometry_owned']:raise ValueError('More filtered than geometric candidates')
            records.append({'iteration':iteration,'matched_launches':int(launches),'intercepted_launches':int(observed),
                            'force_error_vs_original_cupo':error,'different_force_components':int(np.count_nonzero(value!=baseline)),
                            'counters':counters})
    finally:checked(hook.fastpo_count_arm(0))
    final=backend.force();after=force_metrics(final,baseline)
    if after['nrmse']>1.e-7:raise ValueError('Unarmed force changed')
    result={'diagnostic_only':True,'plain_jit_control':a.plain,'atoms':len(particles),'exceptions':len(exceptions),
            'fixture_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),'backend_metadata':backend.metadata,
            'ptx_sha256':hashlib.sha256(Path(os.environ['CUPO_COUNT_PTX']).read_bytes()).hexdigest(),
            'hook_sha256':hashlib.sha256(Path(a.hook).read_bytes()).hexdigest(),'source_reference_error':before,
            'post_unarmed_error':after,'records':records,'force_shape':list(baseline.shape),'force_dtype':str(baseline.dtype)}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True);backend.close()

if __name__=='__main__':main()
