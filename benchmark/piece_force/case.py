"""Validate a same-ABI independent piece kernel inside the real cuPo pipeline."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import numpy as np
from dhfr_matched.fixture import read_fixture
from dhfr_matched.cupo_direct import CupoDirect
from dhfr_matched.strict_bench import force_metrics
from cupo_repro.capture_case import sha

NAMES=['entry_ctas','unsupported_ctas','queue_overflow_ctas','raw_geometry_pairs',
       'retained_pairs','strict_cutoff_passes','nonempty_records','zero_class_pairs',
       'lj_class_pairs','maximum_records','inactive_ctas','unsupported_status_bits',
       'skipped_zero_class_reservations','skipped_lj_class_reservations',
       'worker_initial_searches','worker_record_loads','worker_target_reloads',
       'worker_consumed_candidates','worker_double_iterations','worker_odd_tails',
       'pure_zero_warps','pure_lj_warps','cross_class_warps']


def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--hook',required=True)
    p.add_argument('--output',required=True);p.add_argument('--tolerance',type=float,default=1e-5)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    particles,exceptions,reference,constants=read_fixture(a.input)
    backend=CupoDirect(particles,exceptions,constants)
    for _ in range(3):backend.force()
    original=backend.force()
    hook=C.CDLL(a.hook)
    hook.fastpo_count_arm.argtypes=[C.c_int];hook.fastpo_count_arm.restype=C.c_int
    hook.fastpo_count_matches.restype=C.c_uint64
    hook.fastpo_count_read.argtypes=[C.POINTER(C.c_uint64),C.c_uint];hook.fastpo_count_read.restype=C.c_int
    hook.fastpo_piece_debug.argtypes=[C.c_int];hook.fastpo_piece_debug.restype=C.c_int
    def check(code):
        if code:raise RuntimeError(f'Native replacement CUDA error {code}')
    check(hook.fastpo_count_arm(1));check(hook.fastpo_piece_debug(1))
    try:
        actual=backend.force()
        values=(C.c_uint64*32)();check(hook.fastpo_count_read(values,32))
        launches=int(hook.fastpo_count_matches())
    finally:check(hook.fastpo_count_arm(0))
    restored=backend.force()
    error=force_metrics(actual,original);vs_openmm=force_metrics(actual,reference)
    counts={name:int(values[i]) for i,name in enumerate(NAMES)}
    valid=bool(launches==1 and counts['entry_ctas']>0 and counts['unsupported_ctas']==0
               and np.isfinite(actual).all() and np.isfinite(error['nrmse']) and error['nrmse']<=a.tolerance
               and np.array_equal(restored,original))
    result=dict(valid=valid,atoms=len(particles),fixture_sha256=sha(a.input),
                hook_sha256=sha(a.hook),ptx_sha256=sha(os.environ['CUPO_COUNT_PTX']),
                backend=backend.metadata,matched_launches=launches,counters=counts,
                force_error_vs_original_cupo=error,force_error_vs_openmm=vs_openmm,
                original_cupo_error_vs_openmm=force_metrics(original,reference),
                different_force_components=int(np.count_nonzero(actual!=original)),
                restored_error=force_metrics(restored,original),force_shape=list(actual.shape),
                tolerance=a.tolerance)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if not valid:
        if launches==1:
            np.save(str(out)+'.actual.npy',actual);np.save(str(out)+'.original.npy',original)
        raise ValueError('Native piece replacement rejected; inspect force and counter evidence')
    backend.close()


if __name__=='__main__':main()
