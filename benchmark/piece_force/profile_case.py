"""Nsight profiler-range workload for the complete real cuPo force pipeline.

No CUDA events or host wall-clock timings are collected. Nsight selects the
piece kernel inside the cudaProfilerStart/Stop range; all APIs run normally.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from dhfr_matched.fixture import read_fixture
from dhfr_matched.cupo_direct import CupoDirect
from dhfr_matched.strict_bench import force_metrics
from cupo_repro.capture_case import sha
from .case import NAMES
from openmm_optimization.sweep import ensure_idle


def main():
    if os.environ.get('FASTPO_PROFILE_PID_FILE'):
        pidfile=Path(os.environ['FASTPO_PROFILE_PID_FILE'])
        temporary=Path(str(pidfile)+'.tmp-'+str(os.getpid()))
        temporary.write_text(str(os.getpid()))
        os.replace(temporary,pidfile)
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--hook', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--engine', choices=['original', 'own'], required=True)
    parser.add_argument('--calls', type=int, default=30)
    parser.add_argument('--tolerance', type=float, default=1e-5)
    args = parser.parse_args()
    if args.calls < 1 or not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error('calls must be positive and tolerance finite and nonnegative')
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    particles, exceptions, reference, constants = read_fixture(args.input)
    backend = CupoDirect(particles, exceptions, constants)
    hook = C.CDLL(args.hook)
    for name in ['fastpo_count_arm', 'fastpo_piece_debug', 'fastpo_piece_measure_events']:
        getattr(hook, name).argtypes = [C.c_int]
        getattr(hook, name).restype = C.c_int
    hook.fastpo_count_reset.argtypes = []
    hook.fastpo_count_reset.restype = C.c_int
    hook.fastpo_count_matches.argtypes = []
    hook.fastpo_count_matches.restype = C.c_uint64
    hook.fastpo_count_read.argtypes = [C.POINTER(C.c_uint64), C.c_uint]
    hook.fastpo_count_read.restype = C.c_int

    def check(code):
        if code:
            raise RuntimeError(f'Native replacement hook error {code}')

    def acceptable(actual, expected):
        metric = force_metrics(actual, expected)
        return bool(actual.shape == expected.shape == (len(particles), 3)
                    and np.isfinite(actual).all() and np.isfinite(metric['nrmse'])
                    and metric['nrmse'] <= args.tolerance)

    armed = False
    def phase(value):
        name=os.environ.get('FASTPO_PROFILE_PHASE_FILE')
        if name:
            temporary=Path(name+'.tmp-'+str(os.getpid()));temporary.write_text(value);os.replace(temporary,name)
    try:
        check(hook.fastpo_piece_measure_events(0))
        # The untouched baseline also establishes cuPo tuning before arming.
        for _ in range(3):
            backend.force()
        original = backend.force()
        diagnostic = None
        diagnostic_matches = None
        accuracy = original
        if args.engine == 'own':
            check(hook.fastpo_count_arm(1)); armed = True
            check(hook.fastpo_piece_debug(1))
            accuracy = backend.force()
            values = (C.c_uint64 * 32)()
            check(hook.fastpo_count_read(values, 32))
            diagnostic_matches = int(hook.fastpo_count_matches())
            diagnostic = {name: int(values[i]) for i, name in enumerate(NAMES)}
            if not (diagnostic_matches == 1 and diagnostic['entry_ctas'] > 0
                    and diagnostic['unsupported_ctas'] == 0
                    and diagnostic['queue_overflow_ctas'] == 0
                    and diagnostic['unsupported_status_bits'] == 0
                    and acceptable(accuracy, original)):
                raise ValueError('Native profiling accuracy/coverage preflight failed')
            check(hook.fastpo_piece_debug(0))
        for _ in range(5):
            backend.execute_force(refresh=True)
        backend._cuda(backend.rt.cudaDeviceSynchronize())
        if armed:
            check(hook.fastpo_count_reset())
        phase('ready');idle_wait=0;deadline=time.monotonic()+1800
        while True:
            try:ensure_idle(os.environ['CUDA_VISIBLE_DEVICES'],{os.getpid()});break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                idle_wait+=1;time.sleep(.25)
        phase('capture')
        backend._cuda(backend.rt.cudaProfilerStart())
        try:
            for _ in range(args.calls):
                backend.execute_force(refresh=True)
            backend._cuda(backend.rt.cudaDeviceSynchronize())
        finally:
            backend._cuda(backend.rt.cudaProfilerStop())
        try:ensure_idle(os.environ['CUDA_VISIBLE_DEVICES'],{os.getpid()})
        except RuntimeError:raise RuntimeError('External GPU process during captured range')
        phase('done')
        captured_matches = int(hook.fastpo_count_matches()) if armed else 0
        timed_status = [0]*32
        if armed:
            timed_values = (C.c_uint64 * 32)()
            check(hook.fastpo_count_read(timed_values, 32))
            timed_status = list(timed_values)
            if timed_status[1] or timed_status[11]:
                raise ValueError('Unsupported native state occurred with instrumentation disabled')
        # This explicit final evaluation is outside the profiler range.
        last = backend.force()
        valid = bool(acceptable(last, original) and acceptable(accuracy, original)
                     and (not armed or captured_matches == args.calls))
        result = dict(
            valid=valid, engine=args.engine, calls=args.calls,
            invocation=sys.argv, profiling='cudaProfilerStart/Stop; no CUDA events',
            profile_api='backend.execute_force(refresh=True)',
            timing_resource_checked=True,idle_wait_polls=idle_wait,
            initial_original_warmup_calls=3, engine_warmup_calls=5,
            atoms=len(particles), force_components=int(last.size), force_shape=list(last.shape),
            fixture_sha256=sha(args.input), hook_sha256=sha(args.hook),
            ptx_sha256=sha(os.environ['CUPO_COUNT_PTX']), backend=backend.metadata,
            matched_launches=captured_matches, expected_matched_launches=args.calls if armed else 0,
            timed_unsupported_ctas=int(timed_status[1]),timed_unsupported_status_bits=int(timed_status[11]),
            diagnostic_matched_launches=diagnostic_matches, diagnostic_counters=diagnostic,
            accuracy_force_error_vs_original_cupo=force_metrics(accuracy, original),
            force_error_vs_original_cupo=force_metrics(last, original),
            force_error_vs_openmm=force_metrics(last, reference),
            original_cupo_error_vs_openmm=force_metrics(original, reference),
            different_force_components=int(np.count_nonzero(last != original)),
            exact_force_equal_original=bool(np.array_equal(last, original)),
            exact_force_equal_openmm=bool(np.array_equal(last, reference)),
            nonfinite_force_components=int(np.count_nonzero(~np.isfinite(last))),
            tolerance=args.tolerance)
        out.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        if not valid:
            np.save(str(out) + '.actual.npy', last)
            np.save(str(out) + '.original.npy', original)
            raise ValueError('Profile workload force/launch validation failed')
    finally:
        if armed:
            check(hook.fastpo_count_arm(0))
        backend.close()


if __name__ == '__main__':
    main()
