"""Capture real candidate state, requiring preserved forces and fast-only work."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import numpy as np
from dhfr_matched.fixture import read_fixture
from dhfr_matched.cupo_direct import CupoDirect
from dhfr_matched.strict_bench import force_metrics


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--hook',required=True)
    p.add_argument('--blocks',required=True,type=int);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    particles,exceptions,reference,constants=read_fixture(a.input)
    backend=CupoDirect(particles,exceptions,constants)
    for _ in range(3):backend.force()
    original=backend.force()
    hook=C.CDLL(a.hook)
    hook.fastpo_count_arm.argtypes=[C.c_int];hook.fastpo_count_arm.restype=C.c_int
    hook.fastpo_count_matches.restype=C.c_uint64
    hook.fastpo_repro_allocate.argtypes=[C.c_uint];hook.fastpo_repro_allocate.restype=C.c_int
    hook.fastpo_repro_status.argtypes=[C.POINTER(C.c_uint64)];hook.fastpo_repro_status.restype=C.c_int
    hook.fastpo_repro_save.argtypes=[C.c_int,C.c_char_p];hook.fastpo_repro_save.restype=C.c_int
    def check(value):
        if value:raise RuntimeError(f'Capture CUDA error {value}')
    check(hook.fastpo_count_arm(1))
    try:
        check(hook.fastpo_repro_allocate(a.blocks))
        actual=backend.force()
        if hook.fastpo_count_matches()!=1:raise ValueError('Target launch coverage failure')
        if not np.isfinite(actual).all() or np.count_nonzero(actual!=original):raise ValueError('Capture changed original forces')
        status=(C.c_uint64*4)();check(hook.fastpo_repro_status(status))
        if list(status)!=[a.blocks,0,0,a.blocks]:raise ValueError(f'Unsupported path {list(status)}')
        paths=[str(out)+'.snapshot.bin',str(out)+'.masks.bin']
        for i,path in enumerate(paths):check(hook.fastpo_repro_save(i,path.encode()))
    finally:check(hook.fastpo_count_arm(0))
    final=backend.force()
    if np.count_nonzero(final!=original):raise ValueError('Restored force mismatch')
    result=dict(atoms=len(particles),blocks=a.blocks,fixture_sha256=sha(a.input),
                library=backend.metadata,hook_sha256=sha(a.hook),status=list(status),
                force_error=force_metrics(actual,original),different_force_components=0,
                snapshot=dict(path=paths[0],sha256=sha(paths[0])),
                masks=dict(path=paths[1],sha256=sha(paths[1])))
    Path(str(out)+'.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True);backend.close()


if __name__=='__main__':main()
