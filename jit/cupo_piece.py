"""SM90 CaEwald piece node code generation for the cuPO 0.3.5 benchmark.

Reuses the native cell layout, HMMA filter, dual queues and 32-bit pair ABI.
The graph supplies the physical parameters. No molecular ordering is assumed.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import hashlib
import math
import re
import subprocess
from .half import rational_screen
from .codegen import literal

SOURCE = Path(__file__).resolve().parents[1] / "src" / "piece_force"


@dataclass(frozen=True)
class Layout:
    width: int
    records: int

    def __post_init__(self):
        if self.width not in (352, 416) or self.records not in (2048, 2304):
            raise ValueError("unsupported shared layout")

    @property
    def shared(self):
        return {352: 32256, 416: 39168}[self.width] + self.records * 8


def _change(text, old, new):
    if old not in text:
        raise ValueError("unexpected native source, missing " + old)
    return text.replace(old, new)


def _layout(text, layout):
    # Adjust only the staging, queue and worker sources. The HMMA conversion
    # factor 2048.f and the 10-bit physical index packing must not change.
    if layout.width == 416:
        offsets = {352:416, 384:480, 11776:14336, 17664:21504, 20608:25088,
                   23552:28672, 26496:32256, 29440:35840, 32256:39168}
        text = re.sub(r'\b(?:' + '|'.join(map(str, offsets)) + r')\b',
                      lambda m: str(offsets[int(m.group())]), text)
        for old, new in [('masks)[11]', 'masks)[13]'), ('masks[11]', 'masks[13]'),
                         ('j<11', 'j<13'), ('meta[43+', 'meta[45+'), ('meta[54+', 'meta[58+'),
                         ('meta[57+', 'meta[61+'), ('meta[64],state', 'meta[68],state')]:
            text = _change(text, old, new)
    if layout.records > 2048:
        limit = str(layout.records)
        for old, new in [('QUEUE_LIMIT 2048', 'QUEUE_LIMIT '+limit),
                         ('QUEUE_LIMIT<=2048', 'QUEUE_LIMIT<='+limit),
                         ('2047-', str(layout.records-1)+'-'), ('recordPrefix<2048', 'recordPrefix<'+limit),
                         ('step=1024;step;', 'step=2048;step;')]:
            text = _change(text, old, new)
    return text


def source(layout, symbol, *, split=None, flags=None, rational=False,
           pipeline=False, unroll=False, warp=False, skip=False, resident=False):
    """For static Lib leave split and flags unset. JIT specializes the captured inputs."""
    if not re.fullmatch(r'fastpo_[a-z0-9_]+', symbol):
        raise ValueError("invalid kernel name")
    def read(name):
        return (SOURCE/name).read_text(encoding='utf-8')
    code = read('kernel.cu')
    for name, contents in [('screen.cuh', read('hmma.cuh').rstrip()+'\n\n'), ('staging.cuh', read('staging.cuh')),
                           ('worker_stream.cuh',read('worker_stream.cuh')),
                           ('pair_math.cuh', read('pair_math.cuh').replace('#include "ewald_screen.cuh"',read('ewald_screen.cuh')))]:
        code = _change(code, '#include "'+name+'"', contents)
    code = re.sub(r'^#(?:pragma once|include <(?:cuda_runtime.h|stdint.h)>)\s*$', '', code, flags=re.M)
    code = _layout(code, layout)
    code = _change(code, 'void fastpo_piece_force(', 'void '+symbol+'(')
    if resident:
        # Ensure two 512-thread CTAs fit the register file. Keep the seven
        # neighbor counts scalar when the compiler would put them in a stack.
        code = _change(code, '__launch_bounds__(512)', '__launch_bounds__(512,2)')
        code = _change(code, 'for(int k=0;k<7;k++) {', '#pragma unroll\n                for(int k=0;k<7;k++) {')
    defines = dict(QUEUE_CURSOR=4 if unroll else 3,
                   PIPELINED_RESERVATIONS=int(pipeline), WARP_CLASS_DISPATCH=int(warp),
                   SKIP_EMPTY_RESERVATIONS=int(skip))
    if rational and split is None:
        raise ValueError("screening needs the actual PME split")
    if split is not None:
        rc, alpha = split
        if not (0 < rc < math.inf and 0 < alpha < math.inf and flags is not None):
            raise ValueError("unsupported split")
        preamble = f"    split.cutoff={literal(rc)};split.alpha={literal(alpha)};flags={int(flags)};"
        code = _change(code, '    using namespace piece_force;', '    using namespace piece_force;\n'+preamble)
        if rational:
            if not (0.1 <= alpha <= 16 and (alpha*rc)**2 <= 7):
                raise ValueError("rational Ewald outside validated range")
            code = rational_screen(alpha) + code
            code = _change(code, 'float screened=ewald_screen(ar,alpha,r2);', '')
            code = _change(code, 'ir2*fmaf((a.w*b.w)*ir,screened,lj)',
                           'fmaf(a.w*b.w,screened(r2,ir),ir2*lj)')
    return ''.join(f'#define FASTPO_{k} {v}\n' for k,v in defines.items()) + code


def candidates(width, split, flags):
    """Candidate order is fixed. Selection uses measured complete F requests."""
    layout = Layout(width, 2304 if width == 416 else 2048)
    for approx in (False, True):
        if approx and not (0.1 <= split[1] <= 16 and (split[0]*split[1])**2 <= 7):
            continue
        for tag, opts in [('stream', {}), ('pipe',dict(pipeline=True,skip=True)),
                          ('pair',dict(unroll=True)), ('warp',dict(warp=True,skip=True)),
                          ('resident',dict(resident=True)), ('resident2',dict(resident=True,unroll=True)),
                          ('residentpipe',dict(resident=True,pipeline=True,skip=True))]:
            name = 'fastpo_jit_' + ('rat_' if approx else 'std_') + tag
            yield name, layout, source(layout, name, split=split, flags=flags, rational=approx, **opts)


def compile_jit(code, out, nvrtc):
    """Runtime compiler. CUBIN is local to this experiment and excluded from timing."""
    lib = C.CDLL(str(nvrtc))
    prog = C.c_void_p()
    def check(rc):
        if rc:
            raise RuntimeError(f"NVRTC returned {rc}")
    check(lib.nvrtcCreateProgram(C.byref(prog), code.encode(), b"piece.cu", 0, None, None))
    try:
        opts = [b'--std=c++17',b'--gpu-architecture=sm_90',b'--ftz=true',b'--fmad=false',
                b'--maxrregcount=64']
        err = lib.nvrtcCompileProgram(prog,len(opts),(C.c_char_p*len(opts))(*opts))
        size = C.c_size_t()
        if err:
            check(lib.nvrtcGetProgramLogSize(prog,C.byref(size)))
            log = C.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(prog,log))
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetCUBINSize(prog,C.byref(size)))
        buf = C.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog,buf))
        out.write_bytes(buf.raw)
    finally:
        lib.nvrtcDestroyProgram(C.byref(prog))


def build_lib(directory, nvcc):
    """Build the unmodified worker and an untuned static wider-queue variant."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for width in (352,416):
        for optimized in (False,True):
            name = 'fastpo_lib_opt' if optimized else 'fastpo_lib'
            layout = Layout(width,2304 if optimized and width == 416 else 2048)
            code = source(layout,name,resident=optimized)
            path = directory / (name+'_'+str(width)+'.cu')
            path.write_text('#include <cuda_runtime.h>\n'+code)
            subprocess.run([str(nvcc),'-O3','-std=c++17','--cubin','-arch=sm_90','--ftz=true',
                            '--fmad=false','--maxrregcount=64',str(path),'-o',str(path.with_suffix('.cubin'))],check=True)


def fingerprint(code):
    return hashlib.sha256(code.encode()).hexdigest()
