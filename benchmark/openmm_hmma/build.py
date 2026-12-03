"""Build an isolated OpenMM plugin, leaving installed libraries untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from openmm_optimization.build import REVISION


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    p.add_argument('--cuda', default='/usr/local/cuda-12.8')
    p.add_argument('--clone-from', default='https://github.com/openmm/openmm.git')
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--kernel-patch', help='Optional audited experiment patch after openmm.patch, instead of the current generator')
    a = p.parse_args()
    work = Path(a.work).resolve()
    if work.exists() and any(work.iterdir()):
        raise ValueError('Use a new empty directory')
    work.mkdir(parents=True, exist_ok=True)
    src, build, plugins = (work/x for x in ('src', 'build', 'plugins'))
    run = lambda args: subprocess.run([str(x) for x in args], check=True)
    run(['git', 'clone', '--no-hardlinks', a.clone_from, src])
    run(['git', '-C', src, 'checkout', '--detach', REVISION])
    here = Path(__file__).parent
    base = here.parent/'openmm_optimization/openmm.patch'
    run(['git', '-C', src, 'apply', base.resolve()])
    if a.kernel_patch:
        run(['git','-C',src,'apply',Path(a.kernel_patch).resolve()])
    else:
        from .make_patch import transform
        names = ['platforms/cuda/src/CudaNonbondedUtilities.cpp', 'platforms/cuda/src/kernels/nonbonded.cu']
        changed = transform(*[(src/n).read_text() for n in names])
        for n, value in zip(names, changed):
            (src/n).write_text(value)
    flags = {'CMAKE_BUILD_TYPE':'Release', 'CUDAToolkit_ROOT':a.cuda, 'OPENMM_BUILD_CUDA_LIB':'ON'}
    for key in ('OPENCL_LIB', 'HIP_LIB', 'CPU_LIB', 'AMOEBA_PLUGIN', 'RPMD_PLUGIN', 'DRUDE_PLUGIN',
                'PME_PLUGIN', 'PYTHON_WRAPPERS', 'C_AND_FORTRAN_WRAPPERS', 'CUDA_TESTS'):
        flags['OPENMM_BUILD_'+key] = 'OFF'
    flags['BUILD_TESTING'] = 'OFF'
    run(['cmake', '-S', src, '-B', build, *['-D'+k+'='+v for k,v in flags.items()]])
    run(['cmake', '--build', build, '--target', 'OpenMMCUDA', '-j', a.jobs])
    plugins.mkdir()
    library = build/'libOpenMMCUDA.so'
    (plugins/library.name).symlink_to(library)
    inputs = ([Path(a.kernel_patch).resolve()] if a.kernel_patch else
              [here/x for x in ('make_patch.py','screen.cuh','instrument.py','counts.cuh','compact.py','compact.cuh')])+[base]
    metadata = {'revision':REVISION, 'flags':flags, 'plugin':str(library),
                'plugin_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
                'sources':{str(x.name):hashlib.sha256(x.read_bytes()).hexdigest() for x in inputs}}
    (work/'build-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    main()
