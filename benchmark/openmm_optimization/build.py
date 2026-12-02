"""Reproduce an isolated patched OpenMM 8.4 CUDA plugin without installation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


REVISION='47684368dbbe4185d068be77d32a962059cfc37c'


def main():
    p=argparse.ArgumentParser();p.add_argument('--work',required=True);p.add_argument('--cuda',required=True)
    p.add_argument('--jobs',type=int,default=6);p.add_argument('--with-accum',action='store_true');a=p.parse_args()
    work=Path(a.work).resolve()
    if work.exists() and any(work.iterdir()):raise ValueError('Use a new empty work directory')
    work.mkdir(parents=True,exist_ok=True)
    src=work/'src';build=work/'build';plugins=work/'plugins';here=Path(__file__).resolve().parent
    subprocess.run(['git','clone','--depth','1','--branch','8.4.0','https://github.com/openmm/openmm.git',str(src)],check=True)
    revision=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:raise ValueError('Unexpected upstream revision')
    patches=[here/'openmm.patch']+([here/'target_accum.patch'] if a.with_accum else [])
    for patch in patches:subprocess.run(['git','-C',str(src),'apply',str(patch)],check=True)
    flags={'CMAKE_BUILD_TYPE':'Release','CUDAToolkit_ROOT':a.cuda,'OPENMM_BUILD_CUDA_LIB':'ON',
        'OPENMM_BUILD_OPENCL_LIB':'OFF','OPENMM_BUILD_HIP_LIB':'OFF','OPENMM_BUILD_CPU_LIB':'OFF',
        'OPENMM_BUILD_AMOEBA_PLUGIN':'OFF','OPENMM_BUILD_RPMD_PLUGIN':'OFF','OPENMM_BUILD_DRUDE_PLUGIN':'OFF',
        'OPENMM_BUILD_PME_PLUGIN':'OFF','OPENMM_BUILD_PYTHON_WRAPPERS':'OFF',
        'OPENMM_BUILD_C_AND_FORTRAN_WRAPPERS':'OFF','BUILD_TESTING':'OFF','OPENMM_BUILD_CUDA_TESTS':'OFF'}
    subprocess.run(['cmake','-S',str(src),'-B',str(build),*[f'-D{k}={v}' for k,v in flags.items()]],check=True)
    subprocess.run(['cmake','--build',str(build),'--target','OpenMMCUDA','-j',str(a.jobs)],check=True)
    plugins.mkdir();library=build/'libOpenMMCUDA.so';(plugins/library.name).symlink_to(library)
    metadata={'upstream_revision':revision,'cmake_flags':flags,'cuda_plugin':str(library),
              'plugin_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
              'patches':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in patches}}
    (work/'build-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
