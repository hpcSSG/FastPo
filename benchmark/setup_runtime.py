"""Create a private Python launcher for older-glibc Linux hosts."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--compat',required=True,help='Extracted CUDA compat directory containing libcuda.so.1')
    args=p.parse_args()
    env=Path(sys.prefix).resolve()
    compat=Path(args.compat).resolve()
    if not (compat/'libcuda.so.1').exists():
        p.error('libcuda.so.1 not found')
    sysroot=env/'x86_64-conda-linux-gnu/sysroot/lib64'
    loader=sysroot/'ld-linux-x86-64.so.2'
    if not loader.exists(): p.error('Install sysroot_linux-64=2.39 first')
    target=env/'bin/python-cupo'
    shutil.copyfile(Path(sys.executable).resolve(),target)
    target.chmod(0o755)
    subprocess.run([str(env/'bin/patchelf'),'--set-interpreter',str(loader),
        '--force-rpath','--set-rpath',':'.join(map(str,[compat,env/'lib',sysroot])),str(target)],check=True)
    subprocess.run([str(target),'-c','import platform; print(platform.libc_ver())'],check=True)
    print(target)

if __name__=='__main__': main()
