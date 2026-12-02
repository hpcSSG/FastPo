# Environment setup

Validated configuration: Linux x86-64, H100 80GB HBM3, OpenMM8.4.0,
nv-openmm-plugin0.3.5, Python3.12 and CUDA13.4 userspace. Historical measurements
used driver570.211.01 with private CUDA forward-compat615.71.10 libraries and
a private glibc2.39 sysroot on a glibc2.35 host. No system driver was modified.

```bash
conda env create -f environment.yml
conda activate npt-benchmark
```

Install the official plugin package from the
[NVIDIA v0.3.5 release](https://github.com/NVIDIA/cuPotential/releases/tag/v0.3.5):

```bash
curl -fLO https://github.com/NVIDIA/cuPotential/releases/download/v0.3.5/nv-openmm-plugin-0.3.5-py312_0.conda
echo 'c7bf3065af1973fbdc9c6b1ef88fc0ac251c69c50e6d874bd137db519e496542  nv-openmm-plugin-0.3.5-py312_0.conda' | sha256sum -c -
conda install ./nv-openmm-plugin-0.3.5-py312_0.conda
```

The package needs compatible CUDA and glibc userspace. On an older host with
separately installed official CUDA forward-compat libraries, create the private
Python launcher after installing sysroot_linux-64=2.39 and patchelf:

```bash
python setup_runtime.py --compat /path/to/cuda-13.4/compat
python-cupo -c 'import openmm, nv_openmm_plugin; print(openmm.__version__)'
```

Use `python-cupo` instead of `python` for all commands in this setup.
`CONDA_OVERRIDE_CUDA=13.4` was needed for the old driver's conda virtual-package
check, only after actual compatible userspace libraries were installed. This
variable alone does not make an unsupported runtime work. On a compatible newer
host the private launcher may be unnecessary. The environment file alone does
not install the plugin or CUDA forward-compat libraries.

For CPU-only regression checks, Python3.12 with `openmm==8.4.0` and NumPy is
sufficient. Plotting additionally needs matplotlib. The unit suite creates no
GPU simulation context; full backend validation requires an idle CUDA GPU.
