#!/bin/bash
set -eu
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
prefix=${OPENMM_PREFIX:-${CONDA_PREFIX:?Set OPENMM_PREFIX or CONDA_PREFIX}}
g++ -std=c++17 -O3 -shared -fPIC -I"$prefix/include" -I"$cuda/include" \
    jit/openmm_force.cpp -L"$prefix/lib" -L"$prefix/lib/plugins" -L"$cuda/lib64/stubs" \
    -Wl,-rpath,"$prefix/lib:$prefix/lib/plugins" -lOpenMM -lOpenMMCUDA -l:libnvrtc.so.13 -lcuda -o fastpo.so
