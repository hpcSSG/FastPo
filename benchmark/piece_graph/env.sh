#!/bin/bash
set -eu
: "${OPENMM_PREFIX:?OpenMM+cuPO environment}"
: "${REFERENCE:?Path to constrained reference npz files}"
: "${DATA:?Path to prepared inputs}"
: "${CUDA_VISIBLE_DEVICES:?Select one free H100}"
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
export CUDA_HOME=$cuda
py=${PYTHON_CUPO:-$OPENMM_PREFIX/bin/python-cupo}
mkdir -p tmp
export TMPDIR=$PWD/tmp CUDA_CACHE_PATH=$PWD/tmp/nv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 CUPO_PLUGIN_CUDA_GRAPH=1 CUPO_PLUGIN_GRAPH_TRACE=1
export PYTHONPATH=$PWD:$PWD/benchmark
dir=$PWD/benchmark/piece_graph
build() {
 g++ -O3 -std=c++17 -fPIC -shared "$dir/node.cpp" -I"$cuda/include" -L"$cuda/lib64/stubs" -lcuda -ldl -o node.so
 g++ -O3 -std=c++17 -fPIC -shared "$dir/timer.cpp" -I"$OPENMM_PREFIX/include" -L"$OPENMM_PREFIX/lib" -Wl,-rpath,"$OPENMM_PREFIX/lib" -lOpenMM -o timer.so
 g++ -std=c++17 -O2 -fPIC -shared "$dir/activities.cpp" -I"$cuda/include" -I"$cuda/extras/CUPTI/include" -L"$cuda/extras/CUPTI/lib64" -L"$cuda/lib64" -Wl,-rpath,"$cuda/extras/CUPTI/lib64:$cuda/lib64" -lcupti -o trace.so
 "$py" -c 'from jit.cupo_piece import build_lib; import os; build_lib("modules",os.environ["CUDA_HOME"]+"/bin/nvcc")'
}
bench() {
 LD_PRELOAD=$PWD/node.so "$py" -u "$dir/run.py" "$@"
}
