# FastPo piece_force

For the XY-tilted TIP4P/Ice Prolate benchmark, use the
[water-specific short-range solver](tip4p/README.md). It has its own
workspace and a CPU-reference GPU regression test.

## General CaEwald entry point

Canonical CUDA implementation of the independent cuPo piece_list_force replacement.
Default: stream1 (FASTPO_QUEUE_CURSOR=3); optional experimental variants remain off.

Files: kernel.cu (native 9-argument entry and scheduling), staging.cuh (cell gathering),
screen.cuh (HMMA prefilter), worker_stream.cuh (streaming consumer), pair_math.cuh (pair math).

Build from repository root on CUDA 12.8 / SM90:

    nvcc -O3 -std=c++17 --ptx -arch=compute_90 --ftz=true --fmad=false --maxrregcount=64 src/piece_force/kernel.cu -o piece-raw.ptx

Benchmark compatibility entry points include these canonical sources. Native symbol binding,
launch interception, fixtures, profiling and validation stay in benchmark/piece_force.
Run the existing worker_build module for bound PTX and the launch hook.

Scope: cuPo 0.3.5 orthorhombic CaEwald force-only piece352 ABI. This is not a standalone
complete molecular dynamics engine: cell-list, prepare/finish and exceptions remain external.
No vendor device instruction bodies are included. Historical results are preserved unchanged.
