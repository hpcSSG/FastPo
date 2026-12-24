# FastPo KSpace

Experimental GPU reciprocal Coulomb forces for the TIP4P/Ice Prolate split at
1.2 nm. The core library requires CUDA and cuFFT only. It has no cuPO runtime,
OpenMM or GROMACS dependency. It leaves direct interactions, reciprocal
exclusion corrections, energies and the virial to the caller.

Build from the repository root on an H100 with CUDA 12.8.

```sh
cmake -S src/kspace -B build/kspace -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build/kspace -j
ctest --test-dir build/kspace --output-on-failure
```

## Calling the solver

```cpp
#include "kspace.hpp"
// Use one workspace per active stream. The double-height case uses nz = 96.
fastpo::KSpace mesh(125,125,48);
mesh.refresh(d_box,stream); // first use and every box change
mesh.execute(n,d_xyz,d_q,d_force,stride,stream);
cudaStreamSynchronize(stream); // before reading results on the host or releasing buffers
```

Positions are device float3 arrays in nm. Charges are device float arrays in e.
The upper-triangular cell matrix has columns a, b and c. The six floats encode
[ax,by,cz,bx,cx,cy]. Pass finite values and positive diagonal lengths.
The caller clears the output or supplies a previous force. Three signed fixed64
planes with scale 2^32 are stored as unsigned long long, separated by stride
elements, in kJ/(mol nm). For concurrent direct accumulation use compatible
64-bit atomics and prevent any race with output initialization. Both operations
must finish before reading the sum.

## Implementation

1. Convert positions with the inverse box. Default order 4 uses a compact C2
   stencil fitted to public cuPO scalar API samples. If the mesh is divisible by
   5×5×4, group lanes that select the same tile on SM70+ and reserve bin slots
   together. One warp owns each tile. It stages 64 sets of padded 1D weights
   at a time, accumulates two columns per lane in registers and reuses the
   bin storage for 8×8×7 partials. A separate kernel combines periodic halos
   and writes each mesh element once. The grid starts cleared. Particles
   past 192 per tile still deposit directly with atomic adds before merging.
   Other sizes use direct global atomics. Order 6 is an experimental cardinal
   B-spline control. For diagnostics only, charge_grid() exposes the borrowed
   device pointer after spread() and before convolve() on the same stream.
2. Transform with cuFFT R2C. Multiply by the volume-scaled Fourier complement
   and deconvolve both assignment windows. Invert with C2R. Both transforms
   are unnormalized. DC is zero. Use a neutral system for the tested model.
3. Gather potential derivatives in each axis and apply the inverse transpose
   lattice transform. Spread and gather share one weight function.
4. The radial table integrates the derivative of r L(r) from the fitted
   short-range complement. This approximation retains oscillatory tails
   through 2π R |k| < 64. Higher modes are zero. The mesh and cutoff are
   chosen by the caller for each system.
   Bin order and FP32 reductions can vary between launches.

## Validation

The order-4 implementation was tested on XY-tilted TIP4P/Ice boxes with
125×125×48 and 125×125×96 meshes. The six-point option uses a different
window and should be evaluated separately.

The [reciprocal test](tests/smoke.cu) checks periodicity, inversion symmetry,
force accumulation and zero charges. The [spread test](tests/check_spread.cu)
compares every mesh value with a double-precision CPU reference for sparse
and dense tiles, periodic halo overlap, box tilt and repeated assignment.
Both tests run with CTest and require a CUDA GPU.
