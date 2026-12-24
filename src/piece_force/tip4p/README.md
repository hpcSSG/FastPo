# TIP4P/Ice short-range CUDA path

This opt-in, single-GPU implementation targets the 1.2 nm Prolate split and
1.0–1.2 nm force-switched oxygen LJ model in the H100 TIP4P/Ice benchmark.
The default [CaEwald kernel](../kernel.cu) and its ABI are unchanged.
This solver returns forces only. Use compatible reciprocal forces and
perform virtual-site redistribution after summing both contributions.

## Integration

Include [host.cuh](host.cuh) in a single CUDA translation unit. Build with
CUDA 12.8, C++17, SM90, `--ftz=true --fmad=false`. The two workspaces
may use different streams. The destination contains three planes of signed
fixed-point values at scale 2^32, carried in unsigned 64-bit words. Each
call adds forces using atomics, so clear the destination before the first
producer and synchronize all producers before consuming the sum.

```cpp
piece_force::tip4p::Workspace q, oxygen;
q.setup(3 * nWater, true);
oxygen.setup(nWater, false);
// The host box and device box must encode the same current cell.
q.run(d_HHM, d_Qforce, streamQ, box, d_box);
oxygen.run(d_O, d_Oforce, streamO, box, d_box);
```

Positions use device float3 arrays in nm. Each consecutive H,H,M triple
has charges +0.5897, +0.5897 and −1.1794 e. The O array uses the same
molecule order. Box arrays contain [ax, by, cz, bx, 0, 0] in nm. Use
finite inputs, a reduced box and synchronized workspace lifetimes. Each
workspace owns scratch storage and must be used serially on its stream.
The optional third setup argument `false` selects per-site charge screening
for comparisons.

## Work partition

- [water.cuh](water.cuh) wraps each hydrogen relative to M. The maximum
  H–M displacement is 0.09 nm. The triangle inequality gives a 1.38 nm
  screen for a possible 1.2 nm contact. The final force still tests all
  nine site distances separately. Intramolecular reciprocal corrections
  are applied once for the three unordered site pairs.
- Three Z layers per cell, a half-shell of XY neighbors and an additional
  column at a tilted periodic seam cover all unordered water pairs. HMMA
  screens molecule centers. A compact mask queue distributes candidate
  pairs across 512 threads. Source and target force sums are reused across
  each group of nine site calculations.
- [queue/kernel.cuh](queue/kernel.cuh) handles O–O pairs with a single
  work queue, compact shared storage and 384 threads. It also implements
  the optional atomic-site charge path. Pair increments are rounded at
  2^16, accumulated modulo 2^32 and converted for the 64-bit destination.
  Total site forces must fit in the signed 32-bit intermediate format.

This implementation is specialized for the tested densities and model.
It supports up to 10,000 cells per group, 160 water centers or 112 O
sites per cell, 768 staged water slots and 256 source slots in the
site path. Guards reject unsupported boxes and staging overflow. The final
range check cannot detect every wrapped force sum. Device traps surface
at synchronization. There is no overflow recovery for an incompatible
system. No energy or virial is returned.

## Regression test

From the repository root on an H100, run the following commands.

```sh
nvcc -std=c++17 -O3 -arch=sm_90 --ftz=true --fmad=false src/piece_force/tip4p/tests/check.cu -o check_ice
./check_ice
```

The test checks a double-precision all-pairs reference with three box
tilts, separately wrapped sites, intramolecular exclusions, switching,
periodic boundaries and accumulation into an existing force buffer.
