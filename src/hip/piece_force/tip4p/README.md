# HIP TIP4P/Ice short-range forces

This single-GPU port uses the same host interface as the
[CUDA implementation](../../../piece_force/tip4p/README.md). Include
`piece_force/tip4p/host.cuh` from one HIP translation unit with
`-Isrc/hip`. Use one workspace per stream and group. Inputs must be
finite and encode the tested 1.2 nm Prolate and 1.0–1.2 nm oxygen
force-switch model. The solver computes forces only.

The grouped path screens water centers in FP32 out to 1.38 nm and tests
all nine site distances at 1.2 nm. Intramolecular pairs contribute the
reciprocal cancellation only. The oxygen path applies switched LJ. Set
the third argument to `setup` to false to check the independent per-site
charge path. Pair increments use 2^16 rounding and 32-bit modular sums.
Each call adds the signed sum to a 2^32 destination using unsigned
64-bit atomics. Zero the destination before its first producer.

For grouped charges and oxygen, one block visits up to six target cells
in one Z layer. The tilted Y seam can require a fourth X column. The
per-site reference path visits one target cell per block. Each batch
stages the complete source cell and as many targets as fit the row and
mask buffers. The first batch of the central layer also handles the
self triangle and intramolecular corrections. Each 32-bit mask covers
up to 32 source entries independently of the physical wave size.

The grouped path stores 40 bytes per water and computes both hydrogen
positions once per staged image. The dynamic LDS allocations are
32,512 bytes for grouped charges and 10,592 bytes for oxygen.
LDS capacity and queue sizes are checked at compile time. Maximum counts per cell are
160 H,H,M groups, 112 oxygens or 352 individual charge sites. The box
must have at most 10,000 cells, at least 4 × 3 × 3 cells, and only
reduced XY tilt. Each H must be within 0.09 nm of its M site. Device
traps report invalid densities or hydrogen geometry on synchronization.
Final force components must fit the signed intermediate range.

Run the FP64 all-pairs tests, including the dense queue fixture, from
the repository root on a HIP device with 64 KiB LDS.

```sh
hipcc -std=c++17 -O3 -ffp-contract=off src/hip/piece_force/tip4p/tests/check.hip.cpp -o check_ice
./check_ice --dense
```

The test covers positive and negative tilt, individually wrapped sites,
exclusions, switching, isolated molecules, repeated accumulation into a
nonempty buffer and exact net fixed-point force cancellation. The
`--dense` fixtures cover 32-bit mask boundaries, adjacent full water
cells, multi-batch staging and sparse cells at both limiting XY tilts.
