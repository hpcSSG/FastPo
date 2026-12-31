# FastPo JIT

This directory contains the standalone CUDA water-force package, native headers,
optional OpenMM adapter, benchmarks and tests. Run the examples from the FastPo
repository root with Python 3.10+, NumPy, SciPy and CuPy with NVRTC on SM80+.

```bash
export PYTHONPATH="$PWD"
FASTPO_TEST_GPU=1 python jit/benchmark/test_half.py -v
FASTPO_TEST_GPU=1 python jit/benchmark/test_jit.py -v
python jit/benchmark/bench_half.py --moving --data benchmark/data-prepared
```

The first two commands use synthetic water systems. The third also requires
OpenMM and prepared input.pdb.gz files under 1aki, dhfr, bace and apoa1.
Run the tests without FASTPO_TEST_GPU to skip CUDA tests.

## Experimental Ewald short-range force

`HalfPlan(model, xyz, box, moving=True, ewald="rational")` opts into a
force-only rational correction. The default `ewald="legacy"` retains the
v0.8 approximation. Other APIs and the OpenMM plugin retain their defaults.
Only use the rational option for Ewald models with alpha between 0.1 and 16
in inverse nm and (alpha times cutoff) squared at most 7. The generator
rejects unsupported inputs, including the Prolate split.

With u = (alpha r)^2, the scalar multiplying the displacement, before
charges, is r^-3 minus alpha^3 times a smooth function of u. The function
equals 4/(3 sqrt(pi)) times 1F1(3/2, 5/2, -u). A degree 4/5 rational
approximation replaces the exponential screening path. JIT specialization
folds powers of alpha into coefficients. Two independent FMA chains, a
reciprocal and an FMA form the correction. Run jit/benchmark/fit_ewald.py
to reproduce the offline fit. Relative screening error can increase near
the cutoff because the final subtraction cancels significant digits.
The FP32 replay changes accumulation only and retains the chosen formula.
This option has not been validated for energy drift over long trajectories.

Run jit/benchmark/profile_ewald.py with the same arguments as profile_layout.py.
It holds geometry and layout fixed for each system and writes ewald.json
and events.csv. Only the water-water GPU kernel changes. The probe in
test_half.py compares the dimensionless screening factor with FP64.

## Optional v0.8 shared layouts

For moving three-site Ewald water, try
`HalfPlan(model, xyz, box, moving=True, shared_layout="auto")`.
The search tunes the layout and launch geometry together, using the full
device pipeline. Read `plan.report["shared_layout"]` and
`plan.report["shared_bytes"]` for the selected layout and dynamic shared
memory per block. The first search compiles more variants than the default.
The cached layout is revalidated on the next initialization.

| Layout | Row bytes | Mask capacity | Source force buffers |
|---|---:|---|---:|
| standard (default) | 48 | power of two | 1 |
| striped (diagnostic only) | 48 | power of two | 2 |
| packed | 40 | exact upper bound | 1 |
| queue_split | 48 | exact upper bound | 2 |
| combined | 40 | exact upper bound | 2 |

Only standard, packed, queue_split and combined participate in auto search.
Nonstandard layouts require the guarded balanced INT32 three-site worker.
Packing removes alignment padding while retaining the ten FP32 fields.
At most one mask is emitted per target and 32-source group. Only the
binary search span is rounded up. Odd lanes write source reactions to a
second stripe displaced by 16 words modulo 32 banks. After synchronization,
the block checks signed overflow while merging the two partial sums. The
existing FP32 replay handles overflow. The extra stripe covers only the
source capacity and does not replicate all target forces.

Use `jit/benchmark/profile_layout.py` with the same inputs as
`profile_accumulation.py`. It fixes launch geometry for each system and
writes layouts.json and events.csv. On H100, combined reduced BACE kernel
time from 72.75 to 67.90 microseconds, but DHFR changed from 31.91 to
32.02 microseconds. These are medians of three 200-launch averages for
the water-water kernel only. The OpenMM plugin keeps its previous layout.

## Guarded shared-memory accumulation

Moving three-site Ewald plans with the balanced INT32 worker default to
`accumulation="compact"`. Override the policy in `HalfPlan` to compare modes.

- `legacy` uses the v0.6 per-site checks.
- `compact` reuses the scaled FP32 components for conversion and range checks.
  Each shared atomic add still returns its old value. The kernel merges signed
  overflow bits locally before setting the shared error flag. A flagged frame
  follows the existing FP32 replay path.
- `skip_zero` also skips the three shared atomics for a source site whose
  quantized reaction vector is zero. This can reduce shared bank conflicts,
  but adds a conditional to the inner loop.

Both new policies require the guarded balanced worker. Other modes retain their
previous defaults. The optional OpenMM adapter is unchanged.

Run `PYTHONPATH=. python jit/benchmark/profile_accumulation.py --frames DIR --trace /path/to/trace.so`
in a fresh checkout or use absolute paths from a fresh output directory.
The benchmark fixes each system's v0.6 H100 launch geometry across policies.
It writes events.csv and accumulation.json. The older profile_balanced.py
explicitly uses the legacy policy for both workers.

## v0.6 H100 results

The [v0.6 measurements](benchmark/h100-v06.csv) cover water-water short-range
forces on fixed TIP3P frames. The original guarded sparse worker and the balanced
worker were tuned separately. Each mean covers 200 CUPTI kernel launches.
The geometric mean speedup over the original worker was 1.25x for water_force
and 1.21x for the device sums including binning and buffer clears. OpenMM times
refer to computeNonbonded alone. Exclusion handling differs between kernels.
These measurements exclude full-system MD, integration and reciprocal space.

The benchmark reads one NPZ per system with arrays x (water, site, xyz in nm),
L (three box lengths), q (charges), sig and eps (oxygen LJ parameters), rc
(cutoff), alpha (Ewald coefficient) and force (intermolecular reference).
Input snapshots and compiled binaries are external. The optional OpenMM
adapter uses its existing worker by default.

## Balanced sparse worker

Moving three-site Ewald plans with guarded INT32 accumulation now use the balanced
worker by default. Pass `balanced=False` to HalfPlan to restore the original worker.
The frozen, FP32, global64, ring and OpenMM adapter paths retain their own defaults.

The quotient and remainder partition gives consecutive lanes the extra pairs. A
clamped binary search locates the first mask and __fns selects the first valid bit.
The worker evaluates the force expression uniformly and selects zero outside the
cutoff before conversion. Absolute FP32 bit comparisons catch the fixed-point limit,
NaNs and infinities. Signed sum checks and FP32 replay remain enabled.

Run `jit/benchmark/profile_balanced.py` with the profile_global64.py arguments.
The two schedules are tuned separately. The output files are balanced.json and
events.csv. Use a separate output directory for each run.

## Experimental warp ring

Select `HalfPlan(model, xyz, box, moving=True, global64=True, warp_ring=True)`.
The sparse worker remains the default. A warp handles up to 32 target waters and
one 32-source group from the HMMA masks. It keeps targets stationary, rotates source
coordinates and reaction forces through all lanes, then merges both sets of partial
forces into shared memory. Inactive lanes take part in rotations. This reproduces
the cyclic exchange in [OpenMM CUDA](https://github.com/openmm/openmm/blob/8.4.0/platforms/cuda/src/kernels/nonbonded.cu#L180-L247)
at molecule granularity. It still uses block-local atomics between tiles.

Run `jit/benchmark/profile_ring.py` with the same arguments as profile_global64.py.
The two workers tune independently. On the four H100 water snapshots only 18 to 20
percent of tile slots contained candidate pairs, and the ring was slower in each case.

## Optional FP32 local and INT64 global water accumulation

Use `HalfPlan(model, xyz, box, moving=True, global64=True)` for standalone water forces.
The default plan and OpenMM plugin keep their previous paths. Schedule tuning is separate
for each mode. Registers and shared memory accumulate in FP32. Each block rounds partial
forces to the nearest multiple of 2^-32 before 64-bit global atomic addition. Local FP32
sums may vary with scheduling. A decode kernel returns the usual FP32 array. The extra
buffer costs eight bytes per force component.

Writeback checks conversion and signed addition even with `guarded=False`. Moving plans
replay overflowing frames in FP32 or switch to FP32 at initialization if all integer
configurations overflow. Inspect `plan.report['global64']` and `plan.report['replays']`.
Private schedule calls bypass replay.

Run `FASTPO_TEST_GPU=1 PYTHONPATH=. python jit/benchmark/test_half.py -v` on SM80 or newer.
Run `PYTHONPATH=. python jit/benchmark/profile_global64.py --frames DIR --trace /path/to/trace.so`
with the four bench_half NPZ frames. Use a fresh directory for events.csv and global64.json.
Device sums include binning, clearing, force and decode, excluding host time and launch gaps.

## Water force API

Use `HalfPlan` to run the native GPU half-shell pipeline. The original directed
`Plan` API remains available below. Both APIs compute intermolecular water-water
site forces only. They leave the MD engines and their force routing unchanged.

```python
import cupy as cp
from jit import openmm_waters, HalfPlan

model, indices = openmm_waters(topology, system)
water = positions_nm[indices]  # NumPy, O,H,H in nm
frozen = HalfPlan(model, water, box_lengths_nm)
forces = frozen.run().get()
print(frozen.report, frozen.measure())
moving = HalfPlan(model, water, box_lengths_nm, moving=True)
frame = cp.ascontiguousarray(cp.asarray(next_positions_nm[indices], dtype=cp.float32))
forces_next = moving.run(frame)  # reused CuPy output, in kJ/(mol nm)
```

### Native components

The native and generated kernels share `piece_force/hmma.cuh`, the Ewald
screening factor in `ewald_screen.cuh`, and the half-shell binning, staging,
mask publisher and balanced worker in `tip4p/water_{tile,worker}.cuh`.
NVRTC receives their contents in the compiled source. The generator selects
the site pairs and emits charge and oxygen LJ expressions. The worker
consumes each unordered molecular pair once and updates both molecules.
The three GPU launches reset cell ranges, bin O centers with relative site
offsets, and compute site forces. Each execution also clears the output.
There is no host CSR. The cell width covers cutoff plus twice the maximum
allowed O-site radius (0.101 nm for SPC/E, 0.097 nm otherwise) plus padding.

### Schedule and validation

The tuner selects a (cell capacity, staged rows, threads) tuple from
(96,512) and (160,768) crossed with 256/384/512 threads. It derives a
power-of-two mask queue large enough for the worst-case record count.
The ranking metric is median CUDA event time for all GPU work including
binning. Source, device, software, box, molecule count, mode and search
space participate in the cache key. Cached schedules are checked again.
Use retune=True when spatial distribution changes materially.

- Fixed input uses signed fixed-point increments at scale 65536 accumulated
  modulo 2^32 in shared memory, then converted to FP32 for global reduction.
  Tile partials must fit the signed range. Before timing, every output site
  is compared to an FP32 pass and selected rows to the independent FP64
  reference. The cross-check is empirical, not a mathematical overflow proof.
  The plan keeps a private coordinate copy and rejects new frames.
- Moving mode now defaults to checked fixed point. Pass guarded=False with
  moving=True to select the v0.2 FP32 implementation. An update must have identical
  shape, order and box and contiguous FP32 storage on the current GPU. Input
  frames must be physical, with no coincident intermolecular sites. Each run
  rebuilds the cells and synchronizes a status word before returning.
  The fixed kernel flags invalid conversions, signed register additions and
  shared atomics. Status bit 8 discards the whole water-force result for a
  clean FP32 replay. If no guarded schedule is valid on the initial frame
  due to overflow, tuning restarts in FP32. Check plan.report for the actual
  mode and replay count. An
  invalid geometry, cell overflow or tile overflow raises ValueError. Create a
  fresh plan for changed box lengths or to search again after a failed update.
  Numerical comparison is performed on the initialization frame only.
- Validated on H100. Requires SM80+ with sufficient opt-in shared memory for
  the chosen schedules and the FP32 check, orthorhombic dimensions supporting
  at least 4 × 3 × 3 cells and up to 10,000 cells total. No implicit fallback
  for unsupported geometries. Use v0.1 for smaller boxes.



## Legacy directed CSR plan (v0.1)

The experimental Python package generates FP32 CUDA code for **intermolecular water-water short-range site forces on one orthorhombic snapshot**. It does not change the existing GROMACS or OpenMM backends. Keep the original engine responsible for solvent-solute and solute-solute interactions, reciprocal space, intramolecular corrections, energy, virial, virtual-site redistribution and integration. Do not add this output to an engine that already computes the same water-water forces.

## API

Use Python 3.10+, NumPy, SciPy, CuPy with NVRTC and an NVIDIA driver. Set PYTHONPATH to the repository root. OpenMM is needed for reading the prepared PDB systems.

```python
from jit import openmm_waters, Plan

# topology and system must refer to the same atom ordering.
model, indices = openmm_waters(topology, system)
plan = Plan(model, positions_nm[indices], box_lengths_nm)
forces = plan.run().get()  # shape [water, site, xyz], kJ/(mol nm)
print(plan.report, plan.measure())
```

The OpenMM adapter verifies O,H,H composition, constraints, site parameters and excluded pairs. It handles a homogeneous three-site water group with fixed PME parameters and unswitched oxygen LJ. The low-level identify function also accepts four-site templates in O,H,H,M order with O-H, O-H, H-H and O-M distances. Supply already constructed M positions. Water.preset accepts TIP3P, SPC/E and TIP4P/Ice. The first two use 0.9 nm Ewald direct forces with tolerance 5e-4. Ice uses the existing 1.2 nm Prolate polynomial and 1.0–1.2 nm oxygen force switch. See model.py for exact parameters. Other water variants, polarizable models and additional custom forces are outside the implemented physics.

## Implementation and limits

- CPU periodic cKDTree generates a directed CSR list from O centers. Each direction accumulates only its own molecule's force in registers. Interactions are evaluated twice to avoid scatter atomics. A warp subgroup reduces each site's force. Coordinates are FP32. All distances use nm.
- The generator folds charges and LJ coefficients and omits inactive interactions. For a measured maximum site radius R about O, the center screen is cutoff + 2R plus numerical padding. Every contact individually checks the physical cutoff. When the screen fits within half the shortest box length, one minimum-image displacement between oxygens can serve every contacting site pair. Otherwise only the per-site wrapping variant is allowed.
- A plan owns a copy of one frame and a reusable output. Build a fresh plan after changing coordinates, box or force field. Copy the output before reusing it if retaining previous values. No moving neighbor list, tilted-cell support or GPU binning is provided. The snapshot API is intended for experiments.
- The tuner tries subgroup widths 4/8/16/32 and blocks of 128/256 threads for each valid image policy. Each candidate must give finite forces and pass the independent FP64 all-pairs reference on all molecules up to 512, otherwise 64 deterministic target molecules by default. Set samples to the water count for exhaustive checking. The normalized L2 threshold is 1e-4 with a norm floor of 1. Component checks use rtol 5e-4 and atol 0.02. A failed candidate is excluded. Unsupported input and a failed search raise errors.
- CuPy handles NVRTC binary caching. Tuning choices under ~/.cache/fastpo-jit are keyed by generated source, device model, compute capability, software versions, molecule count and mean neighbor count. A cached selection is revalidated on the current snapshot. Use retune=True for a new search. Use a separate cache directory if comparing materially different distributions with the same mean.
- Timings use CUDA events for the force kernel only. They exclude data transfer, host CSR construction, validation, compilation and search. Small performance differences may change the optimal schedule.

## Reproduction

Run from the repository root on a supported CUDA system.

```bash
export PYTHONPATH="$PWD"
FASTPO_TEST_GPU=1 python jit/benchmark/test_jit.py -v
python jit/benchmark/bench.py --data benchmark/data-prepared --retune > tuned.jsonl
python jit/benchmark/bench.py --data benchmark/data-prepared > cached.jsonl
```

Omit --data for just the three synthetic periodic water lattices. Without FASTPO_TEST_GPU the five host tests run without CuPy.

### v0.10 model-aware water dispatch

```python
from jit import AutoPlan, Water
plan = AutoPlan(Water.preset("TIP4P/Ice"), xyz_nm, box_nm)
print(plan.report["selected"])
forces = plan.run()  # reused CuPy array in kJ/mol/nm
```

Use host coordinates in O,H,H[,M] order with shape (waters, sites, 3).
The fixed box is [Lx,Ly,Lz] or [Lx,Ly,Lz,xy,0,0] in nm. Pass subsequent
frames to plan.run(device_coords) as contiguous FP32 CuPy arrays. Rebuild
after changing box, device, water count or model. Only intermolecular
water forces before virtual-site redistribution are included.

Construction tunes GPU binning, clearing and force kernels together after
sampled FP64 validation. Setup, host checks and synchronization are outside
the timed region. Three-site Ewald searches fused layouts and screening
functions. Ice Prolate also tries independent M,H,H and oxygen-only LJ
grids writing disjoint sites of the same output, cleared once. M-H must
fit 0.09 nm for the split path. The fused Ice bound is 0.098 nm. Each grid
allows up to 32,000 cells. Geometry and capacity violations raise errors.
Guarded integer overflow during run triggers a full FP32 replay. AutoPlan
tunes on construction without a persistent cache. With the repository root
on PYTHONPATH, run FASTPO_TEST_GPU=1 python jit/benchmark/test_auto.py.

### v0.11 HHM worker

For TIP4P/Ice Prolate, AutoPlan also tries split_hhm. Each thread keeps
target forces in FP32 registers across contacts until the target changes.
For the source it reduces three site contributions before committing each
reaction. Only flushes to shared storage convert to signed Q16.16. The
worker rejects nonfinite and out-of-range conversions and checks the prior
atomic value for signed overflow. A flagged frame is recomputed in FP32.
Rounding each side independently changes the cancellation error compared
with the pairwise integer worker. This is not a bitwise equivalent mode.

The compact charge tile uses 128 rows per cell, 512 slots, 256 threads
and packed 40-byte rows. Larger charge tiles and the v0.10 paths remain
eligible. Inspect plan.report["selected"] and plan.report["replays"].
Rebuild the plan if a moving frame exceeds cell or tile capacity.

### v0.12 oxygen LJ tile

AutoPlan now tests a TIP4P/Ice oxygen-only worker with 128 threads,
96 source rows and 320 total slots alongside the previous 256-thread
worker. Each target emits at most three 32-source masks. The queue
stores 960 records and the binary search keeps its 1024-entry span.
The compact guarded kernel uses 17,424 bytes of dynamic shared memory.
Selection still requires sampled FP64 validation and timing of the full
charge and LJ pipeline. A larger tile remains available at tuning time.
