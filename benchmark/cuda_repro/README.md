# Independent CUDA nonbonded reproduction

This is a standalone, independently written CUDA 12.8 experiment. It reproduces a **class of short-range nonbonded work**, not cuPotential's Prolate implementation, its molecular data, or its numerical results. No vendor source or headers are included. It does not modify the existing benchmark integration.

## Model and variants

Particles occupy a deterministic cubic lattice (default spacing 1.25, controlled by `--spacing`, jitter at most 0.05 per coordinate), with charges alternating ±0.5. The periodic cubic box has edge `ceil(cbrt(N))*spacing`; the final lattice plane can be partially filled. Units are dimensionless. There is one atom type, sigma=0.8, epsilon=0.1, cutoff=2.5, Ewald alpha=0.3, and Coulomb prefactor=1. The cutoff is strict and unshifted.

With displacement `d = minimum_image(ri-rj)` and `r=|d|`, each accepted pair contributes `c*d`, where

```
c_coul = qi*qj * [erfc(alpha*r)/r^3
                  + 2*alpha/sqrt(pi)*exp(-alpha^2*r^2)/r^2]
c_lj   = 24*epsilon * [2*(sigma/r)^12 - (sigma/r)^6]/r^2
```

The cell width is at least the cutoff. A build computes integer keys and original particle IDs, sorts them with preallocated CUB radix-sort workspace, gathers positions in sorted order, and constructs `[start,end)` cell ranges. All force variants traverse the same 27 periodic cells. Self interactions are excluded; each pair is visited in both directions, and each thread writes one float3 force. No atomics are required. Output is in sorted order; the retained ID array maps it back to the input.

Modes:

* `0`: separate Ewald Coulomb and Lennard–Jones traversals, followed by a force-combine kernel.
* `1`: both terms fused into one atom-thread traversal.
* `2`: fused cell-CTA traversal with shared-memory neighbor tiles; all lanes participate in barriers, including inactive atom lanes.

Differences from the vendor workload include synthetic inputs, Ewald instead of the vendor's default Prolate screening, directed/full traversal instead of vendor work packing, and float forces instead of fixed64 accumulation. There are no bonded terms, exclusions, exceptions, reciprocal-space forces, neighbor skins/rebuild policy, molecular topology, integration, pressure/energy accumulation, or multiple LJ types. These timings cannot establish a speedup over cuPotential.

## Build and run

On an otherwise unused selected GPU (record GPU inventory before running), set `REPRO_ROOT` to this source directory and `OUTPUT` to a chosen output directory. Public logs use these portable placeholders; recorded hashes and measurements are unchanged.

```bash
cd "$REPRO_ROOT"
mkdir -p "$OUTPUT"
/usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo \
  -Xptxas=-v repro.cu -o repro 2>compile.log
CUDA_VISIBLE_DEVICES=1 python3 test_cli.py ./repro > "$OUTPUT/cli-negative.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 4096 --validate > "$OUTPUT/validation.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 1000000 --check-scale > "$OUTPUT/check-1000000.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 2000000 --check-scale > "$OUTPUT/check-2000000.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 1000000 --repeats 21 > "$OUTPUT/timing-1000000.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 2000000 --repeats 21 > "$OUTPUT/timing-2000000.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 4096 --spacing .625 --validate > "$OUTPUT/validation-dense.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 1000000 --spacing .625 --check-scale > "$OUTPUT/check-dense-1000000.jsonl"
CUDA_VISIBLE_DEVICES=1 ./repro --n 1000000 --spacing .625 --repeats 21 > "$OUTPUT/timing-dense-1000000.jsonl"
```

No `--use_fast_math` is used. The source uses CUDA's default FMA contraction and single-precision device functions. CUDA 12.8 bundles the required CUB headers. No private Python environment is required. The process exits nonzero on CUDA errors or validation failure. Validation is capped at 8192 particles to avoid accidentally running an enormous quadratic CPU reference. `--mode 0|1|2` restricts timed variants; normal timing still sweeps blocks 64/128/256. `--block` selects the block size for `--profile` only.

`--validate` runs the independent CPU-double O(N²) calculation, checks a permutation of original IDs, monotonic keys, range membership and exact particle coverage, checks all force components are finite, and tests all nine mode/block combinations. Acceptance is NRMSE<=2e-4 and maximum absolute error<=`2e-4*max(1,max_abs_reference_force)`. The absolute bound is scale-aware because the dense fixture has much stronger LJ repulsion. Both the reference scale and absolute bound are recorded for every validation. The sparse fixture retains its original 2e-4 absolute bound. `--check-scale` checks full cell-range coverage and finite forces at scale and compares all nine cases against split block 128; this is an agreement check rather than an independent physical reference.

Unprofiled timings use same-stream CUDA events, five force warmups, three build/total warmups, and 21 samples per case. Every raw event sample is included in JSONL. The separately measured `build_plus_force_median_ms` includes **a complete list rebuild on every iteration**; it is not merely the sum of two reported medians. Initial allocation and input copies are excluded. CUB workspace is reused. This is neither end-to-end simulation time nor an amortized neighbor-rebuild estimate.

CLI numeric options reject missing, malformed, nonfinite and overflowing values; `results/cli-negative.jsonl` records 26 negative cases, all exiting 2. Spacing must exceed 0.1 (twice the maximum per-coordinate jitter) and produce at least three periodic cells per axis. Derived box size must fit finite float range, and the cell count per axis must not exceed 1290, so cubic cell indexing fits an int. Oversized CPU-reference requests reject before allocation.

## Measured results, 2026-12-02

Native CUDA 12.8 on NVIDIA H100 80GB HBM3, GPU 1, driver 570.211.01. No clocks or driver settings were modified. Other users' jobs on other GPUs remained running; node-wide contention is possible. Source/binary hashes, exact compiler/profiler versions, GPU UUID and observed clocks are recorded in `results/environment.txt`; compiler resource reports are in `results/compile.log`.

| N / spacing | build ms | split force ms | fused force ms | tiled force ms | split build+force ms | fused build+force ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000,000 / 1.25 | 0.1121 | 1.5028 (256) | 0.9086 (256) | 6.7569 (64) | 1.6136 (256) | 1.0189 (256) |
| 2,000,000 / 1.25 | 0.1659 | 2.9100 (64) | 1.7599 (64) | 13.3391 (64) | 3.0736 (64) | 1.9218 (64) |
| 1,000,000 / 0.625 | 0.1041 | 11.3236 (256) | 6.9645 (256) | 7.0122 (64) | 11.4244 (256) | 7.0671 (256) |

These are the best median force results per variant among the tested blocks; parenthesized numbers are block sizes. The full block sweep and raw samples are preserved. Fusion is about 1.65x faster for sparse forces and 1.63x for dense forces, and 1.58-1.62x faster including a rebuild. Block-size differences for the atom kernels are small and are not a robust tuning conclusion from this single run.

The shared tile prototype is **slower on the sparse fixture**, by about 7.4-7.6x relative to the fastest fused atom kernel. Its maximum cell occupancy is only eight: few CTA lanes produce forces, while all lanes execute barriers. The dense control (`--spacing .625`, unchanged force parameters and cutoff) has exactly 64 particles per cell at 1m. Tiled block 64 then takes 7.0122ms versus 6.9645ms for fused block 256, within 0.7%; at the same block 64 it is essentially tied with fused 7.0146ms. Tiled block 128 takes 8.0362ms and block 256 takes 12.6755ms. Density therefore strongly changes the shared-memory result. This experiment supports neither a general shared-memory speedup nor a conclusion that tiling is inherently unsuitable.

Sparse 4096 CPU-reference cases all pass: worst NRMSE 4.12e-6 and max absolute error 1.09e-6. Sparse scale checks pass with exact particle coverage, finite forces, worst split-relative NRMSE 8.19e-7 and max absolute error 1.64e-7. Dense 4096 cases all pass: worst NRMSE 2.22e-6, max absolute error 0.00906, and max reference force 789.818 (absolute limit 0.157964). Dense 1m scale checks pass with exact particle coverage, cell occupancy 64, worst split-relative NRMSE 4.81e-7 and max absolute error 0.000855. The dense absolute error is much larger than the sparse error and is reported explicitly. There is no independent quadratic CPU reference at million-particle scale.

## Nsight Compute

Sparse captures use N=2,000,000 and block 128; dense captures use N=1,000,000 and the best observed blocks (fused 256, tiled 64), after five warmups. Only the selected force variant is inside the CUDA profiler range; list building is outside. Commands use `--clock-control none`, LaunchStats, SpeedOfLight and Occupancy. Profiled durations are diagnostics; the table above uses separate unprofiled CUDA-event measurements.

```bash
export REPRO_ROOT OUTPUT CUDA_VISIBLE_DEVICES=1
# Share an owned TMPDIR with other authorized NCU jobs for serialization.
export TMPDIR="$OUTPUT/ncu-tmp"
bash "$REPRO_ROOT/run_profiles.sh"
```

A preexisting `/tmp/nsight-compute-lock` was inaccessible; no shared lock was altered or removed. All final captures use the common owned temporary directory to serialize with the vendor profiler. They were rerun against the final formatted source and guarded CLI, including spacing control. Full binary reports remain outside Git in the chosen `$OUTPUT`; small CSV exports and logs are in `results/`. The initial pre-cleanup source SHA256 was `4022766e55a84233f94316dc50de4e3ea693446b0b89e560808c4f5d8b5e7af1`; the final tested LF source is `0ddc3d2e5d0580d3973302cbbbda5806c6426b862175ab7c3daf8f56ad411ff7`. Only final-source measurements are tabulated here.

| kernel | grid | block | registers/thread | application shared B/CTA | SM % | memory % | DRAM % | achieved occupancy % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coulomb | 15625 | 128 | 40 | 0 | 79.82 | 13.96 | 1.10 | 69.90 |
| LJ | 15625 | 128 | 36 | 0 | 84.19 | 17.13 | 1.34 | 69.45 |
| combine | 15625 | 128 | 18 | 0 | 10.98 | 78.11 | 78.11 | 82.92 |
| fused atom | 15625 | 128 | 39 | 0 | 80.58 | 12.60 | 1.00 | 70.12 |
| fused tile | 250047 | 128 | 46 | 2048 dynamic | 46.75 | 4.93 | 0.11 | 62.29 |
| dense fused atom | 3907 | 256 | 39 | 0 | 82.03 | 11.90 | 0.10 | 68.50 |
| dense fused tile | 15625 | 64 | 46 | 1024 dynamic | 81.49 | 6.47 | 0.08 | 58.54 |

SM is `sm__throughput.avg.pct_of_peak_sustained_elapsed`; memory is `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`; DRAM is `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`; occupancy is `sm__warps_active.avg.pct_of_peak_sustained_active`. Memory is a hierarchy throughput measure and must not be read as DRAM bandwidth or memory-capacity use. NCU also reports 1024 driver-reserved shared bytes per CTA, separate from the application shared bytes above. The atom force kernels show high SM throughput with low DRAM throughput on this reused synthetic cell data; fusion removes a second traversal and force-combine traffic. The dense control shows why the sparse tile result must not be generalized to denser workloads.

`results/ncu-summary.json` extracts these values without replacing the original wide CSV exports (which include a units row); each extracted metric retains its exported unit. `compile.log` reports no force-kernel stack frame or spill loads/stores. Native source and executable used remotely are under `$REPRO_ROOT/`.
