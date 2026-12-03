# NPT benchmark

Unified OpenMM / NVIDIA cuPotential benchmark for 1AKI, DHFR, BACE and APOA1.
Start at approximately one million atoms and expand complete periodic systems
toward 90% sampled GPU memory, or refine a real success/OOM bracket.
Numerical failures and timeouts stop a scan and are never counted as GPU OOM.

## Layout

`benchmark.py` is the CLI entry point. It imports the implementation modules:

| Module | Responsibility |
|---|---|
| `nptbench/cli.py` | Arguments, validation, GPU identity |
| `nptbench/scenarios.py` | Four input scenarios and input hashes |
| `nptbench/scaling.py` | Balanced supercells and scale candidates |
| `nptbench/systems.py` | Atom, constraint and force-parameter replication |
| `nptbench/backends.py` | OpenMM/cuPotential forces, integrators and barostats |
| `nptbench/worker.py` | Warmup, synchronized timing and energy checks |
| `nptbench/validation.py` | Energy plausibility, failure status, reuse checks |
| `nptbench/process.py` | Isolated workers, memory sampling, full code fingerprints |
| `nptbench/profiling.py` | Separate Nsight capture and trace summaries |
| `nptbench/scan.py` | Adaptive scaling and boundary records |
| `nptbench/runtime.py` | CUDA library and executable paths |

`prepare.py`, `equilibrate.py`, `profile_case.py`, `trace_summary.py`,
`summarize.py` and `plot_results.py` remain separate utility commands.
CLI help and the scan controller import no NumPy/OpenMM/cuPotential modules.

## Nonbonded kernel profiling and CUDA reproduction

The [isolated screening comparison](screening/REPORT.md) extracts only the
OpenMM-style geometry predicate/warp traversal and compares original HMMA
implementations using cuPo-observed piece/shared/mask mechanisms. Exact cutoff
masks and conservative prescreen masks are validated and reported separately.

The [OpenMM optimization experiment](openmm_optimization/REPORT.md) analyzes
cuPo's parallel/data-access evidence, supplies opt-in OpenMM source patches,
and compares same-build defaults with launch/cache tuning on identical DHFR
inputs. It includes correctness, independent kernel/API timings, NCU counters,
and the negative result from fixed64 target-force write aggregation.

The [matched real-DHFR comparison](dhfr_matched/REPORT.md) uses identical
coordinates, per-particle force-field parameters, exceptions and periodic boxes
for native OpenMM, explicit cuPotential PME, and the CUDA direct-space kernel.
Its [modular entry points](dhfr_matched/README.md) preserve input fingerprints,
full-component force validation and graph-node capture coverage.

The [cuPotential hotspot study](reports/cupo-hotspots-2026-12-02/REPORT.md)
contains per-kernel timing/call distributions, 30 vendor NCU samples covering
SM/memory/DRAM utilization, launch dimensions, registers and shared memory, and
an [independent CUDA/CUB prototype](cuda_repro/README.md) with CPU-reference
checks, fusion/tiling/block-size experiments and sparse/dense cell fixtures.
The timing study finds direct pairs first, reciprocal work second, and the
cell/matrix update chain only about5% of summed nonbonded kernel time.
`analyze_hotspots.py`, `profile_hotspots.py`, `plot_hotspots.py` and the focused
`profiling_tools` modules provide the reproducible analysis/capture interfaces.

## Environment

Python 3.12, OpenMM 8.4, NVIDIA cuPotential OpenMM plugin 0.3.5, and a CUDA GPU.
See [environment setup](docs/environment.md) and `environment.yml`.
CPU tests require OpenMM and NumPy but do not allocate a GPU context.
Nsight Systems is needed only for `--profile`.

```bash
cd benchmark
python benchmark.py --help
python -m unittest discover -s tests -v

# Use the identical prepared inputs supplied in this repository.
python benchmark.py scan --data data-prepared --gpu 0 \
  --backends openmm cupotential --start-atoms 1000000 \
  --warmup 50 --steps 50 --repeats 3 --timeout 600 \
  --profile --resume --output results

python summarize.py results
python plot_results.py results --output figures
```

Without Nsight, omit `--profile`; full NPT wall-time and memory measurements
still run. On the validated machine the profiler executable was
`/usr/local/cuda-12.8/bin/nsys`, currently the default in `profile_case.py`.
For a different installation, use `profile_case.py --nsys /path/to/nsys` for a
standalone capture or update that default before a scan (which changes the
code fingerprint). Do not run other workloads on the selected GPU during timing.

To measure one scenario or backend, use `--scenarios dhfr --backends openmm`.
For a specified complete supercell use
`python benchmark.py worker --scenario dhfr --backend cupotential --cells 45 --gpu 0`.
Use scan mode to persist per-case files and sample worker GPU memory.
`--near-oom-fraction 1` requests actual OOM bracketing; default 0.9 is a memory
headroom target, not a maximum supported atom count. The default safety cap is
200 million atoms and the default timeout is 3600 seconds per case.

## Measurement contract

Both backends use 2 fs, 300 K, 1 bar, mixed precision, Amber14/TIP3P, PME 0.9 nm,
5e-4 tolerance, HBonds/rigid water and 1.5 amu hydrogen mass settings.
COM removal is every step on both backends, or disabled with `--com-frequency 0`.
The tested OpenMM CUDA version did not honor a larger COM removal interval.
The default host thread count is eight to avoid an observed large-system host
partition overflow. Existing `OPENMM_CPU_THREADS` overrides are respected.

`--profile` classifies captured GPU kernels into **nonbonded**, **bonded**,
**integrator**, **barostat**, and an explicit **other** category. Concurrent
streams can overlap, so summed kernel time is not an additive wall-time split.
Force recalculations caused by the barostat remain in their force categories;
barostat timing includes only dedicated barostat kernels. The captured window
also includes batch-boundary energy checks. Full NPT wall time is measured in
a separate unprofiled run.

`--components` optionally runs independent force-group evaluations, force-free
integration, and an NPT-minus-NVT barostat diagnostic. These have different
semantics and must not be added into a stacked NPT wall-time chart.

Initial and batch-end energy must remain within the configured 1% plausibility
guard relative to the common replicated reference. This catches gross failures
but is not a complete force-accuracy certification. Memory is sampled by worker
PID with a 0.2-second wait plus query overhead; short peaks may be missed.
Reuse checks include input/provenance hashes, protocol, runtime packages, GPU
identity, environment settings and all executable `nptbench` module hashes.

## Inputs and measured limits

Prepared snapshots and their provenance are in `data-prepared/`. 1AKI is a newly
solvated **25,131-atom equivalent**, not the original figure's 20,557-atom snapshot.
DHFR/BACE/APOA1 contain 23,558/69,983/92,224 atoms. Complete periodic replication
preserves composition and density; it increases the number of protein copies.
The figure's base atom counts are not the upper limits of the large-scale scan.
Preparation used minimization and short 2000-step NPT relaxation, not production
equilibration. To generate new inputs, run `prepare.py --source /path/to/cuPotential`
then `equilibrate.py`; exact re-solvation is not guaranteed, so use the archived
snapshots for comparisons.

The [historical H100 report](reports/h100-2026-12-01/REPORT.md) contains 28 valid
points and four operator classes. **Near-OOM coverage was not achieved**:
cuPotential failed energy checks around 4.2–4.5 million atoms; OpenMM timed out
or failed energy checks around 34–36 million atoms. These are measured failure
points, not maximum supported sizes. See [backend findings](docs/backend-findings.md).
Historical results predate this module extraction; their original fingerprints
are preserved and are not presented as a new run of this source layout.
The [modular regression run](reports/modular-validation-2026-12-02/README.md)
records 28 passing tests and a new million-atom NPT+trace case for each backend.
Raw Nsight databases, environments and machine-specific operational logs are
not checked into Git. Compact JSON, kernel CSV, summaries and figures are included.
