# cuPotential hotspot profiling and reproduction plan

**Goal:** Answer the measured hotspot question and validate basic CUDA
optimization experiments with explicit equivalence limits.

**Architecture:** Standalone profiling_tools modules for auditable timing/NCU
analysis; vendor capture commands isolated from throughput measurements;
cuda_repro is an independent CUDA/CUB benchmark with CPU-reference checks.
Spec: ../../cupo-hotspots-design.md. Execute inline; parallel-agent skill assigns
only independent CUDA prototype work while the main agent profiles the vendor.

- [x] Add tested per-kernel/group timing aggregation across valid scenario scales.
- [x] Capture actual NCU metrics/launch/resources for main vendor kernels, solve
  compatibility issues without modifying global driver or clock settings.
- [x] Implement/check independent pair-force and neighbor-structure prototypes,
  compare fusion/tiling/block sizes with correct outputs and event timings.
- [x] Integrate findings, replay/clock/correctness caveats, compact raw artifacts
  and reproducible commands; run regression tests and review before publication.

## Evidence and review

Eight complete timing windows,30 vendor NCU launches, sparse/dense independent
CUDA CPU-reference checks and36 Python regressions passed. Final CUDA code also
passes26 malformed/boundary CLI cases. Independent review found no material
issues; two minor robustness suggestions (NCU unit guard and checked derived
cell arithmetic) were implemented with regression/reproduction checks. Reports
and provenance retain synthetic/vendor numerical differences and negative tiling
results rather than claiming an unmeasured cuPotential speedup.

Review focus: unknown kernels remain visible; call counts refer to captured
windows; aggregate group ranking differs from individual kernel ranking; NCU
replay perturbs timing; no claims of exact cuPotential numerical reproduction.
