# cuPotential nonbonded hotspot study

User scope: rank nonbonded kernels and calls, check whether pair force and
neighbor rebuilding dominate, collect NCU utilization/resources/launch geometry,
then build and test independent CUDA reproductions and basic optimizations.

Use existing full-window Nsight kernel totals for all4 scenarios at the valid
~1m/~2m scales. Report individual kernels and explicitly defined semantic groups,
per-call time, calls/step and share of nonbonded summed kernel time. Do not confuse
summed concurrent GPU time with wall time or ordinary atom-centric neighbor lists
with cuPotential's cell-matrix update chain.

Use NCU node profiling after warmup, filtered steady-state launches. Collect
SpeedOfLight, LaunchStats and Occupancy, record replay/cache/clock policy and
tool/runtime versions. Preserve raw exports and distinguish observed hardware
metrics from inferred algorithmic explanations. Profile pair force, reciprocal
force interpolation, matrix rowsort/migrate and charge spreading; extend according
to measured rankings. Use only idle GPUs and no global driver/clock changes.

Independent CUDA prototype: synthetic periodic particles, CPU-double reference,
short-range Ewald Coulomb +LJ, sorted-cell construction, separate vs fused force
evaluation and shared-memory tiled evaluation. This does not claim exact Prolate,
vendor packing, fixed-point accumulation, topology exceptions or full NPT parity.
Measure warmed CUDA-event timing, resource use, correctness and slower variants
as well as improvements. Never redistribute vendor proprietary implementation.
