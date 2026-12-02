# Strict direct-space comparison implementation plan

> **For agentic workers:** Use executing-plans for the harness and subagent-driven-development for the independent C API backend.

The existing user-requested comparison needs a complete direct-space operator, not two differently fused pair kernels. The agreed contract is fixed common float32 resident xyz/charge/LJ/exception/box inputs and a newly computed host float64 force array of shape (N,3), in original atom order and kJ/mol/nm. Include real-space Ewald+LJ, periodic reciprocal-exclusion cancellation, unwrapped physical exception replacements, neighbor maintenance and output conversion. Exclude reciprocal mesh, energy, integration, setup device allocation, context setup and parameter upload; per-call host output allocation is included. Caller supplies the same fixed snapshot on every call; no very small performance cases.

- [x] Add `cupo_direct.py`: independent ctypes use of the installed standard Ewald C API; reuse `fixture.py`; refresh cell list per force call; include tuples physical exceptions and fixed64 finish, download and NumPy conversion. Preserve all required device-array lifetimes.
- [x] Add `strict_bench.py`: native NonbondedForce PME group0 with reciprocal group1; cuPo direct C API backend; both return finite original-order float64 (N,3) arrays. Validate all3N components against native exported direct reference; record shape/dtype/hash/configuration, repeated samples and post-warmup force accuracy. API timing includes downloads and binding/host conversion. Collect timings without profiler; separately capture kernel traces with graph node tracing when profiling.
- [x] Base23558 is correctness only; measure1060110/2120220 with60 warmup force calls and60timed calls on same idleGPU3. Report medians andp95 rather than sum medians of kernel groups.
- [x] Independently review physical scope and implementation, run regression, preserve rawsamples and rawtraces, then publish code/report under benchmark/dhfr_matched.

If C API differs from plugin-selected tuning, record the actually selected kernel and do not label new timings as unchanged original-plugin timings. Match Ewald alpha/cutoff and force accuracy before making performance comparisons. Do not replace Ewald with Prolate or a custom-expression evaluator.
