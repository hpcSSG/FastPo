# Prefilter candidate and warp counts

Use an explicitly enabled diagnostic build path in the existing OpenMM prefilter. GPU counters measure all ordinary neighbor tiles, screened tiles, candidate slots and valid pair evaluations before/after screening, exact-cutoff survivors before/after, fallback/empty tiles, predicted nonempty warp steps and actual loop iterations. Count only; never use instrumented timing for performance claims.

1. Add CPU tests distinguishing scattered pair removal from uniform empty steps and rejecting inconsistent/false-negative records.
2. Add a CUDA diagnostic helper and conditional host counter reset/readback/JSONL export. Default and normal prefilter builds compile out instrumentation.
3. Build a separate plugin against the pinned upstream source. Run DHFR45/90, compare complete force with same-plugin off, and require repeated counts agree.
4. Audit identities and count invariants, report the covered-path denominator and non-covered paths explicitly, run regression and publish code/results.
