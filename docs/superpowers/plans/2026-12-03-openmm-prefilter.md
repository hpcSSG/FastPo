# OpenMM conservative tensor prefilter

Implement an opt-in prefilter in OpenMM 8.4's ordinary single-periodic-copy neighbor tile path. Keep exact cutoff, exclusions, force formula, energy and force accumulation unchanged. Other paths fall back to native code. Use scalar and HMMA versions of the same conservative integer predicate, with whole-warp fallback on unsafe encoding.

1. Verify source transformation anchors and fail closed on unknown source.
2. Generate a reproducible patch and isolated CUDA plugin; default off.
3. Compare scalar/HMMA masks and exact cutoff near boundaries on GPU.
4. Compare complete force/energy and rebuilt neighbors against the same plugin off, including translated/jittered positions.
5. Measure kernel time on large DHFR fixtures when hardware contention allows. Report limits and regressions explicitly.
6. Review, run CPU regression, commit and publish evidence.
