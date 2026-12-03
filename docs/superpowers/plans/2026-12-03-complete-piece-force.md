# Complete native piece_list_force implementation plan

Continue the authorized CUDA reproduction on the current feature branch. Implement an independent kernel consuming the same nine native arguments as cuPo's CaEwald/orthogonal/force-only piece_352 kernel, rather than requiring captured shared state.

Use native cell metadata to gather translated source and plane data. Reuse the validated HMMA algebra; compact masks into two-ended zero-LJ/LJ queues, distribute pair work by prefix counts, perform strict cutoff and Ewald/LJ force evaluation, and accumulate unsigned modular32 native forces at 2^21 scale. Leave the installed cuPo library unchanged. Its existing finish and physical-exception kernels remain in both complete API comparisons.

- [x] Validate native staging, parameter equations and packed queue semantics.
- [x] Implement fused independent force kernel with explicit unsupported-path diagnostics; queue overflow writes are capacity-gated before publication.
- [x] Replace only the exact native target launch in real DHFR45/90 calls; all N×3 components numerically equal original cuPo, with matching OpenMM-reference error.
- [x] Measure original versus independent full kernel on identical input, with fresh clearing, explicit coverage and sampled external-work rejection. Complete API outputs are validated; no API latency speedup is claimed.
- [x] Improve prefix traversal and target reuse; retain final performance gap rather than claiming parity. Forced queue-limit1 fallback passes both large inputs.
- [x] Complete 63 CPU regressions and independent review, including PID publication/cleanup fix; publish code/results.

This iteration targets the observed fast path and orthogonal CaEwald force-only ABI. Unsupported source/plane capacities, dimensions or flags must fail explicitly, never silently omit work. Queue capacity overflow within supported staging may use a correct independent direct-consumption fallback. General/prolate, energy and virial require separate implementations and must not be claimed.
