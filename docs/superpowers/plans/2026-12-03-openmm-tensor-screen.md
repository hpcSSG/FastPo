# OpenMM Tensor Core candidate screening implementation plan

> Execute inline with test-driven-development and verification-before-completion. User explicitly requested implementing the discussed HMMA+mask approach and comparing performance; existing authorization covers isolated development, test host and repository publication.

Goal after explicit user steering: extract only geometric screening and compare OpenMM-style warp screening with original HMMA screening using cuPo-observed parallel/data-access mechanisms.

Architecture: common real-DHFR cell candidates,64-target pieces,352-neighbor batches. Baseline uses OpenMM-style32x32 warp traversal with4CTAs/SM/block256. Piece variants use512 threads/CTA,48640B dynamic shared, HMMA1688, conservative masks, warp-aggregated compaction, and optionally prefix/binary-search/POPC pair-rank workers. Exact outputs use the identical FP32 minimum-image cutoff predicate. Prescreen-only outputs are labeled separately and never ranked as exact masks. Private cuPo matrix encoding/lane scheduling are not fully recovered, so observed mechanisms are matched without claiming exact reproduction.

Constraints: H100, same screening binary/input/output mask dimensions; no force/energy/RSQRT/exp/LJ, no whole-NPT or whole-force timing. No environment library overwrite; reject external GPU work; CUDA event timings only. Earlier integrated force drafts are archived outside the repository and their partial timings are not delivered as final results.

- [x] Derive conservative half-dot/augmented-norm bounds, cutoff/PBC/absolute-coordinate fallback guards.
- [x] Implement scalar, shared-FP32, shuffle-HMMA, packed augmented-HMMA and pair-rank variants; verify actual HMMA in binary SASS.
- [x] Validate full mask equality across real large fixtures, CPU sampled geometry, and seven GPU edge/queue cases. Prescreen masks must contain every exact selected pair.
- [x] Compare1,060,110 and2,120,220 atoms: three independent process repeats,30warmup/100CUDA-event samples per method. Record resources, complete markers, source/binary/input hashes and mask counts.
- [x] Final report/review/regressions and publish benchmark/screening. Negative performance is a valid result.

Ruling: new common cell candidate lists intentionally remove neighbor-builder differences. They are neither private cuPo lists nor OpenMM's optimized native lists, and include directed/self geometry pairs. This limits conclusions to extracted screening on the stated common contract.
