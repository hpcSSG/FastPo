# cuPo prescreen reproduction implementation plan

User requests executable reproduction and comparison with actual cuPo on the established DHFR inputs. Continue in the existing benchmark checkout and feature branch; preserve earlier results.

Capture immutable per-CTA shared input and raw/final masks from the real piece_352 fast path. Reimplement source encoding and target quantization/HMMA/mask filtering in independent CUDA. Compare every mask bit with the actual invocation. A fingerprinted generator extracts the same vendor target-screen region into a separate diagnostic replay module. Vendor PTX remains outside Git.

Rebuilding an independent cell list would repeat the previous input mismatch; timing the full vendor force kernel would compare different operations. Use actual captured candidate state and matched replay boundaries.

Timed boundary: captured cached source features and FP32 target coordinates to per-target raw/final popcounts and hashes; includes staging, target quantization, HMMA and eligibility masks. Excludes cell construction, source feature creation, compact pair queue emission, exact cutoff and force evaluation. Independently re-encode source features and time that preparation separately, without claiming a vendor performance comparison for it.

- [x] Capture snapshot and full masks; require one target launch, all fast commits and unchanged full force output.
- [x] Reproduce source encoding and target-screen masks, including sentinels and padded lanes. Second target iteration is implemented and index-tested but not exercised by actual GPU snapshots; document that limit.
- [x] Validate exact vendor replay and own CUDA against actual masks for DHFR45/90. Reject mismatches.
- [x] Benchmark identical summary output on both replays, alternating order with warmup and repeated CUDA events; retain raw per-run samples, resource attributes and device identity.
- [x] Document measured scope, source/binary/input hashes and limitations; 58 CPU regressions and independent review passed before publication.

Changed vendor PTX, changed tuned kernel variant, general/fallback paths, launch grid mismatch, missing output, bit differences, changed/nonfinite force or external GPU work must reject the comparison.
