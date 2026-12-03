# Tile-local pair packing and redistribution experiment

Extend the opt-in OpenMM prefilter with compact scheduling. Keep the ordinary singlePeriodicCopy scope, native force expressions, native atom/parameter data, exclusion handling, energy, and fixed64 output. Pack surviving valid pair IDs into a warp-private ushort queue in shared memory. All lanes then gather A/B positions and parameters and evaluate contiguous batches of 32 pairs. Accumulate A/B partial forces in warp-private shared arrays and retain native global tile writeback.

This redistributes pairs within a tile; it does not introduce a global task queue or change between-warp tile assignment. Floating addition order changes, so validate finite Nx3 outputs at relative L2 error <=1e-6 and max-scaled error <=2e-3; compare energy and combined requests at multiple coordinate snapshots. Default off and ordinary HMMA paths remain available.

1. Add failing task-packing tests including sparse, dense, empty and padded masks.
2. Add generated parameter gathers, CUDA queue/accumulation branch, explicit compact mode and optional diagnostic counters.
3. Build isolated plugin and validate small then large DHFR against same-plugin off. Validate scalar/HMMA survivor counts agree with compact valid tasks and measure executed batches.
4. Compare off/HMMA/compact actual GPU body times with diagnostic mode disabled and resource checks. If negative, report it and assess a bounded refinement rather than claiming speedup.
5. Review, regress, archive and commit/push implementation and evidence.
