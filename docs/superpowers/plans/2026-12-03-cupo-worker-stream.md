# Native cuPo worker stream experiment

User directs implementation from cuPo piece_list_force assembly only, using the existing cell-presorted positions/parameters and exact recovered HMMA screening. Do not use another backend's implementation.

Confirmed contract: uint2 record (target10/chunk4/prefix18 + mask), shared base0x7e00, opposite queue ends for LJ/no-LJ, contiguous pair intervals per512threads, integer2^21 pair gradients and native uint32 reductions. Current complete independent kernel is force-exact but about2.54x slower.

1. CPU test initial rank selection plus streaming across record/target/class boundaries and even/odd counts.
2. Add compile-time variants: baseline, rank-once stream, two-way unrolled stream, optional skip-zero class reservations / warp-class dispatch. Preserve queue, staging, math, ABI and fallback.
3. Validate both large native inputs with zero tolerance, unchanged retained/active pair counts and full Nx3 outputs. Then same-GPU measured native-kernel comparisons with diagnostics off and resource gates.
4. Record exact SASS/PTX anchors, confirmed behavior vs hypotheses, resource changes and negative results. Review, regress and publish.
