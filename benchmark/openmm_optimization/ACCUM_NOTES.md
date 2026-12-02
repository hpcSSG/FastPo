# Experimental target-side fixed64 aggregation

This is an incremental patch applied **after** `openmm.patch` to official OpenMM 8.4.0, revision `47684368dbbe4185d068be77d32a962059cfc37c`. The isolated remote checkout is `/home/malixian/workspace/FastPo-openmm-opt/openmm-accum-src`. The active baseline/tuning checkout was not modified by this experiment. No build or GPU job was run by the patch author.

Set `FASTPO_FORCE_ACCUMULATE_TARGET=1` before context creation to enable the experiment. Unset or `0` leaves the original compiled kernel path. Other values raise `OpenMMException`. Existing launch/cache/list controls from `openmm.patch` remain available.

## Scope and arithmetic

The ordinary neighbor-list tile loop sets each lane's target atom to `tiles[pos]*32+lane`. The tile producer reserves contiguous output chunks whose entries share the same target block. A warp processes a contiguous subrange of this list, so adjacent tiles can share its target atoms. No assumption is made that all tiles for a block are contiguous globally, or that a warp begins at the first tile for that block.

Enabled kernels retain the original per-tile floating force calculation and **convert each tile's three components to fixed64 before accumulation**. Each lane sums these converted values in three unsigned 64-bit registers. On a target change, it atomically adds the pending sums to the previous target, resets the sums, and begins a new run. It flushes the final run after the ordinary tile loop. Revisited target blocks simply produce additional correct atomic additions.

Unsigned addition and unsigned atomic addition both operate modulo 2^64. Regrouping already-converted values therefore preserves the final fixed64 bits for physical atoms, including negative converted values and modular wraparound. Floating values are never accumulated across tiles before conversion. The patch does not cache positions, translate positions differently, change formulas, or introduce coordinate-dependent shortcuts.

The initial target sentinel is `0xFFFFFFFFu`. Flushes require `target < NUM_ATOMS`; an empty range cannot write, and padded target lanes cannot write. Upstream's ordinary path unconditionally issues target atomics into its padded force buffer; the enabled path omits padded-lane writes, while preserving all physical atom outputs. Neighbor-side atomics are unchanged. The exclusion-tile loop and single-pair loop are unchanged. Energy and derivative calculations and writes are unchanged.

All added state and code are guarded by the conjunction of `FASTPO_FORCE_ACCUMULATE_TARGET`, `INCLUDE_FORCES`, and `USE_NEIGHBOR_LIST`. Energy-only and non-neighbor-list kernels therefore retain their original path even when the environment switch is enabled. With the switch off there are no additional live kernel variables.

## Expected tradeoff to measure

For a run of k ordinary tiles, target writes become three atomics per lane per run instead of three per tile. The three neighbor-side atomics per tile remain. Tiles without repeated adjacent targets gain no atomic-count reduction and still pay enabled-path state/branch overhead. Three 64-bit sums plus a target index increase register demand; register allocation and occupancy must be profiled. No speedup or numerical validation claim is made before the parent builds and runs this alternative.

The sums require six 32-bit register units plus one target-index unit, live across the entire ordinary tile calculation. Relative to the reported 56-register baseline, allocation might land at 64 or a higher granularity after additional branch temporaries; compiler scheduling or spills can make the simple seven-register estimate inaccurate. No coordinates or per-particle parameters were made live across tiles. The flush review found no missing physical-target boundary: each changed target flushes before reset, the final run flushes before single-pair handling, an empty range retains the invalid sentinel, and a warp starting midway through a same-target run independently flushes its correct partial sum.

## Verification completed without GPU execution

- `git diff --check` passed in the alternate tree.
- The macro-off kernel's preprocessed tokens exactly matched the original kernel across eight combinations of neighbor-list, force, and energy flags.
- With the macro on, all six energy-only or non-neighbor-list flag combinations also exactly matched the original preprocessed kernel.
- A CPU modulo-2^64 segment model matched the original per-event update model in 10,000 randomized cases, including empty ranges, changing/revisited targets, padded targets, signed converted values, and overflow.
- These checks do not replace NVRTC compilation, force comparison, energy-only validation, boundary/changed-snapshot testing, or performance measurement by the parent harness.

The executable CPU checks are preserved in `verify_patch.py`. For the complete check, run:

```sh
python3 verify_patch.py --source-root /path/to/official-openmm-checkout \
    --patched-root /path/to/openmm-accum-src
```

The script reads the exact official revision from Git, copies only the two affected files into a temporary directory, applies the actual `openmm.patch` and `target_accum.patch`, optionally byte-compares them with the alternate checkout, and runs a C++ preprocessor without compiling or linking. It also verifies 10,000 random warp-boundary splits in addition to the segment model and prints all patch/source SHA256 identities. Running without `--source-root` checks only the arithmetic model and explicitly reports source verification as not checked. A full invocation against the remote official and alternate checkouts passed with both files byte-identical to the audited hashes.

## Exact identities

| Artifact | SHA256 |
|---|---|
| Incremental `target_accum.patch` | `c994647c761435734f640c454d6f88744e899ce76984d57ae6395f4fd5ffeb98` |
| Alternate `CudaNonbondedUtilities.cpp` | `653a8a3a094fc6009b3364d946ce0258707e72b62ebbe89884e07614574c22f5` |
| Alternate `kernels/nonbonded.cu` | `c2469cace0334e559e9323cb9ba7f56711a63a30598f980cca65ffe552b721e3` |

For a controlled comparison, use this same alternate build with the aggregation switch off and on, holding all other environment settings fixed.
