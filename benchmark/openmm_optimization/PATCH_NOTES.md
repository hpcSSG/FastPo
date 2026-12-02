# Controlled OpenMM CUDA launch tuning

Base: official OpenMM 8.4.0, git revision `47684368dbbe4185d068be77d32a962059cfc37c`.

The patch changes only `platforms/cuda/src/CudaNonbondedUtilities.cpp`. It adds runtime launch controls read when nonbonded utilities are created. Set them before constructing an OpenMM context:

| Environment variable | Accepted values | Unset behavior |
|---|---|---|
| `FASTPO_FORCE_BLOCKS_PER_SM` | integer 1 through 32 | Upstream value 4 |
| `FASTPO_FORCE_BLOCK_SIZE` | 128, 256, or 512 | Upstream capability-dependent 128 or 256 |
| `FASTPO_FORCE_CACHE_CONFIG` | `default`, `l1`, `equal`, or `shared` | No per-kernel override; upstream context preference retained |
| `FASTPO_FORCE_LARGE_BLOCKS` | `auto`, `0`, or `1` | Upstream `numAtoms > 90000` heuristic |

Invalid values raise `OpenMMException` rather than silently selecting a different configuration. The block count is multiplied by the actual CUDA device multiprocessor count. Block sizes remain multiples of the native warp/tile size, and the same size feeds both launch geometry and the `THREAD_BLOCK_SIZE` compile definition. The unset defaults preserve the upstream launch geometry exactly.

`CudaContext::executeKernel` caps the actual grid at its own `numThreadBlocks`: 6 per SM on Hopper, or 4 on compute capability major 6. The accepted block-count range is 1–32, but values above that context cap do not enlarge the grid. On Hopper, sweep 1, 2, 4, and 6 for effective grid changes.

Cache preferences apply only to the generated `computeNonbonded` CUDA function through `cuFuncSetCacheConfig`. `default` makes no API call and inherits the upstream context preference; it does not request `CU_FUNC_CACHE_PREFER_NONE`. Large-block `0` disables the upstream 1024-atom neighbor construction path, allowing its finer-block sorting strategy; `1` enables that path. Both retain normal neighbor-list updates.

No Coulomb/LJ formula, cutoff, exclusions, fixed64 force accumulation, atom mapping, neighbor maintenance, or output conversion is changed. The patch does not remove or weaken any atomic operation. This is an experimental tuning mechanism; performance improvement requires measurements by the parent benchmark harness.

## Data-access audit and candidates

Upstream `CudaContext.cpp` requests `CU_FUNC_CACHE_PREFER_SHARED` for the CUDA context. `CudaNonbondedUtilities.cpp` does not override cache preference for `computeNonbonded`. The modern nonbonded hot path uses warp shuffles for particle exchange and relatively small per-block `atomIndices`/`skipTiles` shared arrays. It loads `posq`, per-particle parameters, and neighbor indices indirectly for each tile and writes both force sides through global fixed64 atomics. Native exclusion tiles and ordinary cutoff tiles retain separate loops.

The cutoff tile loop divides the neighbor tile array into contiguous per-warp ranges. A block-count/size sweep changes the number of independently active tile streams and their shared/register occupancy without changing traversal within each stream. This is the first controlled candidate implemented by the patch.

Two additional candidates were proposed to the parent before implementation:

1. An optional per-kernel cache preference of L1 or equal shared/L1, keeping the upstream setting when unset. This could improve reuse of indirect particle/neighbor loads. Hopper's unified cache, hardware capacity limits, and force-atomic traffic make profiling necessary.
2. An optional neighbor-list-only interleaved tile traversal, retaining all tiles but changing which warps process adjacent entries. This could change cache locality and simultaneous force-atomic contention in either direction. It should follow evidence from the simpler sweep.

The parent authorized candidate 1 and the optional large-neighbor-block override; both are now included. Candidate 2 remains unimplemented. No performance claim follows from comparing aggregate DRAM/L1 counters alone: the algorithms issue different amounts and types of work, and force atomic traffic contributes to the native kernel's memory behavior. The parent reported that both profiled implementations selected a 228 KiB shared-memory configuration while the native kernel used only 1024 bytes of static shared memory; this motivates measuring the cache override rather than assuming that cache configuration alone explains the performance difference.

## Buffer-capacity audit

The native kernel writes its energy at `energyBuffer[blockIdx.x*blockDim.x+threadIdx.x]`. `CudaNonbondedUtilities::getNumEnergyBuffers()` already returns `numForceThreadBlocks*forceThreadBlockSize`, and `CudaContext::initialize()` allocates the maximum of its normal capacity and this nonbonded capacity. Energy-parameter derivative buffers use the same enlarged capacity. Thus increasing the requested launch dimensions also increases these buffers before kernels are initialized; the upstream context grid cap can only reduce actual required capacity. No allocation patch or force-index change is necessary.

## Identity and verification

- Patched C++ source SHA256: `dafb857ac61abe9b890b071f234e75b80a7cdfe8d0c03c574ab6b12e1fb13be1`
- Patch SHA256: `f8738ee25f11d98504434c2d38a1556b64570cf74736ab5e8f586dcec8a33531`
- Remote source diff passed `git diff --check`.
- Build, correctness validation, and GPU profiling are owned by the parent harness; this patch author did not run GPU jobs or compile the source.

Apply `openmm.patch` from the root of the official source checkout. Keep defaults unset for the patched baseline, and record every environment setting with each benchmark result.
