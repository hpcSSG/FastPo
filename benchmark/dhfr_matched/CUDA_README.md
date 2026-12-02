# Matched DHFR CUDA direct-space implementation

`dhfr_pair.cu` reads the shared little-endian DHFR binary contract and compares every force component against its exported OpenMM direct-space reference. It never integrates or changes coordinates. Compile with:

```
/usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo dhfr_pair.cu -o dhfr_pair
CUDA_VISIBLE_DEVICES=3 ./dhfr_pair /path/to/input.bin 0 > result.json
```

Check physical GPU 3 is idle before launching. The device argument is a CUDA-visible ordinal; with the environment above it must be zero. Inputs and compiled executables belong outside version control.

The rectangular cell grid uses `floor(L/cutoff)` independently along each axis and requires at least three cells per axis. CUB radix sorting constructs contiguous cells. Original IDs and unwrapped coordinates survive sorting. Exclusions use sorted per-original-atom CSR adjacency with binary lookup; excluded pairs never enter the regular LJ computation. The direct exception pass applies minimum-image reciprocal cancellation and unwrapped, uncut physical exception forces. Directed traversal gives each force one writer and requires no floating-point atomics.

Six configurations are measured: global per-atom traversal and shared per-cell CTA traversal, each at 64, 128 and 256 threads. Shared CTAs traverse multiple chunks for cells larger than the block. Each performs five warmups and 21 individually recorded CUDA-event samples. JSON preserves raw pair, exception-plus-scatter, and total force times in milliseconds. Initial cell construction is timed separately and is not included in force timings. Validation reports full-component NRMSE, maximum absolute component error, maximum component error divided by `max(1, abs(reference))`, and nonfinite count. No accuracy threshold is silently applied or relaxed.

Physics uses variable particle charge/sigma/epsilon, Lorentz–Berthelot mixing, strict real-space cutoff, erfc PME real-space Coulomb, and physical 1–4 replacements. Computation and force accumulation are float32; reference components are float64 from the common-coordinate export. Single-precision arithmetic and cancellation can affect agreement and must be assessed from the recorded measurements.

Final exact-cutoff fixtures were run on physical GPU 3, the same H100 used for the final vendor profiles. Median event times for the configuration with the smallest median complete-force time:

| Atoms | Configuration | Pair ms | Exception/scatter ms | Complete force ms | Initial cell build ms | Full-reference NRMSE |
|---:|---|---:|---:|---:|---:|---:|
| 23,558 | shared 128 | 1.749280 | 0.025216 | 1.774432 | 0.232800 | 1.239056e-6 |
| 1,060,110 | global 64 | 14.884224 | 0.091456 | 14.975584 | 0.240384 | 2.525562e-6 |
| 2,120,220 | global 256 | 28.663391 | 0.157632 | 28.821760 | 0.531936 | 2.952376e-6 |

Cell build is a single separately measured construction, not a 21-sample median. Independent medians of pair and exception/scatter samples can differ slightly from the median of their totals. All six configurations at each size returned the same forces; every reference component was compared, all output components were finite, and original IDs passed a full bijection check. Maximum absolute component errors were 0.018332, 0.333178, and 0.333741 kJ/mol/nm respectively. Maximum errors scaled by `max(1, abs(reference component))` were 0.002751, 0.014578, and 0.021273.

`cuda-dhfr-{1,45,90}.json` contain final raw samples, complete force validation, fixture SHA256, source/binary hashes, and run identity. `fixture_cuda.json` is a small independent correctness fixture only; its timing arrays are not DHFR performance evidence. A final-source compute-sanitizer memcheck on that fixture reported zero errors.
