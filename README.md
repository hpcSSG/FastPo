# FastPo
High-Performance Open-Source Implementations Aligned with NVIDIA cuPotential

## Benchmark

The [NPT benchmark](benchmark/README.md) provides a unified OpenMM/cuPotential
interface for four protein scenarios, large-system scaling, numerical checks
and four operator categories. `benchmark/benchmark.py` is a small CLI entry
point importing focused modules from `benchmark/nptbench/`.

See the [historical H100 measurements](benchmark/reports/h100-2026-12-01/REPORT.md)
for measured results and the limits that prevented near-OOM coverage.
