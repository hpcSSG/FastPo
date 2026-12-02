# Modular benchmark implementation plan

> Implement inline with executing-plans; request one fresh final code review.

**Goal:** Publish the existing benchmark under FastPo/benchmark with a small
benchmark.py importing focused modules.

**Architecture:** nptbench owns CLI, scenarios, scaling, systems, backend setup,
validation, runtime paths, worker timing, process management, profiling and scans.
Existing script entry points and output semantics remain available.

**Tech stack:** Python 3.12, OpenMM 8.4, cuPotential 0.3.5, unittest, Nsight.

**Spec:** ../../modular-design.md

## Constraints and review focus

Keep physics and numerical gates unchanged. CLI help must work without GPU
packages. Hash all modules. Child processes must run benchmark.py, not a package
module. Preserve profiling worker settings and subprocess timeout cleanup.
Historical performance is not re-labelled as measurements of the new layout.

## Tasks

- [x] Add regressions for lazy imports, module fingerprints and child entry paths;
  observe failures before extracting code.
- [x] Extract responsibilities, update tests to import owning modules, preserve
  the CLI and GPU worker behavior; run unit and remote integration tests.
- [x] Add portable README, prepared fixtures, compact historical reports and CI;
  verify links and exclude credentials/environment/raw trace files.
- [ ] Run million-atom NPT and captured profiling through the new package on both
  backends, request independent review, fix material issues, commit and push.
