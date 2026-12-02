# Modular benchmark design

The existing NPT benchmark is moved into FastPo/benchmark. The user requested
one entry point importing focused Python modules instead of a single large file.
Keep command-line options, physics, energy gates and JSON semantics unchanged.

The entry point imports CLI parsing, worker execution, scan control and runtime
fingerprinting. The nptbench package separates scenarios, periodic systems,
scale selection, backend construction, validation, process isolation, profiling
and timed execution. Imports used by the controller remain standard-library-only.
Fingerprint every executable package module so resume cannot mix old backend
implementations after the split. Resolve subprocess entry points against the
benchmark directory, independently of the current working directory.

Publish code, tests, prepared input fixtures and compact measured results. Keep
raw Nsight databases, conda environments, machine credentials and operational
queue scripts out of Git. Historical measurements remain labelled as pre-refactor
measurements; verify the refactored path separately on both GPU backends.

Preserve the repository README. Work on codex/modular-benchmark, then publish
the reviewed, validated change to the requested repository without rewriting
existing history.
