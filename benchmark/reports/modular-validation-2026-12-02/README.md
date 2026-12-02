# Module extraction validation (2026-12-02)

This is a functional regression run of the current modular implementation,
separate from the historical four-scenario scale curves.

* Full unittest discovery: **28 passed**, Python3.12 / OpenMM8.4 / plugin0.3.5.
* H100 GPU7, DHFR45 cells /1,060,110 atoms, 2fs, COM1, warmup50, 3x50 steps.
* OpenMM: **5.129 ms/step**, passed initial and batch-end energy gates.
* cuPotential: **2.152 ms/step**, passed the same gates.
* Both cases completed separate Nsight captures and have matching NPT/profile
  fingerprints and all four operator categories plus explicit other.

See `unit-tests.log`, `summary.csv`, per-case JSON and `profiles/`. Raw Nsight
databases are retained outside Git. These two cases validate the new entry-point,
subprocess paths, module fingerprinting, backend construction and trace pipeline;
they do not constitute a new capacity/OOM scan. Historical large-system numerical
failures and timeouts have not been repaired by this structural refactor.
