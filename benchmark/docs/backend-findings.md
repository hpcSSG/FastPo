# Observed backend issues

Historical H100 observations; not upstream-confirmed reports.
Prepared inputs are archived under data-prepared.

## OpenMM 8.4 host partition overflow

With the default 192 CPU threads, an 18,094,320-atom 1AKI supercell segfaulted
during NPT, using about 14 GiB GPU memory. Ordinary gdb located the failure in
the thread-pool lambda in CommonUpdateStateDataKernel::getPositions.
The [OpenMM source](https://github.com/openmm/openmm/blob/8.4.0/platforms/common/src/CommonKernels.cpp#L124)
uses the 32-bit product threadIndex*numParticles for partitioning. That product
can exceed INT_MAX at this size and thread count.

CUDA's host pool honors OPENMM_CPU_THREADS. Setting it to 8 allowed the SAME
18,094,320-atom case to complete, with energy about -251,275,611 kJ/mol,
consistent with periodic replication. Both benchmark backends now use 8 host
threads by default. No library binary/source was patched. The default
200-million-atom safety cap is below INT_MAX/8.

Remote evidence:
`<local-run-archive>/segfault-openmm-cpu-gdb.log` and
`<local-run-archive>/stock-threads8.log`.

## cuPotential 0.3.5 extensive-energy failure

Exactly repeated periodic inputs should have approximately extensive initial
potential energy, apart from mesh discretization error. 1AKI's stock reference
is about -348,995 kJ/mol per cell. At 128 cells (3,216,768 atoms), the expected
initial energy is about -44.67 million kJ/mol; the released plugin returned
about -336.04 million kJ/mol, although it ran and produced finite values.
These provisional performance numbers are excluded from the checked report.

Default Prolate/auto convolution, Prolate with CUPO_COMPACT_CONVOLUTION=off,
and the official explicit PME constructor all showed this discrepancy on the
same fixture. It is not confined to compact-convolution selection. A fixed-point
accumulator-range issue is a hypothesis, not a proven kernel-level diagnosis.

The benchmark now checks initial and post-batch potential energy against a
shared stock reference, using a configurable 1% plausibility guard. It reports
numerical_error and stops rather than claiming OOM or valid throughput.
This guard is not a complete force-accuracy certification.

Remote logs: `<local-run-archive>/cupo-cufft-check.log`,
`<local-run-archive>/cupo-pme-check.log`, and
`<local-run-archive>/results/cupotential/*-npt.json`.

Reproduce the rejection (GPU must be free):

```bash
cd benchmark
python-cupo benchmark.py worker \
  --gpu 7 --data data-prepared --scenario 1aki --backend cupotential --cells 128
```

The worker should fail before timing. An upstream correction or a separately
validated backend configuration is needed for a trustworthy cuPotential
near-OOM curve.

## OpenMM large-system multi-step stalls

At roughly 36 million atoms, full NPT windows did not complete within 600 s,
despite only about 35 GiB sampled process GPU memory on an 80 GiB H100. This
is a timeout, not evidence of GPU OOM. Single steps, including a forced first
barostat attempt, completed with plausible energy. A separate native CUDA
12.8/OpenMM 8.4 environment also stalled in multi-step tests; the issue is not
resolved by removing the private CUDA 13.4/glibc runtime.

A diagnostic loop calling step(1) stalled on its 23rd call. GPU utilization was
high while memory-controller utilization and power were low. The responsible
kernel and root cause have not been established. No driver reset was used.
Single-step successes are diagnostics, not substituted performance samples.

The final common-COM APOA1 run showed a separate large-system correctness
failure BEFORE warmup. At 384 cells /35,414,016 atoms, stock OpenMM returned
initial potential1.852923417693314e22 kJ/mol; the replicated reference was
-403,510,843.4979186 kJ/mol. Sampled GPU memory was31,606MiB and total case
time326.4s. The guard correctly rejected this as numerical_error. No kernel-level
root cause has been confirmed; it must not be described as a timeout or OOM.
Evidence: final-apoa1/apoa1-openmm-384-npt.json and its full worker log.

## COM removal policy

The OpenMM 8.4 CUDA trace contained 150 COM-removal kernels for 150 measured
steps when the requested CMMotionRemover frequency was 100. Source inspection
found updateContextState calls the common kernel each step without a frequency
check. cuPotential does honor its configured frequency. To avoid comparing
different work, the final common cohort explicitly requests frequency 1 for
both backends. The interface also supports disabling COM removal on both.
Earlier frequency-100 cohorts remain diagnostic evidence and are excluded
from final comparison plots. This is an observed version-specific behavior,
not a claim about all OpenMM platforms or later versions.
