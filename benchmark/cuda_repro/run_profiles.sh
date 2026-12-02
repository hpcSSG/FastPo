#!/usr/bin/env bash
set -euo pipefail

# Select an idle GPU explicitly before invoking this script.
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the idle GPU to profile}"
REPRO_ROOT=${REPRO_ROOT:-$PWD}
OUTPUT=${OUTPUT:-$REPRO_ROOT/results}
NCU=${NCU:-/usr/local/cuda-12.8/bin/ncu}
# Use the same owned TMPDIR as concurrent authorized NCU jobs, so the lock
# serializes profiling. Never remove or change permissions of a shared lock.
TMPDIR=${TMPDIR:-$OUTPUT/ncu-tmp}
export TMPDIR
mkdir -p "$OUTPUT" "$TMPDIR"
cd "$REPRO_ROOT"

for spec in split,0,2000000,1.25,128 fused,1,2000000,1.25,128 \
  tiled,2,2000000,1.25,128 dense-fused,1,1000000,.625,256 \
  dense-tiled,2,1000000,.625,64; do
  IFS=, read -r name mode n spacing block <<< "$spec"
  "$NCU" --clock-control none --profile-from-start off \
    --section LaunchStats --section SpeedOfLight --section Occupancy \
    --export "$OUTPUT/ncu-$name" --force-overwrite \
    ./repro --n "$n" --spacing "$spacing" --mode "$mode" \
    --block "$block" --profile > "$OUTPUT/ncu-$name.log" 2>&1
  "$NCU" --import "$OUTPUT/ncu-$name.ncu-rep" --csv --page raw \
    > "$OUTPUT/ncu-$name.csv"
done
