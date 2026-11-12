#!/usr/bin/env bash
# Run the FP64, FP32 and mixed (MIX) builds for several grid sizes and collect CSV results.
# Usage:  scripts/run_bench.sh [sizes...]      e.g.  scripts/run_bench.sh 50 100 200 400
# Env:    REPEATS=3  number of timed repetitions per (precision, N)
set -euo pipefail
cd "$(dirname "$0")/.."
make -s

SIZES=("$@"); [ ${#SIZES[@]} -eq 0 ] && SIZES=(50 100 200 400)
REPEATS=${REPEATS:-3}
OUT=results/bench.csv
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s" > "$OUT"
for n in "${SIZES[@]}"; do
  for r in $(seq "$REPEATS"); do
    ./bin/jacobi_fp64 "$n" 0 "$TMP/u64_$n.bin" | tee -a "$OUT"
  done
  for r in $(seq "$REPEATS"); do
    ./bin/jacobi_fp32 "$n" 0 - "$TMP/u64_$n.bin" | tee -a "$OUT"
  done
  for r in $(seq "$REPEATS"); do
    ./bin/jacobi_mixed "$n" 0 - "$TMP/u64_$n.bin" | tee -a "$OUT"
  done
done
echo "Written to $OUT (use the minimum time_s over repetitions)."
