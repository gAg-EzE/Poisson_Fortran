#!/usr/bin/env bash
# OpenACC benchmark. Needs the GPU builds:  make && make acc
# Part 1: correctness. Small grids, default iterations, compared with the CPU FP64 solution (l2_ref).
# Part 2: timing. Large grids, FIXED number of sweeps (ITERS, default 2000; not converged, timing only):
#         CPU serial FP64 vs GPU FP64 vs GPU FP32.
# Usage:  scripts/run_bench_acc.sh [timing sizes...]     default sizes: 500 1000 2000 4000
# Env:    REPEATS=3  ITERS=2000
set -euo pipefail
cd "$(dirname "$0")/.."
make -s && make -s acc

SIZES=("$@"); [ ${#SIZES[@]} -eq 0 ] && SIZES=(500 1000 2000 4000)
REPEATS=${REPEATS:-3}; ITERS=${ITERS:-2000}
OUT=results/bench_acc.csv
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s,time_total_s" > "$OUT"
# the CPU program has no time_total column: repeat time_s so all rows have 10 fields
cpu() { ./bin/jacobi_fp64 "$@" | awk -F, '{print $0","$8}'; }

echo "== Part 1: correctness vs CPU FP64 =="
for n in 100 200; do
  ./bin/jacobi_fp64 "$n" 0 "$TMP/u64_$n.bin" > /dev/null
  ./bin/jacobi_fp64_acc "$n" 0 - "$TMP/u64_$n.bin" | tee -a "$OUT"
  ./bin/jacobi_fp32_acc "$n" 0 - "$TMP/u64_$n.bin" | tee -a "$OUT"
done

echo "== Part 2: timing, $ITERS sweeps =="
for n in "${SIZES[@]}"; do
  for r in $(seq "$REPEATS"); do cpu "$n" "$ITERS" | tee -a "$OUT"; done
  for r in $(seq "$REPEATS"); do ./bin/jacobi_fp64_acc "$n" "$ITERS" | tee -a "$OUT"; done
  for r in $(seq "$REPEATS"); do ./bin/jacobi_fp32_acc "$n" "$ITERS" | tee -a "$OUT"; done
done
echo "Written to $OUT (use the minimum time_s over repetitions)."
