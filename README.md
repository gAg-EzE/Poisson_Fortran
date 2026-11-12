# Mixed-precision Jacobi solver for the 2D Poisson equation (Fortran)

Fortran version of the 2D Poisson problem from my
[poisson2d-hdf5-vtk](https://github.com/<your-username>/poisson2d-hdf5-vtk) project,
used to study what happens when the same stencil kernel runs in **FP64** (double) or **FP32** (single) precision,
and whether a **mixed-precision** scheme can keep the FP64 accuracy while running most of the work in FP32.

## Problem

-Δu = f on (0,1)², u = 0 on the boundary, f(x,y) = sin(2πx) sin(2πy), exact solution u = f / (8π²).
5-point stencil on N×N interior nodes (h = 1/(N+1)), Jacobi iteration. Error = discrete L2 norm h‖U − U_exact‖₂,
the same definition as the Python version, so the FP64 results can be checked against it.

## Three builds

| Build | Source | What it does |
|---|---|---|
| `jacobi_fp64` | `src/jacobi_poisson.F90` | Everything in double precision (reference). |
| `jacobi_fp32` | `src/jacobi_poisson.F90` `-DFP32` | Everything in single precision. Same source, precision chosen at compile time. |
| `jacobi_mixed` | `src/jacobi_mixed.F90` | Iterative refinement (defect correction): the solution and the residual stay in FP64; the sweeps that solve for the correction run in FP32. |

**Mixed scheme.** Each cycle computes the residual r = h²f − Au in FP64, rescales it by s = max|r| so the FP32 data are O(1),
performs `inner` FP32 Jacobi sweeps on A c = r/s starting from c = 0, then updates u ← u + s·c in FP64.
Since the correction is rescaled at every cycle, FP32 rounding is relative to the shrinking correction and not to u,
so the single-precision stall disappears. In exact arithmetic this is the same iteration as plain Jacobi
(same number of sweeps); the FP64 residual costs about one sweep per `inner` sweeps.

All builds run the **same fixed number of sweeps** (default 8(N+1)²; the mixed build rounds up to whole cycles),
so timings compare the cost per sweep. The error is always computed in FP64. Besides the error against the exact solution,
FP32 and mixed runs report their **distance to the FP64 solution** (`l2_ref`), which separates the rounding effect from
the discretisation error. No `-ffast-math`: it would let the compiler reorder floating-point operations and blur the comparison.

## Build and run

```bash
make                                   # bin/jacobi_fp64, bin/jacobi_fp32, bin/jacobi_mixed (gfortran)
./bin/jacobi_fp64 100                  # N = 100
scripts/run_bench.sh 50 100 200 400    # full comparison -> results/bench.csv
```

`./bin/jacobi_fp64 [N] [iterations] [out_file] [ref_file]` (same for `jacobi_fp32`; `jacobi_mixed` adds `[inner]`, default 500)
prints one CSV line: `precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s`.
For N = 400 each FP64 run takes a few minutes; lower `REPEATS` (default 3) if needed.

## Results on CPU (laptop)

Intel Core i7-1260P, GNU Fortran 13.3.0, `-O3 -march=native`, one core. Minimum time over 3 repetitions, one single run of
`scripts/run_bench.sh` (`results/bench.csv`). `l2_ref` is the distance to the FP64 solution.

| N | L2 error FP64 | L2 error FP32 | FP32 vs FP64 (`l2_ref`) | MIX vs FP64 (`l2_ref`) | Time FP64 (s) | Time FP32 (s) | Time MIX (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 8.02e-6 | 8.00e-6 | 1.6e-8 | 3.3e-17 | 0.0173 | 0.0094 | 0.0120 |
| 100 | 2.04e-6 | 1.98e-6 | 6.3e-8 | 1.2e-16 | 0.2503 | 0.1397 | 0.1447 |
| 200 | 5.16e-7 | 2.64e-7 | 2.5e-7 | 4.7e-16 | 4.526 | 2.223 | 2.341 |
| 400 | 1.30e-7 | 9.19e-7 | 1.05e-6 | 1.9e-15 | 111.0 | 50.7 | 49.2 |

## How to read the results

- **FP32 accuracy.** The FP32 solution drifts away from the FP64 one as N grows (about ×4 per doubling of N: Jacobi needs
  O(N²) sweeps and rounding accumulates), while the discretisation error shrinks by ×4. Past N ≈ 250 the rounding error dominates:
  at N = 400 the FP32 error is larger than at N = 200, so refining the mesh makes the result worse.
- The error against the exact solution can look *smaller* in FP32 than in FP64 (N = 200 here). This is not better accuracy:
  the iteration stalls before reaching the discrete solution, which happens to be closer to the exact one. This is why `l2_ref` is reported.
- **Speed-up.** A stencil sweep is limited by data movement, so FP32 (half the bytes, twice the SIMD width) gives roughly 2×.
  The speed-up can exceed 2× when the FP64 working set no longer fits in a cache level where the FP32 one still fits.
- **Mixed variant.** The goal is the FP64 solution at a cost close to FP32. Compare `l2_ref` (should be at rounding level of FP64)
  and the time against the two other builds. Too small a value of `inner` makes the FP64 residual a visible overhead.

## OpenACC port (GPU)

`src/jacobi_acc.F90` is the same Jacobi kernel with OpenACC directives (`!$acc parallel loop collapse(2)`).
Precision is again a compile-time switch (`-DFP32`).

- **Data strategy.** `a`, `b` and `g` are copied to the GPU once (`!$acc data`) and stay there for all sweeps;
  results are copied back once at the end. Nothing moves between host and device inside the loop.
- **Two timings.** `time_s` is the sweep loop only; `time_total_s` also includes the host/device transfers.
  The device start-up is excluded from both.
- **Correctness.** The GPU runs are compared with the CPU FP64 solution (`l2_ref`), as for the other builds.
  On the CPU fallback (gfortran, no GPU) the FP64 port reproduces the CPU FP64 solution exactly (`l2_ref = 0`) and the FP32 port
  reproduces the CPU FP32 one.

```bash
make acc                               # nvfortran -fast -acc ... (NVIDIA HPC SDK + NVIDIA GPU)
scripts/run_bench_acc.sh               # correctness (N = 100, 200) + timing (N = 500 ... 4000, 2000 sweeps)
# no GPU? check the logic on the CPU (not a performance test):
make acc ACC_FC=gfortran ACC_FLAGS="-O3 -march=native -cpp -fopenacc -J bin"
```

Timing runs use a fixed 2000 sweeps (not converged): the point is the cost per sweep on grids large enough to feed a GPU.

### GPU results

Kaggle notebook, NVIDIA Tesla T4 (one of the two T4 was used), driver 580.178.04 (CUDA 13.0), `nvfortran 26.9-0`
(`-fast -acc`). The CPU baseline is **one core of the Kaggle machine** (gfortran, `-O3 -march=native`), not the laptop:
the two machines are not compared with each other. 2000 sweeps (not converged: timing only), minimum over 3 repetitions.

Correctness (default number of sweeps, distance `l2_ref` to the CPU FP64 solution):

| N | GPU FP64 | GPU FP32 |
|---:|---:|---:|
| 100 | 1.5e-17 | 6.7e-8 |
| 200 | 9.1e-18 | 2.4e-7 |

Timing:

| N | CPU FP64, 1 core (s) | GPU FP64 loop (s) | GPU FP32 loop (s) | GPU FP64 total (s) | Speed-up FP64 | Speed-up FP32 | FP32 / FP64 on GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.522 | 0.0771 | 0.0417 | 0.0804 | 6.8 | 12.5 | 1.85 |
| 1000 | 2.394 | 0.2228 | 0.1248 | 0.2331 | 10.7 | 19.2 | 1.79 |
| 2000 | 16.11 | 0.8177 | 0.4291 | 0.8549 | 19.7 | 37.5 | 1.91 |
| 4000 | 67.50 | 3.184 | 1.651 | 3.332 | 21.2 | 40.9 | 1.93 |

Speed-ups are relative to the FP64 CPU on one core. "Total" includes the host/device transfers: about 4-5 % of the loop time here.

What the numbers show:
- **Correctness.** GPU FP64 reproduces the CPU FP64 solution to about 1e-17. GPU FP32 is at the same distance from FP64 as CPU FP32
  (same order of magnitude; the last digits differ with the operation order and fused multiply-add).
- **Memory-bound kernel.** At N = 4000 the FP64 kernel updates about 10 000 Mpoints/s. With three arrays of 8 bytes touched per point
  (an idealised count, not a measured traffic), that is about 240 GB/s, close to the T4's memory bandwidth (about 320 GB/s from the datasheet).
  The FP32 kernel moves 12 bytes per point and reaches a similar bandwidth. The FP32/FP64 ratio (1.9 for large N) therefore follows the byte
  ratio, not the arithmetic throughput ratio: the T4 has a very low FP64 rate, but the stencil does not use it.
- **Small grids.** For N = 100 and 200 with the default number of sweeps, the GPU run takes about 14 µs per sweep whatever the grid size
  (1.15 s for 81 608 sweeps at N = 100; 4.75 s for 323 208 at N = 200): kernel launch latency dominates, so the GPU is not useful there.
- The baseline is a single core. A comparison with all the CPU cores (`-acc=multicore`) would give a smaller speed-up and has not been done.

## Next steps

- Port the mixed-precision (iterative refinement) variant to the GPU.
- Measure the real memory traffic with `nsys` / `ncu` instead of the idealised count above.
- Add the `-acc=multicore` baseline.

## Author

Komlan Gagnon. MIT license.
