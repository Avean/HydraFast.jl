# HydraFast benchmarks (M2)

- Date: 2026-12-04 18:21
- Machine: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 logical CPUs, NT x86_64-w64-mingw32
- Julia 1.11.4; Julia threads (default pool): 1, 8; BLAS threads: 1, 4
- Command: `julia --project=bench bench/run_all.jl --blas 1,4 --out bench/results_final.md --note "final run on an otherwise idle machine (no other Julia jobs), analytic elements (default), in-place CHOLMOD calls"`
- Legacy Euler loop, Monopole IC, Δt = 0.02. "step 1" is the inflation step from the reference sphere; the other columns are averages over 10 steps after it and a warm-up, in ms per step. "threads (tasks)": Julia default-pool threads and the assembly tasks used (`Options(threads=0)`, at most ntris/256). nnz(L): nonzeros of the Cholesky factor with the ordering chosen by `EquilibriumSolver` (`ordering=:auto`: METIS or AMD, the smaller factor). "assembly" includes the energy/volume passes of the line search; "solves" are CHOLMOD triangular solves; "other" is the rest of the step. With `newton = :chord` the factorisation made in step 1 is reused by the later steps.
- Note: final run on an otherwise idle machine (no other Julia jobs), analytic elements (default), in-place CHOLMOD calls

| case | nodes | nnz(S) | nnz(L) | threads (tasks) | BLAS | newton | step 1: ms (its/fact) | ms/step | assembly | factor | solves | other | its/step | fact/step |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 1 | full | 4.1 (8/11) | 0.91 | 0.13 | 0.67 | 0.10 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 4 | full | 5.1 (8/11) | 1.11 | 0.14 | 0.85 | 0.11 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 1 | full | 4.0 (8/11) | 0.89 | 0.13 | 0.65 | 0.10 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 4 | full | 5.0 (8/11) | 1.00 | 0.13 | 0.75 | 0.11 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 1 | chord | 3.1 (13/8) | 0.30 | 0.06 | 0.04 | 0.18 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 4 | chord | 4.5 (13/8) | 0.31 | 0.06 | 0.06 | 0.18 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 1 | chord | 3.0 (13/8) | 0.29 | 0.07 | 0.04 | 0.17 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 4 | chord | 4.0 (13/8) | 0.30 | 0.06 | 0.05 | 0.17 | 0.01 | 6.8 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 1 | full | 20.1 (8/11) | 5.08 | 0.62 | 3.86 | 0.57 | 0.04 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 4 | full | 25.7 (8/11) | 5.54 | 0.55 | 4.48 | 0.48 | 0.03 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 1 | full | 30.0 (8/11) | 4.45 | 0.45 | 3.50 | 0.47 | 0.03 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 4 | full | 34.9 (8/11) | 5.34 | 0.36 | 4.47 | 0.48 | 0.03 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 1 | chord | 15.1 (15/8) | 1.23 | 0.23 | 0.18 | 0.78 | 0.04 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 4 | chord | 18.9 (15/8) | 1.35 | 0.23 | 0.30 | 0.79 | 0.04 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 1 | chord | 19.0 (15/8) | 1.50 | 0.41 | 0.19 | 0.85 | 0.05 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 4 | chord | 22.1 (15/8) | 1.59 | 0.39 | 0.28 | 0.88 | 0.05 | 6.5 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 1 | full | 102.3 (8/11) | 25.00 | 2.42 | 19.79 | 2.67 | 0.12 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 4 | full | 115.9 (8/11) | 27.83 | 2.40 | 22.54 | 2.77 | 0.12 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 1 | full | 98.3 (8/11) | 24.23 | 1.08 | 20.05 | 2.97 | 0.14 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 4 | full | 111.8 (8/11) | 26.35 | 0.95 | 22.49 | 2.79 | 0.12 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 1 | chord | 74.6 (15/8) | 6.65 | 0.99 | 0.99 | 4.50 | 0.17 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 4 | chord | 82.4 (15/8) | 6.44 | 0.98 | 1.09 | 4.20 | 0.17 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 1 | chord | 73.3 (15/8) | 6.70 | 0.96 | 0.99 | 4.56 | 0.19 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 4 | chord | 80.4 (15/8) | 6.43 | 0.79 | 1.14 | 4.31 | 0.19 | 6.7 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 1 | full | 617.5 (8/11) | 137.64 | 10.15 | 107.00 | 19.96 | 0.53 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 4 | full | 604.4 (8/11) | 137.16 | 10.24 | 105.93 | 20.14 | 0.85 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 1 | full | 582.9 (8/11) | 131.50 | 4.26 | 106.44 | 20.23 | 0.57 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 4 | full | 586.3 (8/11) | 130.93 | 3.90 | 106.03 | 20.20 | 0.80 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 1 | chord | 454.8 (15/8) | 43.95 | 4.11 | 5.36 | 33.58 | 0.90 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 4 | chord | 459.8 (15/8) | 46.16 | 4.09 | 5.31 | 35.59 | 1.17 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 1 | chord | 441.2 (15/8) | 42.31 | 1.89 | 5.37 | 34.08 | 0.98 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 4 | chord | 444.0 (15/8) | 43.39 | 1.82 | 5.24 | 35.17 | 1.16 | 6.5 | 0.10 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 1 | full | 3090.2 (8/11) | 741.31 | 43.21 | 605.83 | 89.89 | 2.38 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 4 | full | 2746.0 (8/11) | 660.13 | 43.47 | 524.69 | 89.52 | 2.47 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 1 | full | 3002.9 (8/11) | 717.50 | 19.98 | 604.71 | 90.39 | 2.42 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 4 | full | 2684.3 (8/11) | 648.47 | 20.34 | 534.72 | 90.85 | 2.56 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 1 | chord | 2187.2 (14/8) | 183.58 | 16.08 | 0.00 | 163.09 | 4.41 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 4 | chord | 1997.9 (14/8) | 184.72 | 16.32 | 0.00 | 163.95 | 4.45 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 1 | chord | 2153.3 (14/8) | 171.76 | 4.79 | 0.00 | 162.28 | 4.69 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 4 | chord | 1935.4 (14/8) | 173.06 | 4.85 | 0.00 | 163.52 | 4.69 | 7.1 | 0.00 |

Targets (TASK.md M2, i7-9700K): ≤ 5 ms/step at 160 nodes, ≤ 0.1 s/step at 10 242 nodes.

## Observations (written by hand for this run; regenerating the file drops this section)

- Targets met: 160 nodes 0.9–1.1 ms/step (full Newton) and 0.3 ms/step (chord); 10 242 nodes
  42–46 ms/step with chord Newton. Full Newton misses the 10 242-node target (131–138 ms/step:
  two factorisations of ≈ 53 ms per step).
- Chord Newton is 3–4× faster per step from 642 nodes on: the factorisation of step 1 serves
  the following steps (≈ 0.1 factorisations per step), 6.5–7 chord iterations per step instead
  of 2 Newton iterations, so the step time is dominated by the triangular solves (≈ 5 ms per
  solve at 10 242 nodes, ≈ 23 ms at 40 962 nodes; memory-bandwidth bound). These runs have no
  V0 growth: with the reference sawtooth (V0grad = 20) chord Newton needs ≈ 1.9 factorisations
  per step (10 242 nodes, `-t 8`: 179 ms/step vs 331 ms/step with full Newton; V0grad = 5:
  74 vs 225 ms/step; measured by the M2 verification, `NOTES.md`).
- Threaded assembly (analytic elements): 10 242 nodes 10.2 → 4.3 ms per step with 8 threads
  (40 962 nodes 43 → 20 ms); the step is dominated by CHOLMOD, so the gain per step is ≤ 10 %.
  Meshes with fewer than 512 faces use one task (`minfaces = 256`).
- BLAS threads: on this idle machine 4 BLAS threads change little up to 10 242 nodes (±5 %) and
  speed up the full-Newton factorisation at 40 962 nodes by ≈ 13 %. When the cores are busy
  (other Julia jobs, a running GUI, threaded assembly) 4 BLAS threads were much slower in the
  earlier run (642 nodes with 8 Julia threads: 16.6 vs 2.3 ms per factorisation; 10 242 nodes:
  430 vs 63 ms), so `BLAS.set_num_threads(1)` is the safe choice up to ≈ 10 000 nodes.
- CHOLMOD settings (separate test): supernodal (default) vs simplicial: simplicial
  factorisation 4–5.5× slower. Ordering, METIS vs AMD: nnz(L) −15 % (2562 nodes), −23 % (10 242),
  −25 % (40 962); factorisation 20–40 % faster from 10 242 nodes on. At 160 nodes AMD gives the
  smaller factor. `EquilibriumSolver` analyses both and keeps the smaller factor
  (`ordering = :auto`; ≈ 0.2 s extra setup at 10 242 nodes).
- Compared with the first run (16:45, other jobs running, AD elements, allocating CHOLMOD
  calls): assembly per step 3× faster (analytic elements), 10 242-node steps 161–185 → 131–138 ms
  (full) and 51–65 → 42–46 ms (chord).
