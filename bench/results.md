# HydraFast benchmarks (M2)

- Date: 2026-12-04 16:45
- Machine: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 logical CPUs, NT x86_64-w64-mingw32
- Julia 1.11.4; Julia threads (default pool): 1, 8; BLAS threads: 1, 4
- Command: `julia --project=bench bench/run_all.jl --blas 1,4 --note "other work tracks were running Julia jobs (tests, benchmarks) on the same 8-core machine during this run; timings are preliminary and noisy (up to ~2x for factorisations)."`
- Legacy Euler loop, Monopole IC, Δt = 0.02. "step 1" is the inflation step from the reference sphere; the other columns are averages over 10 steps after it and a warm-up, in ms per step. "threads (tasks)": Julia default-pool threads and the assembly tasks used (`Options(threads=0)`, at most ntris/256). nnz(L): nonzeros of the Cholesky factor with the ordering chosen by `EquilibriumSolver` (`ordering=:auto`: METIS or AMD, the smaller factor). "assembly" includes the energy/volume passes of the line search; "solves" are CHOLMOD triangular solves; "other" is the rest of the step. With `newton = :chord` the factorisation made in step 1 is reused by the later steps.
- Note: other work tracks were running Julia jobs (tests, benchmarks) on the same 8-core machine during this run; timings are preliminary and noisy (up to ~2x for factorisations).

| case | nodes | nnz(S) | nnz(L) | threads (tasks) | BLAS | newton | step 1: ms (its/fact) | ms/step | assembly | factor | solves | other | its/step | fact/step |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 1 | full | 5.9 (8/11) | 1.43 | 0.49 | 0.81 | 0.12 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 4 | full | 7.7 (8/11) | 1.71 | 0.50 | 1.08 | 0.13 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 1 | full | 6.0 (8/11) | 1.40 | 0.47 | 0.81 | 0.12 | 0.01 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 4 | full | 45.1 (8/11) | 2.69 | 0.55 | 1.98 | 0.15 | 0.02 | 2.0 | 2.00 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 1 | chord | 4.7 (13/8) | 0.39 | 0.14 | 0.04 | 0.20 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 1 (1) | 4 | chord | 5.4 (13/8) | 0.43 | 0.14 | 0.08 | 0.19 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 1 | chord | 4.6 (13/8) | 0.40 | 0.14 | 0.05 | 0.20 | 0.01 | 6.8 | 0.10 |
| IC_Even160 | 160 | 9972 | 22542 | 8 (1) | 4 | chord | 10.0 (13/8) | 0.41 | 0.14 | 0.05 | 0.20 | 0.01 | 6.8 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 1 | full | 29.7 (8/11) | 6.81 | 1.99 | 4.20 | 0.59 | 0.03 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 4 | full | 35.9 (8/11) | 8.44 | 2.13 | 5.58 | 0.68 | 0.04 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 1 | full | 43.3 (8/11) | 6.04 | 0.74 | 4.57 | 0.69 | 0.04 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 4 | full | 157.8 (8/11) | 38.88 | 4.57 | 33.29 | 0.98 | 0.05 | 2.0 | 2.00 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 1 | chord | 21.3 (15/8) | 1.64 | 0.55 | 0.20 | 0.84 | 0.04 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 1 (1) | 4 | chord | 26.1 (15/8) | 1.76 | 0.55 | 0.26 | 0.92 | 0.04 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 1 | chord | 23.6 (15/8) | 1.50 | 0.36 | 0.21 | 0.89 | 0.05 | 6.5 | 0.10 |
| icosphere(3) | 642 | 40338 | 133875 | 8 (5) | 4 | chord | 199.2 (15/8) | 10.51 | 1.18 | 7.81 | 1.46 | 0.07 | 6.5 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 1 | full | 141.7 (8/11) | 35.18 | 8.19 | 22.75 | 4.10 | 0.14 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 4 | full | 171.5 (8/11) | 59.38 | 8.99 | 43.62 | 6.57 | 0.19 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 1 | full | 168.9 (8/11) | 35.77 | 2.60 | 26.93 | 6.05 | 0.19 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 4 | full | 361.3 (8/11) | 41.98 | 2.50 | 34.52 | 4.81 | 0.15 | 2.0 | 2.00 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 1 | chord | 104.9 (15/8) | 10.26 | 2.31 | 1.15 | 6.58 | 0.22 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 1 (1) | 4 | chord | 122.7 (15/8) | 12.84 | 2.36 | 1.36 | 8.86 | 0.26 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 1 | chord | 105.7 (15/8) | 11.38 | 1.09 | 1.18 | 8.86 | 0.25 | 6.7 | 0.10 |
| icosphere(4) | 2562 | 161298 | 701469 | 8 (8) | 4 | chord | 100.8 (15/8) | 9.83 | 1.07 | 1.26 | 7.27 | 0.23 | 6.7 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 1 | full | 779.0 (8/11) | 184.54 | 33.72 | 126.22 | 23.98 | 0.62 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 4 | full | 916.1 (8/11) | 931.10 | 38.39 | 863.50 | 28.34 | 0.87 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 1 | full | 814.5 (8/11) | 161.18 | 7.57 | 128.34 | 24.67 | 0.61 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 4 | full | 729.4 (8/11) | 173.92 | 8.96 | 138.68 | 25.45 | 0.84 | 2.0 | 2.00 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 1 | chord | 575.5 (15/8) | 51.40 | 9.09 | 5.83 | 35.51 | 0.96 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 1 (1) | 4 | chord | 838.7 (15/8) | 102.98 | 13.91 | 11.61 | 74.91 | 2.56 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 1 | chord | 558.1 (15/8) | 65.30 | 4.89 | 7.87 | 51.20 | 1.34 | 6.5 | 0.10 |
| icosphere(5) | 10242 | 645138 | 3468096 | 8 (8) | 4 | chord | 551.0 (15/8) | 51.34 | 3.11 | 6.25 | 40.84 | 1.15 | 6.5 | 0.10 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 1 | full | 3779.0 (8/11) | 925.87 | 135.12 | 682.63 | 105.35 | 2.76 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 4 | full | 12471.3 (8/11) | 1006.75 | 144.62 | 726.43 | 132.28 | 3.42 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 1 | full | 3843.8 (8/11) | 873.44 | 29.39 | 730.89 | 109.90 | 3.27 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 4 | full | 3358.3 (8/11) | 778.55 | 31.87 | 633.58 | 110.25 | 2.84 | 2.0 | 2.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 1 | chord | 2887.9 (14/8) | 244.91 | 36.06 | 0.00 | 201.94 | 6.91 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 1 (1) | 4 | chord | 2794.9 (14/8) | 265.70 | 36.14 | 0.00 | 222.66 | 6.90 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 1 | chord | 2586.5 (14/8) | 312.58 | 21.03 | 0.00 | 282.90 | 8.65 | 7.1 | 0.00 |
| icosphere(6) | 40962 | 2580498 | 16651584 | 8 (8) | 4 | chord | 2364.9 (14/8) | 208.86 | 9.04 | 0.00 | 194.24 | 5.58 | 7.1 | 0.00 |

Targets (TASK.md M2, i7-9700K): ≤ 5 ms/step at 160 nodes, ≤ 0.1 s/step at 10 242 nodes.

## Observations (written by hand for this run; regenerating the file drops this section)

- Targets: 160 nodes 1.4 ms/step (full) and 0.4 ms/step (chord); 10 242 nodes 161–185 ms/step
  with full Newton (target missed: two factorisations of ≈ 63 ms per step) and 51–65 ms/step
  with chord Newton (BLAS 1, target met).
- Chord Newton is 2.5–4.2× faster per step at every size. The factorisation of step 1 is
  reused (0–1 refactorisations in 10 steps); 6.5–7 chord iterations per step instead of 2
  Newton iterations, so the step time is dominated by the triangular solves (≈ 5.5 ms per solve
  at 10 242 nodes, ≈ 28 ms at 40 962 nodes; memory-bandwidth bound, about 12× cheaper than a
  factorisation). Step 1 (inflation): 13–15 iterations / 8 factorisations instead of
  8 / 11, 20–30% faster. This run has no V0 growth; in sawtooth runs (V0grad = 20, separate
  test, 81 and 2562 nodes) chord Newton needs ≈ 10 iterations and 3.1–3.7 factorisations per
  step (full Newton: ≈ 4.5 iterations, 5.7–6.3 factorisations).
- Threaded assembly: Hessian assembly 4.5× faster with 8 threads (10 242 nodes: 33.7 →
  7.6 ms per step, 40 962: 135 → 29 ms); with full Newton the step is dominated by CHOLMOD,
  with chord Newton by the solves, so the gain per step is ≤ 15% (Amdahl). Meshes with fewer
  than 512 faces use one task (`minfaces = 256`).
- BLAS threads: 4 (Julia's default on this machine) is never clearly better than 1 below
  40 962 nodes and is sometimes much worse when the cores are busy (Julia threads, other jobs):
  642 nodes with 8 Julia threads 16.6 ms vs 2.3 ms per factorisation; 10 242 nodes with 1 Julia
  thread 430 ms vs 63 ms. 8 BLAS threads were catastrophic in a separate test (10 242 nodes:
  3–5.6 s per factorisation). At 40 962 nodes the effect of 4 BLAS threads is mixed (−6% to
  +13% factorisation speed). Recommendation:
  `BLAS.set_num_threads(1)` up to ≈ 10 000 nodes.
- CHOLMOD settings (separate test, BLAS 1, same load): supernodal (default) vs simplicial:
  simplicial factorisation 4–5.5× slower. Ordering, METIS vs AMD: nnz(L) −15% (2562 nodes),
  −23% (10 242), −25% (40 962); factorisation 12.3 → 9.8 ms, 80 → 57 ms, 534 → 323 ms; solves
  −15%. At 160 nodes (IC_Even160) AMD gives the smaller factor. `EquilibriumSolver` therefore
  analyses both and keeps the smaller factor (`ordering = :auto`; ≈ 0.2 s extra setup at
  10 242 nodes).
