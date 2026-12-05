# Paper model benchmark results

Command: `julia --project=bench -t 8 bench/paper_bench.jl` (defaults: 642/2562/10242 nodes, 20 timed steps after 3 warm-up steps, t ∈ [0, 4] on 2562 nodes for fixed vs adaptive Δt, BLAS 1 thread). Start: sphere stretched by 1.1 at osmotic balance, φ = steady value + 0.01·monopole, constants of `Params()` (κ = 2, S_T = 0.12 placeholders). Times in ms per step; "φ step" is the implicit φ solve alone (load vector, right-hand side, one substitution with the cached factorisation).

Machine: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8 logical CPUs, NT; Julia 1.11.4; threads: 8 default + 0 interactive; BLAS: libopenblas64_.dll, 1 threads

### Time per step, fixed Δt = 0.02 (the paper's scheme)
| nodes | Newton | ms/step | assembly | factor | solve | φ step | its/step | fact/step |
|---|---|---|---|---|---|---|---|---|
| 642 | full | 12.30 | 5.40 | 5.09 | 1.23 | 0.034 | 2.0 | 2.00 |
| 642 | chord | 4.85 | 3.09 | 0.00 | 1.05 | 0.035 | 3.6 | 0.00 |
| 2562 | full | 51.71 | 9.79 | 31.26 | 8.91 | 0.325 | 2.0 | 2.00 |
| 2562 | chord | 13.31 | 4.00 | 0.00 | 7.74 | 0.489 | 3.3 | 0.00 |
| 10242 | full | 247.53 | 14.98 | 183.52 | 44.22 | 2.954 | 2.0 | 2.00 |
| 10242 | chord | 40.02 | 4.94 | 0.00 | 30.50 | 3.204 | 3.0 | 0.00 |

### Fixed vs adaptive Δt, 2562 nodes, t ∈ [0, 4.0], chord Newton

Reference: Δt = 0.00125 (3200 steps, 49.57 s).

| run | steps | wall (s) | error φ (max norm, relative) | error V (relative) |
|---|---|---|---|---|
| fixed Δt = 0.04 | 100 | 2.38 | 5.94e-03 | 5.93e-04 |
| fixed Δt = 0.02 | 200 | 3.96 | 3.01e-03 | 2.86e-04 |
| fixed Δt = 0.01 | 400 | 7.30 | 1.44e-03 | 1.34e-04 |
| fixed Δt = 0.005 | 800 | 14.14 | 6.26e-04 | 5.72e-05 |
| adaptive rtol = 0.01, atol = 0.001 | 39 | 3.94 | 2.45e-02 | 3.87e-03 |
| adaptive rtol = 0.001, atol = 0.0001 | 63 | 4.31 | 1.12e-02 | 1.38e-03 |
| adaptive rtol = 0.0001, atol = 1e-05 | 126 | 2.15 | 4.30e-03 | 4.82e-04 |

Observations:
- The φ step costs at most a few per cent of a step; the shape solve dominates, as in the legacy
  model. Chord Newton (factorisation of the first step reused) is 2.5–6× faster than full Newton.
- Fixed Δt: the error against the Δt = 0.00125 reference halves with Δt (first order); Δt = 0.04
  gives 6e-3 in φ and 6e-4 in V over t ∈ [0, 4].
- Adaptive Δt is about as efficient as fixed Δt on this interval (rtol = 1e-4: 4.3e-3 in
  2.2 s, fixed Δt = 0.04: 5.9e-3 in 2.4 s); looser tolerances are slower and less accurate,
  because long steps need more Newton iterations and every rejected step forces a new
  factorisation with chord Newton. The swelling phase is smooth, so a fixed Δt is already near
  the best step; adaptive Δt can only gain where slow and fast phases alternate (pattern onset,
  ruptures). Fixed Δt with chord Newton is the recommended setting.
- Before ruptures were located in time (a step ending in a rupture is repeated with shorter
  steps), the adaptive runs with rtol ≥ 1e-3 ruptured at t ≈ 2.5 although the fine run does not
  (peak stress 0.103 < S_T = 0.12): long steps compute the shape with the stiffness of the start
  of the step and overshoot the stress.
