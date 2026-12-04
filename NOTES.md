# HydraFast.jl — progress notes

Machine: Intel i7-9700K (8 cores, no HT), 32 GB, GTX 1080 Ti, Windows 11, Julia 1.11.4.
This development machine is the target machine of TASK.md, so all timings below are target-machine
numbers unless stated otherwise.

No git remote is configured, so the "push" step of CLAUDE.md is skipped (commits are local only).

## Status

| Milestone | State |
|---|---|
| M1 core, legacy-exact | done |
| M2 threads, chord Newton | done (final benchmark table: see bench/results.md) |
| M3 Heun, TR-BDF2, adaptive Δt | done |
| M4 GUI viewer | done (needs visual check) |
| M5 analytic element derivatives | done |
| M6 model fixes behind flags | done |

## M1 — core, legacy-exact (done)

Reference data: `legacy/` runs Hydra_General (commit 51774af) unchanged with Optim 2.3.2 /
Julia 1.11.4; data in `test/data/ref_IC_Even{81,160}.jld2` (see `legacy/README.md`).

Agreement with the reference (`test/test_legacy.jl`, tolerances from TASK.md in brackets):

| | IC_Even81 | IC_Even160 |
|---|---|---|
| energy, rel. diff (≤ 1e-12) | 1.1e-15, 1.2e-15 | 2.7e-16, 0 |
| gradient, max rel. diff (≤ 1e-12) | 3.1e-15, 5.9e-16 | 3.2e-15, 5.5e-16 |
| positions after 3 steps, Kabsch (≤ 1e-6) | 1.0e-8 | 7.7e-8 |
| ψ after 3 steps (≤ 1e-8) | 2.0e-9 | 1.8e-9 |
| sawtooth run (V0grad = 20), positions / ψ | 4.4e-9 / 2.1e-9 | 1.9e-8 / 1.6e-9 |

Note: the reference BFGS never reaches ‖∇E‖∞ < 1e-8; it stops on a stalled line search with
‖∇E‖∞ between 1.8e-7 and 2.0e-6, so its positions are only meaningful to ≈ 1e-7 (re-running
it with the pinned Optim 1.7.4 changes positions by up to 6.5e-8).

Timings (i7-9700K, 1 thread, full Newton, AD elements):

| case | reference (Optim BFGS) | HydraFast |
|---|---|---|
| IC_Even81, step 1 (inflation) | 7.0 s, 146 BFGS its | 3.9 ms, 7 Newton its |
| IC_Even81, later steps | 4.4 s, ≈ 93 its | 0.73 ms, 2 its |
| IC_Even160, step 1 | 42 s, 244 its | 9.8 ms, 11 its |
| IC_Even160, later steps (50-step run) | 15–17 s, ≈ 90 its | 1.58 ms, 2 its |

(Reference timings were measured while other jobs ran; treat them as upper bounds.)

Element/assembly costs (1 thread, AD elements): `assemble!` ≈ 0.5 µs/face
(10 242 nodes: 10.1 ms; 40 962 nodes: 42 ms), `assemble_gradient!` 1.0 ms at 10 242 nodes,
energy 0.11 ms at 10 242 nodes.

Open points from M1
- First call of `element_hess` compiles ≈ 3 s (nested duals); consider a PrecompileTools
  workload at the end (adds to package precompile time).
- With V0 increasing (sawtooth), the shift strategy needs several factorisation attempts per
  Newton iteration (11 factorisations for 4 iterations at 81 nodes) — M2 (chord Newton, shift
  memory) should reduce this.

## M3 — Heun, TR-BDF2, adaptive Δt (done)

642-node icosphere, Monopole IC, start from mechanical equilibrium, t_end = 2,
reference = Heun Δt = 0.00125 (3200 solves; 26–32 s on a quiet machine). Errors max|ψ − ψ_ref|:

| integrator | Δt | error | prototype | steps | solves | Newton its |
|---|---|---|---|---|---|---|
| Euler | 0.02 | 2.706e-3 | 2.7e-3 | 100 | 100 | 200 |
| Euler | 0.01 | 1.350e-3 | – | 200 | 200 | 400 |
| Heun | 0.2 | 1.931e-3 | 1.9e-3 | 10 | 20 | 50 |
| Heun | 0.1 | 4.481e-4 | – | 20 | 40 | 100 |
| TR-BDF2 | 0.5 | 2.836e-3 | 2.8e-3 | 4 | 8 | 24 |
| TR-BDF2 | 0.2 | 4.383e-4 | 4.4e-4 | 10 | 20 | 60 |
| TR-BDF2 | 0.1 | 1.085e-4 | – | 20 | 40 | 119 |

Observed orders: Euler 1.003, Heun 2.107, TR-BDF2 2.04 / 2.01. Clamp never active (asserted).

Adaptive TR-BDF2 (Hosea–Shampine estimate), same case:

| rtol / atol | steps | rejected | solves | error |
|---|---|---|---|---|
| 1e-3 / 1e-4 | 9 | 0 | 18 | 8.5e-4 |
| 1e-4 / 1e-5 | 16 | 0 | 32 | 2.0e-4 |
| 1e-5 / 1e-6 | 32 | 0 | 64 | 4.4e-5 |

V0 sawtooth with adaptive Δt (162 nodes, V0grad = 1, t_end = 2): holding V0 at its value from
the start of the step (`stage_V0 = :start`, default, same as the reference/fixed-step semantics)
is only first order in the V0 forcing: rtol 1e-3 → 25 steps, 5 rejected, 63 solves, error 5.4e-2.
With `stage_V0 = :stage` (V0 at the stage times): 10 steps, 0 rejected, 23 solves, error 2.1e-3.
The default is kept at `:start` (see "Open questions for the user").

Independent verification (separate agent): all M3 criteria PASS; orders and sanity values
recomputed with an independent implementation (TR-BDF2 by fixed-point iteration on ψ, without
`StageFaces`; difference ≤ 5e-11); Hosea–Shampine coefficients checked from the order conditions;
legacy Euler path bitwise unchanged. Fixed after verification: `adaptive_step!` with the default
`tstop = Inf` set `t = Inf` on a step cut at a V0 reset; the snap-to-stop rule could exceed dtmax
by 1 %; `step!` accepted Δt ≤ 0 (regression tests in `test/test_integrators_edge.jl`).

Open points from M3
- (Fixed after M6) A Newton failure (maxit) inside an adaptive stage now rejects the attempt and
  retries with Δt/2; more than 15 Newton steps in a stage halves the next Δt (TASK §6).
- `step!`/`adaptive_step!` called directly only set `StepStats.clamp_active`; the warning is
  logged by `simulate`.
- After a `dtmin` failure the V0 reset/re-equilibration done at the start of `adaptive_step!`
  is not undone.
- The Heun reference dominates `test_integrators.jl` time (≈ 30 s) and is sensitive to load.
- The error estimate is unfiltered (fine here: not stiff; would matter for Phase 3).

## M4 — GLMakie viewer (done; visual check pending)

Live runner (`src/live.jl`): solver task on the default pool (`Threads.@spawn :default`),
immutable snapshots published by an atomic pointer store into a "latest" slot (old frames are
dropped; the solver never waits), commands GUI → solver through an unbounded Channel drained
between steps (`:pause`, `:resume`, `:toggle`, `:step [n]`, `:speed`, `:rtf`, `:stop`), solver
errors captured and rethrown by `stop_live!`/`wait`, optional decimated history for the time
slider. Viewer (`ext/HydraFastGLMakieExt.jl`): P0 colours with 3 own vertices per face, buffers
updated in place on GLMakie's 60 FPS tick, overlay (t, step, Δt, V0, V, Newton its, ms/step,
frame time/FPS), keyboard camera, buttons/sliders, PNG screenshot, MP4 recording (frames dropped
rather than blocking), replay with time slider. On Windows, while a viewer is open, the render
thread gets above-normal priority and the timer resolution is set to 1 ms (`timeBeginPeriod`;
keywords `boost_priority`, `hires_timer`; undone on close).

Thread layout with `julia -t 7,1` (Julia 1.11.4): main thread tid 1 is the `:interactive` thread,
`nthreads(:default) = 7`, solver task always on a `:default` thread (verified by the self-check).

Frame intervals, `icosphere(5)` (10 242 nodes), camera spinning 45°/s, unattended self-check
(`examples/gui_selfcheck.jl`, 19/19 checks), target 16.7 ms:

| phase | frames | mean | p50 | p95 | p99 | max | > 33 ms |
|---|---|---|---|---|---|---|---|
| solver paused | 299 | 16.67 | 17.0 | 18.0 | 18.0 | 24.1 | 0 |
| solver running (≈ 200 ms/step) | 517 | 19.36 | 17.0 | 60.9 | 75.8 | 118 | 28 |
| recording MP4 while running | 148 | 19.0 | 16.9 | 18.2 | 104 | 127 | 6 |
| replay playback | 179 | 16.67 | 17.0 | 18.0 | 18.1 | 19.0 | 0 |

The remaining stalls (≈ 5 % of frames while the solver runs) are GC pauses: in Julia 1.11 a
`ccall` is not GC-safe, so a GC triggered while the solver is inside CHOLMOD waits for the
factorisation, and the GUI thread waits at a safepoint. Mitigations: fewer allocations per step
(M2) and an optional `GC.gc(false)` before the factorisation (tested in a scratch script:
frames > 33 ms 18–21 → 2–7 per 10 s). The GUI does not slow the solver (200 vs 217–230 ms/step
standalone at that time; measured with M1 solver while other jobs ran).

## M5 — analytic element derivatives (done)

`AnalyticElements` (`Options(elements=:analytic)`, now the default): ∇W, ∇²W through the metric
entries (W quadratic in g, g quadratic in the edges), pulled back to the nodes with 3×3 blocks;
∇V by cross products, ∇²V by skew blocks. W and V are bit-identical to the AD path; Hessians are
exactly symmetric. ForwardDiff stays the oracle (`test/test_analytic.jl`): ≤ 1e-13 relative for
well-shaped reference triangles (≈ eps·cond(g0) for slivers, same for both backends);
equilibrium solves give the same iteration counts, shapes equal to 1e-15 after Kabsch alignment,
ψ to 2e-16; the reference trajectories pass with `:analytic`.

Timings (i7-9700K, 1 thread, `bench/elements_bench.jl`, other jobs running, minima of 3 runs):

| | AD | analytic | speed-up |
|---|---|---|---|
| `element_hess` | 296 ns | 46 ns | 6.5× |
| `volume_hess` | 82 ns | 26 ns | 3.2× |
| `assemble!`, 10 242 nodes | 10.47 ms | 3.03 ms | **3.46×** |
| `assemble!`, 40 962 nodes | 44.18 ms | 13.59 ms | **3.25×** |
| `assemble_gradient!`, 10 242 nodes | 1.02 ms | 0.45 ms | 2.3× |
| first `assemble!` (compile) | 4.0 s | 0.7 s | |

The analytic `assemble!` is dominated by the scatter (62–78 ns/face) and the always-zero rank-one
term for `LinearFaces`; skipping that term and a 9-block position map reach 1.95 / 8.7 ms
(≈ 5× vs AD) in a prototype (left to the assembly owner).

## M2 — threads, chord Newton, benchmarks (done)

Track A (separate worktree, merged): threaded assembly with an owner-computes node partition
(bitwise equal to serial for S, g, ∇V; `Options(threads)`, at most ntris/256 tasks), chord
Newton (`Options(newton=:chord)`, refactor rules of TASK.md, F \ ∇V cached per factorisation,
rigid-mode projection of the chord right-hand side), rigid-mode curvature estimate for the
first shift, METIS/AMD ordering (smaller factor wins), `bench/benchmarks.jl` + `bench/run_all.jl`
(table and observations in `bench/results.md`).

Targets (i7-9700K, preliminary run while other jobs were running, legacy Euler, Monopole IC):

| case | full Newton | chord Newton | target |
|---|---|---|---|
| IC_Even160 | 1.4 ms/step | 0.4 ms/step | ≤ 5 ms |
| icosphere(5), 10 242 nodes, BLAS 1 thread | 161–185 ms/step | 51–65 ms/step | ≤ 100 ms |

Full Newton misses the 10 242-node target (two factorisations of ≈ 63 ms per step); chord
Newton meets it (≈ 0.1 factorisations and 6.5 solves per step). Threaded Hessian assembly is
4.5× faster with 8 threads, but the step is dominated by CHOLMOD (full) or by the triangular
solves (chord). Use `BLAS.set_num_threads(1)` up to ≈ 10 000 nodes (4 BLAS threads are never
clearly better there and much worse when the cores are busy).

Chord vs full Newton (IC_Even160, 50 legacy steps): positions 1.8e-10 after Kabsch, ψ 3e-11
(with V0grad = 20: 4.1e-10 / 5e-11). Default stays `newton = :full` (the M1-verified path);
`:chord` is recommended for large meshes (README).

Open points from M2
- Final benchmark table on an idle machine: `julia --project=bench bench/run_all.jl --blas 1,4`
  (listed under "Needs manual check").
- `solve_equilibrium!` still allocates (≈ 14 MB per solve at 2562 nodes: `F \ rhs` returns a new
  vector; CHOLMOD has no in-place solve for a Factor in Julia 1.11). Matters for GUI smoothness
  (GC pauses, see M4).

## M6 — model fixes behind flags (done)

1. `source = :density` (σ0·W_k/A0_k): mean source over the faces at equilibrium is
   mesh-independent within 5% on icosphere(2)–(4), while the legacy source drops ≈ 4× per level
   (TASK.md: 0.162 → 0.041 → 0.010); the source-driven growth of the area-weighted mean ψ in a
   Heun run is the same on icosphere(3) and (4) within 5% (`test/test_m6.jl`).
2. `volume = :constraint`: bordered Newton on (x, p) reusing the penalty factorisation
   (augmented with η∇V∇Vᵀ), one solve per iteration; works with full/chord Newton, all
   integrators, adaptive Δt and the sawtooth (`test/test_constraint.jl`). |V − V0| ≤ 3e-10 (V0 ≈ 6.2)
   over runs; the penalty leaves V 2.6–3.5% below V0. Penalty with η = 1e2/1e4/1e6 converges to
   the constrained solution as O(1/η) (positions 1.7e-2 / 1.8e-4 / 2.0e-6, pressure
   16.38 / 17.554 / 17.5662 vs p = 17.5664; icosphere(3)). Cost per step equal to the penalty
   (icosphere(4), 20 steps: Euler full 35 vs 37 ms, chord 9.9 vs 11.1 ms; TR-BDF2 chord 16.6 vs
   19.0 ms; same iteration counts within 3%).
3. `volume_formula = :legacy_abs`: test with a dimpled sphere (polar cap mirrored inwards):
   Σ|det|/6 − Σdet/6 = −2·Σ_{det<0} det/6 > 0, the signed volume is translation invariant, the
   absolute one is not; both agree on star-shaped surfaces.

## Needs manual check on the user's PC

- GUI viewer (`julia --project=examples -t 7,1 examples/live_viewer.jl 5`): look and layout of the
  panel, colour bar and overlay (also on HiDPI), feel of mouse rotate/pan/zoom, clicking the
  buttons/menu/toggles by hand, smoothness while the solver runs (frame time is shown in the
  overlay), PNG/MP4 quality (`examples/gui_selfcheck.jl` writes them to `out/gui_selfcheck/`).

## Open questions for the user

- Default equilibrium solver: keep `newton = :full` (current default, the path verified in M1)
  or switch to `newton = :chord`? Chord Newton meets the 10 242-node target (51–65 vs
  161–185 ms/step), stops at the same ‖∇E‖∞ < 1e-8, passes all reference tests (Track A ran the
  whole suite with `:chord` as the default: only an assertion specific to full Newton failed), and
  differs from full Newton by ≈ 1e-10 in positions. Since it changes results at that level, the
  default was left unchanged.

- Adaptive TR-BDF2 with a V0 sawtooth (`V0grad > 0`): should the stages use V0 at the stage
  times (`stage_V0 = :stage`, second order, ≈ 3× fewer solves for 25× smaller error in the
  test above) instead of V0 from the start of the step (`:start`, current default, matches the
  reference's "V0 constant during a step")? Only affects adaptive runs with V0grad > 0.
