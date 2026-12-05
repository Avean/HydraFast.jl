# HydraFast.jl — progress notes

Machine: Intel i7-9700K (8 cores, no HT), 32 GB, GTX 1080 Ti, Windows 11, Julia 1.11.4.
This development machine is the target machine of TASK.md, so all timings below are target-machine
numbers unless stated otherwise.

No git remote is configured, so the "push" step of CLAUDE.md is skipped (commits are local only).

## Status

| Milestone | State |
|---|---|
| M1 core, legacy-exact | done |
| M2 threads, chord Newton | done (benchmark table: bench/results.md) |
| M3 Heun, TR-BDF2, adaptive Δt | done |
| M4 GUI viewer | done (visual check on the user's PC pending) |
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

## M4 — GLMakie viewer (done; visual check on the user's PC pending)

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
(`examples/gui_selfcheck.jl 5 10 [chord|full]`, 19/19 checks each), target 16.7 ms, quiet
machine (load 4–23 %), after the M4 verification fixes (ac6114e, c15efc7):

| phase | newton | frames | mean | p50 | p95 | p99 | max | > 33 ms | solver |
|---|---|---|---|---|---|---|---|---|---|
| solver paused | chord | 299 | 16.66 | 16.68 | 18.1 | 18.9 | 19.3 | 0 | |
| solver running | chord | 596 | 16.76 | 16.96 | 18.0 | 19.0 | 62.0 | 2 | 25.5 steps/s |
| recording MP4 while running | chord | 164 | 17.41 | 16.86 | 19.0 | 55.2 | 111 | 3 | |
| replay playback | chord | 179 | 16.67 | 16.79 | 18.1 | 18.9 | 19.3 | 0 | |
| solver running | full | 566 | 17.64 | 16.97 | 19.0 | 51.5 | 109 | 18 | 7.3 steps/s |
| solver running, before the fixes (M4 verification) | full | 524 | – | – | 19.8 | 73.9 | 123 | 26 | ≈ 5 steps/s |

With chord Newton (used by the examples) the view stays at 60 FPS while the solver runs
(2 frames of 596 above 33 ms in 10 s). The remaining stalls are GC pauses: in Julia 1.11 a
`ccall` is not GC-safe, so a GC triggered (by the GUI's own allocations or the snapshots) while
the solver is inside CHOLMOD waits for the call to return, and the GUI thread waits at the
safepoint (longest wait 45 ms = one factorisation). Chord Newton allocates nothing per step and
factorises about once per 10 steps; full Newton still allocates 25 MB per step (CHOLMOD's
workspace) and factorises twice per step (GC: 92 pauses with 0.70 s of safepoint waits per 10 s
vs 44 pauses / 0.15 s with chord). The GUI does not slow the solver.

Independent verification (separate agent, at d7f612d, before M2 was merged): design, threading
and every command/close path PASS (headless stress tests: 6000 random commands from 4 threads,
stop at awkward moments, injected solver errors, history thinning invariants; Windows priority
and timer restored on every close path). It measured the stutter above (then: 294–313 MB/s
allocated by the solver) and found four bugs, fixed in c15efc7:
- MP4 recording took frames every 2–3 ticks (video 1.43× too fast) → fixed 1/fps grid with
  2 ms tolerance (3 s recording: 83 frames at 30 fps);
- `export_mp4` frames showed a stale overlay → overlay refreshed per exported frame;
- the time slider could read past a history that the solver had just thinned (BoundsError)
  → `live_history(r, i)` clamps `i`;
- readers spinning on the history lock starved the solver (60 steps: 0.38 s → 10–13 s) → the
  solver only uses `trylock` and buffers recorded snapshots while a reader holds the lock.
Not changed (minor, listed for the user): ↑/↓ has no elevation clamp (the view turns upside
down after passing the pole); the real-time throttle catches up after a stall (no backlog
clamp); the speed slider shows "max" for an `rtf` that is not one of its values; the colormap
menu does not follow `v.colormap[]` set from code; with `max_history = 10 000` the history can
reach ≈ 4 GB at 10 242 nodes (lower `max_history` or `record_every` for long runs).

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

Targets (i7-9700K, final run on an idle machine, `bench/results.md`, legacy Euler, Monopole IC,
`-t 1`/`-t 8`, BLAS 1/4):

| case | full Newton | chord Newton | target |
|---|---|---|---|
| IC_Even160 | 0.9–1.1 ms/step | 0.3 ms/step | ≤ 5 ms |
| icosphere(5), 10 242 nodes | 131–138 ms/step | 42–46 ms/step | ≤ 100 ms |
| icosphere(6), 40 962 nodes | 648–741 ms/step | 172–185 ms/step | – |

Full Newton misses the 10 242-node target (two factorisations of ≈ 53 ms per step); chord
Newton meets it (≈ 0.1 factorisations and 6.5 solves per step). Threaded assembly: 10.2 → 4.3 ms
per step at 10 242 nodes with 8 threads, but the step is dominated by CHOLMOD (full) or by the
triangular solves (chord). Use `BLAS.set_num_threads(1)` up to ≈ 10 000 nodes (4 BLAS threads
change little on an idle machine and were much slower when the cores were busy).

Chord vs full Newton (IC_Even160, 50 legacy steps): positions 1.8e-10 after Kabsch, ψ 3e-11
(with V0grad = 20: 4.1e-10 / 5e-11). Default stays `newton = :full` (the M1-verified path);
`:chord` is recommended for large meshes (README).

Independent verification (separate agent, at 132fb65): all M2 criteria PASS. Threaded assembly
bitwise equal to serial for S, g, ∇V (energy 2.8e-15, volume 2.0e-14 relative, `-t 8`); the
refactor rules replayed from an instrumented log with zero violations over ≈ 500 solves
(sawtooth resets, Heun, TR-BDF2 stages, adaptive with rejections, non-default chord settings);
counted CHOLMOD solves equal `SolveStats.solves`; the legacy references pass with chord Newton for
IC_Even81 and IC_Even160. Benchmarks on a quiet machine (load 4–23 %, BLAS 1, ms/step):

| case | full, `-t 1` | full, `-t 8` | chord, `-t 1` | chord, `-t 8` | target |
|---|---|---|---|---|---|
| IC_Even160 | 1.00 | 1.03 | 0.29 | 0.30 | ≤ 5 |
| icosphere(5), 10 242 nodes | 148–153 | 142–147 | 46–47 | 43–46 | ≤ 100 |

With a fast V0 sawtooth the chord target is not met (40 steps, `-t 8`: V0grad = 5: 74 ms/step;
reference V0grad = 20: 179 ms/step with 1.9 factorisations per step; full Newton 225 / 331 ms).

Open points from M2
- (Done) `bench/results.md` regenerated on an idle machine after all changes (18:21).
- (Fixed after M6) Solver allocations: the factorisation copied S into a new CHOLMOD matrix at
  every call and every solve allocated four vectors (10 242 nodes: 49 MB per full-Newton step,
  5.5 MB per chord step). Now a persistent CHOLMOD copy of S and `cholmod_l_solve2` with reused
  arrays: chord 0 bytes per step, full Newton 25 MB per step (CHOLMOD's own workspace of the
  supernodal factorisation, not avoidable from Julia).
- Shift start from the rigid-mode curvature and the METIS/AMD choice change the Newton iterates
  (not the converged results) and have no `Options` switch.

## M6 — model fixes behind flags (done)

1. `source = :density` (σ0·W_k/A0_k): mean source over the faces at equilibrium is
   mesh-independent within 5% on icosphere(2)–(4), while the legacy source drops ≈ 4× per level
   (TASK.md: 0.162 → 0.041 → 0.010); the source-driven growth of the area-weighted mean ψ in a
   Heun run is the same on icosphere(3) and (4) within 5% (`test/test_m6.jl`).
2. `volume = :constraint`: bordered Newton on (x, p) reusing the penalty factorisation
   (augmented with η∇V∇Vᵀ), one solve per iteration; works with full/chord Newton, all
   integrators, adaptive Δt and the sawtooth (`test/test_constraint.jl`). |V − V0| ≤ 4e-11·V0 at
   snapshots and ≤ 1.1e-10·V0 in intermediate stage solves (stopping test
   |V − V0| ≤ gtol·max(1, |V0|)); the penalty leaves V 2.6–3.5% below V0. Penalty with η = 1e2/1e4/1e6 converges to
   the constrained solution as O(1/η) (positions 1.7e-2 / 1.8e-4 / 2.0e-6, pressure
   16.38 / 17.554 / 17.5662 vs p = 17.5664; icosphere(3)). Cost per step equal to the penalty
   (icosphere(4), 20 steps: Euler full 35 vs 37 ms, chord 9.9 vs 11.1 ms; TR-BDF2 chord 16.6 vs
   19.0 ms; same iteration counts within 3%).
3. `volume_formula = :legacy_abs`: test with a dimpled sphere (polar cap mirrored inwards):
   Σ|det|/6 − Σdet/6 = −2·Σ_{det<0} det/6 > 0, the signed volume is translation invariant, the
   absolute one is not; both agree on star-shaped surfaces.

Independent verification (separate agent, at 132fb65): all M6 criteria PASS. The bordered
system re-derived and checked against a dense solve (7e-14), merit slope against finite
differences, KKT residual ≤ 9.9e-9 at convergence, the constrained solution independent of η
(η = 0 … 1e6 to 5e-11), cost equal to the penalty; the density source and the dimple test
discriminate (legacy: source ratio 15.5 and ψ-growth ratio 3.92, both rejected by the tests).
Bug found and fixed (ac6114e): with `:legacy_abs` on a shape with det < 0 (origin outside the
surface) chord Newton and the constraint did not converge, because their right-hand sides
were projected off the rigid motions, under which Σ|det|/6 is not invariant
(`test/test_noalloc.jl`).

## GUI extensions after M6: setup panel, ψ formulas, live controls, axes (done)

Requested by the user after M1–M6:

- `SimSetup`/`build_state` (`src/setup.jl`): a run from plain values (mesh source, initial ψ, Δt,
  V0 growth, constants, options); ψ formulas (whitelisted, compiled in a sandbox module), preset
  file, `psi_ic_formula` (level + perturbation). Built-ins as formulas give identical values.
- Live runner: `:volume` and `:params` commands, adaptive TR-BDF2 steps with `opts.adaptive`.
- Viewer: left panel (new run, Reset, ψ builder, model constants applied live), target-volume
  controls in the run panel (constant V0 slider, sawtooth on/off, growth rate), 3D axes with
  ticks, size of the shape in the overlay. A new run is built in a background task while the
  current one continues; the window switches when the new runner has its first snapshot.
- Tests: `test_setup.jl`, `test_live_controls.jl`, `test_live_controls_adaptive.jl`.
  `examples/gui_selfcheck.jl` (5 10 chord): 34/34 checks, including a switch to a 10 242-node
  run (longest frame during the switch 263 ms; the window keeps rendering while the state is
  built).
- Frame intervals with the solver paused, camera spinning, 10 242 nodes, 5 s each (quiet
  machine): without/with the setup panel and axes p95 17.9–18.2 ms, max 19.1–20.2 ms, no frame
  above 25 ms, so the panel and the axes cost nothing measurable. (In one self-check run the
  paused and replay phases showed p95 ≈ 30 ms while the user was working on the machine; the
  same build measured alone gave the numbers above.)
- Independent review of this work (subagent; it read the diff and ran its own probes): no way
  out of the formula sandbox found; ψ face order, Legendre formulas, adaptive live steps and the
  viewer's restart state machine checked. Fixed after it:
  - continuing a saved run (`psi = "file"`) solved its first step with the V0 of the last
    snapshot again (the sawtooth lagged by one step; with V0grad = 5 max |Δx| = 0.059 after 4
    steps). Now the state is the one after the last step (V0, `V0_solved`, step number); tested
    against uninterrupted fixed-step and adaptive runs, including a reset on the last step;
  - a fresh start on a saved run's mesh took that run's rest volume (the V0 label showed 1.80×
    while the run used 1.5×); now the start volume;
  - volume widgets showed the nearest slider value (growth 0.2 while 0.3 ran; the next slider
    move sent 0.2); they now show and keep the values in use. A new growth rate for a running
    sawtooth no longer resets V0;
  - a typed mesh path overrode the menu for good; a menu pick now clears it;
  - "Apply" after a failed run claimed success; it now says the run stopped, "Reset" uses the
    panel's constants (recovery from a failure caused by bad constants), and Apply / volume
    changes are refused while a new run is being prepared (they would have gone to the old run);
  - formulas: `rand` with arguments rejected (`rand(10^9)` allocated 8 GB per node), numbers
    are Float64 (`10^20` gave 7.8e18), `ϕ`, `%`, `√`, `∛`, `Inf` accepted, evaluation errors
    (`sqrt(-1)`) are `ArgumentError`s; `parse_params` accepts spaces around `=`.
  - Not changed: a `:step` queued while paused runs after the commands already queued
    (documented); "Save formula" writes to `examples/initial_conditions.txt` in the example,
    on purpose.
  - GUI probe of the fixes 10/10.

## Spherical shape constraint (`Options(shape = :sphere)`, done)

Requested by the user (variant A: nodes slide on a sphere of radius R centred at the origin;
the energy is minimised over R and the positions on the sphere).

- `src/sphere.jl`: Newton in tangential coordinates + R with the retraction
  xᵢ ← (R + δR)·normalize(uᵢ + dᵢ/R); reduced Hessian with the curvature term −(gᵢ·uᵢ)/R and the
  mixed term; rotations fixed by holding node 1 and one direction of the node closest to 90°
  from it (near-ties to the lowest index, so round-off does not change the gauge). The projected
  tangential block reuses the pattern, symbolic factorisation and allocation-free CHOLMOD calls
  of S; R and the volume term are a 2-column border. Penalty and volume constraint; all
  integrators, adaptive Δt; live command `:shape`; viewer toggle "spherical".
- Measured (this machine, 1 thread, 1 BLAS thread):
  - from the reference sphere (monopole, icosphere 2/3): 6 iterations (penalty), 7 (constraint);
    radii equal to 1e-15; E = 18.48 on the sphere vs 17.84 free (icosphere 3; free radii
    1.056–1.239, sphere R = 1.1344);
  - one Newton step from a perturbed equilibrium: residual 1.1 / 1.2e-2 / 1.2e-4 for
    perturbations 1e-2 / 1e-3 / 1e-4 (quadratic), tested;
  - 10 242 nodes, six consecutive solves (V0 + 0.01k): free 1.12–1.15 s, sphere 1.17–1.19 s,
    both 12 Newton iterations (sphere: 3 triangular solves per iteration instead of 2, slightly
    cheaper factorisations). The first version tested |∂E/∂R| < gtol (a sum over all nodes)
    and needed one more iteration per solve (+35 %); the criterion is now the mean radial force
    (∂E/∂R)/N, comparable with the per-component free criterion.
  - Allocations: as full Newton (CHOLMOD workspace; 6.45 MB per Euler step at 2562 nodes vs
    6.46 MB free); chord Newton is not used with the sphere.
- Tests: `test/test_sphere.jl` (stationarity from an independent gradient, local minimality,
  quadratic convergence for penalty and constraint, projection of the start, rotated mesh,
  Euler/Heun/TR-BDF2/adaptive/constraint runs through sawtooth resets stay spherical, large η
  approaches the constrained radius), `test_live_controls.jl` (`:shape` on and off while
  running), GUI self-check (toggle → all nodes on one sphere).

## Head formation from a uniform state (experiments, no code change)

Question (user): uniform ψ + a small perturbation, sphere as the start shape, with pumping —
does a head grow, and does the pumping have to be larger?

Setup: legacy Euler Δt = 0.02, chord Newton, free shape, start x = reference sphere (not in
equilibrium); ψ0 = 0.05 + 0.01·U(0,1) per face (seeded); V0 sawtooth from 1.5·V(sphere),
growing by `grad` per unit time, reset when V0 > rest + `amp` (volume units; V(sphere) = 4.15
for icosphere 3, so the reference default amp = 0.5 is +8 % of the rest volume). Metrics:
polarisation P = |Σ A ψ̃ ĉ| / Σ A ψ̃ (ψ̃ = ψ − min ψ; 0 uniform, ≈ 0.5 half sphere, ≈ 0.7 a cap
of 25 % of the area), connected regions above the mid-range, bulge = mean radius of the 5 %
nodes in the head direction / mean radius − 1. "Head" = one spot, max ψ − min ψ > 0.5 and
P > 0.4 over the last 10 time units. Scripts: `examples/head_formation/`; figures and runs:
`out/head_formation/` (`head_C1…C4.png`, `run_C*.jld2` for `examples/replay.jl`).

1. Default constants, constant V0 = 1.5·V, icosphere 3: ψ → 0.014 uniformly from any uniform
   start (0, 0.5, 1). The legacy source σ0·W_k scales with the face area: uniform strain
   density w = 1.5(R² − 1)² = 0.073 at R = 1.105, ψ* = σ0·A0·w = 20·0.0098·0.073. No pattern.
2. Heads do form: one cap with ψ = 1 on 21–26 % of the area, bulging out (+0.16 … +0.31 of the
   mean radius, asphericity 0.22–0.42), P ≈ 0.7. On icospheres the direction is random (seeds
   1–5: cosines between head directions −0.85 … +0.94). The uniform state is linearly
   unstable: formation time 14.5 / 20 / 25.5 / 36.5 / 46.5 for noise 1e-2 / 1e-3 / 1e-4 / 1e-6 /
   1e-8 (∝ log(1/noise), growth rate ≈ 0.43 per unit time). Without noise the symmetric
   icosphere keeps the icosahedral pattern (no head within t = 50).
3. The trigger is the inflation, not the oscillation (icosphere 3, T = 60):

   | source | sawtooth grad 1: no head | head | too much | constant V0: no head | head | too much |
   |---|---|---|---|---|---|---|
   | legacy σ0 = 20 | amp ≤ 6 (V0 ≤ 2.94·V) | amp 7–16 (V0 ≤ 3.2–5.4·V) | – | ≤ 2.0·V | 2.5–4.0·V | 5·V: ψ ≈ 1 everywhere |
   | density σ0 = 0.8 | amp ≤ 1 (V0 ≤ 1.75·V) | amp 1.5–6 (V0 ≤ 1.87–2.94·V) | amp 8: uniform, mean ψ 0.63 | 1.5·V | 1.75–2.0·V | 2.5·V: patch of 67 %; ≥ 3·V: ψ = 1 |

   The rate (grad 0.2–10) hardly matters; what matters is how far V0, hence the strain, goes.
   Too much inflation saturates a large patch or the whole surface: there is a window.
4. Mesh dependence of the legacy source (effective σ0·A0 drops 4× per refinement): head from the
   default sawtooth (amp 0.5) on IC_Even160, from amp 2 on icosphere 2, from amp 7 on icosphere 3;
   on IC_Even81 already at constant V0 = 1.5·V (the reference default). There the head always
   forms at the same place (all seeds and without noise; cos 0.93 to the 8 largest faces, face
   areas 0.050–0.116): a template of the irregular mesh, not spontaneous symmetry breaking. With
   `source = :density`, σ0 = 20·mean A0 = 1.56 on the same mesh, the direction follows the seed.
   `source = :density`, σ0 = 0.8 (≈ legacy σ0 = 20 at A0 = 0.04, i.e. icosphere 2 / IC_Even160)
   gives the same head on icosphere 3 and 4 (P 0.73, area 0.25, bulge +0.214, t ≈ 15–17.5).
5. Pumping switched off afterwards (V0 = 1.5·V constant): with the density source (σ0 = 0.8) the
   head stays although the uniform state is stable there (bistable; it shrinks to 13 % of the
   area, P 0.85, bulge +0.19). With the legacy source on icosphere 3 it vanishes within ≈ 10
   time units (ψ back to 0.014).
6. With `shape = :sphere` (no bulging possible) the head forms as well (P 0.66): the feedback
   works through the tangential stretching of the soft region. After the pumping stops the spot
   shrinks to an irregular strip (8 % of the area).
7. The spot boundaries are ragged at the mesh scale: the model has no ψ diffusion, so nothing
   sets a smooth boundary or a length scale below the mechanical one.
8. Large mesh, icosphere 5 (10 242 nodes; `big_mesh.jl`, `gui_recipe.jl`, figures
   `head_big_R1/R2/R6.png`):
   - density σ0 = 0.8, sawtooth amp 2 (grad 1): head from t ≈ 18 (icosphere 3: 14.5, 4: 16.5),
     P 0.73, area 0.25, bulge +0.215; pumping off: P 0.85, area 0.12, bulge +0.19 — the same as
     on icospheres 3 and 4; the boundary is smooth at this resolution.
   - density σ0 = 1.6, constant V0 = 1.5·V (no pumping): head from t ≈ 25 (P 0.75, area 0.23,
     bulge +0.175). The same through the viewer's setup path (`SimSetup` mesh "icosphere 5",
     ψ "0.05 + 0.01*rand()", source density, σ0 = 1.6): head from t ≈ 27.
   - legacy σ0 = 20: nothing with the sawtooth amp 8 (ψ ≈ 0.008), nor at constant 3·V (ψ 0.014)
     or 6·V (ψ 0.078). At constant 10·V a head forms, first along the icosahedral network of
     the larger faces, one spot by t ≈ 20: P 0.68, area 0.28, mean radius 1.9, bulge +0.50 —
     the shell is stretched 1.9× in length. The legacy σ0 equivalent to density σ0 = 0.8 / 1.6
     on this mesh is 1304 / 2608 (mean A0 = 6.13e-4), but the legacy source also weights the
     face-area variation of the icosphere (max/min 1.3).

Default GUI model "repo-density" (σ0 = 1.562, source density), start ψ 0.05 + 0.01·rand, T = 60,
Euler Δt = 0.02, chord Newton (2026-12-05; area = fraction with ψ > 0.5, head = contrast > 0.5
and P > 0.4; icospheres 3 and 4 agree within 2 in t and 0.02 in P):

| V0                                   | head from t | P    | area | note                     |
|--------------------------------------|-------------|------|------|--------------------------|
| constant 1.5·V                       | 28–30       | 0.75 | 0.22 | GUI start setting        |
| constant 1.75·V                      | 6           | 0.56 | 0.42 | broad head               |
| constant 2.0·V                       | —           | 0.34 | 0.65 | most of the shell        |
| sawtooth grad 1, amp 0.5 (reference) | 14          | 0.70 | 0.28 |                          |
| sawtooth grad 1, amp 1.0             | 8           | 0.64 | 0.33 |                          |
| sawtooth grad 5, amp 1.0             | 7           | 0.65 | 0.33 | rate hardly matters      |
| sawtooth grad 1, amp 1.5             | 6           | 0.61 | 0.37 |                          |
| sawtooth grad 1, amp 2.08 (0.5·V)    | 5–6         | 0.56 | 0.43 | broad head               |
| sawtooth grad 1, amp 4.15 (1·V)      | —           | 0    | 1    | uniform ψ ≈ 0.54         |
| sawtooth grad 1, amp 8.3 / 16.6      | —           | 0    | 1    | uniform ψ 0.54 / 1       |
| monopole start, constant 1.5·V       | at once     | 0.73 | 0.26 | kept                     |

(V(reference) of icosphere 3 = 4.153; amp in volume units as `SimSetup.V0amp`.) A larger
amplitude makes the head faster and broader; from ≈ 1·V on the whole shell switches on.

Cost: icosphere 3, T = 50 (2500 Euler steps): 3–8 s per run; icosphere 4: 30–45 s;
icosphere 5 (1 thread each, 6 runs in parallel): 75–114 ms per step while a pattern forms,
24.5 ms when nothing changes; the viewer-path run alone 50 ms per step (T = 40 in 101 s).

### No pumping: stretch, reference size, two heads

Constant V0 = c·V(reference) (c = stretch), reference sphere of radius R0, uniform ψ + noise
as above, T = 60 (`stretch_scan.jl`, `two_heads.jl`, `gallery.jl`; figures
`gallery_stretch_default.png`, `gallery_nonpolar.png`, `gallery_two_heads.png`).

9. Default sphere (R0 = 1, default constants, legacy source), only stretched: a head forms
   once c is large enough — icosphere 3: c = 2.5–4 (c = 5: ψ = 1 everywhere); icosphere 4:
   c ≥ 4 (c = 5: a network along the edges of the icosahedral tiling, see 11; c = 8: head on
   54 % of the area); icosphere 5: c ≥ 8 (c = 7: none); IC_Even81: already at the default
   c = 1.5 (mesh template, item 4). Density source σ0 = 0.8: c = 1.75–2.0 on any mesh.
10. What the reference size does: X → R0·X leaves the strains of x/R0 unchanged, A0 → R0²·A0,
    V → R0³·V, so E = R0²·[Σ κ A0' f + (η R0⁴)/2·(V0' − V')²]. The reference size acts only
    through η_eff = η·R0⁴ (the volume is held more tightly) and, for the legacy source
    (energy per triangle ∝ its area), σ0_eff = σ0·R0²; the density source does not change.
    The stretch c is independent of R0. Checked: R0 = 2 legacy vs R0 = 1 with σ0·4, η·16:
    max |Δψ| = 8e-8; R0 = 3 density vs η·81: x/R0 equal to 4e-13.
11. Scan R0 ∈ {1, 1.5, 2, 3, 4, 6} × c ∈ {1.05 … 5}, icosphere 3: head window in c
    | R0 | 1 | 1.5 | 2 | 3 | 4 | 6 |
    |---|---|---|---|---|---|---|
    | density σ0 = 0.195·R0² (legacy strength, no area weighting) | 2.5–4 | 2–2.5 | 1.75–2 | 1.5–1.75 | 1.3–1.5 | 1.2–1.3 |

    Always exactly one head (0.23–0.55 of the area, growing with c); below the window uniform
    low ψ, above it a large patch or ψ = 1 everywhere. With the legacy source itself the windows
    are the same, but for R0 ≥ 1.5 many runs end in a network along the edges of the
    icosahedral tiling instead of a head: the legacy source weights the slightly different
    face areas of the icosphere, and a stronger effective source turns that into a template.
    Weak volume coupling does not help: density σ0 = 0.8, R0 = 1, η = 10: a head only at c = 3;
    η = 1 and 0.1: no head at any c — the whole surface jumps from low ψ to ψ = 1. The
    competition through the common pressure is what selects one head.
12. Two heads never formed from noise (all runs above and in items 1–8). Seeded: two ψ = 1
    caps of 30° half-angle on ψ = 0.05 (density σ0 = 0.8, c = 1.75, T = 200–300):
    - opposite (180°), equal: both persist (areas 0.13/0.12 at t = 200), also with noise 0.05,
      on icosphere 4 (c = 1.75 and 2) and for the R0 = 4 equivalent (σ0 3.125, η 25 600,
      c = 1.3–1.4; at c = 1.5 they join into one non-polar region);
    - opposite, 30° and 29°: both persist (0.14/0.12 at t = 300); 30° and 28°: the smaller one
      vanishes by t ≈ 89 (also with noise); 27°: by t ≈ 29; 25°: by t ≈ 19;
    - 150° apart: both until t ≈ 120, one at t = 200; 120°: one at once.
    So a two-head state exists and is stable, but only for heads on opposite sides with nearly
    equal size; from noise the first head always wins.
    Why size does not give more heads: the model has no length scale (no ψ diffusion, no bending
    stiffness), so a head covers a fixed fraction of the surface, whatever the reference size;
    a larger reference sphere only tightens the volume coupling. A size-dependent number of
    heads would need a length scale, e.g. ψ diffusion D (spot size ∝ √(D/α)) — a model
    change, not done.

## Collaborator's code and the paper model (core done)

Collaborator's `Hydra_General` (zip `Hydra_General-master`, read only, nothing run): the same model
as the repository — ψ per face, W = A0·(tr G² + (tr G)²), κ(ψ) = κ1·e^{−βψ} + κ0, explicit Euler
with ψ clamped to [0, 1], BFGS (Optim, ForwardDiff) for the shape, volume penalty, V0 sawtooth.
Differences: η = 1000, κ1 = 150, σ0 = 50; source σ0·W/A0 (energy density); V0 advanced before
the shape solve; V0rest = V(start sphere), V0grad = 1; after every step faces with (current)
area > 0.2 are split at the centroid (`RefineSphere`, `ReducedSpheroid` keeps the 2D reference
triangles). New tools for initial states, not for the equations: start mesh
`SphereMesh_Even196.off`, a dimpled start shape (`MakeDimple`), reference triangles scaled by a
function of position (`DeformInitial`, a pre-strained reference) and a relaxation to a steady
shape (`FindDeformedSteadyState`). It is not closer to the Supplementary Text: no diffusion, no nodal φ, no osmosis or
rupture, the (tr G)² term and κ0 are still there. Only the density source and the existence of a
refinement step point that way (the paper refines by edge splitting). Reproduced as preset
`"collaborator"` (`source = :density`, new `v0_first = true`), without the refinement.

Paper model `Options(model = :paper)` (`src/paper.jl`, `test/test_paper.jl`, equations in
`docs/equations.pdf`): implemented with the paper's splitting scheme; the shape solve is the
same Newton/CHOLMOD solver as the legacy model, the φ step one factorised sparse solve
(factorisation cached for fixed Δt, α, D). Tests: membrane element analytic = AD, P1 matrices
(area, kernel, Laplace eigenvalue 2 on the sphere within 2 %), exact steady φ for a uniformly
stretched sphere, mass decay 1/(1 + αΔt)ⁿ, osmotic bookkeeping and rupture reset, adaptive vs
small fixed Δt, run files and setups.

Behaviour with the placeholder constants (icosphere(3), λ = 1.1 start, osmotic, scans in the
scratchpad, not committed):
- κ = 10: too fast, the shape solve fails within ~1 time unit.
- κ = 1–4, Emin = 0: a head starts around t ≈ 6–9, then the soft spot balloons (radius up to
  14–18) until Newton fails; φ goes slightly negative near the peak with the consistent mass
  (with `mass = :lumped` the φ matrix is an M-matrix on Delaunay meshes such as icospheres, so
  φ stays non-negative; not yet tried in these runs).
- Emin = 0.1: stable, no pattern (uniform swelling); Emin = 0.02: a head forms, φ grows unbounded.
- S_T = 0.1: periodic ruptures, no pattern; S_T = 0.12: one rupture, then the runaway as above.
  In the balloon E(φ) → 0, so E·‖ε‖ stays small and the stress criterion never fires there.
- Defaults chosen: κ = 2, S_T = 0.12, Emin = 0 (the paper's E(φ)). The runaway comes from
  E(φ) = E0·e^{−βφ} → 0 where φ grows: the membrane there loses its stiffness; a floor (Emin =
  0.1) removes it.

### Paper model: search for stable constants (scans, `examples/paper_scan.jl`)

Set-up of every run: icosphere(3) (642 nodes), start stretch λ = 1.1 with V0 = λ³·V(ref), φ0 =
steady φ of the stretch ·(1 + 0.02·(rand − 0.5)), osmotic volume with rupture, adaptive Δt
(rtol 1e-3, atol 1e-4, Δt ≤ 0.1), chord Newton. Only βκ/α matters for φ/φs, so α = β = 1 fixed
and κ (`kp`), D, Emin and S_T varied; S_T is given as a multiple sT of the stress of the start
stretch σ0 = E(φs)·(λ² − 1)/2 (S_T below σ0 ruptures in every step). Classes: "head" = φ
concentrated at one pole (polarity P = |Σ(φ − φmin)·n| / Σ(φ − φmin) > 0.2) with
(φmax − φmin)/mean φ > 0.1; "uniform" otherwise; "rupture every step" = ruptures in more than
20 % of the steps (the stress in the head stays above S_T after the volume reset).

- Scan 1 (72 runs, t ≤ 30; κ 0.5/1/2, D 3e-6/1e-3/1e-2/0.1, Emin 0/0.05, sT 1.2/1.5/∞):
  with the paper's E(φ) (Emin = 0) no run is both patterned and bounded — without rupture
  every run ends in the balloon/Newton failure (t ≈ 7–13), with rupture the sphere swells and
  ruptures periodically and stays uniform. Emin = 0.05 without rupture: a head, but V grows 6×.
  D ≥ 0.01 smooths φ out (no pattern).
- Scan 2 (81 runs, t ≤ 60; κ 1.5/2/3, D 3e-4/1e-3/3e-3, Emin 0.02/0.05/0.1, sT 1.3/1.5/2):
  52 uniform, 19 rupture every step, 10 head. sT ≤ 1.5 mostly uniform with frequent ruptures
  (period 1.7–2.7); Emin = 0.1 no pattern; a head with bounded shape and recurring ruptures:

  | κ | D | Emin | sT | ruptures by t = 60 | P | max r / mean r | note |
  |---|---|---|---|---|---|---|---|
  | 2 | 3e-3 | 0.02 | 2 | 14 | 0.90 | 1.62 | interval ~3 |
  | 3 | 3e-3 | 0.02 | 2 | 12 | 0.87 | 1.58 | interval ~3.5 |
  | 1.5 | 3e-4 | 0.05 | 2 | 18 | 0.85 | 1.44 | φmax saturates (2.7 → 2.6) |
  | 2 | 1e-3 | 0.05 | 2 | 21 | 0.91 | 1.42 | |
  | 3 | 3e-3 | 0.02 | 1.5 | 27 | 0.90 | 1.51 | |

  In most head runs the interval between ruptures shrinks with time (φ in the head keeps
  growing, the head gets softer); next to these settings lie runs that switch to rupture in
  every step, so the regime is narrow.
- Confirmation (`confirm`, t ≤ 100): on icosphere(3) with another noise seed the four best
  settings are limit cycles — κ = 2, D = 3e-3, Emin = 0.02: head (P = 0.91) and a rupture every
  2.8 ± 0.1; κ = 3: every 3.8 ± 0.1; the Emin = 0.05 settings every 1.1–1.5 with a head that
  weakens and returns. On icosphere(4) (2562 nodes, seed 1) the same constants behave
  differently: Emin = 0.05 stays uniform (φ grows uniformly to ~20, one rupture), Emin = 0.02
  gives a head that comes and goes with ruptures every ~30. Not mesh-converged: √(D/α) =
  0.02–0.05 is below the edge length (0.15 at level 3, 0.075 at level 4), so the mesh sets the
  pattern's scale.
- Resolved diffusion (`resolved`, t ≤ 60; κ 4/8/16, D 0.01/0.03, Emin 0.02/0.05, sT 2, levels 3
  and 4): a transient pattern at t ≈ 10, then φ evens out and grows uniformly (to 15–120, with
  ruptures every ~17 for Emin = 0.05); levels 3 and 4 agree for these uniform runs (φmax 17.2 vs
  17.1, rupture interval 16.7 vs 16.8). A lasting pattern remains only on level 3 with D = 0.01
  and Emin = 0.02 (κ = 16: head-like, P = 0.5, ruptures every 5.1), and it is gone on level 4.
- Finest mesh (`fine`, icosphere(5), 10 242 nodes, t ≤ 60, 4–6 min per run with 3 runs in
  parallel on the i7-9700K): κ = 4, D = 0.01, Emin = 0.02 agrees with level 4 (transient head
  at t = 10 with P 0.46 vs 0.47, then uniform, φmax 51.9 vs 52); κ = 16, D = 0.01 and the best
  level-3 setting κ = 2, D = 3e-3 likewise: a head at t ≈ 10 (P = 0.61 for κ = 2), uniform from
  t ≈ 20–30 on.
- Conclusion: with a stiffness floor the paper model is bounded, but on a fine enough mesh no
  tested setting keeps a head; the head is transient (t ≈ 10–20) and the long-time state is
  uniform swelling with occasional ruptures. The lasting heads with periodic ruptures on
  icosphere(3) are a coarse-mesh effect. Without the floor (the paper's E(φ)) the head balloons
  until the solver fails. Not explored: α, β, E0, Π, u, γ, V_reset, the start stretch, and the
  interpretations listed in CHANGES.md (rupture norm, Laplacian on S0, volume penalty).
- Fixed stretch (`fixed`, `fixed_fine`): volume kept at λ³·V(ref) (`volume_model = :schedule`,
  no osmosis, no rupture), D = 0.03 (resolved), t ≤ 60, κ chosen by β·φs = βκ·tr ε²(λ)/α.
  β·φs ≈ 0.5: the uniform state is stable (the noise decays). β·φs ≈ 1–4 (λ = 1.1 and 1.2):
  - Emin = 0 (the paper's E): blows up at t = 1–11 on levels 3 and 4 — a thin spike with φ up
    to 10²–10⁴ grows out of the sphere until Newton fails;
  - Emin = 0.02: a stationary head (no change from t ≈ 20 on), mesh-converged: λ = 1.1, κ = 9:
    P = 0.74 / 0.73 / 0.72, φmax = 3.5 / 3.2 / 3.1, max r / mean r = 1.20 / 1.19 / 1.19 on levels
    3 / 4 / 5; λ = 1.2, κ = 2: P = 0.75 / 0.74 / 0.74, max r / mean r = 1.34 / 1.33 / 1.32. Stronger
    coupling (β·φs ≈ 4) gives a flatter head (P ≈ 0.5, max r / mean r ≈ 1.1).
  So the stiffness floor is what saturates the head; in the osmotic runs it is the growing
  volume (strain, and with it φ, rise everywhere) that evens the head out again.

Speed (`bench/paper_bench.jl`, `bench/paper_results.md`; i7-9700K, 8 threads, BLAS 1 thread,
fixed Δt = 0.02): chord Newton 4.9 / 13 / 40 ms per step at 642 / 2562 / 10 242 nodes, full
Newton 12 / 52 / 248 ms; the φ step 0.03–3 ms of it. Over t ∈ [0, 4] (2562 nodes) the error
against Δt = 0.00125 halves with Δt (Δt = 0.04: 6e-3 in φ, 6e-4 in V, 2.4 s); adaptive Δt is
about as efficient (rtol = 1e-4: 4.3e-3, 2.2 s), looser tolerances are slower. Found with this
benchmark: adaptive runs with rtol ≥ 1e-3 ruptured spuriously (t ≈ 2.5; long steps overshoot the
stress through the lagged stiffness) — fixed by locating ruptures (step repeated with Δt/4 down
to 1e-3; test with S_T = 0.121, and rupture time within 0.02 of a fine fixed-step run).
For comparison, the reference BFGS took 4–17 s per step on 81–160 nodes (legacy model, M1).

Open points (see "Open questions"): κ and S_T values, the norm in the rupture criterion, a
stiffness floor, mesh refinement.

GUI (`ext/HydraFastGLMakieExt.jl`, done by a subagent in its own worktree, verified
independently with a probe that drives the viewer: all three models selected through the menu,
new run, Apply, Reset bitwise, equations panel open/close, missing-PDF message, replay of a
paper run with nodal colours): model menu, per-model constant fields, nodal φ colouring, p and S
in the overlay, equations row and "Equations PDF" button. The first opening of the equations
panel freezes the window for ~3–5 s (Makie compiles its LaTeX text plot on the main thread; the
MathTeXEngine part, ~10 s, is warmed up on a worker thread when the window opens). The V0 slider
of the run panel sends `:volume`, which in an osmotic paper run sets V once (measured: V/V(ref)
1.331 → 1.6, the next step ruptured back to 1.331); its label says so.

GUI "V(t)" switch (paper model: osmotic / fixed V0 = `volume_model = :schedule`) and "start V"
field (V0factor, λ shown): verified with a probe driving the viewer (`verify_gui3/probe_vmodel.jl`
in the session scratch, ALL OK): menus per model, exact preset V0factor (1.1³) while the field
is unchanged, start φ follows λ, fixed run at λ = 1.2 / κ = 2 / D = 0.03 / Emin = 0.02 on
icosphere(3) keeps V0 = 1.728·V(ref) without ruptures (φ 0.11–0.59 at t ≈ 14, a head forming),
equations without osmosis, run-panel slider changes the fixed V0, Reset keeps the volume model,
back to osmotic swells (V/V(ref) 1.39 after ~1 time unit). Test: `build_state` of a fixed-volume
paper setup keeps V0 and has no rupture even with S_T = 1e-6.

Mesh-independent repo model (`MODEL_PRESETS["repo-density"]`, the user's choice: a new preset,
start model of the GUI; library defaults unchanged): source σ0·W_k/A0_k with σ0 = 20 × 0.0781
(mean face area of IC_Even81) = 1.562. Monopole start, constant V0 = 1.5·V(ref), Euler Δt =
0.02, chord Newton (`scratch norm/compare.jl`), area-weighted mean ψ at t = 20 (north / south):
repo IC_Even81 0.267 (0.501 / 0.027), icosphere 2 0.121, 3 0.0145, 4 0.0036 (the head is gone,
N = S); repo-density IC_Even81 0.285 (0.542 / 0.021), icosphere 2 0.284, 3 0.275, 4 0.282,
5 0.284 (0.553 / 0.019). So on the reference mesh it is within 7 % of the repo, and on
icospheres 2–5 within 3 % of each other (icosphere 5: 38 s for T = 20). Test: σ0 matches the
mean face area of `test/data/ref_IC_Even81.jld2`; mean ψ at t = 1 equal on icospheres 2 and 3
within 5 % (legacy: −25 %).

GUI axes box (matplotlib style, replaces the axes through the origin; the user chose a box that
turns with the view over a fixed background with the sphere turning instead): probe
`verify_gui3/probe_axes.jl` (session scratch): walls behind the shape from 4 azimuths, from above
and from below, after the → key, A toggle, overlay drawn last, box rebuilt ×1.5 scales the
camera distance ×1.5. Frame time with continuous rotation (90°/s, icosphere 3, solver at full
speed, 4+1 threads, this machine): mean 18.1 / 18.2 ms and p95 22.1 / 22.5 ms with the box off /
on — the wall switching costs nothing measurable.

## Needs manual check on the user's PC

- GUI viewer (`julia --project=examples -t 7,1 examples/live_viewer.jl 5`): look and layout of the
  panel, colour bar and overlay (also on HiDPI), feel of mouse rotate/pan/zoom, clicking the
  buttons/menu/toggles by hand, smoothness while the solver runs (frame time is shown in the
  overlay), PNG/MP4 quality and playback speed (`examples/gui_selfcheck.jl` writes them to
  `out/gui_selfcheck/`, with `summary_chord_newton.txt` / `summary_full_newton.txt` from the last
  unattended runs), the direction of ↑/↓ and the upside-down view after passing a pole.
- Setup panel by hand: menus (mesh, initial ψ, perturbation), typing formulas and numbers
  (Enter is not needed), "Start new run", "Reset", "Save formula", "Apply to the running
  simulation", the target-volume slider and sawtooth toggle, the axes; whether the left panel
  fits the screen (window 1700×950 at 100 % scaling).
- Spherical shape toggle by hand (run panel "shape → spherical"): switching on and off while a
  run goes, and how the ψ pattern looks on the sphere.
- Head on the large mesh in the viewer: setup panel mesh "icosphere 5", ψ formula
  `0.05 + 0.01*rand()`, ψ source "density", σ0 = 1.6, "Start new run"; one head should appear
  around t ≈ 25–30 (headless through the same setup path: t ≈ 27).
- Model menu and equations (setup panel "model", run panel "Equations" / "Equations PDF"): the
  constant fields of each model fit the panel, the formulas are legible (also on HiDPI), the
  ~3–5 s freeze on the first opening of the equations row is acceptable, the PDF opens in the
  system viewer.
- "V(t)" and "start V" (setup panel) by hand: paper model, V(t) "fixed V0", start V 1.728
  (λ = 1.2), D = 0.03, Emin = 0.02, icosphere 4, adaptive on, "Start new run": a stationary head
  should form (headless scans: P ≈ 0.74, max r / mean r ≈ 1.33, stationary from t ≈ 20); with
  Emin = 0 the spike grows until the solver stops.
- Axes box (`A`): look of the walls, grid and labels at 1700×950 and on HiDPI, whether the home
  view frame is right (the shape now ~1/3 of the view), turning with mouse and keys.
- Initial-condition preview, Reset and amplitude (2026-12-05): picking an initial ψ, typing a
  formula + Enter or "→ formula" shows the new start on the shape, paused (Play runs it);
  Reset next to Pause/Step; the run panel's "amplitude" field (type e.g. 2 + Enter with the
  sawtooth on: the label shows the cycle time; default model, ψ 0.05 + 0.01·rand(): a head
  from t ≈ 6–8) and the setup panel's "V0 amp." field; whether the run panel still fits.
  Unattended: `examples/gui_selfcheck.jl 5 10` (chord), 40/40 checks (i7-9700K, `-t 7,1`); at
  level 3 the two "display follows the solver" checks race (14 000 steps/s, snapshot changes
  between frames) — run the self-check at level 5.

## Open questions for the user

- Paper model constants: κ (source strength) is not in Table 1 and S_T = 1.9 Pa from Table 1 is
  below the stress of the initial stretch (nondimensional 0.0043): which values were used for the
  manuscript's figures? Placeholders κ = 2, S_T = 0.12. Which norm is ‖ε‖ in the rupture
  criterion (now the largest absolute principal strain)? Should E(φ) have a floor (`Emin`)?
  Without one the soft spot balloons until the solver fails, with osmosis and also at a fixed
  volume. The scans ("Paper model: search for stable constants") found a mesh-converged
  stationary head only at a fixed stretch with a floor (Emin = 0.02); with osmosis the head is
  transient on fine meshes. Should the paper preset switch to a bounded set (e.g. Emin = 0.02,
  S_T = 2σ0, κ = 2, D = 3e-3, a head with periodic ruptures on icosphere(3) only)?
- Mesh refinement of the paper (edge splitting) and of the collaborator's code (centroid
  splitting): implement, and which one?

- Default equilibrium solver: keep `newton = :full` (current default, the path verified in M1)
  or switch to `newton = :chord`? Chord Newton meets the 10 242-node target (42–46 vs
  131–138 ms/step), stops at the same ‖∇E‖∞ < 1e-8, passes all reference tests (Track A ran the
  whole suite with `:chord` as the default: only an assertion specific to full Newton failed), and
  differs from full Newton by ≈ 1e-10 in positions. Since it changes results at that level, the
  default was left unchanged.
- Adaptive TR-BDF2 with a V0 sawtooth (`V0grad > 0`): should the stages use V0 at the stage
  times (`stage_V0 = :stage`, second order, ≈ 3× fewer solves for 25× smaller error in the
  test above) instead of V0 from the start of the step (`:start`, current default, matches the
  reference's "V0 constant during a step")? Only affects adaptive runs with V0grad > 0.
