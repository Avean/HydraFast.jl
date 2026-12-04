# HydraFast.jl — progress notes

Machine: Intel i7-9700K (8 cores, no HT), 32 GB, GTX 1080 Ti, Windows 11, Julia 1.11.4.
This development machine is the target machine of TASK.md, so all timings below are target-machine
numbers unless stated otherwise.

No git remote is configured, so the "push" step of CLAUDE.md is skipped (commits are local only).

## Status

| Milestone | State |
|---|---|
| M1 core, legacy-exact | done |
| M2 threads, chord Newton | – |
| M3 Heun, TR-BDF2, adaptive Δt | done |
| M4 GUI viewer | – |
| M5 analytic element derivatives | – |
| M6 model fixes behind flags | – |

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

Open points from M3
- A Newton failure (maxit) inside an adaptive stage throws instead of shrinking Δt.
- The Heun reference dominates `test_integrators.jl` time and is sensitive to machine load.

## Needs manual check on the user's PC

(none yet)

## Open questions for the user

- Adaptive TR-BDF2 with a V0 sawtooth (`V0grad > 0`): should the stages use V0 at the stage
  times (`stage_V0 = :stage`, second order, ≈ 3× fewer solves for 25× smaller error in the
  test above) instead of V0 from the start of the step (`:start`, current default, matches the
  reference's "V0 constant during a step")? Only affects adaptive runs with V0grad > 0.
