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
| M3 Heun, TR-BDF2, adaptive Δt | – |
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

## Needs manual check on the user's PC

(none yet)
