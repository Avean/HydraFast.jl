# Deviations from the reference (Hydra_General)

Every behavioural difference between HydraFast and `Hydra_General` is listed here, with the
option that switches it. Defaults reproduce the reference unless stated otherwise.

## Numerical (same model, same results within solver tolerance)

- Stretching energy from the deformed metric `g = [e_i·e_j]` instead of a 2D projection with
  `acos` (same invariants; differences at round-off level).
- Quasi-static mechanics with a sparse Newton method (CHOLMOD, adaptive shift,
  Sherman–Morrison for the rank-one volume term) instead of dense BFGS with ForwardDiff on the
  whole energy. Same stopping criterion ‖∇E‖∞ < 1e-8; the minimiser differs only within that
  tolerance and by rigid motions (the energy has no traction).
- Interleaved DOF layout `[x1 y1 z1 x2 …]` internally; conversion functions are provided.
- Triangles are reordered once so that `det(x1,x2,x3) > 0` on the reference sphere (`Mesh.flipped`
  records which). W and V are invariant under this reordering.
- Signed volume Σ det(x1,x2,x3)/6 with oriented triangles is the default (`volume_formula=:signed`);
  it equals the reference `SphereVolume` (Σ|det|/6) for star-shaped surfaces.
  `volume_formula=:legacy_abs` uses the reference formula.

## Output and conventions

- `Snapshot.V0` is the target volume used in the equilibrium solve that produced the snapshot
  (for the initial snapshot: `V0rest`). In the reference, `Simulation.V0vec[t]` is the value used
  in step `t`; hence `run.snapshots[t+1].V0 == V0vec[t]`. `export_simulation` writes
  `V0vec = [s.V0 for s in snapshots]` (same convention as `Snapshot.V0`).
- Exported `Spheroid`/`Simulation` files store the types `HydraFast.Spheroid` and
  `HydraFast.ReferenceSimulation`; in the reference environment load them with a JLD2 `typemap`
  (see `legacy/README.md`). Triangles are exported in their original vertex order.
- `initial_psi(:random, …)` draws one random number per (face, node) evaluation, as the
  reference `psiRandom` does (a shared node gets a different value in each face).

## Time integration (M3; default integrator unchanged)

- `integrator = :heun` (RK2, 2 equilibrium solves per step) and `integrator = :trbdf2`
  (TR-BDF2, γ = 2 − √2; each implicit stage ψ_k = a_k + b_k·W_k(x) is solved as one
  minimisation of Σ G_k(W_k) + η/2 (V0 − V)² with G_k'(w) = κ(a_k + b_k w)). Like the
  reference loop, a step starts from the current x (a run from the undeformed sphere sees
  W = 0 in the first evaluation of F); all stages of a fixed step use V0 from the start of the
  step, and V0 then follows the reference rule `V0 > V0thresh ? V0rest : V0 + Δt·V0grad`.
- Clamp (`clamp = true`) after every stage (Heun: ψ* and ψⁿ⁺¹; TR-BDF2: ψ^γ and ψⁿ⁺¹).
  If the clamp changes ψⁿ⁺¹ in TR-BDF2, x is re-equilibrated for the clamped ψ (one extra
  solve). While the clamp acts both methods are only first order; `simulate` logs one warning
  per run and `StepStats.clamp_active` marks the steps.
- Adaptive Δt (`integrator = :trbdf2, adaptive = true`; `simulate(state, tend::AbstractFloat;
  Δt0, saveat)`, `adaptive_step!`): embedded error estimate of Hosea & Shampine (1996),
  max-norm with atol + rtol·max(|ψⁿ|, |ψⁿ⁺¹|), step factor min(5, max(0.2, 0.9·err^(−1/3))),
  bounds dtmin/dtmax. The target volume is a continuous-time sawtooth:
  V0(t) = V0rest + V0grad·(t − t_reset), reset to V0rest exactly when it reaches V0thresh
  (steps are truncated to end there), so V0 ∈ [V0rest, V0thresh). The reference and fixed-step
  runs instead update V0 after each step with `V0 > V0thresh ? V0rest : V0 + Δt·V0grad`, so the
  V0 used in solves overshoots V0thresh by up to Δt·V0grad and the reset comes one step after
  the threshold is exceeded. Stage V0: value at the step start (`stage_V0 = :start`, default) or
  at the stage times (`:stage`, keyword of `adaptive_step!`/`simulate`). After a reset, x is
  re-equilibrated for V0rest before the next step (`reequilibrate = true`). Snapshots of
  adaptive runs are taken at every step or exactly at the `saveat` times (steps are truncated to
  hit them).

## Element derivatives (M5)

- `Options(elements=:analytic)` (default): hand-derived element gradient and Hessian instead of
  ForwardDiff. Same model; results agree with the AD backend (`elements=:ad`) to round-off (shapes
  1e-15 after rigid alignment, ψ 2e-16, same Newton iteration counts). At a triangle with
  det(x1,x2,x3) = ±0 exactly, the `AbsVolume` Hessian uses the same sign as its gradient
  (ForwardDiff's nested-dual Hessian is inconsistent there).

## GUI (M4)

- The viewer is a package extension (`using GLMakie` loads it); the core package and the tests
  do not load GLMakie. On Windows the open viewer raises the render thread priority and requests
  1 ms timer resolution (both undone on close; keywords `boost_priority`, `hires_timer`).
