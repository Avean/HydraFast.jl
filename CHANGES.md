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

## Equilibrium solver (M2; same model and stopping criterion)

- `newton = :chord` (modified Newton): the Cholesky factorisation of
  S + μI + η∇V∇Vᵀ is kept across iterations, solves and time steps; iterations use fresh
  gradients and one triangular solve. Refactor when ‖g_{k+1}‖₂/‖g_k‖₂ > `chord_rate` (0.5),
  after `chord_max` (8) chord iterations in a solve, after a V0 decrease (sawtooth reset), or
  when a chord step is not a descent step or fails the Armijo test. Same stopping criterion
  ‖∇E‖∞ < gtol, so results agree with full Newton within the solver tolerance (IC_Even160,
  50 legacy steps: positions 1.8e-10 after rigid alignment, ψ 3e-11; with V0grad = 20:
  4.1e-10 / 5e-11; the reference trajectories pass with `newton = :chord`). The chord
  right-hand side (and that of the volume constraint) is projected onto the complement of the
  rigid motions of the factorisation point (the energy with the signed volume is invariant under
  them; this changes x only by a rigid motion of size ≈ round-off). With
  `volume_formula = :legacy_abs` there is no projection: Σ|det|/6 is not translation invariant
  once a triangle has det < 0 (the projection made chord Newton and the constraint diverge on
  such shapes; found in the M2/M6 verification).
- Shift: before each factorisation the curvature of the rigid modes, λ_min(QᵀSQ), is estimated
  and the first shift is at least 1.5·max(0, −λ_min) (fewer failed factorisation attempts after
  a jump of V0).
- Fill-reducing ordering: METIS nested dissection or AMD, whichever gives the smaller factor
  (`EquilibriumSolver(asm; ordering=:auto)`).
- Threaded assembly (`threads`): owner-computes partition of the nodes; S, g, ∇V bitwise
  identical to the serial assembly; energy and volume sums differ by round-off.
- CHOLMOD calls without per-call copies: the solver keeps a CHOLMOD copy of the Hessian whose
  values are refreshed before each numeric factorisation, and solves with `cholmod_l_solve2`
  into reused arrays (SparseArrays internals, checked at construction with a fallback to
  `cholesky!(F, Symmetric(S))` / `F \ b`). Same factorisation and solves (results identical to
  ≤ 1e-12); per step at 10 242 nodes chord Newton allocates nothing instead of 5.5 MB, full
  Newton 25 MB (CHOLMOD's workspace) instead of 49 MB.

## Model options (M6; defaults unchanged)

- `source = :density`: ψ source σ0·W_k/A0_k (strain-energy density) instead of the reference
  σ0·W_k, which scales with the triangle area (≈ 4× smaller per refinement level). With
  `:density` the source and the ψ dynamics are mesh-independent (`test/test_m6.jl`).
  σ0 is not rescaled: on the reference meshes (unit sphere, median A0_k = 0.080 for IC_Even81,
  0.041 for IC_Even160) `:density` makes the source ≈ 12× / 25× larger than the reference one.
- `volume = :constraint`: exact volume constraint V(x) = V0 with a Lagrange multiplier p
  (pressure, stored in `SimState.p`) instead of the penalty η/2 (V0 − V)², which leaves V about
  3% below V0 (Monopole IC: V/V0 − 1 = −2.6% to −3.1% on icosphere(3)/(4), −3.5% after 50 legacy
  steps on IC_Even160). Newton on (x, p) with
  the bordered system; the block H_L is augmented with η∇V∇Vᵀ so the penalty factorisation and
  Sherman–Morrison data are reused (one triangular solve per iteration, same cost as the
  penalty); Armijo line search on the augmented Lagrangian. Converged when
  ‖∇ΣG − p∇V‖∞ < gtol and |V − V0| ≤ gtol·max(1, |V0|). Works with full and chord Newton, all
  integrators and adaptive Δt. As η → ∞ the penalty solution converges to it (η(V0 − V) → p,
  x error O(1/η); `test/test_constraint.jl`). The TR-BDF2 stage energies use the same constraint.
- `shape = :sphere` (requested by the user after M6; no reference counterpart): the shape is
  constrained to a sphere centred at the origin. Every node stays on |x| = R and the equilibrium
  minimises the same energy (penalty or volume constraint) over R and the node positions on the
  sphere; the ψ dynamics are unchanged. Newton in tangential coordinates plus R with the
  retraction xᵢ ← (R + δR)·normalize(uᵢ + dᵢ/R) and the reduced (Riemannian) Hessian including
  the sphere's curvature term −(gᵢ·uᵢ)/R; the three rotations are fixed by holding node 1 and
  one direction of a second node (energy unchanged, see `src/sphere.jl`). The tangential block
  is written into the Hessian matrix in place (same pattern and symbolic factorisation); R and
  the volume term are a two-column border (2×2 Schur complement). Converged when every
  tangential force component and the mean radial force (∂E/∂R)/N are below gtol. With
  `volume = :constraint`, R is rescaled after each step so that V = V0 exactly. Positions not
  on such a sphere are first projected onto |x| = mean |xᵢ|. Always full Newton (`newton` is
  ignored). Quadratic convergence and minimality are tested (`test/test_sphere.jl`); live
  switching with the runner command `:shape`.
- `volume_formula = :legacy_abs` (see "Numerical" above): reference Σ|det|/6, which
  overestimates V for surfaces that are not star-shaped with respect to the origin (e.g. a
  dimple) and is not translation invariant; kept only for comparison.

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
- Adaptive runs and Newton (TASK.md §6): a stage solve that does not converge in `maxit`
  iterations (`NewtonConvergenceError`) rejects the attempt and retries it with Δt/2; a stage
  that needed more than 15 Newton steps with a fresh factorisation limits the next Δt to half
  the current one. Fixed-step runs are not changed (a non-converged solve throws
  `NewtonConvergenceError`, previously an `ErrorException`).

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
- The live runner moves recorded snapshots into the history with `trylock` (the solver never
  waits for a reader; snapshots wait in a solver-local buffer while a reader holds the lock),
  and `live_history(r, i)` clamps `i` to the current number of entries (the history can be
  thinned concurrently).
- The examples (`live_viewer.jl`, `gui_selfcheck.jl`) use `newton = :chord` and one BLAS thread.
- Additions without a reference counterpart (no effect on runs that do not use them):
  - Setup panel in the live viewer and `SimSetup`/`build_state`: start a new run on another
    mesh (icosphere, `.off`, Hydra_General IC, saved run) with another initial ψ, Δt, V0 growth,
    integrator and model options; "Reset" restarts the current run from its first snapshot
    with the model constants of the panel. A saved run given with ψ `file` continues exactly as
    the uninterrupted run would (state after the last step, including the target volume of the
    next step); any other start on its mesh uses the start volume as the rest volume.
  - Initial ψ from formulas (`initial_psi(formula, X, tris)`, `psi_formula`; whitelisted
    syntax, compiled in a sandbox module), from Julia functions, from a preset file
    (`read_psi_presets`/`save_psi_preset`) and from the builder `psi_ic_formula` (level plus
    noise, Gaussian bump, cap, Legendre or azimuthal mode). The face value is the mean of the
    nodal values, as for the built-in conditions; the built-ins expressed as formulas give
    identical values (tested). Numbers in formulas are floating point (integer exponents stay
    exact powers).
  - Live runner commands `:volume` (new target-volume schedule: constant V0 or sawtooth, applied
    from the next step, V0 set to the rest value at once, except that a new growth rate for a
    running sawtooth keeps the current V0) and `:params` (new model constants from
    the next step; the kept factorisation is discarded). A run changed this way is no longer a
    run of one parameter set; `live_run` reports the values in use when it is called.
  - The live runner takes adaptive TR-BDF2 steps when `opts.adaptive` is set (before, it took
    fixed steps of the given Δt with any options).
  - 3D axes with ticks through the origin and the size of the shape (x/y/z extent, largest
    radius) in the overlay.
  - "spherical" toggle in the run panel: switches `shape = :sphere` on or off while the
    simulation runs (`:shape` command); new runs and Reset use the toggle's setting.
  - Model menu in the setup panel (`MODEL_PRESETS`: repo, collaborator, paper): fills the
    constants and V0 growth, and sets the model options and start volume of the next run. The
    constant fields follow the model (paper: η α β E0 Emin κ D w0 Π u γ ST Vreset); the
    integrator menu offers Euler only for the paper model and the collaborator's V0-first
    order. With the paper model a built-in initial condition in the formula field is replaced
    by the steady φ of the start stretch plus 0.005·rand() (a typed formula is kept).
  - Paper model display: φ per node coloured smoothly over each face, auto colour range on,
    colour bar "φ", overlay with p and S. Reset of a paper run restarts from the first snapshot
    with its volume and solute content (bitwise the same trajectory, tested in the probe).
  - "Equations" (run panel): a row below the 3D view with the equations and constants of the
    running model (`show_equations!`); "Equations PDF" opens `docs/equations.pdf` in the
    system viewer (`open_equations_pdf`). LaTeX is compiled once on a worker thread after the
    window opens (MathTeXEngine is not used from two threads; FreeType calls are locked).
  - Viewer keyword `autorange` now defaults to `nothing` = on for the paper model's φ, off for ψ
    (as before for the legacy models).
  - Setup panel "V(t)" (paper model): "osmotic" (the preset, `volume_model = :auto`: swelling
    with rupture) or "fixed V0" (`volume_model = :schedule`: the target volume stays at start V,
    or follows the sawtooth with V0 growth > 0; no osmosis, no rupture; the run panel's V0
    slider changes it while running). The legacy models offer "fixed V0" only. Field "start V":
    start/rest target volume as a multiple of V(reference) (`SimSetup.V0factor`, before set only
    by the model choice), with the stretch λ = (start V)^(1/3) next to it; the paper model's
    automatic start φ follows it. The run panel's V0 labels say "× V(ref)" (was "× start
    volume", the same number) and, for an osmotic run, that the slider sets V once.
  - Model `"repo-density"` (`MODEL_PRESETS`, GUI menu "repo, mesh-independent"): the repo
    model with the source normalised by the face area (`source = :density`, σ0·W_k/A0_k) and
    σ0 = 1.562 = 20 × 0.0781, the mean face area of the reference mesh `IC_Even81`
    (`MEAN_FACE_AREA_EVEN81`), so on that mesh the mean source is the repository's. It is the
    start model of `examples/live_viewer.jl` (new 4th argument `model`; `repo` gives the
    reference exactly). The library defaults (`Options()`, `Params()`) are unchanged.
    `model_name` returns `"repo-density"` for `source = :density` without `v0_first`.
  - Axes box instead of the axes through the origin: of the cube [−L, L]³ (L = 1.2 × the
    largest distance of the shape from the origin) the three faces on the far side of the
    camera are drawn, light grey with grid lines at the ticks, tick labels along the outer
    edges of the floor (x, y) and of a side wall (z). The box turns with the view; a wall
    switches to the opposite face when the camera crosses its coordinate plane, so the walls
    are always behind the shape. The home view (and `R`) shows the whole box (the shape looks
    ~10 % smaller than before); when the box is rebuilt for a grown or shrunk shape, the
    camera distance changes in proportion. The overlay text is drawn after the walls.
  - Sawtooth amplitude: `SimSetup(V0amp=0.5)` (threshold = rest + V0amp; the default is the
    reference's +0.5), field "V0 amp." in the setup panel and a typed "amplitude" field in the
    run panel (any positive value, Enter applies it to the running sawtooth). The `:volume`
    command keeps the current V0 when only the growth rate or the threshold of a running
    sawtooth changes (before: only for the rate); above a lowered threshold it returns to the
    rest value at the next step.
  - A new initial condition in the setup panel (ψ menu, formula + Enter, "→ formula") is shown
    at once as the start of a paused run (Play runs it); before, it was used only by "Start new
    run". "Reset" moved from the setup panel to the run panel next to Pause/Step, and keeps a
    paused run paused (before: it always started running).

## Model choice: collaborator's version and the paper model (additions; defaults unchanged)

`Options()` and `Params()` still give the reference model; everything below is switched on by
an option or a preset.

- `Options(v0_first = true)` (explicit Euler only): the target volume is advanced before the
  shape solve, as in the collaborator's version of `Hydra_General` (`hydra_3d_main.jl`,
  `RunSimulation`). Default `false` = reference order (solve with V0ⁿ, then advance).
- `MODEL_PRESETS` (`src/models.jl`): `"repo"` (reference, the defaults), `"collaborator"`
  (η = 1000, κ1 = 150, σ0 = 50, source σ0·W/A0 = `source = :density`, `v0_first = true`,
  volume formula Σ|det|/6, start volume V(reference), pumping 1 per unit time; its mesh
  refinement — a face with area > 0.2 is split at its centroid — is not reproduced), `"paper"`.
  `model_equations`/`model_constants` give the simulated equations as LaTeX (GUI) and
  `docs/equations.pdf` documents all three models. `SimSetup(V0factor = …)` sets the start
  volume as a multiple of the reference volume (default 1.5 = reference).
- `Options(model = :paper)`: the model of the manuscript's Supplementary Text (`src/paper.jl`):
  nodal φ (P1) with diffusion, membrane energy Σ A0_k·E̅_k/2·tr ε_k² (no (tr ε)² term),
  E(φ) = E0·e^{−βφ}, source κ·tr ε², implicit Euler for φ with the consistent mass matrix,
  osmotic swelling with rupture; the paper's splitting scheme per step (osmosis explicit →
  shape solve → φ implicit → rupture test). New constants in `Params` (`E0`, `Emin`, `kp` = κ,
  `D`, `w0`, `Π`, `u`, `γ`, `ST`, `Vreset`) and options `volume_model` (`:auto`, `:schedule`,
  `:osmotic`), `mass` (`:consistent`, `:lumped`). Interpretations where the text is not explicit:
  - the volume in the penalty [14] is the exact volume of xⁿ⁺¹ (the paper linearises it with
    the area vectors of step n; O(Δt) difference),
  - the Laplacian acts on the reference surface (Δ_{S0} in [7]; [17] is printed with x),
  - ‖ε‖ in the rupture criterion is the largest absolute principal strain,
  - the load b of the φ step uses the strain of xⁿ⁺¹ (step 3 follows step 2),
  - η = 1/ε = 100 (not given in the paper), κ = 2 and S_T = 0.12 are placeholders (κ is not in
    Table 1; Table 1's S_T = 1.9 Pa gives 0.0043, below the stress of the initial stretch, so
    the sphere would rupture in every step),
  - after a rupture V = S = V_reset (osmotic balance; default: the initial volume),
  - the paper's mesh refinement (edge splitting) is not implemented.
- `Options(model = :paper, adaptive = true)`: the same splitting scheme with Δt from a local
  error estimate (h²/(h + h_prev)·‖φ̇ⁿ⁺¹ − φ̇ⁿ‖∞ and the same for V, tolerances `rtol`/`atol`);
  a step whose shape solve fails is repeated with Δt/2; a step that ends in a rupture is
  repeated with Δt/4 until Δt ≤ 1e-3 (ruptures located in time; long steps overshoot the stress
  through the lagged stiffness of the splitting and would rupture where short steps do not).
  Fixed Δt (the default) is the paper's scheme exactly.
- Element backends carry a material (`AnalyticElements(MembraneMaterial())`,
  `ADElements(LegacyMaterial())`); the legacy material is bit-identical to before (tested).
- Snapshots have the pressure `p` and the osmolyte content `S` (NaN where not defined); run files
  store both, older files load with NaN (format version unchanged).
- Live `:params`: `ST = Inf` (no ruptures) and `Vreset = NaN` (initial volume) are accepted.
