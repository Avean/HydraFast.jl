# TASK: HydraFast.jl — fast solver for the Hydra mechanochemical shell model

You are implementing a fast, tested Julia package that reproduces and replaces the
simulation core of the reference code `Hydra_General`
(https://github.com/dietmaroelz/Hydra_General, Julia, 2023). A working prototype
already exists in `prototype/`. Your job is to turn it into a clean package, verify it
against the reference, and add the speed-ups and integrators listed below.

Work milestone by milestone (M1 → M6). Finish each milestone with passing tests and a
commit before starting the next, then continue with the next one without waiting for
confirmation (see “Autonomy” in CLAUDE.md). Do not start Phase 3 (SI model) unless asked.

---

## 1. The reference model (what `Hydra_General` computes)

Nondimensional, closed triangulated surface (sphere of radius R = 1 as reference).

- Unknowns: node positions x ∈ R^{3N}; chemistry ψ_k, **one value per triangle** (P0).
- Per-triangle stretching energy, with e1 = x2 − x1, e2 = x3 − x1 of the deformed triangle,
  metric g = [e_i·e_j] (2×2), reference metric g0 and reference area A0:

  G = (g g0⁻¹ − I)/2,    W_k(x) = A0_k · ( tr(G²) + (tr G)² )

  (The reference code builds the same invariants via a 2D projection with `acos`;
  the metric form is identical and cheaper.)
- Stiffness: κ(ψ) = κ1·exp(−βψ) + κ0.
- Total energy: E(x; ψ, V0) = Σ_k κ(ψ_k)·W_k(x) + η/2·(V0 − V(x))².
- Volume (reference): `SphereVolume` = Σ_k A_k (c_k·n̂_k)/3 with n̂_k flipped so that
  c_k·n̂_k ≥ 0, i.e. Σ|det(x1,x2,x3)|/6. For star-shaped surfaces this equals the signed
  volume with consistently oriented triangles.
- Constants: η = 100, κ0 = 5, κ1 = 50, σ0 = 20, α = 1, β = 5 (ξ = 1 is defined but unused).
  V0target = 1.5 · V(reference mesh).
- Time loop (`RunSimulation(InitialSphere, T, Δt; V0grad=0, V0rest=V0target, V0thresh=V0rest+0.5)`):
  for t = 1..T:
  1. ψ ← clamp(ψ + Δt·(σ0·W(x) − α·ψ), 0, 1)        (explicit Euler; W uses the *current* x)
  2. x ← argmin_x E(x; ψ, V0vec[t])                  (quasi-static mechanics, warm start)
  3. V0vec[t+1] = V0vec[t] > V0thresh ? V0rest : V0vec[t] + Δt·V0grad
  Note: at t = 1, x is the undeformed reference sphere, so W = 0 in the first ψ update.
  Legacy mode must reproduce this exactly.
- Reference minimiser: `Optim.BFGS(linesearch=BackTracking())`, `autodiff=:forward`,
  default tolerance ‖∇E‖∞ < 1e-8, `time_limit=300` (throws if not converged).

Why it is slow (measured): ForwardDiff on the whole energy costs O(N²) per gradient
(160 nodes: 120 ms and 255 MB allocated per gradient; 634 nodes: 1.6 s and 4 GB);
dense BFGS restarts every step (80–250 iterations); type-unstable globals and allocations.
Result: ≈2 s/step (81 nodes), ≈10 s/step (160), 634 nodes does not converge within 300 s.

## 2. What the prototype already shows (`prototype/`)

Measured on a 2-vCPU Xeon @ 2.1 GHz (slow machine), Julia 1.13:

| nodes | reference step | prototype step | prototype Newton its/step |
|---|---|---|---|
| 81 | ≈2 s | 3 ms | 2 |
| 160 | ≈10 s | 6 ms | 2 |
| 642 | fails | 25 ms | 2 |
| 10 242 | – | 0.55 s | 2 |
| 40 962 | – | 3.4 s | 2 |

Correctness vs reference: energy identical, gradient max diff 6e-14, positions after
3 steps equal to 5e-8 after removing rigid motion (Kabsch), ψ equal to 1e-9.

Cost split at 10 242 nodes: energy 0.3 ms, gradient 5 ms, gradient+Hessian assembly 87 ms
(dominated by ForwardDiff second derivatives), Cholesky refactorisation 149 ms, one solve 8 ms.
Threaded assembly scaled 1.8× on 2 threads; CHOLMOD refactorisation did not scale.

Files:
- `fast.jl` — mesh struct, element energy, sparse assembly, Newton solver, legacy time loop.
- `validate.jl`, `orig_harness.jl` — run the reference code (needs the Hydra_General repo,
  env `HYDRA_REPO`) and compare energy, gradient, trajectory.
- `scale.jl` — icosphere generator and scaling benchmark.
- `trbdf2_test.jl` — spectrum of the reduced ψ-Jacobian; Euler vs Heun vs TR-BDF2.
- `threads_test.jl` — threaded assembly with per-thread buffers.

Treat `prototype/` as read-only reference material. Port, do not import it.

## 3. Package layout

```
HydraFast/
  Project.toml            # deps: StaticArrays, ForwardDiff, SparseArrays, LinearAlgebra, JLD2, Printf
  src/HydraFast.jl
  src/params.jl           # Params struct (all constants), Options struct (all switches)
  src/mesh.jl             # Mesh (oriented triangles, g0inv, A0, N), OFF reader, icosphere, Hydra_General IC import
  src/elements.jl         # W, V per triangle; gradient & Hessian (AD first, analytic later)
  src/assembly.jl         # sparsity pattern + nz map; serial and threaded assembly
  src/solver.jl           # equilibrium solver: Newton, chord Newton, volume penalty / constraint
  src/integrators.jl      # Euler (legacy), Heun, TR-BDF2 (fixed and adaptive Δt)
  src/simulate.jl         # run loop, V0 sawtooth, snapshots at output times
  src/io.jl               # save/load (JLD2), export to Hydra_General's Spheroid format
  ext/HydraFastGLMakieExt.jl  # GUI viewer (weak dependency GLMakie), see M4
  test/runtests.jl
  bench/benchmarks.jl
  legacy/                 # harness that runs Hydra_General unchanged for comparison
  prototype/              # given material, read-only
```

Rules: no non-const globals; concrete field types; `SVector`/`SMatrix` for element data;
no allocations in inner loops (check with `@allocated`); interleaved DOF layout
[x1 y1 z1 x2 …] internally; plotting (GLMakie) stays out of the core package (GUI is a package extension, M4).

## 4. Milestones

### M1 — core, legacy-exact (must)
1. `Params`, `Options` (e.g. `Options(integrator=:euler, volume=:penalty, source=:legacy, clamp=true)`).
2. Mesh from: Hydra_General IC `.jld2` (struct `Spheroid(Nodes::Matrix, Triangles::Vector{Vector{Int}}, Psivals::Vector{Float64})`,
   key `"s"`), `.off` files (header `OFF nv nf 0` on line 1, 0-based faces), icosphere(level).
   Orient every triangle once so that det(x1,x2,x3) > 0 on the reference sphere.
3. Elements with ForwardDiff on `SVector{9}` (as in prototype).
4. Serial assembly with a precomputed sparsity pattern and entry→nzval map.
5. Newton equilibrium solver:
   - Hessian H = Σκ∇²W − η(V0−V)∇²V (sparse) + η∇V∇Vᵀ (rank 1 → Sherman–Morrison, two solves).
   - CHOLMOD `cholesky(Symmetric(S); shift=μ)` then `cholesky!(F, …)` to reuse the symbolic analysis.
   - Adaptive shift μ (rigid modes make H singular; it can also be indefinite): start 1e-10·scale,
     ×10 on `PosDefException`, ÷100 after success.
   - Armijo backtracking with round-off allowance: accept if E(x+t·d) ≤ E + 1e-4·t·slope + 1e-12·|E|.
   - Stop when ‖∇E‖∞ < 1e-8 (same criterion as the reference).
6. Legacy Euler time loop identical to `RunSimulation` (including the t = 1 quirk and the clamp).
7. Tests (acceptance):
   - energy and gradient vs reference `EnergyFunctional` on `IC_Even81` and `IC_Even160`: rel. diff ≤ 1e-12;
   - 3 steps, Monopole IC (ψ = 1 for θ < π/2, face value = mean over its nodes), Δt = 0.02:
     positions after Kabsch alignment ≤ 1e-6, ψ ≤ 1e-8 vs reference;
   - invariance of E under random rotation + translation.
   Reference data are generated by `legacy/` (needs `HYDRA_REPO`) and stored in `test/data/`,
   so the comparison tests run without the reference repo.
   With Optim ≥ 2.0 the reference needs `autodiff=AutoForwardDiff()` (ADTypes) instead of
   `autodiff=:forward` — patch only inside `legacy/`, never edit the reference repo.

### M2 — use the cores; fewer factorisations (must)
1. Threaded assembly (`julia -t 8`; target machine: Intel i7-9700K, 8 cores, no HT).
   Per-thread buffers + threaded reduction (as in prototype) or triangle colouring.
   Must match serial to ≤ 1e-12 relative.
2. Chord / modified Newton: keep the factorisation across iterations and time steps;
   iterate with fresh gradients only; refactor when the contraction factor
   ‖g_{k+1}‖/‖g_k‖ > 0.5, after 8 chord iterations, or after a V0 reset.
   Same stopping tolerance as M1. Cache F \ ∇V per factorisation (one solve per iteration).
3. `bench/benchmarks.jl`: time per step for icospheres with 642, 2562, 10 242, 40 962 nodes,
   with `-t 1` and `-t 8`; print the split (assembly / factorisation / solves / iterations).
   Targets on the i7-9700K: ≤ 5 ms/step at 160 nodes, ≤ 0.1 s/step at 10 242 nodes.

### M3 — better time integration (must)
Facts established by the prototype (keep them in mind, do not re-derive):
- The reduced ψ-dynamics ψ' = F(ψ) = σ0·W(x*(ψ)) − αψ has Jacobian
  J = −αI + σ0·Bᵀ H⁺ B |D| (B = [∇W_k], D = diag κ'(ψ) < 0) → real eigenvalues ≥ −α.
  The system is NOT stiff (measured spectrum ⊂ [−1, −0.73]); Δt is limited by accuracy only.
- Because ψ is per face and depends only on W_k, every implicit stage ψ_k = a_k + b·W_k(x)
  reduces to minimising a modified energy
  Φ(x) = Σ_k G_k(W_k(x)) + η/2 (V0 − V)²,  G_k(w) = κ0·w + κ1·e^{−β a_k}·(1 − e^{−β b w})/(β b),
  so each stage uses the same Newton/chord machinery.

Implement:
1. Heun (RK2) — explicit, 2 equilibrium solves per step.
2. TR-BDF2 (γ = 2 − √2), fixed Δt:
   - stage 1 (trapezoid to t+γΔt): d1 = 1 + γΔtα/2, a = (ψⁿ + γΔt/2·F(ψⁿ))/d1, b = (γΔt/2)σ0/d1;
     solve Φ_{a,b}; ψ^γ = a + b·W(x^γ).
   - stage 2 (BDF2): c2 = (1−γ)/(2−γ)·Δt, d2 = 1 + c2α,
     r = ψ^γ/(γ(2−γ)) − (1−γ)²/(γ(2−γ))·ψⁿ, a = r/d2, b = c2σ0/d2; ψⁿ⁺¹ = a + b·W(xⁿ⁺¹).
3. Adaptive Δt for TR-BDF2 with the standard embedded error estimate
   (Hosea & Shampine 1996), accept/reject, Δt_max, and step truncation at V0 resets.
4. Clamp: with `clamp=true` apply after each stage (order drops when active; log a warning
   when the clamp is active). Tests should use cases where the clamp is inactive.
5. Tests (642-node icosphere, Monopole IC, start from mechanical equilibrium, t_end = 2,
   reference = Heun with Δt = 0.00125): observed order ≈1 (Euler), ≈2 (Heun, TR-BDF2).
   Sanity values from the prototype (max|ψ − ψ_ref|): Euler Δt=0.02 → 2.7e-3;
   Heun Δt=0.2 → 1.9e-3; TR-BDF2 Δt=0.2 → 4.4e-4; TR-BDF2 Δt=0.5 → 2.8e-3.

### M4 — interactive GUI viewer (must)
A viewer that shows the simulation live and replays stored runs. It lives in a package
extension (`ext/HydraFastGLMakieExt.jl`, weak dependency GLMakie) so the core stays light.

Display
- The deformed surface; morphogen ψ shown as colour **per triangle** (ψ is P0: give each face its
  own three vertices so colours do not blend; update positions and colours in place every frame).
- Colour bar with fixed or auto range, selectable colormap, optional mesh edges, light shading.
- Overlay text: simulation time t, step, Δt, current V0 and V, Newton iterations, ms per step.

Controls
- Mouse: drag to rotate, wheel to zoom, right-drag to pan (Makie 3D camera).
- Keyboard: ←/→ rotate azimuth, ↑/↓ rotate elevation (fixed angle per key press, smooth
  repeat while held), +/− zoom, `R` reset view, `Space` pause/resume, `S` single step when paused.
- Buttons/sliders: play/pause, simulation speed (steps per frame or real-time factor),
  time slider for replay of stored snapshots, screenshot (PNG) and record video (MP4).

Threading (display must stay smooth while the simulation runs)
- Rendering and event handling stay on the main thread (GLMakie/OpenGL requirement).
- The simulation runs in a separate task on worker threads (`Threads.@spawn`).
  Start Julia with an interactive thread reserved, e.g. `julia -t 7,1` on the 8-core i7-9700K,
  and limit threaded assembly to the default pool so one core is left for the GUI. Check which
  pool the main thread belongs to in the installed Julia version and verify the real core usage.
- Communication: the simulation publishes immutable snapshots (copies of x, ψ, t, stats) into a
  lock-protected "latest snapshot" slot or a `Channel` of size 1 (drop old frames, never block the
  solver); the GUI polls the slot on its own frame timer (target 60 FPS) and updates Observables.
  The GUI never touches solver buffers; the solver never waits for the GUI.
- Pause/step/speed commands go from GUI to solver through an atomic flag or a command Channel.
- Keep the solver allocation-free in its inner loops so GC pauses do not cause stutter.

Acceptance
- Live run of a 10 242-node icosphere on the i7-9700K: the view rotates smoothly (no visible
  stutter) while the solver runs; frame time measured and shown in the overlay.
- Replay of a saved run with the time slider; export of a short MP4.
- Works without GUI: the core package and tests must not load GLMakie.

### M5 — analytic element derivatives (should)
Hand-derive ∇W and ∇²W (9×9) for W = A0(tr G² + (tr G)²) as a function of e1, e2,
and ∇V, ∇²V (V = x1·(x2×x3)/6). Keep ForwardDiff as a test oracle (≤ 1e-10).
Goal: assembly ≥ 3× faster than the AD version.

### M6 — model fixes behind flags (should; defaults stay legacy)
These are bugs/choices found in the reference; they change results, so they must be switchable:
1. `source=:density` — use σ0·W_k/A0_k (energy density). The legacy source σ0·W_k scales with
   triangle area, so the chemistry slows down 4× per refinement level (measured mean source
   0.162 → 0.041 → 0.010 for 162/642/2562 nodes). Add a mesh-independence test.
2. `volume=:constraint` — exact volume constraint with a Lagrange multiplier p (bordered system,
   same cost as Sherman–Morrison) instead of the soft penalty η = 100 (which leaves V ≈ 3% below V0).
3. Signed volume is the default in the fast code; provide `volume_formula=:legacy_abs` only for
   comparison (the legacy formula overestimates V for non-star-shaped shapes, e.g. the Dimple IC).

### Phase 3 — later, only on request
Model of the paper's Supplementary Text: P1 morphogen φ with diffusion on S0, St. Venant–Kirchhoff
with ν = 0 (W = E(φ)/2·tr ε²), E(φ) = E0·h·e^{−βφ}, source κ·tr(ε²), osmotic swelling
(Ṡ = U A0, p_osm = kBT(S/V − C_out), V̇ = γ(p_osm − p)A) with rupture/reset, edge-split mesh
refinement. Diffusion makes it stiff → TR-BDF2/IMEX on the coupled (x, φ) system with sparse LU.

## 5. Out of scope
GPU *compute* (the solver). Rendering in the GUI uses the GPU through OpenGL as usual.
Reasons: the run time is dominated by sparse Cholesky on a surface mesh (small supernodes,
poor GPU fit); the GTX 1080 Ti has FP64 at 1/32 of FP32; CUDA 13 dropped Pascal (CUDA.jl needs a
driver < 580 and pinned versions). Revisit only for matrix-free solvers on ≥ 10⁵–10⁶ nodes.

## 6. Known pitfalls
- Without traction the shape is defined only up to rigid motion → compare after Kabsch alignment;
  H is singular in 6 rigid modes (handled by the shift).
- Line search can stall at round-off near the minimum → use the allowance above.
- In TR-BDF2 stages Φ has negative rank-1 element terms (b·κ'·∇W∇Wᵀ) and may become indefinite for
  large Δt or strong coupling; the shift handles it, but reduce Δt if Newton needs > 15 iterations.
- JLD2 can only load the reference ICs if `Spheroid` is defined with identical fields.
- The reference project pins Julia 1.8.3 (Manifest); the fast package should support Julia ≥ 1.10.

## 7. Done means
All tests green (`] test HydraFast`), benchmark table produced on the target machine, GUI viewer
working live and in replay mode, README with
a usage example equivalent to `RunSimulation(SphereMonopole, 50, 0.02)` and a short description of
the options, and a CHANGES/notes file listing every deviation from the reference behaviour.

## 8. Parallel work with subagents
Use subagents wherever tasks are independent; you (the lead) own the interfaces, merging and the
full test run. Each subagent works in its own git worktree/branch (`isolation: "worktree"`),
edits only the files assigned to it, runs the tests before reporting, and reports what it changed
and what it measured. Never let two agents edit the same file at the same time.

Order:
1. Lead, before any fan-out: package skeleton, `Params`/`Options`, `Mesh` type, the element API
   (`element_energy`, `element_grad`, `element_hess`), the solver API
   (`solve_equilibrium!(state, ψ, V0; opts)`), and the `Snapshot` type for the GUI
   (`t, step, x, ψ, V0, V, stats`). Commit these stubs with docstrings.
2. Fan-out within M1 (parallel): (a) `mesh.jl` + IC/OFF import + icosphere + tests;
   (b) `elements.jl` + `assembly.jl` (serial) + tests; (c) `legacy/` harness that runs Hydra_General
   and produces reference data (energies, gradients, 3-step trajectories) saved to `test/data/`.
   Lead then writes `solver.jl` + the legacy loop and the comparison tests.
3. After M1 is merged and green, these tracks are independent and should run in parallel:
   - Track A (M2): threaded assembly, chord Newton, `bench/benchmarks.jl`.
   - Track B (M3): Heun, TR-BDF2, adaptive Δt, order tests.
   - Track C (M4): GUI extension; develop against saved snapshots / a mock solver first,
     then connect to the live solver.
   - Track D (M5): analytic element gradient/Hessian with AD as test oracle.
   M6 starts after A and B are merged (it touches solver and source term).
4. Verification: for each merged track, a separate subagent that did not write the code re-runs
   the tests and benchmarks and checks the acceptance criteria in this file; the lead fixes or
   sends back what fails.
