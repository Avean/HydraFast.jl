# legacy/ — running the reference code Hydra_General

This directory runs the reference implementation
[`Hydra_General`](https://github.com/dietmaroelz/Hydra_General) **unchanged** and produces the
reference data used by the HydraFast comparison tests (`test/data/ref_*.jld2`). The tests read
only those files, so they run without the reference repo.

The reference repo is never edited. Its source files are read as strings, patched in memory and
evaluated with `include_string` (see *Patches*).

## Regenerate the reference data

```sh
cd HydraFast
julia --project=legacy -e 'using Pkg; Pkg.instantiate()'   # once
HYDRA_REPO=/path/to/Hydra_General julia --project=legacy legacy/generate_reference.jl IC_Even81
HYDRA_REPO=/path/to/Hydra_General julia --project=legacy legacy/generate_reference.jl IC_Even160
# or both, each in its own Julia process:
HYDRA_REPO=/path/to/Hydra_General julia --project=legacy legacy/generate_reference.jl
```

(PowerShell: `$env:HYDRA_REPO = "C:\path\to\Hydra_General"` first.)

The reference keeps its state in globals (`Sphere0`, `noNodes`, `V0target`, ...), so one Julia
process handles one initial condition. Measured cost (i7-9700K, Julia 1.11.4, Optim 2.3.2, other
jobs running): 4–7 s per time step at 81 nodes (90–150 BFGS iterations) and 15–44 s per step at
160 nodes (90–245 iterations); about 2 min for IC_Even81 and 6 min for IC_Even160 including the
warm-up step, the sawtooth run and the self-check.

Each run ends with a self-check: the file is loaded back, energy, gradient, W and V of the
evaluation cases are recomputed with the reference code and must agree bitwise, the gradient is
compared with a central difference, each stored ψ update is recomputed from the previous state,
the reference gradient at every stored trajectory state is recomputed and must equal the residual
Optim reported, and a fresh Julia process (no reference types defined) loads the file and checks
that it holds only plain types.

Interactive use:

```julia
# julia --project=legacy, with ENV["HYDRA_REPO"] set
include("legacy/harness.jl")
legacy_load("IC_Even81")              # Sphere0, V0target, EnergyFunctional, RunSimulation, ... in Main
sim = RunSimulation(SphereMonopole, 3, 0.02)
LEGACY_OPTIM_LOG                      # iterations / time / g_residual of each minimisation
```

## Patches (all in `harness.jl`, `LEGACY_PATCHES`)

Each patch must match exactly the expected number of times, otherwise loading fails (so a
changed reference is noticed).

`src/hydra_3d_main.jl`
- remove `using GLMakie, PolygonInbounds, BenchmarkTools, DifferentialEquations, GeometryBasics,
  FileIO, Loess` — plotting, ODE solvers and unused packages; not needed for the energy and
  `RunSimulation`;
- remove `include("hydra_3d_plotting.jl")` (needs GLMakie);
- `LoadData`: `load("data\\"*Name*".jld2")` (FileIO, cwd-relative Windows path) →
  `JLD2.load(joinpath(HYDRA_REPO, "data", Name*".jld2"))`;
- `Sphere0 = LoadData("IC_Even81")` → `LoadData(LEGACY_IC)` to choose the initial condition;
- the remaining `include("…")` calls use absolute paths into `HYDRA_REPO/src` (`include_string`
  has no source directory); `hydra_3d_updatescheme.jl` is loaded in its patched form.

`src/hydra_3d_updatescheme.jl`
- `autodiff=:forward` → `autodiff=AutoForwardDiff()`: Optim ≥ 2.0 takes an ADTypes backend
  instead of a Symbol (same ForwardDiff gradient). Applied only with Optim ≥ 2, so the harness
  also runs in an environment with the reference's pinned Optim 1.7.4;
- remove `Loud && display(Show(Sphere))` (`Show` lives in the plotting file; only reached with
  `Loud=true`, `RunSimulation` uses `Loud=false`);
- after the convergence check, `legacy_record_optim(optimresult)` records iterations, run time,
  call counts, final gradient residual and the stopping criterion in `LEGACY_OPTIM_LOG`
  (instrumentation only; the reference's own print statements are kept).

Not patched: `hydra_3d_auxillary.jl`, `hydra_3d_stretch_energy.jl`, `hydra_3d_energy.jl` are
included as they are. Before loading, the global RNG is seeded (`Random.seed!(0)`) because the
reference draws `psivalsRandom` with `rand()` at load time (not used for the reference data).

The reference project pins Julia 1.8.3 / Optim 1.7.4 / ForwardDiff 0.10.35 in its Manifest. The
data in `test/data/` were produced with Julia 1.11.4, Optim 2.3.2, LineSearches 7.8.2,
ForwardDiff 1.5.0 (stored in the metadata keys below); `legacy/Manifest.toml` is not committed.

## File format

`test/data/ref_<IC>.jld2` (`IC_Even81`, `IC_Even160`): JLD2, plain Julia types only
(`Matrix{Float64}`, `Vector{Float64}`, `Vector{Vector{Int}}`, `Vector{Matrix{Float64}}`,
`Vector{Vector{Float64}}`, `Vector{Int}`, `Vector{Bool}`, `Vector{String}`, `Int`, `Float64`,
`Bool`, `String`), so they load with `JLD2.load(path)` without defining any reference type.
Node coordinates are `N×3` matrices (row = node), triangles are 1-based and in the reference's
original order and orientation, ψ is one value per triangle.

| key | type | content |
|---|---|---|
| `ic` | String | initial condition name |
| `X0` | N×3 | reference nodes `Sphere0.Nodes` |
| `tris` | Vector{Vector{Int}} | `Sphere0.Triangles` (original order) |
| `V0numeric` | Float64 | `SphereVolume(Sphere0)` |
| `V0target` | Float64 | `1.5 * V0numeric` |
| `psi_monopole` | Vector | `psivalsMonopole` exactly as the reference computes it |
| `neval` | Int | number of evaluation cases (2) |
| `eval_X_i` | N×3 | evaluation state |
| `eval_psi_i` | Vector | ψ used |
| `eval_V0_i` | Float64 | V0 used (= `V0target`) |
| `eval_E_i` | Float64 | `EnergyFunctional(eval_X_i, tris, eval_psi_i; V0=eval_V0_i)` |
| `eval_grad_i` | N×3 | reference ForwardDiff gradient of that energy; the reference layout `[X; Y; Z]` reshaped to N×3 (`grad[n, c]` = ∂E/∂X[n, c]) |
| `eval_W_i` | Vector | `StretchingEnergies(Sphere0, eval_X_i)` (per triangle, without κ) |
| `eval_V_i` | Float64 | `SphereVolume(eval_X_i, tris)` |
| `traj_X` | Vector of N×3 | `RunSimulation(SphereMonopole, 3, 0.02)`: nodes at t = 0, 1, 2, 3 (`traj_X[1] == X0`) |
| `traj_psi` | Vector of Vector | ψ at t = 0..3 (`traj_psi[1] == psi_monopole`) |
| `traj_V0vec` | Vector | `Sim.V0vec` (length T+1) |
| `traj_tvec` | Vector | `Sim.tvec` = Δt·(0:T) |
| `traj_dt`, `traj_T` | Float64, Int | 0.02, 3 |
| `traj_runtime` | Float64 | `Sim.RunTime` (s, whole run incl. printing) |
| `traj_iters` | Vector{Int} | BFGS iterations per step |
| `traj_time` | Vector | Optim run time per step (s), after a discarded warm-up step |
| `traj_fcalls`, `traj_gcalls` | Vector{Int} | energy / gradient evaluations per step |
| `traj_gresidual` | Vector | final ‖∇E‖∞ reported by Optim per step |
| `traj_gconverged`, `traj_xconverged`, `traj_fconverged` | Vector{Bool} | which Optim criterion stopped each step: ‖∇E‖∞ ≤ 1e-8, or x / f unchanged (the defaults `x_abstol = f_abstol = 0` make a stalled line search count as converged) |
| `saw_*` | | same keys for `RunSimulation(SphereMonopole, 3, 0.02; V0grad=20.0)` |
| `saw_V0grad` | Float64 | 20.0; `saw_V0vec == [r, r+0.4, r+0.8, r]` with r = `V0target` |
| `julia_version`, `optim_version`, `forwarddiff_version`, `linesearches_version` | String | versions that ran the reference |
| `hydra_commit` | String | git revision of the reference repo (`-dirty` if modified) |
| `generated` | String | date and time of generation |
| `cpu` | String | CPU model of the generating machine (for `traj_time`) |
| `patches` | Vector{String} | the patches applied (see above) |

Indexing of the trajectories (as in `RunSimulation`): step t = 1..T computes
`psi[t+1] = clamp(psi[t] + dt*(σ0*W(X[t]) - α*psi[t]), 0, 1)` and then
`X[t+1] = argmin E(·; psi[t+1], V0vec[t])` starting from `X[t]`. The equilibrium is defined only
up to rigid motions (no traction), so compare positions after Kabsch alignment.

## Notes on the reference minimiser

- Every BFGS run of the reference stops on the **f criterion** (`f_abstol = 0`: the energy did
  not change in an iteration, i.e. the backtracking line search stalled at round-off), not on
  ‖∇E‖∞ ≤ 1e-8. The stored states have ‖∇E‖∞ ≈ 2e-7 … 2e-6 (`*_gresidual`). The same happens
  with the versions pinned by the reference (Optim 1.7.4, LineSearches 7.2.0, ForwardDiff
  0.10.35): rerunning `RunSimulation(SphereMonopole, 3, 0.02)` with them gives positions within
  3e-8 (81 nodes) / 6e-8 (160 nodes) and ψ within 3e-9 of the stored data (no alignment needed),
  energies bitwise equal and gradients within 1.5e-14. So comparisons of positions with the
  reference are meaningful to ≈1e-7, not to round-off.
- The ψ update uses W at the stored positions, so ψ differences inherit the position error
  (≈ σ0·Δt·∂W/∂x·δx).

`test/data/ic_sample_Even81.jld2`: the reference's own `Sphere0` for `IC_Even81`, saved from
`Main` under key `"s"` (stored type `Main.Spheroid`, fields `Nodes`, `Triangles`, `Psivals`, like
the reference's `data/*.jld2`), for testing the HydraFast IC loader without the reference repo.
Without a matching type JLD2 reconstructs it with a warning; map it explicitly with
`jldopen(f -> f["s"], path; typemap=Dict("Main.Spheroid" => MySpheroid))` (fields `Nodes::Matrix`,
`Triangles::Vector{Vector{Int}}`, `Psivals::Vector{Float64}`). Its `Psivals` are all zero.
