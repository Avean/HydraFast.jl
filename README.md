# HydraFast.jl

Fast solver for the Hydra mechanochemical shell model of
[`Hydra_General`](https://github.com/dietmaroelz/Hydra_General): a closed triangulated surface
with a stretching energy whose stiffness depends on a morphogen ψ (one value per triangle),
a volume penalty, and a ψ source driven by the local strain energy.

HydraFast reproduces the reference results (energy, gradient and trajectories, see
`test/test_legacy.jl`) and replaces the dense BFGS minimiser with a sparse Newton solver,
so a time step takes milliseconds instead of seconds and meshes with tens of thousands of
nodes are practical. Every deviation from the reference is listed in [`CHANGES.md`](CHANGES.md).

## Installation

```julia
] dev path/to/HydraFast      # or: ] activate path/to/HydraFast; instantiate
] test HydraFast
```

Julia ≥ 1.10. The GUI viewer additionally needs `GLMakie` in the active environment.

## Quick start — the reference example

`Hydra_General`: `Sim1 = RunSimulation(SphereMonopole, 50, 0.02)`. HydraFast:

```julia
using HydraFast
s    = load_ic(joinpath(ENV["HYDRA_REPO"], "data", "IC_Even81.jld2"))   # reference IC
X, tris = s.Nodes, s.Triangles
ψ0   = initial_psi(:monopole, X, tris)        # ψ = 1 for θ < π/2, face value = mean over nodes
run  = run_simulation(X, tris, ψ0, 50, 0.02)  # 50 explicit Euler steps, Δt = 0.02
run.snapshots[end].x                           # positions (interleaved [x1 y1 z1 x2 …])
x_to_nodes(run.snapshots[end].x)               # as N×3 matrix
run.snapshots[end].ψ                           # face values
save_run("monopole81.jld2", run)
```

Without the reference repository use an icosphere or an `.off` mesh:

```julia
X, tris = icosphere(4)                         # 2562 nodes
run = run_simulation(X, tris, initial_psi(:monopole, X, tris), 50, 0.02)
```

V0 sawtooth (as `RunSimulation(...; V0grad, V0rest, V0thresh)`):

```julia
run = run_simulation(X, tris, ψ0, 200, 0.02; V0grad=1.0, V0thresh=nothing)  # V0thresh = V0rest + 0.5
```

Lower-level API:

```julia
mesh = Mesh(X, tris)
st   = SimState(mesh, X, ψ0; opts=Options(integrator=:trbdf2))
solve_equilibrium!(st, st.ψ, st.V0)            # mechanical equilibrium for fixed ψ
run  = simulate(st, 20, 0.2; schedule=VolumeSchedule(st.V0))
```

## Options

`Options(; kwargs...)` collects all switches; the defaults reproduce the reference.

| option | default | values |
|---|---|---|
| `integrator` | `:euler` | `:euler` (legacy explicit Euler), `:heun` (RK2), `:trbdf2` (TR-BDF2) |
| `adaptive` | `false` | adaptive Δt (TR-BDF2), with `rtol`, `atol`, `dtmax`, `dtmin` |
| `clamp` | `true` | clamp ψ to [0, 1] after each update/stage |
| `source` | `:legacy` | `:legacy` (σ0·W_k) or `:density` (σ0·W_k/A0_k, mesh-independent) |
| `volume` | `:penalty` | `:penalty` (η/2 (V0−V)²) or `:constraint` (exact V = V0) |
| `volume_formula` | `:signed` | `:signed` or `:legacy_abs` (reference Σ\|det\|/6) |
| `newton` | `:full` | `:full` or `:chord` (keep the factorisation across iterations/steps) |
| `elements` | `:ad` | `:ad` (ForwardDiff) or `:analytic` (hand-derived derivatives) |
| `threads` | `1` | assembly tasks; `0` = all threads of the default pool |
| `gtol` | `1e-8` | stop when ‖∇E‖∞ < gtol (reference criterion) |

Model constants are in `Params()` (η = 100, κ0 = 5, κ1 = 50, σ0 = 20, α = 1, β = 5).

## Reference comparison

`legacy/` runs `Hydra_General` unchanged and writes reference data to `test/data/`
(see `legacy/README.md`). The comparison tests run without the reference repository.
