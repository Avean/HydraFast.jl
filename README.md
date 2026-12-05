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
| `shape` | `:free` | `:free` or `:sphere` (shape constrained to a sphere centred at the origin) |
| `newton` | `:full` | `:full` or `:chord` (keep the factorisation across iterations/steps) |
| `elements` | `:analytic` | `:analytic` (hand-derived derivatives) or `:ad` (ForwardDiff, test oracle) |
| `threads` | `1` | assembly tasks; `0` = all threads of the default pool |
| `gtol` | `1e-8` | stop when ‖∇E‖∞ < gtol (reference criterion) |

Model constants are in `Params()` (η = 100, κ0 = 5, κ1 = 50, σ0 = 20, α = 1, β = 5).

Model fixes (M6, off by default): `source=:density` makes the ψ dynamics independent of the mesh
resolution; `volume=:constraint` keeps V = V0 exactly (the penalty leaves V ≈ 3% below V0) and
stores the pressure in `state.p`.

`shape=:sphere` keeps the shape a sphere centred at the origin: the nodes stay on |x| = R, and
the equilibrium minimises the same energy over R and the node positions on the sphere, so the
ψ pattern evolves on a sphere whose radius follows the target volume. It can be switched on and
off while a live run is going (`send_command!(runner, :shape, :sphere)`, "spherical" toggle in
the viewer).

```julia
opts = Options(source=:density, volume=:constraint, integrator=:trbdf2, adaptive=true)
st   = SimState(Mesh(X, tris), X, ψ0; opts=opts)
run  = simulate(st, 2.0; saveat=0.1)           # adaptive Δt up to t = 2
```

### Models

Four models are available (`MODEL_PRESETS`, the "model" menu of the GUI); the equations of
each are in [`docs/equations.pdf`](docs/equations.pdf) and `model_equations(opts, params)`.

| preset | model | switch |
|---|---|---|
| `"repo"` | `Hydra_General` of the reference repository (default) | `Options()` |
| `"repo-density"` | the same with the source normalised by the face area, σ0·W/A0 (independent of the mesh resolution), σ0 = 20 × 0.0781 (mean face area of `IC_Even81`) = 1.562; start model of the GUI | `Options(source=:density)` + `Params(σ0=1.562)` |
| `"collaborator"` | collaborator's version: source σ0·W/A0, η = 1000, κ1 = 150, σ0 = 50, V0 advanced before the solve | `Options(source=:density, v0_first=true)` + its `Params` |
| `"paper"` | Supplementary Text of the manuscript: nodal φ with diffusion, E(φ)/2·tr ε², osmotic swelling with rupture | `Options(model=:paper)` |

```julia
mp   = MODEL_PRESETS["paper"]
X, tris = icosphere(4)
mesh = Mesh(X, tris)
φ0   = paper_uniform_phi(mp.params, 1.1) .+ 0.01 .* initial_phi("monopole", X)  # stretched by 1.1
st   = SimState(mesh, 1.1 .* X, φ0; params=mp.params, opts=mp.opts,
                V0=mp.V0factor * total_volume(SignedVolume(), mesh, mesh.X0))
run  = simulate(st, 500, 0.02)                 # the paper's splitting scheme, Δt = 0.02
```

The paper model keeps the paper's time-stepping scheme; each step is solved with the same
Newton/CHOLMOD solver as the legacy model, and the φ step is one solve with a factorisation
computed once. `Options(model=:paper, adaptive=true)` chooses Δt from an error estimate.
Its constants κ = 2 and S_T = 0.12 are placeholders (see `NOTES.md`). Measured on an
i7-9700K (`bench/paper_results.md`, Δt = 0.02, chord Newton): 13 ms/step at 2562 nodes,
40 ms/step at 10 242 nodes (full Newton 52 / 248 ms).

### Performance

For meshes beyond a few thousand nodes use chord Newton and threaded assembly, and keep BLAS
single-threaded (CHOLMOD's supernodal factorisation does not profit from BLAS threads at these
sizes and is much slower when the cores are busy):

```julia
using LinearAlgebra; BLAS.set_num_threads(1)
opts = Options(newton=:chord, threads=0)          # julia -t 8
```

Measured on an i7-9700K (legacy Euler, Δt = 0.02, see `bench/results.md`): 160 nodes
0.9–1.1 ms/step (full Newton) / 0.3 ms/step (chord); 10 242 nodes 131–138 ms/step (full) /
42–46 ms/step (chord); 40 962 nodes 0.65–0.74 s/step (full) / 0.17–0.18 s/step (chord). With
chord Newton a step allocates no memory, which keeps the GUI free of GC pauses. Benchmarks: `julia --project=bench bench/run_all.jl --blas 1,4`.

## GUI viewer

The viewer is a package extension on GLMakie (the core package does not load it). Start Julia
with one interactive thread for the GUI and the rest for the solver (`-t 7,1` on 8 cores: 7
threads for the solver, 1 for the window):

```
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples -t 7,1 examples/live_viewer.jl 5        # icosphere level 5 (10 242 nodes)
julia --project=examples -t 7,1 examples/live_viewer.jl 4 monopole 0.02 repo   # the reference model exactly
julia --project=examples -t 7,1 examples/live_viewer.jl 3 "θ < π/3 ? 1 : 0" 0.02
julia --project=examples -t 7,1 examples/live_viewer.jl $env:HYDRA_REPO/data/IC_Even81.jld2 monopole
julia --project=examples examples/replay.jl out/run.jld2 --mp4 out/run.mp4
julia --project=examples -t 7,1 examples/gui_selfcheck.jl 5 10   # unattended check, ~3 min
```

`live_viewer.jl [mesh] [ψ] [Δt] [model]`: mesh is an icosphere level or a file (`.off`, a
Hydra_General initial condition `.jld2`, a saved run), ψ a built-in name, a formula or `file`,
model a `MODEL_PRESETS` name (default `repo-density`, the mesh-independent repo model; `repo`
for the reference exactly).
Everything can be changed in the window:

- **New run** (left): mesh (icospheres, the `.off`/`.jld2` files of `$HYDRA_REPO/meshes`,
  `$HYDRA_REPO/data` and `out/`, or a typed path), initial ψ (built-in, saved formula, ψ stored
  in the file, or any formula), Δt, V0 growth, V0 amp. (sawtooth amplitude: V0 grows from its
  rest value to rest + amp, then resets; 0.5 in the reference), start V (start volume as a
  multiple of the reference volume, with the stretch λ), integrator, adaptive Δt, Newton
  variant, volume and source model, and V(t) for the paper model: "osmotic" (swelling with
  rupture) or "fixed V0" (the sphere kept at start V, no osmosis or rupture). A new initial
  condition (ψ menu, formula + Enter, "→ formula") is shown on the shape at once as the start
  of a paused run: Play runs it. "Start new run" builds the state from the whole panel in the
  background and switches over, running.
- **Initial ψ: level + perturbation**: constant level plus noise, a Gaussian bump or a cap at
  (θ0, φ0), or a Legendre / azimuthal mode, with amplitude; "→ formula" writes the formula (and
  shows it on the shape), which "Save formula" can store under a name
  (`examples/initial_conditions.txt`).
- **Model constants** η, κ0, κ1, σ0, α, β: used by new runs; "Apply to the running simulation"
  changes them from the next step on.
- **Run** (right): Pause/Play (Space), Step (S, when paused) and Reset (the current run again
  from its first snapshot, with the constants in the panel; a paused run stays paused). Speed
  = simulated time per wall-clock second, from 0.01 to max (unthrottled): lower it to watch the
  shape change slowly.
- **Target volume V0** (right): constant V0 (slider, as a multiple of the reference volume) or
  the oscillating sawtooth (grow by `V0grad·Δt` per step, back to the rest value after
  + amplitude), while the simulation runs (an osmotic paper run: the slider sets V once). The
  amplitude is typed (any positive value, Enter applies it; 0.5 in the reference); the label
  shows it as a multiple of V(ref) and the cycle time amplitude/growth.
- **Shape** (right): "spherical" keeps the shape a sphere (nodes on |x| = R) from the next step
  on; off lets it deform freely again. New runs and Reset use this setting.
- Axes box (`A`): the three walls of a box behind the shape with grids in the xy, yz and zx
  planes and tick labels (as matplotlib's 3D axes). It turns with the view; the walls switch
  sides so that they are always behind the shape. The size of the shape is in the overlay.

Formulas give ψ at a node (the face value is the mean over its nodes) in the variables θ (polar
angle from the north pole), φ (azimuth), x, y, z, r, with `+ − * / ^ %`, `√`, comparisons
(true = 1), `a ? b : c`, `&&`, `||` and `sin`, `exp`, `min`, `clamp`, `rand()`, … — e.g. `θ < π/3`,
`0.5 + 0.1*sin(4φ)`, `abs(z) < 0.3`. In scripts: `initial_psi("θ < π/3", X, tris)`,
`psi_ic_formula(level=0.5, amplitude=0.1, kind=:bump, theta0=30, width=20)`,
`viewer(SimSetup(mesh="icosphere 4", psi="cosine", opts=Options(threads=0, newton=:chord)))`.

In code (note: GLMakie also exports `Mesh`, so write `HydraFast.Mesh` after `using GLMakie`):

```julia
using HydraFast, GLMakie
X, tris = icosphere(5)
st = SimState(HydraFast.Mesh(X, tris), X, initial_psi(:monopole, X, tris);
              opts=Options(threads=0, newton=:chord))   # chord Newton: no allocation per step
v = viewer(st, 0.02; record_every=10)   # live: mouse/keys rotate, Space pause, S step, R reset
wait(v)
replay("out/run.jld2")                  # or replay(run::Run): time slider, PNG, MP4
```

Keys: ←/→ azimuth, ↑/↓ elevation, +/− zoom, `R` reset view, `Space` pause/resume, `S` single
step when paused. The overlay shows t, step, Δt, V0, V, Newton iterations, ms per step and the
frame time. Headless control of a live run: `start_live`, `latest_snapshot`, `send_command!`,
`stop_live!`, `live_status`, `live_history`, `live_run`.

## Reference comparison

`legacy/` runs `Hydra_General` unchanged and writes reference data to `test/data/`
(see `legacy/README.md`). The comparison tests run without the reference repository.
