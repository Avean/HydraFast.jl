# Shared result types: volume schedule, step statistics, snapshots, runs.

"""
    VolumeSchedule(V0rest; V0grad=0.0, V0thresh=V0rest+0.5)

Target-volume sawtooth of `RunSimulation`: after each step
`V0 ← V0 > V0thresh ? V0rest : V0 + Δt·V0grad`.
"""
Base.@kwdef struct VolumeSchedule
    V0rest::Float64
    V0grad::Float64 = 0.0
    V0thresh::Float64 = V0rest + 0.5
end
VolumeSchedule(V0rest::Real; V0grad=0.0, V0thresh=V0rest + 0.5) =
    VolumeSchedule(Float64(V0rest), Float64(V0grad), Float64(V0thresh))

"""
    StepStats

Statistics of one time step.
- `newton_its` — Newton/chord iterations summed over all stage solves,
- `factorizations` — numeric factorisations in this step,
- `solves` — equilibrium solves (stages) in this step,
- `dt` — step size used,
- `wall` — wall time of the step in seconds,
- `rejected` — rejected attempts before this step (adaptive Δt),
- `clamp_active` — ψ clamp changed at least one value,
- `t_assembly`, `t_factor`, `t_solve` — summed timings in seconds.
"""
Base.@kwdef struct StepStats
    newton_its::Int = 0
    factorizations::Int = 0
    solves::Int = 0
    dt::Float64 = 0.0
    wall::Float64 = 0.0
    rejected::Int = 0
    clamp_active::Bool = false
    t_assembly::Float64 = 0.0
    t_factor::Float64 = 0.0
    t_solve::Float64 = 0.0
end

"""
    Snapshot

Immutable copy of the state for output and the GUI: time `t`, `step`, positions `x`
(interleaved, owned copy), face values `ψ` (owned copy), target volume `V0`, volume `V`,
and the [`StepStats`](@ref) of the step that produced it.
"""
struct Snapshot
    t::Float64
    step::Int
    x::Vector{Float64}
    ψ::Vector{Float64}
    V0::Float64
    V::Float64
    stats::StepStats
end

# Snapshot(state::SimState, stats=StepStats()) — copy constructor, defined in simulate.jl.

"""
    Run

Result of a simulation: mesh, parameters, options, snapshots (in time order), the volume
schedule and the total wall time.
"""
struct Run
    mesh::Mesh
    params::Params
    opts::Options
    schedule::VolumeSchedule
    snapshots::Vector{Snapshot}
    runtime::Float64
end
