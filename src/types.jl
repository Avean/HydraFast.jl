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
(interleaved, owned copy), morphogen `ψ` (owned copy; one value per face, or per node with
`model = :paper`), target volume `V0`, volume `V`, the [`StepStats`](@ref) of the step that
produced it, the pressure `p` of the equilibrium (`η(V0 − V)` with the penalty, the multiplier
with the constraint) and the solute content `S` of the osmotic model (`NaN` when not used).
"""
struct Snapshot
    t::Float64
    step::Int
    x::Vector{Float64}
    ψ::Vector{Float64}
    V0::Float64
    V::Float64
    stats::StepStats
    p::Float64
    S::Float64
end
Snapshot(t, step, x, ψ, V0, V, stats) = Snapshot(t, step, x, ψ, V0, V, stats, NaN, NaN)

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

# sparse Cholesky factor of Float64 matrices with Int indices (CHOLMOD.Factor has the index
# type as a second parameter in newer SparseArrays versions)
const _CholFactor = let F = SparseArrays.CHOLMOD.Factor
    F.body isa UnionAll ? F{Float64,Int} : F{Float64}
end

"""
    PaperData

State and work data of the paper model (`Options(model = :paper)`, `src/paper.jl`), kept in
`SimState.paper`: the P1 mass matrix `Mm` and stiffness matrix `L` of the reference surface
(`∫ψᵢψⱼ`, `∫∇ψᵢ·∇ψⱼ`), the lumped masses `mrow = Mm·1`, the factorisation `F` of
`Mm·(1/Δt + α) + D·L` for the parameters `(Fdt, Fα, FD)`, the solute content `S` of the osmotic
model, the volume after a rupture `Vreset0` (initial osmotic volume, used when
`Params.Vreset` is `NaN`), the total reference area `Aref`, the number of ruptures, and work
vectors: per-face `Wf = A0·tr(G²)`, per-face coefficients `cf = E̅/2`, nodal `b`, the φ rate of
the previous step `rate` with the step `hprev` and the volume rate `Vrate` (error estimate of
the adaptive step), and diagnostics of the last step (largest stress `smax`, osmotic pressure
`posm`).
"""
mutable struct PaperData
    Mm::SparseMatrixCSC{Float64,Int}
    L::SparseMatrixCSC{Float64,Int}
    mrow::Vector{Float64}
    F::Union{Nothing,_CholFactor}   # factorisation of Mm·(1/Δt + α) + D·L
    Fdt::Float64
    Fα::Float64
    FD::Float64
    S::Float64
    Vreset0::Float64
    Aref::Float64
    ruptures::Int
    Wf::Vector{Float64}
    cf::Vector{Float64}
    b::Vector{Float64}
    rate::Vector{Float64}
    have_rate::Bool
    hprev::Float64
    Vrate::Float64
    smax::Float64
    posm::Float64
end
