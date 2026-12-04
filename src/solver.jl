# Quasi-static mechanics: x ← argmin_x E(x; ψ, V0).
#
# E(x) = Σ_k G_k(W_k(x)) + η/2 (V0 − V(x))²   (penalty, reference)
# Newton: H = Σ[G'∇²W + G''∇W∇Wᵀ] − η(V0−V)∇²V  (sparse)  +  η∇V∇Vᵀ  (rank 1, Sherman–Morrison).

"""
    SolveStats

Counters and timings of one equilibrium solve.
- `iterations` — Newton (or chord) iterations,
- `factorizations` — numeric Cholesky factorisations,
- `solves` — triangular solve pairs,
- `t_assembly`, `t_factor`, `t_solve` — wall time in seconds,
- `residual` — final ‖∇E‖∞,
- `shift` — last diagonal shift μ.
"""
Base.@kwdef mutable struct SolveStats
    iterations::Int = 0
    factorizations::Int = 0
    solves::Int = 0
    t_assembly::Float64 = 0.0
    t_factor::Float64 = 0.0
    t_solve::Float64 = 0.0
    residual::Float64 = NaN
    shift::Float64 = 0.0
end

"""
    EquilibriumSolver

Newton solver workspace: assembler, CHOLMOD factor (symbolic analysis done once), adaptive
shift, and work vectors. Created by [`SimState`](@ref).
"""
mutable struct EquilibriumSolver{A,F}
    asm::A
    F::F
    μ::Float64
    factor_valid::Bool
    chord_count::Int
    FgV::Vector{Float64}
    dx::Vector{Float64}
    u::Vector{Float64}
    xt::Vector{Float64}
    rhs::Vector{Float64}
    g::Vector{Float64}
end

"""
    SimState(mesh, X, ψ; params=Params(), opts=Options(), V0=1.5·V(reference), t=0.0)

Full simulation state: mesh, parameters, options, positions `x` (interleaved; `X` may be an
`N×3` matrix or a `3N` vector), face values `ψ`, time `t`, step counter, current target volume
`V0`, and the solver workspace.
"""
mutable struct SimState{S<:EquilibriumSolver}
    mesh::Mesh
    params::Params
    opts::Options
    x::Vector{Float64}
    ψ::Vector{Float64}
    t::Float64
    step::Int
    V0::Float64
    p::Float64
    solver::S
    W::Vector{Float64}
end

"""
    solve_equilibrium!(state, ψ::AbstractVector, V0; opts=state.opts) -> SolveStats
    solve_equilibrium!(state, fm::FaceModel, V0; opts=state.opts) -> SolveStats

Minimise the energy over `state.x` (warm start from the current `state.x`) for fixed face
values `ψ` (κ_k = κ(ψ_k)) or for a general face model `fm` (TR-BDF2 stages), target volume
`V0`. Stops when ‖∇E‖∞ < `opts.gtol`; throws if not converged after `opts.maxit` iterations.
Does not modify `state.ψ`.
"""
function solve_equilibrium! end

"""
    total_energy(state, fm::FaceModel, V0, x=state.x) -> E
"""
function total_energy end
