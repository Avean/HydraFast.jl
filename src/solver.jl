# Quasi-static mechanics: x ← argmin_x E(x; ψ, V0).
#
# E(x) = Σ_k G_k(W_k(x)) + η/2 (V0 − V(x))²   (penalty, reference)
# Newton: H = Σ[G'∇²W + G''∇W∇Wᵀ] − η(V0−V)∇²V  (sparse)  +  η∇V∇Vᵀ  (rank 1, Sherman–Morrison).

"""
    SolveStats

Counters and timings of one equilibrium solve.
- `iterations` — Newton (or chord) iterations,
- `factorizations` — numeric Cholesky factorisations (including failed shift attempts),
- `solves` — triangular solves,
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

Newton solver workspace: assembler, CHOLMOD factor (symbolic analysis done once at
construction), adaptive shift, and work vectors. Created by [`SimState`](@ref).
"""
mutable struct EquilibriumSolver{A<:Assembler,F}
    asm::A
    F::F
    μ::Float64             # current diagonal shift
    factor_valid::Bool     # F holds a usable numeric factorisation (chord Newton)
    chord_count::Int       # chord iterations since the last factorisation
    FgV::Vector{Float64}   # F \ ∇V for the current factorisation
    dx::Vector{Float64}
    u::Vector{Float64}
    xt::Vector{Float64}
    rhs::Vector{Float64}
    g::Vector{Float64}     # full gradient ∇E
end

EquilibriumSolver(mesh::Mesh, opts::Options) =
    EquilibriumSolver(Assembler(mesh; backend=element_backend(opts), vformula=volume_formula(opts),
                                ntasks=nthreads_assembly(opts)))

function EquilibriumSolver(asm::Assembler)
    S = asm.S
    n = size(S, 1)
    # symbolic analysis once, on an SPD matrix with the final sparsity pattern
    fill!(S.nzval, 0.0)
    @inbounds for j in 1:n
        for q in S.colptr[j]:(S.colptr[j+1]-1)
            S.rowval[q] == j && (S.nzval[q] = 1.0)
        end
    end
    F = cholesky(Symmetric(S))
    fill!(S.nzval, 0.0)
    z() = zeros(n)
    return EquilibriumSolver(asm, F, 0.0, false, 0, z(), z(), z(), z(), z(), z())
end

"""
    SimState

Full simulation state: mesh, parameters, options, positions `x` (interleaved), face values
`ψ`, time `t`, step counter `step`, target volume `V0` for the next equilibrium solve,
`V0_solved` (target volume of the solve that produced the current `x`), volume multiplier
`p` (constraint mode), solver workspace and per-face buffers `W`, `κ`.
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
    V0_solved::Float64
    p::Float64
    solver::S
    W::Vector{Float64}
    κ::Vector{Float64}
end

"""
    SimState(mesh, X, ψ; params=Params(), opts=Options(), V0=1.5·V(reference), t=0.0)

`X` is an `N×3` node matrix or an interleaved `3N` vector (initial positions); `ψ` the
initial face values. `V0` defaults to the reference target volume `1.5·V(mesh.X0)`.
"""
function SimState(mesh::Mesh, X::AbstractVecOrMat, ψ::AbstractVector;
                  params::Params=Params(), opts::Options=Options(),
                  V0::Union{Nothing,Real}=nothing, t::Real=0.0)
    x = X isa AbstractMatrix ? nodes_to_x(X) : Vector{Float64}(X)
    length(x) == ndofs(mesh) || throw(DimensionMismatch("positions do not match the mesh"))
    length(ψ) == ntris(mesh) || throw(DimensionMismatch("ψ must have one value per triangle"))
    V0val = V0 === nothing ? reference_target_volume(mesh, opts) : Float64(V0)
    solver = EquilibriumSolver(mesh, opts)
    M = ntris(mesh)
    return SimState(mesh, params, opts, x, Vector{Float64}(ψ), Float64(t), 0, V0val, V0val,
                    0.0, solver, zeros(M), zeros(M))
end

"""
    reference_target_volume(mesh, opts=Options()) -> 1.5·V(mesh.X0)

`V0target` of the reference (`1.5·SphereVolume(Sphere0)`).
"""
reference_target_volume(mesh::Mesh, opts::Options=Options()) =
    1.5 * total_volume(volume_formula(opts), mesh, mesh.X0)

"""
    total_energy(state, fm::FaceModel, V0, x=state.x) -> E

`Σ_k G_k(W_k(x)) + η/2 (V0 − V(x))²`.
"""
function total_energy(st::SimState, fm::FaceModel, V0::Real, x::AbstractVector=st.x)
    if x isa AbstractVector{Float64}
        EG, V = energy_volume(st.solver.asm, st.mesh, fm, x)
    else                                    # generic element type (e.g. dual numbers)
        EG = stretch_energy(fm, st.mesh, x)
        V = total_volume(st.solver.asm.vformula, st.mesh, x)
    end
    return EG + st.params.η / 2 * (V0 - V)^2
end

"""
    total_energy(state, ψ::AbstractVector, V0, x=state.x) -> E

Reference energy `Σ κ(ψ_k) W_k(x) + η/2 (V0 − V(x))²`.
"""
total_energy(st::SimState, ψ::AbstractVector{<:Real}, V0::Real, x::AbstractVector=st.x) =
    total_energy(st, LinearFaces(kappa.(Ref(st.params), ψ)), V0, x)

function solve_equilibrium!(st::SimState, ψ::AbstractVector{<:Real}, V0::Real; opts::Options=st.opts)
    @inbounds for k in eachindex(ψ)
        st.κ[k] = kappa(st.params, ψ[k])
    end
    return solve_equilibrium!(st, LinearFaces(st.κ), V0; opts=opts)
end

function solve_equilibrium!(st::SimState, fm::FaceModel, V0::Real; opts::Options=st.opts)
    opts.volume === :penalty || error("volume = :$(opts.volume) is not implemented yet")
    return _newton_penalty!(st, fm, Float64(V0), opts)
end

# Mean absolute Hessian entry, used to scale the diagonal shift.
_hscale(S::SparseMatrixCSC) = sum(abs, S.nzval) / max(length(S.nzval), 1)

# Numeric factorisation of S + μI with the adaptive shift: start from the current μ, multiply
# on failure (indefinite or singular). Returns the shift used.
function _factorize!(s::EquilibriumSolver, stats::SolveStats)
    S = s.asm.S
    scale = _hscale(S)
    μ = max(s.μ / 100, 1e-10 * scale)
    t0 = time_ns()
    while true
        cholesky!(s.F, Symmetric(S); shift=μ, check=false)
        stats.factorizations += 1
        issuccess(s.F) && break
        μ = max(10μ, 1e-6 * scale)
        isfinite(μ) || error("factorisation failed: Hessian is not finite")
    end
    stats.t_factor += (time_ns() - t0) * 1e-9
    s.μ = μ
    stats.shift = μ
    s.factor_valid = true
    s.chord_count = 0
    return μ
end

# Full Newton with Sherman–Morrison for the rank-one penalty term and Armijo backtracking.
function _newton_penalty!(st::SimState, fm::FaceModel, V0::Float64, opts::Options)
    s = st.solver
    asm = s.asm
    mesh = st.mesh
    η = st.params.η
    x = st.x
    g = s.g
    dx = s.dx
    xt = s.xt
    stats = SolveStats()
    for it in 0:opts.maxit
        t0 = time_ns()
        V = total_volume(asm, mesh, x)
        c = η * (V0 - V)
        EG, V = assemble!(asm, mesh, fm, x, c)
        E = EG + η / 2 * (V0 - V)^2
        @inbounds for i in eachindex(g)
            g[i] = asm.g[i] - c * asm.gV[i]
        end
        stats.t_assembly += (time_ns() - t0) * 1e-9
        res = maximum(abs, g)
        stats.residual = res
        if res < opts.gtol
            stats.iterations = it
            return stats
        end
        _factorize!(s, stats)
        t1 = time_ns()
        @. s.rhs = -g
        u = s.F \ s.rhs
        w = s.F \ asm.gV
        stats.solves += 2
        stats.t_solve += (time_ns() - t1) * 1e-9
        γ = η * dot(asm.gV, u) / (1 + η * dot(asm.gV, w))
        @. dx = u - γ * w
        _linesearch!(st, fm, V0, E, g, dx, xt)
    end
    error(@sprintf("Newton did not converge in %d iterations (‖∇E‖∞ = %.3e)",
                   opts.maxit, stats.residual))
end

# Armijo backtracking with a round-off allowance (near the minimum E changes by ~eps·|E|):
# accept x + t·dx if E(x + t·dx) ≤ E + 1e-4·t·slope + 1e-12·|E|. Falls back to steepest
# descent if dx is not a descent direction. Updates st.x in place; returns t.
function _linesearch!(st::SimState, fm::FaceModel, V0::Float64, E::Float64,
                      g::Vector{Float64}, dx::Vector{Float64}, xt::Vector{Float64})
    x = st.x
    slope = dot(g, dx)
    if !(slope < 0)
        @. dx = -g
        slope = -dot(g, g)
    end
    t = 1.0
    while true
        @. xt = x + t * dx
        Et = total_energy(st, fm, V0, xt)
        (Et <= E + 1e-4 * t * slope + 1e-12 * abs(E) || t <= 1e-12) && break
        t /= 2
    end
    copyto!(x, xt)
    return t
end
