# Quasi-static mechanics: x ← argmin_x E(x; ψ, V0).
#
# E(x) = Σ_k G_k(W_k(x)) + η/2 (V0 − V(x))²   (penalty, reference)
# Newton: H = Σ[G'∇²W + G''∇W∇Wᵀ] − η(V0−V)∇²V  (sparse)  +  η∇V∇Vᵀ  (rank 1, Sherman–Morrison).
#
# Two variants (`Options.newton`):
# - `:full`  — Newton, Hessian assembly and factorisation at every iteration (M1).
# - `:chord` — modified Newton (M2): the factorisation of
#       H_f = S(x_f) + μI + η ∇V(x_f) ∇V(x_f)ᵀ
#   is kept across iterations, solves and time steps; the iterations use fresh gradients only
#   (`assemble_gradient!`) and one triangular solve each (F \ ∇V(x_f) is cached per
#   factorisation). Refactor (fresh `assemble!` + factorisation at the current x) when
#     - the contraction ‖g_{k+1}‖₂/‖g_k‖₂ exceeds `chord_rate` (or a fresh Newton step needed
#       backtracking),
#     - `chord_max` chord iterations were done in this solve since the last factorisation
#       (counted per solve: one factorisation typically serves many time steps),
#     - V0 decreased since the previous solve (sawtooth reset), or after
#       `invalidate_factorization!`,
#     - a chord step is not a descent direction or the full chord step fails the Armijo test
#       (then x is not moved and a Newton step is taken from a fresh factorisation).
#   The gradient is projected onto the complement of the rigid motions of x_f before the chord
#   solve: H_f is (nearly) singular in these 6 modes, and the current gradient — orthogonal to
#   the rigid motions of the current x, not of x_f — would otherwise excite them with a factor 1/μ.
#
# Adaptive shift (TASK.md M1.5): start from max(μ_prev/100, 1e-10·scale), ×10 on failure (first
# escalation to at least 1e-6·scale). Away from equilibrium H is indefinite mainly in the rigid
# rotations: rotation invariance gives H·(Ωx) = Ω·∇E, so after a jump of V0 (large ∇E) the
# linearised rotations have negative curvature (81 nodes, V0grad = 20: −0.18·scale, while the
# non-rigid spectrum starts at +0.2·scale), and the trial-and-error search needed up to 8
# attempts. M2 estimates this curvature before factorising, λ_R = λ_min(QᵀSQ) with Q the
# orthonormal rigid motions of x (6 sparse mat-vecs), and starts from
# μ = max(μ_prev/100, 1e-10·scale, 1.5·(−λ_R)).

"""
    SolveStats

Counters and timings of one equilibrium solve.
- `iterations` — Newton/chord iterations (steps taken),
- `factorizations` — numeric Cholesky factorisations (including failed shift attempts),
- `solves` — triangular solves (forward + backward substitution with the factor),
- `t_assembly` — wall time in element loops (Hessian and gradient assembly, energies and
  volumes of the line search), `t_factor`, `t_solve` — wall time in seconds,
- `residual` — final ‖∇E‖∞,
- `shift` — diagonal shift μ of the factorisation in use,
- `hessians`, `gradients`, `energies` — number of Hessian assemblies, gradient-only
  assemblies and energy/volume evaluations,
- `chord_steps` — steps taken with a factorisation from an earlier point (`newton = :chord`).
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
    hessians::Int = 0
    gradients::Int = 0
    energies::Int = 0
    chord_steps::Int = 0
end

"""
    NewtonConvergenceError(msg)

Thrown by [`solve_equilibrium!`](@ref) when the Newton iteration does not reach the tolerance
in `opts.maxit` iterations. The adaptive integrator catches it and retries with a smaller Δt.
"""
struct NewtonConvergenceError <: Exception
    msg::String
end
Base.showerror(io::IO, e::NewtonConvergenceError) = print(io, "NewtonConvergenceError: ", e.msg)

const _CM = SparseArrays.CHOLMOD
const _LSS = SparseArrays.LibSuiteSparse

# Safety factor on the estimated negative curvature of the rigid modes.
const _SHIFT_RIGID = 1.5

# Work arrays of the solve with the spherical shape constraint (`src/sphere.jl`), created on the
# first such solve.
struct _SphereWork
    F::Vector{SMatrix{3,3,Float64,9}}   # projector onto the free tangent directions of each node
    u::Vector{Float64}                  # unit vectors uᵢ = xᵢ/R, stacked (3N)
    Su::Vector{Float64}                 # S·u
    b::Vector{Float64}                  # border column of the radius
    a::Vector{Float64}                  # border column of the volume (F·∇V)
    r::Vector{Float64}                  # right-hand side −F·g
    y::Vector{Float64}                  # K⁻¹ r
    y1::Vector{Float64}                 # K⁻¹ b
    y2::Vector{Float64}                 # K⁻¹ a
    d::Vector{Float64}                  # tangential step
end

"""
    EquilibriumSolver

Newton solver workspace: assembler, CHOLMOD factor (symbolic analysis done once at
construction), adaptive shift, the data kept with the factorisation for chord Newton, and work
vectors. Created by [`SimState`](@ref).
"""
mutable struct EquilibriumSolver{A<:Assembler,F}
    asm::A
    F::F
    μ::Float64             # shift of the current factorisation (last successful shift)
    factor_valid::Bool     # F holds a usable numeric factorisation (chord Newton)
    chord_count::Int       # chord iterations in the current solve since the last factorisation
    FgV::Vector{Float64}   # F \ ∇V_f for the current factorisation
    dx::Vector{Float64}
    u::Vector{Float64}
    xt::Vector{Float64}
    rhs::Vector{Float64}
    g::Vector{Float64}     # full gradient ∇E
    gVf::Vector{Float64}   # ∇V_f = ∇V at the factorisation point x_f
    smden::Float64         # Sherman–Morrison denominator 1 + η ∇V_fᵀ F⁻¹ ∇V_f
    Q::Matrix{Float64}     # orthonormal basis of the rigid motions at x_f (3N × 6)
    SQ::Matrix{Float64}    # S·Q (3N × 6), work array of the shift estimate
    R6::Matrix{Float64}    # QᵀSQ (6 × 6)
    V0_last::Float64       # V0 of the previous solve (detects sawtooth resets)
    nfact::Int             # numeric factorisations since construction (diagnostics)
    project::Bool          # project chord/constraint right-hand sides off the rigid motions
    # allocation-free CHOLMOD calls (see `_check_cholmod_work`)
    Acm::_CM.Sparse{Float64,Int}                    # CHOLMOD copy of S (values refreshed)
    Bcm::_CM.Dense{Float64}                         # right-hand side of cholmod_l_solve2
    Xh::Base.RefValue{Ptr{_LSS.cholmod_dense}}      # solution, reused by cholmod_l_solve2
    Yh::Base.RefValue{Ptr{_LSS.cholmod_dense}}      # workspace
    Eh::Base.RefValue{Ptr{_LSS.cholmod_dense}}      # workspace
    fast::Bool             # in-place factorisation and solves available (checked at construction)
    sphere::Union{Nothing,_SphereWork}   # work arrays of `shape = :sphere` (created on first use)
end

EquilibriumSolver(mesh::Mesh, opts::Options) =
    EquilibriumSolver(Assembler(mesh; backend=element_backend(opts), vformula=volume_formula(opts),
                                ntasks=nthreads_assembly(opts)))

"""
    EquilibriumSolver(asm::Assembler; ordering=:auto)

Solver workspace for the assembler `asm`. `ordering` is the fill-reducing ordering of the
Cholesky factor: `:amd` (CHOLMOD's default), `:metis` (nested dissection), or `:auto` (the one
with fewer nonzeros in the factor).
"""
function EquilibriumSolver(asm::Assembler; ordering::Symbol=:auto)
    S = asm.S
    n = size(S, 1)
    # symbolic analysis once, on an SPD matrix with the final sparsity pattern
    fill!(S.nzval, 0.0)
    @inbounds for j in 1:n
        for q in S.colptr[j]:(S.colptr[j+1]-1)
            S.rowval[q] == j && (S.nzval[q] = 1.0)
        end
    end
    F = _analyse(S, ordering)
    Acm = _CM.Sparse(Symmetric(S))                    # same column/row layout as S (stype = 1)
    Bcm = _CM.Dense(zeros(n))
    fill!(S.nzval, 0.0)
    z() = zeros(n)
    nullh() = Ref{Ptr{_LSS.cholmod_dense}}(C_NULL)
    # The rigid motions leave Σ G_k(W_k) and the signed volume invariant; the reference
    # formula Σ|det|/6 is not translation invariant once a triangle has det < 0.
    project = asm.vformula isa SignedVolume
    s = EquilibriumSolver(asm, F, 0.0, false, 0, z(), z(), z(), z(), z(), z(), z(), 1.0,
                          zeros(n, 6), zeros(n, 6), zeros(6, 6), NaN, 0, project,
                          Acm, Bcm, nullh(), nullh(), nullh(), false, nothing)
    finalizer(_free_cholmod_work!, s)
    s.fast = _check_cholmod_work(s)
    return s
end

# ---------------------------------------------------------------------------------------------
# Allocation-free CHOLMOD calls (TASK.md M4: keep the solver free of GC pressure)
# ---------------------------------------------------------------------------------------------
# `cholesky!(F, Symmetric(S))` converts S into a new CHOLMOD matrix at every call (10 MB at
# 10 242 nodes, on top of ≈ 12 MB of CHOLMOD workspace), and `F \ b` allocates four vectors
# per solve; at 10 242 nodes full Newton allocated ≈ 49 MB per time step, and the GC pauses
# made the GUI stutter. The solver keeps one CHOLMOD copy of S (`Acm`, same layout) whose values
# are refreshed before each factorisation, and solves with `cholmod_l_solve2`, which reuses its
# solution and workspace arrays (`Xh`, `Yh`, `Eh`, freed by the finalizer). Both rely on
# SparseArrays internals: the constructor checks them on the factorisation of the SPD
# placeholder and otherwise falls back to the allocating calls (`fast = false`).

function _check_cholmod_work(s::EquilibriumSolver)
    Int === Int64 || return false
    try
        S = s.asm.S
        n = size(S, 1)
        a = unsafe_load(pointer(s.Acm))
        (a.nrow == n && a.ncol == n && a.nzmax >= nnz(S) && a.stype == 1 && a.packed != 0 &&
         a.sorted != 0) || return false
        GC.@preserve s S begin
            p = Ptr{Int64}(a.p)
            i = Ptr{Int64}(a.i)
            for j in 1:(n+1)
                unsafe_load(p, j) + 1 == S.colptr[j] || return false
            end
            for k in 1:nnz(S)
                unsafe_load(i, k) + 1 == S.rowval[k] || return false
            end
        end
        b = collect(range(1.0, 2.0; length=n))
        ref = s.F \ b
        out = zeros(n)
        _solve_fast!(out, s, b) || return false
        return maximum(abs, out - ref) <= 1e-12 * maximum(abs, ref)
    catch err
        err isa InterruptException && rethrow()
        return false
    end
end

function _free_cholmod_work!(s::EquilibriumSolver)
    for h in (s.Xh, s.Yh, s.Eh)
        if h[] != C_NULL
            _LSS.cholmod_l_free_dense(h, _CM.getcommon(Int64))
            h[] = C_NULL
        end
    end
    return nothing
end

# out ← F⁻¹ b with cholmod_l_solve2 (no allocation after the first call). Returns success.
function _solve_fast!(out::Vector{Float64}, s::EquilibriumSolver, b::Vector{Float64})
    n = length(b)
    GC.@preserve s b out begin
        Bp = pointer(s.Bcm)
        unsafe_copyto!(Ptr{Float64}(unsafe_load(Bp).x), pointer(b), n)
        ok = _LSS.cholmod_l_solve2(_LSS.CHOLMOD_A, pointer(s.F), Bp, C_NULL, s.Xh, C_NULL,
                                   s.Yh, s.Eh, _CM.getcommon(Int64))
        ok == 1 || return false
        X = unsafe_load(s.Xh[])
        (X.nrow == n && X.ncol == 1) || return false
        unsafe_copyto!(pointer(out), Ptr{Float64}(X.x), n)
    end
    return true
end

# out ← F⁻¹ b (F: the current factorisation of the solver).
function _solve!(out::Vector{Float64}, s::EquilibriumSolver, b::Vector{Float64})
    s.fast && _solve_fast!(out, s, b) && return out
    copyto!(out, s.F \ b)
    return out
end

# Numeric factorisation F ← chol(S + μI), reusing the symbolic analysis.
function _cholesky!(s::EquilibriumSolver, μ::Float64)
    S = s.asm.S
    if s.fast
        GC.@preserve s S unsafe_copyto!(Ptr{Float64}(unsafe_load(pointer(s.Acm)).x),
                                        pointer(S.nzval), nnz(S))
        cholesky!(s.F, s.Acm; shift=μ, check=false)
    else
        cholesky!(s.F, Symmetric(S); shift=μ, check=false)
    end
    return s.F
end

# Symbolic analysis (and a numeric factorisation of the SPD placeholder values in S) with the
# requested fill-reducing ordering. On icospheres, METIS nested dissection gives 15–25% fewer
# nonzeros in L than AMD from 2562 nodes on and 30–40% faster factorisations from 10 242 nodes
# on (i7-9700K, 1 BLAS thread); AMD is slightly better below a few hundred nodes.
function _analyse(S::SparseMatrixCSC{Float64,Int}, ordering::Symbol)
    ordering in (:auto, :amd, :metis) ||
        throw(ArgumentError("ordering must be :auto, :amd or :metis, got :$ordering"))
    A = Symmetric(S)
    F = cholesky(A)                                   # AMD
    ordering === :amd && return F
    p = _metis_perm(S)
    if p === nothing
        ordering === :metis && @warn "METIS ordering not available; using AMD"
        return F
    end
    Fm = cholesky(A; perm=p)
    return (ordering === :metis || nnz(Fm) < nnz(F)) ? Fm : F
end

# METIS nested-dissection permutation of S (postordered), through CHOLMOD's METIS interface;
# `nothing` if not available. Uses SparseArrays internals, hence the guards.
function _metis_perm(S::SparseMatrixCSC{Float64,Int})
    Int === Int64 || return nothing
    try
        CM = SparseArrays.CHOLMOD
        LSS = SparseArrays.LibSuiteSparse
        A = CM.Sparse(Symmetric(S))
        perm = Vector{Int64}(undef, size(S, 1))
        ok = GC.@preserve A perm LSS.cholmod_l_metis(pointer(A), C_NULL, 0, 1, perm,
                                                      CM.getcommon(Int64))
        ok == 1 || return nothing
        perm .+= 1
        return isperm(perm) ? perm : nothing
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
end

"""
    SimState

Full simulation state: mesh, parameters, options, positions `x` (interleaved), face values
`ψ`, time `t`, step counter `step`, target volume `V0` for the next equilibrium solve,
`V0_solved` (target volume of the solve that produced the current `x`), pressure `p` (the
volume multiplier with the constraint; with the paper model also `η(V0 − V)` with the
penalty), solver workspace, per-face buffers `W`, `κ`, and the data of the paper model
(`paper`, a [`PaperData`](@ref), or `nothing`). With `model = :paper`, `ψ` holds the nodal φ.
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
    paper::Union{Nothing,PaperData}
end

"""
    SimState(mesh, X, ψ; params=Params(), opts=Options(), V0=1.5·V(reference), t=0.0)

`X` is an `N×3` node matrix or an interleaved `3N` vector (initial positions); `ψ` the
initial face values (`model = :paper`: the initial nodal φ). `V0` defaults to the reference
target volume `1.5·V(mesh.X0)`; with the osmotic volume model it is the initial osmotic volume
(the solute content starts at `S = V0`, osmotic balance).
"""
function SimState(mesh::Mesh, X::AbstractVecOrMat, ψ::AbstractVector;
                  params::Params=Params(), opts::Options=Options(),
                  V0::Union{Nothing,Real}=nothing, t::Real=0.0)
    x = X isa AbstractMatrix ? nodes_to_x(X) : Vector{Float64}(X)
    length(x) == ndofs(mesh) || throw(DimensionMismatch("positions do not match the mesh"))
    if opts.model === :paper
        length(ψ) == nnodes(mesh) ||
            throw(DimensionMismatch("model = :paper: ψ must have one value per node (φ)"))
    else
        length(ψ) == ntris(mesh) || throw(DimensionMismatch("ψ must have one value per triangle"))
    end
    V0val = V0 === nothing ? reference_target_volume(mesh, opts) : Float64(V0)
    solver = EquilibriumSolver(mesh, opts)
    M = ntris(mesh)
    pd = opts.model === :paper ? PaperData(mesh, V0val, opts.mass) : nothing
    return SimState(mesh, params, opts, x, Vector{Float64}(ψ), Float64(t), 0, V0val, V0val,
                    0.0, solver, zeros(M), zeros(M), pd)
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
        EG = stretch_energy(fm, st.mesh, x, material(st.solver.asm.backend))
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

"""
    invalidate_factorization!(state) -> state

Discard the factorisation kept by chord Newton (`newton = :chord`): the next solve starts with
a fresh Hessian assembly and factorisation. Use it after a change that makes the previous
Hessian a poor approximation (e.g. a jump of the target volume or of the positions). A decrease
of `V0` between consecutive solves (sawtooth reset) is detected automatically.
"""
function invalidate_factorization!(st::SimState)
    st.solver.factor_valid = false
    return st
end

"""
    solve_equilibrium!(state, ψ, V0; opts=state.opts) -> SolveStats
    solve_equilibrium!(state, fm::FaceModel, V0; opts=state.opts) -> SolveStats

Minimise `E(x; ψ, V0)` (or `Σ G_k(W_k) + η/2 (V0 − V)²` for a face model) over `x`, starting
from `state.x` (updated in place), until ‖∇E‖∞ < `opts.gtol`. `opts.newton` selects full or
chord Newton (see `src/solver.jl`); the assembly uses the threads `state` was created with.

With `opts.volume = :constraint`: minimise `Σ G_k(W_k)` subject to `V(x) = V0` (Lagrange
multiplier, bordered Newton system); converged when ‖∇ΣG − p∇V‖∞ < `opts.gtol` and
|V − V0| ≤ `opts.gtol`·max(1, |V0|). The multiplier (pressure) is stored in `state.p`.

With `opts.shape = :sphere`: minimise over the configurations `xᵢ = R·uᵢ`, `|uᵢ| = 1` (see
`src/sphere.jl`); converged when the tangential components of the gradient and the mean radial
force `(∂E/∂R)/N` are below `opts.gtol` (and |V − V0| as above with `volume = :constraint`).
"""
function solve_equilibrium!(st::SimState, ψ::AbstractVector{<:Real}, V0::Real; opts::Options=st.opts)
    @inbounds for k in eachindex(ψ)
        st.κ[k] = kappa(st.params, ψ[k])
    end
    return solve_equilibrium!(st, LinearFaces(st.κ), V0; opts=opts)
end

function solve_equilibrium!(st::SimState, fm::FaceModel, V0::Real; opts::Options=st.opts)
    s = st.solver
    V0f = Float64(V0)
    if V0f < s.V0_last               # sawtooth reset: the kept Hessian and shift are far off
        s.factor_valid = false
    end
    s.V0_last = V0f
    if opts.shape === :sphere
        return _solve_sphere!(st, fm, V0f, opts)
    elseif opts.volume === :constraint
        return _solve_constraint!(st, fm, V0f, opts)
    elseif opts.newton === :chord
        return _chord_penalty!(st, fm, V0f, opts)
    else
        return _newton_penalty!(st, fm, V0f, opts)
    end
end

# Mean absolute Hessian entry, used to scale the diagonal shift.
_hscale(S::SparseMatrixCSC) = sum(abs, S.nzval) / max(length(S.nzval), 1)

# Numeric factorisation of S + μI with the adaptive shift (see the header), then the data kept
# with the factorisation: ∇V_f = asm.gV (gradient of the volume at the assembly point x),
# F \ ∇V_f, the Sherman–Morrison denominator, and the rigid motions of x. Returns the shift.
function _factorize!(s::EquilibriumSolver, η::Float64, x::Vector{Float64}, stats::SolveStats)
    t0 = time_ns()
    S = s.asm.S
    scale = _hscale(S)
    _rigid_basis!(s.Q, x)
    λR = _rigid_curvature!(s)
    μ = max(s.μ / 100, 1e-10 * scale, -_SHIFT_RIGID * λR)
    while true
        _cholesky!(s, μ)
        stats.factorizations += 1
        s.nfact += 1
        issuccess(s.F) && break
        μ = max(10μ, 1e-6 * scale)
        isfinite(μ) || error("factorisation failed: Hessian is not finite")
    end
    stats.t_factor += (time_ns() - t0) * 1e-9
    s.μ = μ
    stats.shift = μ
    t1 = time_ns()
    copyto!(s.gVf, s.asm.gV)
    _solve!(s.FgV, s, s.gVf)
    stats.solves += 1
    stats.t_solve += (time_ns() - t1) * 1e-9
    s.smden = 1 + η * dot(s.gVf, s.FgV)
    s.factor_valid = true
    s.chord_count = 0
    return μ
end

# Orthonormal basis (columns of Q) of the rigid motions of the configuration x: translations
# and rotations about the centroid (modified Gram–Schmidt).
function _rigid_basis!(Q::Matrix{Float64}, x::Vector{Float64})
    N = length(x) ÷ 3
    cx = cy = cz = 0.0
    @inbounds for i in 1:N
        cx += x[3i-2]
        cy += x[3i-1]
        cz += x[3i]
    end
    cx /= N
    cy /= N
    cz /= N
    fill!(Q, 0.0)
    @inbounds for i in 1:N
        px = x[3i-2] - cx
        py = x[3i-1] - cy
        pz = x[3i] - cz
        Q[3i-2, 1] = 1.0
        Q[3i-1, 2] = 1.0
        Q[3i, 3] = 1.0
        Q[3i-1, 4] = -pz             # e_x × p
        Q[3i, 4] = py
        Q[3i-2, 5] = pz              # e_y × p
        Q[3i, 5] = -px
        Q[3i-2, 6] = -py             # e_z × p
        Q[3i-1, 6] = px
    end
    @inbounds for j in 1:6
        qj = view(Q, :, j)
        for i in 1:(j-1)
            qi = view(Q, :, i)
            r = dot(qi, qj)
            qj .-= r .* qi
        end
        nrm = norm(qj)
        if nrm > 1e-12 * sqrt(N)
            qj ./= nrm
        else
            fill!(qj, 0.0)            # degenerate configuration (e.g. collinear nodes)
        end
    end
    return Q
end

# Smallest eigenvalue of QᵀSQ: curvature of the sparse Hessian part in the rigid motions
# (∇V is orthogonal to them, so the rank-one term does not contribute).
function _rigid_curvature!(s::EquilibriumSolver)
    mul!(s.SQ, s.asm.S, s.Q)
    mul!(s.R6, transpose(s.Q), s.SQ)
    R = s.R6
    @inbounds for j in 1:6, i in 1:(j-1)          # symmetrise (round-off)
        a = (R[i, j] + R[j, i]) / 2
        R[i, j] = a
        R[j, i] = a
    end
    return eigmin(Symmetric(R))
end

# v ← v − Q Qᵀ v (Q with orthonormal columns).
function _project_rigid!(v::Vector{Float64}, Q::Matrix{Float64})
    @inbounds for j in 1:size(Q, 2)
        qj = view(Q, :, j)
        r = dot(qj, v)
        v .-= r .* qj
    end
    return v
end

# ∇E and E at x from a gradient-only assembly; fills s.g. Returns (E, V).
function _gradient!(st::SimState, fm::FaceModel, V0::Float64, x::Vector{Float64}, stats::SolveStats)
    s = st.solver
    asm = s.asm
    η = st.params.η
    t0 = time_ns()
    EG, V = assemble_gradient!(asm, st.mesh, fm, x)
    c = η * (V0 - V)
    g = s.g
    @inbounds for i in eachindex(g)
        g[i] = asm.g[i] - c * asm.gV[i]
    end
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    return EG + η / 2 * (V0 - V)^2, V
end

# Sparse Hessian part S, ∇E and E at x (V = V(x) known); fills asm.S and s.g. Returns (E, V).
function _hessian!(st::SimState, fm::FaceModel, V0::Float64, x::Vector{Float64}, V::Float64,
                   stats::SolveStats)
    s = st.solver
    asm = s.asm
    η = st.params.η
    t0 = time_ns()
    c = η * (V0 - V)
    EG, V = assemble!(asm, st.mesh, fm, x, c)
    g = s.g
    @inbounds for i in eachindex(g)
        g[i] = asm.g[i] - c * asm.gV[i]
    end
    stats.hessians += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    return EG + η / 2 * (V0 - V)^2, V
end

# E at y (energy/volume pass of the line search).
function _energy!(st::SimState, fm::FaceModel, V0::Float64, y::Vector{Float64}, stats::SolveStats)
    t0 = time_ns()
    EG, V = energy_volume(st.solver.asm, st.mesh, fm, y)
    stats.energies += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    return EG + st.params.η / 2 * (V0 - V)^2
end

@inline _armijo(Et, E, t, slope) = Et <= E + 1e-4 * t * slope + 1e-12 * abs(E)

# ---------------------------------------------------------------------------------------------
# Full Newton (M1)
# ---------------------------------------------------------------------------------------------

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
        stats.t_assembly += (time_ns() - t0) * 1e-9
        E, _ = _hessian!(st, fm, V0, x, V, stats)
        res = maximum(abs, g)
        stats.residual = res
        if res < opts.gtol
            stats.iterations = it
            stats.shift = s.μ
            return stats
        end
        _factorize!(s, η, x, stats)
        t1 = time_ns()
        @. s.rhs = -g
        u = _solve!(s.u, s, s.rhs)
        stats.solves += 1
        stats.t_solve += (time_ns() - t1) * 1e-9
        γ = η * dot(s.gVf, u) / s.smden
        @. dx = u - γ * s.FgV
        _linesearch!(st, fm, V0, E, g, dx, xt, stats)
    end
    throw(NewtonConvergenceError(@sprintf("Newton did not converge in %d iterations (‖∇E‖∞ = %.3e)",
                   opts.maxit, stats.residual)))
end

# Armijo backtracking with a round-off allowance (near the minimum E changes by ~eps·|E|):
# accept x + t·dx if E(x + t·dx) ≤ E + 1e-4·t·slope + 1e-12·|E|. Falls back to steepest
# descent if dx is not a descent direction. Updates st.x in place; returns t.
function _linesearch!(st::SimState, fm::FaceModel, V0::Float64, E::Float64,
                      g::Vector{Float64}, dx::Vector{Float64}, xt::Vector{Float64},
                      stats::SolveStats=SolveStats())
    x = st.x
    slope = dot(g, dx)
    if !(slope < 0)
        @. dx = -g
        slope = -dot(g, g)
    end
    t = 1.0
    while true
        @. xt = x + t * dx
        Et = _energy!(st, fm, V0, xt, stats)
        (_armijo(Et, E, t, slope) || t <= 1e-12) && break
        t /= 2
    end
    copyto!(x, xt)
    return t
end

# ---------------------------------------------------------------------------------------------
# Chord (modified) Newton (M2)
# ---------------------------------------------------------------------------------------------

# d = −H_f⁻¹ P_f g with H_f = S_f + μI + η∇V_f∇V_fᵀ (Sherman–Morrison, one triangular solve)
# and P_f the projection onto the complement of the rigid motions of x_f.
function _chord_direction!(s::EquilibriumSolver, η::Float64, stats::SolveStats)
    t0 = time_ns()
    rhs = s.rhs
    @. rhs = -s.g
    s.project && _project_rigid!(rhs, s.Q)
    u = _solve!(s.u, s, rhs)
    stats.solves += 1
    γ = η * dot(s.gVf, u) / s.smden
    @. s.dx = u - γ * s.FgV
    stats.t_solve += (time_ns() - t0) * 1e-9
    return s.dx
end

# Newton step from a fresh factorisation at x: the full step is evaluated with the gradient
# (saves a pass when it is accepted, the usual case); otherwise Armijo backtracking on the
# energy as in `_linesearch!`, then the gradient at the accepted point. Returns (t, E, V).
function _newton_step!(st::SimState, fm::FaceModel, V0::Float64, E::Float64, stats::SolveStats)
    s = st.solver
    asm = s.asm
    η = st.params.η
    x = st.x
    g = s.g
    d = s.dx
    xt = s.xt
    slope = dot(g, d)
    if !(slope < 0)
        @. d = -g
        slope = -dot(g, g)
    end
    @. xt = x + d
    t0 = time_ns()
    EG, Vt = assemble_gradient!(asm, st.mesh, fm, xt)
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    Et = EG + η / 2 * (V0 - Vt)^2
    if _armijo(Et, E, 1.0, slope)
        copyto!(x, xt)
        c = η * (V0 - Vt)
        @inbounds for i in eachindex(g)
            g[i] = asm.g[i] - c * asm.gV[i]
        end
        return 1.0, Et, Vt
    end
    t = 0.5
    while true
        @. xt = x + t * d
        Et = _energy!(st, fm, V0, xt, stats)
        (_armijo(Et, E, t, slope) || t <= 1e-12) && break
        t /= 2
    end
    copyto!(x, xt)
    E2, V2 = _gradient!(st, fm, V0, x, stats)
    return t, E2, V2
end

# Chord step: accept the full step x + d if it is a descent direction and passes the Armijo
# test (evaluated together with the gradient at x + d). Returns (accepted, E, V).
function _chord_step!(st::SimState, fm::FaceModel, V0::Float64, E::Float64, V::Float64,
                      stats::SolveStats)
    s = st.solver
    asm = s.asm
    η = st.params.η
    x = st.x
    g = s.g
    d = s.dx
    xt = s.xt
    slope = dot(g, d)
    slope < 0 || return false, E, V
    @. xt = x + d
    t0 = time_ns()
    EG, Vt = assemble_gradient!(asm, st.mesh, fm, xt)
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    Et = EG + η / 2 * (V0 - Vt)^2
    _armijo(Et, E, 1.0, slope) || return false, E, V
    copyto!(x, xt)
    c = η * (V0 - Vt)
    @inbounds for i in eachindex(g)
        g[i] = asm.g[i] - c * asm.gV[i]
    end
    return true, Et, Vt
end

function _chord_penalty!(st::SimState, fm::FaceModel, V0::Float64, opts::Options)
    s = st.solver
    η = st.params.η
    x = st.x
    g = s.g
    stats = SolveStats()
    s.chord_count = 0
    refactor = !s.factor_valid
    if refactor                     # the Hessian is needed anyway: assemble it right away
        t0 = time_ns()
        V = total_volume(s.asm, st.mesh, x)
        stats.t_assembly += (time_ns() - t0) * 1e-9
        E, V = _hessian!(st, fm, V0, x, V, stats)
    else
        E, V = _gradient!(st, fm, V0, x, stats)
    end
    have_hessian = refactor         # asm.S holds the Hessian at the current x
    gnorm = norm(g)
    it = 0
    while true
        res = maximum(abs, g)
        stats.residual = res
        if res < opts.gtol
            stats.iterations = it
            stats.shift = s.μ
            return stats
        end
        it == opts.maxit && break
        it += 1
        fresh = false
        if refactor || s.chord_count >= opts.chord_max
            have_hessian || ((E, V) = _hessian!(st, fm, V0, x, V, stats))
            _factorize!(s, η, x, stats)
            gnorm = norm(g)
            refactor = false
            fresh = true
        end
        have_hessian = false
        _chord_direction!(s, η, stats)
        if fresh
            t, E, V = _newton_step!(st, fm, V0, E, stats)
            t < 1 && (refactor = true)          # far from the solution: stay with Newton
        else
            stats.chord_steps += 1
            s.chord_count += 1
            ok, E, V = _chord_step!(st, fm, V0, E, V, stats)
            if !ok                              # x unchanged; Newton step from here
                refactor = true
                it -= 1                         # not a step
                continue
            end
        end
        gn = norm(g)
        gn > opts.chord_rate * gnorm && (refactor = true)
        gnorm = gn
    end
    throw(NewtonConvergenceError(@sprintf("chord Newton did not converge in %d iterations (‖∇E‖∞ = %.3e)",
                   opts.maxit, stats.residual)))
end

# ---------------------------------------------------------------------------------------------
# Exact volume constraint (M6.2, `volume = :constraint`)
# ---------------------------------------------------------------------------------------------
#
# min Σ G_k(W_k(x)) subject to V(x) = V0. Lagrangian L = ΣG − p (V − V0): the multiplier p is
# the pressure (the penalty's η(V0 − V) in the limit η → ∞). KKT conditions
#     r = ∇ΣG − p∇V = 0,   h = V − V0 = 0.
# Newton on (x, p) gives the bordered system
#     [ H_L   −∇V ] [dx]   [ −r ]
#     [ −∇Vᵀ   0  ] [dp] = [  h ],     H_L = Σ[G'∇²W + G''∇W∇Wᵀ] − p∇²V   (assemble! with c = p).
# The first block row is augmented with η∇V(∇Vᵀdx + h) = 0 (zero by the second row), so the
# matrix becomes the penalty one, H̃ = H_L + η∇V∇Vᵀ: it is factorised exactly as in the penalty
# solver (CHOLMOD on H_L + μI with the adaptive shift, Sherman–Morrison for the rank-one term),
# and F⁻¹∇V, already kept with the factorisation, also serves the border:
#     u  = H̃⁻¹(−r − ηh∇V),   w = H̃⁻¹∇V = F⁻¹∇V / (1 + η∇VᵀF⁻¹∇V),
#     dp = (−h − ∇Vᵀu) / (∇Vᵀw),   dx = u + w·dp.
# One triangular solve per iteration, the same cost as the penalty Newton step.
# Line search: Armijo on the augmented Lagrangian φ(y) = ΣG(y) − p⁺(V(y) − V0) + η/2 (V(y) − V0)²
# with p⁺ = p + dp. The first block row gives ∇φ(x) = −H̃dx, so dx is a descent direction of φ;
# a step t moves (x, p) to (x + t·dx, p + t·dp).
# Chord Newton (`newton = :chord`): the factorisation and ∇V_f of an earlier point are kept as
# for the penalty (same refactor rules; the contraction is measured on ∇φ at the current p).
# Converged when ‖r‖∞ < gtol and |V − V0| ≤ gtol·max(1, |V0|). The multiplier of the solution is
# stored in `state.p`; the first estimate of each solve is the least-squares multiplier
# argmin_p ‖∇ΣG − p∇V‖ at the start point.

_merit(EG::Float64, V::Float64, V0::Float64, p::Float64, η::Float64) =
    EG - p * (V - V0) + η / 2 * (V - V0)^2

# ‖g + a·gV‖₂ without temporaries (∇φ at the current p with a = η(V − V0)).
function _shifted_norm(g::Vector{Float64}, a::Float64, gV::Vector{Float64})
    s = 0.0
    @inbounds @simd for i in eachindex(g)
        v = g[i] + a * gV[i]
        s += v * v
    end
    return sqrt(s)
end

# Bordered direction with the kept factorisation (border and augmentation use ∇V_f, which is
# ∇V(x) right after a factorisation at x): s.g = r at x, h = V(x) − V0. Fills s.dx, returns dp.
function _constraint_direction!(s::EquilibriumSolver, η::Float64, h::Float64, stats::SolveStats)
    t0 = time_ns()
    rhs = s.rhs
    @. rhs = -s.g - (η * h) * s.gVf
    s.project && _project_rigid!(rhs, s.Q)
    u0 = _solve!(s.u, s, rhs)
    stats.solves += 1
    γ = η * dot(s.gVf, u0) / s.smden
    u = s.u
    @. u = u0 - γ * s.FgV                         # H̃⁻¹ rhs
    gw = dot(s.gVf, s.FgV) / s.smden              # ∇V_fᵀ H̃⁻¹ ∇V_f > 0
    dp = (-h - dot(s.gVf, u)) / gw
    a = dp / s.smden
    @. s.dx = u + a * s.FgV
    stats.t_solve += (time_ns() - t0) * 1e-9
    return dp
end

# Step along s.dx (dp for the multiplier) from (x, p); EG, V at x, asm.gV = ∇V(x). The full step
# is evaluated with the gradient. With `backtrack = false` (chord) only the full step is tried:
# returns (false, …) with x unchanged if it is not a descent step or fails the Armijo test
# (asm then holds the gradient at the trial point). Returns (accepted, t, p_new, EG_new, V_new)
# and sets s.g = r at the new point.
function _constraint_step!(st::SimState, fm::FaceModel, V0::Float64, p::Float64, dp::Float64,
                           EG::Float64, V::Float64, stats::SolveStats, backtrack::Bool)
    s = st.solver
    asm = s.asm
    η = st.params.η
    x = st.x
    g = s.g
    d = s.dx
    xt = s.xt
    h = V - V0
    pn = p + dp
    φ = _merit(EG, V, V0, pn, η)
    a = η * h - dp                                # ∇φ(x) = g + a·∇V(x)
    slope = dot(g, d) + a * dot(asm.gV, d)
    if !(slope < 0)
        backtrack || return false, 0.0, p, EG, V
        @. d = -(g + a * asm.gV)                  # steepest descent of φ (round-off safeguard)
        slope = -dot(d, d)
    end
    @. xt = x + d
    t0 = time_ns()
    EGt, Vt = assemble_gradient!(asm, st.mesh, fm, xt)
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    if _armijo(_merit(EGt, Vt, V0, pn, η), φ, 1.0, slope)
        copyto!(x, xt)
        @. g = asm.g - pn * asm.gV
        return true, 1.0, pn, EGt, Vt
    end
    backtrack || return false, 0.0, p, EG, V
    t = 0.5
    t1 = time_ns()
    while true
        @. xt = x + t * d
        EGt, Vt = energy_volume(asm, st.mesh, fm, xt)
        stats.energies += 1
        (_armijo(_merit(EGt, Vt, V0, pn, η), φ, t, slope) || t <= 1e-12) && break
        t /= 2
    end
    copyto!(x, xt)
    pt = p + t * dp
    EG2, V2 = assemble_gradient!(asm, st.mesh, fm, x)
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t1) * 1e-9
    @. g = asm.g - pt * asm.gV
    return true, t, pt, EG2, V2
end

function _solve_constraint!(st::SimState, fm::FaceModel, V0::Float64, opts::Options)
    s = st.solver
    asm = s.asm
    mesh = st.mesh
    η = st.params.η
    x = st.x
    g = s.g
    chord = opts.newton === :chord
    stats = SolveStats()
    s.chord_count = 0
    Vtol = opts.gtol * max(1.0, abs(V0))
    t0 = time_ns()
    EG, V = assemble_gradient!(asm, mesh, fm, x)
    stats.gradients += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    p = dot(asm.gV, asm.g) / dot(asm.gV, asm.gV)  # least-squares multiplier at x
    @. g = asm.g - p * asm.gV
    refactor = !chord || !s.factor_valid
    gnorm = _shifted_norm(g, η * (V - V0), asm.gV)
    it = 0
    while true
        h = V - V0
        res = maximum(abs, g)
        stats.residual = res
        if res < opts.gtol && abs(h) <= Vtol
            stats.iterations = it
            stats.shift = s.μ
            st.p = p
            return stats
        end
        it == opts.maxit && break
        it += 1
        fresh = false
        if refactor || !chord || s.chord_count >= opts.chord_max
            t1 = time_ns()
            EG, V = assemble!(asm, mesh, fm, x, p)  # Hessian of the Lagrangian at (x, p)
            stats.hessians += 1
            stats.t_assembly += (time_ns() - t1) * 1e-9
            @. g = asm.g - p * asm.gV
            h = V - V0
            _factorize!(s, η, x, stats)
            gnorm = _shifted_norm(g, η * h, asm.gV)
            refactor = false
            fresh = true
        end
        dp = _constraint_direction!(s, η, h, stats)
        if fresh
            _, t, p, EG, V = _constraint_step!(st, fm, V0, p, dp, EG, V, stats, true)
            t < 1 && (refactor = true)            # far from the solution: stay with Newton
        else
            stats.chord_steps += 1
            s.chord_count += 1
            ok, _, pn, EGn, Vn = _constraint_step!(st, fm, V0, p, dp, EG, V, stats, false)
            if !ok                                # x unchanged; Newton step from here
                refactor = true
                it -= 1                           # not a step
                continue
            end
            p, EG, V = pn, EGn, Vn
        end
        gn = _shifted_norm(g, η * (V - V0), asm.gV)
        gn > opts.chord_rate * gnorm && (refactor = true)
        gnorm = gn
    end
    st.p = p
    throw(NewtonConvergenceError(@sprintf("constrained Newton did not converge in %d iterations (‖r‖∞ = %.3e, V − V0 = %.3e)",
                   opts.maxit, stats.residual, V - V0)))
end
