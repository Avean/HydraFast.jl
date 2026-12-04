# Fast re-implementation of the SAME model as Hydra_General (same energy, same psi update),
# for benchmarking. Differences are only numerical/algorithmic:
#  - reference geometry precomputed once per triangle (g0^{-1}, A0)
#  - strain from the deformed metric g = [e_i.e_j] (no acos / 2D projection; same invariants)
#  - per-element AD on 9 static inputs (StaticArrays) instead of AD of the whole energy
#  - sparse Hessian + Sherman-Morrison for the rank-1 volume-penalty term, Newton with line search
#  - signed volume with triangles oriented once (identical to the repo's volume for star-shaped surfaces)
using LinearAlgebra, SparseArrays, StaticArrays, ForwardDiff, Printf

const η = 100.0; const κ0 = 5.0; const κ1 = 50.0; const σ0 = 20.0; const α = 1.0; const β = 5.0
kappa(ψ) = κ1*exp(-β*ψ) + κ0

struct FMesh
    tris::Vector{SVector{3,Int}}
    g0inv::Vector{SMatrix{2,2,Float64,4}}
    A0::Vector{Float64}
    N::Int
end

function FMesh(X0::AbstractMatrix, tris_in)
    tris = SVector{3,Int}[]; g0inv = SMatrix{2,2,Float64,4}[]; A0 = Float64[]
    for t in tris_in
        i, j, k = t
        x1 = SVector{3}(X0[i, :]); x2 = SVector{3}(X0[j, :]); x3 = SVector{3}(X0[k, :])
        if dot(x1, cross(x2, x3)) < 0          # orient outward once
            j, k = k, j; x2, x3 = x3, x2
        end
        e1 = x2 - x1; e2 = x3 - x1
        g0 = @SMatrix [dot(e1, e1) dot(e1, e2); dot(e1, e2) dot(e2, e2)]
        push!(tris, SVector(i, j, k)); push!(g0inv, inv(g0)); push!(A0, norm(cross(e1, e2))/2)
    end
    FMesh(tris, g0inv, A0, size(X0, 1))
end

@inline dofs(t::SVector{3,Int}) = SVector(3t[1]-2, 3t[1]-1, 3t[1], 3t[2]-2, 3t[2]-1, 3t[2], 3t[3]-2, 3t[3]-1, 3t[3])
@inline gather(x, t) = (d = dofs(t); SVector{9}(ntuple(a -> x[d[a]], 9)))

# stretching energy of one triangle: A0 (tr G^2 + (tr G)^2), G = (g g0^{-1} - I)/2  (same invariants as the repo)
@inline function Wel(y::SVector{9,T}, g0inv, A0) where {T}
    x1 = SVector(y[1], y[2], y[3]); x2 = SVector(y[4], y[5], y[6]); x3 = SVector(y[7], y[8], y[9])
    e1 = x2 - x1; e2 = x3 - x1
    g = @SMatrix [dot(e1, e1) dot(e1, e2); dot(e1, e2) dot(e2, e2)]
    G = (g * g0inv - I) / 2
    return A0 * (tr(G * G) + tr(G)^2)
end
@inline function Vel(y::SVector{9,T}) where {T}
    x1 = SVector(y[1], y[2], y[3]); x2 = SVector(y[4], y[5], y[6]); x3 = SVector(y[7], y[8], y[9])
    return dot(x1, cross(x2, x3)) / 6
end

stretch_per_face(x, m) = [Wel(gather(x, m.tris[k]), m.g0inv[k], m.A0[k]) for k in eachindex(m.tris)]
volume(x, m) = sum(Vel(gather(x, t)) for t in m.tris)

function energy(x, m, κ, V0)
    Es = 0.0; V = 0.0
    @inbounds for k in eachindex(m.tris)
        y = gather(x, m.tris[k])
        Es += κ[k] * Wel(y, m.g0inv[k], m.A0[k]); V += Vel(y)
    end
    return Es + η/2 * (V0 - V)^2
end

function energy_grad!(gr, x, m, κ, V0)
    fill!(gr, 0.0); gV = zeros(length(x)); Es = 0.0; V = 0.0
    @inbounds for k in eachindex(m.tris)
        t = m.tris[k]; y = gather(x, t); d = dofs(t)
        f = z -> Wel(z, m.g0inv[k], m.A0[k])
        Es += κ[k] * f(y); V += Vel(y)
        ge = ForwardDiff.gradient(f, y); gv = ForwardDiff.gradient(Vel, y)
        for a in 1:9
            gr[d[a]] += κ[k] * ge[a]; gV[d[a]] += gv[a]
        end
    end
    gr .-= η * (V0 - V) .* gV
    return Es + η/2 * (V0 - V)^2
end

# sparsity pattern of the 3N x 3N element Hessian, and map element entries -> nzval
function build_pattern(m)
    I = Int[]; J = Int[]
    for t in m.tris, b in dofs(t), a in dofs(t)
        push!(I, a); push!(J, b)
    end
    S = sparse(I, J, ones(length(I)), 3m.N, 3m.N)
    pos = similar(I)
    for e in eachindex(I)
        rng = S.colptr[J[e]]:(S.colptr[J[e]+1]-1)
        pos[e] = rng[searchsortedfirst(view(S.rowval, rng), I[e])]
    end
    fill!(S.nzval, 0.0)
    return S, pos
end

# assemble sparse part H_s = sum κ ∇²W - η(V0-V) ∇²V, full gradient, and ∇V
function assemble!(S, pos, gr, gV, x, m, κ, V0)
    fill!(S.nzval, 0.0); fill!(gr, 0.0); fill!(gV, 0.0)
    V = sum(Vel(gather(x, t)) for t in m.tris); c = η * (V0 - V); Es = 0.0
    e = 0
    @inbounds for k in eachindex(m.tris)
        t = m.tris[k]; y = gather(x, t); d = dofs(t)
        f = z -> Wel(z, m.g0inv[k], m.A0[k])
        Es += κ[k] * f(y)
        ge = ForwardDiff.gradient(f, y); He = ForwardDiff.hessian(f, y)
        gv = ForwardDiff.gradient(Vel, y); Hv = ForwardDiff.hessian(Vel, y)
        H = κ[k] * He - c * Hv
        for a in 1:9
            gr[d[a]] += κ[k] * ge[a] - c * gv[a]; gV[d[a]] += gv[a]
        end
        for b in 1:9, a in 1:9
            e += 1; S.nzval[pos[e]] += H[a, b]
        end
    end
    return Es + η/2 * (V0 - V)^2
end

mutable struct Solver
    m::FMesh; S::SparseMatrixCSC{Float64,Int}; pos::Vector{Int}; F::Any
end
function Solver(m::FMesh)
    S, pos = build_pattern(m)
    return Solver(m, S, pos, nothing)
end

# Newton with rank-1 (Sherman–Morrison) volume term, adaptive shift, Armijo backtracking
function newton!(x, s::Solver, κ, V0; gtol=1e-8, maxit=200)
    m = s.m; n = length(x); gr = zeros(n); gV = zeros(n)
    μ = 0.0
    for it in 0:maxit
        E = assemble!(s.S, s.pos, gr, gV, x, m, κ, V0)
        maximum(abs, gr) < gtol && return it
        scale = sum(abs, s.S.nzval) / length(s.S.nzval)
        μ = max(μ / 100, 1e-10 * scale)
        while true
            try
                if s.F === nothing
                    s.F = cholesky(Symmetric(s.S); shift=μ)
                else
                    cholesky!(s.F, Symmetric(s.S); shift=μ)     # reuse symbolic analysis
                end
                issuccess(s.F) && break
            catch err
                err isa PosDefException || rethrow()
            end
            μ = max(10μ, 1e-6 * scale)
        end
        u = s.F \ (-gr); w = s.F \ gV
        dx = u .- w .* (η * dot(gV, u) / (1 + η * dot(gV, w)))
        slope = dot(gr, dx); slope >= 0 && (dx = -gr; slope = -dot(gr, gr))
        t = 1.0
        # Armijo with a round-off allowance (near the minimum E changes by ~eps*|E|)
        while energy(x .+ t .* dx, m, κ, V0) > E + 1e-4 * t * slope + 1e-12 * abs(E) && t > 1e-12
            t /= 2
        end
        x .+= t .* dx
    end
    error("Newton did not converge")
end

# same time loop as RunSimulation in the repo
function run_fast(m::FMesh, X0, ψ0, T, Δt; V0rest, V0grad=0.0, V0thresh=V0rest+0.5, verbose=true)
    s = Solver(m)
    x = vec(permutedims(X0)) |> collect      # interleaved [x1 y1 z1 x2 ...]
    ψ = copy(ψ0); V0 = V0rest
    xs = [copy(x)]; ψs = [copy(ψ)]; times = Float64[]; iters = Int[]
    for t in 1:T
        ψ = clamp.(ψ .+ Δt .* (σ0 .* stretch_per_face(x, m) .- α .* ψ), 0.0, 1.0)
        κ = kappa.(ψ)
        tt = @elapsed it = newton!(x, s, κ, V0)
        push!(times, tt); push!(iters, it); push!(xs, copy(x)); push!(ψs, copy(ψ))
        verbose && @printf("step %d: %.4f s, %d Newton iterations\n", t, tt, it)
        V0 = V0 > V0thresh ? V0rest : V0 + Δt * V0grad
    end
    return xs, ψs, times, iters
end
