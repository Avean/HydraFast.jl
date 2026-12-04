# Requires: ] add ForwardDiff StaticArrays ; needs fast.jl and scale.jl in the same folder. Usage: julia trbdf2_test.jl
# (1) Spectrum of the reduced psi-dynamics  J = dF/dψ,  F(ψ) = σ0 W(x*(ψ)) - αψ   (x* = mechanical equilibrium)
# (2) TR-BDF2 vs explicit Euler vs Heun on the same problem.
#     Trick: ψ is per face and only depends on W_k, so every implicit stage ψ_k = a_k + b W_k(x)
#     turns the coupled stage into minimisation of a modified energy  Σ_k G_k(W_k(x)) + η/2 (V0-V)^2,
#     with G_k'(w) = κ(a_k + b w)  ->  same sparse Newton machinery as for the plain equilibrium.
module Fast; include(joinpath(@__DIR__, "fast.jl")); end
using LinearAlgebra, SparseArrays, StaticArrays, ForwardDiff, Statistics, Printf
include_string(Main, split(read(joinpath(@__DIR__, "scale.jl"), String), "bench(1; T=2)")[1])
const η, κ0, κ1, β, σ0, α = Fast.η, Fast.κ0, Fast.κ1, Fast.β, Fast.σ0, Fast.α

struct Glin; κ::Vector{Float64}; end                 # face energy κ_k W  (ψ fixed)
(g::Glin)(k, w) = g.κ[k] * w
struct Gmod; a::Vector{Float64}; b::Float64; end     # ∫_0^w κ(a_k + b s) ds  (ψ implicit in stage)
(g::Gmod)(k, w) = κ0 * w + κ1 * exp(-β * g.a[k]) * (-expm1(-β * g.b * w)) / (β * g.b)

function energy_gen(x, m, φ, V0)
    E = 0.0; V = 0.0
    @inbounds for k in eachindex(m.tris)
        y = Fast.gather(x, m.tris[k]); E += φ(k, Fast.Wel(y, m.g0inv[k], m.A0[k])); V += Fast.Vel(y)
    end
    E + η/2 * (V0 - V)^2
end
function assemble_gen!(S, pos, gr, gV, x, m, φ, V0)
    fill!(S.nzval, 0.0); fill!(gr, 0.0); fill!(gV, 0.0)
    V = sum(Fast.Vel(Fast.gather(x, t)) for t in m.tris); c = η * (V0 - V); E = 0.0; e = 0
    @inbounds for k in eachindex(m.tris)
        t = m.tris[k]; y = Fast.gather(x, t); d = Fast.dofs(t)
        f = z -> φ(k, Fast.Wel(z, m.g0inv[k], m.A0[k]))
        E += f(y)
        ge = ForwardDiff.gradient(f, y); He = ForwardDiff.hessian(f, y)
        gv = ForwardDiff.gradient(Fast.Vel, y); Hv = ForwardDiff.hessian(Fast.Vel, y)
        H = He - c * Hv
        for a in 1:9; gr[d[a]] += ge[a] - c * gv[a]; gV[d[a]] += gv[a]; end
        for b in 1:9, a in 1:9; e += 1; S.nzval[pos[e]] += H[a, b]; end
    end
    E + η/2 * (V0 - V)^2
end
mutable struct Sol; m; S; pos; F; end
Sol(m) = (P = Fast.build_pattern(m); Sol(m, P[1], P[2], nothing))
function newton_gen!(x, s, φ, V0; gtol=1e-8, maxit=200)
    m = s.m; n = length(x); gr = zeros(n); gV = zeros(n); μ = 0.0
    for it in 0:maxit
        E = assemble_gen!(s.S, s.pos, gr, gV, x, m, φ, V0)
        maximum(abs, gr) < gtol && return it
        scale = sum(abs, s.S.nzval) / length(s.S.nzval); μ = max(μ / 100, 1e-10 * scale)
        while true
            try
                s.F === nothing ? (s.F = cholesky(Symmetric(s.S); shift=μ)) : cholesky!(s.F, Symmetric(s.S); shift=μ)
                issuccess(s.F) && break
            catch err; err isa PosDefException || rethrow(); end
            μ = max(10μ, 1e-6 * scale)
        end
        u = s.F \ (-gr); w = s.F \ gV
        dx = u .- w .* (η * dot(gV, u) / (1 + η * dot(gV, w)))
        slope = dot(gr, dx); slope >= 0 && (dx = -gr; slope = -dot(gr, gr))
        t = 1.0
        while energy_gen(x .+ t .* dx, m, φ, V0) > E + 1e-4 * t * slope + 1e-12 * abs(E) && t > 1e-12; t /= 2; end
        x .+= t .* dx
    end
    error("Newton did not converge")
end

X0, Fc = icosphere(3); m = Fast.FMesh(X0, Fc); M = length(Fc); n = 3size(X0, 1)
ψ0 = [mean(X0[i, 3] > 0 ? 1.0 : 0.0 for i in f) for f in Fc]
V0 = 1.5 * Fast.volume(vec(permutedims(X0)), m)
W(x) = Fast.stretch_per_face(x, m)
rhs(ψ, x) = σ0 .* W(x) .- α .* ψ
eqsolve!(x, s, ψ) = newton_gen!(x, s, Glin(Fast.kappa.(ψ)), V0)

# ---------- (1) spectrum of J = -αI + σ0 Bᵀ H⁺ B |D|  ----------
function spectrum(x, ψ)
    s = Sol(m); gr = zeros(n); gV = zeros(n)
    assemble_gen!(s.S, s.pos, gr, gV, x, m, Glin(Fast.kappa.(ψ)), V0)
    H = Matrix(s.S) + η * gV * gV'
    ev, U = eigen(Symmetric(H)); keep = abs.(ev) .> 1e-8 * maximum(abs, ev)
    Hp = U[:, keep] * Diagonal(1 ./ ev[keep]) * U[:, keep]'          # pseudo-inverse (6 rigid modes removed)
    B = zeros(n, M)
    for k in 1:M
        t = m.tris[k]; y = Fast.gather(x, t); d = Fast.dofs(t)
        B[d, k] .= ForwardDiff.gradient(z -> Fast.Wel(z, m.g0inv[k], m.A0[k]), y)
    end
    D = Diagonal(-κ1 * β * exp.(-β .* ψ))                         # κ'(ψ) < 0
    J = -α * I + (-σ0) * (B' * Hp * B * D)
    λ = eigvals(J)
    return extrema(ev[keep]), extrema(real.(λ)), maximum(abs, imag.(λ))
end
x = vec(permutedims(X0)) |> collect; s0 = Sol(m); eqsolve!(x, s0, ψ0)
hr, lr, li = spectrum(x, ψ0)
@printf("t=0: Hessian eigenvalues (w/o rigid modes) in [%.2e, %.2e]; J eigenvalues: real in [%.3f, %.3f], max |imag| = %.1e\n", hr..., lr..., li)

# ---------- (2) time integrators ----------
const γ = 2 - sqrt(2)
function simulate(Δt, Tend, scheme)
    s = Sol(m); x = vec(permutedims(X0)) |> collect; ψ = copy(ψ0); eqsolve!(x, s, ψ)
    nsolve = 0; nnewt = 0
    for _ in 1:round(Int, Tend / Δt)
        if scheme == :euler
            ψ = ψ .+ Δt .* rhs(ψ, x); nnewt += eqsolve!(x, s, ψ); nsolve += 1
        elseif scheme == :heun
            k1 = rhs(ψ, x); ψs = ψ .+ Δt .* k1; xs = copy(x); nnewt += eqsolve!(xs, s, ψs)
            ψ = ψ .+ Δt/2 .* (k1 .+ rhs(ψs, xs)); x = xs; nnewt += eqsolve!(x, s, ψ); nsolve += 2
        else  # TR-BDF2: trapezoidal stage to t+γΔt, then BDF2 stage; each stage = one modified-energy minimisation
            fn = rhs(ψ, x)
            d1 = 1 + γ * Δt * α / 2
            a1 = (ψ .+ (γ * Δt / 2) .* fn) ./ d1; b1 = (γ * Δt / 2) * σ0 / d1
            nnewt += newton_gen!(x, s, Gmod(a1, b1), V0); ψγ = a1 .+ b1 .* W(x)
            c2 = (1 - γ) / (2 - γ) * Δt; d2 = 1 + c2 * α
            r = ψγ ./ (γ * (2 - γ)) .- ((1 - γ)^2 / (γ * (2 - γ))) .* ψ
            a2 = r ./ d2; b2 = c2 * σ0 / d2
            nnewt += newton_gen!(x, s, Gmod(a2, b2), V0); ψ = a2 .+ b2 .* W(x); nsolve += 2
        end
    end
    return ψ, x, nsolve, nnewt
end
Tend = 2.0
simulate(0.5, 1.0, :trbdf2); simulate(0.5, 1.0, :heun)      # compile
ψref, xref, _, _ = simulate(0.00125, Tend, :heun)
@printf("ψ_ref range at t=%.0f: %.3f..%.3f (clamp to [0,1] never active)\n", Tend, extrema(ψref)...)
hr, lr, li = spectrum(xref, ψref)
@printf("t=2: J eigenvalues: real in [%.3f, %.3f], max |imag| = %.1e\n", lr..., li)
for scheme in (:euler, :heun, :trbdf2), Δt in (0.5, 0.2, 0.1, 0.05, 0.02)
    t = @elapsed ((ψ, xx, ns, nn) = simulate(Δt, Tend, scheme))
    @printf("%-7s Δt = %-5g  error = %.2e   stage solves = %4d   Newton its = %5d   time = %.2f s\n",
            scheme, Δt, maximum(abs, ψ - ψref), ns, nn, t)
end
