# Does a head form from uniform ψ + small noise on a sphere with pumping? Shared helpers:
# metrics of ψ patterns and shapes, mesh loading, one experiment run. Results: NOTES.md,
# section "Head formation from a uniform state".
#
#   scan_pumping.jl       sawtooth rate × amplitude scan on one mesh
#   threshold.jl          amplitude threshold, and constant V0 at larger rest volumes
#   seeds_persistence.jl  seed dependence of the head direction; pumping switched off afterwards
#   noise_and_mesh.jl     formation time vs noise amplitude; mesh template on IC_Even81
#   big_mesh.jl           one run on icosphere 5 (10 242 nodes), saved to out/head_formation
#   gui_recipe.jl         the viewer's setup path (SimSetup → build_state) on icosphere 5
#   stretch_scan.jl       no pumping: reference radius R0 × stretch c = V0/V(reference), head count
#   two_heads.jl          two seeded ψ caps: do both survive?
#   heads.jl              head counting / classification (used by the three scripts above and below)
#   render.jl             snapshot strip + P(t) and V0(t) as PNG (GLMakie, --project=examples),
#                         for a case (runs it) or for a saved run
#   gallery.jl            final states of several runs side by side (GLMakie, --project=examples)
using HydraFast, LinearAlgebra, Printf, Random, Statistics

const HF = HydraFast
const OUTDIR = joinpath(@__DIR__, "..", "..", "out", "head_formation")

"""
    getmesh(name) -> (X, tris)

`ico<k>`: icosphere(k); `Even81`, `Even160`: the Hydra_General meshes (from `ENV["HYDRA_REPO"]`
if set, otherwise the copies in `test/data`).
"""
function getmesh(name)
    startswith(name, "ico") && return icosphere(parse(Int, name[4:end]))
    repo = get(ENV, "HYDRA_REPO", "")
    if !isempty(repo)
        s = load_ic(joinpath(repo, "data", "IC_$name.jld2"))
        return Matrix{Float64}(s.Nodes), s.Triangles
    end
    r = HF.JLD2.load(joinpath(@__DIR__, "..", "..", "test", "data", "ref_IC_$name.jld2"))
    return r["X0"], r["tris"]
end

struct Geo
    A0::Vector{Float64}             # reference face areas
    dir::Matrix{Float64}            # unit directions of the reference face centroids (M×3)
    adj::Vector{Vector{Int}}        # face adjacency (shared edge)
    nodefaces::Vector{Vector{Int}}  # faces around each node
end

function Geo(X::AbstractMatrix, tris)
    M = length(tris)
    A0 = zeros(M)
    dir = zeros(M, 3)
    edges = Dict{Tuple{Int,Int},Vector{Int}}()
    nodefaces = [Int[] for _ in 1:size(X, 1)]
    for (k, t) in enumerate(tris)
        a, b, c = X[t[1], :], X[t[2], :], X[t[3], :]
        A0[k] = norm(cross(b - a, c - a)) / 2
        dir[k, :] = normalize((a + b + c) / 3)
        for (i, j) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
            push!(get!(edges, minmax(i, j), Int[]), k)
        end
        for i in t
            push!(nodefaces[i], k)
        end
    end
    adj = [Int[] for _ in 1:M]
    for fs in values(edges)
        length(fs) == 2 || continue
        push!(adj[fs[1]], fs[2])
        push!(adj[fs[2]], fs[1])
    end
    return Geo(A0, dir, adj, nodefaces)
end

# number of connected regions of faces with ψ above `thr` (and the area of the largest)
function spots(g::Geo, ψ, thr)
    M = length(ψ)
    seen = falses(M)
    n = 0
    big = 0.0
    for k in 1:M
        (ψ[k] > thr && !seen[k]) || continue
        n += 1
        area = 0.0
        stack = [k]
        seen[k] = true
        while !isempty(stack)
            f = pop!(stack)
            area += g.A0[f]
            for h in g.adj[f]
                if ψ[h] > thr && !seen[h]
                    seen[h] = true
                    push!(stack, h)
                end
            end
        end
        big = max(big, area)
    end
    return n, big / sum(g.A0)
end

"""
Metrics of a state:
- mean, std, lo, hi of ψ;
- P: polarisation |Σ A ψ ĉ| / Σ A ψ of (ψ − min ψ) (0 uniform, 0.5 half sphere, → 1 small spot);
- nspot, fspot: number of connected regions with ψ above the midrange, area fraction of the largest;
- bulge: radius of the nodes in the polarisation direction (top 5 %) / mean radius − 1;
- asph: (max r − min r) / mean r.
"""
function metrics(g::Geo, x::AbstractVector, ψ::AbstractVector)
    lo, hi = extrema(ψ)
    w = g.A0 .* (ψ .- lo)
    s = sum(w)
    pvec = s > 0 ? vec(sum(w .* g.dir; dims=1)) ./ s : zeros(3)
    P = norm(pvec)
    nspot, fspot = hi - lo > 1e-3 ? spots(g, ψ, (lo + hi) / 2) : (0, 0.0)
    N = length(x) ÷ 3
    r = [norm(x[3i-2:3i]) for i in 1:N]
    rm = mean(r)
    bulge = NaN
    if P > 1e-6
        u = normalize(pvec)
        c = [dot(x[3i-2:3i], u) / r[i] for i in 1:N]
        top = sortperm(c; rev=true)[1:max(1, N ÷ 20)]
        bulge = mean(r[top]) / rm - 1
    end
    return (mean=mean(ψ), std=std(ψ), lo=lo, hi=hi, P=P, nspot=nspot, fspot=fspot, bulge=bulge,
            asph=(maximum(r) - minimum(r)) / rm, R=rm)
end

fmtm(m) = @sprintf("ψ %.3f±%.3f [%.3f,%.3f]  P %.2f  spots %d (%.2f)  bulge %+.3f  asph %.3f  R %.3f",
                   m.mean, m.std, m.lo, m.hi, m.P, m.nspot, m.fspot, m.bulge, m.asph, m.R)

"""
    experiment(X, tris, ψ0; T, Δt, grad, amp, restf, opts, params, every) -> Run

Legacy Euler with fixed Δt from the reference sphere (positions `X`, not in equilibrium) and
face values `ψ0`. Target volume: sawtooth starting at `restf`·V(sphere), growing by `grad` per
unit time and reset when it exceeds the rest value by `amp` (volume units; `grad = 0`: constant).
"""
function experiment(X, tris, ψ0; T=30.0, Δt=0.02, grad=0.0, amp=0.5, restf=1.5,
                    opts=Options(newton=:chord), params=Params(), every=50)
    m = HF.Mesh(X, tris)
    st = SimState(m, X, ψ0; opts=opts, params=params)
    V = HF.total_volume(SignedVolume(), m, m.X0)
    Vr = restf * V
    st.V0 = Vr
    sch = VolumeSchedule(Vr; V0grad=grad, V0thresh=Vr + amp)
    nsteps = round(Int, T / Δt)
    run = simulate(st, nsteps, Δt; schedule=sch, save_every=every)
    return run
end
