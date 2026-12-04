# (a) Is it a linear instability? Head formation time vs. noise amplitude (ico3, density σ0 0.8,
#     sawtooth amp 2, grad 1).  (b) Reference mesh Even81: is the head position set by the mesh?
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)

function tform(g, run)
    for s in run.snapshots
        m = metrics(g, s.x, s.ψ)
        m.hi - m.lo > 0.5 && m.P > 0.4 && return s.t
    end
    return NaN
end

println("(a) ico3, density σ0 0.8, sawtooth grad 1 amp 2: head formation time vs noise")
X, tris = icosphere(3)
g = Geo(X, tris)
M = length(tris)
opts = Options(newton=:chord, source=:density)
for ε in (1e-2, 1e-3, 1e-4, 1e-6, 1e-8)
    ψ0 = 0.05 .+ ε .* rand(MersenneTwister(1), M)
    run = experiment(X, tris, ψ0; T=100.0, grad=1.0, amp=2.0, opts=opts, params=Params(σ0=0.8), every=25)
    println(@sprintf("  noise %.0e: head from t ≈ %5.1f   end: %s", ε, tform(g, run), fmtm(metrics(g, run.snapshots[end].x, run.snapshots[end].ψ))))
    flush(stdout)
end

println("(b) Even81, constant V0 = 1.5·V: head direction vs largest faces")
X8, t8 = getmesh("Even81")
g8 = Geo(X8, t8)
M8 = length(t8)
big = sortperm(g8.A0; rev=true)[1:8]
dbig = normalize(vec(sum(g8.A0[big] .* g8.dir[big, :]; dims=1)))
println(@sprintf("  face area: min %.4f max %.4f (ratio %.2f); 8 largest faces centred at (%+.2f %+.2f %+.2f)",
                 extrema(g8.A0)..., maximum(g8.A0) / minimum(g8.A0), dbig...))
for (src, σ0) in ((:legacy, 20.0), (:density, 20.0 * mean(g8.A0)))
    for seed in 1:3
        ψ0 = 0.05 .+ 0.01 .* rand(MersenneTwister(seed), M8)
        run = experiment(X8, t8, ψ0; T=50.0, opts=Options(newton=:chord, source=src), params=Params(σ0=σ0), every=25)
        sn = run.snapshots[end]
        w = g8.A0 .* (sn.ψ .- minimum(sn.ψ))
        d = normalize(vec(sum(w .* g8.dir; dims=1)))
        println(@sprintf("  %-7s σ0 %5.2f seed %d: head dir (%+.2f %+.2f %+.2f), cos to largest faces %+.2f | %s",
                         src, σ0, seed, d..., dot(d, dbig), fmtm(metrics(g8, sn.x, sn.ψ))))
        flush(stdout)
    end
end
