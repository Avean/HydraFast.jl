# No pumping: reference sphere of radius R0, constant target volume V0 = c·V(reference) (the
# stretch), uniform ψ + small noise. Counts the heads at the end.
# usage: julia --project examples/head_formation/stretch_scan.jl <mesh> <legacy|density> <σ0> <R0> <c1,c2,…> [T] [η]
#        julia --project examples/head_formation/stretch_scan.jl --check-scaling
#
# Scaling: X → R0·X leaves the strains of x/R0 unchanged, A0 → R0²·A0, V → R0³·V, so
# E = R0²·[Σ κ A0' f + (η R0⁴)/2 (V0' − V')²]: the reference size acts only through
# η_eff = η·R0⁴ and, for the legacy source σ0·W_k ∝ A0, σ0_eff = σ0·R0² (the density source is
# unchanged). The stretch c is independent of R0.
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "heads.jl"))

if ARGS[1] == "--check-scaling"
    X, tris = icosphere(3)
    M = length(tris)
    ψ0 = 0.05 .+ 0.01 .* rand(MersenneTwister(1), M)
    o = Options(newton=:chord)
    for (s, src) in ((2.0, :legacy), (3.0, :density))
        oo = Options(o; source=src)
        a = experiment(s .* X, tris, ψ0; T=20.0, restf=2.5, opts=oo, every=100)
        b = experiment(X, tris, ψ0; T=20.0, restf=2.5, opts=oo, every=100,
                       params=Params(σ0=src === :legacy ? 20 * s^2 : 20.0, η=100 * s^4))
        dψ = maximum(abs, a.snapshots[end].ψ - b.snapshots[end].ψ)
        dx = maximum(abs, a.snapshots[end].x ./ s - b.snapshots[end].x)
        println(@sprintf("R0 = %g, %s source vs R0 = 1 with σ0·%g, η·%g: max|Δψ| %.1e, max|Δx/R0| %.1e",
                         s, src, src === :legacy ? s^2 : 1.0, s^4, dψ, dx))
    end
    exit()
end

meshname, source = ARGS[1], Symbol(ARGS[2])
σ0, R0 = parse(Float64, ARGS[3]), parse(Float64, ARGS[4])
cs = parse.(Float64, split(ARGS[5], ","))
T = length(ARGS) ≥ 6 ? parse(Float64, ARGS[6]) : 60.0
η = length(ARGS) ≥ 7 ? parse(Float64, ARGS[7]) : 100.0
X0, tris = getmesh(meshname)
X = R0 .* X0
g = Geo(X0, tris)
M = length(tris)
ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), M), 0, 1)
opts = Options(newton=:chord, source=source)
params = Params(σ0=σ0, η=η)
σeff = source === :legacy ? σ0 * mean(g.A0) * R0^2 : σ0
println(@sprintf("%s (%d nodes), %s σ0 %g, R0 %g, η %g → η_eff %.3g, density-equivalent σ0 %.3g; T %g",
                 meshname, size(X, 1), source, σ0, R0, η, η * R0^4, σeff, T))
for c in cs
    local res
    t = @elapsed try
        res = experiment(X, tris, ψ0; T=T, restf=c, opts=opts, params=params, every=50)
    catch err
        println(@sprintf("  c %5.2f  FAILED: %s", c, first(sprint(showerror, err), 150)))
        continue
    end
    s = res.snapshots[end]
    kind, n, areas, ang = classify(g, s.ψ)
    m = metrics(g, s.x ./ R0, s.ψ)
    # did the state change during the last third? (coarsening still going on)
    s2 = res.snapshots[round(Int, 2 * length(res.snapshots) / 3)]
    k2, n2, _, _ = classify(g, s2.ψ)
    println(@sprintf("  c %5.2f  (%5.1f s)  %-12s areas %-22s angle %5.0f°  | t=%g: %-10s | %s", c, t, kind,
                     join([@sprintf("%.2f", a) for a in areas[1:min(end, 4)]], " "), ang, s2.t, k2, fmtm(m)))
    flush(stdout)
end
