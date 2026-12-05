# Can two heads coexist? Start from two ψ = 1 caps (half-angle `cap`, separated by `sep`
# degrees) on ψ = 0.05, constant V0 = c·V(reference), and watch whether both survive.
# usage: julia --project examples/head_formation/two_heads.jl <mesh> <legacy|density> <σ0> <η> <c1,c2,…> [sep] [cap] [T] [cap2] [noise]
#   cap2: half-angle of the second cap (default cap); noise: amplitude of U(-1/2,1/2) noise added to ψ0
include(joinpath(@__DIR__, "lib.jl"))
include(joinpath(@__DIR__, "heads.jl"))
BLAS.set_num_threads(1)

meshname, source = ARGS[1], Symbol(ARGS[2])
σ0, η = parse(Float64, ARGS[3]), parse(Float64, ARGS[4])
cs = parse.(Float64, split(ARGS[5], ","))
sep = length(ARGS) ≥ 6 ? parse(Float64, ARGS[6]) : 180.0
cap = length(ARGS) ≥ 7 ? parse(Float64, ARGS[7]) : 30.0
T = length(ARGS) ≥ 8 ? parse(Float64, ARGS[8]) : 100.0
cap2 = length(ARGS) ≥ 9 ? parse(Float64, ARGS[9]) : cap
noise = length(ARGS) ≥ 10 ? parse(Float64, ARGS[10]) : 0.0
X, tris = getmesh(meshname)
g = Geo(X, tris)
M = length(tris)
d1 = [0.0, 0, 1]
d2 = [sind(sep), 0, cosd(sep)]
ψ0 = [dot(g.dir[k, :], d1) > cosd(cap) || dot(g.dir[k, :], d2) > cosd(cap2) ? 1.0 : 0.05 for k in 1:M]
ψ0 = clamp.(ψ0 .+ noise .* (rand(MersenneTwister(1), M) .- 0.5), 0, 1)
opts = Options(newton=:chord, source=source)
params = Params(σ0=σ0, η=η)
println(@sprintf("%s, %s σ0 %g, η %g; two caps of %g° and %g° half-angle, %g° apart (%.2f of the area), noise %g; T %g",
                 meshname, source, σ0, η, cap, cap2, sep, sum(g.A0[ψ0 .> 0.5]) / sum(g.A0), noise, T))
for c in cs
    local res
    t = @elapsed try
        res = experiment(X, tris, ψ0; T=T, restf=c, opts=opts, params=params, every=50)
    catch err
        println(@sprintf("  c %6.2f  FAILED: %s", c, first(sprint(showerror, err), 150)))
        continue
    end
    line = String[]
    for frac in (0.1, 0.3, 0.6, 1.0)
        s = res.snapshots[max(1, round(Int, frac * length(res.snapshots)))]
        kind, n, areas, ang = classify(g, s.ψ)
        push!(line, @sprintf("t=%g: %s (%s)", s.t, kind, join([@sprintf("%.2f", a) for a in areas[1:min(end, 3)]], " ")))
    end
    s = res.snapshots[end]
    println(@sprintf("  c %6.2f (%4.1f s) V/V0 %.2f | %s", c, t, s.V / s.V0, join(line, " | ")))
    flush(stdout)
end
