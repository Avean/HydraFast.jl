# Final states of several runs side by side (two views each), no pumping, constant V0.
# Each case: "mesh:source:σ0:R0:c:η[:ψ0]" with ψ0 = noise (default; 0.05 + 0.01·U) or
# "two:<sep>:<cap>[:<noise>[:<cap2>]]" (two ψ = 1 caps on ψ = 0.05, the second of half-angle cap2),
# e.g. ico3:density:0.8:1:1.75:100:two:180:30:0.05:28.
# usage: julia --project=examples examples/head_formation/gallery.jl <name> <T> <case1> <case2> …
using HydraFast, GLMakie, LinearAlgebra, Printf, Random, Statistics
include(joinpath(@__DIR__, "lib.jl"))
include(joinpath(@__DIR__, "heads.jl"))
GLMakie.activate!(visible=false)

name = ARGS[1]
T = parse(Float64, ARGS[2])
cases = ARGS[3:end]

# axis of the pattern: eigenvector of Σ A ψ̃ (ĉĉᵀ − I/3) with the largest |eigenvalue| → +z
function pattern_axis(g, ψ)
    w = g.A0 .* (ψ .- minimum(ψ))
    Q = zeros(3, 3)
    for k in eachindex(w)
        c = g.dir[k, :]
        Q .+= w[k] .* (c * c' - I / 3)
    end
    e = eigen(Symmetric(Q))
    v = e.vectors[:, argmax(abs.(e.values))]
    pv = vec(sum(w .* g.dir; dims=1))
    norm(pv) / sum(w) > 0.3 && return normalize(pv)       # a polar head: its direction
    return v
end
function rot_to_z(d)
    z = [0.0, 0, 1]
    v = cross(d, z)
    s, cθ = norm(v), dot(d, z)
    s < 1e-12 && return cθ > 0 ? Matrix(1.0I, 3, 3) : Matrix(Diagonal([1.0, -1, -1]))
    K = [0 -v[3] v[2]; v[3] 0 -v[1]; -v[2] v[1] 0]
    return I + K + K * K * ((1 - cθ) / s^2)
end
function flatmesh(x, ψ, tris, Rm)
    P = Point3f[]
    C = Float32[]
    for (k, t) in enumerate(tris), i in t
        push!(P, Point3f(Rm * x[3i-2:3i]))
        push!(C, ψ[k])
    end
    F = [GLMakie.GeometryBasics.GLTriangleFace(3k - 2, 3k - 1, 3k) for k in 1:length(tris)]
    return GLMakie.GeometryBasics.Mesh(P, F), C
end

n = length(cases)
fig = Figure(size=(330 * n + 80, 760), fontsize=16)
for (j, spec) in enumerate(cases)
    p = split(spec, ":")
    meshname, source = p[1], Symbol(p[2])
    σ0, R0, c, η = parse.(Float64, p[3:6])
    X0, tris = getmesh(meshname)
    g = Geo(X0, tris)
    M = length(tris)
    if length(p) ≥ 9 && p[7] == "two"
        sep, cap = parse.(Float64, p[8:9])
        cap2 = length(p) ≥ 11 ? parse(Float64, p[11]) : cap
        d1, d2 = [0.0, 0, 1], [sind(sep), 0, cosd(sep)]
        ψ0 = [dot(g.dir[k, :], d1) > cosd(cap) || dot(g.dir[k, :], d2) > cosd(cap2) ? 1.0 : 0.05 for k in 1:M]
        if length(p) ≥ 10
            ψ0 = clamp.(ψ0 .+ parse(Float64, p[10]) .* (rand(MersenneTwister(1), M) .- 0.5), 0, 1)
        end
    else
        ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), M), 0, 1)
    end
    res = experiment(R0 .* X0, tris, ψ0; T=T, restf=c, opts=Options(newton=:chord, source=source),
                     params=Params(σ0=σ0, η=η), every=500)
    s = res.snapshots[end]
    kind, nh, areas, ang = classify(g, s.ψ)
    Rm = rot_to_z(pattern_axis(g, s.ψ))
    x = s.x ./ R0
    lim = 1.05 * maximum(norm(x[3i-2:3i]) for i in 1:size(X0, 1))
    Label(fig[1, j], @sprintf("%s %s σ0 %g\nR0 %g, c = V0/V %g, η %g%s\n→ %s %s", meshname, source, σ0, R0, c, η,
                              length(p) ≥ 7 ? "\nstart: " * join(p[7:end], " ") : "", kind,
                              join([@sprintf("%.2f", a) for a in areas[1:min(end, 3)]], " "));
          fontsize=14, tellwidth=false)
    for (row, (az, el)) in enumerate(((0.25π, 0.05π), (0.25π, 0.5π)))
        ax = Axis3(fig[row + 1, j]; aspect=:data, azimuth=az, elevation=el, protrusions=0)
        hidedecorations!(ax)
        hidespines!(ax)
        msh, col = flatmesh(x, s.ψ, tris, Rm)
        mesh!(ax, msh; color=col, colormap=:viridis, colorrange=(0, 1), shading=NoShading)
        limits!(ax, -lim, lim, -lim, lim, -lim, lim)
    end
    println(spec, " → ", kind, " ", areas, "  (t = ", s.t, ")")
    flush(stdout)
end
Label(fig[2, 0], "side"; rotation=π / 2, tellheight=false)
Label(fig[3, 0], "top"; rotation=π / 2, tellheight=false)
path = joinpath(mkpath(OUTDIR), "gallery_$name.png")
save(path, fig)
println("wrote $path")
