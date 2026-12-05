# Run one head case (seed 1: pumping for T1, then constant V0 for T2) and render a strip of
# snapshots (head turned to the top, side view) plus P(t), ψ range and V0/V(sphere).
# usage: julia --project=examples examples/head_formation/render.jl <case> [outdir]
using HydraFast, GLMakie, LinearAlgebra, Printf, Random, Statistics
include(joinpath(@__DIR__, "lib.jl"))
GLMakie.activate!(visible=false)

const CASES = Dict(
    "C1" => (mesh="Even81", source=:legacy, σ0=20.0, grad=0.0, amp=0.5, shape=:free,
             title="reference mesh IC_Even81 (81 nodes), legacy source σ0 = 20, constant V0 = 1.5·V"),
    "C2" => (mesh="ico3", source=:density, σ0=0.8, grad=1.0, amp=2.0, shape=:free,
             title="icosphere 3, density source σ0 = 0.8, sawtooth V0: 1.5·V → +2 (grad 1), then constant"),
    "C3" => (mesh="ico3", source=:legacy, σ0=20.0, grad=10.0, amp=8.0, shape=:free,
             title="icosphere 3, legacy source σ0 = 20, sawtooth V0: 1.5·V → +8 (grad 10), then constant"),
    "C4" => (mesh="ico3", source=:density, σ0=0.8, grad=1.0, amp=2.0, shape=:sphere,
             title="as C2 with shape = :sphere (no bulging possible)"),
)
#   or: julia --project=examples examples/head_formation/render.jl <run.jld2> <T1> <t1,t2,…> <title>
#       (figure from a saved run, e.g. from big_mesh.jl; T1 = end of the pumping phase)
if endswith(ARGS[1], ".jld2")
    saved = load_run(ARGS[1])
    case = replace(basename(ARGS[1]), r"^run_" => "", ".jld2" => "")
    outdir = dirname(abspath(ARGS[1]))
    T1 = parse(Float64, ARGS[2])
    ts = parse.(Float64, split(ARGS[3], ","))
    title = ARGS[4]
    X, tris = x_to_nodes(saved.mesh.X0), saved.mesh.tris
    snaps = saved.snapshots
    Vs = HF.total_volume(SignedVolume(), saved.mesh, saved.mesh.X0)
else
    case = ARGS[1]
    outdir = length(ARGS) ≥ 2 ? ARGS[2] : OUTDIR
    mkpath(outdir)
    c = CASES[case]
    title = c.title
    X, tris = getmesh(c.mesh)
    ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), length(tris)), 0, 1)
    m = HydraFast.Mesh(X, tris)
    st = SimState(m, X, ψ0; opts=Options(newton=:chord, source=c.source, shape=c.shape), params=Params(σ0=c.σ0))
    Vr = st.V0
    Vs = Vr / 1.5
    T1, T2, Δt = 50.0, 50.0, 0.02
    runA = simulate(st, round(Int, T1 / Δt), Δt; schedule=VolumeSchedule(Vr; V0grad=c.grad, V0thresh=Vr + c.amp),
                    save_every=5)
    st.V0 = Vr
    runB = simulate(st, round(Int, T2 / Δt), Δt; schedule=VolumeSchedule(Vr), save_every=5)
    snaps = vcat(runA.snapshots, runB.snapshots[2:end])      # the state keeps t and step
    full = Run(runA.mesh, runA.params, runA.opts, runA.schedule, snaps, runA.runtime + runB.runtime)
    save_run(joinpath(outdir, "run_$case.jld2"), full)
    ts = c.grad == 0 ? [0.0, 2.0, 4.0, 6.0, 10.0, 50.0, 100.0] : [0.0, 10.0, 14.0, 16.0, 20.0, 50.0, 100.0]
end
g = Geo(X, tris)
M = length(tris)

# head direction at the end of the pumping phase → rotate it to +z
sA = snaps[argmin(abs.([s.t for s in snaps] .- T1))]
w = g.A0 .* (sA.ψ .- minimum(sA.ψ))
pv = vec(sum(w .* g.dir; dims=1))
d = norm(pv) > 1e-9 ? normalize(pv) : [0.0, 0, 1]
function rot_to_z(d)
    z = [0.0, 0, 1]
    v = cross(d, z)
    s, cθ = norm(v), dot(d, z)
    s < 1e-12 && return cθ > 0 ? Matrix(1.0I, 3, 3) : Diagonal([1.0, -1, -1])
    K = [0 -v[3] v[2]; v[3] 0 -v[1]; -v[2] v[1] 0]
    return I + K + K * K * ((1 - cθ) / s^2)
end
Rm = rot_to_z(d)

function flatmesh(x, ψ)
    P = Point3f[]
    C = Float32[]
    for (k, t) in enumerate(tris)
        for i in t
            push!(P, Point3f(Rm * x[3i-2:3i]))
            push!(C, ψ[k])
        end
    end
    F = [GLMakie.GeometryBasics.GLTriangleFace(3k - 2, 3k - 1, 3k) for k in 1:M]
    return GLMakie.GeometryBasics.Mesh(P, F), C
end

fig = Figure(size=(2100, 950), fontsize=18)
Label(fig[1, 1:8], "$case: $title"; fontsize=22, tellwidth=false)
idx = [argmin(abs.([s.t for s in snaps] .- tq)) for tq in ts]
lim = 1.05 * maximum(maximum(norm(snaps[i].x[3k-2:3k]) for k in 1:size(X, 1)) for i in idx)
for (j, i) in enumerate(idx)
    s = snaps[i]
    me = metrics(g, s.x, s.ψ)
    Label(fig[2, j], @sprintf("t = %.0f%s\nP %.2f  bulge %+.2f", s.t, s.t > T1 + 1e-9 ? " (V0 const)" : "",
                              me.P, isnan(me.bulge) ? 0.0 : me.bulge); fontsize=16, tellwidth=false)
    ax = Axis3(fig[3, j]; aspect=:data, azimuth=0.3π, elevation=0.08π, protrusions=0)
    hidedecorations!(ax)
    hidespines!(ax)
    msh, col = flatmesh(s.x, s.ψ)
    mesh!(ax, msh; color=col, colormap=:viridis, colorrange=(0, 1), shading=NoShading)
    limits!(ax, -lim, lim, -lim, lim, -lim, lim)
end
Colorbar(fig[3, 8]; colormap=:viridis, limits=(0, 1), label="ψ", height=Relative(0.7))
ms = [metrics(g, s.x, s.ψ) for s in snaps]
tt = [s.t for s in snaps]
ax1 = Axis(fig[4, 1:4]; xlabel="t", ylabel="P (polarisation)", title="P ≈ 0.7: one spot (head); P = 0: uniform")
lines!(ax1, tt, [m.P for m in ms]; color=:black, label="P")
lines!(ax1, tt, [m.hi - m.lo for m in ms]; color=:orange, label="max ψ − min ψ")
lines!(ax1, tt, [m.mean for m in ms]; color=:steelblue, label="mean ψ")
vlines!(ax1, [T1]; color=:gray, linestyle=:dash)
axislegend(ax1; position=:rb)
ax2 = Axis(fig[4, 5:8]; xlabel="t", ylabel="volume / V(sphere)", title="pumping (dashed line: pumping off)")
lines!(ax2, tt, [s.V0 / Vs for s in snaps]; color=:gray, label="V0")
lines!(ax2, tt, [s.V / Vs for s in snaps]; color=:black, label="V")
vlines!(ax2, [T1]; color=:gray, linestyle=:dash)
axislegend(ax2; position=:rt)
rowsize!(fig.layout, 3, Relative(0.5))
rowsize!(fig.layout, 4, Relative(0.3))
path = joinpath(outdir, "head_$case.png")
save(path, fig)
println("wrote $path")
