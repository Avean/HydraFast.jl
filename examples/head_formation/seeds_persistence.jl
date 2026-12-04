# Head formation: dynamics, seed dependence, persistence after the pumping stops.
# usage: julia --project examples/head_formation/seeds_persistence.jl <case>
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)

const CASES = Dict(
    "C1" => (mesh="Even81", source=:legacy, σ0=20.0, grad=0.0, amp=0.5, shape=:free),
    "C2" => (mesh="ico3", source=:density, σ0=0.8, grad=1.0, amp=2.0, shape=:free),
    "C3" => (mesh="ico3", source=:legacy, σ0=20.0, grad=10.0, amp=8.0, shape=:free),
    "C4" => (mesh="ico3", source=:density, σ0=0.8, grad=1.0, amp=2.0, shape=:sphere),
    "C5" => (mesh="ico4", source=:density, σ0=0.8, grad=1.0, amp=2.0, shape=:free),
)
c = CASES[ARGS[1]]
X, tris = getmesh(c.mesh)
g = Geo(X, tris)
M = length(tris)
println("case $(ARGS[1]): $c, $(size(X,1)) nodes")
T1, T2, Δt = 50.0, 50.0, 0.02
dirs = Vector{Float64}[]
for seed in 0:5
    ψ0 = seed == 0 ? fill(0.05, M) : clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(seed), M), 0, 1)
    m = Mesh(X, tris)
    opts = Options(newton=:chord, source=c.source, shape=c.shape)
    st = SimState(m, X, ψ0; opts=opts, params=Params(σ0=c.σ0))
    Vr = st.V0
    sch = VolumeSchedule(Vr; V0grad=c.grad, V0thresh=Vr + c.amp)
    tA = @elapsed runA = simulate(st, round(Int, T1 / Δt), Δt; schedule=sch, save_every=25)
    st.V0 = Vr                                              # pumping off
    tB = @elapsed runB = simulate(st, round(Int, T2 / Δt), Δt; schedule=VolumeSchedule(Vr), save_every=25)
    msA = [metrics(g, s.x, s.ψ) for s in runA.snapshots]
    msB = [metrics(g, s.x, s.ψ) for s in runB.snapshots]
    iform = findfirst(m -> m.hi - m.lo > 0.5 && m.P > 0.4, msA)
    tform = iform === nothing ? NaN : runA.snapshots[iform].t
    s = runA.snapshots[end]
    w = g.A0 .* (s.ψ .- minimum(s.ψ))
    pv = vec(sum(w .* g.dir; dims=1))
    d = norm(pv) > 0 ? normalize(pv) : zeros(3)
    push!(dirs, d)
    println(@sprintf("seed %d  (%4.1f+%4.1f s)  head from t ≈ %5.1f  dir (%+.2f %+.2f %+.2f)", seed, tA, tB,
                     tform, d...))
    println("   end pumping : ", fmtm(msA[end]))
    println("   end constant: ", fmtm(msB[end]))
    # short time series during pumping
    print("   P(t):")
    for i in 1:8:length(msA)
        print(@sprintf(" %.1f:%.2f", runA.snapshots[i].t, msA[i].P))
    end
    println()
    save_run(joinpath(mkpath(OUTDIR), "run_$(ARGS[1])_s$(seed).jld2"), runA)
    flush(stdout)
end
println("cosines between head directions (seed 0..5):")
for i in eachindex(dirs)
    println("  ", join([@sprintf("%+.2f", dot(dirs[i], dirs[j])) for j in eachindex(dirs)], " "))
end
