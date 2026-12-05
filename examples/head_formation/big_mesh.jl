# Head formation on the large mesh (icosphere 5, 10 242 nodes): phase 1 with the given target
# volume (sawtooth or constant), phase 2 constant V0 = 1.5·V (pumping off). Saves the run.
# usage: julia --project examples/head_formation/big_mesh.jl <label> <legacy|density> <σ0> <grad> <amp> <restf> [T1] [T2] [level]
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)

label = ARGS[1]
source = Symbol(ARGS[2])
σ0, grad, amp, restf = parse.(Float64, ARGS[3:6])
T1 = length(ARGS) ≥ 7 ? parse(Float64, ARGS[7]) : 50.0
T2 = length(ARGS) ≥ 8 ? parse(Float64, ARGS[8]) : 50.0
lvl = length(ARGS) ≥ 9 ? parse(Int, ARGS[9]) : 5
Δt = 0.02
X, tris = icosphere(lvl)
g = Geo(X, tris)
M = length(tris)
ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), M), 0, 1)
m = HF.Mesh(X, tris)
st = SimState(m, X, ψ0; opts=Options(newton=:chord, source=source), params=Params(σ0=σ0))
Vs = st.V0 / 1.5
Vr = restf * Vs
st.V0 = Vr
println("$label: icosphere $lvl ($(size(X, 1)) nodes), source $source, σ0 $σ0, V0 from $(restf)·V, ",
        "grad $grad, amp $amp; T1 $T1, then V0 = 1.5·V for T2 $T2; $(Threads.nthreads()) thread(s)")
flush(stdout)
cb_last = Ref(time())
tA = @elapsed runA = simulate(st, round(Int, T1 / Δt), Δt;
                              schedule=VolumeSchedule(Vr; V0grad=grad, V0thresh=Vr + amp), save_every=25)
st.V0 = 1.5 * Vs
tB = @elapsed runB = T2 > 0 ? simulate(st, round(Int, T2 / Δt), Δt; schedule=VolumeSchedule(st.V0), save_every=25) :
                              nothing
snaps = runB === nothing ? runA.snapshots : vcat(runA.snapshots, runB.snapshots[2:end])
for (i, s) in enumerate(snaps)
    (i - 1) % 5 == 0 || i == length(snaps) || continue
    println(@sprintf("  t %6.1f  V0/V %.2f  %s", s.t, s.V0 / Vs, fmtm(metrics(g, s.x, s.ψ))))
end
nst = round(Int, (T1 + T2) / Δt)
println(@sprintf("wall %.0f + %.0f s (%.1f ms/step)", tA, tB, 1000 * (tA + tB) / nst))
run = Run(runA.mesh, runA.params, runA.opts, runA.schedule, snaps, tA + tB)
save_run(joinpath(mkpath(OUTDIR), "run_big_$label.jld2"), run)
