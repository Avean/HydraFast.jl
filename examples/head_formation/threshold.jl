# Threshold: pumping amplitude scan, and constant V0 at higher rest volumes (is it the
# oscillation or just the larger inflation?).  usage: julia --project examples/head_formation/threshold.jl <legacy|density>
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)
source = Symbol(ARGS[1])
σ0 = source === :legacy ? 20.0 : 0.8
X, tris = icosphere(3)
g = Geo(X, tris)
M = length(tris)
ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), M), 0, 1)
opts = Options(newton=:chord, source=source)
params = Params(σ0=σ0)
V = HF.total_volume(SignedVolume(), Mesh(X, tris), X |> nodes_to_x)
println("ico3, source $source, σ0 $σ0, V(sphere) $(round(V; digits=3)), T 60")
function report(label, run)
    ms = [metrics(g, s.x, s.ψ) for s in run.snapshots]
    late = ms[end-19:end]
    head = count(m -> m.hi - m.lo > 0.5 && m.P > 0.4, late) ≥ 15
    sat = all(m -> m.hi - m.lo < 0.1 && m.mean > 0.3, late)
    kind = head ? "HEAD" : sat ? "uniform high" : (maximum(m.hi - m.lo for m in late) > 0.5 ? "large patch" : "uniform low")
    me = ms[end]
    println(@sprintf("%-28s %-13s late mean ψ %.3f  max V0/V(sphere) %.2f | %s", label, kind,
                     mean(m.mean for m in late), maximum(s.V0 for s in run.snapshots) / V, fmtm(me)))
    flush(stdout)
end
amps = source === :legacy ? (2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0) :
                            (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
for grad in (1.0, 10.0), amp in amps
    run = experiment(X, tris, ψ0; T=60.0, grad=grad, amp=amp, opts=opts, params=params, every=25)
    report(@sprintf("sawtooth grad %4.1f amp %4.1f", grad, amp), run)
end
for restf in (1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
    run = experiment(X, tris, ψ0; T=60.0, grad=0.0, restf=restf, opts=opts, params=params, every=25)
    report(@sprintf("constant V0 = %.2f·V", restf), run)
end
