# Scan of the pumping (sawtooth rate × amplitude) from uniform ψ + small noise, free shape.
# usage: julia --project examples/head_formation/scan_pumping.jl <mesh> [source] [σ0] [restf]
#   mesh: ico1 | ico2 | ico3 | ico4 | Even81 | Even160
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)



meshname = ARGS[1]
source = length(ARGS) ≥ 2 ? Symbol(ARGS[2]) : :legacy
σ0 = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 20.0
restf = length(ARGS) ≥ 4 ? parse(Float64, ARGS[4]) : 1.5
X, tris = getmesh(meshname)
g = Geo(X, tris)
M = length(tris)
ψ0 = clamp.(0.05 .+ 0.01 .* rand(MersenneTwister(1), M), 0, 1)
opts = Options(newton=:chord, source=source)
params = Params(σ0=σ0)
T = 50.0
println("mesh $meshname: $(size(X,1)) nodes, $M faces, mean A0 $(round(mean(g.A0); sigdigits=3)); ",
        "source $source, σ0 $σ0, rest $(restf)·V, T $T")
configs = [(0.0, 0.5), (0.2, 0.5), (1.0, 0.5), (5.0, 0.5), (0.2, 2.0), (1.0, 2.0), (5.0, 2.0),
           (1.0, 4.0), (5.0, 4.0), (2.0, 8.0), (10.0, 8.0)]
for (grad, amp) in configs
    local run
    t = @elapsed try
        run = experiment(X, tris, ψ0; T=T, grad=grad, amp=amp, restf=restf, opts=opts,
                         params=params, every=25)
    catch err
        println(@sprintf("grad %5.1f amp %4.1f  FAILED: %s", grad, amp, sprint(showerror, err)[1:min(end, 200)]))
        continue
    end
    ms = [metrics(g, s.x, s.ψ) for s in run.snapshots]
    late = ms[end-19:end]                         # last 10 time units
    rng = maximum(m.hi - m.lo for m in late)
    Pm = maximum(m.P for m in late)
    me = ms[end]
    println(@sprintf("grad %5.1f amp %4.1f  (%5.1f s)  late: max range %.3f  max P %.2f  mean ψ %.3f  | end: %s",
                     grad, amp, t, rng, Pm, mean(m.mean for m in late), fmtm(me)))
    flush(stdout)
end
