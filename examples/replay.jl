# Replay a saved run with the time slider; optionally export an MP4 and exit.
#
#   julia --project=examples examples/replay.jl [run.jld2] [--mp4 out.mp4]
#
# Without a run file, a short demo run (642 nodes, 100 steps) is computed and saved to
# out/demo_run.jld2 first. Runs are written by `save_run(path, run)` or by the "Save run" button
# of the live viewer.
using HydraFast, GLMakie

const HFX = Base.get_extension(HydraFast, :HydraFastGLMakieExt)
outdir = joinpath(@__DIR__, "..", "out")

args = copy(ARGS)
mp4 = nothing
k = findfirst(==("--mp4"), args)
if k !== nothing
    mp4 = args[k+1]
    deleteat!(args, k:k+1)
end

path = isempty(args) ? "" : args[1]
if isempty(path)
    X, tris = icosphere(3)
    ψ0 = initial_psi(:monopole, X, tris)
    println("computing a demo run (642 nodes, 100 steps) …")
    run = run_simulation(X, tris, ψ0, 100, 0.02; save_every=2)
    mkpath(outdir)
    path = save_run(joinpath(outdir, "demo_run.jld2"), run)
    println("saved ", path)
end

v = replay(path; outdir=outdir)
if mp4 === nothing
    wait(v)
else
    p = HFX.export_mp4(v, mp4; fps=30)
    println("wrote ", p)
    close(v)
end
