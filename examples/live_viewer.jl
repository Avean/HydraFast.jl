# Live viewer: simulation on the default thread pool, display on the main thread.
#
#   julia --project=examples -t 7,1 examples/live_viewer.jl [mesh=4] [psi=monopole] [Δt=0.02]
#
# (first time: julia --project=examples -e 'using Pkg; Pkg.instantiate()')
# `-t 7,1` = 7 default threads (solver + threaded assembly) and 1 interactive thread; on
# Julia ≥ 1.11 the main thread (GUI) is the interactive one. The window stays open until closed.
#
# mesh: an icosphere level (3 → 642 nodes, 5 → 10 242) or a file (.off mesh, Hydra_General
#       initial condition .jld2, saved HydraFast run .jld2)
# psi:  a built-in name (monopole, dimple, smooth, step, cosine, random, uniform), a formula in
#       quotes ("θ < π/3 ? 1 : 0"), or file (ψ stored in the mesh file)
# Everything can also be changed in the window: setup panel on the left, "Start new run".
using HydraFast, GLMakie

arg1 = get(ARGS, 1, "4")
mesh = tryparse(Int, arg1) === nothing ? arg1 : "icosphere $arg1"
psi = get(ARGS, 2, "monopole")
Δt = parse(Float64, get(ARGS, 3, "0.02"))

# Chord Newton keeps one factorisation for many steps: ≈ 3× faster per step and no allocation per
# step (full Newton allocates ≈ 25 MB of CHOLMOD workspace per step at 10 242 nodes, and the GC
# pauses make the view stutter). One BLAS thread: CHOLMOD gains nothing from more at these sizes
# and slows down when the cores are busy.
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
setup = SimSetup(mesh=mesh, psi=psi, dt=Δt, opts=Options(threads=0, newton=:chord))
println("threads: ", Threads.nthreads(:default), " default + ", Threads.nthreads(:interactive),
        " interactive (main thread in :", Threads.threadpool(), ")")

outdir = joinpath(@__DIR__, "..", "out")
v = viewer(setup; record_every=10, outdir=outdir,
           presets_file=joinpath(@__DIR__, "initial_conditions.txt"))
wait(v)    # returns when the window is closed (stops the solver)
