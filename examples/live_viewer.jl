# Live viewer: simulation on the default thread pool, display on the main thread.
#
#   julia --project=examples -t 7,1 examples/live_viewer.jl [level=4] [ic=monopole] [Δt=0.02]
#
# (first time: julia --project=examples -e 'using Pkg; Pkg.instantiate()')
# `-t 7,1` = 7 default threads (solver + threaded assembly) and 1 interactive thread; on
# Julia ≥ 1.11 the main thread (GUI) is the interactive one. The window stays open until closed.
using HydraFast, GLMakie

level = parse(Int, get(ARGS, 1, "4"))           # icosphere level: 3 → 642 nodes, 5 → 10 242
ic = Symbol(get(ARGS, 2, "monopole"))           # :monopole, :dimple, :smooth, :step, :cosine, …
Δt = parse(Float64, get(ARGS, 3, "0.02"))

X, tris = icosphere(level)
mesh = HydraFast.Mesh(X, tris)                  # `Mesh` alone is ambiguous with Makie.Mesh
ψ0 = initial_psi(ic, X, tris)
# Chord Newton keeps one factorisation for many steps: ≈ 3× faster per step and no allocation per
# step (full Newton allocates ≈ 25 MB of CHOLMOD workspace per step at 10 242 nodes, and the GC
# pauses make the view stutter). One BLAS thread: CHOLMOD gains nothing from more at these sizes
# and slows down when the cores are busy.
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)
st = SimState(mesh, X, ψ0; opts=Options(threads=0, newton=:chord))   # threaded assembly
println("$(mesh.N) nodes, $(length(mesh.tris)) faces; threads: ", Threads.nthreads(:default),
        " default + ", Threads.nthreads(:interactive), " interactive (main thread in :",
        Threads.threadpool(), ")")

v = viewer(st, Δt; schedule=VolumeSchedule(st.V0), record_every=10,
           outdir=joinpath(@__DIR__, "..", "out"))
wait(v)    # returns when the window is closed (stops the solver)
