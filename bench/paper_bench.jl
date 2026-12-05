# Benchmarks of the paper model (Options(model = :paper), osmotic volume): time per step of the
# paper's splitting scheme with fixed Δt (full and chord Newton), and fixed vs adaptive Δt on
# one time interval with the error against a fine fixed-Δt reference.
#
# Usage
#   julia --project=bench -t 8 bench/paper_bench.jl [--sizes 642,2562,10242] [--steps 20]
#        [--T 4.0] [--adaptive-size 2562] [--blas 1]
#
# Start: sphere stretched by λ = 1.1 at its osmotic volume, φ = steady value of the stretch plus
# 0.01·monopole, shape equilibrated (untimed).
using HydraFast
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "benchmarks.jl"))     # machine_info (main() runs only as a script)

function paper_args(args)
    o = Dict("sizes" => "642,2562,10242", "steps" => "20", "warmup" => "3", "T" => "4.0",
             "adaptive-size" => "2562", "blas" => "1")
    i = 1
    while i <= length(args)
        key = args[i][3:end]
        haskey(o, key) || error("unknown option $(args[i])")
        o[key] = args[i+1]
        i += 2
    end
    return (sizes=parse.(Int, split(o["sizes"], ",")), steps=parse(Int, o["steps"]),
            warmup=parse(Int, o["warmup"]), T=parse(Float64, o["T"]),
            asize=parse(Int, o["adaptive-size"]), blas=parse(Int, o["blas"]))
end

function paper_start(nodes::Int, opts::Options; params=Params())
    level = round(Int, log(4, (nodes - 2) / 10))
    X, tris = icosphere(level)
    mesh = Mesh(X, tris)
    λ = 1.1
    φ = paper_uniform_phi(params, λ) .+ 0.01 .* initial_phi("monopole", X)
    st = SimState(mesh, λ .* X, φ; params=params, opts=opts,
                  V0=λ^3 * total_volume(SignedVolume(), mesh, mesh.X0))
    solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0)
    return st
end

function bench_paper_step(nodes; newton, steps, warmup, Δt=0.02)
    st = paper_start(nodes, Options(model=:paper, newton=newton, threads=0))
    sched = VolumeSchedule(st.V0)
    for _ in 1:warmup
        step!(st, Δt, sched)
    end
    GC.gc()
    stats = [step!(st, Δt, sched) for _ in 1:steps]
    # the φ step alone (factorised matrix, one load assembly and one substitution)
    tφ = minimum(@elapsed(paper_phi_step!(st, Δt)) for _ in 1:5)
    avg(f) = sum(f, stats) / length(stats)
    return (nodes=nodes, newton=newton, ms=1e3 * avg(s -> s.wall), asm=1e3 * avg(s -> s.t_assembly),
            fact=1e3 * avg(s -> s.t_factor), solve=1e3 * avg(s -> s.t_solve), phi=1e3 * tφ,
            its=avg(s -> s.newton_its), facts=avg(s -> s.factorizations))
end

function run_fixed(nodes, T, Δt; newton=:chord)
    st = paper_start(nodes, Options(model=:paper, newton=newton, threads=0))
    n = round(Int, T / Δt)
    wall = @elapsed simulate(st, n, Δt; save_every=n)
    return st, wall, n
end

function run_adaptive(nodes, T; newton=:chord, rtol=1e-3, atol=1e-4)
    st = paper_start(nodes, Options(model=:paper, newton=newton, threads=0, adaptive=true,
                                    rtol=rtol, atol=atol))
    local r
    wall = @elapsed (r = simulate(st, T; Δt0=0.01, saveat=[T]))
    return st, wall, st.step
end

function paper_main(args)
    a = paper_args(args)
    BLAS.set_num_threads(a.blas)
    println("# Paper model benchmarks")
    println(machine_info())
    println()
    println("## Time per step, fixed Δt = 0.02 (the paper's scheme)")
    println("| nodes | Newton | ms/step | assembly | factor | solve | φ step | its/step | fact/step |")
    println("|---|---|---|---|---|---|---|---|---|")
    paper_start(642, Options(model=:paper))                    # compile
    for n in a.sizes, nw in (:full, :chord)
        r = bench_paper_step(n; newton=nw, steps=a.steps, warmup=a.warmup)
        @printf("| %d | %s | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f | %.2f |\n", r.nodes, r.newton,
                r.ms, r.asm, r.fact, r.solve, r.phi, r.its, r.facts)
    end
    println()
    n = a.asize
    T = a.T
    println("## Fixed vs adaptive Δt, $n nodes, t ∈ [0, $T], chord Newton")
    run_fixed(642, 0.1, 0.02)                                 # compile both paths
    run_adaptive(642, 0.1)
    stref, wref, nref = run_fixed(n, T, 0.00125)
    φref = stref.ψ
    scale = maximum(abs, φref)
    println("reference: Δt = 0.00125 ($nref steps, $(round(wref; digits=2)) s)")
    println("| run | steps | wall (s) | error φ (max norm, relative) | error V (relative) |")
    println("|---|---|---|---|---|")
    for Δt in (0.04, 0.02, 0.01, 0.005)
        st, w, ns = run_fixed(n, T, Δt)
        @printf("| fixed Δt = %g | %d | %.2f | %.2e | %.2e |\n", Δt, ns, w,
                maximum(abs, st.ψ - φref) / scale, abs(st.V0 - stref.V0) / stref.V0)
    end
    for (rtol, atol) in ((1e-2, 1e-3), (1e-3, 1e-4), (1e-4, 1e-5))
        st, w, ns = run_adaptive(n, T; rtol=rtol, atol=atol)
        @printf("| adaptive rtol = %g, atol = %g | %d | %.2f | %.2e | %.2e |\n", rtol, atol, ns, w,
                maximum(abs, st.ψ - φref) / scale, abs(st.V0 - stref.V0) / stref.V0)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    paper_main(ARGS)
end
