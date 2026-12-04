# Benchmarks (TASK.md M2): time per step of the legacy Euler loop (Monopole IC, Δt = 0.02),
# measured after the first (inflation) step and a warm-up, split into assembly / factorisation /
# triangular solves / other (rhs, ψ update, bookkeeping), with Newton iterations and
# factorisations per step.
#
# Usage
#   julia --project=bench -t 8 bench/benchmarks.jl [options]   # one Julia thread count
#   julia --project=bench bench/run_all.jl                     # -t 1 and -t 8, writes results.md
# (`--project=.` works as well: the script needs only HydraFast's own dependencies.)
#
# Options
#   --sizes 160,642,2562,10242,40962   cases: 160 = reference IC `IC_Even160`
#                                      (test/data/ref_IC_Even160.jld2), others = icospheres
#   --newton full,chord                equilibrium solver variants
#   --steps 10  --warmup 2             timed steps / untimed steps after the first step
#   --blas n                           BLAS threads (default: Julia's default, unchanged)
#   --csv path                         append the rows to a CSV file (used by run_all.jl)
#
# The assembly uses all default-pool threads (`Options(threads=0)`).

using HydraFast
using LinearAlgebra
using SparseArrays
using Printf
using JLD2

const DATADIR = joinpath(@__DIR__, "..", "test", "data")

function parse_args(args)
    o = Dict{String,String}("sizes" => "160,642,2562,10242,40962", "newton" => "full,chord",
                            "steps" => "10", "warmup" => "2", "blas" => "", "csv" => "")
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("unexpected argument $a")
        key = a[3:end]
        haskey(o, key) || error("unknown option $a")
        o[key] = args[i+1]
        i += 2
    end
    return (sizes=parse.(Int, split(o["sizes"], ",")),
            newton=Symbol.(split(o["newton"], ",")),
            steps=parse(Int, o["steps"]), warmup=parse(Int, o["warmup"]),
            blas=isempty(o["blas"]) ? 0 : parse(Int, o["blas"]), csv=o["csv"])
end

function load_case(nodes::Int)
    if nodes == 160
        ref = JLD2.load(joinpath(DATADIR, "ref_IC_Even160.jld2"))
        return "IC_Even160", ref["X0"], ref["tris"], ref["psi_monopole"]
    end
    level = round(Int, log(4, (nodes - 2) / 10))
    10 * 4^level + 2 == nodes || error("no icosphere with $nodes nodes (use 10·4^l + 2)")
    X, tris = icosphere(level)
    return "icosphere($level)", X, tris, initial_psi(:monopole, X, tris)
end

function bench_case(name, X, tris, ψ0; newton::Symbol, steps::Int, warmup::Int, Δt=0.02)
    mesh = Mesh(X, tris)
    st = SimState(mesh, X, ψ0; opts=Options(newton=newton, threads=0))
    sched = VolumeSchedule(st.V0)
    GC.gc()
    first = step!(st, Δt, sched)                  # inflation from the reference sphere
    for _ in 1:warmup
        step!(st, Δt, sched)
    end
    GC.gc()
    stats = [step!(st, Δt, sched) for _ in 1:steps]
    avg(f) = sum(f, stats) / length(stats)
    ms = 1e3 * avg(s -> s.wall)
    asm = 1e3 * avg(s -> s.t_assembly)
    fact = 1e3 * avg(s -> s.t_factor)
    solve = 1e3 * avg(s -> s.t_solve)
    return (case=name, nodes=nnodes(mesh), nnzS=nnz(st.solver.asm.S), nnzL=nnz(st.solver.F),
            threads=Threads.nthreads(:default), tasks=HydraFast.nparts(st.solver.asm),
            blas=BLAS.get_num_threads(), newton=newton,
            first_ms=1e3 * first.wall, first_its=first.newton_its, first_facts=first.factorizations,
            ms=ms, asm=asm, fact=fact, solve=solve, other=ms - asm - fact - solve,
            its=avg(s -> s.newton_its), facts=avg(s -> s.factorizations), steps=steps)
end

const COLUMNS = (:case, :nodes, :nnzS, :nnzL, :threads, :tasks, :blas, :newton, :first_ms,
                 :first_its, :first_facts, :ms, :asm, :fact, :solve, :other, :its, :facts, :steps)

function write_csv(path, rows)
    isempty(path) && return
    new = !isfile(path)
    open(path, "a") do io
        new && println(io, join(COLUMNS, ","))
        for r in rows
            println(io, join((getfield(r, c) for c in COLUMNS), ","))
        end
    end
end

function machine_info()
    cpu = Sys.cpu_info()
    return @sprintf("%s, %d logical CPUs, %s; Julia %s; threads: %d default + %d interactive; BLAS: %s, %d threads",
                    strip(cpu[1].model), length(cpu), Sys.KERNEL, VERSION, Threads.nthreads(:default),
                    Threads.nthreads(:interactive),
                    join(unique(basename(l.libname) for l in BLAS.get_config().loaded_libs), "+"),
                    BLAS.get_num_threads())
end

"""
    print_table(io, rows)

Markdown table of benchmark rows (times in ms per step, averages over the timed steps).
"""
function print_table(io::IO, rows)
    println(io, "| case | nodes | nnz(S) | nnz(L) | threads (tasks) | BLAS | newton | step 1: ms (its/fact) | ms/step | assembly | factor | solves | other | its/step | fact/step |")
    println(io, "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows
        @printf(io, "| %s | %d | %d | %d | %d (%d) | %d | %s | %.1f (%d/%d) | %.2f | %.2f | %.2f | %.2f | %.2f | %.1f | %.2f |\n",
                r.case, r.nodes, r.nnzS, r.nnzL, r.threads, r.tasks, r.blas, r.newton,
                r.first_ms, r.first_its, r.first_facts, r.ms, r.asm, r.fact, r.solve, r.other,
                r.its, r.facts)
    end
end

function main(args)
    o = parse_args(args)
    o.blas > 0 && BLAS.set_num_threads(o.blas)
    println(machine_info())
    # compile everything once (both solver variants) on a small mesh
    X, tris = icosphere(1)
    for nw in o.newton
        bench_case("warm-up", X, tris, initial_psi(:monopole, X, tris); newton=nw, steps=2, warmup=1)
    end
    rows = []
    for n in o.sizes
        name, X, tris, ψ0 = load_case(n)
        for nw in o.newton
            r = bench_case(name, X, tris, ψ0; newton=nw, steps=o.steps, warmup=o.warmup)
            push!(rows, r)
            @printf("%-18s %6d nodes  %-5s  %8.2f ms/step  (asm %.2f, fact %.2f, solve %.2f, other %.2f; %.1f its, %.2f fact per step)\n",
                    r.case, r.nodes, r.newton, r.ms, r.asm, r.fact, r.solve, r.other, r.its, r.facts)
            flush(stdout)
        end
    end
    println()
    print_table(stdout, rows)
    write_csv(o.csv, rows)
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
