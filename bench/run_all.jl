# Runs bench/benchmarks.jl once per Julia thread count (separate processes, default `-t 1` and
# `-t 8`) and writes the combined table to bench/results.md.
#
#   julia --project=bench bench/run_all.jl [--threads 1,8] [--blas 1,4] [--note "text"]
#                                          [--out path] [benchmarks.jl options, e.g. --sizes 160,642]
#
# `--blas` lists BLAS thread counts (one process per Julia thread count and BLAS thread count);
# default: Julia's default BLAS threads only.

using Pkg                                            # from the stdlib (not a bench dependency)

const BENCH = @__DIR__

let project = Base.active_project()
    # bench environment: HydraFast comes from `[sources]` (path = ".."); instantiate on first use
    project !== nothing && samefile(dirname(project), BENCH) && Pkg.instantiate()
end
using Dates
using Printf
include(joinpath(BENCH, "benchmarks.jl"))            # print_table (its main() is not run)

function run_all(args)
    threads = [1, 8]
    blas = [""]                                      # "" = Julia's default BLAS threads
    note = ""
    out = joinpath(BENCH, "results.md")
    rest = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--threads"
            threads = parse.(Int, split(args[i+1], ","))
        elseif a == "--blas"
            blas = String.(split(args[i+1], ","))
        elseif a == "--note"
            note = args[i+1]
        elseif a == "--out"
            out = args[i+1]
        else
            append!(rest, args[i:i+1])
        end
        i += 2
    end
    project = something(Base.active_project(), joinpath(BENCH, "Project.toml"))
    csv = tempname() * ".csv"
    for t in threads, b in blas
        bl = isempty(b) ? String[] : ["--blas", b]
        cmd = `$(Base.julia_cmd()) --project=$project -t $t $(joinpath(BENCH, "benchmarks.jl")) --csv $csv $bl $rest`
        println("running: ", cmd)
        run(cmd)
    end
    rows = read_csv(csv)
    sort!(rows; by=r -> (r.nodes, r.case, r.newton !== :full, r.threads, r.blas))
    cpu = Sys.cpu_info()
    open(out, "w") do io
        println(io, "# HydraFast benchmarks (M2)")
        println(io)
        println(io, "- Date: ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
        println(io, "- Machine: ", strip(cpu[1].model), ", ", length(cpu), " logical CPUs, ",
                Sys.KERNEL, " ", Sys.MACHINE)
        println(io, "- Julia ", VERSION, "; Julia threads (default pool): ", join(threads, ", "),
                "; BLAS threads: ", join(unique(r.blas for r in rows), ", "))
        quoted = [occursin(' ', a) ? "\"$a\"" : a for a in args]
        println(io, "- Command: `julia --project=bench bench/run_all.jl ", join(quoted, " "), "`")
        println(io, "- Legacy Euler loop, Monopole IC, Δt = 0.02. \"step 1\" is the inflation step from ",
                "the reference sphere; the other columns are averages over $(rows[1].steps) steps ",
                "after it and a warm-up, in ms per step. \"threads (tasks)\": Julia default-pool ",
                "threads and the assembly tasks used (`Options(threads=0)`, at most ntris/256). ",
                "nnz(L): nonzeros of the Cholesky factor with the ordering chosen by ",
                "`EquilibriumSolver` (`ordering=:auto`: METIS or AMD, the smaller factor). ",
                "\"assembly\" includes the energy/volume passes of the line search; \"solves\" are ",
                "CHOLMOD triangular solves; \"other\" is the rest of the step. With `newton = :chord` ",
                "the factorisation made in step 1 is reused by the later steps.")
        isempty(note) || println(io, "- Note: ", note)
        println(io)
        print_table(io, rows)
        println(io)
        println(io, "Targets (TASK.md M2, i7-9700K): ≤ 5 ms/step at 160 nodes, ≤ 0.1 s/step at 10 242 nodes.")
    end
    rm(csv; force=true)
    println("wrote ", out)
    print(read(out, String))
end

function read_csv(path)
    lines = readlines(path)
    header = Symbol.(split(lines[1], ","))
    ints = (:nodes, :nnzS, :nnzL, :threads, :tasks, :blas, :first_its, :first_facts, :steps)
    rows = []
    for l in lines[2:end]
        l == lines[1] && continue                 # header repeated by a second process
        vals = split(l, ",")
        nt = NamedTuple{Tuple(header)}(Tuple(
            h === :case ? String(v) : h === :newton ? Symbol(v) :
            h in ints ? parse(Int, v) : parse(Float64, v) for (h, v) in zip(header, vals)))
        push!(rows, nt)
    end
    return rows
end

run_all(ARGS)
