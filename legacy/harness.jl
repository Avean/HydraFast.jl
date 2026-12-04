# Harness that runs the reference code Hydra_General UNCHANGED (minus plotting) in `Main`.
#
#   include("legacy/harness.jl")      # defines legacy_load, the patch list, the Optim log
#   legacy_load("IC_Even81")          # evaluates the patched reference sources into Main
#   EnergyFunctional(...), RunSimulation(SphereMonopole, 3, 0.02), ...
#
# The reference repo is located through ENV["HYDRA_REPO"] and is never written to. Its source
# files are read as strings, patched in memory (see `LEGACY_PATCHES` below for the complete list
# and the reasons) and evaluated with `include_string`. The reference keeps its state in globals
# (`Sphere0`, `noNodes`, `V0target`, ...), so it can be loaded only once per Julia process:
# use one process per initial condition.

using LinearAlgebra, Statistics, Random, Printf
using Optim, LineSearches, ForwardDiff, JLD2
using ADTypes: AutoForwardDiff

const HYDRA_REPO = let r = get(ENV, "HYDRA_REPO", "")
    isempty(r) && error("set ENV[\"HYDRA_REPO\"] to the path of the Hydra_General repository")
    isdir(joinpath(r, "src")) || error("HYDRA_REPO = $r does not contain src/")
    abspath(r)
end
const HYDRA_SRC = joinpath(HYDRA_REPO, "src")

"""Git revision of the reference repo (with `-dirty` if its working tree has changes)."""
function hydra_commit(repo::AbstractString=HYDRA_REPO)
    rev = try
        String(readchomp(`git -C $repo rev-parse HEAD`))
    catch
        return "unknown"
    end
    dirty = try
        !isempty(readchomp(`git -C $repo status --porcelain --untracked-files=no`))
    catch
        false
    end
    return dirty ? rev * "-dirty" : rev
end

# ---------------------------------------------------------------------------------------------
# Instrumentation: every converged Optim run inside the reference `UpdateShape` is recorded here
# (iterations, time, calls, final gradient residual and which criterion stopped it). This does not
# change any result; it only replaces parsing the "Optimisation took ..." line.
const LEGACY_OPTIM_LOG = Dict{String,Any}[]

function legacy_record_optim(res)
    push!(LEGACY_OPTIM_LOG, Dict{String,Any}(
        "iterations" => Optim.iterations(res),
        "time_run" => Float64(Optim.time_run(res)),
        "f_calls" => Optim.f_calls(res),
        "g_calls" => Optim.g_calls(res),
        "g_residual" => Float64(Optim.g_residual(res)),
        "g_converged" => Optim.g_converged(res),
        "x_converged" => Optim.x_converged(res),
        "f_converged" => Optim.f_converged(res),
    ))
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Patches. Each entry: (file, pattern, replacement, expected number of matches, reason).
# `pattern` is a literal string or a Regex. A patch that does not match exactly the expected
# number of times is an error, so a changed reference is noticed instead of silently mis-run.
# The autodiff patch is applied only with Optim >= 2 (Optim 1.x, as pinned by the reference's
# Manifest, accepts `autodiff=:forward` unchanged).
const LEGACY_OPTIM2 = pkgversion(Optim) >= v"2"
const LEGACY_PATCHES = filter(p -> LEGACY_OPTIM2 || p[2] != "autodiff=:forward", [
    # --- hydra_3d_main.jl -------------------------------------------------------------------
    ("hydra_3d_main.jl",
     r"^using (GLMakie|PolygonInbounds|BenchmarkTools|DifferentialEquations|GeometryBasics|FileIO|Loess)[ \t]*\r?\n"m,
     "", 7,
     "drop plotting/ODE/unused packages (GLMakie, DifferentialEquations, ...); not needed for the energy and RunSimulation"),
    ("hydra_3d_main.jl",
     r"return load\(\"data.*?\.jld2\"\)\[\"s\"\]",
     "return JLD2.load(joinpath(HYDRA_REPO, \"data\", Name*\".jld2\"))[\"s\"]", 1,
     "LoadData: FileIO.load with a cwd-relative Windows path -> JLD2.load with an absolute path into HYDRA_REPO/data"),
    ("hydra_3d_main.jl",
     "Sphere0 = LoadData(\"IC_Even81\")",
     "Sphere0 = LoadData(LEGACY_IC)", 1,
     "choose the initial condition (the reference hard-codes IC_Even81)"),
    ("hydra_3d_main.jl",
     "include(\"hydra_3d_auxillary.jl\")",
     "include(joinpath(HYDRA_SRC, \"hydra_3d_auxillary.jl\"))", 1,
     "include with an absolute path (include_string has no source directory)"),
    ("hydra_3d_main.jl",
     r"^include\(\"hydra_3d_plotting\.jl\"\).*$"m,
     "", 1,
     "plotting is not loaded (needs GLMakie)"),
    ("hydra_3d_main.jl",
     "include(\"hydra_3d_stretch_energy.jl\")",
     "include(joinpath(HYDRA_SRC, \"hydra_3d_stretch_energy.jl\"))", 1,
     "include with an absolute path"),
    ("hydra_3d_main.jl",
     "include(\"hydra_3d_energy.jl\")",
     "include(joinpath(HYDRA_SRC, \"hydra_3d_energy.jl\"))", 1,
     "include with an absolute path"),
    ("hydra_3d_main.jl",
     "include(\"hydra_3d_updatescheme.jl\")",
     "include_string(Main, LEGACY_UPDATESCHEME_SRC, joinpath(HYDRA_SRC, \"hydra_3d_updatescheme.jl\"))", 1,
     "load the patched update scheme (below) instead of the file"),
    # --- hydra_3d_updatescheme.jl -----------------------------------------------------------
    ("hydra_3d_updatescheme.jl",
     "autodiff=:forward",
     "autodiff=AutoForwardDiff()", 1,
     "Optim >= 2.0 takes an ADTypes backend instead of the Symbol :forward (same ForwardDiff gradient)"),
    ("hydra_3d_updatescheme.jl",
     "Loud && display(Show(Sphere))",
     "", 1,
     "Show is defined in the plotting file (not loaded); only reached with Loud=true, RunSimulation uses Loud=false"),
    ("hydra_3d_updatescheme.jl",
     "!Optim.converged(optimresult) && throw(\"Optimisation failed to converge\")",
     "!Optim.converged(optimresult) && throw(\"Optimisation failed to converge\"); legacy_record_optim(optimresult)", 1,
     "instrumentation only: record iterations/time of every converged minimisation"),
])

function _count_matches(src::AbstractString, pat::AbstractString)
    n = 0; i = firstindex(src)
    while (r = findnext(pat, src, i)) !== nothing
        n += 1; i = nextind(src, last(r))
    end
    return n
end
_count_matches(src::AbstractString, pat::Regex) = count(_ -> true, eachmatch(pat, src))

"""Read `file` from the reference `src/` and apply its patches from `LEGACY_PATCHES`."""
function legacy_source(file::AbstractString)
    src = read(joinpath(HYDRA_SRC, file), String)
    for (f, pat, rep, n, why) in LEGACY_PATCHES
        f == file || continue
        k = _count_matches(src, pat)
        k == n || error("legacy patch for $file ($why): expected $n match(es) of $(repr(pat)), found $k; " *
                        "has the reference changed?")
        src = replace(src, pat => rep)
    end
    return src
end

"""Human-readable list of the applied patches (stored with the reference data)."""
legacy_patch_list() = ["$(f): $(why)" for (f, _, _, _, why) in LEGACY_PATCHES]

"""
    legacy_load(ic = "IC_Even81")

Evaluate the patched `hydra_3d_main.jl` (and through it auxillary, stretch_energy, energy and the
patched updatescheme) in `Main`, with `Sphere0 = LoadData(ic)`. Afterwards everything the
reference defines at top level is available in `Main` (`Sphere0`, `V0target`, `EnergyFunctional`,
`StretchingEnergies`, `SphereVolume`, `RunSimulation`, `SphereMonopole`, ...).
Call it from top level (not from inside a function that then uses the new definitions).
"""
function legacy_load(ic::AbstractString="IC_Even81")
    isdefined(Main, :Sphere0) && error("the reference is already loaded in this process (one IC per process)")
    isfile(joinpath(HYDRA_REPO, "data", ic * ".jld2")) || error("no initial condition $ic.jld2 in $HYDRA_REPO/data")
    Core.eval(Main, :(const LEGACY_IC = $(String(ic))))
    Core.eval(Main, :(const LEGACY_UPDATESCHEME_SRC = $(legacy_source("hydra_3d_updatescheme.jl"))))
    main_src = legacy_source("hydra_3d_main.jl")
    Random.seed!(0)   # the reference draws psivalsRandom with the global RNG at load time
    include_string(Main, main_src, joinpath(HYDRA_SRC, "hydra_3d_main.jl"))
    return nothing
end
