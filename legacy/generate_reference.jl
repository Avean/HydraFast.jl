# Generate the reference data for the HydraFast comparison tests by running Hydra_General.
#
#   HYDRA_REPO=/path/to/Hydra_General julia --project=legacy legacy/generate_reference.jl IC_Even81
#   HYDRA_REPO=/path/to/Hydra_General julia --project=legacy legacy/generate_reference.jl   # all ICs
#
# With one IC argument the reference is loaded into this process and test/data/ref_<IC>.jld2 is
# written (plus test/data/ic_sample_Even81.jld2 for IC_Even81). With no or several arguments every
# IC is run in its own Julia process (the reference keeps its state in globals). See README.md for
# the file format.

using Dates

const DEFAULT_ICS = ["IC_Even81", "IC_Even160"]
const DATADIR = normpath(joinpath(@__DIR__, "..", "test", "data"))

if length(ARGS) != 1
    ics = isempty(ARGS) ? DEFAULT_ICS : ARGS
    for ic in ics
        cmd = `$(Base.julia_cmd()) --project=$(@__DIR__) $(@__FILE__) $ic`
        @info "running $cmd"
        run(cmd)
    end
    exit(0)
end

const IC = ARGS[1]
include(joinpath(@__DIR__, "harness.jl"))
legacy_load(IC)          # defines Sphere0, V0target, EnergyFunctional, RunSimulation, ... in Main

# ------------------------------------------------------------------------------------------------
# helpers (defined after the reference is loaded, called from top level)

ref_energy(X::Matrix, tris, ψ, V0) = EnergyFunctional(X, tris, ψ; V0=V0)

"""Reference ForwardDiff gradient of EnergyFunctional, [X; Y; Z] layout reshaped to N×3."""
function ref_gradient(X::Matrix, tris, ψ, V0)
    g = ForwardDiff.gradient(x -> EnergyFunctional(x, tris, ψ; V0=V0), Nodes2xvec(X))
    return Matrix{Float64}(reshape(g, size(X, 1), 3))
end

"""Signed volume det(x1,x2,x3)/6 per triangle (orientation as stored), for the sanity check."""
tri_dets(X, tris) = [det(hcat(X[t[1], :], X[t[2], :], X[t[3], :])) for t in tris]

const OUT = Dict{String,Any}()

# ------------------------------------------------------------------------------------------------
# reference mesh and constants
const N = size(Sphere0.Nodes, 1)
const TRIS = [Vector{Int}(t) for t in Sphere0.Triangles]
const X0 = Matrix{Float64}(Sphere0.Nodes)
OUT["ic"] = IC
OUT["X0"] = X0
OUT["tris"] = TRIS
OUT["V0numeric"] = Float64(V0numeric)
OUT["V0target"] = Float64(V0target)
OUT["psi_monopole"] = Vector{Float64}(psivalsMonopole)
@assert V0target == 1.5 * V0numeric
@printf("%s: %d nodes, %d triangles, V0numeric = %.15g, V0target = %.15g\n",
        IC, N, length(TRIS), V0numeric, V0target)

# ------------------------------------------------------------------------------------------------
# energy / gradient evaluation cases
const D0 = tri_dets(X0, TRIS)
let rng = Xoshiro(20231)
    # case 1: mild perturbation, ψ = monopole
    X1 = X0 .* 1.1 .+ 0.01 .* randn(rng, size(X0))
    ψ1 = Vector{Float64}(psivalsMonopole)
    # case 2: stronger anisotropic perturbation, ψ random in [0, 1]
    rng2 = Xoshiro(20232)
    X2 = X0 * Diagonal([1.25, 0.95, 1.1]) .+ 0.04 .* randn(rng2, size(X0))
    ψ2 = rand(rng2, length(TRIS))
    for (i, (X, ψ)) in enumerate(((X1, ψ1), (X2, ψ2)))
        # the comparison with HydraFast's signed volume needs every triangle to keep its
        # orientation relative to the reference sphere
        all(sign.(tri_dets(X, TRIS)) .== sign.(D0)) || error("eval case $i flips a triangle")
        E = ref_energy(X, TRIS, ψ, V0target)
        OUT["eval_X_$i"] = X
        OUT["eval_psi_$i"] = ψ
        OUT["eval_V0_$i"] = Float64(V0target)
        OUT["eval_E_$i"] = Float64(E)
        OUT["eval_grad_$i"] = ref_gradient(X, TRIS, ψ, V0target)
        OUT["eval_W_$i"] = Vector{Float64}(StretchingEnergies(Sphere0, X))
        OUT["eval_V_$i"] = Float64(SphereVolume(X, TRIS))
        @printf("eval %d: E = %.15g, V = %.15g, max|grad| = %.6g, sum W = %.15g\n", i, E,
                OUT["eval_V_$i"], maximum(abs, OUT["eval_grad_$i"]), sum(OUT["eval_W_$i"]))
    end
end
const NEVAL = 2

# ------------------------------------------------------------------------------------------------
# trajectories
const DT = 0.02
const TSTEPS = 3

# warm-up (compilation) so that the recorded times per step are run times
println("--- warm-up (1 step, discarded) ---")
RunSimulation(SphereMonopole, 1, DT)
empty!(LEGACY_OPTIM_LOG)

function store_run!(prefix, sim, log)
    OUT["$(prefix)_X"] = [Matrix{Float64}(s.Nodes) for s in sim.Spherevec]
    OUT["$(prefix)_psi"] = [Vector{Float64}(s.Psivals) for s in sim.Spherevec]
    OUT["$(prefix)_V0vec"] = Vector{Float64}(sim.V0vec)
    OUT["$(prefix)_tvec"] = Vector{Float64}(sim.tvec)
    OUT["$(prefix)_dt"] = DT
    OUT["$(prefix)_T"] = TSTEPS
    OUT["$(prefix)_runtime"] = Float64(sim.RunTime)
    OUT["$(prefix)_iters"] = Int[l["iterations"] for l in log]
    OUT["$(prefix)_time"] = Float64[l["time_run"] for l in log]
    OUT["$(prefix)_fcalls"] = Int[l["f_calls"] for l in log]
    OUT["$(prefix)_gcalls"] = Int[l["g_calls"] for l in log]
    OUT["$(prefix)_gresidual"] = Float64[l["g_residual"] for l in log]
    OUT["$(prefix)_gconverged"] = Bool[l["g_converged"] for l in log]
    OUT["$(prefix)_xconverged"] = Bool[l["x_converged"] for l in log]
    OUT["$(prefix)_fconverged"] = Bool[l["f_converged"] for l in log]
    length(log) == TSTEPS || error("$prefix: expected $TSTEPS Optim runs, got $(length(log))")
    for (t, l) in enumerate(log)
        @printf("%s step %d: V0 = %.6f, %d iterations, %.2f s, g_residual = %.2e, stopped by:%s%s%s\n",
                prefix, t, sim.V0vec[t], l["iterations"], l["time_run"], l["g_residual"],
                l["g_converged"] ? " g" : "", l["x_converged"] ? " x" : "", l["f_converged"] ? " f" : "")
    end
    Xe = sim.Spherevec[end].Nodes
    @printf("%s final: V = %.15g, max psi = %.15g, max radius = %.6f\n", prefix,
            SphereVolume(Xe, TRIS), maximum(sim.Spherevec[end].Psivals), maximum(norm.(eachrow(Xe))))
end

println("--- RunSimulation(SphereMonopole, $TSTEPS, $DT) ---")
let sim = RunSimulation(SphereMonopole, TSTEPS, DT)
    store_run!("traj", sim, copy(LEGACY_OPTIM_LOG))
end
empty!(LEGACY_OPTIM_LOG)

const V0GRAD = 20.0
println("--- RunSimulation(SphereMonopole, $TSTEPS, $DT; V0grad=$V0GRAD) ---")
const HAVE_SAW = try
    sim = RunSimulation(SphereMonopole, TSTEPS, DT; V0grad=V0GRAD)
    r = V0target
    expected = [r, r + DT * V0GRAD, r + 2DT * V0GRAD, r]
    isapprox(sim.V0vec, expected; rtol=1e-14) || error("unexpected saw V0vec $(sim.V0vec), expected $expected")
    store_run!("saw", sim, copy(LEGACY_OPTIM_LOG))
    OUT["saw_V0grad"] = V0GRAD
    true
catch err
    @warn "sawtooth run failed; not stored" err
    false
end
empty!(LEGACY_OPTIM_LOG)

# ------------------------------------------------------------------------------------------------
# metadata
OUT["neval"] = NEVAL
OUT["julia_version"] = string(VERSION)
OUT["optim_version"] = string(pkgversion(Optim))
OUT["forwarddiff_version"] = string(pkgversion(ForwardDiff))
OUT["linesearches_version"] = string(pkgversion(LineSearches))
OUT["hydra_commit"] = hydra_commit()
OUT["generated"] = string(now())
OUT["cpu"] = Sys.cpu_info()[1].model
OUT["patches"] = legacy_patch_list()

# ------------------------------------------------------------------------------------------------
# write
mkpath(DATADIR)
const REFFILE = joinpath(DATADIR, "ref_$(IC).jld2")
jldopen(REFFILE, "w") do f
    for k in sort!(collect(keys(OUT)))
        f[k] = OUT[k]
    end
end
println("wrote $REFFILE")

if IC == "IC_Even81"
    const SAMPLEFILE = joinpath(DATADIR, "ic_sample_Even81.jld2")
    jldopen(SAMPLEFILE, "w") do f
        f["s"] = Sphere0          # the reference's own Main.Spheroid object
    end
    println("wrote $SAMPLEFILE")
end

# ------------------------------------------------------------------------------------------------
# self-check: load the file back and recompute with the reference code
println("--- self-check ---")
const D = JLD2.load(REFFILE)
@assert D["X0"] == Sphere0.Nodes && D["tris"] == Sphere0.Triangles
@assert D["psi_monopole"] == psivalsMonopole && D["V0target"] == V0target
for i in 1:D["neval"]
    X, ψ, V0 = D["eval_X_$i"], D["eval_psi_$i"], D["eval_V0_$i"]
    E = ref_energy(X, D["tris"], ψ, V0)
    E == D["eval_E_$i"] || error("eval $i: E not reproducible ($E vs $(D["eval_E_$i"]))")
    ref_gradient(X, D["tris"], ψ, V0) == D["eval_grad_$i"] || error("eval $i: gradient not reproducible")
    StretchingEnergies(Sphere0, X) == D["eval_W_$i"] || error("eval $i: W not reproducible")
    SphereVolume(X, D["tris"]) == D["eval_V_$i"] || error("eval $i: V not reproducible")
    # the stored gradient is the derivative of the stored energy (central differences)
    h = 1e-5; k = (i * 7) % N + 1
    Xp = copy(X); Xp[k, 2] += h; Xm = copy(X); Xm[k, 2] -= h
    fd = (ref_energy(Xp, D["tris"], ψ, V0) - ref_energy(Xm, D["tris"], ψ, V0)) / 2h
    isapprox(fd, D["eval_grad_$i"][k, 2]; rtol=1e-5, atol=1e-6) ||
        error("eval $i: gradient $(D["eval_grad_$i"][k, 2]) vs finite difference $fd")
end
println("eval cases: E, gradient, W, V reproduced bitwise")

for prefix in (HAVE_SAW ? ("traj", "saw") : ("traj",))
    Xs, ψs, V0s, dt = D["$(prefix)_X"], D["$(prefix)_psi"], D["$(prefix)_V0vec"], D["$(prefix)_dt"]
    @assert length(Xs) == length(ψs) == D["$(prefix)_T"] + 1
    @assert Xs[1] == Sphere0.Nodes && ψs[1] == psivalsMonopole
    for t in 1:D["$(prefix)_T"]
        # chemistry update of RunSimulation, recomputed with the reference GradientPsi
        ψnext = min.(max.(ψs[t] + dt * GradientPsi(ψs[t], Xs[t], Sphere0), 0.0), 1.0)
        ψnext == ψs[t+1] || error("$prefix step $t: psi update not reproducible")
        # X[t+1] is Optim's minimiser of E(.; psi[t+1], V0vec[t]): the reference gradient there
        # must equal the residual Optim reported (Optim may stop on x/f stagnation above 1e-8)
        g = ref_gradient(Xs[t+1], D["tris"], ψs[t+1], V0s[t])
        gmax = maximum(abs, g)
        gres = D["$(prefix)_gresidual"][t]
        @printf("%s step %d: |grad E|_inf at stored state = %.3e (Optim g_residual %.3e)\n",
                prefix, t, gmax, gres)
        isapprox(gmax, gres; rtol=1e-8) || error("$prefix step $t: gradient at stored state ≠ Optim residual")
    end
end

# the stored file must load without any reference type (plain Julia/Base types only)
const PLAIN = Union{Matrix{Float64},Vector{Float64},Vector{Vector{Int}},Vector{Matrix{Float64}},
                    Vector{Vector{Float64}},Vector{Int},Vector{Bool},Vector{String},Int,Float64,
                    Bool,String,Dict{String,Any}}
const CHECKCMD = """
using JLD2
d = JLD2.load(ARGS[1])
bad = [k => typeof(v) for (k, v) in d if !(v isa $PLAIN)]
isempty(bad) || error("non-plain types: \$bad")
println("fresh process: ", length(d), " keys, all plain types")
"""
run(`$(Base.julia_cmd()) --project=$(@__DIR__) -e $CHECKCMD $REFFILE`)
println("self-check passed for $IC")
