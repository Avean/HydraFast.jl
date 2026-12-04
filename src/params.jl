# Model constants and run-time switches.

"""
    Params(; η=100, κ0=5, κ1=50, σ0=20, α=1, β=5, ξ=1)

Nondimensional model constants of `Hydra_General` (`hydra_3d_main.jl`).
`ξ` (node friction) is defined in the reference but unused; it is kept for parity.
"""
Base.@kwdef struct Params
    η::Float64 = 100.0   # volume penalty
    κ0::Float64 = 5.0    # baseline stiffness
    κ1::Float64 = 50.0   # ψ-dependent stiffness amplitude
    σ0::Float64 = 20.0   # morphogen secretion rate
    α::Float64 = 1.0     # morphogen decay rate
    β::Float64 = 5.0     # stiffness decay exponent
    ξ::Float64 = 1.0     # unused (reference parity)
end

"""
    kappa(p::Params, ψ)

Stiffness `κ(ψ) = κ1·exp(−βψ) + κ0`.
"""
@inline kappa(p::Params, ψ) = p.κ1 * exp(-p.β * ψ) + p.κ0

"""
    dkappa(p::Params, ψ)

Derivative `κ'(ψ) = −β·κ1·exp(−βψ)` (always negative).
"""
@inline dkappa(p::Params, ψ) = -p.β * p.κ1 * exp(-p.β * ψ)

const _INTEGRATORS = (:euler, :heun, :trbdf2)
const _VOLUMES = (:penalty, :constraint)
const _VOLUME_FORMULAS = (:signed, :legacy_abs)
const _SHAPES = (:free, :sphere)
const _SOURCES = (:legacy, :density)
const _NEWTONS = (:full, :chord)
const _ELEMENTS = (:ad, :analytic)

"""
    Options(; kwargs...)

All run-time switches. Defaults reproduce the reference (`Hydra_General.RunSimulation`).

Time integration
- `integrator = :euler` — `:euler` (legacy explicit Euler, exactly as the reference),
  `:heun` (RK2), `:trbdf2` (TR-BDF2, γ = 2 − √2).
- `adaptive = false` — adaptive Δt (TR-BDF2 only), embedded error estimate.
- `rtol = 1e-3`, `atol = 1e-4` — error tolerances for adaptive Δt (max-norm on ψ).
- `dtmax = 0.5`, `dtmin = 1e-6` — Δt bounds for adaptive Δt.
- `clamp = true` — clamp ψ to [0, 1] after each update/stage (reference behaviour).

Model choices (M6; defaults = legacy)
- `source = :legacy` — ψ source `σ0·W_k`; `:density` uses the energy density `σ0·W_k/A0_k`.
- `volume = :penalty` — soft penalty `η/2 (V0 − V)²`; `:constraint` enforces `V = V0` exactly
  with a Lagrange multiplier.
- `volume_formula = :signed` — signed volume Σ det(x1,x2,x3)/6 with oriented triangles;
  `:legacy_abs` uses the reference formula Σ|det|/6 (identical for star-shaped surfaces).
- `shape = :free` — `:sphere` keeps the shape a sphere centred at the origin: every node stays
  on `|x| = R`, and the equilibrium minimises the same energy over the radius `R` and the node
  positions on the sphere (with `volume = :constraint`, `R` follows from `V = V0`). Positions
  not on such a sphere are first projected onto `|x| = mean |xᵢ|`. Always full Newton steps
  (`newton` is ignored). Not in the reference.

Equilibrium solver
- `newton = :full` — `:full` (refactor every iteration) or `:chord` (modified Newton,
  keep the factorisation across iterations and time steps).
- `chord_max = 8` — refactor after this many chord iterations within one solve since the last
  factorisation (one factorisation can serve many solves and time steps).
- `chord_rate = 0.5` — refactor when ‖g_{k+1}‖/‖g_k‖ exceeds this.
- `gtol = 1e-8` — stop when ‖∇E‖∞ < gtol (reference criterion).
- `maxit = 200` — maximum Newton iterations per solve.
- `elements = :analytic` — hand-derived element derivatives (`:analytic`, default) or ForwardDiff
  (`:ad`, reference implementation and test oracle); results agree to round-off.
- `threads = 1` — number of assembly tasks (1 = serial; 0 = `Threads.nthreads(:default)`).
- `verbose = false` — print per-step information.
"""
Base.@kwdef struct Options
    integrator::Symbol = :euler
    adaptive::Bool = false
    rtol::Float64 = 1e-3
    atol::Float64 = 1e-4
    dtmax::Float64 = 0.5
    dtmin::Float64 = 1e-6
    clamp::Bool = true
    source::Symbol = :legacy
    volume::Symbol = :penalty
    volume_formula::Symbol = :signed
    shape::Symbol = :free
    newton::Symbol = :full
    chord_max::Int = 8
    chord_rate::Float64 = 0.5
    gtol::Float64 = 1e-8
    maxit::Int = 200
    elements::Symbol = :analytic
    threads::Int = 1
    verbose::Bool = false
    function Options(integrator, adaptive, rtol, atol, dtmax, dtmin, clamp, source, volume,
                     volume_formula, shape, newton, chord_max, chord_rate, gtol, maxit, elements,
                     threads, verbose)
        _check(integrator, _INTEGRATORS, :integrator)
        _check(source, _SOURCES, :source)
        _check(volume, _VOLUMES, :volume)
        _check(volume_formula, _VOLUME_FORMULAS, :volume_formula)
        _check(shape, _SHAPES, :shape)
        _check(newton, _NEWTONS, :newton)
        _check(elements, _ELEMENTS, :elements)
        threads >= 0 || throw(ArgumentError("threads must be ≥ 0"))
        adaptive && integrator != :trbdf2 &&
            throw(ArgumentError("adaptive Δt is only available with integrator = :trbdf2"))
        new(integrator, adaptive, rtol, atol, dtmax, dtmin, clamp, source, volume,
            volume_formula, shape, newton, chord_max, chord_rate, gtol, maxit, elements, threads,
            verbose)
    end
end

function _check(val::Symbol, allowed, name)
    val in allowed || throw(ArgumentError("Options.$name = :$val; allowed: $(join(allowed, ", "))"))
    return nothing
end

"""
    Options(o::Options; kwargs...)

Copy of `o` with the given fields replaced.
"""
function Options(o::Options; kwargs...)
    nt = NamedTuple{fieldnames(Options)}(ntuple(i -> getfield(o, i), fieldcount(Options)))
    return Options(; merge(nt, values(kwargs))...)
end

"""
    nthreads_assembly(o::Options)

Number of assembly tasks: `o.threads`, or all default-pool threads when `o.threads == 0`.
"""
nthreads_assembly(o::Options) = o.threads == 0 ? Threads.nthreads(:default) : o.threads
