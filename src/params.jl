# Model constants and run-time switches.

"""
    Params(; η=100, κ0=5, κ1=50, σ0=20, α=1, β=5, ξ=1, <paper model constants>)

Nondimensional model constants.

`Hydra_General` (`model = :legacy`, `hydra_3d_main.jl`): `η`, `κ0`, `κ1`, `σ0`, `α`, `β`.
`ξ` (node friction) is defined in the reference but unused; it is kept for parity.

Paper model (`model = :paper`, Supplementary Text of the manuscript; see `src/paper.jl` and
`docs/equations.pdf`). Units: lengths in the reference radius R0, membrane stiffness in E0,
time in 1/α (so the defaults `α = 1`, `E0 = 1`). Shared with the legacy model: `α` (decay),
`β` (stiffness exponent) and `η` (volume penalty 1/ε of eq. [14]).
- `E0 = 1`, `Emin = 0` — stiffness `E(φ) = E0·e^{−βφ} + Emin` (the paper has `Emin = 0`).
- `kp = 2` — production rate κ of the source `κ·tr(ε²)` (not given in the paper's Table 1;
  2 makes a uniform sphere stretched by 10 % form a head within a few time units).
- `D = 3e-6` — diffusion coefficient on the reference surface (Table 1: 0.01 µm²/h, scaled by
  α R0² with α = 0.2/h, R0 = 130 µm).
- `w0 = 0` — constant extra production (the paper's Wnt3 overexpression term).
- `Π = 829` — osmotic pressure scale k_BT·C_out·R0/E0 (Table 1, T = 20 °C).
- `u = 0.0833` — solute influx per reference area, U/(α·C_out·R0) (Table 1).
- `γ = 2.34e-4` — membrane permeability, γ·E0/(α R0²) (Table 1).
- `ST = 0.12` — rupture threshold of the largest membrane stress `E(φ)·‖ε‖` (in E0). The
  Table 1 value (1.9 Pa) gives 0.0043 here (rupture at < 1 % strain), so the default is a
  placeholder (see NOTES.md, "Paper model"); `Inf` switches ruptures off.
- `Vreset = NaN` — volume after a rupture (`NaN`: the osmotic volume at the start of the run).
"""
Base.@kwdef struct Params
    η::Float64 = 100.0   # volume penalty
    κ0::Float64 = 5.0    # baseline stiffness
    κ1::Float64 = 50.0   # ψ-dependent stiffness amplitude
    σ0::Float64 = 20.0   # morphogen secretion rate
    α::Float64 = 1.0     # morphogen decay rate
    β::Float64 = 5.0     # stiffness decay exponent
    ξ::Float64 = 1.0     # unused (reference parity)
    # paper model
    E0::Float64 = 1.0         # stiffness scale E(φ) = E0·exp(−βφ) + Emin
    Emin::Float64 = 0.0       # stiffness floor (0 in the paper)
    kp::Float64 = 2.0         # production rate κ of κ·tr(ε²)
    D::Float64 = 3.0e-6       # diffusion on the reference surface
    w0::Float64 = 0.0         # constant production (Wnt3 overexpression)
    Π::Float64 = 829.0        # osmotic pressure scale
    u::Float64 = 0.0833       # solute influx per reference area
    γ::Float64 = 2.34e-4      # membrane permeability
    ST::Float64 = 0.12        # rupture threshold of the largest stress E(φ)‖ε‖
    Vreset::Float64 = NaN     # volume after a rupture (NaN: initial osmotic volume)
end

"""
    stiffness(p::Params, φ)

Paper model stiffness `E(φ) = E0·exp(−βφ) + Emin`.
"""
@inline stiffness(p::Params, φ) = p.E0 * exp(-p.β * φ) + p.Emin

# A constant's value is allowed if finite; the rupture threshold `ST` may also be `Inf` (never
# rupture) and `Vreset` may be `NaN` (reset to the start volume).
_param_value_ok(key::Symbol, v::Real) =
    isfinite(v) || (key === :ST && v == Inf) || (key === :Vreset && isnan(v))
_params_ok(p::Params) = all(k -> _param_value_ok(k, getfield(p, k)), fieldnames(Params))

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
const _MODELS = (:legacy, :paper)
const _VOLUME_MODELS = (:auto, :schedule, :osmotic)
const _MASSES = (:consistent, :lumped)

"""
    Options(; kwargs...)

All run-time switches. Defaults reproduce the reference (`Hydra_General.RunSimulation`).

Model
- `model = :legacy` — `:legacy`: the `Hydra_General` model (ψ per triangle, energy
  κ(ψ)·A0·(tr G² + (tr G)²), explicit source, no diffusion). `:paper`: the model of the
  manuscript's Supplementary Text (`src/paper.jl`): φ per node (P1) with diffusion on the
  reference surface, membrane energy E(φ)/2·tr ε² (Poisson ratio 0), source κ·tr ε², implicit
  Euler for φ (the paper's splitting scheme), osmotic swelling with rupture. With `:paper`
  `integrator` must be `:euler` (the paper's scheme; `adaptive = true` chooses Δt from an error
  estimate), `source`, `clamp` and `v0_first` are not used, and ψ holds the nodal φ.
- `volume_model = :auto` — target volume: `:schedule` (constant or sawtooth
  [`VolumeSchedule`](@ref)) or `:osmotic` (the paper's swelling model, `model = :paper` only);
  `:auto` = `:osmotic` for the paper model, `:schedule` otherwise.
- `mass = :consistent` — mass matrix of the φ equation of the paper model: `:consistent`
  (the paper's [12]) or `:lumped` (row sums; keeps φ ≥ 0 when the load is very uneven, the
  consistent matrix can produce negative φ next to a sharp peak).
- `v0_first = false` — `true`: the sawtooth target is advanced before the equilibrium solve of
  a step (order of the collaborator's version of `Hydra_General`), legacy Euler only.

Time integration
- `integrator = :euler` — `:euler` (legacy explicit Euler, exactly as the reference),
  `:heun` (RK2), `:trbdf2` (TR-BDF2, γ = 2 − √2).
- `adaptive = false` — adaptive Δt: TR-BDF2 with its embedded error estimate, or (with
  `model = :paper`) the paper's scheme with Δt from the change of the rates.
- `rtol = 1e-3`, `atol = 1e-4` — error tolerances for adaptive Δt (max-norm on ψ / φ).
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
    model::Symbol = :legacy
    volume_model::Symbol = :auto
    mass::Symbol = :consistent
    v0_first::Bool = false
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
    function Options(model, volume_model, mass, v0_first, integrator, adaptive, rtol, atol, dtmax, dtmin,
                     clamp, source, volume, volume_formula, shape, newton, chord_max, chord_rate,
                     gtol, maxit, elements, threads, verbose)
        _check(model, _MODELS, :model)
        _check(volume_model, _VOLUME_MODELS, :volume_model)
        _check(mass, _MASSES, :mass)
        _check(integrator, _INTEGRATORS, :integrator)
        _check(source, _SOURCES, :source)
        _check(volume, _VOLUMES, :volume)
        _check(volume_formula, _VOLUME_FORMULAS, :volume_formula)
        _check(shape, _SHAPES, :shape)
        _check(newton, _NEWTONS, :newton)
        _check(elements, _ELEMENTS, :elements)
        threads >= 0 || throw(ArgumentError("threads must be ≥ 0"))
        if model === :paper
            integrator === :euler ||
                throw(ArgumentError("model = :paper uses the paper's scheme: integrator must be :euler"))
            v0_first && throw(ArgumentError("v0_first is a legacy-model option"))
        else
            volume_model === :osmotic &&
                throw(ArgumentError("volume_model = :osmotic needs model = :paper"))
            adaptive && integrator != :trbdf2 &&
                throw(ArgumentError("adaptive Δt is only available with integrator = :trbdf2 " *
                                    "(or model = :paper)"))
            v0_first && integrator != :euler &&
                throw(ArgumentError("v0_first is only available with integrator = :euler"))
        end
        new(model, volume_model, mass, v0_first, integrator, adaptive, rtol, atol, dtmax, dtmin, clamp,
            source, volume, volume_formula, shape, newton, chord_max, chord_rate, gtol, maxit,
            elements, threads, verbose)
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

"""
    osmotic(o::Options) -> Bool

`true` when the target volume follows the osmotic swelling model.
"""
osmotic(o::Options) = o.volume_model === :osmotic || (o.volume_model === :auto && o.model === :paper)
