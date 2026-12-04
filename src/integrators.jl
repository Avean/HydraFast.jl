# Time integrators for the coupled system
#   ψ' = F(ψ) = σ0·S(x*(ψ)) − αψ,   x*(ψ) = argmin_x E(x; ψ, V0)
# with S_k = W_k (legacy source) or W_k/A0_k (density source, M6).
#
# - :euler  — legacy explicit Euler, identical to Hydra_General.RunSimulation (M1)
# - :heun   — RK2, two equilibrium solves per step (M3)
# - :trbdf2 — TR-BDF2, each stage = minimisation of a modified energy (StageFaces) (M3)

"""
    source_scale(state, k) -> s_k

Factor multiplying `σ0·W_k` in the ψ source: `1` (legacy) or `1/A0_k` (`source = :density`).
"""
@inline source_scale(st::SimState, k::Integer) =
    st.opts.source === :density ? @inbounds(1.0 / st.mesh.A0[k]) : 1.0

"""
    rhs!(F, state, ψ, x) -> F

Right-hand side `F_k = σ0·s_k·W_k(x) − α·ψ_k` (uses `state.W` as buffer).
"""
function rhs!(F::AbstractVector, st::SimState, ψ::AbstractVector, x::AbstractVector)
    face_energies!(st.W, st.mesh, x)
    p = st.params
    @inbounds for k in eachindex(F)
        F[k] = p.σ0 * source_scale(st, k) * st.W[k] - p.α * ψ[k]
    end
    return F
end

"""
    clamp_psi!(ψ) -> Bool

Clamp ψ to [0, 1] in place; return `true` if any value changed.
"""
function clamp_psi!(ψ::AbstractVector)
    active = false
    @inbounds for k in eachindex(ψ)
        v = ψ[k]
        c = min(max(v, 0.0), 1.0)
        active |= c != v
        ψ[k] = c
    end
    return active
end

"""
    next_V0(sched::VolumeSchedule, V0, Δt) -> V0′

Reference sawtooth update after a step: `V0 > V0thresh ? V0rest : V0 + Δt·V0grad`.
"""
next_V0(sched::VolumeSchedule, V0::Real, Δt::Real) =
    V0 > sched.V0thresh ? sched.V0rest : V0 + Δt * sched.V0grad

"""
    IntegratorWork(state)

Work vectors of the Heun and TR-BDF2 steps (per-face vectors and a copy of `x`). `simulate`
allocates one per run; [`step!`](@ref) and [`adaptive_step!`](@ref) allocate one per call
when none is passed (pass `ws` to keep a stepping loop allocation-free outside the solver).
"""
struct IntegratorWork
    f0::Vector{Float64}   # F(ψⁿ, xⁿ)            (Heun: k1)
    fγ::Vector{Float64}   # F(ψ^γ, x^γ)          (Heun: k2)
    f1::Vector{Float64}   # F(ψⁿ⁺¹, xⁿ⁺¹)
    ψ0::Vector{Float64}   # ψⁿ (restored on rejection)
    ψγ::Vector{Float64}   # ψ^γ                  (Heun: ψ*)
    a::Vector{Float64}    # stage data: ψ_k = a_k + b_k·W_k(x)
    b::Vector{Float64}
    x0::Vector{Float64}   # xⁿ (restored on rejection)
end

function IntegratorWork(st::SimState)
    M = ntris(st.mesh)
    z() = zeros(M)
    return IntegratorWork(z(), z(), z(), z(), z(), z(), z(), zeros(ndofs(st.mesh)))
end

"""
    step!(state::SimState, Δt, sched::VolumeSchedule, ws=nothing) -> StepStats

Advance `state` by one fixed time step of size `Δt` with `state.opts.integrator`
(`:euler`, `:heun` or `:trbdf2`; `opts.adaptive` is ignored here, see
[`adaptive_step!`](@ref)); updates `state.x`, `state.ψ`, `state.t`, `state.step`, `state.V0`
and `state.V0_solved`. `ws` is an optional [`IntegratorWork`](@ref) (Heun, TR-BDF2).

All stages of a step use the target volume `state.V0` at the start of the step; afterwards
`V0` follows the reference rule `V0 > V0thresh ? V0rest : V0 + Δt·V0grad` ([`next_V0`](@ref))
for every integrator.
"""
function step!(st::SimState, Δt::Real, sched::VolumeSchedule, ws::Union{Nothing,IntegratorWork}=nothing)
    integ = st.opts.integrator
    integ === :euler && return step_euler!(st, Float64(Δt), sched)
    w = ws === nothing ? IntegratorWork(st) : ws
    integ === :heun && return step_heun!(st, Float64(Δt), sched, w)
    integ === :trbdf2 && return step_trbdf2!(st, Float64(Δt), sched, w)
    error("unknown integrator :$integ")
end

_stepstats(s::SolveStats, Δt, wall; solves=1, rejected=0, clamp_active=false) =
    StepStats(newton_its=s.iterations, factorizations=s.factorizations, solves=solves, dt=Δt,
              wall=wall, rejected=rejected, clamp_active=clamp_active, t_assembly=s.t_assembly,
              t_factor=s.t_factor, t_solve=s.t_solve)

"""
    step_euler!(state, Δt, sched) -> StepStats

Legacy step of `Hydra_General.RunSimulation`:
1. `ψ ← clamp(ψ + Δt·(σ0·W(x) − α·ψ), 0, 1)` with the *current* `x` (at the first step `x` is
   the undeformed reference, so `W = 0`),
2. `x ← argmin E(x; ψ, V0)` (warm start),
3. `V0 ← V0 > V0thresh ? V0rest : V0 + Δt·V0grad`.
"""
function step_euler!(st::SimState, Δt::Float64, sched::VolumeSchedule)
    t0 = time_ns()
    F = st.κ                       # reuse the κ buffer for the right-hand side
    rhs!(F, st, st.ψ, st.x)
    @inbounds for k in eachindex(st.ψ)
        st.ψ[k] += Δt * F[k]
    end
    active = st.opts.clamp ? clamp_psi!(st.ψ) : false
    s = solve_equilibrium!(st, st.ψ, st.V0)
    st.V0_solved = st.V0
    st.V0 = next_V0(sched, st.V0, Δt)
    st.t += Δt
    st.step += 1
    return _stepstats(s, Δt, (time_ns() - t0) * 1e-9; clamp_active=active)
end

# ---------------------------------------------------------------------------------------------
# Step statistics over several equilibrium solves
# ---------------------------------------------------------------------------------------------

mutable struct _StepAcc
    newton_its::Int
    factorizations::Int
    solves::Int
    t_assembly::Float64
    t_factor::Float64
    t_solve::Float64
end
_StepAcc() = _StepAcc(0, 0, 0, 0.0, 0.0, 0.0)

function _add!(acc::_StepAcc, s::SolveStats)
    acc.newton_its += s.iterations
    acc.factorizations += s.factorizations
    acc.solves += 1
    acc.t_assembly += s.t_assembly
    acc.t_factor += s.t_factor
    acc.t_solve += s.t_solve
    return acc
end

_stepstats(acc::_StepAcc, Δt, t0::UInt64; rejected=0, clamp_active=false) =
    StepStats(newton_its=acc.newton_its, factorizations=acc.factorizations, solves=acc.solves,
              dt=Δt, wall=(time_ns() - t0) * 1e-9, rejected=rejected, clamp_active=clamp_active,
              t_assembly=acc.t_assembly, t_factor=acc.t_factor, t_solve=acc.t_solve)

# Bookkeeping after a fixed step: reference V0 rule, time and step counter.
function _finish_fixed!(st::SimState, Δt::Float64, sched::VolumeSchedule)
    st.V0_solved = st.V0
    st.V0 = next_V0(sched, st.V0, Δt)
    st.t += Δt
    st.step += 1
    return st
end

# ---------------------------------------------------------------------------------------------
# Heun (RK2)
# ---------------------------------------------------------------------------------------------

"""
    step_heun!(state, Δt, sched, ws) -> StepStats

Heun's method (explicit RK2, 2 equilibrium solves) for ψ' = F(ψ, x), F = σ0·s·W(x) − αψ,
x = x*(ψ):
1. `k1 = F(ψⁿ, xⁿ)`, `ψ* = ψⁿ + Δt·k1` (clamped if `opts.clamp`), `x* = x*(ψ*)`,
2. `k2 = F(ψ*, x*)`, `ψⁿ⁺¹ = ψⁿ + Δt/2·(k1 + k2)` (clamped), `xⁿ⁺¹ = x*(ψⁿ⁺¹)`.
Both solves use the target volume `state.V0` of the start of the step.
"""
function step_heun!(st::SimState, Δt::Float64, sched::VolumeSchedule, ws::IntegratorWork)
    t0 = time_ns()
    acc = _StepAcc()
    clampψ = st.opts.clamp
    ψ = st.ψ
    k1 = ws.f0
    k2 = ws.fγ
    ψs = ws.ψγ
    rhs!(k1, st, ψ, st.x)
    @inbounds for k in eachindex(ψs)
        ψs[k] = ψ[k] + Δt * k1[k]
    end
    active = clampψ && clamp_psi!(ψs)
    _add!(acc, solve_equilibrium!(st, ψs, st.V0))
    rhs!(k2, st, ψs, st.x)
    h2 = Δt / 2
    @inbounds for k in eachindex(ψ)
        ψ[k] += h2 * (k1[k] + k2[k])
    end
    active |= clampψ && clamp_psi!(ψ)
    _add!(acc, solve_equilibrium!(st, ψ, st.V0))
    _finish_fixed!(st, Δt, sched)
    return _stepstats(acc, Δt, t0; clamp_active=active)
end

# ---------------------------------------------------------------------------------------------
# TR-BDF2
# ---------------------------------------------------------------------------------------------

"TR-BDF2 parameter γ = 2 − √2."
const TRBDF2_γ = 2 - sqrt(2)

# Embedded error estimate (Hosea & Shampine 1996). TR-BDF2 as an ESDIRK:
#   c = (0, γ, 1),  A = [0 0 0; d d 0; w w d],  b = (w, w, d),  d = γ/2,  w = √2/4,
# 3rd-order companion b̂ = ((1−w)/3, (3w+1)/3, d/3). Local error of the 2nd-order solution:
#   err = Δt·Σ_i (b_i − b̂_i)·f_i,  b − b̂ = ((√2−1)/3, −1/3, γ/3)  (sums to 0).
const _TRB_E1 = (sqrt(2) - 1) / 3
const _TRB_E2 = -1 / 3
const _TRB_E3 = (2 - sqrt(2)) / 3

# Step-size controller (local error O(Δt³)).
const _FAC_SAFETY = 0.9
const _FAC_MAX = 5.0
const _FAC_MIN = 0.2

# Implicit stage ψ_k = a_k + b_k·W_k(x): minimise Σ G_k(W_k) + volume term (StageFaces).
# With σ0 = 0 the stage is decoupled (b = 0, ψ = a): plain equilibrium.
function _stage_solve!(st::SimState, a::Vector{Float64}, b::Vector{Float64}, V0::Float64, acc::_StepAcc)
    if st.params.σ0 == 0
        _add!(acc, solve_equilibrium!(st, a, V0))
    else
        _add!(acc, solve_equilibrium!(st, StageFaces(a, b, st.params), V0))
    end
    return nothing
end

# One TR-BDF2 step of size Δt from (st.ψ, st.x) with target volumes V0γ (stage 1) and V01
# (stage 2); the result replaces st.ψ, st.x (ψⁿ is kept in ws.ψ0). With `est = true` the stage
# derivatives fγ, f1 for the error estimate are stored in ws (f0 always is). Returns `true` if
# the clamp was active.
function _trbdf2_attempt!(st::SimState, Δt::Float64, V0γ::Float64, V01::Float64,
                          ws::IntegratorWork, acc::_StepAcc, est::Bool)
    p = st.params
    γ = TRBDF2_γ
    clampψ = st.opts.clamp
    ψ = st.ψ
    W = st.W
    a = ws.a
    b = ws.b
    ψ0 = ws.ψ0
    ψγ = ws.ψγ
    f0 = ws.f0
    copyto!(ψ0, ψ)
    rhs!(f0, st, ψ0, st.x)
    # stage 1, trapezoidal rule to t + γΔt:
    #   ψ^γ = ψⁿ + γΔt/2·(F(ψⁿ, xⁿ) + F(ψ^γ, x^γ))  ⇔  ψ^γ = a + b·W(x^γ)
    h1 = γ * Δt / 2
    d1 = 1 + h1 * p.α
    @inbounds for k in eachindex(a)
        a[k] = (ψ0[k] + h1 * f0[k]) / d1
        b[k] = h1 * p.σ0 * source_scale(st, k) / d1
    end
    _stage_solve!(st, a, b, V0γ, acc)
    face_energies!(W, st.mesh, st.x)
    @inbounds for k in eachindex(ψγ)
        ψγ[k] = a[k] + b[k] * W[k]
    end
    active = clampψ && clamp_psi!(ψγ)
    if est
        fγ = ws.fγ
        @inbounds for k in eachindex(fγ)
            fγ[k] = p.σ0 * source_scale(st, k) * W[k] - p.α * ψγ[k]
        end
    end
    # stage 2, BDF2 on (tⁿ, tⁿ + γΔt, tⁿ + Δt):
    #   ψⁿ⁺¹ = ψ^γ/(γ(2−γ)) − (1−γ)²/(γ(2−γ))·ψⁿ + (1−γ)/(2−γ)·Δt·F(ψⁿ⁺¹, xⁿ⁺¹)
    c2 = (1 - γ) / (2 - γ) * Δt
    d2 = 1 + c2 * p.α
    cγ = 1 / (γ * (2 - γ))
    cn = (1 - γ)^2 / (γ * (2 - γ))
    @inbounds for k in eachindex(a)
        a[k] = (cγ * ψγ[k] - cn * ψ0[k]) / d2
        b[k] = c2 * p.σ0 * source_scale(st, k) / d2
    end
    _stage_solve!(st, a, b, V01, acc)
    face_energies!(W, st.mesh, st.x)
    @inbounds for k in eachindex(ψ)
        ψ[k] = a[k] + b[k] * W[k]
    end
    if clampψ && clamp_psi!(ψ)
        # x is the equilibrium of the unclamped stage value: re-equilibrate for the clamped ψ
        active = true
        _add!(acc, solve_equilibrium!(st, ψ, V01))
        est && face_energies!(W, st.mesh, st.x)
    end
    if est
        f1 = ws.f1
        @inbounds for k in eachindex(f1)
            f1[k] = p.σ0 * source_scale(st, k) * W[k] - p.α * ψ[k]
        end
    end
    return active
end

"""
    step_trbdf2!(state, Δt, sched, ws) -> StepStats

One fixed TR-BDF2 step (γ = 2 − √2): 2 implicit stages, each one minimisation of a modified
energy (`StageFaces`, TASK.md M3.2):
- stage 1 (trapezoid to t + γΔt): `d1 = 1 + γΔtα/2`, `a = (ψⁿ + γΔt/2·F(ψⁿ, xⁿ))/d1`,
  `b_k = (γΔt/2)·σ0·s_k/d1`; `ψ^γ = a + b·W(x^γ)`;
- stage 2 (BDF2): `c2 = (1−γ)/(2−γ)·Δt`, `d2 = 1 + c2α`,
  `a = (ψ^γ − (1−γ)²ψⁿ)/(γ(2−γ)d2)`, `b_k = c2·σ0·s_k/d2`; `ψⁿ⁺¹ = a + b·W(xⁿ⁺¹)`,
with `s_k = source_scale(state, k)`. Both stages use the target volume `state.V0` of the
start of the step. With `opts.clamp`, ψ is clamped after each stage; if the clamp changes
ψⁿ⁺¹, x is re-equilibrated for the clamped values (one extra solve).
"""
function step_trbdf2!(st::SimState, Δt::Float64, sched::VolumeSchedule, ws::IntegratorWork)
    t0 = time_ns()
    acc = _StepAcc()
    active = _trbdf2_attempt!(st, Δt, st.V0, st.V0, ws, acc, false)
    _finish_fixed!(st, Δt, sched)
    return _stepstats(acc, Δt, t0; clamp_active=active)
end
