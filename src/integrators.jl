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
    step!(state::SimState, Δt, sched::VolumeSchedule) -> StepStats

Advance `state` by one time step of size `Δt` with `state.opts.integrator`; updates
`state.x`, `state.ψ`, `state.t`, `state.step`, `state.V0` and `state.V0_solved`.
"""
function step!(st::SimState, Δt::Real, sched::VolumeSchedule)
    integ = st.opts.integrator
    if integ === :euler
        return step_euler!(st, Float64(Δt), sched)
    else
        error("integrator :$integ is not implemented yet")
    end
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
