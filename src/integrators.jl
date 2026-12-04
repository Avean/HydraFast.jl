# Time integrators for the coupled system
#   ψ' = F(ψ) = σ0·S(x*(ψ)) − αψ,   x*(ψ) = argmin_x E(x; ψ, V0)
# with S_k = W_k (legacy source) or W_k/A0_k (density source, M6).
#
# - :euler  — legacy explicit Euler, identical to Hydra_General.RunSimulation (M1)
# - :heun   — RK2, two equilibrium solves per step (M3)
# - :trbdf2 — TR-BDF2, each stage = minimisation of a modified energy (StageFaces) (M3)

"""
    step!(state::SimState, Δt, sched::VolumeSchedule) -> StepStats

Advance `state` by one time step of size `Δt` with `state.opts.integrator`; updates
`state.x`, `state.ψ`, `state.t`, `state.step` and `state.V0`.
"""
function step! end
