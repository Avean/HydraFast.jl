# Run loop, V0 sawtooth, snapshots. (Types: src/types.jl.)

"""
    simulate(state::SimState, T::Integer, Δt; schedule, save_every=1, callback=nothing) -> Run

Advance `state` by `T` fixed steps of size `Δt` with `state.opts.integrator` (`:euler`,
`:heun`, `:trbdf2`; see [`step!`](@ref)). Snapshot 1 is the initial state; afterwards every
`save_every`-th step is stored (and always the last). `callback(state, stats)` is called after
every step (return `false` to stop early). V0 follows the reference rule
`V0 > V0thresh ? V0rest : V0 + Δt·V0grad` after every step.

With `opts.clamp` and integrator `:heun` or `:trbdf2`, a warning is logged once per run when
the ψ clamp is active (the method is then only first order); `StepStats.clamp_active` marks
the steps.
"""
function simulate end

"""
    run_simulation(X, tris, ψ0, T, Δt; V0grad=0, V0rest=1.5·V(X), V0thresh=V0rest+0.5,
                   params=Params(), opts=Options(), kwargs...) -> Run
    run_simulation(s::Spheroid, T, Δt; kwargs...) -> Run

Equivalent of `Hydra_General.RunSimulation(InitialSphere, T, Δt; ...)`: the reference
geometry and the initial positions are `X`; ψ starts at `ψ0`; `T` steps of size `Δt` with
`opts.integrator` (default: legacy explicit Euler).
"""
function run_simulation end

function Snapshot(st::SimState, stats::StepStats=StepStats())
    V = total_volume(st.solver.asm, st.mesh, st.x)
    return Snapshot(st.t, st.step, copy(st.x), copy(st.ψ), st.V0_solved, V, stats)
end

# Log a warning the first time in a run that the clamp acts on a higher-order integrator.
function _warn_clamp(warned::Bool, st::SimState, stats::StepStats)
    if !warned && stats.clamp_active && st.opts.integrator !== :euler
        @warn "ψ clamp to [0, 1] is active (t = $(st.t), step $(st.step)): integrator " *
              ":$(st.opts.integrator) is only first order while the clamp acts"
        return true
    end
    return warned
end

function _print_step(st::SimState, stats::StepStats)
    @printf("step %d  t = %.4f  Δt = %.3g  %d solves  %d it  %d fact  %d rej  %.1f ms\n",
            st.step, st.t, stats.dt, stats.solves, stats.newton_its, stats.factorizations,
            stats.rejected, 1e3 * stats.wall)
    return nothing
end

function simulate(st::SimState, T::Integer, Δt::Real; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                  save_every::Integer=1, callback=nothing)
    st.opts.adaptive && throw(ArgumentError("opts.adaptive = true: adaptive Δt is not implemented yet"))
    t0 = time_ns()
    ws = st.opts.integrator === :euler ? nothing : IntegratorWork(st)
    snaps = Snapshot[Snapshot(st)]
    warned = false
    for n in 1:T
        stats = step!(st, Δt, schedule, ws)
        warned = _warn_clamp(warned, st, stats)
        st.opts.verbose && _print_step(st, stats)
        stop = callback !== nothing && callback(st, stats) === false
        if n % save_every == 0 || n == T || stop
            push!(snaps, Snapshot(st, stats))
        end
        stop && break
    end
    return Run(st.mesh, st.params, st.opts, schedule, snaps, (time_ns() - t0) * 1e-9)
end

function run_simulation(X::AbstractMatrix, tris, ψ0::AbstractVector, T::Integer, Δt::Real;
                        V0grad::Real=0.0, V0rest::Union{Nothing,Real}=nothing,
                        V0thresh::Union{Nothing,Real}=nothing, params::Params=Params(),
                        opts::Options=Options(), kwargs...)
    mesh = Mesh(X, tris)
    rest = V0rest === nothing ? reference_target_volume(mesh, opts) : Float64(V0rest)
    thresh = V0thresh === nothing ? rest + 0.5 : Float64(V0thresh)
    sched = VolumeSchedule(rest, Float64(V0grad), thresh)
    st = SimState(mesh, X, ψ0; params=params, opts=opts, V0=rest)
    return simulate(st, T, Δt; schedule=sched, kwargs...)
end

run_simulation(s::Spheroid, T::Integer, Δt::Real; kwargs...) =
    run_simulation(Matrix{Float64}(s.Nodes), s.Triangles, s.Psivals, T, Δt; kwargs...)
