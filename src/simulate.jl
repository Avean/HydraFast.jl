# Run loop, V0 sawtooth, snapshots. (Types: src/types.jl.)

"""
    simulate(state::SimState, T::Integer, Δt; schedule, save_every=1, callback=nothing) -> Run

Advance `state` by `T` fixed steps of size `Δt` with `state.opts.integrator` (`:euler`,
`:heun`, `:trbdf2`; see [`step!`](@ref)). Snapshot 1 is the initial state; afterwards every
`save_every`-th step is stored (and always the last). `callback(state, stats)` is called after
every step (return `false` to stop early). V0 follows the reference rule
`V0 > V0thresh ? V0rest : V0 + Δt·V0grad` after every step. For adaptive runs
(`opts.adaptive = true`) use `simulate(state, tend::AbstractFloat; …)`.

    simulate(state::SimState, tend::AbstractFloat; schedule, Δt0=0.01, saveat=nothing,
             callback=nothing, reequilibrate=true, stage_V0=:start) -> Run

Adaptive TR-BDF2 run (needs `Options(integrator=:trbdf2, adaptive=true)`) from `state.t` to
the absolute time `tend`, with steps from [`adaptive_step!`](@ref) (first trial step `Δt0`,
error control with `opts.rtol`, `opts.atol`, bounds `opts.dtmin`, `opts.dtmax`; V0 follows the
continuous-time sawtooth described there; `reequilibrate` and `stage_V0` are passed on).
Like the fixed-step loop, the run starts from the given `x`; for a consistent start call
`solve_equilibrium!(state, state.ψ, state.V0)` first (the reference starts from the
undeformed sphere, where `W = 0`, and the error control then takes small first steps).
Snapshots: the initial state, then
- `saveat === nothing`: every accepted step;
- `saveat::Real`: the times `state.t + k·saveat` (k = 1, 2, …) before `tend`, and `tend`;
- `saveat::AbstractVector`: the given times in `(state.t, tend)`, and `tend`.
Steps are truncated so that every output time is hit exactly (`snapshot.t` equals the
requested time). `callback(state, stats)` is called after every accepted step (return `false`
to stop early; the current state is then stored as the last snapshot).

With `opts.clamp` and integrator `:heun` or `:trbdf2`, a warning is logged once per run when
the ψ clamp is active (the method is then only first order); `StepStats.clamp_active` marks
the steps.
"""
function simulate end

"""
    run_simulation(X, tris, ψ0, T::Integer, Δt; V0grad=0, V0rest=1.5·V(X), V0thresh=V0rest+0.5,
                   params=Params(), opts=Options(), kwargs...) -> Run
    run_simulation(X, tris, ψ0, tend::AbstractFloat; V0grad=0, …, kwargs...) -> Run
    run_simulation(s::Spheroid, args...; kwargs...) -> Run

Equivalent of `Hydra_General.RunSimulation(InitialSphere, T, Δt; ...)`: the reference
geometry and the initial positions are `X`; ψ starts at `ψ0`; `T` steps of size `Δt` with
`opts.integrator` (default: legacy explicit Euler). The second form runs the adaptive
integrator up to time `tend` (`opts = Options(integrator=:trbdf2, adaptive=true)`; `kwargs`
such as `Δt0`, `saveat` are passed to [`simulate`](@ref)).
"""
function run_simulation end

function Snapshot(st::SimState, stats::StepStats=StepStats())
    V = total_volume(st.solver.asm, st.mesh, st.x)
    p = st.opts.volume === :penalty ? st.params.η * (st.V0_solved - V) : st.p
    S = st.paper === nothing ? NaN : st.paper.S
    return Snapshot(st.t, st.step, copy(st.x), copy(st.ψ), st.V0_solved, V, stats, p, S)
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
    st.opts.adaptive && throw(ArgumentError("opts.adaptive = true: use simulate(state, tend::AbstractFloat; " *
                                            "Δt0, saveat) for adaptive runs"))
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

# Output times of an adaptive run in (t0, tend), followed by tend.
_output_times(t0::Float64, tend::Float64, ::Nothing) = [tend]
function _output_times(t0::Float64, tend::Float64, Δ::Real)
    Δ > 0 || throw(ArgumentError("saveat must be positive, got $Δ"))
    ts = Float64[t for t in t0:Float64(Δ):tend if t0 < t < tend]
    push!(ts, tend)
    return ts
end
function _output_times(t0::Float64, tend::Float64, ts::AbstractVector{<:Real})
    out = sort!(unique!(Float64[t for t in ts if t0 < t < tend]))
    push!(out, tend)
    return out
end

function simulate(st::SimState, tend::AbstractFloat; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                  Δt0::Real=0.01, saveat=nothing, callback=nothing, reequilibrate::Bool=true,
                  stage_V0::Symbol=:start)
    opts = st.opts
    ((opts.integrator === :trbdf2 || opts.model === :paper) && opts.adaptive) ||
        throw(ArgumentError("simulate(state, tend::AbstractFloat; …) is the adaptive run and needs " *
                            "Options(integrator=:trbdf2, adaptive=true) or Options(model=:paper, " *
                            "adaptive=true); use simulate(state, T::Integer, Δt) for fixed steps"))
    t0 = time_ns()
    tend = Float64(tend)
    ws = IntegratorWork(st)
    snaps = Snapshot[Snapshot(st)]
    outs = _output_times(st.t, tend, saveat)
    iout = 1
    h = Float64(Δt0)
    warned = false
    while st.t < tend
        tstop = outs[iout]
        stats, h = adaptive_step!(st, h, schedule; tstop=tstop, ws=ws, reequilibrate=reequilibrate,
                                  stage_V0=stage_V0)
        warned = _warn_clamp(warned, st, stats)
        opts.verbose && _print_step(st, stats)
        stop = callback !== nothing && callback(st, stats) === false
        atout = st.t == tstop
        atout && (iout += 1)
        if saveat === nothing || atout || stop
            push!(snaps, Snapshot(st, stats))
        end
        stop && break
    end
    return Run(st.mesh, st.params, st.opts, schedule, snaps, (time_ns() - t0) * 1e-9)
end

function _setup_run(X::AbstractMatrix, tris, ψ0::AbstractVector; V0grad::Real=0.0,
                    V0rest::Union{Nothing,Real}=nothing, V0thresh::Union{Nothing,Real}=nothing,
                    params::Params=Params(), opts::Options=Options())
    mesh = Mesh(X, tris)
    rest = V0rest === nothing ? reference_target_volume(mesh, opts) : Float64(V0rest)
    thresh = V0thresh === nothing ? rest + 0.5 : Float64(V0thresh)
    sched = VolumeSchedule(rest, Float64(V0grad), thresh)
    st = SimState(mesh, X, ψ0; params=params, opts=opts, V0=rest)
    return st, sched
end

function run_simulation(X::AbstractMatrix, tris, ψ0::AbstractVector, T::Integer, Δt::Real;
                        V0grad::Real=0.0, V0rest::Union{Nothing,Real}=nothing,
                        V0thresh::Union{Nothing,Real}=nothing, params::Params=Params(),
                        opts::Options=Options(), kwargs...)
    st, sched = _setup_run(X, tris, ψ0; V0grad=V0grad, V0rest=V0rest, V0thresh=V0thresh,
                           params=params, opts=opts)
    return simulate(st, T, Δt; schedule=sched, kwargs...)
end

function run_simulation(X::AbstractMatrix, tris, ψ0::AbstractVector, tend::AbstractFloat;
                        V0grad::Real=0.0, V0rest::Union{Nothing,Real}=nothing,
                        V0thresh::Union{Nothing,Real}=nothing, params::Params=Params(),
                        opts::Options=Options(integrator=:trbdf2, adaptive=true), kwargs...)
    st, sched = _setup_run(X, tris, ψ0; V0grad=V0grad, V0rest=V0rest, V0thresh=V0thresh,
                           params=params, opts=opts)
    return simulate(st, tend; schedule=sched, kwargs...)
end

run_simulation(s::Spheroid, T::Integer, Δt::Real; kwargs...) =
    run_simulation(Matrix{Float64}(s.Nodes), s.Triangles, s.Psivals, T, Δt; kwargs...)
run_simulation(s::Spheroid, tend::AbstractFloat; kwargs...) =
    run_simulation(Matrix{Float64}(s.Nodes), s.Triangles, s.Psivals, tend; kwargs...)
