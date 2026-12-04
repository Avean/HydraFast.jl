# Run loop, V0 sawtooth, snapshots. (Types: src/types.jl.)

"""
    simulate(state::SimState, T::Integer, Δt; schedule, save_every=1, callback=nothing) -> Run

Advance `state` by `T` steps of size `Δt` with `state.opts`. Snapshot 1 is the initial
state; afterwards every `save_every`-th step is stored (and always the last). `callback(state,
stats)` is called after every step (return `false` to stop early).
"""
function simulate end

"""
    run_simulation(X, tris, ψ0, T, Δt; V0grad=0, V0rest=1.5·V(X), V0thresh=V0rest+0.5,
                   params=Params(), opts=Options()) -> Run
    run_simulation(s::Spheroid, T, Δt; kwargs...) -> Run

Equivalent of `Hydra_General.RunSimulation(InitialSphere, T, Δt; ...)`: the reference
geometry and the initial positions are `X`; ψ starts at `ψ0`; `T` explicit Euler steps.
"""
function run_simulation end

function Snapshot(st::SimState, stats::StepStats=StepStats())
    V = total_volume(st.solver.asm, st.mesh, st.x)
    return Snapshot(st.t, st.step, copy(st.x), copy(st.ψ), st.V0_solved, V, stats)
end

function simulate(st::SimState, T::Integer, Δt::Real; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                  save_every::Integer=1, callback=nothing)
    t0 = time_ns()
    snaps = Snapshot[Snapshot(st)]
    for n in 1:T
        stats = step!(st, Δt, schedule)
        if st.opts.verbose
            @printf("step %d  t = %.4f  %d it  %d fact  %.1f ms\n", st.step, st.t,
                    stats.newton_its, stats.factorizations, 1e3 * stats.wall)
        end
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
