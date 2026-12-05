# Live runner for the GUI (M4): the simulation runs in a task on the default thread pool and
# publishes immutable snapshots; the GUI polls the latest one on its own frame timer.
# The GUI never touches solver buffers; the solver never waits for the GUI.
#
# Data flow
#   solver task ──(atomic store of an immutable Snapshot)──▶ `latest` slot ◀──(atomic load)── GUI
#   GUI ──(unbounded command Channel, never blocks)──▶ solver task (drains it between steps)
#
# The `latest` slot is a single atomic reference (`@atomic` field): publishing a new snapshot is
# one pointer store, reading it one pointer load. Old frames are simply dropped (overwritten); the
# solver never blocks on the GUI, and the GUI never sees a half-written frame because snapshots are
# immutable copies (`Snapshot(state, stats)` copies `x` and `ψ`).
# Everything that touches the `SimState` (stepping, volume, snapshot copies) happens inside the
# solver task, so after `start_live` the caller must not use `runner.state` until the task ended.

const LIVE_COMMANDS = (:pause, :resume, :toggle, :step, :speed, :rtf, :volume, :params, :shape,
                       :stop)

"""
    LiveRunner

Handle of a live simulation started with [`start_live`](@ref). The simulation task owns
`runner.state`; other tasks read results only through [`latest_snapshot`](@ref) (and the optional
history, see [`live_history`](@ref)) and control it with [`send_command!`](@ref).

Read-only status (all atomic, safe to read from any thread): [`live_status`](@ref)
(`:starting`, `:running`, `:paused`, `:finished`, `:stopped`, `:failed`), [`live_error`](@ref),
`runner.steps` (steps done by this runner), `runner.published` (number of published snapshots),
`runner.paused`, `runner.steps_per_publish`, `runner.rtf`, `runner.record_every`,
`runner.schedule`, `runner.params` (current settings, see the `:volume` and `:params` commands),
`runner.nhistory` (number of recorded snapshots).
"""
mutable struct LiveRunner{S<:SimState}
    const state::S
    const Δt::Float64
    @atomic schedule::VolumeSchedule
    const commands::Channel{Pair{Symbol,Any}}
    const history::Vector{Snapshot}
    const history_lock::ReentrantLock
    const max_history::Int
    @atomic latest::Union{Nothing,Snapshot}
    @atomic status::Symbol
    @atomic error::Union{Nothing,CapturedException}
    @atomic steps::Int
    @atomic published::Int
    @atomic nhistory::Int
    @atomic paused::Bool
    @atomic steps_per_publish::Int
    @atomic rtf::Float64
    @atomic record_every::Int
    @atomic params::Params
    task::Union{Nothing,Task}
end

# Solver-task–local control state (only the solver task reads/writes it).
mutable struct _LiveControl
    paused::Bool
    spp::Int              # steps per publish
    rtf::Float64          # real-time factor: simulated time per wall-clock second (Inf = unthrottled)
    pending::Int          # requested single steps (while paused)
    sched::VolumeSchedule # target-volume schedule in use
    stop::Bool
    anchor_wall::Float64  # throttle anchor (wall time, simulated time)
    anchor_t::Float64
end

"""
    start_live(state::SimState, Δt; schedule=VolumeSchedule(state.V0), steps_per_publish=1,
               rtf=Inf, paused=false, record_every=0, max_history=10_000,
               max_steps=typemax(Int), t_end=Inf, callback=nothing, logerrors=true) -> LiveRunner

Start the simulation in a task on the default thread pool (`Threads.@spawn :default`) and return
immediately. The task repeatedly calls `step!(state, Δt, schedule)` (with `opts.adaptive`:
[`adaptive_step!`](@ref), starting with `Δt` and then using the proposed step size, ending
exactly at `t_end`) and publishes a
[`Snapshot`](@ref) every `steps_per_publish` steps (and after every manual step, on pause and at
the end) into a lock-free "latest snapshot" slot that [`latest_snapshot`](@ref) reads. The initial
state is published before the first step.

- `rtf` — real-time factor (simulated time per wall-clock second); `Inf` runs as fast as possible.
  The solver sleeps when it is ahead; it never waits for a reader.
- `paused` — start paused (use `send_command!(r, :resume)` or `:step`).
- `record_every` — if `> 0`, also keep every `record_every`-th step (and the initial state) in a
  history (for the GUI's time slider and [`live_run`](@ref)). When the history exceeds
  `max_history` snapshots, every second one is dropped and `record_every` is doubled.
- `max_steps`, `t_end` — finish after this many steps of this runner / when `t ≥ t_end`.
- `callback(state, stats)` — called in the solver task after every step; return `false` to finish.
- `logerrors` — log a failure of the solver task immediately with `@error` (it is also stored, see
  [`live_error`](@ref), and rethrown by [`stop_live!`](@ref) and `wait`).

Threading: on Julia ≥ 1.11 started as `julia -t 7,1`, the main thread (GUI) is the single
`:interactive` thread and the simulation (and its threaded assembly, `Options(threads=0)`) uses the
7 `:default` threads. With only one default thread and no interactive thread the solver task
shares the caller's thread (it yields between steps, so it still works, but a GUI would stutter).
"""
function start_live(st::SimState, Δt::Real; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                    steps_per_publish::Integer=1, rtf::Real=Inf, paused::Bool=false,
                    record_every::Integer=0, max_history::Integer=10_000,
                    max_steps::Integer=typemax(Int), t_end::Real=Inf, callback=nothing,
                    logerrors::Bool=true)
    Δt > 0 || throw(ArgumentError("Δt must be positive"))
    steps_per_publish >= 1 || throw(ArgumentError("steps_per_publish must be ≥ 1"))
    rtf > 0 || throw(ArgumentError("rtf must be positive (Inf = unthrottled)"))
    record_every >= 0 || throw(ArgumentError("record_every must be ≥ 0"))
    max_history >= 2 || throw(ArgumentError("max_history must be ≥ 2"))
    r = LiveRunner(st, Float64(Δt), schedule, Channel{Pair{Symbol,Any}}(Inf), Snapshot[],
                   ReentrantLock(), Int(max_history), nothing, :starting, nothing, 0, 0, 0,
                   paused, Int(steps_per_publish), Float64(rtf), Int(record_every), st.params,
                   nothing)
    ctl = _LiveControl(paused, Int(steps_per_publish), Float64(rtf), 0, schedule, false, 0.0, 0.0)
    r.task = Threads.@spawn :default _live_loop!(r, ctl, Int(record_every), Int(max_steps),
                                                 Float64(t_end), callback, logerrors)
    return r
end

"""
    latest_snapshot(r::LiveRunner) -> Union{Snapshot,Nothing}

The most recent snapshot published by the solver (`nothing` before the first one). Never blocks
and never blocks the solver; snapshots are immutable, so the result may be kept and read freely.
Compare with `===` to detect a new frame.
"""
latest_snapshot(r::LiveRunner) = @atomic r.latest

"""
    send_command!(r::LiveRunner, cmd::Symbol, arg=nothing) -> Bool

Queue a command for the solver task (never blocks). Commands are applied in order between steps
(a `:step` adds steps that are taken once the queue is empty, so commands sent right after it
may already apply to those steps):
- `:pause`, `:resume`, `:toggle` — pause/resume (on pause the current state is published),
- `:step` — when paused, do `arg` (default 1) steps and publish each; ignored while running,
- `:speed` — steps per publish (`arg::Integer ≥ 1`),
- `:rtf` — real-time factor, simulated time per wall-clock second (`arg > 0`, `Inf` = unthrottled),
- `:volume` — new target-volume schedule (`arg::VolumeSchedule`) from the next step on; the
  target volume is set to `arg.V0rest` at once, so `VolumeSchedule(V0)` holds the volume at `V0`
  and `VolumeSchedule(V0; V0grad=g)` starts a sawtooth from `V0` (see [`next_V0`](@ref)). Only
  when a running sawtooth gets another growth rate or threshold (same rest volume, both rates
  positive) does the target volume carry on from its current value (and return to the rest
  value at the next step if it is already above the new threshold),
- `:params` — new model constants (`arg::Params`) from the next step on (the kept factorisation
  is discarded); the history keeps the snapshots, [`live_run`](@ref) reports the constants in
  use when it is called,
- `:shape` — `:sphere` or `:free`: switch the spherical shape constraint (`Options.shape`) from
  the next step on (the next equilibrium projects the shape onto a sphere, or lets it deform
  freely again); [`live_run`](@ref) reports the options in use when it is called,
- `:stop` — stop the task (see also [`stop_live!`](@ref)).
Returns `false` (and does nothing) if the task has already ended.
"""
function send_command!(r::LiveRunner, cmd::Symbol, arg=nothing)
    cmd in LIVE_COMMANDS ||
        throw(ArgumentError("unknown command :$cmd; expected one of $(join(LIVE_COMMANDS, ", "))"))
    if cmd === :speed
        (arg isa Integer && arg >= 1) || throw(ArgumentError(":speed needs an integer ≥ 1"))
    elseif cmd === :rtf
        (arg isa Real && arg > 0) || throw(ArgumentError(":rtf needs a positive number (Inf = unthrottled)"))
    elseif cmd === :step
        (arg === nothing || (arg isa Integer && arg >= 1)) ||
            throw(ArgumentError(":step needs nothing or an integer ≥ 1"))
    elseif cmd === :params
        arg isa Params || throw(ArgumentError(":params needs a Params"))
        _params_ok(arg) ||
            throw(ArgumentError(":params: all constants must be finite (ST may be Inf, Vreset NaN)"))
    elseif cmd === :shape
        arg in (:free, :sphere) || throw(ArgumentError(":shape needs :free or :sphere"))
    elseif cmd === :volume
        arg isa VolumeSchedule || throw(ArgumentError(":volume needs a VolumeSchedule"))
        (isfinite(arg.V0rest) && arg.V0rest > 0 && isfinite(arg.V0grad) && arg.V0grad >= 0 &&
         (arg.V0grad == 0 || arg.V0thresh > arg.V0rest)) ||
            throw(ArgumentError(":volume needs V0rest > 0, V0grad ≥ 0 and V0thresh > V0rest"))
    end
    (r.task === nothing || istaskdone(r.task)) && return false
    put!(r.commands, cmd => arg)
    return true
end

"""
    stop_live!(r::LiveRunner; rethrow=true) -> LiveRunner

Stop the simulation task (after the step in progress) and wait for it. If the task failed, its
exception is rethrown (as a `CapturedException` with the solver backtrace) unless `rethrow=false`.
"""
function stop_live!(r::LiveRunner; rethrow::Bool=true)
    t = r.task
    if t !== nothing && !istaskdone(t)
        put!(r.commands, :stop => nothing)
        wait(t)
    end
    err = live_error(r)
    rethrow && err !== nothing && throw(err)
    return r
end

"""
    wait(r::LiveRunner) -> Symbol

Wait until the simulation task ends (finished, stopped or failed); rethrow its error if it failed.
Returns the final [`live_status`](@ref).
"""
function Base.wait(r::LiveRunner)
    r.task === nothing || wait(r.task)
    err = live_error(r)
    err === nothing || throw(err)
    return live_status(r)
end

"""
    live_status(r::LiveRunner) -> Symbol

`:starting`, `:running`, `:paused`, `:finished` (reached `max_steps`/`t_end` or the callback
returned `false`), `:stopped` (by `:stop`) or `:failed` (see [`live_error`](@ref)).
"""
live_status(r::LiveRunner) = @atomic r.status

"""
    live_error(r::LiveRunner) -> Union{Nothing,CapturedException}

The exception (with backtrace) that ended the simulation task, or `nothing`.
"""
live_error(r::LiveRunner) = @atomic r.error

"""
    isrunning(r::LiveRunner) -> Bool

`true` while the simulation task is alive (running or paused).
"""
isrunning(r::LiveRunner) = r.task !== nothing && !istaskdone(r.task)

"""
    live_history(r::LiveRunner) -> Vector{Snapshot}
    live_history(r::LiveRunner, i) -> Snapshot

Copy of the recorded history (`record_every > 0` in [`start_live`](@ref)), or its `i`-th entry.
The number of entries is `r.nhistory` (atomic). The solver may thin the history between reading
`r.nhistory` and this call, so `i` is clamped to the current number of entries.
"""
function live_history(r::LiveRunner)
    lock(r.history_lock)
    try
        return copy(r.history)
    finally
        unlock(r.history_lock)
    end
end

function live_history(r::LiveRunner, i::Integer)
    lock(r.history_lock)
    try
        return r.history[clamp(i, 1, length(r.history))]
    finally
        unlock(r.history_lock)
    end
end

"""
    live_run(r::LiveRunner) -> Run

The recorded history as a [`Run`](@ref) (e.g. for [`save_run`](@ref)); `runtime` is the summed
solver wall time of the recorded steps.
"""
function live_run(r::LiveRunner)
    snaps = live_history(r)
    st = r.state
    runtime = sum((s.stats.wall for s in snaps); init=0.0)
    return Run(st.mesh, r.params, st.opts, r.schedule, snaps, runtime)
end

function Base.show(io::IO, r::LiveRunner)
    s = latest_snapshot(r)
    print(io, "LiveRunner(:", live_status(r), ", steps = ", @atomic(r.steps))
    s === nothing || print(io, ", t = ", s.t)
    print(io, ")")
end

# --- solver task ------------------------------------------------------------------------------

function _publish!(r::LiveRunner, snap::Snapshot)
    @atomic r.latest = snap
    @atomic r.published += 1
    return snap
end

# Recorded snapshots first go to `pend` (owned by the solver task) and are moved to the history
# under the lock. The solver never waits for a reader: during the run it only uses `trylock`,
# and if a reader holds the lock the snapshots stay in `pend` until the next recorded step
# (`wait = true` only for the final flush). The history is thinned (every second entry dropped,
# `record_every` doubled) while it exceeds `max_history`. Returns the current `record_every`.
function _flush_history!(r::LiveRunner, pend::Vector{Snapshot}, rec::Int, wait::Bool)
    isempty(pend) && return rec
    if wait
        lock(r.history_lock)
    else
        trylock(r.history_lock) || return rec
    end
    try
        append!(r.history, pend)
        empty!(pend)
        while length(r.history) > r.max_history
            keepat!(r.history, 1:2:length(r.history))
            rec *= 2
            @atomic r.record_every = rec
        end
        @atomic r.nhistory = length(r.history)
    finally
        unlock(r.history_lock)
    end
    return rec
end

function _record!(r::LiveRunner, snap::Snapshot, rec::Int, pend::Vector{Snapshot})
    push!(pend, snap)
    return _flush_history!(r, pend, rec, false)
end

function _reanchor!(ctl::_LiveControl, st::SimState)
    ctl.anchor_wall = time()
    ctl.anchor_t = st.t
    return ctl
end

# Apply one command; returns true if the current state should be published now (pause).
function _handle!(r::LiveRunner, ctl::_LiveControl, cmd::Pair{Symbol,Any})
    c, arg = cmd.first, cmd.second
    publish = false
    if c === :pause || (c === :toggle && !ctl.paused)
        publish = !ctl.paused
        ctl.paused = true
        ctl.pending = 0
    elseif c === :resume || c === :toggle
        ctl.paused = false
        ctl.pending = 0
        _reanchor!(ctl, r.state)
    elseif c === :step
        ctl.paused && (ctl.pending += arg === nothing ? 1 : Int(arg))
    elseif c === :speed
        ctl.spp = Int(arg)
        @atomic r.steps_per_publish = ctl.spp
    elseif c === :rtf
        ctl.rtf = Float64(arg)
        @atomic r.rtf = ctl.rtf
        _reanchor!(ctl, r.state)
    elseif c === :volume
        old = ctl.sched
        ctl.sched = arg::VolumeSchedule
        @atomic r.schedule = ctl.sched
        same_saw = old.V0grad > 0 && arg.V0grad > 0 && old.V0rest == arg.V0rest
        same_saw || (r.state.V0 = ctl.sched.V0rest)
    elseif c === :shape
        r.state.opts = Options(r.state.opts; shape=arg::Symbol)
        invalidate_factorization!(r.state)
    elseif c === :params
        r.state.params = arg::Params
        @atomic r.params = r.state.params
        invalidate_factorization!(r.state)
    elseif c === :stop
        ctl.stop = true
    end
    @atomic r.paused = ctl.paused
    return publish
end

function _live_loop!(r::LiveRunner, ctl::_LiveControl, record_every::Int, max_steps::Int,
                     t_end::Float64, callback, logerrors::Bool)
    st = r.state
    rec = record_every
    pend = Snapshot[]                  # recorded snapshots not yet in the history
    try
        ws = IntegratorWork(st)        # integrator work vectors, reused for every step
        step0 = st.step
        snap = Snapshot(st)
        rec > 0 && (rec = _record!(r, snap, rec, pend))
        _publish!(r, snap)
        unpublished = 0                # steps since the last publish
        h = r.Δt                       # adaptive Δt: size proposed for the next step
        stats = StepStats()
        _reanchor!(ctl, st)
        final = :stopped
        while true
            # 1. commands: drain the queue; block while paused with nothing to do
            while true
                if ctl.paused && ctl.pending == 0 && !ctl.stop
                    @atomic r.status = :paused
                    if unpublished > 0
                        _publish!(r, Snapshot(st, stats))
                        unpublished = 0
                    end
                    cmd = take!(r.commands)            # waits (no CPU) for the next command
                elseif isready(r.commands)
                    cmd = take!(r.commands)
                else
                    break
                end
                if _handle!(r, ctl, cmd) && unpublished > 0
                    _publish!(r, Snapshot(st, stats))
                    unpublished = 0
                end
                ctl.stop && break
            end
            ctl.stop && (final = :stopped; break)
            if st.step - step0 >= max_steps ||
               (st.opts.adaptive ? st.t >= t_end : st.t >= t_end - 0.5 * r.Δt)
                final = :finished
                break
            end
            # 2. throttle to the real-time factor (short sleeps keep commands responsive)
            if !ctl.paused && isfinite(ctl.rtf)
                ahead = (st.t - ctl.anchor_t) / ctl.rtf - (time() - ctl.anchor_wall)
                if ahead > 1e-3
                    sleep(min(ahead, 0.02))
                    continue
                end
            end
            ctl.paused || (@atomic r.status = :running)
            # 3. one step
            manual = ctl.pending > 0
            manual && (ctl.pending -= 1)
            if st.opts.adaptive
                stats, h = adaptive_step!(st, h, ctl.sched; tstop=t_end, ws=ws)
            else
                stats = step!(st, r.Δt, ctl.sched, ws)
            end
            @atomic r.steps += 1
            unpublished += 1
            snap = nothing
            if rec > 0 && (st.step - step0) % rec == 0
                snap = Snapshot(st, stats)
                rec = _record!(r, snap, rec, pend)
            end
            if manual || unpublished >= ctl.spp
                _publish!(r, snap === nothing ? Snapshot(st, stats) : snap)
                unpublished = 0
            end
            if callback !== nothing && callback(st, stats) === false
                final = :finished
                break
            end
            manual && _reanchor!(ctl, st)
            yield()   # lets the caller's tasks run if they share this thread (-t 1)
        end
        unpublished > 0 && _publish!(r, Snapshot(st, stats))
        rec = _flush_history!(r, pend, rec, true)
        @atomic r.status = final
    catch e
        bt = catch_backtrace()
        @atomic r.error = CapturedException(e, bt)
        @atomic r.status = :failed
        logerrors && @error "HydraFast live runner: the simulation task failed" exception = (e, bt)
    finally
        isempty(pend) || _flush_history!(r, pend, rec, true)   # history up to a failure
        @atomic r.paused = ctl.paused
    end
    return nothing
end
