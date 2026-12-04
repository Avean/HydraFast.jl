# Live runner (M4) — headless: no GLMakie is loaded here.
using HydraFast, Test

# Wait (polling) until `cond()` holds or `timeout` seconds have passed; returns cond().
function waitfor(cond; timeout=30.0)
    t0 = time()
    while !cond()
        time() - t0 > timeout && return cond()
        sleep(0.005)
    end
    return true
end

function live_state(level=1)
    X, tris = icosphere(level)
    mesh = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    return SimState(mesh, X, ψ)
end

@testset "GLMakie is not loaded by the core package" begin
    @test !any(m -> nameof(m) === :GLMakie, values(Base.loaded_modules))
    @test Base.get_extension(HydraFast, :HydraFastGLMakieExt) === nothing
end

@testset "snapshots arrive with increasing step and t" begin
    st = live_state()
    Δt = 0.02
    r = start_live(st, Δt)
    @test waitfor(() -> r.steps >= 5)
    seen = Snapshot[]
    t0 = time()
    while length(seen) < 5 && time() - t0 < 30
        s = latest_snapshot(r)
        (isempty(seen) || s !== seen[end]) && push!(seen, s)
        sleep(0.001)
    end
    stop_live!(r)
    @test HydraFast.live_status(r) === :stopped
    @test !HydraFast.isrunning(r)
    @test istaskdone(r.task)
    @test length(seen) >= 2
    @test all(diff([s.step for s in seen]) .> 0)
    @test all(diff([s.t for s in seen]) .> 0)
    s = latest_snapshot(r)
    @test s.step == r.steps                    # the final state is published on stop
    @test s.t ≈ s.step * Δt
    @test length(s.x) == 3 * st.mesh.N && length(s.ψ) == length(st.mesh.tris)
    @test s.stats.dt == Δt && s.stats.newton_its >= 0
    # the published arrays are copies, not the solver buffers
    @test s.x !== st.x && s.ψ !== st.ψ
end

@testset "pause, single step, resume" begin
    r = start_live(live_state(), 0.02)
    @test waitfor(() -> r.steps >= 2)
    @test send_command!(r, :pause)
    @test waitfor(() -> HydraFast.live_status(r) === :paused)
    n = r.steps
    sleep(0.3)
    @test r.steps == n                          # paused: no progress
    @test latest_snapshot(r).step == n          # the paused state is published
    @test send_command!(r, :step)
    @test waitfor(() -> r.steps == n + 1)
    @test waitfor(() -> latest_snapshot(r).step == n + 1)
    sleep(0.2)
    @test r.steps == n + 1                      # exactly one step
    @test HydraFast.live_status(r) === :paused
    send_command!(r, :step, 3)
    @test waitfor(() -> r.steps == n + 4)
    sleep(0.2)
    @test r.steps == n + 4
    @test latest_snapshot(r).step == n + 4
    send_command!(r, :toggle)                   # resume
    @test waitfor(() -> r.steps > n + 6)
    @test HydraFast.live_status(r) === :running
    @test r.paused == false
    send_command!(r, :toggle)                   # pause again
    @test waitfor(() -> r.paused && HydraFast.live_status(r) === :paused)
    stop_live!(r)                               # stop works while paused (blocked on commands)
    @test HydraFast.live_status(r) === :stopped
end

@testset "start paused, speed and real-time factor" begin
    r = start_live(live_state(), 0.02; paused=true)
    @test waitfor(() -> HydraFast.live_status(r) === :paused)
    @test latest_snapshot(r).step == 0          # initial state is published before stepping
    sleep(0.2)
    @test r.steps == 0
    # steps per publish: only every 4th step is published while running
    send_command!(r, :speed, 4)
    send_command!(r, :resume)
    @test waitfor(() -> r.steps >= 13)
    @test r.steps_per_publish == 4
    send_command!(r, :pause)
    @test waitfor(() -> HydraFast.live_status(r) === :paused)
    p = r.published
    @test p <= 2 + cld(r.steps, 4) + 1          # initial + one per 4 steps + pause publish
    @test latest_snapshot(r).step == r.steps    # pause publishes the exact current state
    # throttle: rtf = 0.5 → 0.5 time units per second = 25 steps/s with Δt = 0.02
    send_command!(r, :speed, 1)
    send_command!(r, :rtf, 0.5)
    send_command!(r, :resume)
    sleep(0.1)
    n1, t1 = r.steps, time()
    sleep(1.0)
    rate = (r.steps - n1) / (time() - t1)
    @test r.rtf == 0.5
    @test 10 <= rate <= 40
    send_command!(r, :rtf, Inf)
    stop_live!(r)
    @test_throws ArgumentError send_command!(r, :bogus)
    @test_throws ArgumentError send_command!(r, :speed, 0)
    @test_throws ArgumentError send_command!(r, :rtf, -1.0)
    @test send_command!(r, :pause) == false     # task has ended
end

@testset "no deadlock without readers; max_steps, t_end, callback" begin
    # nobody polls: the solver must still run to the end
    r = start_live(live_state(), 0.05; max_steps=15)
    @test wait(r) === :finished
    @test r.steps == 15
    @test latest_snapshot(r).step == 15
    stop_live!(r)                               # no-op on a finished runner
    r = start_live(live_state(), 0.1; t_end=0.5)
    @test wait(r) === :finished
    @test latest_snapshot(r).t ≈ 0.5
    r = start_live(live_state(), 0.02; callback=(st, s) -> st.step < 7)
    @test wait(r) === :finished
    @test r.steps == 7
end

@testset "history recording and Run" begin
    st = live_state()
    r = start_live(st, 0.02; record_every=2, max_history=5, max_steps=12)
    wait(r)
    h = HydraFast.live_history(r)
    # recorded steps 0,2,4,6,8 → thinned to 0,4,8 → record_every 4 → 12
    @test [s.step for s in h] == [0, 4, 8, 12]
    @test r.nhistory == 4
    @test r.record_every == 4
    @test HydraFast.live_history(r, 2).step == 4
    run = HydraFast.live_run(r)
    @test run isa Run
    @test length(run.snapshots) == 4 && run.mesh === st.mesh
    @test run.runtime > 0
end

@testset "errors in the solver task are surfaced" begin
    r = start_live(live_state(), 0.02; callback=(st, s) -> st.step == 3 ? error("boom") : true,
                   logerrors=false)
    @test waitfor(() -> !HydraFast.isrunning(r))
    @test HydraFast.live_status(r) === :failed
    err = HydraFast.live_error(r)
    @test err isa CapturedException
    @test occursin("boom", sprint(showerror, err))
    @test_throws CapturedException stop_live!(r)
    @test_throws CapturedException wait(r)
    @test stop_live!(r; rethrow=false) === r
    @test latest_snapshot(r).step <= 3
end

@testset "argument checks" begin
    st = live_state()
    @test_throws ArgumentError start_live(st, 0.0)
    @test_throws ArgumentError start_live(st, 0.02; steps_per_publish=0)
    @test_throws ArgumentError start_live(st, 0.02; rtf=0)
    @test_throws ArgumentError start_live(st, 0.02; max_history=1)
end

@testset "a reader holding the history lock never blocks the solver" begin
    st = live_state()
    r = start_live(st, 0.02; record_every=1, max_history=8, max_steps=40, paused=true)
    @test waitfor(() -> live_status(r) === :paused)
    lock(r.history_lock)                 # a slow reader
    try
        send_command!(r, :step, 30)
        @test waitfor(() -> @atomic(r.steps) >= 30; timeout=60)   # steps go on meanwhile
        @test r.nhistory == 1            # step 0 only; the rest waits in the solver's buffer
    finally
        unlock(r.history_lock)
    end
    send_command!(r, :resume)
    wait(r)
    h = HydraFast.live_history(r)
    # every multiple of the final record_every, nothing lost or duplicated
    @test [s.step for s in h] == collect(0:r.record_every:40)
    @test length(h) <= 8
    # an index beyond the (possibly just thinned) history is clamped
    @test HydraFast.live_history(r, 10^6).step == h[end].step
    @test HydraFast.live_history(r, 0).step == 0
end
