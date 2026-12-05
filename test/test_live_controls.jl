# Live runner: changing the target volume (:volume) and the model constants (:params) while it
# runs; adaptive steps (opts.adaptive).
using HydraFast, Test

@testset "live :volume — constant volume and sawtooth while running" begin
    X, tris = icosphere(2)
    st = SimState(Mesh(X, tris), X, initial_psi(:monopole, X, tris))
    V0 = st.V0
    r = start_live(st, 0.02; paused=true, record_every=1)
    @test_throws ArgumentError send_command!(r, :volume, 1.0)
    @test_throws ArgumentError send_command!(r, :volume, VolumeSchedule(-1.0))
    @test_throws ArgumentError send_command!(r, :volume, VolumeSchedule(V0; V0grad=1.0, V0thresh=V0))
    # constant volume 1.2·V0
    send_command!(r, :volume, VolumeSchedule(1.2V0))
    send_command!(r, :step, 3)
    t0 = time()
    while r.steps < 3 && time() - t0 < 60
        sleep(0.01)
    end
    s = latest_snapshot(r)
    @test s.V0 == 1.2V0
    @test abs(s.V - 1.2V0) / V0 < 0.1           # the penalty leaves V a few % below V0
    @test r.schedule.V0rest == 1.2V0 && r.schedule.V0grad == 0
    # sawtooth from V0: grows by V0grad·Δt per step, reset above V0 + 0.5
    send_command!(r, :volume, VolumeSchedule(V0; V0grad=10.0))
    send_command!(r, :step, 8)
    while latest_snapshot(r).step < 11 && time() - t0 < 60
        sleep(0.01)
    end
    # another growth rate for the running sawtooth: V0 carries on (no reset to the rest value)
    s = latest_snapshot(r)
    @test s.step == 11
    send_command!(r, :volume, VolumeSchedule(V0; V0grad=5.0))
    send_command!(r, :step, 1)
    while latest_snapshot(r).step < 12 && time() - t0 < 60
        sleep(0.01)
    end
    @test latest_snapshot(r).V0 == HydraFast.next_V0(VolumeSchedule(V0; V0grad=10.0), s.V0, 0.02)
    # another threshold (amplitude) for the running sawtooth: V0 carries on as well
    s = latest_snapshot(r)
    big = VolumeSchedule(V0; V0grad=5.0, V0thresh=V0 + 3.0)
    send_command!(r, :volume, big)
    send_command!(r, :step, 1)
    while latest_snapshot(r).step < 13 && time() - t0 < 60
        sleep(0.01)
    end
    @test latest_snapshot(r).V0 == HydraFast.next_V0(big, s.V0, 0.02) == s.V0 + 0.1
    stop_live!(r)
    v0s = [h.V0 for h in live_history(r)[5:end]]
    @test minimum(v0s) ≈ V0 && maximum(v0s) > V0 + 0.3 && maximum(v0s) <= V0 + 0.5 + 0.2 + 1e-12
    @test any(diff(v0s) .< 0)                      # at least one reset
    @test live_run(r).schedule.V0grad == 5.0
end

@testset "live :params — new constants from the next step" begin
    X, tris = icosphere(2)
    mk() = SimState(Mesh(X, tris), X, initial_psi(:monopole, X, tris); opts=Options(newton=:chord))
    r = start_live(mk(), 0.02; paused=true)
    @test_throws ArgumentError send_command!(r, :params, 1.0)
    @test_throws ArgumentError send_command!(r, :params, Params(η=Inf))
    p2 = Params(σ0=5.0, κ1=20.0)
    send_command!(r, :step, 2)
    t0 = time()
    while r.steps < 2 && time() - t0 < 60      # commands are applied between steps, so wait
        sleep(0.01)
    end
    send_command!(r, :params, p2)
    send_command!(r, :step, 2)
    while r.steps < 4 && time() - t0 < 60
        sleep(0.01)
    end
    stop_live!(r)
    @test r.params == p2 && r.state.params == p2 && live_run(r).params == p2
    # same as stepping by hand with the constants switched after two steps
    st = mk()
    for _ in 1:2
        step!(st, 0.02, VolumeSchedule(st.V0))
    end
    st.params = p2
    invalidate_factorization!(st)
    for _ in 1:2
        step!(st, 0.02, VolumeSchedule(st.V0))
    end
    @test latest_snapshot(r).ψ ≈ st.ψ rtol = 1e-8
    @test latest_snapshot(r).x ≈ st.x rtol = 1e-8
end

@testset "live :shape — spherical shape constraint on and off while running" begin
    X, tris = icosphere(2)
    st = SimState(Mesh(X, tris), X, initial_psi(:monopole, X, tris))
    r = start_live(st, 0.02; paused=true, record_every=1)
    @test_throws ArgumentError send_command!(r, :shape, :cube)
    spread(x) = (rr = [sqrt(x[3i-2]^2 + x[3i-1]^2 + x[3i]^2) for i in 1:length(x)÷3];
                 (maximum(rr) - minimum(rr)) / maximum(rr))
    t0 = time()
    function waitstep(n)                # the first snapshot is published by the task
        while (s = latest_snapshot(r); s === nothing || s.step < n) && time() - t0 < 60
            sleep(0.01)
        end
    end
    send_command!(r, :step, 2)
    waitstep(2)
    @test spread(latest_snapshot(r).x) > 0.05                 # free: the monopole deforms
    send_command!(r, :shape, :sphere)
    send_command!(r, :step, 2)
    waitstep(4)
    @test spread(latest_snapshot(r).x) < 1e-13
    @test r.state.opts.shape === :sphere
    send_command!(r, :shape, :free)
    send_command!(r, :step, 2)
    waitstep(6)
    @test spread(latest_snapshot(r).x) > 0.05
    stop_live!(r)
    @test live_run(r).opts.shape === :free
end
