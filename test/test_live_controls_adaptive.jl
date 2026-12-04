# Live runner with adaptive TR-BDF2 (opts.adaptive): adaptive steps, ending exactly at t_end.
using HydraFast, Test

@testset "live runner takes adaptive steps" begin
    X, tris = icosphere(2)
    opts = Options(integrator=:trbdf2, adaptive=true)
    st = SimState(Mesh(X, tris), X, initial_psi(:monopole, X, tris); opts=opts)
    r = start_live(st, 0.01; t_end=0.4, record_every=1)
    @test wait(r) === :finished
    h = live_history(r)
    dts = [s.stats.dt for s in h[2:end]]
    @test latest_snapshot(r).t == 0.4                 # lands exactly on t_end
    @test length(unique(dts)) > 1                     # the step size adapts
    @test maximum(dts) > 0.01                         # and grows beyond the first step
    # same result as the offline adaptive driver with the same start step
    st2 = SimState(Mesh(X, tris), X, initial_psi(:monopole, X, tris); opts=opts)
    run = simulate(st2, 0.4; Δt0=0.01)
    @test run.snapshots[end].t == 0.4
    @test run.snapshots[end].ψ ≈ latest_snapshot(r).ψ rtol = 1e-10
end
