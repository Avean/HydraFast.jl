# Regression tests for edge cases found in the M3 verification.
using HydraFast, Test

@testset "adaptive_step! edge cases" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:monopole, X, tris)
    mesh = Mesh(X, tris)
    # loose tolerances: the first attempt is accepted, so the step must end at the reset
    st = SimState(mesh, X, ψ0; opts=Options(integrator=:trbdf2, adaptive=true, dtmax=0.25,
                                            rtol=1.0, atol=1.0))
    solve_equilibrium!(st, st.ψ, st.V0)
    r = st.V0
    # default tstop = Inf with a V0 reset: the step ends at the reset time (was: t = Inf)
    sched = VolumeSchedule(r; V0grad=2.0, V0thresh=r + 0.3)
    stats, hnext = adaptive_step!(st, 0.5, sched)
    @test isfinite(st.t)
    @test st.t ≈ 0.15
    @test st.V0 == r
    # dtmax is never exceeded when a step is stretched onto a stop
    st2 = SimState(mesh, X, ψ0; opts=Options(integrator=:trbdf2, adaptive=true, dtmax=0.25))
    solve_equilibrium!(st2, st2.ψ, st2.V0)
    stats2, _ = adaptive_step!(st2, 0.25, VolumeSchedule(st2.V0); tstop=0.2525)
    @test stats2.dt <= 0.25
    # non-positive Δt is rejected by step!
    st3 = SimState(mesh, X, ψ0; opts=Options(integrator=:heun))
    @test_throws ArgumentError step!(st3, 0.0, VolumeSchedule(st3.V0))
    @test_throws ArgumentError step!(st3, -0.1, VolumeSchedule(st3.V0))
end

# TASK.md §6: reduce Δt when Newton struggles in a TR-BDF2 stage (adaptive runs).
@testset "adaptive_step!: Newton failure → Δt/2, > 15 Newton steps → smaller next Δt" begin
    X, tris = icosphere(2)
    ψ0 = initial_psi(:monopole, X, tris)
    mesh = Mesh(X, tris)
    # loose error control, so that only the Newton rules limit the step
    base = Options(integrator=:trbdf2, adaptive=true, rtol=1.0, atol=1.0, dtmax=50.0, clamp=false)
    function state(opts)
        st = SimState(mesh, X, ψ0; opts=opts)
        solve_equilibrium!(st, ψ0, st.V0; opts=Options(opts; maxit=200))
        return st
    end
    # maxit = 6: the stages of a Δt = 20 step do not converge; the step is retried with Δt/2
    opts = Options(base; maxit=6)
    st = state(opts)
    x0 = copy(st.x)
    @test_throws NewtonConvergenceError step!(state(opts), 20.0, VolumeSchedule(st.V0))
    stats, hnext = adaptive_step!(st, 20.0, VolumeSchedule(st.V0))
    @test stats.rejected >= 1
    @test stats.dt == 20.0 / 2^stats.rejected
    @test st.t == stats.dt && st.step == 1
    @test all(isfinite, st.x) && st.x != x0
    # maxit = 200: Δt = 20 converges but needs > 15 Newton steps in a stage → next Δt ≤ Δt/2
    st = state(base)
    stats, hnext = adaptive_step!(st, 20.0, VolumeSchedule(st.V0))
    @test hnext <= stats.dt / 2
    # an ordinary step is not affected
    st = state(base)
    stats, hnext = adaptive_step!(st, 0.1, VolumeSchedule(st.V0))
    @test stats.rejected == 0 && hnext > stats.dt
end
