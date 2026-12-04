# M3: time integrators — Heun, TR-BDF2 (fixed and adaptive Δt), V0 resets, output times.
module TestIntegrators

using HydraFast
using HydraFast: IntegratorWork, adaptive_step!, TRBDF2_γ
using Test, Printf

# Equilibrated start: x = x*(ψ0) for the default target volume (TASK.md M3.5).
function equilibrated_state(X, tris, ψ0; params=Params(), opts=Options())
    st = SimState(Mesh(X, tris), X, ψ0; params=params, opts=opts)
    solve_equilibrium!(st, st.ψ, st.V0)
    return st
end

# Totals over the steps of a run (via the simulate callback).
mutable struct Totals
    steps::Int
    solves::Int
    newton_its::Int
    rejected::Int
    clamp::Bool
end
Totals() = Totals(0, 0, 0, 0, false)
function (tot::Totals)(st, s::StepStats)
    tot.steps += 1
    tot.solves += s.solves
    tot.newton_its += s.newton_its
    tot.rejected += s.rejected
    tot.clamp |= s.clamp_active
    return true
end

const X3, T3 = icosphere(3)                  # 642 nodes, 1280 faces
const PSI3 = initial_psi(:monopole, X3, T3)
const X2, T2 = icosphere(2)                  # 162 nodes
const PSI2 = initial_psi(:monopole, X2, T2)
const TEND = 2.0

# Fixed-step run on the 642-node sphere from equilibrium to TEND.
function run_fixed(integ::Symbol, Δt::Float64)
    st = equilibrated_state(X3, T3, PSI3; opts=Options(integrator=integ))
    n = round(Int, TEND / Δt)
    tot = Totals()
    wall = @elapsed simulate(st, n, Δt; save_every=n, callback=tot)
    @test st.t ≈ TEND
    return st.ψ, tot, wall
end

function run_adaptive(; rtol, atol, Δt0=0.01, kwargs...)
    st = equilibrated_state(X3, T3, PSI3; opts=Options(; integrator=:trbdf2, adaptive=true,
                                                        rtol=rtol, atol=atol, kwargs...))
    tot = Totals()
    wall = @elapsed simulate(st, TEND; callback=tot, Δt0=Δt0)
    @test st.t == TEND
    return st.ψ, tot, wall
end

@testset "TR-BDF2 tableau and error estimate" begin
    γ = TRBDF2_γ
    d, w = γ / 2, sqrt(2) / 4
    c = [0, γ, 1]
    A = [0 0 0; d d 0; w w d]
    b = [w, w, d]
    bh = [(1 - w) / 3, (3w + 1) / 3, d / 3]
    @test A * ones(3) ≈ c
    # b: order 2 (and not 3); b̂: order 3
    @test sum(b) ≈ 1 && b' * c ≈ 1 / 2
    @test !(b' * c .^ 2 ≈ 1 / 3)
    @test sum(bh) ≈ 1 && bh' * c ≈ 1 / 2 && bh' * c .^ 2 ≈ 1 / 3 && bh' * (A * c) ≈ 1 / 6
    @test b - bh ≈ [HydraFast._TRB_E1, HydraFast._TRB_E2, HydraFast._TRB_E3]
    # the BDF2 stage of step_trbdf2! is the last row of A
    @test 1 / (γ * (2 - γ)) ≈ 2w / γ && (1 - γ)^2 / (γ * (2 - γ)) ≈ 2w / γ - 1
    @test (1 - γ) / (2 - γ) ≈ d
end

@testset "decoupled chemistry (σ0 = 0): exact stability functions" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:cosine, X, tris)
    Δt = 0.1
    z = -Δt                                    # α = 1
    γ = TRBDF2_γ
    Rheun = 1 + z + z^2 / 2
    Rtrb = ((1 + γ * z / 2) / (1 - γ * z / 2) / (γ * (2 - γ)) - (1 - γ)^2 / (γ * (2 - γ))) /
           (1 - (1 - γ) / (2 - γ) * z)
    for (integ, R) in ((:heun, Rheun), (:trbdf2, Rtrb))
        st = SimState(Mesh(X, tris), X, ψ0; params=Params(σ0=0.0), opts=Options(integrator=integ))
        s = step!(st, Δt, VolumeSchedule(st.V0))
        @test st.ψ ≈ R .* ψ0 rtol = 1e-13
        @test s.solves == 2 && s.dt == Δt && !s.clamp_active
        @test st.t == Δt && st.step == 1
    end
end

@testset "observed order (642 nodes, Monopole, t_end = 2)" begin
    # reference: Heun with Δt = 0.00125 (TASK.md M3.5)
    ψref, totref, wallref = run_fixed(:heun, 0.00125)
    @test !totref.clamp                        # clamp never active in this test case
    @test 0 < minimum(ψref) && maximum(ψref) < 1
    @printf("  reference Heun Δt = 0.00125: %d solves, %d Newton its, %.1f s\n",
            totref.solves, totref.newton_its, wallref)
    # (integrator, step sizes, expected order, solves per step, prototype values max|ψ − ψ_ref|)
    cases = ((:euler, (0.02, 0.01), 1, 1, Dict(0.02 => 2.7e-3)),
             (:heun, (0.2, 0.1), 2, 2, Dict(0.2 => 1.9e-3)),
             (:trbdf2, (0.5, 0.2), 2, 2, Dict(0.5 => 2.8e-3, 0.2 => 4.4e-4)))
    for (integ, dts, p, spp, proto) in cases
        errs = Float64[]
        for Δt in dts
            ψ, tot, wall = run_fixed(integ, Δt)
            e = maximum(abs, ψ - ψref)
            push!(errs, e)
            @printf("  %-6s Δt = %-5g  error %.3e  steps %4d  solves %4d  Newton its %5d  %.2f s\n",
                    integ, Δt, e, tot.steps, tot.solves, tot.newton_its, wall)
            @test !tot.clamp
            @test tot.solves == spp * tot.steps
            haskey(proto, Δt) && @test e ≈ proto[Δt] rtol = 0.1
        end
        order = log(errs[1] / errs[2]) / log(dts[1] / dts[2])
        @printf("  %-6s observed order %.3f\n", integ, order)
        @test order ≈ p atol = 0.2
    end

    # adaptive TR-BDF2: error at tolerance level with far fewer steps than fixed-step runs
    ψa, tota, walla = run_adaptive(rtol=1e-3, atol=1e-4)
    ea = maximum(abs, ψa - ψref)
    ψb, totb, wallb = run_adaptive(rtol=1e-5, atol=1e-6)
    eb = maximum(abs, ψb - ψref)
    for (tol, e, tot, wall) in ((1e-3, ea, tota, walla), (1e-5, eb, totb, wallb))
        @printf("  adaptive rtol = %g, atol = %g: error %.3e  steps %d  rejected %d  solves %d  Newton its %d  %.2f s\n",
                tol, tol / 10, e, tot.steps, tot.rejected, tot.solves, tot.newton_its, wall)
        @test !tot.clamp
    end
    @test ea < 2e-3                            # ≈ rtol
    @test tota.steps <= 15                     # Euler needs 100 steps for 2.7e-3
    @test eb < 1e-4
    @test totb.steps <= 50
    @test eb < ea / 10                         # error decreases with the tolerance

    # with a loose tolerance and dtmax = 0.25 the adaptive run equals fixed TR-BDF2 with Δt = 0.25
    ψc, totc, _ = run_adaptive(rtol=1.0, atol=1.0, dtmax=0.25, Δt0=0.25)
    ψf, totf, _ = run_fixed(:trbdf2, 0.25)
    @test totc.steps == 8 && totc.rejected == 0 && totc.solves == totf.solves
    @test ψc ≈ ψf rtol = 1e-12
end

@testset "adaptive: output times are hit exactly" begin
    st = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    run = simulate(st, 0.6; saveat=0.1)
    @test [s.t for s in run.snapshots] == collect(0.0:0.1:0.6)
    @test [s.step for s in run.snapshots] == sort([s.step for s in run.snapshots])
    @test run.snapshots[end].ψ == st.ψ

    st = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    run = simulate(st, 0.5; saveat=[0.3, 0.05, 0.13, 0.3, 0.9], Δt0=0.2)
    @test [s.t for s in run.snapshots] == [0.0, 0.05, 0.13, 0.3, 0.5]

    # every accepted step stored without saveat; the callback can stop the run
    st = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    run = simulate(st, 1.0; callback=(st, s) -> st.step < 3)
    @test length(run.snapshots) == 4 && [s.step for s in run.snapshots] == 0:3
    @test all(s -> s.stats.solves >= 2, run.snapshots[2:end])
    @test sum(s.stats.dt for s in run.snapshots[2:end]) ≈ st.t

    # wrong entry points
    @test_throws ArgumentError simulate(st, 2, 0.1)
    st_h = SimState(Mesh(X2, T2), X2, PSI2; opts=Options(integrator=:heun))
    @test_throws ArgumentError simulate(st_h, 1.0)
    @test_throws ArgumentError adaptive_step!(st_h, 0.1, VolumeSchedule(st_h.V0))
end

@testset "adaptive: V0 sawtooth, steps end exactly at resets" begin
    grad = 1.0
    period = 0.25                              # V0thresh − V0rest
    for stage_V0 in (:start, :stage)
        st = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
        r = st.V0
        sched = VolumeSchedule(r; V0grad=grad, V0thresh=r + period)
        tot = Totals()
        run = simulate(st, 0.6; schedule=sched, callback=tot, stage_V0=stage_V0)
        snaps = run.snapshots
        ts = [s.t for s in snaps]
        for tr in (0.25, 0.5)
            i = findfirst(t -> abs(t - tr) <= 1e-12, ts)
            @test i !== nothing
            i === nothing && continue
            # the step that ends at the reset used V0 < V0thresh; the next one starts at V0rest
            # and first re-equilibrates x for the new V0 (one extra solve)
            @test snaps[i+1].V0 ≈ (stage_V0 === :start ? r : r + grad * snaps[i+1].stats.dt) rtol = 1e-14
            @test snaps[i+1].stats.solves == 3 + 2 * snaps[i+1].stats.rejected
        end
        # continuous-time sawtooth: V0(t) = V0rest + V0grad·(t − t_reset)
        sawtooth(t) = r + grad * mod(t + 1e-12, period)
        for s in snaps[2:end]
            tV0 = stage_V0 === :start ? s.t - s.stats.dt : s.t   # time at which V0 was taken
            expected = stage_V0 === :stage && abs(mod(s.t + 1e-12, period)) < 1e-9 ? r + period :
                       sawtooth(tV0)
            @test s.V0 ≈ expected atol = 1e-9
            @test s.V0 <= r + period + 1e-12
        end
        @test st.t == 0.6
        @printf("  V0 sawtooth (162 nodes, stage_V0 = :%s): %d steps, %d rejected, %d solves\n",
                stage_V0, tot.steps, tot.rejected, tot.solves)
    end

    # output time coinciding with a reset: no sliver steps
    st = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    r = st.V0
    sched = VolumeSchedule(r; V0grad=grad, V0thresh=r + period)
    run = simulate(st, 0.5; schedule=sched, saveat=0.125)
    @test [s.t for s in run.snapshots] == collect(0.0:0.125:0.5)
    st2 = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    run2 = simulate(st2, 0.5; schedule=sched)
    @test minimum(s.stats.dt for s in run2.snapshots[2:end]) > 1e-3
    @test count(s -> abs(mod(s.t + 1e-12, period)) < 1e-9, run2.snapshots[2:end]) == 2
    @test st2.V0 == r                          # reset at t = 0.5 = tend
    # fast sawtooth (V0grad = 20, reference default V0thresh = V0rest + 0.5): resets at
    # t = 0.025, 0.05 coincide with output times
    st3 = equilibrated_state(X2, T2, PSI2; opts=Options(integrator=:trbdf2, adaptive=true))
    sched3 = VolumeSchedule(st3.V0; V0grad=20.0)
    tot = Totals()
    run3 = simulate(st3, 0.05; schedule=sched3, saveat=0.0125, callback=tot)
    @test [s.t for s in run3.snapshots] == collect(0.0:0.0125:0.05)
    @test st3.V0 == r
    @test tot.steps <= 20
    @test all(s -> s.V0 < sched3.V0thresh, run3.snapshots)
end

@testset "adaptive: dtmin and restore on failure" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:monopole, X, tris)
    st = equilibrated_state(X, tris, ψ0; opts=Options(integrator=:trbdf2, adaptive=true,
                                                      rtol=1e-14, atol=1e-14, dtmin=1e-3))
    x0, ψc = copy(st.x), copy(st.ψ)
    @test_throws ErrorException adaptive_step!(st, 0.1, VolumeSchedule(st.V0))
    @test st.x == x0 && st.ψ == ψc && st.t == 0 && st.step == 0
    # dtmax bounds the step; the returned proposal is bounded as well
    st = equilibrated_state(X, tris, ψ0; opts=Options(integrator=:trbdf2, adaptive=true, dtmax=0.05))
    s, hnext = adaptive_step!(st, 1.0, VolumeSchedule(st.V0); ws=IntegratorWork(st))
    @test s.dt == 0.05 && hnext <= 0.05 && st.t == 0.05
    # tstop truncation
    s, hnext = adaptive_step!(st, 0.05, VolumeSchedule(st.V0); tstop=0.07)
    @test st.t == 0.07 && s.dt ≈ 0.02
    @test_throws ArgumentError adaptive_step!(st, 0.05, VolumeSchedule(st.V0; V0grad=1.0, V0thresh=st.V0))
    @test_throws ArgumentError adaptive_step!(st, 0.05, VolumeSchedule(st.V0); tstop=st.t)
end

@testset "fixed steps: reference V0 rule for all integrators" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:monopole, X, tris)
    for integ in (:heun, :trbdf2)
        run = run_simulation(X, tris, ψ0, 4, 0.05; V0grad=10.0,
                             opts=Options(integrator=integ, clamp=false))
        r = run.schedule.V0rest
        @test [s.step for s in run.snapshots] == 0:4
        @test [s.t for s in run.snapshots] ≈ 0.05 .* (0:4)
        @test [s.V0 for s in run.snapshots[2:end]] ≈ [r, r + 0.5, r + 1.0, r]
        @test all(s -> s.stats.solves == 2, run.snapshots[2:end])
    end
end

@testset "clamp: applied per stage, reported, warned once per run" begin
    X, tris = icosphere(1)
    ψ0 = fill(0.95, length(tris))
    params = Params(σ0=200.0)                  # strong source: ψ exceeds 1 without the clamp
    for integ in (:heun, :trbdf2)
        st = equilibrated_state(X, tris, ψ0; params=params, opts=Options(integrator=integ))
        tot = Totals()
        run = @test_logs (:warn, r"clamp") simulate(st, 3, 0.1; callback=tot)
        @test tot.clamp && all(s -> s.stats.clamp_active, run.snapshots[2:end])
        @test all(s -> all(0 .<= s.ψ .<= 1), run.snapshots)
        # TR-BDF2 re-equilibrates x after clamping the final stage
        integ === :trbdf2 && @test all(s -> s.stats.solves == 3, run.snapshots[2:end])
        stn = equilibrated_state(X, tris, ψ0; params=params, opts=Options(integrator=integ, clamp=false))
        totn = Totals()
        @test_logs simulate(stn, 3, 0.1; callback=totn)
        @test !totn.clamp && maximum(stn.ψ) > 1
    end
end

end # module
