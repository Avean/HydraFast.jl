# M3: time integrators — Heun and TR-BDF2 with fixed Δt.
module TestIntegrators

using HydraFast
using HydraFast: IntegratorWork, TRBDF2_γ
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
