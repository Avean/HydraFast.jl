# M6.2: exact volume constraint (`volume = :constraint`) with a Lagrange multiplier.
module TestConstraint

using HydraFast
using HydraFast: total_volume, assemble_gradient!, SignedVolume
using Test, LinearAlgebra

# Rigid alignment of B onto A (both N×3).
function kabsch_align(A::AbstractMatrix, B::AbstractMatrix)
    ca = sum(A, dims=1) / size(A, 1)
    cb = sum(B, dims=1) / size(B, 1)
    U, _, V = svd((B .- cb)' * (A .- ca))
    R = V * Diagonal([1.0, 1.0, sign(det(V * U'))]) * U'
    return (R * (B .- cb)')' .+ ca
end
posdiff(xa, xb) = (A = x_to_nodes(xa); maximum(abs, kabsch_align(A, x_to_nodes(xb)) - A))

const X3, F3 = icosphere(3)
const MESH3 = Mesh(X3, F3)
const PSI3 = initial_psi(:monopole, X3, F3)

volume(st) = total_volume(SignedVolume(), st.mesh, st.x)

@testset "constrained equilibrium: V = V0, KKT conditions" begin
    sols = Dict{Symbol,Any}()
    for newton in (:full, :chord)
        st = SimState(MESH3, X3, PSI3; opts=Options(volume=:constraint, newton=newton))
        stats = solve_equilibrium!(st, PSI3, st.V0)
        @test abs(volume(st) - st.V0) <= 1e-8 * st.V0
        # stationarity of the Lagrangian: ∇ΣG − p∇V = 0
        asm = st.solver.asm
        assemble_gradient!(asm, MESH3, LinearFaces(kappa.(Ref(st.params), PSI3)), st.x)
        @test maximum(abs, asm.g .- st.p .* asm.gV) < 1e-8
        @test st.p > 0                                    # inflated shell: positive pressure
        @test stats.residual < 1e-8
        newton === :full && @test stats.iterations <= 12  # Newton on (x, p): quadratic
        newton === :chord && @test stats.chord_steps > 0
        # warm second solve with a slightly larger V0
        st2 = deepcopy(st)
        s2 = solve_equilibrium!(st2, PSI3, st.V0 + 0.02)
        @test abs(volume(st2) - (st.V0 + 0.02)) <= 1e-8 * st.V0
        @test s2.iterations <= 6
        @test st2.p > st.p
        sols[newton] = st
    end
    @test posdiff(sols[:full].x, sols[:chord].x) < 1e-7
    @test sols[:chord].p ≈ sols[:full].p rtol = 1e-8
end

@testset "penalty → constraint as η → ∞" begin
    stc = SimState(MESH3, X3, PSI3; opts=Options(volume=:constraint))
    solve_equilibrium!(stc, PSI3, stc.V0)
    dp = Float64[]
    dx = Float64[]
    for η in (1e2, 1e4, 1e6)
        stp = SimState(MESH3, X3, PSI3; params=Params(η=η))
        solve_equilibrium!(stp, PSI3, stp.V0)
        push!(dp, abs(η * (stp.V0 - volume(stp)) - stc.p))   # penalty pressure vs multiplier
        push!(dx, posdiff(stc.x, stp.x))
    end
    @test all(dp[2:end] .< dp[1:end-1] ./ 50)                 # O(1/η)
    @test all(dx[2:end] .< dx[1:end-1] ./ 50)
    @test dx[end] < 1e-4
end

@testset "time stepping keeps V = V0 (the penalty leaves V ≈ 3% below)" begin
    for integ in (:euler, :heun, :trbdf2)
        opts = Options(volume=:constraint, integrator=integ)
        r = run_simulation(X3, F3, PSI3, 5, 0.02; opts=opts)
        @test all(abs(s.V - s.V0) <= 1e-8 * s.V0 for s in r.snapshots[2:end])
    end
    rp = run_simulation(X3, F3, PSI3, 5, 0.02)
    @test -0.04 < rp.snapshots[end].V / rp.snapshots[end].V0 - 1 < -0.02
    # V0 sawtooth with a reset (threshold reached after 25 steps), chord Newton
    opts = Options(volume=:constraint, newton=:chord)
    r = run_simulation(X3, F3, PSI3, 30, 0.02; V0grad=1.0, opts=opts)
    V0s = [s.V0 for s in r.snapshots]
    @test any(diff(V0s) .< 0)                                 # a reset happened
    @test all(abs(s.V - s.V0) <= 1e-8 * s.V0 for s in r.snapshots[2:end])
    # adaptive TR-BDF2
    st = SimState(MESH3, X3, PSI3; opts=Options(volume=:constraint, integrator=:trbdf2, adaptive=true))
    r = simulate(st, 1.0)
    @test all(abs(s.V - s.V0) <= 1e-8 * s.V0 for s in r.snapshots[2:end])
end

end # module TestConstraint
