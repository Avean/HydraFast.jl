# Chord (modified) Newton (M2): same equilibria as full Newton, factorisation kept across
# solves and steps, refactorisation after a V0 reset, legacy reference with newton = :chord.
module TestChord

using HydraFast
using HydraFast: invalidate_factorization!
using Test, LinearAlgebra, JLD2, Random

const DATADIR = joinpath(@__DIR__, "data")

# Rigid alignment of B onto A (both N×3).
function kabsch_align(A::AbstractMatrix, B::AbstractMatrix)
    ca = sum(A, dims=1) / size(A, 1)
    cb = sum(B, dims=1) / size(B, 1)
    U, _, V = svd((B .- cb)' * (A .- ca))
    R = V * Diagonal([1.0, 1.0, sign(det(V * U'))]) * U'
    return (R * (B .- cb)')' .+ ca
end
posdiff(xa, xb) = (A = x_to_nodes(xa); maximum(abs, kabsch_align(A, x_to_nodes(xb)) - A))

const X2, F2 = icosphere(2)
const MESH2 = Mesh(X2, F2)
const PSI2 = initial_psi(:monopole, X2, F2)

@testset "chord solve == full Newton solve" begin
    mesh = MESH2
    for (V0fac, pert) in ((1.0, 0.0), (1.1, 0.0), (1.0, 0.02))
        sf = SimState(mesh, X2, PSI2; opts=Options(newton=:full))
        sc = SimState(mesh, X2, PSI2; opts=Options(newton=:chord))
        V0 = V0fac * sf.V0
        if pert > 0
            x0 = sf.x .+ pert .* randn(Xoshiro(3), length(sf.x))
            sf.x .= x0
            sc.x .= x0
        end
        rf = solve_equilibrium!(sf, PSI2, V0)
        rc = solve_equilibrium!(sc, PSI2, V0)
        @test rf.residual < 1e-8 && rc.residual < 1e-8
        Ef = total_energy(sf, PSI2, V0)
        Ec = total_energy(sc, PSI2, V0)
        @test abs(Ec - Ef) <= 1e-10 * abs(Ef)
        @test posdiff(sf.x, sc.x) <= 1e-6
        # a second, perturbed solve reuses the factorisation (no Hessian at the start)
        ψ2 = PSI2 .+ 0.01 .* rand(Xoshiro(4), length(PSI2))
        rf = solve_equilibrium!(sf, ψ2, V0)
        rc = solve_equilibrium!(sc, ψ2, V0)
        @test rc.residual < 1e-8
        @test rc.chord_steps ≥ 1
        @test abs(total_energy(sc, ψ2, V0) - total_energy(sf, ψ2, V0)) <= 1e-10 * abs(total_energy(sf, ψ2, V0))
        @test posdiff(sf.x, sc.x) <= 1e-6
    end
end

@testset "chord with stage face models (consecutive different models)" begin
    mesh = MESH2
    p = Params()
    M = ntris(mesh)
    sf = SimState(mesh, X2, PSI2; opts=Options(newton=:full))
    sc = SimState(mesh, X2, PSI2; opts=Options(newton=:chord))
    solve_equilibrium!(sf, PSI2, sf.V0)
    solve_equilibrium!(sc, PSI2, sc.V0)
    for (a, b) in ((PSI2, fill(0.05, M)), (0.9 .* PSI2, fill(0.2, M)))
        fm = StageFaces(a, b, p)
        rf = solve_equilibrium!(sf, fm, sf.V0)
        rc = solve_equilibrium!(sc, fm, sc.V0)
        @test rc.residual < 1e-8
        Ef = total_energy(sf, fm, sf.V0)
        @test abs(total_energy(sc, fm, sc.V0) - Ef) <= 1e-10 * abs(Ef)
        @test posdiff(sf.x, sc.x) <= 1e-6
    end
end

@testset "chord trajectory == full Newton trajectory; factorisation reuse" begin
    T = 8
    rf = run_simulation(X2, F2, PSI2, T, 0.02; opts=Options(newton=:full))
    rc = run_simulation(X2, F2, PSI2, T, 0.02; opts=Options(newton=:chord))
    st = SimState(MESH2, X2, PSI2)
    for (a, b) in zip(rf.snapshots, rc.snapshots)
        @test posdiff(a.x, b.x) <= 1e-6
        @test maximum(abs, a.ψ - b.ψ) <= 1e-8
        Ea = total_energy(st, a.ψ, a.V0, a.x)
        @test abs(total_energy(st, b.ψ, b.V0, b.x) - Ea) <= 1e-10 * abs(Ea)
    end
    ff = [s.stats.factorizations for s in rf.snapshots[3:end]]
    fc = [s.stats.factorizations for s in rc.snapshots[3:end]]
    @test all(≥(1), ff)                    # full Newton: at least one per step
    @test sum(fc) <= 2                     # chord: the factorisation is kept across steps
    @test count(iszero, fc) >= length(fc) - 2
    @test all(s -> s.stats.newton_its <= 8, rc.snapshots[3:end])
end

@testset "refactorisation after a V0 reset and after invalidate_factorization!" begin
    st = SimState(MESH2, X2, PSI2; opts=Options(newton=:chord))
    V0 = st.V0
    s = solve_equilibrium!(st, PSI2, V0)
    @test s.factorizations ≥ 1 && st.solver.factor_valid
    s = solve_equilibrium!(st, PSI2, V0)            # converged already
    @test s.iterations == 0 && s.factorizations == 0
    s = solve_equilibrium!(st, PSI2, V0 + 1e-4)     # V0 grows: chord steps only
    @test s.factorizations == 0 && s.iterations ≥ 1 && s.residual < 1e-8
    s = solve_equilibrium!(st, PSI2, V0)            # V0 decreased (sawtooth reset): refactor
    @test s.factorizations ≥ 1 && s.hessians ≥ 1 && s.residual < 1e-8
    s = solve_equilibrium!(st, PSI2, V0 + 1e-4)
    @test s.factorizations == 0
    invalidate_factorization!(st)
    @test !st.solver.factor_valid
    s = solve_equilibrium!(st, PSI2, V0 + 2e-4)
    @test s.factorizations ≥ 1 && s.residual < 1e-8
    # sawtooth run: the step after the reset refactorises
    st = SimState(MESH2, X2, PSI2; opts=Options(newton=:chord))
    sched = VolumeSchedule(st.V0; V0grad=5.0, V0thresh=st.V0 + 0.15)
    stats = [step!(st, 0.02, sched) for _ in 1:6]   # V0: r, r+0.1, r+0.2 (> thresh), r, …
    @test stats[4].factorizations ≥ 1
end

# Legacy reference (Hydra_General) with chord Newton: same tolerances as test_legacy.jl.
@testset "legacy reference with newton = :chord" begin
    ref = JLD2.load(joinpath(DATADIR, "ref_IC_Even81.jld2"))
    X0, tris, ψ0 = ref["X0"], ref["tris"], ref["psi_monopole"]
    for (prefix, V0grad) in (("traj", 0.0), ("saw", get(ref, "saw_V0grad", 0.0)))
        haskey(ref, "$(prefix)_X") || continue
        Xs, ψs = ref["$(prefix)_X"], ref["$(prefix)_psi"]
        T = length(Xs) - 1
        run = run_simulation(X0, tris, ψ0, T, 0.02; V0grad=V0grad, opts=Options(newton=:chord))
        for n in 1:T
            snap = run.snapshots[n+1]
            @test maximum(abs, kabsch_align(Xs[n+1], x_to_nodes(snap.x)) - Xs[n+1]) <= 1e-6
            @test maximum(abs, snap.ψ - ψs[n+1]) <= 1e-8
        end
    end
end

end # module TestChord
