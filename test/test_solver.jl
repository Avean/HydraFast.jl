# Equilibrium solver, legacy run loop, snapshots and run I/O.
using HydraFast, Test, LinearAlgebra, Random, JLD2

@testset "equilibrium solve" begin
    X, tris = icosphere(2)
    mesh = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    st = SimState(mesh, X, ψ)
    s = solve_equilibrium!(st, ψ, st.V0)
    @test s.residual < 1e-8
    @test s.iterations ≥ 1
    @test s.factorizations ≥ s.iterations
    # warm start from the equilibrium: converged immediately
    s2 = solve_equilibrium!(st, ψ, st.V0)
    @test s2.iterations == 0
    # the penalty leaves V below V0 (soft constraint)
    V = HydraFast.total_volume(st.solver.asm, mesh, st.x)
    @test V < st.V0
    @test V > 0.9st.V0
    # a perturbed start converges to the same energy
    E1 = total_energy(st, ψ, st.V0)
    st.x .+= 1e-3 .* randn(MersenneTwister(1), length(st.x))
    solve_equilibrium!(st, ψ, st.V0)
    @test total_energy(st, ψ, st.V0) ≈ E1 rtol = 1e-10
end

@testset "legacy run loop and sawtooth" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:monopole, X, tris)
    run = run_simulation(X, tris, ψ0, 4, 0.05; V0grad=10.0, V0thresh=nothing)
    @test length(run.snapshots) == 5
    @test [s.step for s in run.snapshots] == 0:4
    @test [s.t for s in run.snapshots] ≈ 0.05 .* (0:4)
    r = run.schedule.V0rest
    # V0 used in step n: r, r+0.5, r+1.0 (> thresh = r+0.5 → reset), r
    @test [s.V0 for s in run.snapshots[2:end]] ≈ [r, r + 0.5, r + 1.0, r]
    @test all(s -> all(0 .<= s.ψ .<= 1), run.snapshots)
    # first step: W = 0 at the reference, so ψ ← (1 − αΔt)ψ
    @test run.snapshots[2].ψ ≈ 0.95 .* ψ0
end

@testset "run I/O round trip" begin
    X, tris = icosphere(1)
    ψ0 = initial_psi(:cosine, X, tris)
    run = run_simulation(X, tris, ψ0, 2, 0.02)
    path = tempname() * ".jld2"
    save_run(path, run)
    r2 = load_run(path)
    @test r2.mesh.tris == run.mesh.tris
    @test r2.mesh.flipped == run.mesh.flipped
    @test r2.params == run.params
    @test r2.opts == run.opts
    @test r2.schedule == run.schedule
    @test length(r2.snapshots) == length(run.snapshots)
    for (a, b) in zip(r2.snapshots, run.snapshots)
        @test a.x == b.x && a.ψ == b.ψ && a.t == b.t && a.V0 == b.V0 && a.stats == b.stats
    end
    # export in the reference layout
    p2 = tempname() * ".jld2"
    export_spheroid(p2, run.snapshots[end], run.mesh)
    s = JLD2.load(p2)["s"]
    @test s.Nodes ≈ x_to_nodes(run.snapshots[end].x)
    @test s.Triangles == [collect(t) for t in tris]
    p3 = tempname() * ".jld2"
    export_simulation(p3, run)
    sim = JLD2.load(p3)["s"]
    @test length(sim.Spherevec) == 3 && sim.tvec ≈ [0, 0.02, 0.04]
    rm.((path, p2, p3))
end
