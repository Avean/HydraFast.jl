# The equilibrium solver does not allocate per time step with chord Newton (TASK.md M4: GC pauses
# make the GUI stutter), and the in-place CHOLMOD path gives the same results.
module TestNoAlloc

using HydraFast
using HydraFast: total_volume, SignedVolume, AbsVolume
using Test, LinearAlgebra

const X3, F3 = icosphere(3)
const MESH3 = Mesh(X3, F3)
const PSI3 = initial_psi(:monopole, X3, F3)

function steps_alloc(opts; n=5)
    st = SimState(MESH3, X3, PSI3; opts=opts)
    ws = IntegratorWork(st)
    sched = VolumeSchedule(st.V0)
    for _ in 1:3
        step!(st, 0.02, sched, ws)
    end
    return (@allocated for _ in 1:n
        step!(st, 0.02, sched, ws)
    end) / n
end

@testset "in-place CHOLMOD path" begin
    st = SimState(MESH3, X3, PSI3)
    @test st.solver.fast                         # SparseArrays internals available (Julia 1.10–1.11)
    # same result as the allocating calls
    a = run_simulation(X3, F3, PSI3, 5, 0.02)
    st2 = SimState(MESH3, X3, PSI3)
    st2.solver.fast = false
    b = simulate(st2, 5, 0.02)
    for (sa, sb) in zip(a.snapshots, b.snapshots)
        @test maximum(abs, sa.x - sb.x) <= 1e-12
        @test maximum(abs, sa.ψ - sb.ψ) <= 1e-14
    end
end

@testset "no allocation per step with chord Newton" begin
    # snapshots are not taken by step!; what remains is O(1) bookkeeping
    @test steps_alloc(Options(newton=:chord)) < 4096
    @test steps_alloc(Options(newton=:chord, volume=:constraint)) < 4096
    @test steps_alloc(Options(newton=:chord, integrator=:heun)) < 4096
    # full Newton (2 factorisations per step): CHOLMOD's workspace of the numeric factorisation
    # remains (≈ 2.5 × the bytes of S per factorisation); the copy of S per factorisation is gone
    # (with it: ≈ 10 × the bytes of S per step)
    bytes_S = 8 * length(SimState(MESH3, X3, PSI3).solver.asm.S.nzval)
    @test steps_alloc(Options()) < 7 * bytes_S
end

@testset "legacy_abs off-centre: chord and constraint converge" begin
    # the origin outside the surface: Σ|det|/6 is not translation invariant, so the solver must
    # not project the right-hand side onto the complement of the rigid motions
    X, tris = icosphere(2)
    mesh = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    V0 = 1.5 * total_volume(SignedVolume(), mesh, mesh.X0)
    for vol in (:penalty, :constraint), newton in (:full, :chord)
        st = SimState(mesh, X, ψ; opts=Options(volume=vol, newton=newton, volume_formula=:legacy_abs))
        @test !st.solver.project
        st.x .= mesh.X0 .+ repeat([1.5, 0.0, 0.0], nnodes(mesh))
        s = solve_equilibrium!(st, ψ, V0)
        @test s.residual < 1e-8
        vol === :constraint && @test abs(total_volume(AbsVolume(), mesh, st.x) - V0) <= 1e-8 * V0
    end
    @test SimState(mesh, X, ψ).solver.project
end

end # module TestNoAlloc
