# Threaded assembly (M2): owner-computes partition; results equal to the serial assembly.
# The multi-task path is exercised even when Julia runs with one thread (the tasks then share
# it); run this file with `julia -t 8` to check it with real parallelism.
module TestThreads

using HydraFast
using HydraFast: assemble!, assemble_gradient!, energy_volume, nparts, TaskPartition, stretch_energy
using Test, LinearAlgebra, SparseArrays, Random

relerr(a, b) = maximum(abs, a - b) / max(maximum(abs, b), eps())

# Rigid alignment of B onto A (both N×3).
function kabsch_align(A::AbstractMatrix, B::AbstractMatrix)
    ca = sum(A, dims=1) / size(A, 1)
    cb = sum(B, dims=1) / size(B, 1)
    U, _, V = svd((B .- cb)' * (A .- ca))
    R = V * Diagonal([1.0, 1.0, sign(det(V * U'))]) * U'
    return (R * (B .- cb)')' .+ ca
end

const X2, F2 = icosphere(2)          # 162 nodes, 320 faces

# Face model that fails on face 7 (error propagation from the tasks).
struct FailingFaces <: HydraFast.FaceModel end
HydraFast.face_G(::FailingFaces, k, w) = k == 7 ? error("face 7") : w
HydraFast.face_dG(::FailingFaces, k, w) = 1.0
HydraFast.face_d2G(::FailingFaces, k, w) = 0.0
const MESH2 = Mesh(X2, F2)

@testset "TaskPartition" begin
    mesh = MESH2
    N, M = nnodes(mesh), ntris(mesh)
    for nt in (1, 2, 3, 7, 8)
        P = TaskPartition(mesh, nt)
        @test P.ntasks == nt
        @test length(P.nodeptr) == nt + 1 && length(P.faceptr) == nt + 1
        @test sort(P.nodes) == 1:N                                   # every node owned once
        @test all(c -> all(==(c), P.owner[P.nodes[P.nodeptr[c]:(P.nodeptr[c+1]-1)]]), 1:nt)
        counts = diff(P.nodeptr)
        @test maximum(counts) - minimum(counts) <= nt                # balanced (RCB, rounding)
        # every (face, local node) pair is handled by exactly the owner of the node, every face
        # is counted (bit 0) exactly once, faces increase within each task
        own = zeros(Int, 3, M)
        ok = true
        for c in 1:nt
            r = P.faceptr[c]:(P.faceptr[c+1]-1)
            ok &= issorted(P.faces[r]; lt=(<))
            for q in r
                k = Int(P.faces[q])
                m = P.mask[q]
                ok &= m != 0
                for l in 1:3
                    if (m >> (l - 1)) & 0x01 == 0x01
                        own[l, k] += 1
                        ok &= P.owner[mesh.tris[k][l]] == c
                    elseif P.owner[mesh.tris[k][l]] == c
                        ok = false
                    end
                end
            end
        end
        @test ok
        @test all(==(1), own)
        @test length(P.partial) >= 8nt
    end
    # parts are compact: with 8 parts, few faces are shared between tasks
    P = TaskPartition(Mesh(icosphere(4)...), 8)
    @test (P.faceptr[end] - 1) / ntris(Mesh(icosphere(4)...)) < 1.2
    # the number of tasks is limited by minfaces (default 256 faces per task)
    @test nparts(Assembler(MESH2; ntasks=8)) == 1
    @test nparts(Assembler(MESH2; ntasks=8, minfaces=40)) == 8
    @test nparts(Assembler(MESH2; ntasks=8, minfaces=100)) == 3
    @test Assembler(MESH2; ntasks=8).ntasks == 8
    @test_throws ArgumentError Assembler(MESH2; ntasks=2, minfaces=0)
end

@testset "threaded assembly == serial (ntasks = $nt)" for nt in (2, 3, 5, 8, 13)
    rng = Xoshiro(nt)
    mesh = MESH2
    M = ntris(mesh)
    p = Params()
    x = 1.15 .* mesh.X0 .+ 0.02 .* randn(rng, length(mesh.X0))
    cases = ((LinearFaces(kappa.(Ref(p), rand(rng, M))), SignedVolume()),
             (StageFaces(0.5 .* rand(rng, M), 0.05 .+ 0.3 .* rand(rng, M), p), SignedVolume()),
             (LinearFaces(kappa.(Ref(p), rand(rng, M))), AbsVolume()))
    for (fm, vf) in cases
        a1 = Assembler(mesh; vformula=vf)
        an = Assembler(mesh; vformula=vf, ntasks=nt, minfaces=1)
        @test nparts(an) == nt
        c = 2.7
        E1, V1 = assemble!(a1, mesh, fm, x, c)
        fill!(an.S.nzval, NaN)                    # buffers are overwritten, not accumulated
        fill!(an.g, NaN)
        fill!(an.gV, NaN)
        En, Vn = assemble!(an, mesh, fm, x, c)
        @test abs(En - E1) <= 1e-12 * abs(E1)
        @test abs(Vn - V1) <= 1e-12 * abs(V1)
        @test relerr(an.S.nzval, a1.S.nzval) <= 1e-12
        @test relerr(an.g, a1.g) <= 1e-12
        @test relerr(an.gV, a1.gV) <= 1e-12
        # owner computes: every entry receives the same terms in the same order -> bitwise equal
        @test an.S.nzval == a1.S.nzval && an.g == a1.g && an.gV == a1.gV
        # gradient-only assembly
        Eg1, Vg1 = assemble_gradient!(a1, mesh, fm, x)
        fill!(an.g, NaN)
        fill!(an.gV, NaN)
        Egn, Vgn = assemble_gradient!(an, mesh, fm, x)
        @test an.g == a1.g && an.gV == a1.gV
        @test abs(Egn - Eg1) <= 1e-12 * abs(Eg1) && abs(Vgn - Vg1) <= 1e-12 * abs(Vg1)
        # all sums of one assembler use the same order: identical values
        @test (Egn, Vgn) == (En, Vn)
        @test energy_volume(an, mesh, fm, x) == (En, Vn)
        @test total_volume(an, mesh, x) == Vn
        @test energy_volume(a1, mesh, fm, x) == (stretch_energy(fm, mesh, x), total_volume(vf, mesh, x))
    end
    # size checks, and errors inside a task propagate (after all tasks finished)
    an = Assembler(mesh; ntasks=nt, minfaces=1)
    @test_throws DimensionMismatch assemble!(an, mesh, LinearFaces(zeros(M - 1)), x, 0.0)
    @test_throws DimensionMismatch assemble_gradient!(an, mesh, LinearFaces(ones(M)), x[1:end-3])
    @test_throws TaskFailedException assemble!(an, mesh, FailingFaces(), x, 0.0)
    @test_throws TaskFailedException assemble_gradient!(an, mesh, FailingFaces(), x)
end

function allocs_threaded(asm, mesh, fm, x)
    a1 = @allocated assemble!(asm, mesh, fm, x, 1.3)
    a2 = @allocated assemble_gradient!(asm, mesh, fm, x)
    a3 = @allocated energy_volume(asm, mesh, fm, x)
    a4 = @allocated total_volume(asm, mesh, x)
    return (a1, a2, a3, a4)
end

@testset "threaded assembly allocates only the tasks" begin
    mesh = MESH2
    M = ntris(mesh)
    x = 1.1 .* mesh.X0
    fm = LinearFaces(fill(20.0, M))
    for nt in (2, 4, 8)
        asm = Assembler(mesh; ntasks=nt, minfaces=1)
        allocs_threaded(asm, mesh, fm, x)                       # warm-up
        a = allocs_threaded(asm, mesh, fm, x)
        @test all(<=(2000 * nt), a)                             # ≈ 0.8 KB per task
    end
end

@testset "solver with threaded assembly" begin
    mesh = MESH2
    ψ0 = initial_psi(:monopole, X2, F2)
    # Options(threads) sets the number of tasks (at most ntris ÷ 256)
    X3, F3 = icosphere(3)                                        # 1280 faces
    M3 = Mesh(X3, F3)
    ψ3 = zeros(ntris(M3))
    @test nparts(SimState(M3, X3, ψ3; opts=Options(threads=4)).solver.asm) == 4
    @test nparts(SimState(M3, X3, ψ3; opts=Options(threads=8)).solver.asm) == 5
    @test nparts(SimState(M3, X3, ψ3; opts=Options(threads=0)).solver.asm) ==
          min(Threads.nthreads(:default), 5)
    # same trajectory with 1 and 4 tasks (small mesh: tasks forced with minfaces)
    for newton in (:full, :chord)
        opts = Options(newton=newton)
        s1 = SimState(mesh, X2, ψ0; opts=opts)
        s4 = SimState(mesh, X2, ψ0; opts=opts)
        s4.solver = HydraFast.EquilibriumSolver(Assembler(mesh; ntasks=4, minfaces=1,
                                                          backend=HydraFast.element_backend(opts)))
        @test nparts(s4.solver.asm) == 4
        r1 = simulate(s1, 3, 0.02)
        r4 = simulate(s4, 3, 0.02)
        for (a, b) in zip(r1.snapshots, r4.snapshots)
            A = x_to_nodes(a.x)
            @test maximum(abs, kabsch_align(A, x_to_nodes(b.x)) - A) <= 1e-8
            @test maximum(abs, b.ψ - a.ψ) <= 1e-10
        end
        E1 = total_energy(s1, s1.ψ, s1.V0_solved)
        E4 = total_energy(s4, s4.ψ, s4.V0_solved)
        @test abs(E4 - E1) <= 1e-10 * abs(E1)
    end
end

end # module TestThreads
