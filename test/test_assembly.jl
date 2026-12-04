# Sparsity pattern and global assembly of energy, gradient and Hessian (src/assembly.jl).
module TestAssembly

using HydraFast
using HydraFast: gather, dofs, stretch_energy, assemble!, assemble_gradient!, element_volume
using Test, LinearAlgebra, SparseArrays, StaticArrays, ForwardDiff, Random

# ---------------------------------------------------------------------------------------------
# Test meshes (built inline so this file does not depend on src/mesh.jl generators)
# ---------------------------------------------------------------------------------------------

# Icosahedron refined by `level` midpoint subdivisions, nodes projected to the unit sphere
# (same construction as prototype/scale.jl). Returns (N×3 nodes, triangles).
function test_icosphere(level::Integer)
    t = (1 + sqrt(5)) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
         [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    V = [normalize(Float64.(v)) for v in V]
    F = [[1, 12, 6], [1, 6, 2], [1, 2, 8], [1, 8, 11], [1, 11, 12], [2, 6, 10], [6, 12, 5],
         [12, 11, 3], [11, 8, 7], [8, 2, 9], [4, 10, 5], [4, 5, 3], [4, 3, 7], [4, 7, 9],
         [4, 9, 10], [5, 10, 6], [3, 5, 12], [7, 3, 11], [9, 7, 8], [10, 9, 2]]
    for _ in 1:level
        cache = Dict{Tuple{Int,Int},Int}()
        F2 = Vector{Vector{Int}}()
        mid(a, b) = get!(cache, minmax(a, b)) do
            push!(V, normalize((V[a] + V[b]) / 2))
            length(V)
        end
        for f in F
            a, b, c = f
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            append!(F2, [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        end
        F = F2
    end
    return permutedims(reduce(hcat, V)), F
end

# ---------------------------------------------------------------------------------------------
# Reference total energy E(x) = Σ_k G_k(W_k) + η/2 (V0 − V)², written independently of the
# assembly code (only `element_energy`, which is tested against Hydra_General, is shared).
# ---------------------------------------------------------------------------------------------
detref(y) = dot(y[SVector(1, 2, 3)], cross(y[SVector(4, 5, 6)], y[SVector(7, 8, 9)]))
volref(::SignedVolume, y) = detref(y) / 6
volref(::AbsVolume, y) = abs(detref(y)) / 6

# Callable with deliberately abstract fields: every test case has the same type, so the
# ForwardDiff tag (which contains the function type) and the expensive nested-dual compilation
# of `element_energy` are shared between the cases.
struct EnergyRef
    mesh::Mesh
    Gk::Any        # (k, w) -> G_k(w)
    vf::Any        # VolumeFormula
    V0::Float64
    η::Float64
end

function (E::EnergyRef)(x::AbstractVector{T}) where {T}
    mesh = E.mesh
    ES = zero(T)
    V = zero(T)
    for k in 1:ntris(mesh)
        y = gather(x, mesh.tris[k])
        ES += E.Gk(k, element_energy(y, mesh.g0inv[k], mesh.A0[k]))::T
        V += volref(E.vf, y)::T
    end
    return ES + E.η / 2 * (E.V0 - V)^2
end

linear_G(κ) = (k, w) -> κ[k] * w
stage_G(a, b, p) = (k, w) -> p.κ0 * w + p.κ1 * exp(-p.β * a[k]) * (1 - exp(-p.β * b[k] * w)) / (p.β * b[k])

relerr(a, b) = maximum(abs, a - b) / max(maximum(abs, b), eps())

function allocations_assembly(asm, mesh, fm, x, c, W)
    a1 = @allocated assemble!(asm, mesh, fm, x, c)
    a2 = @allocated assemble_gradient!(asm, mesh, fm, x)
    a3 = @allocated stretch_energy(fm, mesh, x)
    a4 = @allocated total_volume(asm, mesh, x)
    a5 = @allocated total_volume(SignedVolume(), mesh, x)
    a6 = @allocated face_energies!(W, mesh, x)
    return (a1, a2, a3, a4, a5, a6)
end

# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

const X1, F1 = test_icosphere(1)          # 42 nodes, 80 faces
const MESH1 = Mesh(X1, F1)

# perturbed, inflated configuration (still star-shaped)
function perturbed_x(mesh, rng; scale=1.15, amp=0.03)
    return scale .* mesh.X0 .+ amp .* randn(rng, length(mesh.X0))
end

@testset "Assembler and sparsity pattern" begin
    for level in (0, 1, 2)
        X, F = test_icosphere(level)
        mesh = Mesh(X, F)
        N, M = nnodes(mesh), ntris(mesh)
        @test (N, M) == (10 * 4^level + 2, 20 * 4^level)
        asm = Assembler(mesh)
        @test isconcretetype(typeof(asm))
        @test all(isconcretetype, fieldtypes(typeof(asm)))
        @test asm.backend === AnalyticElements() && asm.vformula === SignedVolume() && asm.ntasks == 1
        S = asm.S
        n = 3N
        @test size(S) == (n, n)
        @test length(asm.g) == n && length(asm.gV) == n
        @test length(asm.pos) == 81M
        @test all(iszero, nonzeros(S))
        # closed manifold mesh: each node couples to itself and its neighbours (E = 3M/2 edges)
        @test nnz(S) == 9 * (N + 2 * (3M ÷ 2))
        # symmetric pattern
        P = copy(S)
        fill!(nonzeros(P), 1.0)
        @test P == sparse(transpose(P))
        # pos maps every element entry (a, b) of face k to (row, col) = (dofs[a], dofs[b])
        rows = rowvals(S)
        col = zeros(Int, nnz(S))
        for j in 1:n, p in nzrange(S, j)
            col[p] = j
        end
        ok = true
        for k in 1:M
            d = dofs(mesh.tris[k])
            for b in 1:9, a in 1:9
                p = asm.pos[81(k-1)+9(b-1)+a]
                ok &= rows[p] == d[a] && col[p] == d[b]
            end
        end
        @test ok
        # every stored entry belongs to some element (no spurious entries)
        @test sort!(unique(asm.pos)) == 1:nnz(S)
    end
    @test Assembler(MESH1; ntasks=3).ntasks == 3
    @test Assembler(MESH1; vformula=AbsVolume()).vformula === AbsVolume()
    @test_throws ArgumentError Assembler(MESH1; ntasks=0)
end

@testset "energies and volume" begin
    rng = Xoshiro(42)
    mesh = MESH1
    M = ntris(mesh)
    x = perturbed_x(mesh, rng)
    W = face_energies!(zeros(M), mesh, x)
    for k in 1:M
        @test W[k] == element_energy(gather(x, mesh.tris[k]), mesh.g0inv[k], mesh.A0[k])
    end
    @test all(>(0), W)
    @test all(w -> abs(w) < 1e-25, face_energies!(zeros(M), mesh, mesh.X0))
    κ = 5 .+ 50 .* rand(rng, M)
    @test stretch_energy(LinearFaces(κ), mesh, x) ≈ dot(κ, W) rtol = 1e-14
    p = Params()
    a = 0.5 .* rand(rng, M)
    b = 0.01 .+ 0.3 .* rand(rng, M)
    Gs = stage_G(a, b, p)
    @test stretch_energy(StageFaces(a, b, p), mesh, x) ≈ sum(Gs(k, W[k]) for k in 1:M) rtol = 1e-13
    # volume: signed == abs for a star-shaped surface; positive with the oriented triangles
    Vs = total_volume(SignedVolume(), mesh, x)
    Va = total_volume(AbsVolume(), mesh, x)
    @test Vs > 0
    @test Va ≈ Vs rtol = 1e-14
    @test total_volume(Assembler(mesh), mesh, x) == Vs
    @test total_volume(Assembler(mesh; vformula=AbsVolume()), mesh, x) == Va
    @test Vs ≈ sum(volref(SignedVolume(), gather(x, t)) for t in mesh.tris) rtol = 1e-14
    # the unit icosphere's discrete volume is below 4π/3
    @test 0.8 * 4π / 3 < total_volume(SignedVolume(), mesh, mesh.X0) < 4π / 3
    # rigid motion: stretch energy and signed volume unchanged
    Q = Matrix(qr(randn(rng, 3, 3)).Q)
    det(Q) < 0 && (Q[:, 1] .*= -1)
    t = randn(rng, 3)
    xr = vec((Q * reshape(x, 3, :)) .+ t)
    @test stretch_energy(LinearFaces(κ), mesh, xr) ≈ stretch_energy(LinearFaces(κ), mesh, x) rtol = 1e-12
    @test total_volume(SignedVolume(), mesh, xr) ≈ Vs rtol = 1e-12
    # generic element type (used by AD of the total energy)
    @test ForwardDiff.gradient(z -> stretch_energy(LinearFaces(κ), mesh, z), x) isa Vector{Float64}
    @test_throws DimensionMismatch stretch_energy(LinearFaces(κ), mesh, x[1:end-1])
    @test_throws DimensionMismatch total_volume(SignedVolume(), mesh, x[1:end-1])
    @test_throws DimensionMismatch assemble!(Assembler(mesh), mesh, LinearFaces(κ), x[1:end-1], 0.0)
    @test_throws DimensionMismatch stretch_energy(LinearFaces(κ[1:end-1]), mesh, x)
    @test_throws DimensionMismatch assemble_gradient!(Assembler(mesh), mesh, StageFaces(a, b[1:end-1], p), x)
    @test_throws DimensionMismatch assemble!(Assembler(mesh), mesh, StageFaces(a[1:end-1], b, p), x, 0.0)
end

@testset "global gradient and Hessian vs ForwardDiff ($name, $(nameof(typeof(vf))))" for
    (name, vf) in (("LinearFaces", SignedVolume()), ("StageFaces", SignedVolume()),
                   ("LinearFaces", AbsVolume()))
    rng = Xoshiro(name == "LinearFaces" ? 1 : 2)
    mesh = MESH1
    M = ntris(mesh)
    p = Params()
    η = p.η
    x = perturbed_x(mesh, rng)
    if name == "LinearFaces"
        κ = kappa.(Ref(p), rand(rng, M))
        fm = LinearFaces(κ)
        Gk = linear_G(κ)
    else
        a = 0.6 .* rand(rng, M)
        b = 0.05 .+ 0.5 .* rand(rng, M)
        fm = StageFaces(a, b, p)
        Gk = stage_G(a, b, p)
    end
    asm = Assembler(mesh; vformula=vf)
    V = total_volume(asm, mesh, x)
    V0 = 1.3 * V                                    # penalty active: c ≠ 0
    c = η * (V0 - V)
    EG, V2 = assemble!(asm, mesh, fm, x, c)
    @test V2 ≈ V rtol = 1e-14
    @test EG ≈ stretch_energy(fm, mesh, x) rtol = 1e-14

    Eref = EnergyRef(mesh, Gk, vf, V0, η)
    @test EG + η / 2 * (V0 - V2)^2 ≈ Eref(x) rtol = 1e-13

    g = asm.g .- c .* asm.gV                        # ∇E = ∇ΣG − η(V0 − V)∇V
    gref = ForwardDiff.gradient(Eref, x)
    @test relerr(g, gref) <= 1e-12

    H = Matrix(asm.S) .+ η .* (asm.gV * asm.gV')    # + rank-one volume term
    Href = ForwardDiff.hessian(Eref, x)
    @test relerr(H, Href) <= 1e-12
    @test issymmetric(asm.S) || relerr(Matrix(asm.S), Matrix(asm.S)') <= 1e-14

    # volume gradient alone
    @test relerr(asm.gV, ForwardDiff.gradient(z -> sum(volref(vf, gather(z, t)) for t in mesh.tris), x)) <= 1e-13

    # gradient-only assembly gives the same results
    g_s, gV_s = copy(asm.g), copy(asm.gV)
    EG3, V3 = assemble_gradient!(asm, mesh, fm, x)
    @test EG3 ≈ EG rtol = 1e-15
    @test V3 ≈ V2 rtol = 1e-15
    @test asm.g ≈ g_s rtol = 1e-15
    @test asm.gV ≈ gV_s rtol = 1e-15

    # buffers are overwritten, not accumulated
    assemble!(asm, mesh, fm, x, c)
    @test Matrix(asm.S) .+ η .* (asm.gV * asm.gV') ≈ H rtol = 1e-15
    @test asm.g ≈ g_s rtol = 1e-15
end

@testset "assembly does not allocate" begin
    rng = Xoshiro(9)
    mesh = MESH1
    M = ntris(mesh)
    x = perturbed_x(mesh, rng)
    W = zeros(M)
    p = Params()
    fms = (LinearFaces(kappa.(Ref(p), rand(rng, M))),
           StageFaces(0.5 .* rand(rng, M), 0.1 .+ rand(rng, M), p))
    for fm in fms, vf in (SignedVolume(), AbsVolume())
        asm = Assembler(mesh; vformula=vf)
        allocations_assembly(asm, mesh, fm, x, 1.7, W)        # warm-up
        @test allocations_assembly(asm, mesh, fm, x, 1.7, W) == (0, 0, 0, 0, 0, 0)
    end
end

end # module TestAssembly
