# Element energy, volume and their derivatives (src/elements.jl).
module TestElements

using HydraFast
using HydraFast: element_volume, gather
using Test, LinearAlgebra, StaticArrays, ForwardDiff, Random

# ---------------------------------------------------------------------------------------------
# Oracle: Hydra_General's stretching energy, ported verbatim (modulo names) from
# src/hydra_3d_stretch_energy.jl of the reference repository.
# ---------------------------------------------------------------------------------------------
function ref_Area(Tri::Matrix{Float64})
    @assert size(Tri) == (3, 2)
    v1 = Tri[2, :] - Tri[1, :]
    v2 = Tri[3, :] - Tri[1, :]
    return norm(cross([v1; 0.0], [v2; 0.0])) / 2
end

function ref_MakeD(Tri::Matrix{T}) where {T<:Real}
    @assert size(Tri) == (3, 2)
    return [Tri[2, 1]-Tri[1, 1] Tri[3, 1]-Tri[1, 1];
            Tri[2, 2]-Tri[1, 2] Tri[3, 2]-Tri[1, 2]]
end

function ref_MakeG(T0::Matrix{Float64}, T1::Matrix{T}) where {T<:Real}
    Fmat = ref_MakeD(T1) * inv(ref_MakeD(T0))
    return (transpose(Fmat) * Fmat - I) / 2
end

function ref_TriTo2D(Tri::Matrix{T})::Matrix{T} where {T<:Real}
    @assert size(Tri) == (3, 3)
    AB, AC = Tri[2, :] - Tri[1, :], Tri[3, :] - Tri[1, :]
    temp = dot(AB, AC) / norm(AB) / norm(AC)
    θA = temp >= 1 ? acos(1.0) : acos(temp)
    return [0.0 0.0;
            norm(AB) 0.0;
            norm(AC)*cos(θA) norm(AC)*sin(θA)]
end

function ref_StretchEnergy(T0::Matrix{Float64}, T1::Matrix{T})::T where {T<:Real}
    T02D, T12D = ref_TriTo2D(T0), ref_TriTo2D(T1)
    G = ref_MakeG(T02D, T12D)
    return ref_Area(T02D) * (tr(G^2) + tr(G)^2)
end

# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

# Triangle as 3×3 node matrix (rows = nodes) → element vector [x1; x2; x3].
tri2y(T::AbstractMatrix) = SVector{9,Float64}(T[1, 1], T[1, 2], T[1, 3], T[2, 1], T[2, 2], T[2, 3],
                                              T[3, 1], T[3, 2], T[3, 3])

# Reference geometry of one triangle, computed the same way as in `Mesh`.
function refgeom(y0::SVector{9,Float64})
    e1 = y0[SVector(4, 5, 6)] - y0[SVector(1, 2, 3)]
    e2 = y0[SVector(7, 8, 9)] - y0[SVector(1, 2, 3)]
    g0 = @SMatrix [dot(e1, e1) dot(e1, e2); dot(e1, e2) dot(e2, e2)]
    return inv(g0), norm(cross(e1, e2)) / 2
end

function random_rotation(rng)
    Q = Matrix(qr(randn(rng, 3, 3)).Q)
    det(Q) < 0 && (Q[:, 1] .*= -1)
    return SMatrix{3,3}(Q)
end

# Apply x ↦ Q x + t to every node of an element vector.
function rigid(y::SVector{9}, Q, t)
    x1 = Q * y[SVector(1, 2, 3)] + t
    x2 = Q * y[SVector(4, 5, 6)] + t
    x3 = Q * y[SVector(7, 8, 9)] + t
    return vcat(x1, x2, x3)
end

# Central finite-difference gradient of a scalar function of an SVector{9}.
function fd_gradient(f, y::SVector{9,Float64}; h=1e-6)
    return SVector{9}(ntuple(i -> begin
        e = SVector{9}(ntuple(j -> j == i ? h : 0.0, 9))
        (f(y + e) - f(y - e)) / (2h)
    end, 9))
end

# Central finite-difference Jacobian of a vector function of an SVector{9} (columns = inputs).
function fd_jacobian(f, y::SVector{9,Float64}; h=1e-6)
    cols = ntuple(i -> begin
        e = SVector{9}(ntuple(j -> j == i ? h : 0.0, 9))
        (f(y + e) - f(y - e)) / (2h)
    end, 9)
    return hcat(cols...)
end

relerr(a, b) = maximum(abs, a - b) / max(maximum(abs, b), eps())

# Octahedron (6 nodes, 8 faces), closed, star-shaped.
function octahedron()
    X = [1.0 0 0; -1 0 0; 0 1 0; 0 -1 0; 0 0 1; 0 0 -1]
    F = [[1, 3, 5], [3, 2, 5], [2, 4, 5], [4, 1, 5], [3, 1, 6], [2, 3, 6], [4, 2, 6], [1, 4, 6]]
    return X, F
end

signed_total(X::AbstractMatrix, tris) =
    sum(element_volume(SignedVolume(), tri2y(X[t, :])) for t in tris)

function allocations_elements(y, g0inv, A0)
    b = ADElements()
    a1 = @allocated element_energy(y, g0inv, A0)
    a2 = @allocated element_grad(b, y, g0inv, A0)
    a3 = @allocated element_hess(b, y, g0inv, A0)
    a4 = @allocated volume_grad(b, SignedVolume(), y)
    a5 = @allocated volume_hess(b, AbsVolume(), y)
    return a1 + a2 + a3 + a4 + a5
end

# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

@testset "element_energy vs reference StretchEnergy" begin
    rng = Xoshiro(20231)
    maxrel = 0.0
    ntested = 0
    for trial in 1:600
        T0 = randn(rng, 3, 3)
        # deformations from small to large, including inflation/compression
        s = (0.02, 0.1, 0.3, 1.0)[mod1(trial, 4)]
        λ = (1.0, 1.5, 0.7)[mod1(trial, 3)]
        T1 = λ .* T0 .+ s .* randn(rng, 3, 3)
        y0, y1 = tri2y(T0), tri2y(T1)
        g0inv, A0 = refgeom(y0)
        # skip badly shaped triangles: the reference acos-based 2D projection loses accuracy
        # there (condition of acos near ±1), which is not what this test is about
        minangle(T) = minimum(1:3) do i
            u = T[mod1(i + 1, 3), :] - T[i, :]
            v = T[mod1(i + 2, 3), :] - T[i, :]
            acos(clamp(dot(u, v) / norm(u) / norm(v), -1, 1))
        end
        (minangle(T0) < deg2rad(10) || minangle(T1) < deg2rad(10)) && continue
        W = element_energy(y1, g0inv, A0)
        Wref = ref_StretchEnergy(T0, T1)
        @test abs(W - Wref) <= 1e-12 * abs(Wref) + 1e-15 * A0
        maxrel = max(maxrel, abs(W - Wref) / abs(Wref))
        ntested += 1
    end
    @test ntested > 300
    @test maxrel <= 1e-12
end

@testset "element_energy properties" begin
    rng = Xoshiro(7)
    for trial in 1:50
        y0 = @SVector randn(rng, 9)
        g0inv, A0 = refgeom(y0)
        # zero at the reference triangle (up to round-off in g·g0⁻¹ − I)
        @test abs(element_energy(y0, g0inv, A0)) <= 1e-24 * A0 * (1 + cond(inv(g0inv)))^2
        # invariant under rigid motions of the reference triangle
        Q = random_rotation(rng)
        t = @SVector randn(rng, 3)
        @test abs(element_energy(rigid(y0, Q, t), g0inv, A0)) <= 1e-20 * A0 * (1 + cond(inv(g0inv)))^2
        # invariant under rigid motions of the deformed triangle
        y1 = y0 + 0.3 * @SVector(randn(rng, 9))
        W = element_energy(y1, g0inv, A0)
        @test element_energy(rigid(y1, Q, t), g0inv, A0) ≈ W rtol = 1e-11
        # uniform stretch by λ: G = (λ²−1)/2·I → W = A0·(3/2)(λ²−1)²
        λ = 0.5 + rand(rng)
        @test element_energy(λ * y0, g0inv, A0) ≈ 1.5 * A0 * (λ^2 - 1)^2 rtol = 1e-10
        # independent of the vertex labelling (same permutation of reference and current)
        p = SVector(4, 5, 6, 7, 8, 9, 1, 2, 3)
        g0inv_p, A0_p = refgeom(y0[p])
        @test element_energy(y1[p], g0inv_p, A0_p) ≈ W rtol = 1e-10
    end
end

@testset "element_volume" begin
    rng = Xoshiro(11)
    for trial in 1:20
        y = @SVector randn(rng, 9)
        D = det([y[1] y[4] y[7]; y[2] y[5] y[8]; y[3] y[6] y[9]])
        @test element_volume(SignedVolume(), y) ≈ D / 6 rtol = 1e-12
        @test element_volume(AbsVolume(), y) ≈ abs(D) / 6 rtol = 1e-12
        # analytic gradient of x1·(x2×x3)/6
        x1, x2, x3 = y[SVector(1, 2, 3)], y[SVector(4, 5, 6)], y[SVector(7, 8, 9)]
        gref = vcat(cross(x2, x3), cross(x3, x1), cross(x1, x2)) / 6
        V, gV = volume_grad(ADElements(), SignedVolume(), y)
        @test V ≈ D / 6 rtol = 1e-12
        @test gV ≈ gref rtol = 1e-12
        Va, gVa = volume_grad(ADElements(), AbsVolume(), y)
        @test Va ≈ abs(D) / 6 rtol = 1e-12
        @test gVa ≈ sign(D) * gref rtol = 1e-12
    end
    # closed mesh: octahedron volume, invariance under rotation and translation
    X, F = octahedron()
    @test signed_total(X, F) ≈ 4 / 3 rtol = 1e-14
    Xp = X .+ 0.1 .* randn(rng, size(X))
    V = signed_total(Xp, F)
    for trial in 1:10
        Q = random_rotation(rng)
        t = 5 * randn(rng, 3)
        Xr = Xp * Q' .+ t'
        @test signed_total(Xr, F) ≈ V rtol = 1e-12
        @test signed_total(Xp .+ t', F) ≈ V rtol = 1e-12
    end
end

@testset "element derivatives vs ForwardDiff and finite differences" begin
    rng = Xoshiro(3)
    b = ADElements()
    for trial in 1:30
        y0 = @SVector randn(rng, 9)
        g0inv, A0 = refgeom(y0)
        y = y0 + 0.4 * @SVector(randn(rng, 9))
        f = z -> element_energy(z, g0inv, A0)

        W1, g1 = element_grad(b, y, g0inv, A0)
        W2, g2, H2 = element_hess(b, y, g0inv, A0)
        @test g1 isa SVector{9,Float64}
        @test H2 isa SMatrix{9,9,Float64,81}
        @test W1 == f(y)
        @test W2 == f(y)
        @test g1 == g2
        # vs ForwardDiff on element_energy directly
        @test relerr(g1, ForwardDiff.gradient(f, y)) <= 1e-13
        @test relerr(H2, ForwardDiff.hessian(f, y)) <= 1e-13
        @test H2 ≈ H2' rtol = 1e-13
        # vs finite differences (independent of AD)
        @test relerr(g1, fd_gradient(f, y)) <= 1e-7
        @test relerr(H2, fd_jacobian(z -> element_grad(b, z, g0inv, A0)[2], y)) <= 1e-7
        # translation invariance of W → gradient sums to zero over the three nodes
        @test norm(g1[SVector(1, 2, 3)] + g1[SVector(4, 5, 6)] + g1[SVector(7, 8, 9)]) <=
              1e-12 * norm(g1)

        for vf in (SignedVolume(), AbsVolume())
            fv = z -> element_volume(vf, z)
            V1, gv1 = volume_grad(b, vf, y)
            V2, gv2, Hv2 = volume_hess(b, vf, y)
            @test V1 == fv(y)
            @test V2 == fv(y)
            @test gv1 == gv2
            @test relerr(gv1, ForwardDiff.gradient(fv, y)) <= 1e-13
            @test relerr(Hv2, ForwardDiff.hessian(fv, y)) <= 1e-13
            @test relerr(gv1, fd_gradient(fv, y)) <= 1e-7
            @test relerr(Hv2, fd_jacobian(z -> volume_grad(b, vf, z)[2], y)) <= 1e-7
        end
    end
end

@testset "element functions do not allocate" begin
    y0 = @SVector randn(Xoshiro(5), 9)
    g0inv, A0 = refgeom(y0)
    y = 1.1 * y0
    allocations_elements(y, g0inv, A0)
    @test allocations_elements(y, g0inv, A0) == 0
end

end # module TestElements
