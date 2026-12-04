# Analytic element derivatives (M5, `AnalyticElements`) against the ForwardDiff backend
# (`ADElements`, the test oracle): element level, global assembly, equilibrium solves.
module TestAnalytic

using HydraFast
using HydraFast: element_volume, gather, assemble!, assemble_gradient!, stretch_energy
using Test, LinearAlgebra, SparseArrays, StaticArrays, Random, JLD2

const AN = AnalyticElements()
const AD = ADElements()
const VFS = (SignedVolume(), AbsVolume())

relerr(a, b) = maximum(abs, a - b) / max(maximum(abs, b), floatmin())

# ---------------------------------------------------------------------------------------------
# Random triangles
# ---------------------------------------------------------------------------------------------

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

# x ↦ Q x + t on every node of an element vector
rigid(y::SVector{9}, Q, t) =
    vcat(Q * y[SVector(1, 2, 3)] + t, Q * y[SVector(4, 5, 6)] + t, Q * y[SVector(7, 8, 9)] + t)

# I₃ ⊗ Q (rotation of all three nodes)
blockrot(Q) = SMatrix{9,9}(cat(Q, Q, Q; dims=(1, 2)))

function minangle(y::SVector{9})
    x = (y[SVector(1, 2, 3)], y[SVector(4, 5, 6)], y[SVector(7, 8, 9)])
    return minimum(1:3) do i
        u = x[mod1(i + 1, 3)] - x[i]
        v = x[mod1(i + 2, 3)] - x[i]
        acos(clamp(dot(u, v) / norm(u) / norm(v), -1, 1))
    end
end

# random triangle with all angles ≥ 15°
function wellshaped(rng)
    while true
        y = @SVector randn(rng, 9)
        minangle(y) >= deg2rad(15) && return y
    end
end

# near-degenerate triangle: x3 at distance δ from the line through x1, x2
function sliver(rng, δ)
    x1 = @SVector randn(rng, 3)
    x2 = @SVector randn(rng, 3)
    n = normalize(cross(x2 - x1, @SVector randn(rng, 3)))
    return vcat(x1, x2, x1 + rand(rng) * (x2 - x1) + δ * n)
end

# Test cases (name, y, g0inv, A0). Reference triangles are well shaped unless the name says
# otherwise.
function element_cases(rng, n)
    cases = Tuple{String,SVector{9,Float64},SMatrix{2,2,Float64,4},Float64}[]
    add!(name, y, (g0inv, A0)) = push!(cases, (name, y, g0inv, A0))
    r9() = @SVector randn(rng, 9)
    for _ in 1:n
        y0 = wellshaped(rng)
        geo = refgeom(y0)
        add!("generic", y0 + 0.4 * r9(), geo)
        add!("stretched ×3–10", (3 + 7 * rand(rng)) * y0 + 0.2 * r9(), geo)
        add!("compressed ×0.01–0.1", (0.01 + 0.1 * rand(rng)) * y0 + 0.01 * r9(), geo)
        add!("near reference (1e-3)", y0 + 1e-3 * r9(), geo)
        add!("near reference (1e-7)", y0 + 1e-7 * r9(), geo)
        add!("collapsed (deformed sliver)", sliver(rng, 10.0^(-rand(rng, 3:12))), geo)
        add!("inverted", vcat(y0[SVector(1, 2, 3)], y0[SVector(7, 8, 9)], y0[SVector(4, 5, 6)]) +
                         0.1 * r9(), geo)
        Q = random_rotation(rng)
        t = 100 * @SVector(randn(rng, 3))
        add!("rotated + translated", rigid(y0 + 0.4 * r9(), Q, t), geo)
        add!("rotated + translated reference", rigid(y0, Q, t) + 0.3 * r9(), refgeom(rigid(y0, Q, t)))
        add!("small scale (1e-4)", 1e-4 * (y0 + 0.4 * r9()), refgeom(1e-4 * y0))
        add!("large scale (1e4)", 1e4 * (y0 + 0.4 * r9()), refgeom(1e4 * y0))
        yr = r9()
        add!("random reference", yr + 0.4 * r9(), refgeom(yr))
        ys = sliver(rng, 10.0^(-rand(rng, 2:6)))
        add!("sliver reference", ys + 0.3 * r9(), refgeom(ys))
        add!("sliver reference, near", ys + 1e-6 * r9(), refgeom(ys))
        # the formulas do not assume a symmetric g0⁻¹
        g0inv, A0 = geo
        add!("non-symmetric g0inv", y0 + 0.4 * r9(), (g0inv + 0.3 * @SMatrix(randn(rng, 2, 2)), A0))
    end
    return cases
end

# Tolerance for the analytic-vs-AD difference. Both backends lose accuracy like eps·cond(g0)
# (cancellation in g·g0⁻¹ for badly shaped reference triangles; measured ≤ 2e-15·cond against
# each other and against BigFloat), so the bound grows with cond(g0) beyond cond = 100.
deriv_tol(g0inv) = 1e-12 * max(1.0, cond(inv(g0inv)) / 100)

@testset "stretching energy: analytic vs ForwardDiff" begin
    cases = element_cases(Xoshiro(20240611), 200)
    worst = Dict{String,NTuple{2,Float64}}()
    exact = true
    _, gW1, HW1 = element_hess(AN, cases[1][2], cases[1][3], cases[1][4])
    @test gW1 isa SVector{9,Float64}
    @test HW1 isa SMatrix{9,9,Float64,81}
    for (name, y, g0inv, A0) in cases
        W, gW, HW = element_hess(AN, y, g0inv, A0)
        Wg, gWg = element_grad(AN, y, g0inv, A0)
        Wd, gWd, HWd = element_hess(AD, y, g0inv, A0)
        # W is bit-identical on every path; the Hessian is exactly symmetric
        exact &= W === element_energy(y, g0inv, A0) === Wg === Wd
        exact &= gWg == gW
        exact &= HW == HW'
        tol = deriv_tol(g0inv)
        eg, eh = get(worst, name, (0.0, 0.0))
        worst[name] = (max(eg, relerr(gW, gWd) / tol), max(eh, relerr(HW, HWd) / tol))
    end
    @test exact
    for (name, (eg, eh)) in sort!(collect(worst))
        # error / tolerance ≤ 1 in every category
        @testset "$name" begin
            @test eg <= 1
            @test eh <= 1
        end
    end
    # well-shaped reference triangles: ≤ 1e-12 without any condition factor
    rng = Xoshiro(5)
    maxg = maxh = 0.0
    for _ in 1:500
        y0 = wellshaped(rng)
        g0inv, A0 = refgeom(y0)
        y = (0.2 + 2rand(rng)) * y0 + 0.5 * @SVector(randn(rng, 9))
        _, gW, HW = element_hess(AN, y, g0inv, A0)
        _, gWd, HWd = element_hess(AD, y, g0inv, A0)
        maxg = max(maxg, relerr(gW, gWd))
        maxh = max(maxh, relerr(HW, HWd))
    end
    @test maxg <= 1e-12
    @test maxh <= 1e-12
end

@testset "stretching energy: invariances of the analytic derivatives" begin
    rng = Xoshiro(77)
    for _ in 1:50
        y0 = wellshaped(rng)
        g0inv, A0 = refgeom(y0)
        y = y0 + 0.4 * @SVector(randn(rng, 9))
        W, gW, HW = element_hess(AN, y, g0inv, A0)
        # translation invariance: node sums of the gradient and of Hessian blocks vanish
        S = hcat(SMatrix{3,3}(I), SMatrix{3,3}(I), SMatrix{3,3}(I))   # 3×9 node sum
        @test norm(S * gW) <= 1e-13 * norm(gW)
        @test maximum(abs, S * HW) <= 1e-13 * maximum(abs, HW)
        # rotation covariance: ∇W(Qy) = R∇W(y), ∇²W(Qy) = R∇²W(y)Rᵀ with R = I₃ ⊗ Q
        Q = random_rotation(rng)
        t = @SVector randn(rng, 3)
        R = blockrot(Q)
        Wr, gWr, HWr = element_hess(AN, rigid(y, Q, t), g0inv, A0)
        @test Wr ≈ W rtol = 1e-12
        @test relerr(gWr, R * gW) <= 1e-12
        @test relerr(HWr, R * HW * R') <= 1e-12
    end
end

@testset "volume: analytic vs ForwardDiff" begin
    rng = Xoshiro(99)
    ys = SVector{9,Float64}[]
    for _ in 1:300
        push!(ys, @SVector randn(rng, 9))                         # generic, either sign
        push!(ys, sliver(rng, 10.0^(-rand(rng, 3:14))))           # det ≈ 0
        push!(ys, rigid(@SVector(randn(rng, 9)), random_rotation(rng), 1e3 * @SVector(randn(rng, 3))))
    end
    # det = +0.0 and −0.0 exactly: V and ∇V must follow ForwardDiff's convention for |D|
    # (d|D|/dD = signbit(D) ? −1 : 1)
    yzero = (SVector(0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),    # det === +0.0
             SVector(0.0, -0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),   # det === −0.0
             SVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))    # det === +0.0
    @test HydraFast._det3(yzero[1]) === 0.0
    @test HydraFast._det3(yzero[2]) === -0.0
    append!(ys, yzero)
    maxerr = 0.0
    exact = true
    for y in ys, vf in VFS
        V, gV, HV = volume_hess(AN, vf, y)
        Vg, gVg = volume_grad(AN, vf, y)
        Vd, gVd, HVd = volume_hess(AD, vf, y)
        _, gVdg = volume_grad(AD, vf, y)
        exact &= V === Vg === Vd === element_volume(vf, y)
        exact &= gV == gVg && HV == HV'
        exact &= all((signbit.(gV) .== signbit.(gVd)) .| (gV .== 0))
        maxerr = max(maxerr, relerr(gV, gVd), relerr(gV, gVdg))
        # At det = ±0 exactly |D| is not differentiable and ForwardDiff's nested-dual Hessian
        # takes the sign from the partials (see src/elements.jl), so compare only for det ≠ 0.
        iszero(HydraFast._det3(y)) || (maxerr = max(maxerr, relerr(HV, HVd)))
    end
    @test exact
    @test maxerr <= 1e-14
    # at det = ±0: ∇²|V| = s·∇²V with the same sign s as the gradient
    for y in yzero
        s = signbit(HydraFast._det3(y)) ? -1.0 : 1.0
        @test volume_hess(AN, AbsVolume(), y)[3] == s * volume_hess(AN, SignedVolume(), y)[3]
        @test volume_grad(AN, AbsVolume(), y)[2] == s * volume_grad(AN, SignedVolume(), y)[2]
    end
    # closed form ∇V = [x2×x3; x3×x1; x1×x2]/6 and a finite-difference check of ∇²V
    for y in ys[1:30]
        x1, x2, x3 = y[SVector(1, 2, 3)], y[SVector(4, 5, 6)], y[SVector(7, 8, 9)]
        D = dot(x1, cross(x2, x3))
        gref = vcat(cross(x2, x3), cross(x3, x1), cross(x1, x2)) / 6
        @test volume_grad(AN, SignedVolume(), y)[2] ≈ gref rtol = 1e-14
        @test volume_grad(AN, AbsVolume(), y)[2] ≈ sign(D) * gref rtol = 1e-14
        # ∇V is quadratic, so its central difference is exact (up to round-off) for any step
        h = 1.0
        Hfd = hcat(ntuple(i -> begin
            e = SVector{9}(ntuple(j -> j == i ? h : 0.0, 9))
            (volume_grad(AN, SignedVolume(), y + e)[2] - volume_grad(AN, SignedVolume(), y - e)[2]) / 2h
        end, 9)...)
        @test relerr(volume_hess(AN, SignedVolume(), y)[3], Hfd) <= 1e-12
    end
end

@testset "analytic element functions do not allocate" begin
    y0 = wellshaped(Xoshiro(3))
    g0inv, A0 = refgeom(y0)
    y = 1.1 * y0
    f() = (@allocated(element_grad(AN, y, g0inv, A0)) + @allocated(element_hess(AN, y, g0inv, A0)) +
           @allocated(volume_grad(AN, SignedVolume(), y)) + @allocated(volume_hess(AN, SignedVolume(), y)) +
           @allocated(volume_grad(AN, AbsVolume(), y)) + @allocated(volume_hess(AN, AbsVolume(), y)))
    f()
    @test f() == 0
end

# ---------------------------------------------------------------------------------------------
# Global assembly and solver
# ---------------------------------------------------------------------------------------------

const X2, F2 = icosphere(2)          # 162 nodes, 320 faces
const MESH2 = Mesh(X2, F2)

perturbed_x(mesh, rng) = 1.15 .* mesh.X0 .+ 0.03 .* randn(rng, length(mesh.X0))

@testset "assembly: analytic vs AD ($fname, $(nameof(typeof(vf))))" for
    fname in ("LinearFaces", "StageFaces"), vf in VFS
    rng = Xoshiro(fname == "LinearFaces" ? 11 : 12)
    mesh = MESH2
    M = ntris(mesh)
    p = Params()
    x = perturbed_x(mesh, rng)
    fm = fname == "LinearFaces" ? LinearFaces(kappa.(Ref(p), rand(rng, M))) :
         StageFaces(0.6 .* rand(rng, M), 0.05 .+ 0.5 .* rand(rng, M), p)
    a_an = Assembler(mesh; backend=AN, vformula=vf)
    a_ad = Assembler(mesh; backend=AD, vformula=vf)
    @test a_an.backend === AN
    c = 7.3
    EG, V = assemble!(a_an, mesh, fm, x, c)
    EGd, Vd = assemble!(a_ad, mesh, fm, x, c)
    # energies and volumes are bit-identical (same W_k, V_k, summed in the same order)
    @test EG == EGd
    @test V == Vd
    @test EG == stretch_energy(fm, mesh, x)
    @test relerr(a_an.g, a_ad.g) <= 1e-13
    @test relerr(a_an.gV, a_ad.gV) <= 1e-14
    @test a_an.S.colptr == a_ad.S.colptr && a_an.S.rowval == a_ad.S.rowval
    @test relerr(nonzeros(a_an.S), nonzeros(a_ad.S)) <= 1e-12
    # the analytic element Hessians are exactly symmetric, so is the assembled matrix
    @test a_an.S == sparse(a_an.S')
    g, gV = copy(a_an.g), copy(a_an.gV)
    EG2, V2 = assemble_gradient!(a_an, mesh, fm, x)
    EG2d, V2d = assemble_gradient!(a_ad, mesh, fm, x)
    @test EG2 == EG2d && V2 == V2d
    @test relerr(a_an.g, a_ad.g) <= 1e-13
    @test relerr(a_an.gV, a_ad.gV) <= 1e-14
    @test a_an.g == g && a_an.gV == gV
end

@testset "assembly with the analytic backend does not allocate" begin
    rng = Xoshiro(13)
    mesh = MESH2
    M = ntris(mesh)
    x = perturbed_x(mesh, rng)
    p = Params()
    for fm in (LinearFaces(kappa.(Ref(p), rand(rng, M))), StageFaces(0.5 .* rand(rng, M), 0.1 .+ rand(rng, M), p)),
        vf in VFS
        asm = Assembler(mesh; backend=AN, vformula=vf)
        f() = (@allocated(assemble!(asm, mesh, fm, x, 1.7)), @allocated(assemble_gradient!(asm, mesh, fm, x)))
        f()
        @test f() == (0, 0)
    end
end

# Rigid alignment of B onto A (both N×3), as in test_legacy.jl.
function kabsch_align(A::AbstractMatrix, B::AbstractMatrix)
    ca = sum(A, dims=1) / size(A, 1)
    cb = sum(B, dims=1) / size(B, 1)
    U, _, V = svd((B .- cb)' * (A .- ca))
    R = V * Diagonal([1.0, 1.0, sign(det(V * U'))]) * U'
    return (R * (B .- cb)')' .+ ca
end

# Shape difference of two interleaved position vectors after removing the rigid motion. The
# equilibrium is defined only up to rigid motion; the rigid-mode part of a Newton step is
# round-off divided by the diagonal shift, so the two backends differ by a rigid motion of
# ≈ 1e-8 (measured) while the shapes agree to ≈ 1e-15.
function shape_diff(xa, xb)
    A, B = x_to_nodes(xa), x_to_nodes(xb)
    return maximum(abs, kabsch_align(A, B) - A)
end

@testset "equilibrium solve: elements = :analytic vs :ad" begin
    X, tris = X2, F2
    ψ = initial_psi(:monopole, X, tris)
    res = Dict{Tuple{Symbol,Symbol},Any}()
    for el in (:ad, :analytic), vfo in (:signed, :legacy_abs)
        opts = Options(elements=el, volume_formula=vfo)
        st = SimState(Mesh(X, tris), X, ψ; opts=opts)
        @test st.solver.asm.backend === (el === :analytic ? AN : AD)
        s = solve_equilibrium!(st, ψ, st.V0)
        @test s.residual < 1e-8
        res[el, vfo] = (copy(st.x), s.iterations, total_energy(st, ψ, st.V0))
    end
    for vfo in (:signed, :legacy_abs)
        x_an, it_an, E_an = res[:analytic, vfo]
        x_ad, it_ad, E_ad = res[:ad, vfo]
        @test it_an == it_ad
        @test abs(E_an - E_ad) <= 1e-13 * abs(E_ad)
        @test shape_diff(x_ad, x_an) <= 1e-12
        @test maximum(abs, x_an - x_ad) <= 1e-8         # rigid drift only
    end
    # a few legacy Euler steps (inflation from the reference sphere, then ψ updates)
    runs = [run_simulation(X, tris, ψ, 4, 0.02; opts=Options(elements=el)) for el in (:ad, :analytic)]
    for (sa, sb) in zip(runs[1].snapshots, runs[2].snapshots)
        @test shape_diff(sa.x, sb.x) <= 1e-12
        @test maximum(abs, sa.ψ - sb.ψ) <= 1e-14
        @test sa.stats.newton_its == sb.stats.newton_its
    end
end

# The M1 acceptance check against Hydra_General (test_legacy.jl) with the analytic backend:
# 3 Euler steps, Monopole IC, Δt = 0.02; positions after Kabsch alignment ≤ 1e-6, ψ ≤ 1e-8.

@testset "reference trajectory with elements = :analytic ($file)" for
    file in ("ref_IC_Even81.jld2", "ref_IC_Even160.jld2")
    path = joinpath(@__DIR__, "data", file)
    ref = JLD2.load(path)
    Xs, ψs = ref["traj_X"], ref["traj_psi"]
    T = length(Xs) - 1
    run = run_simulation(ref["X0"], ref["tris"], ref["psi_monopole"], T, 0.02;
                         opts=Options(elements=:analytic))
    for n in 1:T
        snap = run.snapshots[n+1]
        Xal = kabsch_align(Xs[n+1], x_to_nodes(snap.x))
        @test maximum(abs, Xal - Xs[n+1]) <= 1e-6
        @test maximum(abs, snap.ψ - ψs[n+1]) <= 1e-8
    end
end

end # module TestAnalytic
