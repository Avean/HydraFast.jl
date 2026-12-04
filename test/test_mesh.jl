# Tests for src/mesh.jl: icosphere, Mesh orientation, OFF reader, IC import, initial ψ.
using HydraFast, Test, Random, JLD2
using HydraFast: node_angles            # not exported
using LinearAlgebra: det, norm, normalize

# Helpers and mock types live in their own module so they cannot clash with other test files
# (all test files are included into the same `Main`).
module MeshTestHelpers

using LinearAlgebra: normalize

# Hydra_General-like struct (identical layout), stored as `Main.MeshTestHelpers.Spheroid`.
struct Spheroid
    Nodes::Matrix
    Triangles::Vector{Vector{Int}}
    Psivals::Vector{Float64}
end

# Same field names, concrete node type (different stored layout).
module Other
struct Spheroid
    Nodes::Matrix{Float64}
    Triangles::Vector{Vector{Int}}
    Psivals::Vector{Float64}
end
end

# An extra field (layout mismatch with HydraFast.Spheroid).
module Extra
struct Spheroid
    Nodes::Matrix
    Triangles::Vector{Vector{Int}}
    Psivals::Vector{Float64}
    Comment::String
end
end

# Undirected edge → number of faces containing it.
function edge_counts(tris)
    c = Dict{Tuple{Int,Int},Int}()
    for t in tris, (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
        k = minmax(a, b)
        c[k] = get(c, k, 0) + 1
    end
    return c
end

# Directed edge → number of faces traversing it in that direction.
function directed_edge_counts(tris)
    c = Dict{Tuple{Int,Int},Int}()
    for t in tris, e in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
        c[e] = get(c, e, 0) + 1
    end
    return c
end

euler_characteristic(N, tris) = N - length(edge_counts(tris)) + length(tris)

detrow(X, t) = (X[t[1], 1] * (X[t[2], 2] * X[t[3], 3] - X[t[2], 3] * X[t[3], 2]) -
                X[t[1], 2] * (X[t[2], 1] * X[t[3], 3] - X[t[2], 3] * X[t[3], 1]) +
                X[t[1], 3] * (X[t[2], 1] * X[t[3], 2] - X[t[2], 2] * X[t[3], 1]))

# Verbatim copy of `icosphere` in prototype/scale.jl (oracle for the port).
function proto_icosphere(level)
    t = (1 + sqrt(5)) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    V = [normalize(Float64.(v)) for v in V]
    F = [[1,12,6],[1,6,2],[1,2,8],[1,8,11],[1,11,12],[2,6,10],[6,12,5],[12,11,3],[11,8,7],[8,2,9],
         [4,10,5],[4,5,3],[4,3,7],[4,7,9],[4,9,10],[5,10,6],[3,5,12],[7,3,11],[9,7,8],[10,9,2]]
    for _ in 1:level
        cache = Dict{Tuple{Int,Int},Int}(); F2 = Vector{Vector{Int}}()
        mid(a, b) = get!(cache, minmax(a, b)) do
            push!(V, normalize((V[a] + V[b]) / 2)); length(V)
        end
        for f in F
            a, b, c = f; ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            append!(F2, [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        end
        F = F2
    end
    return permutedims(hcat(V...)), F
end

# Inline re-implementation of the reference (hydra_3d_main.jl): Node2angle, Statistics.mean
# over a generator, and the nodal ψ functions.
function Node2angle(x, y, z)
    iszero(y) && return z>0 ? (0., 0.) : (π, 0.)
    return acos(z/sqrt(x^2+y^2+z^2)), sign(y)*acos(x/sqrt(x^2+y^2))
end
Node2angle(Nodes, i) = Node2angle(Nodes[i,:]...)
function statistics_mean(itr)            # same arithmetic as Statistics.mean(itr)
    y = iterate(itr)
    count = 1
    value, state = y
    total = value / 1
    y = iterate(itr, state)
    while y !== nothing
        value, state = y
        total += value
        count += 1
        y = iterate(itr, state)
    end
    return total / count
end
psiSmooth(theta, phi) = min(abs(π/2-theta), 1.0)
psiStep(theta, phi) = abs((theta-π/2)) < π/8 ? 0.0 : 1.0
psiMonopole(theta, phi) = theta<π/2 ? 1.0 : 0.0
psiDimple(theta, phi) = theta<π/4 ? 1.0 : 0.0
psiCosine(theta, phi) = 0.5 + cos(3theta)/2
const REF_PSI = Dict(:smooth => psiSmooth, :step => psiStep, :monopole => psiMonopole,
                     :dimple => psiDimple, :cosine => psiCosine)
ref_psivals(f, Nodes, Triangles) =
    [statistics_mean(f(Node2angle(Nodes, n)...) for n in Tri) for Tri in Triangles]

end # module MeshTestHelpers

const MTH = MeshTestHelpers

@testset "icosphere" begin
    for level in 0:3
        X, tris = icosphere(level)
        N, M = 10 * 4^level + 2, 20 * 4^level
        @test X isa Matrix{Float64} && size(X) == (N, 3)
        @test tris isa Vector{Vector{Int}} && length(tris) == M
        @test all(t -> length(t) == 3 && allunique(t) && all(i -> 1 <= i <= N, t), tris)
        @test all(i -> abs(norm(X[i, :]) - 1) < 1e-14, 1:N)
        @test all(==(2), values(MTH.edge_counts(tris)))          # closed 2-manifold
        @test length(MTH.edge_counts(tris)) == 30 * 4^level
        @test MTH.euler_characteristic(N, tris) == 2
        @test allunique(eachrow(X))
        # exact port of prototype/scale.jl (same numbering, same arithmetic)
        Xp, Fp = MTH.proto_icosphere(level)
        @test X == Xp
        @test tris == Fp
    end
    @test_throws ArgumentError icosphere(-1)
    # level 6 is the largest benchmark mesh: must be fast (≈ 6 ms measured)
    icosphere(6)
    t6 = @elapsed (X6, T6) = icosphere(6)
    @test size(X6, 1) == 40962 && length(T6) == 81920
    @test t6 < 2.0
end

@testset "Mesh orientation" begin
    X, tris = icosphere(4)
    m = Mesh(X, tris)
    @test nnodes(m) == size(X, 1) && ntris(m) == length(tris) && ndofs(m) == 3 * size(X, 1)
    @test m.X0 == nodes_to_x(X) && x_to_nodes(m.X0) == X
    @test all(t -> MTH.detrow(X, t) > 0, m.tris)
    @test all(>(0), m.A0)
    @test isapprox(sum(m.A0), 4π; rtol=1e-2)
    @test length(m.flipped) == length(tris)
    # flipped[k] ⇔ the input triangle had det < 0; then (i,j,k) → (i,k,j)
    @test all(k -> m.flipped[k] == (MTH.detrow(X, tris[k]) < 0), eachindex(tris))
    @test all(eachindex(tris)) do k
        t = tris[k]
        Tuple(m.tris[k]) == (m.flipped[k] ? (t[1], t[3], t[2]) : (t[1], t[2], t[3]))
    end
    # consistently oriented closed surface: every directed edge is used exactly once
    @test all(==(1), values(MTH.directed_edge_counts(m.tris)))
    # icosphere triangles are already outward oriented
    @test !any(m.flipped)

    # reverse every third triangle: exactly those must be flipped back
    tris2 = [k % 3 == 0 ? [t[1], t[3], t[2]] : copy(t) for (k, t) in enumerate(tris)]
    m2 = Mesh(X, tris2)
    @test m2.flipped == BitVector([k % 3 == 0 for k in eachindex(tris)])
    @test m2.tris == m.tris
    @test m2.A0 == m.A0 && m2.g0inv == m.g0inv

    # reference metric: g0inv * g0 = I
    for k in (1, 17, length(tris))
        t = m.tris[k]
        x1, x2, x3 = X[t[1], :], X[t[2], :], X[t[3], :]
        e1, e2 = x2 - x1, x3 - x1
        g0 = [e1'e1 e1'e2; e1'e2 e2'e2]
        @test m.g0inv[k] * g0 ≈ [1 0; 0 1] atol = 1e-10
        @test m.A0[k] ≈ sqrt(det(g0)) / 2 rtol = 1e-12
    end
end

@testset "read_off" begin
    # octahedron, written in both header styles, with comments, blank lines and CRLF
    Xoct = [1.0 0 0; -1 0 0; 0 1 0; 0 -1 0; 0 0 1; 0 0 -1]
    Toct = [[1, 3, 5], [3, 2, 5], [2, 4, 5], [4, 1, 5], [3, 1, 6], [2, 3, 6], [4, 2, 6], [1, 4, 6]]
    vlines = [join(Xoct[i, :], " ") for i in 1:6]
    flines = ["3 " * join(t .- 1, " ") for t in Toct]
    styleA = join(vcat("OFF 6 8 0", vlines, flines), "\n") * "\n"
    styleB = join(vcat("OFF", "# a comment", "", "6 8 0   # counts", vlines[1:3], "",
                       vlines[4:6], "  # faces follow", flines), "\r\n") * "\r\n"
    dir = mktempdir()
    for (name, txt) in (("a.off", styleA), ("b.off", styleB))
        p = joinpath(dir, name)
        write(p, txt)
        X, tris = read_off(p)
        @test X isa Matrix{Float64} && X == Xoct
        @test tris isa Vector{Vector{Int}} && tris == Toct
    end

    # round trip of an icosphere at full precision
    X, tris = icosphere(2)
    p = joinpath(dir, "ico.off")
    open(p, "w") do io
        println(io, "OFF ", size(X, 1), " ", length(tris), " 0")
        for i in axes(X, 1)
            println(io, repr(X[i, 1]), " ", repr(X[i, 2]), " ", repr(X[i, 3]))
        end
        for t in tris
            println(io, "3 ", t[1] - 1, " ", t[2] - 1, " ", t[3] - 1)
        end
    end
    X2, tris2 = read_off(p)
    @test X2 == X && tris2 == tris

    # malformed files
    bad(txt) = (q = joinpath(dir, "bad.off"); write(q, txt); q)
    @test_throws ArgumentError read_off(bad("PLY 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"))
    @test_throws ArgumentError read_off(bad("OFF 4 1 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n4 0 1 2 3\n"))
    @test_throws ArgumentError read_off(bad("OFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 3\n"))
    @test_throws ArgumentError read_off(bad("OFF 3 2 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"))
end

@testset "node_angles" begin
    # special case y == 0 (reference quirk: θ ∈ {0, π} regardless of x)
    @test node_angles(0.3, 0.0, 0.5) === (0.0, 0.0)
    @test node_angles(0.3, -0.0, -0.5) === (Float64(π), 0.0)
    @test node_angles(0.0, 0.0, 0.0) === (Float64(π), 0.0)
    @test node_angles(1.0, 1.0, 0.0) == (acos(0.0), acos(1 / sqrt(2.0)))
    @test node_angles(1.0, -1.0, 0.0) == (acos(0.0), -acos(1 / sqrt(2.0)))
    @test node_angles(0.0, 0.5, 0.0) == (acos(0.0), acos(0.0))
    θ, φ = node_angles(-1.0, -1e-20, 0.0)                    # tiny but nonzero y: general branch
    @test θ == acos(0.0) && φ == -Float64(π)
    X, _ = icosphere(1)
    @test node_angles(X, 10) === (0.0, 0.0)                  # icosahedron vertex (t, 0, 1)/n
    @test node_angles(X, 9) === (Float64(π), 0.0)            # (t, 0, −1)/n
    for i in axes(X, 1)
        @test node_angles(X, i) == node_angles(X[i, 1], X[i, 2], X[i, 3])
        # the reference returns the irrational `π` in the special case; we return Float64(π)
        @test node_angles(X, i) === Float64.(MTH.Node2angle(X, i))
    end
    @test count(i -> MTH.Node2angle(X, i)[1] === π, axes(X, 1)) > 0   # special case is hit
end

@testset "initial_psi" begin
    X, tris = icosphere(3)
    ψ = initial_psi(:monopole, X, tris)
    @test ψ isa Vector{Float64} && length(ψ) == length(tris)
    @test all(v -> v in (0.0, 1 / 3, 2 / 3, 1.0), ψ)
    @test issubset([0.0, 1 / 3, 2 / 3, 1.0], ψ)
    @test initial_psi(:uniform, X, tris) == ones(length(tris))
    @test all(v -> 0 <= v <= 1, initial_psi(:cosine, X, tris))
    @test all(v -> 0 <= v <= 1, initial_psi(:smooth, X, tris))
    @test all(v -> v in (0.0, 1 / 3, 2 / 3, 1.0), initial_psi(:step, X, tris))
    @test all(v -> v in (0.0, 1 / 3, 2 / 3, 1.0), initial_psi(:dimple, X, tris))
    @test_throws ArgumentError initial_psi(:dipole, X, tris)

    # bit-identical to the reference formulas (icosphere(2) contains nodes with y == 0)
    X2, tris2 = icosphere(2)
    for (name, f) in MTH.REF_PSI
        @test initial_psi(name, X2, tris2) == MTH.ref_psivals(f, X2, tris2)
    end

    # :random — one draw per (face, node) evaluation, as the reference `psiRandom`
    ψr = initial_psi(:random, X2, tris2; rng=Xoshiro(42))
    r = Xoshiro(42)
    @test ψr == [MTH.statistics_mean(rand(r) for n in t) for t in tris2]
    @test all(v -> 0 <= v <= 1, ψr)
    Random.seed!(7)
    ψd = initial_psi(:random, X2, tris2)
    Random.seed!(7)
    @test ψd == [MTH.statistics_mean(rand() for n in t) for t in tris2]
end

@testset "load_ic (synthetic files)" begin
    dir = mktempdir()
    X, tris = icosphere(1)
    ψ = collect(range(0, 1; length=length(tris)))
    for (name, obj) in (("mock", MTH.Spheroid(X, tris, ψ)),
                        ("other", MTH.Other.Spheroid(X, tris, ψ)),
                        ("hf", HydraFast.Spheroid(X, tris, ψ)))
        p = joinpath(dir, "$name.jld2")
        jldopen(p, "w") do f
            f["s"] = obj
        end
        s = load_ic(p)
        @test s isa HydraFast.Spheroid
        @test s.Nodes isa Matrix{Float64} && s.Nodes == X
        @test s.Triangles == tris && s.Psivals == ψ
    end
    # layout mismatch: JLD2 drops the extra field (with a warning, silenced here) or
    # reconstructs a type, depending on the version; the three fields are read either way
    p = joinpath(dir, "extra.jld2")
    jldopen(f -> (f["s"] = MTH.Extra.Spheroid(X, tris, ψ, "extra")), p, "w")
    s = Base.CoreLogging.with_logger(() -> load_ic(p), Base.CoreLogging.NullLogger())
    @test s isa HydraFast.Spheroid && s.Nodes == X && s.Triangles == tris && s.Psivals == ψ

    @test_throws ArgumentError load_ic(joinpath(dir, "does_not_exist.jld2"))
    # generic normalisation of anything with the three fields
    s = HydraFast._to_spheroid((Nodes=Float32.(X), Triangles=[Tuple(t) for t in tris], Psivals=ψ))
    @test s.Nodes isa Matrix{Float64} && s.Nodes == Float64.(Float32.(X)) && s.Triangles == tris
    @test_throws ArgumentError HydraFast._to_spheroid((Nodes=X, Triangles=tris))

    # sample written by the legacy harness (a `Main.Spheroid` under key "s"), if present
    datadir = isdefined(Main, :DATADIR) ? Main.DATADIR : joinpath(@__DIR__, "data")
    sample = joinpath(datadir, "ic_sample_Even81.jld2")
    if isfile(sample)
        s = load_ic(sample)
        @test s isa HydraFast.Spheroid && s.Nodes isa Matrix{Float64}
        @test size(s.Nodes) == (81, 3) && length(s.Triangles) == 158 && length(s.Psivals) == 158
    else
        @info "test/data/ic_sample_Even81.jld2 not found; skipping that load_ic test"
    end
end

if haskey(ENV, "HYDRA_REPO") && isdir(ENV["HYDRA_REPO"])
    @testset "Hydra_General data" begin
        repo = ENV["HYDRA_REPO"]
        s81 = load_ic(joinpath(repo, "data", "IC_Even81.jld2"))
        @test s81 isa HydraFast.Spheroid && s81.Nodes isa Matrix{Float64}
        @test size(s81.Nodes) == (81, 3) && length(s81.Triangles) == 158
        @test length(s81.Psivals) == 158
        @test MTH.euler_characteristic(81, s81.Triangles) == 2
        m, X, ψ = mesh_from_spheroid(s81)
        @test ntris(m) == 158 && all(t -> MTH.detrow(X, t) > 0, m.tris) && all(>(0), m.A0)
        @test all(==(1), values(MTH.directed_edge_counts(m.tris)))

        s160 = load_ic(joinpath(repo, "data", "IC_Even160.jld2"))
        @test size(s160.Nodes) == (160, 3) && length(s160.Triangles) == 316
        @test length(s160.Psivals) == 316
        @test MTH.euler_characteristic(160, s160.Triangles) == 2

        Xo, To = read_off(joinpath(repo, "meshes", "SphereMesh_Even81.off"))
        @test size(Xo) == (81, 3) && length(To) == 158
        @test all(i -> abs(norm(Xo[i, :]) - 1) < 1e-5, 1:81)
        # same triangulation as the IC (the IC nodes are a slightly inflated copy, |x| ≈ 1.01)
        @test To == s81.Triangles
        @test maximum(abs, s81.Nodes .- Xo) < 0.05

        X634, T634 = read_off(joinpath(repo, "meshes", "SphereMesh_Even634.off"))
        @test size(X634) == (634, 3) && length(T634) == 1264
        @test MTH.euler_characteristic(634, T634) == 2

        # Monopole IC on IC_Even81: bit-identical to the reference formula
        ψm = initial_psi(:monopole, s81.Nodes, s81.Triangles)
        @test ψm == MTH.ref_psivals(MTH.psiMonopole, s81.Nodes, s81.Triangles)
        @test all(v -> v in (0.0, 1 / 3, 2 / 3, 1.0), ψm)
        for (name, f) in MTH.REF_PSI
            @test initial_psi(name, s81.Nodes, s81.Triangles) ==
                  MTH.ref_psivals(f, s81.Nodes, s81.Triangles)
        end
    end
else
    @info "HYDRA_REPO not set; skipping tests on Hydra_General data"
end
