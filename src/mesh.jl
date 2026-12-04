# Mesh type, reference geometry, conversions and initial conditions.

"""
    Mesh

Closed triangulated surface with precomputed reference geometry.

Fields
- `tris::Vector{SVector{3,Int}}` — triangles (1-based node indices), oriented so that
  `det(x1, x2, x3) > 0` on the reference configuration (outward normal for a sphere at the origin).
- `g0inv::Vector{SMatrix{2,2,Float64,4}}` — inverse reference metric `[e_i·e_j]⁻¹`,
  `e1 = x2 − x1`, `e2 = x3 − x1`.
- `A0::Vector{Float64}` — reference triangle areas.
- `X0::Vector{Float64}` — reference node positions, interleaved (length `3N`).
- `N::Int` — number of nodes.
- `flipped::BitVector` — `true` where the input triangle was reordered `(i,j,k) → (i,k,j)`.
"""
struct Mesh
    tris::Vector{SVector{3,Int}}
    g0inv::Vector{SMatrix{2,2,Float64,4}}
    A0::Vector{Float64}
    X0::Vector{Float64}
    N::Int
    flipped::BitVector
end

"""
    Mesh(X::AbstractMatrix, tris)

Build a [`Mesh`](@ref) from reference nodes `X` (`N×3`) and triangles `tris`
(any iterable of 3 one-based indices). Every triangle is oriented once so that
`det(x1, x2, x3) > 0` (the reference surface must be star-shaped w.r.t. the origin).
"""
function Mesh(X::AbstractMatrix{<:Real}, tris)
    size(X, 2) == 3 || throw(ArgumentError("X must be N×3"))
    N = size(X, 1)
    M = length(tris)
    T = Vector{SVector{3,Int}}(undef, M)
    g0inv = Vector{SMatrix{2,2,Float64,4}}(undef, M)
    A0 = Vector{Float64}(undef, M)
    flipped = falses(M)
    for (k, t) in enumerate(tris)
        length(t) == 3 || throw(ArgumentError("triangle $k does not have 3 nodes"))
        i, j, l = Int(t[1]), Int(t[2]), Int(t[3])
        x1 = SVector{3,Float64}(X[i, 1], X[i, 2], X[i, 3])
        x2 = SVector{3,Float64}(X[j, 1], X[j, 2], X[j, 3])
        x3 = SVector{3,Float64}(X[l, 1], X[l, 2], X[l, 3])
        if dot(x1, cross(x2, x3)) < 0
            j, l = l, j
            x2, x3 = x3, x2
            flipped[k] = true
        end
        e1 = x2 - x1
        e2 = x3 - x1
        g0 = @SMatrix [dot(e1, e1) dot(e1, e2); dot(e1, e2) dot(e2, e2)]
        T[k] = SVector(i, j, l)
        g0inv[k] = inv(g0)
        A0[k] = norm(cross(e1, e2)) / 2
    end
    return Mesh(T, g0inv, A0, nodes_to_x(X), N, flipped)
end

"Number of nodes."
nnodes(m::Mesh) = m.N
"Number of triangles."
ntris(m::Mesh) = length(m.tris)
"Number of position DOFs (`3N`)."
ndofs(m::Mesh) = 3 * m.N

"""
    nodes_to_x(X::AbstractMatrix) -> Vector{Float64}

`N×3` node matrix → interleaved DOF vector `[x1, y1, z1, x2, …]`.
"""
nodes_to_x(X::AbstractMatrix{<:Real}) = Vector{Float64}(vec(permutedims(X)))

"""
    x_to_nodes(x::AbstractVector) -> Matrix{Float64}

Interleaved DOF vector → `N×3` node matrix.
"""
x_to_nodes(x::AbstractVector{<:Real}) = Matrix{Float64}(permutedims(reshape(x, 3, :)))

"""
    Spheroid(Nodes, Triangles, Psivals)

Same layout as `Hydra_General`'s `Spheroid` (node matrix `N×3`, triangles as
`Vector{Vector{Int}}`, one ψ per triangle). Used to read the reference initial conditions
(`.jld2`, key `"s"`) and to export results in the reference format.
"""
struct Spheroid
    Nodes::Matrix
    Triangles::Vector{Vector{Int}}
    Psivals::Vector{Float64}
end

"""
    mesh_from_spheroid(s) -> (mesh::Mesh, X::Matrix{Float64}, ψ::Vector{Float64})

Mesh with `s.Nodes` as reference configuration, plus the node matrix and the face values.
Works for [`Spheroid`](@ref) and for any object with fields `Nodes`, `Triangles`, `Psivals`.
"""
function mesh_from_spheroid(s)
    X = Matrix{Float64}(s.Nodes)
    return Mesh(X, s.Triangles), X, Vector{Float64}(s.Psivals)
end

# ---------------------------------------------------------------------------------------------
# Hydra_General initial conditions (.jld2)
# ---------------------------------------------------------------------------------------------

# JLD2 ≥ 0.5 accepts a typemap *function* `(f, typepath, params) -> type`; older versions only
# a Dict from type path to type.
const _JLD2_TYPEMAP_FUNCTION = isdefined(JLD2, :default_typemap)

"`true` for stored type paths such as `Main.Spheroid`, `HydraFast.Spheroid`, `A.B.Spheroid`."
_is_spheroid_path(p::AbstractString) = p == "Spheroid" || endswith(p, ".Spheroid")

# Map every `<Module>.Spheroid` onto `HydraFast.Spheroid` (identical field layout); all other
# types are resolved by JLD2's default mechanism.
function _spheroid_typemap(f, typepath::String, params)
    (_is_spheroid_path(typepath) && isempty(params)) && return Spheroid
    return JLD2.default_typemap(f, typepath, params)
end

_ic_typemap() = _JLD2_TYPEMAP_FUNCTION ? _spheroid_typemap :
                Dict{String,Any}("Main.Spheroid" => Spheroid)

_read_jld2_key(path, key, ::Nothing) = jldopen(f -> f[key], path, "r")
_read_jld2_key(path, key, typemap) = jldopen(f -> f[key], path, "r"; typemap=typemap)

"""
    _to_spheroid(obj) -> Spheroid

Normalise anything with properties `Nodes`, `Triangles`, `Psivals` (a `HydraFast.Spheroid`,
another module's `Spheroid`, or a type reconstructed by JLD2) to a `Spheroid` with
`Matrix{Float64}` nodes.
"""
function _to_spheroid(obj)
    names = propertynames(obj)
    for p in (:Nodes, :Triangles, :Psivals)
        p in names || throw(ArgumentError("object of type $(typeof(obj)) has no field `$p`; " *
                                          "not a Hydra_General Spheroid"))
    end
    nodes = Matrix{Float64}(getproperty(obj, :Nodes))
    tris = Vector{Int}[Vector{Int}(collect(t)) for t in getproperty(obj, :Triangles)]
    psi = Vector{Float64}(getproperty(obj, :Psivals))
    size(nodes, 2) == 3 || throw(ArgumentError("Nodes must be N×3, got $(size(nodes))"))
    return Spheroid(nodes, tris, psi)
end

"""
    load_ic(path; key="s") -> Spheroid

Read a `Hydra_General` initial condition (`.jld2` written by `SaveData`, key `"s"`, type
`Main.Spheroid`) and return it as a [`Spheroid`](@ref) with `Matrix{Float64}` nodes.

The stored type `Main.Spheroid` (or any `<Module>.Spheroid`, including `HydraFast.Spheroid`)
is mapped onto `HydraFast.Spheroid` through JLD2's `typemap`, so the reference struct need not
be defined in the session. If that fails, the file is read without a type map and the fields
`Nodes`, `Triangles`, `Psivals` are taken from whatever JLD2 returns (e.g. a reconstructed type).
Triangles are returned exactly as stored (original order, not oriented).
"""
function load_ic(path::AbstractString; key::AbstractString="s")
    isfile(path) || throw(ArgumentError("file not found: $path"))
    obj = try
        _read_jld2_key(path, key, _ic_typemap())
    catch err
        err isa InterruptException && rethrow()
        # fallback: plain read, then take the fields of the (possibly reconstructed) object
        _read_jld2_key(path, key, nothing)
    end
    return _to_spheroid(obj)
end

# ---------------------------------------------------------------------------------------------
# OFF meshes
# ---------------------------------------------------------------------------------------------

# Strip a `#` comment and surrounding whitespace.
function _off_strip(line::AbstractString)
    c = findfirst('#', line)
    return strip(c === nothing ? line : line[1:prevind(line, c)])
end

"""
    read_off(path) -> (X::Matrix{Float64}, tris::Vector{Vector{Int}})

Read an `.off` mesh (header `OFF nv nf 0` on line 1 or `OFF` on line 1 and counts on line 2;
faces `3 a b c`, 0-based). Returns `N×3` nodes and one-based triangles in file order.
Blank lines and `#` comments are skipped; extra tokens on vertex/face lines (e.g. colours)
are ignored. Non-triangular faces and out-of-range indices throw an `ArgumentError`.
"""
function read_off(path::AbstractString)
    lines = String[]
    for raw in eachline(path)
        s = _off_strip(raw)
        isempty(s) || push!(lines, s)
    end
    isempty(lines) && throw(ArgumentError("$path: empty OFF file"))
    head = split(lstrip(lines[1], '﻿'))           # tolerate a UTF-8 byte order mark
    (!isempty(head) && head[1] == "OFF") || throw(ArgumentError("$path: first line must start with `OFF`, got \"$(lines[1])\""))
    pos = 1
    counts = head[2:end]
    if isempty(counts)                      # counts on the next content line
        length(lines) >= 2 || throw(ArgumentError("$path: missing vertex/face counts"))
        pos = 2
        counts = split(lines[2])
    end
    length(counts) >= 2 || throw(ArgumentError("$path: cannot read vertex/face counts"))
    nv = parse(Int, counts[1])
    nf = parse(Int, counts[2])
    length(lines) >= pos + nv + nf ||
        throw(ArgumentError("$path: expected $nv vertices and $nf faces, file is too short"))

    X = Matrix{Float64}(undef, nv, 3)
    for i in 1:nv
        tok = split(lines[pos+i])
        length(tok) >= 3 || throw(ArgumentError("$path: vertex $i has fewer than 3 coordinates"))
        for d in 1:3
            X[i, d] = parse(Float64, tok[d])
        end
    end
    tris = Vector{Vector{Int}}(undef, nf)
    for k in 1:nf
        tok = split(lines[pos+nv+k])
        n = parse(Int, tok[1])
        n == 3 || throw(ArgumentError("$path: face $k has $n vertices; only triangles are supported"))
        length(tok) >= 4 || throw(ArgumentError("$path: face $k has fewer than 3 indices"))
        t = [parse(Int, tok[2]) + 1, parse(Int, tok[3]) + 1, parse(Int, tok[4]) + 1]
        all(i -> 1 <= i <= nv, t) || throw(ArgumentError("$path: face $k has an index out of range"))
        tris[k] = t
    end
    return X, tris
end

# ---------------------------------------------------------------------------------------------
# Icosphere
# ---------------------------------------------------------------------------------------------

# Unit vector through `v` with exactly the arithmetic of `LinearAlgebra.normalize` on a
# `Vector{Float64}` (as in the prototype), using the scratch buffer `buf`.
@inline function _unit!(buf::Vector{Float64}, v1::Float64, v2::Float64, v3::Float64)
    buf[1] = v1
    buf[2] = v2
    buf[3] = v3
    normalize!(buf)
    return SVector{3,Float64}(buf[1], buf[2], buf[3])
end

"""
    icosphere(level::Integer) -> (X::Matrix{Float64}, tris::Vector{Vector{Int}})

Unit icosphere obtained by `level` midpoint subdivisions of the icosahedron
(`10·4^level + 2` nodes, `20·4^level` triangles), nodes on the unit sphere.

Port of `icosphere` in `prototype/scale.jl` (same node and face numbering, same arithmetic):
each triangle `(a, b, c)` is split into `(a, ab, ca)`, `(b, bc, ab)`, `(c, ca, bc)`,
`(ab, bc, ca)`; edge midpoints are projected onto the unit sphere.
"""
function icosphere(level::Integer)
    level >= 0 || throw(ArgumentError("level must be ≥ 0, got $level"))
    t = (1 + sqrt(5)) / 2
    buf = zeros(3)
    V = SVector{3,Float64}[_unit!(buf, Float64(v[1]), Float64(v[2]), Float64(v[3])) for v in (
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
        (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    F = NTuple{3,Int}[(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12), (2, 6, 10),
                      (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9), (4, 10, 5), (4, 5, 3),
                      (4, 3, 7), (4, 7, 9), (4, 9, 10), (5, 10, 6), (3, 5, 12), (7, 3, 11),
                      (9, 7, 8), (10, 9, 2)]
    nfinal = 10 * 4^level + 2
    sizehint!(V, nfinal)
    cache = Dict{Tuple{Int,Int},Int}()
    for _ in 1:level
        empty!(cache)
        sizehint!(cache, 3 * length(F) ÷ 2)          # number of edges
        F2 = Vector{NTuple{3,Int}}(undef, 4 * length(F))
        # midpoint node of edge (a, b); created on first use
        mid(a, b) = get!(cache, minmax(a, b)) do
            p, q = V[a], V[b]
            push!(V, _unit!(buf, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2, (p[3] + q[3]) / 2))
            length(V)
        end
        for (k, (a, b, c)) in enumerate(F)
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            F2[4k-3] = (a, ab, ca)
            F2[4k-2] = (b, bc, ab)
            F2[4k-1] = (c, ca, bc)
            F2[4k] = (ab, bc, ca)
        end
        F = F2
    end
    @assert length(V) == nfinal
    X = Matrix{Float64}(undef, length(V), 3)
    for (i, v) in enumerate(V)
        X[i, 1] = v[1]
        X[i, 2] = v[2]
        X[i, 3] = v[3]
    end
    tris = Vector{Int}[Int[f[1], f[2], f[3]] for f in F]
    return X, tris
end

# ---------------------------------------------------------------------------------------------
# Initial conditions for ψ (hydra_3d_main.jl)
# ---------------------------------------------------------------------------------------------

"""
    node_angles(x, y, z) -> (θ, φ)
    node_angles(X::AbstractMatrix, i) -> (θ, φ)

Polar and azimuthal angle of a point / of node `i` (row `i` of `X`), ported exactly from
`Hydra_General.Node2angle`, including its special case `y == 0`: `(0, 0)` if `z > 0`, else
`(π, 0)` (π returned as `Float64`, which gives identical results in all reference formulas).
"""
function node_angles(x::Real, y::Real, z::Real)
    iszero(y) && return z > 0 ? (0.0, 0.0) : (Float64(π), 0.0)
    return acos(z / sqrt(x^2 + y^2 + z^2)), sign(y) * acos(x / sqrt(x^2 + y^2))
end
node_angles(X::AbstractMatrix, i::Integer) = node_angles(X[i, 1], X[i, 2], X[i, 3])

# Nodal functions ψ(θ, φ) of hydra_3d_main.jl.
_psi_smooth(θ, φ) = min(abs(π / 2 - θ), 1.0)
_psi_step(θ, φ) = abs((θ - π / 2)) < π / 8 ? 0.0 : 1.0
_psi_monopole(θ, φ) = θ < π / 2 ? 1.0 : 0.0
_psi_dimple(θ, φ) = θ < π / 4 ? 1.0 : 0.0
_psi_cosine(θ, φ) = 0.5 + cos(3θ) / 2

"Draws `rand()` (task-local default RNG) or `rand(rng)` for every evaluation."
struct _PsiRandom{R}
    rng::R
end
(p::_PsiRandom{Nothing})(θ, φ) = rand()
(p::_PsiRandom)(θ, φ) = rand(p.rng)

# Face value = mean of the nodal function over the face's nodes, in the given node order.
# `((v1 + v2) + v3) / 3` is bit-identical to `Statistics.mean` over the 3-element generator.
function _face_means(f::F, X::AbstractMatrix, tris) where {F}
    ψ = Vector{Float64}(undef, length(tris))
    for (k, t) in enumerate(tris)
        length(t) == 3 || throw(ArgumentError("triangle $k does not have 3 nodes"))
        v1 = f(node_angles(X, t[1])...)
        v2 = f(node_angles(X, t[2])...)
        v3 = f(node_angles(X, t[3])...)
        ψ[k] = (v1 + v2 + v3) / 3
    end
    return ψ
end

"""
    initial_psi(name::Symbol, X::AbstractMatrix, tris; rng=nothing) -> Vector{Float64}

Face values of the reference initial conditions (definitions in `hydra_3d_main.jl`), with
`(θ, φ) = node_angles(X, i)`:

| `name` | nodal function |
|---|---|
| `:uniform`  | `1` (face value `1.0` everywhere, like `psiUniform`) |
| `:smooth`   | `min(abs(π/2 − θ), 1)` |
| `:step`     | `abs(θ − π/2) < π/8 ? 0 : 1` |
| `:random`   | `rand()` (or `rand(rng)`) |
| `:monopole` | `θ < π/2 ? 1 : 0` |
| `:dimple`   | `θ < π/4 ? 1 : 0` |
| `:cosine`   | `0.5 + cos(3θ)/2` |

The face value is the mean of the nodal function over the three nodes of the face, taken in
the order given by `tris` — pass the original triangles (e.g. `Spheroid.Triangles`), not the
oriented `Mesh.tris`, to reproduce the reference bit for bit. As in the reference, `:random`
draws a fresh number for every (face, node) evaluation, faces in order, nodes in triangle
order; with `rng = nothing` the task-local default RNG is used (`rand()`), so after the same
`Random.seed!` the result equals the reference `psivalsRandom`.
"""
function initial_psi(name::Symbol, X::AbstractMatrix, tris; rng=nothing)
    size(X, 2) == 3 || throw(ArgumentError("X must be N×3"))
    name === :uniform && return ones(length(tris))
    name === :smooth && return _face_means(_psi_smooth, X, tris)
    name === :step && return _face_means(_psi_step, X, tris)
    name === :random && return _face_means(_PsiRandom(rng), X, tris)
    name === :monopole && return _face_means(_psi_monopole, X, tris)
    name === :dimple && return _face_means(_psi_dimple, X, tris)
    name === :cosine && return _face_means(_psi_cosine, X, tris)
    throw(ArgumentError("unknown initial condition :$name; expected one of :uniform, :smooth, " *
                        ":step, :random, :monopole, :dimple, :cosine"))
end
