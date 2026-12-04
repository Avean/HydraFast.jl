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

"""
    load_ic(path) -> Spheroid

Read a `Hydra_General` initial condition (`.jld2` written by `SaveData`, key `"s"`, type
`Main.Spheroid`) and return it as a [`Spheroid`](@ref).
"""
function load_ic end

"""
    read_off(path) -> (X::Matrix{Float64}, tris::Vector{Vector{Int}})

Read an `.off` mesh (header `OFF nv nf 0` on line 1 or `OFF` on line 1 and counts on line 2;
faces `3 a b c`, 0-based). Returns `N×3` nodes and one-based triangles.
"""
function read_off end

"""
    icosphere(level::Integer) -> (X::Matrix{Float64}, tris::Vector{Vector{Int}})

Unit icosphere obtained by `level` midpoint subdivisions of the icosahedron
(`10·4^level + 2` nodes, `20·4^level` triangles), nodes on the unit sphere.
"""
function icosphere end

"""
    node_angles(X::AbstractMatrix, i) -> (θ, φ)

Polar and azimuthal angle of node `i`, ported exactly from `Hydra_General.Node2angle`
(including its special case `y == 0`).
"""
function node_angles end

"""
    initial_psi(name::Symbol, X::AbstractMatrix, tris; rng=nothing) -> Vector{Float64}

Face values of the reference initial conditions: `:uniform`, `:smooth`, `:step`, `:random`,
`:monopole`, `:dimple`, `:cosine` (definitions in `hydra_3d_main.jl`). The face value is the
mean of the nodal function value over the three nodes of the face, as in the reference.
"""
function initial_psi end
