# Global assembly: energy, gradient and sparse Hessian from element contributions.
#
# The stretching part of the energy is written as Σ_k G_k(W_k(x)) with a scalar function G_k per
# face ("face model"). Plain equilibrium: G_k(w) = κ_k·w. TR-BDF2 stage (M3): see `StageFaces`.
# Element Hessian of G_k(W_k): G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ.

"""Per-face scalar energy model `G_k(w)` applied to the stretching energy `W_k`."""
abstract type FaceModel end

"""
    LinearFaces(κ::Vector{Float64})

`G_k(w) = κ_k·w` — the reference energy with fixed ψ (κ_k = κ(ψ_k)).
"""
struct LinearFaces <: FaceModel
    κ::Vector{Float64}
end

"""
    StageFaces(a::Vector{Float64}, b::Vector{Float64}, p::Params)

Implicit stage with `ψ_k = a_k + b_k·W_k(x)`:
`G_k(w) = κ0·w + κ1·e^{−β a_k}·(1 − e^{−β b_k w})/(β b_k)`, so that `G_k'(w) = κ(a_k + b_k w)`.
Minimising `Σ G_k(W_k) + volume term` solves the coupled implicit stage (TASK.md M3).
Requires `b_k > 0`.
"""
struct StageFaces <: FaceModel
    a::Vector{Float64}
    b::Vector{Float64}
    p::Params
end

@inline face_G(f::LinearFaces, k, w) = @inbounds f.κ[k] * w
@inline face_dG(f::LinearFaces, k, w) = @inbounds f.κ[k]
@inline face_d2G(f::LinearFaces, k, w) = 0.0

@inline function face_G(f::StageFaces, k, w)
    p = f.p
    a = @inbounds f.a[k]
    b = @inbounds f.b[k]
    return p.κ0 * w + p.κ1 * exp(-p.β * a) * (-expm1(-p.β * b * w)) / (p.β * b)
end
@inline face_dG(f::StageFaces, k, w) = @inbounds kappa(f.p, f.a[k] + f.b[k] * w)
@inline face_d2G(f::StageFaces, k, w) = @inbounds f.b[k] * dkappa(f.p, f.a[k] + f.b[k] * w)

# ---------------------------------------------------------------------------------------------
# Static partition of the work for threaded assembly ("owner computes").
#
# Every node is owned by exactly one task; the parts are compact patches of the surface
# (recursive coordinate bisection of the reference positions). Task c processes, in increasing
# face index, every face that touches one of its nodes, and writes only
#   - the Hessian columns of its own DOFs (in CSC storage a contiguous range of S.nzval per node),
#   - the entries of g and gV of its own DOFs.
# No two tasks write the same memory, so there is no reduction and no colouring. Every matrix
# and gradient entry receives exactly the same contributions in the same order (increasing face
# index) as in the serial loop, so S, g and gV are bitwise identical to the serial assembly.
# A face whose nodes belong to several tasks is evaluated by each of them (redundant element
# work, a few per cent for large meshes). The scalar sums (Σ G_k, Σ V_k) count each face once,
# in the task that owns its first node, and are combined in task order: they differ from the
# serial sums only by round-off, and every Assembler method (assemble!, assemble_gradient!,
# total_volume, energy_volume) uses the same order, so they are consistent with each other.
# ---------------------------------------------------------------------------------------------

"""
    TaskPartition

Static partition of the assembly work of a mesh into `ntasks` parts (see the comment above
[`Assembler`](@ref)): node owners, the nodes of each part (`nodes[nodeptr[c]:nodeptr[c+1]-1]`),
the faces each part touches (`faces[faceptr[c]:faceptr[c+1]-1]`, increasing) with a bit mask
of the face's local nodes owned by the part (`mask`, bit `l−1` for local node `l`), and a
per-task buffer for partial sums (one cache line per task).
"""
struct TaskPartition
    ntasks::Int
    owner::Vector{Int32}
    nodeptr::Vector{Int}
    nodes::Vector{Int32}
    faceptr::Vector{Int}
    faces::Vector{Int32}
    mask::Vector{UInt8}
    partial::Vector{Float64}
end

const _PARTIAL_STRIDE = 8          # Float64 per task in `partial` (64-byte cache line)

# Recursive coordinate bisection of the nodes `idx` into `nparts` parts numbered from `first`:
# split along the coordinate of largest extent, part sizes proportional to the part counts.
function _rcb!(owner::Vector{Int32}, X0::Vector{Float64}, idx::AbstractVector{Int},
               nparts::Int, first::Int)
    if nparts == 1 || length(idx) <= 1
        for i in idx
            owner[i] = first
        end
        return owner
    end
    lo = [Inf, Inf, Inf]
    hi = [-Inf, -Inf, -Inf]
    for i in idx, d in 1:3
        v = X0[3(i-1)+d]
        lo[d] = min(lo[d], v)
        hi[d] = max(hi[d], v)
    end
    dim = argmax(hi .- lo)
    sort!(idx; by=i -> (X0[3(i-1)+dim], i))      # ties broken by index: deterministic
    n1 = nparts ÷ 2
    m = round(Int, length(idx) * n1 / nparts)
    _rcb!(owner, X0, view(idx, 1:m), n1, first)
    _rcb!(owner, X0, view(idx, m+1:length(idx)), nparts - n1, first + n1)
    return owner
end

"""
    TaskPartition(mesh::Mesh, ntasks::Integer)

Owner-computes partition of `mesh` into `ntasks` compact parts of (nearly) equal node count.
"""
function TaskPartition(mesh::Mesh, ntasks::Integer)
    nt = Int(ntasks)
    nt >= 1 || throw(ArgumentError("ntasks must be ≥ 1, got $nt"))
    N = nnodes(mesh)
    owner = Vector{Int32}(undef, N)
    _rcb!(owner, mesh.X0, collect(1:N), nt, 1)
    # nodes of each part, increasing
    nodeptr = zeros(Int, nt + 1)
    for i in 1:N
        nodeptr[owner[i]+1] += 1
    end
    nodeptr[1] = 1
    cumsum!(nodeptr, nodeptr)
    nodes = Vector{Int32}(undef, N)
    fill_n = copy(nodeptr)
    for i in 1:N
        o = owner[i]
        nodes[fill_n[o]] = i
        fill_n[o] += 1
    end
    # faces touching each part, increasing face index; a face is listed once per distinct
    # owner of its nodes
    tris = mesh.tris
    faceptr = zeros(Int, nt + 1)
    for t in tris
        o1, o2, o3 = owner[t[1]], owner[t[2]], owner[t[3]]
        faceptr[o1+1] += 1
        o2 != o1 && (faceptr[o2+1] += 1)
        (o3 != o1 && o3 != o2) && (faceptr[o3+1] += 1)
    end
    faceptr[1] = 1
    cumsum!(faceptr, faceptr)
    nf = faceptr[end] - 1
    faces = Vector{Int32}(undef, nf)
    mask = Vector{UInt8}(undef, nf)
    fill_f = copy(faceptr)
    for (k, t) in enumerate(tris)
        o1, o2, o3 = owner[t[1]], owner[t[2]], owner[t[3]]
        for (l, o) in enumerate((o1, o2, o3))
            (l == 2 && o == o1) && continue                  # owner already listed
            (l == 3 && (o == o1 || o == o2)) && continue
            q = fill_f[o]
            faces[q] = k
            mask[q] = UInt8((o1 == o) | ((o2 == o) << 1) | ((o3 == o) << 2))
            fill_f[o] = q + 1
        end
    end
    return TaskPartition(nt, owner, nodeptr, nodes, faceptr, faces, mask,
                         zeros(_PARTIAL_STRIDE * nt))
end

"""
    Assembler(mesh::Mesh; backend=AnalyticElements(), vformula=SignedVolume(), ntasks=1, minfaces=256)

Precomputed sparsity pattern of the `3N×3N` Hessian (full symmetric storage), the map from
element entries to `nzval` (`pos[81(k−1) + 9(b−1) + a]` for element `k`, local row `a`,
local column `b`), and the output buffers:
- `S::SparseMatrixCSC{Float64,Int}` — sparse Hessian part (see [`assemble!`](@ref)),
- `g::Vector{Float64}` — gradient of the stretching part Σ G_k(W_k),
- `gV::Vector{Float64}` — gradient of the volume ∇V.

The pattern holds every coupling of two DOFs that share a triangle, plus the full diagonal
(so it stays structurally non-singular even if a node belongs to no triangle).
`backend` selects the element derivatives ([`AnalyticElements`](@ref), the default, or [`ADElements`](@ref)),
`vformula` the volume formula ([`SignedVolume`](@ref) or [`AbsVolume`](@ref)).

Threads: with `ntasks > 1` the assembly (`assemble!`, `assemble_gradient!`, and the energy and
volume sums) runs in `asm.part.ntasks = min(ntasks, ntris ÷ minfaces)` tasks (at least 1) on
the default thread pool (`Threads.@spawn :default`), with a static owner-computes partition
([`TaskPartition`](@ref)): deterministic, no reduction buffers, and S, g, gV bitwise identical
to the serial assembly (the energy and volume sums differ by round-off only).
`ntasks` may exceed the number of threads (the tasks then share the threads).
"""
struct Assembler{B<:ElementBackend,F<:VolumeFormula}
    S::SparseMatrixCSC{Float64,Int}
    pos::Vector{Int}
    g::Vector{Float64}
    gV::Vector{Float64}
    backend::B
    vformula::F
    ntasks::Int
    part::TaskPartition
end

function Assembler(mesh::Mesh; backend::ElementBackend=AnalyticElements(),
                   vformula::VolumeFormula=SignedVolume(), ntasks::Integer=1,
                   minfaces::Integer=256)
    ntasks >= 1 || throw(ArgumentError("ntasks must be ≥ 1, got $ntasks"))
    minfaces >= 1 || throw(ArgumentError("minfaces must be ≥ 1, got $minfaces"))
    S, pos = hessian_pattern(mesh)
    n = ndofs(mesh)
    nparts = clamp(ntris(mesh) ÷ minfaces, 1, Int(ntasks))
    return Assembler(S, pos, zeros(n), zeros(n), backend, vformula, Int(ntasks),
                     TaskPartition(mesh, nparts))
end

"""
    nparts(asm::Assembler) -> number of assembly tasks actually used (1 = serial)
"""
nparts(asm::Assembler) = asm.part.ntasks

"""
    hessian_pattern(mesh::Mesh) -> (S::SparseMatrixCSC{Float64,Int}, pos::Vector{Int})

Sparsity pattern of the element Hessians (full symmetric storage, all values zero) and the
map `pos[81(k−1) + 9(b−1) + a]` = index into `S.nzval` of the entry
`(dofs(tris[k])[a], dofs(tris[k])[b])`.
"""
function hessian_pattern(mesh::Mesh)
    n = ndofs(mesh)
    M = ntris(mesh)
    ne = 81M
    I = Vector{Int}(undef, ne + n)
    J = Vector{Int}(undef, ne + n)
    e = 0
    for t in mesh.tris
        d = dofs(t)
        for b in 1:9, a in 1:9
            e += 1
            I[e] = d[a]
            J[e] = d[b]
        end
    end
    for i in 1:n                      # structural diagonal
        I[ne+i] = i
        J[ne+i] = i
    end
    S = sparse(I, J, ones(length(I)), n, n)   # duplicates are summed; values reset below
    rowval = S.rowval
    colptr = S.colptr
    pos = Vector{Int}(undef, ne)
    for e in 1:ne
        lo = colptr[J[e]]
        hi = colptr[J[e]+1] - 1
        p = searchsortedfirst(rowval, I[e], lo, hi, Base.Order.Forward)
        (p <= hi && rowval[p] == I[e]) || error("hessian_pattern: entry ($(I[e]), $(J[e])) not found")
        pos[e] = p
    end
    fill!(S.nzval, 0.0)
    return S, pos
end

@noinline function _throw_size(what, n, expected)
    throw(DimensionMismatch("$what has length $n, expected $expected"))
end

@inline function _check_x(mesh::Mesh, x::AbstractVector)
    length(x) == ndofs(mesh) || _throw_size("x", length(x), ndofs(mesh))
    return nothing
end

# The face models index their vectors with @inbounds, so check the lengths once up front.
@inline function _check_fm(f::LinearFaces, mesh::Mesh)
    length(f.κ) == ntris(mesh) || _throw_size("LinearFaces.κ", length(f.κ), ntris(mesh))
    return nothing
end
@inline function _check_fm(f::StageFaces, mesh::Mesh)
    length(f.a) == ntris(mesh) || _throw_size("StageFaces.a", length(f.a), ntris(mesh))
    length(f.b) == ntris(mesh) || _throw_size("StageFaces.b", length(f.b), ntris(mesh))
    return nothing
end
_check_fm(::FaceModel, ::Mesh) = nothing   # other face models check themselves

@inline function _check_asm(asm::Assembler, mesh::Mesh, x::AbstractVector)
    _check_x(mesh, x)
    length(asm.g) == ndofs(mesh) || _throw_size("asm.g", length(asm.g), ndofs(mesh))
    length(asm.gV) == ndofs(mesh) || _throw_size("asm.gV", length(asm.gV), ndofs(mesh))
    length(asm.pos) == 81 * ntris(mesh) || _throw_size("asm.pos", length(asm.pos), 81 * ntris(mesh))
    _check_part(asm, mesh)
    return nothing
end

# The per-task kernels index with the partition's node and face numbers.
@inline function _check_part(asm::Assembler, mesh::Mesh)
    P = asm.part
    length(P.owner) == nnodes(mesh) || _throw_size("asm.part.owner", length(P.owner), nnodes(mesh))
    P.faceptr[end] - 1 <= 3 * ntris(mesh) || _throw_size("asm.part.faces", P.faceptr[end] - 1, ntris(mesh))
    return nothing
end


# ---------------------------------------------------------------------------------------------
# Running the per-task work
# ---------------------------------------------------------------------------------------------

# Run f(1), …, f(n), each in its own task on the default thread pool (never on the interactive
# pool, so a GUI thread stays free). Waits for all tasks, then rethrows the first failure.
# The work of task c is fixed by the static partition, so the result does not depend on the
# scheduling or on the number of threads.
function _run_tasks(f::F, n::Int) where {F}
    if n == 1
        f(1)
        return nothing
    end
    tasks = Vector{Task}(undef, n)
    for c in 1:n
        tasks[c] = Threads.@spawn :default f(c)
    end
    err = nothing
    for t in tasks
        try
            wait(t)
        catch e
            err === nothing && (err = e)
        end
    end
    err === nothing || throw(err)
    return nothing
end

# Σ G_k and Σ V_k from the per-task partial sums, in task order (deterministic).
function _sum_partials(P::TaskPartition)
    EG = 0.0
    V = 0.0
    @inbounds for c in 1:P.ntasks
        o = _PARTIAL_STRIDE * (c - 1)
        EG += P.partial[o+1]
        V += P.partial[o+2]
    end
    return EG, V
end

@inline function _store_partials!(P::TaskPartition, ci::Int, EG::Float64, V::Float64)
    o = _PARTIAL_STRIDE * (ci - 1)
    @inbounds P.partial[o+1] = EG
    @inbounds P.partial[o+2] = V
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Energies and volume (no derivatives). Generic in the element type of x.
# ---------------------------------------------------------------------------------------------

"""
    total_volume(asm::Assembler, mesh, x) -> V
    total_volume(formula::VolumeFormula, mesh, x) -> V

Enclosed volume Σ_k V_k (with `asm.vformula` in the first form; threaded and summed in the
order of `asm.part` if the assembler uses several tasks).
"""
function total_volume(formula::VolumeFormula, mesh::Mesh, x::AbstractVector{T}) where {T<:Real}
    _check_x(mesh, x)
    tris = mesh.tris
    V = zero(float(T))
    @inbounds for k in eachindex(tris)
        V += element_volume(formula, gather(x, tris[k]))
    end
    return V
end
total_volume(asm::Assembler, mesh::Mesh, x::AbstractVector) = total_volume(asm.vformula, mesh, x)
function total_volume(asm::Assembler, mesh::Mesh, x::AbstractVector{Float64})
    nparts(asm) == 1 && return total_volume(asm.vformula, mesh, x)
    _check_x(mesh, x)
    _check_part(asm, mesh)
    _run_tasks(ci -> _energy_volume_task!(asm, mesh, nothing, x, ci), nparts(asm))
    return _sum_partials(asm.part)[2]
end

"""
    face_energies!(W::Vector{Float64}, mesh, x) -> W

Per-face stretching energies `W_k(x)` (without κ).
"""
function face_energies!(W::AbstractVector, mesh::Mesh, x::AbstractVector,
                        mat::Material=LegacyMaterial())
    _check_x(mesh, x)
    length(W) == ntris(mesh) || _throw_size("W", length(W), ntris(mesh))
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    @inbounds for k in eachindex(tris)
        W[k] = element_energy(mat, gather(x, tris[k]), g0inv[k], A0[k])
    end
    return W
end

"""
    stretch_energy(fm::FaceModel, mesh, x, mat=LegacyMaterial()) -> Σ_k G_k(W_k(x))
"""
function stretch_energy(fm::FaceModel, mesh::Mesh, x::AbstractVector{T},
                        mat::Material=LegacyMaterial()) where {T<:Real}
    _check_x(mesh, x)
    _check_fm(fm, mesh)
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    E = zero(float(T))
    @inbounds for k in eachindex(tris)
        W = element_energy(mat, gather(x, tris[k]), g0inv[k], A0[k])
        E += face_G(fm, k, W)
    end
    return E
end

"""
    energy_volume(asm::Assembler, mesh, fm::FaceModel, x) -> (EG, V)

`EG = Σ_k G_k(W_k(x))` and the volume `V` in one pass (threaded if `asm` uses several tasks).
The sums are formed in the same order as in [`assemble!`](@ref) and
[`assemble_gradient!`](@ref) with the same assembler, so the values agree bitwise with theirs.
"""
function energy_volume(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64})
    _check_x(mesh, x)
    _check_fm(fm, mesh)
    if nparts(asm) == 1
        tris = mesh.tris
        vf = asm.vformula
        mat = material(asm.backend)
        EG = 0.0
        V = 0.0
        @inbounds for k in eachindex(tris)
            y = gather(x, tris[k])
            EG += face_G(fm, k, element_energy(mat, y, mesh.g0inv[k], mesh.A0[k]))
            V += element_volume(vf, y)
        end
        return EG, V
    end
    _check_part(asm, mesh)
    _run_tasks(ci -> _energy_volume_task!(asm, mesh, fm, x, ci), nparts(asm))
    return _sum_partials(asm.part)
end

@inline _face_energy(::Nothing, mat::Material, mesh::Mesh, k::Int, y) = 0.0
@inline _face_energy(fm::FaceModel, mat::Material, mesh::Mesh, k::Int, y) =
    @inbounds face_G(fm, k, element_energy(mat, y, mesh.g0inv[k], mesh.A0[k]))

# Partial sums Σ G_k, Σ V_k over the faces counted by task ci (fm === nothing: volume only).
function _energy_volume_task!(asm::Assembler, mesh::Mesh, fm, x::AbstractVector{Float64}, ci::Int)
    P = asm.part
    vf = asm.vformula
    tris = mesh.tris
    EG = 0.0
    V = 0.0
    @inbounds for q in P.faceptr[ci]:(P.faceptr[ci+1]-1)
        isodd(P.mask[q]) || continue           # counted by the owner of its first node
        k = Int(P.faces[q])
        y = gather(x, tris[k])
        EG += _face_energy(fm, material(asm.backend), mesh, k, y)
        V += element_volume(vf, y)
    end
    _store_partials!(P, ci, EG, V)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Gradient and Hessian assembly.
#
# The element contributions are computed by `_element_gradient` / `_element_hessian` in every
# path (serial and per task), so all paths add bitwise identical numbers. The kernels are also
# the function barrier: everything inside is specialised on the concrete backend, volume formula
# and face model. They use @inbounds throughout; the callers check all sizes.
# ---------------------------------------------------------------------------------------------

# (G_k, V_k, ∇G_k = G'_k ∇W_k, ∇V_k) of face k.
@inline function _element_gradient(backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                   fm::FaceModel, x::AbstractVector{Float64}, k::Int)
    @inbounds begin
        y = gather(x, mesh.tris[k])
        W, gW = element_grad(backend, y, mesh.g0inv[k], mesh.A0[k])
    end
    Vk, gVk = volume_grad(backend, vf, y)
    return face_G(fm, k, W), Vk, face_dG(fm, k, W) * gW, gVk
end

# (G_k, V_k, ∇G_k, ∇V_k, element Hessian G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ − c ∇²V_k) of face k.
@inline function _element_hessian(backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                  fm::FaceModel, x::AbstractVector{Float64}, c::Float64, k::Int)
    @inbounds begin
        y = gather(x, mesh.tris[k])
        W, gW, HW = element_hess(backend, y, mesh.g0inv[k], mesh.A0[k])
    end
    Vk, gVk, HVk = volume_hess(backend, vf, y)
    dG = face_dG(fm, k, W)
    d2G = face_d2G(fm, k, W)
    return face_G(fm, k, W), Vk, dG * gW, gVk, dG * HW + d2G * (gW * gW') - c * HVk
end

# Add the contributions of faces `ks` to g (∇Σ G_k) and gV (∇V); return (Σ G_k, Σ V_k).
function _assemble_gradient_kernel!(g::AbstractVector{Float64}, gV::AbstractVector{Float64},
                                    backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                    fm::FaceModel, x::AbstractVector{Float64}, ks)
    tris = mesh.tris
    EG = 0.0
    V = 0.0
    @inbounds for k in ks
        Gk, Vk, ge, gVk = _element_gradient(backend, vf, mesh, fm, x, k)
        EG += Gk
        V += Vk
        d = dofs(tris[k])
        for a in 1:9
            g[d[a]] += ge[a]
            gV[d[a]] += gVk[a]
        end
    end
    return EG, V
end

# As `_assemble_gradient_kernel!`, and add the element Hessians
# G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ − c ∇²V_k to nz (= S.nzval) through the map `pos`.
function _assemble_hessian_kernel!(nz::AbstractVector{Float64}, g::AbstractVector{Float64},
                                   gV::AbstractVector{Float64}, pos::AbstractVector{<:Integer},
                                   backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                   fm::FaceModel, x::AbstractVector{Float64}, c::Float64, ks)
    tris = mesh.tris
    EG = 0.0
    V = 0.0
    @inbounds for k in ks
        Gk, Vk, ge, gVk, He = _element_hessian(backend, vf, mesh, fm, x, c, k)
        EG += Gk
        V += Vk
        d = dofs(tris[k])
        for a in 1:9
            g[d[a]] += ge[a]
            gV[d[a]] += gVk[a]
        end
        o = 81 * (k - 1)
        for j in 1:81                 # He[j] is local entry (a, b) with j = 9(b−1) + a
            nz[pos[o+j]] += He[j]
        end
    end
    return EG, V
end

# Per-task kernels (owner computes). Task ci first zeroes the entries it owns (no other task
# touches them), then adds, face by face in increasing index, the contributions to its own
# DOFs: gradient rows and Hessian columns of the face's local nodes whose bit is set in the
# mask. A Hessian column of local node l holds the local entries j = 27(l−1)+1 … 27l.
@inline function _zero_owned!(nz, g::Vector{Float64}, gV::Vector{Float64},
                              colptr::Vector{Int}, P::TaskPartition, ci::Int)
    @inbounds for q in P.nodeptr[ci]:(P.nodeptr[ci+1]-1)
        i = Int(P.nodes[q])
        if nz !== nothing
            for p in colptr[3i-2]:(colptr[3i+1]-1)      # the 3 columns of node i (contiguous)
                nz[p] = 0.0
            end
        end
        for r in (3i-2):(3i)
            g[r] = 0.0
            gV[r] = 0.0
        end
    end
    return nothing
end

function _gradient_task!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64}, ci::Int)
    P = asm.part
    g = asm.g
    gV = asm.gV
    tris = mesh.tris
    _zero_owned!(nothing, g, gV, asm.S.colptr, P, ci)
    EG = 0.0
    V = 0.0
    @inbounds for q in P.faceptr[ci]:(P.faceptr[ci+1]-1)
        k = Int(P.faces[q])
        m = P.mask[q]
        Gk, Vk, ge, gVk = _element_gradient(asm.backend, asm.vformula, mesh, fm, x, k)
        if isodd(m)
            EG += Gk
            V += Vk
        end
        d = dofs(tris[k])
        for l in 1:3
            (m >> (l - 1)) & 0x01 == 0x01 || continue
            for a in (3l-2):(3l)
                g[d[a]] += ge[a]
                gV[d[a]] += gVk[a]
            end
        end
    end
    _store_partials!(P, ci, EG, V)
    return nothing
end

function _hessian_task!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64},
                        c::Float64, ci::Int)
    P = asm.part
    g = asm.g
    gV = asm.gV
    nz = asm.S.nzval
    pos = asm.pos
    tris = mesh.tris
    _zero_owned!(nz, g, gV, asm.S.colptr, P, ci)
    EG = 0.0
    V = 0.0
    @inbounds for q in P.faceptr[ci]:(P.faceptr[ci+1]-1)
        k = Int(P.faces[q])
        m = P.mask[q]
        Gk, Vk, ge, gVk, He = _element_hessian(asm.backend, asm.vformula, mesh, fm, x, c, k)
        if isodd(m)
            EG += Gk
            V += Vk
        end
        d = dofs(tris[k])
        o = 81 * (k - 1)
        for l in 1:3
            (m >> (l - 1)) & 0x01 == 0x01 || continue
            for a in (3l-2):(3l)
                g[d[a]] += ge[a]
                gV[d[a]] += gVk[a]
            end
            for j in (27l-26):(27l)
                nz[pos[o+j]] += He[j]
            end
        end
    end
    _store_partials!(P, ci, EG, V)
    return nothing
end

"""
    assemble_gradient!(asm, mesh, fm::FaceModel, x) -> (EG, V)

Fill `asm.g = ∇Σ G_k(W_k)` and `asm.gV = ∇V`; return `EG = Σ G_k(W_k)` and the volume `V`.
No Hessian. Threaded if `asm` uses several tasks (see [`Assembler`](@ref)).
"""
function assemble_gradient!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64})
    _check_asm(asm, mesh, x)
    _check_fm(fm, mesh)
    if nparts(asm) == 1
        fill!(asm.g, 0.0)
        fill!(asm.gV, 0.0)
        return _assemble_gradient_kernel!(asm.g, asm.gV, asm.backend, asm.vformula, mesh, fm,
                                          x, 1:ntris(mesh))
    end
    _run_tasks(ci -> _gradient_task!(asm, mesh, fm, x, ci), nparts(asm))
    return _sum_partials(asm.part)
end

"""
    assemble!(asm, mesh, fm::FaceModel, x, c) -> (EG, V)

As [`assemble_gradient!`](@ref), and also fill `asm.S.nzval` with the sparse Hessian part
`Σ_k [G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ] − c·∇²V`
(`c = η(V0 − V)` for the penalty, `c = p` for the constraint multiplier).
The rank-one volume term `η ∇V ∇Vᵀ` is not assembled; the solver handles it.
Threaded if `asm` uses several tasks (see [`Assembler`](@ref)).
"""
function assemble!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64}, c::Real)
    _check_asm(asm, mesh, x)
    _check_fm(fm, mesh)
    cf = Float64(c)
    if nparts(asm) == 1
        nz = nonzeros(asm.S)
        fill!(nz, 0.0)
        fill!(asm.g, 0.0)
        fill!(asm.gV, 0.0)
        return _assemble_hessian_kernel!(nz, asm.g, asm.gV, asm.pos, asm.backend, asm.vformula,
                                         mesh, fm, x, cf, 1:ntris(mesh))
    end
    _run_tasks(ci -> _hessian_task!(asm, mesh, fm, x, cf, ci), nparts(asm))
    return _sum_partials(asm.part)
end
