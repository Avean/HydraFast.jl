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

"""
    Assembler(mesh::Mesh; backend=ADElements(), vformula=SignedVolume(), ntasks=1)

Precomputed sparsity pattern of the `3N×3N` Hessian (full symmetric storage), the map from
element entries to `nzval` (`pos[81(k−1) + 9(b−1) + a]` for element `k`, local row `a`,
local column `b`), and the output buffers:
- `S::SparseMatrixCSC{Float64,Int}` — sparse Hessian part (see [`assemble!`](@ref)),
- `g::Vector{Float64}` — gradient of the stretching part Σ G_k(W_k),
- `gV::Vector{Float64}` — gradient of the volume ∇V.

The pattern holds every coupling of two DOFs that share a triangle, plus the full diagonal
(so it stays structurally non-singular even if a node belongs to no triangle).
`backend` selects the element derivatives ([`ADElements`](@ref) or [`AnalyticElements`](@ref)),
`vformula` the volume formula ([`SignedVolume`](@ref) or [`AbsVolume`](@ref)).
`ntasks > 1` enables threaded assembly (M2) with per-task buffers; it is stored but the
assembly is currently serial.
"""
struct Assembler{B<:ElementBackend,F<:VolumeFormula}
    S::SparseMatrixCSC{Float64,Int}
    pos::Vector{Int}
    g::Vector{Float64}
    gV::Vector{Float64}
    backend::B
    vformula::F
    ntasks::Int
end

function Assembler(mesh::Mesh; backend::ElementBackend=ADElements(),
                   vformula::VolumeFormula=SignedVolume(), ntasks::Integer=1)
    ntasks >= 1 || throw(ArgumentError("ntasks must be ≥ 1, got $ntasks"))
    S, pos = hessian_pattern(mesh)
    n = ndofs(mesh)
    return Assembler(S, pos, zeros(n), zeros(n), backend, vformula, Int(ntasks))
end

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
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Energies and volume (no derivatives). Generic in the element type of x.
# ---------------------------------------------------------------------------------------------

"""
    total_volume(asm::Assembler, mesh, x) -> V
    total_volume(formula::VolumeFormula, mesh, x) -> V

Enclosed volume Σ_k V_k (with `asm.vformula` in the first form).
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

"""
    face_energies!(W::Vector{Float64}, mesh, x) -> W

Per-face stretching energies `W_k(x)` (without κ).
"""
function face_energies!(W::AbstractVector, mesh::Mesh, x::AbstractVector)
    _check_x(mesh, x)
    length(W) == ntris(mesh) || _throw_size("W", length(W), ntris(mesh))
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    @inbounds for k in eachindex(tris)
        W[k] = element_energy(gather(x, tris[k]), g0inv[k], A0[k])
    end
    return W
end

"""
    stretch_energy(fm::FaceModel, mesh, x) -> Σ_k G_k(W_k(x))
"""
function stretch_energy(fm::FaceModel, mesh::Mesh, x::AbstractVector{T}) where {T<:Real}
    _check_x(mesh, x)
    _check_fm(fm, mesh)
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    E = zero(float(T))
    @inbounds for k in eachindex(tris)
        W = element_energy(gather(x, tris[k]), g0inv[k], A0[k])
        E += face_G(fm, k, W)
    end
    return E
end

# ---------------------------------------------------------------------------------------------
# Gradient and Hessian assembly.
#
# The kernels work on an arbitrary range of faces `ks` and write into the buffers they are
# given, so the threaded assembly (M2) can call them with per-task buffers. They are also the
# function barrier: everything inside is specialised on the concrete backend, volume formula
# and face model. They use @inbounds throughout; the callers check all sizes.
# ---------------------------------------------------------------------------------------------

# Add the contributions of faces `ks` to g (∇Σ G_k) and gV (∇V); return (Σ G_k, Σ V_k).
function _assemble_gradient_kernel!(g::AbstractVector{Float64}, gV::AbstractVector{Float64},
                                    backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                    fm::FaceModel, x::AbstractVector{Float64}, ks)
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    EG = 0.0
    V = 0.0
    @inbounds for k in ks
        t = tris[k]
        d = dofs(t)
        y = gather(x, t)
        W, gW = element_grad(backend, y, g0inv[k], A0[k])
        Vk, gVk = volume_grad(backend, vf, y)
        EG += face_G(fm, k, W)
        V += Vk
        ge = face_dG(fm, k, W) * gW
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
                                   gV::AbstractVector{Float64}, pos::Vector{Int},
                                   backend::ElementBackend, vf::VolumeFormula, mesh::Mesh,
                                   fm::FaceModel, x::AbstractVector{Float64}, c::Float64, ks)
    tris = mesh.tris
    g0inv = mesh.g0inv
    A0 = mesh.A0
    EG = 0.0
    V = 0.0
    @inbounds for k in ks
        t = tris[k]
        d = dofs(t)
        y = gather(x, t)
        W, gW, HW = element_hess(backend, y, g0inv[k], A0[k])
        Vk, gVk, HVk = volume_hess(backend, vf, y)
        EG += face_G(fm, k, W)
        V += Vk
        dG = face_dG(fm, k, W)
        d2G = face_d2G(fm, k, W)
        ge = dG * gW
        He = dG * HW + d2G * (gW * gW') - c * HVk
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

"""
    assemble_gradient!(asm, mesh, fm::FaceModel, x) -> (EG, V)

Fill `asm.g = ∇Σ G_k(W_k)` and `asm.gV = ∇V`; return `EG = Σ G_k(W_k)` and the volume `V`.
No Hessian.
"""
function assemble_gradient!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64})
    _check_asm(asm, mesh, x)
    _check_fm(fm, mesh)
    fill!(asm.g, 0.0)
    fill!(asm.gV, 0.0)
    # serial path; threaded assembly for asm.ntasks > 1 is M2
    return _assemble_gradient_kernel!(asm.g, asm.gV, asm.backend, asm.vformula, mesh, fm, x,
                                      1:ntris(mesh))
end

"""
    assemble!(asm, mesh, fm::FaceModel, x, c) -> (EG, V)

As [`assemble_gradient!`](@ref), and also fill `asm.S.nzval` with the sparse Hessian part
`Σ_k [G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ] − c·∇²V`
(`c = η(V0 − V)` for the penalty, `c = p` for the constraint multiplier).
The rank-one volume term `η ∇V ∇Vᵀ` is not assembled; the solver handles it.
"""
function assemble!(asm::Assembler, mesh::Mesh, fm::FaceModel, x::AbstractVector{Float64}, c::Real)
    _check_asm(asm, mesh, x)
    _check_fm(fm, mesh)
    nz = nonzeros(asm.S)
    fill!(nz, 0.0)
    fill!(asm.g, 0.0)
    fill!(asm.gV, 0.0)
    # serial path; threaded assembly for asm.ntasks > 1 is M2
    return _assemble_hessian_kernel!(nz, asm.g, asm.gV, asm.pos, asm.backend, asm.vformula,
                                     mesh, fm, x, Float64(c), 1:ntris(mesh))
end
