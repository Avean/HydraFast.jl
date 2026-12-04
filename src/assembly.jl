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
`ntasks > 1` enables threaded assembly (M2) with per-task buffers.
"""
function Assembler end

"""
    total_volume(asm::Assembler, mesh, x) -> V
    total_volume(formula::VolumeFormula, mesh, x) -> V

Enclosed volume Σ_k V_k.
"""
function total_volume end

"""
    face_energies!(W::Vector{Float64}, mesh, x) -> W

Per-face stretching energies `W_k(x)` (without κ).
"""
function face_energies! end

"""
    stretch_energy(fm::FaceModel, mesh, x) -> Σ_k G_k(W_k(x))
"""
function stretch_energy end

"""
    assemble_gradient!(asm, mesh, fm::FaceModel, x) -> (EG, V)

Fill `asm.g = ∇Σ G_k(W_k)` and `asm.gV = ∇V`; return `EG = Σ G_k(W_k)` and the volume `V`.
No Hessian.
"""
function assemble_gradient! end

"""
    assemble!(asm, mesh, fm::FaceModel, x, c) -> (EG, V)

As [`assemble_gradient!`](@ref), and also fill `asm.S.nzval` with the sparse Hessian part
`Σ_k [G'_k ∇²W_k + G''_k ∇W_k ∇W_kᵀ] − c·∇²V`
(`c = η(V0 − V)` for the penalty, `c = p` for the constraint multiplier).
The rank-one volume term `η ∇V ∇Vᵀ` is not assembled; the solver handles it.
"""
function assemble! end
