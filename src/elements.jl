# Per-triangle quantities: stretching energy W, volume V, and their derivatives.
#
# Element input is the 9-vector y = [x1; x2; x3] of the triangle's (oriented) node positions.

"""Backend for element derivatives."""
abstract type ElementBackend end
"""Element derivatives with ForwardDiff on `SVector{9}` (reference implementation)."""
struct ADElements <: ElementBackend end
"""Hand-derived element derivatives (M5); ForwardDiff stays the test oracle."""
struct AnalyticElements <: ElementBackend end

"""Formula for the enclosed volume."""
abstract type VolumeFormula end
"""Signed volume Σ det(x1,x2,x3)/6 with oriented triangles (default)."""
struct SignedVolume <: VolumeFormula end
"""Reference formula Σ|det(x1,x2,x3)|/6 (`Hydra_General.SphereVolume`)."""
struct AbsVolume <: VolumeFormula end

"""
    element_backend(o::Options) -> ElementBackend
"""
element_backend(o::Options) = o.elements === :analytic ? AnalyticElements() : ADElements()

"""
    volume_formula(o::Options) -> VolumeFormula
"""
volume_formula(o::Options) = o.volume_formula === :legacy_abs ? AbsVolume() : SignedVolume()

"""
    dofs(t::SVector{3,Int}) -> SVector{9,Int}

Global interleaved DOF indices of a triangle.
"""
@inline dofs(t::SVector{3,Int}) = SVector(3t[1] - 2, 3t[1] - 1, 3t[1], 3t[2] - 2, 3t[2] - 1, 3t[2],
                                         3t[3] - 2, 3t[3] - 1, 3t[3])

"""
    gather(x, t) -> SVector{9,Float64}

Element vector `[x1; x2; x3]` of triangle `t` from the global DOF vector `x`.
"""
@inline function gather(x::AbstractVector, t::SVector{3,Int})
    d = dofs(t)
    return SVector{9}(ntuple(a -> @inbounds(x[d[a]]), Val(9)))
end

"""
    element_energy(y::SVector{9}, g0inv, A0) -> W

Stretching energy of one triangle, `W = A0·(tr G² + (tr G)²)` with
`G = (g·g0⁻¹ − I)/2`, `g = [e_i·e_j]`, `e1 = x2 − x1`, `e2 = x3 − x1`.
Identical to `Hydra_General.StretchEnergy` (which builds the same invariants via a 2D projection).
"""
function element_energy end

"""
    element_grad(backend, y, g0inv, A0) -> (W, ∇W::SVector{9})
"""
function element_grad end

"""
    element_hess(backend, y, g0inv, A0) -> (W, ∇W::SVector{9}, ∇²W::SMatrix{9,9})
"""
function element_hess end

"""
    element_volume(formula, y::SVector{9}) -> V

Volume contribution of one triangle: `det(x1,x2,x3)/6` (`SignedVolume`) or its absolute value
(`AbsVolume`).
"""
function element_volume end

"""
    volume_grad(backend, formula, y) -> (V, ∇V::SVector{9})
"""
function volume_grad end

"""
    volume_hess(backend, formula, y) -> (V, ∇V::SVector{9}, ∇²V::SMatrix{9,9})
"""
function volume_hess end
