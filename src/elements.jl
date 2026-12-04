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

# ---------------------------------------------------------------------------------------------
# Element functions (generic in the number type, so they can be differentiated)
# ---------------------------------------------------------------------------------------------

"""
    edge_vectors(y::SVector{9}) -> SVector{6}

Edge vectors `[e1; e2]` with `e1 = x2 − x1`, `e2 = x3 − x1` of the element vector `y`.
The map is linear, `e = P·y` with `P = [−I I 0; −I 0 I]`.
"""
@inline function edge_vectors(y::SVector{9})
    @inbounds return SVector(y[4] - y[1], y[5] - y[2], y[6] - y[3],
                             y[7] - y[1], y[8] - y[2], y[9] - y[3])
end

"""
    edge_energy(e::SVector{6}, g0inv, A0) -> W

Stretching energy as a function of the edge vectors `e = [e1; e2]` (see [`element_energy`](@ref)).
"""
@inline function edge_energy(e::SVector{6,T}, g0inv::SMatrix{2,2}, A0::Real) where {T<:Real}
    # Written out scalar by scalar with explicit `fma`:
    # - `fma` is always fused, so W is bit-identical wherever it is evaluated (energy, gradient
    #   and Hessian paths; ForwardDiff evaluates the value part of a dual `fma` with `fma`).
    #   `muladd` (used by `dot`) may or may not be fused depending on the call site.
    # - with nested duals this runs ≈2× faster than the same formula with `*` and `+`
    #   (at the price of ≈3 s compile time for the Hessian, paid once per session).
    @inbounds begin
        a1, a2, a3 = e[1], e[2], e[3]  # e1
        b1, b2, b3 = e[4], e[5], e[6]  # e2
        h11 = g0inv[1, 1]
        h21 = g0inv[2, 1]
        h12 = g0inv[1, 2]
        h22 = g0inv[2, 2]
    end
    # deformed metric g = [e_i·e_j] (symmetric)
    g11 = fma(a3, a3, fma(a2, a2, a1 * a1))
    g12 = fma(a3, b3, fma(a2, b2, a1 * b1))
    g22 = fma(b3, b3, fma(b2, b2, b1 * b1))
    # G = (g·g0⁻¹ − I)/2, entry by entry
    G11 = fma(g11, h11, fma(g12, h21, -1.0)) / 2
    G12 = fma(g11, h12, g12 * h22) / 2
    G21 = fma(g12, h11, g22 * h21) / 2
    G22 = fma(g12, h12, fma(g22, h22, -1.0)) / 2
    trG = G11 + G22
    # tr(G²) + (tr G)² = G11² + G22² + 2·G12·G21 + (G11 + G22)²
    return A0 * fma(G11, G11, fma(G22, G22, fma(2 * G12, G21, trG * trG)))
end

"""
    element_energy(y::SVector{9}, g0inv, A0) -> W

Stretching energy of one triangle, `W = A0·(tr G² + (tr G)²)` with
`G = (g·g0⁻¹ − I)/2`, `g = [e_i·e_j]`, `e1 = x2 − x1`, `e2 = x3 − x1`.
Identical to `Hydra_General.StretchEnergy` (which builds the same invariants via a 2D projection).
Generic in the element type of `y` (works with ForwardDiff duals).
"""
@inline function element_energy(y::SVector{9,T}, g0inv::SMatrix{2,2}, A0::Real) where {T<:Real}
    return edge_energy(edge_vectors(y), g0inv, A0)
end

# det(x1, x2, x3) = x1·(x2 × x3) of the element vector y = [x1; x2; x3]
# Written out with `*` and `+` only (no `muladd`/`dot`, so the value is bit-identical on every
# path, see `edge_energy`); `fma` is not faster here and makes the nested-dual code much slower
# to compile.
@inline function _det3(y::SVector{9})
    @inbounds begin
        c1 = y[5] * y[9] - y[6] * y[8]     # x2 × x3
        c2 = y[6] * y[7] - y[4] * y[9]
        c3 = y[4] * y[8] - y[5] * y[7]
        return y[1] * c1 + y[2] * c2 + y[3] * c3
    end
end

"""
    element_volume(formula, y::SVector{9}) -> V

Volume contribution of one triangle: `det(x1,x2,x3)/6` (`SignedVolume`) or its absolute value
(`AbsVolume`). Generic in the element type of `y`.
"""
@inline element_volume(::SignedVolume, y::SVector{9}) = _det3(y) / 6
@inline element_volume(::AbsVolume, y::SVector{9}) = abs(_det3(y)) / 6

# ---------------------------------------------------------------------------------------------
# Derivatives. Every backend implements the four methods
#   element_grad(b, y, g0inv, A0), element_hess(b, y, g0inv, A0),
#   volume_grad(b, formula, y),    volume_hess(b, formula, y)
# for y::SVector{9,Float64}; the assembly only calls these, so a new backend (e.g.
# `AnalyticElements`, M5) is a drop-in.
# ---------------------------------------------------------------------------------------------

"""
    element_grad(backend, y, g0inv, A0) -> (W, ∇W::SVector{9,Float64})

Stretching energy of one triangle and its gradient w.r.t. `y = [x1; x2; x3]`.
"""
function element_grad end

"""
    element_hess(backend, y, g0inv, A0) -> (W, ∇W::SVector{9,Float64}, ∇²W::SMatrix{9,9,Float64,81})

Stretching energy of one triangle, its gradient and Hessian w.r.t. `y = [x1; x2; x3]`.
"""
function element_hess end

"""
    volume_grad(backend, formula, y) -> (V, ∇V::SVector{9,Float64})
"""
function volume_grad end

"""
    volume_hess(backend, formula, y) -> (V, ∇V::SVector{9,Float64}, ∇²V::SMatrix{9,9,Float64,81})
"""
function volume_hess end

# --- ForwardDiff backend ----------------------------------------------------------------------

# Tag of the element-level duals. Both nesting levels of the Hessian use the same tag, as
# ForwardDiff's own StaticArrays Hessian does. The AD methods only accept Float64 input, so an
# outer differentiation can never mix its duals with these (no perturbation confusion).
struct ElementTag end

# Seed the N inputs as independent dual variables: y[i] + ε_i.
@inline function _seed(y::SVector{N,V}) where {N,V}
    return SVector{N}(ntuple(i -> ForwardDiff.Dual{ElementTag}(
                                 y[i], ntuple(j -> ifelse(i == j, one(V), zero(V)), Val(N))),
                             Val(N)))
end

# Value and gradient of the scalar function f at y in one forward pass (allocation-free).
@inline function _value_gradient(f::F, y::SVector{N,Float64}) where {F,N}
    r = f(_seed(y))
    return ForwardDiff.value(r), SVector{N,Float64}(ntuple(i -> ForwardDiff.partials(r, i), Val(N)))
end

# Value, gradient and Hessian of the scalar function f at y in one pass with nested duals
# (allocation-free). The inner level carries ∂/∂y_a, the outer level ∂/∂y_b.
@inline function _value_gradient_hessian(f::F, y::SVector{N,Float64}) where {F,N}
    r = f(_seed(_seed(y)))
    v = ForwardDiff.value(r)                     # inner dual: f and ∂f/∂y_a
    gr = SVector{N,Float64}(ntuple(a -> ForwardDiff.partials(v, a), Val(N)))
    H = SMatrix{N,N,Float64}(ntuple(Val(N * N)) do l
        a = (l - 1) % N + 1
        b = (l - 1) ÷ N + 1
        ForwardDiff.partials(ForwardDiff.partials(r, b), a)   # ∂²f/∂y_a∂y_b
    end)
    return ForwardDiff.value(v), gr, H
end

# W depends on y only through the edge vectors e = P·y (P = [−I I 0; −I 0 I]), so the AD runs on
# the 6 edge components and the result is pulled back exactly: ∇_y W = Pᵀ∇_e W,
# ∇²_y W = Pᵀ ∇²_e W P. Nested duals over 6 instead of 9 inputs are ≈2× cheaper at run time and
# much cheaper to compile. (Row i of Pᵀ: i ≤ 3 → −(e_i + e_{i+3}), i > 3 → e_{i−3}.)
@inline function _pullback_gradient(ge::SVector{6,T}) where {T}
    @inbounds return SVector(-(ge[1] + ge[4]), -(ge[2] + ge[5]), -(ge[3] + ge[6]),
                             ge[1], ge[2], ge[3], ge[4], ge[5], ge[6])
end

@inline function _pullback_hessian(He::SMatrix{6,6,T}) where {T}
    # D = He·P (6×9), then H = Pᵀ·D (9×9); the branches are resolved at compile time
    D = SMatrix{6,9,T}(ntuple(Val(54)) do l
        r = (l - 1) % 6 + 1
        c = (l - 1) ÷ 6 + 1
        @inbounds c <= 3 ? -(He[r, c] + He[r, c+3]) : He[r, c-3]
    end)
    return SMatrix{9,9,T}(ntuple(Val(81)) do l
        r = (l - 1) % 9 + 1
        c = (l - 1) ÷ 9 + 1
        @inbounds r <= 3 ? -(D[r, c] + D[r+3, c]) : D[r-3, c]
    end)
end

@inline function element_grad(::ADElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2}, A0::Real)
    W, ge = _value_gradient(e -> edge_energy(e, g0inv, A0), edge_vectors(y))
    return W, _pullback_gradient(ge)
end

# Not inlined: the nested-dual code is large; compiling it once (instead of into every
# specialisation of the assembly kernel) keeps compile times down. The call overhead is
# negligible next to the work inside.
@noinline function element_hess(::ADElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2}, A0::Real)
    W, ge, He = _value_gradient_hessian(e -> edge_energy(e, g0inv, A0), edge_vectors(y))
    return W, _pullback_gradient(ge), _pullback_hessian(He)
end

@inline function volume_grad(::ADElements, formula::VolumeFormula, y::SVector{9,Float64})
    return _value_gradient(z -> element_volume(formula, z), y)
end

@inline function volume_hess(::ADElements, formula::VolumeFormula, y::SVector{9,Float64})
    return _value_gradient_hessian(z -> element_volume(formula, z), y)
end
