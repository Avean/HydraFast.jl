# Per-triangle quantities: stretching energy W, volume V, and their derivatives.
#
# Element input is the 9-vector y = [x1; x2; x3] of the triangle's (oriented) node positions.

"""
Strain-energy law of a triangle, as a function of the Green strain `G = (g·g0⁻¹ − I)/2`
(energy per reference area, before the face coefficient κ_k).
"""
abstract type Material end
"""
`tr(G²) + (tr G)²` — `Hydra_General` (St. Venant–Kirchhoff with λ = 2μ, 2D Poisson ratio ½).
"""
struct LegacyMaterial <: Material end
"""
`tr(G²)` — the paper's St. Venant–Kirchhoff membrane with λ = 0 (Poisson ratio 0); its energy
density `E(φ)/2·tr ε²` is `tr(G²)` times the face coefficient `E/2` (`Options(model = :paper)`).
"""
struct MembraneMaterial <: Material end

"""Backend for element derivatives."""
abstract type ElementBackend end
"""Element derivatives with ForwardDiff on `SVector{9}` (reference implementation)."""
struct ADElements{M<:Material} <: ElementBackend
    mat::M
end
ADElements() = ADElements(LegacyMaterial())
"""Hand-derived element derivatives (M5); ForwardDiff stays the test oracle."""
struct AnalyticElements{M<:Material} <: ElementBackend
    mat::M
end
AnalyticElements() = AnalyticElements(LegacyMaterial())

"""
    material(backend) -> Material
"""
material(b::ElementBackend) = b.mat

"""Formula for the enclosed volume."""
abstract type VolumeFormula end
"""Signed volume Σ det(x1,x2,x3)/6 with oriented triangles (default)."""
struct SignedVolume <: VolumeFormula end
"""Reference formula Σ|det(x1,x2,x3)|/6 (`Hydra_General.SphereVolume`)."""
struct AbsVolume <: VolumeFormula end

"""
    element_backend(o::Options) -> ElementBackend
"""
function element_backend(o::Options)
    mat = model_material(o)
    return o.elements === :analytic ? AnalyticElements(mat) : ADElements(mat)
end

"""
    model_material(o::Options) -> Material

`MembraneMaterial()` for `model = :paper`, otherwise `LegacyMaterial()`.
"""
model_material(o::Options) = o.model === :paper ? MembraneMaterial() : LegacyMaterial()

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
    G11, G12, G21, G22 = _green_strain(e, g0inv)
    return _strain_energy(G11, G12, G21, G22, A0)
end
@inline edge_energy(::LegacyMaterial, e::SVector{6}, g0inv::SMatrix{2,2}, A0::Real) =
    edge_energy(e, g0inv, A0)
@inline function edge_energy(mat::MembraneMaterial, e::SVector{6,T}, g0inv::SMatrix{2,2},
                             A0::Real) where {T<:Real}
    G11, G12, G21, G22 = _green_strain(e, g0inv)
    return _strain_energy(mat, G11, G12, G21, G22, A0)
end

# Strain G = (g·g0⁻¹ − I)/2 of the edge vectors e = [e1; e2], g = [e_i·e_j]; returns
# (G11, G12, G21, G22). Shared by `edge_energy` and the analytic backend, so that both evaluate
# W with exactly the same floating-point operations.
@inline function _green_strain(e::SVector{6,T}, g0inv::SMatrix{2,2}) where {T<:Real}
    # Written out scalar by scalar with explicit `fma`:
    # - `fma` is always fused, so W is bit-identical wherever it is evaluated (energy, gradient
    #   and Hessian paths, AD and analytic backends; ForwardDiff evaluates the value part of a
    #   dual `fma` with `fma`). `muladd` (used by `dot`) may or may not be fused depending on
    #   the call site.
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
    return G11, G12, G21, G22
end

# W = A0·(tr G² + (tr G)²) from the strain entries.
@inline function _strain_energy(G11, G12, G21, G22, A0::Real)
    trG = G11 + G22
    # tr(G²) + (tr G)² = G11² + G22² + 2·G12·G21 + (G11 + G22)²
    return A0 * fma(G11, G11, fma(G22, G22, fma(2 * G12, G21, trG * trG)))
end
@inline _strain_energy(::LegacyMaterial, G11, G12, G21, G22, A0::Real) =
    _strain_energy(G11, G12, G21, G22, A0)
# W = A0·tr(G²) (membrane, Poisson ratio 0)
@inline _strain_energy(::MembraneMaterial, G11, G12, G21, G22, A0::Real) =
    A0 * fma(G11, G11, fma(G22, G22, (2 * G12) * G21))

"""
    element_energy(y::SVector{9}, g0inv, A0) -> W
    element_energy(mat::Material, y, g0inv, A0) -> W

Stretching energy of one triangle, `W = A0·(tr G² + (tr G)²)` (`LegacyMaterial`, default) or
`W = A0·tr G²` (`MembraneMaterial`) with `G = (g·g0⁻¹ − I)/2`, `g = [e_i·e_j]`,
`e1 = x2 − x1`, `e2 = x3 − x1`. The legacy form is identical to `Hydra_General.StretchEnergy`
(which builds the same invariants via a 2D projection). Generic in the element type of `y`
(works with ForwardDiff duals).
"""
@inline function element_energy(y::SVector{9,T}, g0inv::SMatrix{2,2}, A0::Real) where {T<:Real}
    return edge_energy(edge_vectors(y), g0inv, A0)
end
@inline element_energy(mat::Material, y::SVector{9}, g0inv::SMatrix{2,2}, A0::Real) =
    edge_energy(mat, edge_vectors(y), g0inv, A0)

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

@inline function element_grad(b::ADElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2}, A0::Real)
    mat = b.mat
    W, ge = _value_gradient(e -> edge_energy(mat, e, g0inv, A0), edge_vectors(y))
    return W, _pullback_gradient(ge)
end

# Not inlined: the nested-dual code is large; compiling it once (instead of into every
# specialisation of the assembly kernel) keeps compile times down. The call overhead is
# negligible next to the work inside.
@noinline function element_hess(b::ADElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2}, A0::Real)
    mat = b.mat
    W, ge, He = _value_gradient_hessian(e -> edge_energy(mat, e, g0inv, A0), edge_vectors(y))
    return W, _pullback_gradient(ge), _pullback_hessian(He)
end

@inline function volume_grad(::ADElements, formula::VolumeFormula, y::SVector{9,Float64})
    return _value_gradient(z -> element_volume(formula, z), y)
end

@inline function volume_hess(::ADElements, formula::VolumeFormula, y::SVector{9,Float64})
    return _value_gradient_hessian(z -> element_volume(formula, z), y)
end

# --- Analytic backend -------------------------------------------------------------------------
#
# Stretching energy. W depends on y only through the edges e = [a; b] = P·y (a = e1 = x2 − x1,
# b = e2 = x3 − x1), and on e only through the metric entries g11 = a·a, g12 = a·b, g22 = b·b.
# With h = g0⁻¹ (not assumed symmetric), G = (g·h − I)/2 and T = tr G, the derivatives of
# W = A0·(G11² + G22² + 2 G12 G21 + T²) with respect to (g11, g12, g22) are
#
#   W1 = ∂W/∂g11 = A0·[(G11 + T) h11 + G21 h12]
#   W2 = ∂W/∂g12 = A0·[(G11 + T) h21 + (G22 + T) h12 + G12 h11 + G21 h22]
#   W3 = ∂W/∂g22 = A0·[(G22 + T) h22 + G12 h21]
#
# W is quadratic in g, so K = ∂²W/∂g² is constant per element:
#
#   K11 = A0 h11²,  K12 = A0 h11 (h12 + h21),  K13 = A0 (h11 h22 + h12 h21)/2,
#   K22 = A0 (h12² + h21² + h12 h21 + h11 h22),  K23 = A0 h22 (h12 + h21),  K33 = A0 h22².
#
# g is quadratic in e: ∇_e g11 = [2a; 0], ∇_e g12 = [b; a], ∇_e g22 = [0; 2b],
# ∇²_e g11 = 2[I 0; 0 0], ∇²_e g12 = [0 I; I 0], ∇²_e g22 = 2[0 0; 0 I]. The chain rule
# ∇_e W = J_gᵀ ∂W/∂g, ∇²_e W = Σ_p (∂W/∂g_p) ∇²_e g_p + J_gᵀ K J_g gives
#
#   ∇_a W = 2 W1 a + W2 b,       ∇_b W = W2 a + 2 W3 b,
#   Haa = ∇²_aa W = 2 W1 I + 4 K11 a aᵀ + 2 K12 (a bᵀ + b aᵀ) + K22 b bᵀ,
#   Hab = ∇²_ab W =   W2 I + 2 K12 a aᵀ + 4 K13 a bᵀ + K22 b aᵀ + 2 K23 b bᵀ,   Hba = Habᵀ,
#   Hbb = ∇²_bb W = 2 W3 I + K22 a aᵀ + 2 K23 (a bᵀ + b aᵀ) + 4 K33 b bᵀ.
#
# Pull-back to y = [x1; x2; x3] (e = P·y, P = [−I I 0; −I 0 I]):
#
#   ∇W  = [−(∇_a W + ∇_b W); ∇_a W; ∇_b W],
#   ∇²W = [(Haa + Hbb) + (Hab + Hba)   −(Haa + Hba)   −(Hab + Hbb);
#          −(Haa + Hab)                 Haa            Hab;
#          −(Hba + Hbb)                 Hba            Hbb].
#
# Haa and Hbb are sums of exactly symmetric terms, so ∇²W is exactly symmetric. W itself is
# computed by the same operations as `edge_energy` (bit-identical to `element_energy`).
#
# Volume. V = det(x1, x2, x3)/6 = x1·(x2 × x3)/6:
#
#   ∇V  = [x2 × x3; x3 × x1; x1 × x2]/6,
#   ∇²V = [0 −[x3]× [x2]×; [x3]× 0 −[x1]×; −[x2]× [x1]× 0]/6,   [v]× u = v × u,
#
# i.e. ∂²V/∂x_I[i]∂x_J[j] = ε_IJK ε_ijk x_K[k]/6. For `AbsVolume` both are multiplied by the
# sign s = copysign(1, det): ForwardDiff's d|D|/dD = signbit(D) ? −1 : 1, so s = +1 at
# det = +0.0 and −1 at det = −0.0 and the gradient equals the AD gradient also there.
# (At det = ±0 exactly, ForwardDiff's nested-dual Hessian takes its sign from `signbit` of the
# inner dual, which ForwardDiff ≥ 1.0 decides by the partials when the value is 0, i.e. not
# consistently with its own gradient; the analytic Hessian uses the same s as the gradient.)

# W and its derivatives with respect to the metric entries (g11, g12, g22).
@inline function _metric_derivatives(e::SVector{6,Float64}, g0inv::SMatrix{2,2}, A0::Real)
    G11, G12, G21, G22 = _green_strain(e, g0inv)
    W = _strain_energy(G11, G12, G21, G22, A0)     # identical to edge_energy(e, g0inv, A0)
    @inbounds h11, h21, h12, h22 = g0inv[1, 1], g0inv[2, 1], g0inv[1, 2], g0inv[2, 2]
    T = G11 + G22
    P1 = G11 + T
    P2 = G22 + T
    W1 = A0 * (P1 * h11 + G21 * h12)
    W2 = A0 * ((P1 * h21 + P2 * h12) + (G12 * h11 + G21 * h22))
    W3 = A0 * (P2 * h22 + G12 * h21)
    return W, W1, W2, W3
end
@inline _metric_derivatives(::LegacyMaterial, e::SVector{6,Float64}, g0inv::SMatrix{2,2}, A0::Real) =
    _metric_derivatives(e, g0inv, A0)
# Membrane (W = A0·tr G²): the same expressions without the (tr G)² terms.
@inline function _metric_derivatives(mat::MembraneMaterial, e::SVector{6,Float64},
                                     g0inv::SMatrix{2,2}, A0::Real)
    G11, G12, G21, G22 = _green_strain(e, g0inv)
    W = _strain_energy(mat, G11, G12, G21, G22, A0)
    @inbounds h11, h21, h12, h22 = g0inv[1, 1], g0inv[2, 1], g0inv[1, 2], g0inv[2, 2]
    W1 = A0 * (G11 * h11 + G21 * h12)
    W2 = A0 * ((G11 * h21 + G22 * h12) + (G12 * h11 + G21 * h22))
    W3 = A0 * (G22 * h22 + G12 * h21)
    return W, W1, W2, W3
end

# Coefficients (4K11, 2K12, 4K13, K22, 2K23, 4K33) of the outer products in the edge Hessian,
# K = ∂²W/∂g² (constant per element). Legacy: see the derivation above. Membrane: K is the
# tr(G²) part of the legacy K, i.e. the legacy K minus the (tr G)² part A0/2·t tᵀ with
# t = (h11, h12 + h21, h22).
@inline function _hess_coeffs(::LegacyMaterial, A0::Real, h11, h21, h12, h22)
    s = h12 + h21
    c11 = 4 * A0 * (h11 * h11)
    c12 = 2 * A0 * (h11 * s)
    c13 = 2 * A0 * (h11 * h22 + h12 * h21)
    c22 = A0 * ((h12 * h12 + h21 * h21) + (h12 * h21 + h11 * h22))
    c23 = 2 * A0 * (h22 * s)
    c33 = 4 * A0 * (h22 * h22)
    return c11, c12, c13, c22, c23, c33
end
@inline function _hess_coeffs(::MembraneMaterial, A0::Real, h11, h21, h12, h22)
    s = h12 + h21
    c11 = 2 * A0 * (h11 * h11)
    c12 = A0 * (h11 * s)
    c13 = 2 * A0 * (h12 * h21)
    c22 = A0 * ((h12 * h12 + h21 * h21) / 2 + h11 * h22)
    c23 = A0 * (h22 * s)
    c33 = 2 * A0 * (h22 * h22)
    return c11, c12, c13, c22, c23, c33
end

@inline _edge_a(e::SVector{6}) = @inbounds SVector(e[1], e[2], e[3])
@inline _edge_b(e::SVector{6}) = @inbounds SVector(e[4], e[5], e[6])

# 9×9 matrix from 3×3 blocks, given in column-major block order
# B = (B11, B21, B31, B12, B22, B32, B13, B23, B33) (B_IJ = block row I, block column J).
# Generated with literal indices: an `ntuple` closure capturing the nine blocks is too large
# for the inliner and would cost 81 calls.
@generated function _blocks9(B::NTuple{9,SMatrix{3,3,T,9}}) where {T}
    entries = [:(B[$(3 * (c ÷ 3) + r ÷ 3 + 1)][$(3 * (c % 3) + r % 3 + 1)]) for c in 0:8 for r in 0:8]
    return :(@inbounds SMatrix{9,9,$T,81}(tuple($(entries...))))
end

@inline function element_grad(bk::AnalyticElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2},
                              A0::Real)
    e = edge_vectors(y)
    W, W1, W2, W3 = _metric_derivatives(bk.mat, e, g0inv, A0)
    a = _edge_a(e)
    b = _edge_b(e)
    ga = (2 * W1) * a + W2 * b
    gb = W2 * a + (2 * W3) * b
    return W, vcat(-(ga + gb), ga, gb)
end

@inline function element_hess(bk::AnalyticElements, y::SVector{9,Float64}, g0inv::SMatrix{2,2},
                              A0::Real)
    e = edge_vectors(y)
    W, W1, W2, W3 = _metric_derivatives(bk.mat, e, g0inv, A0)
    a = _edge_a(e)
    b = _edge_b(e)
    ga = (2 * W1) * a + W2 * b
    gb = W2 * a + (2 * W3) * b
    gW = vcat(-(ga + gb), ga, gb)
    # coefficients of the outer products: 4K11, 2K12, 4K13, K22, 2K23, 4K33
    @inbounds h11, h21, h12, h22 = g0inv[1, 1], g0inv[2, 1], g0inv[1, 2], g0inv[2, 2]
    c11, c12, c13, c22, c23, c33 = _hess_coeffs(bk.mat, A0, h11, h21, h12, h22)
    aa = a * a'
    bb = b * b'
    ab = a * b'
    ba = ab'
    sab = ab + ba
    Haa = c11 * aa + c12 * sab + c22 * bb + (2 * W1) * I
    Hab = c12 * aa + c13 * ab + c22 * ba + c23 * bb + W2 * I
    Hbb = c22 * aa + c23 * sab + c33 * bb + (2 * W3) * I
    Hba = Hab'
    H11 = (Haa + Hbb) + (Hab + Hba)
    H21 = -(Haa + Hab)
    H31 = -(Hba + Hbb)
    return W, gW, _blocks9((H11, H21, H31, H21', Haa, Hba, H31', Hab, Hbb))
end

# sign factor of the volume formula (see above)
@inline _volume_sign(::SignedVolume, D::Float64) = 1.0
@inline _volume_sign(::AbsVolume, D::Float64) = copysign(1.0, D)

# ∇det(x1, x2, x3) = [x2 × x3; x3 × x1; x1 × x2]
@inline function _det3_gradient(y::SVector{9,Float64})
    @inbounds begin
        x1 = SVector(y[1], y[2], y[3])
        x2 = SVector(y[4], y[5], y[6])
        x3 = SVector(y[7], y[8], y[9])
    end
    return vcat(cross(x2, x3), cross(x3, x1), cross(x1, x2))
end

# [v]× with v = s6·x
@inline function _skew(s6::Float64, x1::Float64, x2::Float64, x3::Float64)
    v1 = s6 * x1
    v2 = s6 * x2
    v3 = s6 * x3
    return SMatrix{3,3,Float64}(0.0, v3, -v2, -v3, 0.0, v1, v2, -v1, 0.0)
end

# The derivatives are scaled by s/6 (a multiplication instead of 18 divisions by 6; differs
# from x/6 by at most one rounding). V itself is `element_volume` (bit-identical).
@inline function volume_grad(::AnalyticElements, vf::VolumeFormula, y::SVector{9,Float64})
    V = element_volume(vf, y)
    s6 = _volume_sign(vf, _det3(y)) / 6
    return V, s6 * _det3_gradient(y)
end

@inline function volume_hess(::AnalyticElements, vf::VolumeFormula, y::SVector{9,Float64})
    V = element_volume(vf, y)
    s6 = _volume_sign(vf, _det3(y)) / 6
    gV = s6 * _det3_gradient(y)
    @inbounds begin
        S1 = _skew(s6, y[1], y[2], y[3])    # s/6·[x1]×
        S2 = _skew(s6, y[4], y[5], y[6])
        S3 = _skew(s6, y[7], y[8], y[9])
    end
    Z = zero(SMatrix{3,3,Float64,9})
    return V, gV, _blocks9((Z, S3, -S2, -S3, Z, S1, S2, -S1, Z))
end
