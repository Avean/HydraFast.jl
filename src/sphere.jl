# Spherical shape constraint (`Options(shape = :sphere)`): every node stays on the sphere
# |x| = R centred at the origin. The equilibrium minimises the same energy as without the
# constraint (volume penalty or volume constraint) over the radius R and the node positions on
# the sphere.
#
# Coordinates and Newton step
#   xᵢ = R·uᵢ with |uᵢ| = 1. A step (d, δR) — dᵢ ⊥ uᵢ tangential, δR the change of the radius —
#   is applied with the retraction
#       xᵢ ← (R + δR)·(uᵢ + dᵢ/R) / |uᵢ + dᵢ/R|,
#   whose expansion xᵢ ≈ R uᵢ + dᵢ + δR uᵢ + δR dᵢ/R − |dᵢ|²/(2R)·uᵢ gives the second-order model
#   (H the Euclidean Hessian, g = ∇E, ū the stacked uᵢ)
#       E + g·d + (ūᵀg)δR + ½ dᵀ[H − diag((gᵢ·uᵢ)/R)]d + δR dᵀ(Hū + g/R) + ½ δR² ūᵀHū.
#   The term −(gᵢ·uᵢ)/R is the curvature of the sphere: gᵢ·uᵢ is the radial force that the
#   constraint holds.
# Rotations
#   Rotations about the origin leave E unchanged (three zero modes of the tangential block). They
#   are removed by fixing node 1 (no tangential motion) and, of node q (the node closest to 90°
#   from node 1, chosen at the start of a solve), the component along u₁ × u_q. Any configuration
#   on the sphere can be rotated into this gauge without changing E, so the minimum over the
#   remaining coordinates is a minimum over the sphere, where the whole tangential gradient
#   vanishes. Convergence: every tangential force component and the mean radial force ∂E/∂R / N
#   below `gtol` (the free solver's criterion applied to the coordinates of the sphere).
# Linear algebra
#   The tangential block K = F·S·F − diag((gᵢ·uᵢ)/R)·Fᵢ (F = blockdiag(Fᵢ), Fᵢ the projector onto
#   the free tangent directions of node i) is written into S in place: it has the sparsity
#   pattern of S, so the symbolic analysis and the allocation-free CHOLMOD calls of the solver
#   are reused. On the complement (normal and fixed directions) the matrix is c·I with c the
#   mean |S| entry, decoupled from the rest. The radius and a second unknown form a dense
#   border of two columns, eliminated with a 2×2 Schur complement (three triangular solves):
#   - penalty (`volume = :penalty`; the rank-one term η∇V∇Vᵀ through λ = ∇Vᵀδx):
#         [K    b     η·a] [d ]   [−F·g]
#         [bᵀ   ūᵀSū  η·v] [δR] = [−ūᵀg]     b = F·(S·ū + g/R), a = F·∇V, v = ūᵀ∇V
#         [aᵀ   v     −1 ] [λ ]   [ 0  ]
#   - volume constraint (`volume = :constraint`; the multiplier step −δp as third unknown): the
#     same with η·a → a, η·v → v, −1 → 0 and −(V − V0) in the last row; S and g belong to the
#     Lagrangian Σ G_k − p(V − V0), p the least-squares multiplier at x. After every trial step
#     R is rescaled so that V = V0 exactly (V(R·u) = R³·V(u) for both volume formulas), and the
#     line search compares Σ G_k at these feasible points.
# Globalisation as in the free solver: Armijo backtracking along the retraction curve, a
# diagonal shift μI on K when the factorisation fails, steepest descent if the step is not a
# descent direction.

@inline _node(v::AbstractVector{Float64}, i::Int) =
    @inbounds SVector{3,Float64}(v[3i-2], v[3i-1], v[3i])

@inline function _setnode!(v::AbstractVector{Float64}, i::Int, a::SVector{3,Float64})
    @inbounds v[3i-2], v[3i-1], v[3i] = a[1], a[2], a[3]
    return v
end

const _I3 = SMatrix{3,3,Float64,9}(1, 0, 0, 0, 1, 0, 0, 0, 1)

function _sphere_work!(s::EquilibriumSolver)
    w = s.sphere
    w === nothing || return w
    S = s.asm.S
    _check_block_pattern(S)
    n = size(S, 1)
    z() = zeros(n)
    w = _SphereWork(fill(zero(SMatrix{3,3,Float64,9}), n ÷ 3), z(), z(), z(), z(), z(), z(), z(),
                    z(), z())
    s.sphere = w
    return w
end

# `_project_hessian!` relies on full 3×3 node blocks: the three columns of node j have the same
# rows, in triples 3i−2, 3i−1, 3i (true for `hessian_pattern`; checked once).
function _check_block_pattern(S::SparseMatrixCSC{Float64,Int})
    n = size(S, 1)
    cp, rv = S.colptr, S.rowval
    n % 3 == 0 || error("shape = :sphere: the Hessian is not of size 3N")
    for j in 1:(n ÷ 3)
        c1 = 3j - 2
        L = cp[c1+1] - cp[c1]
        ok = L % 3 == 0 && cp[c1+2] - cp[c1+1] == L && cp[c1+3] - cp[c1+2] == L
        for b in 0:2, m in 0:(L ÷ 3 - 1), a in 1:3
            ok || break
            r1 = rv[cp[c1]+3m]
            ok = r1 % 3 == 1 && rv[cp[c1+b]+3m+a-1] == r1 + a - 1
        end
        ok || error("shape = :sphere: the Hessian pattern has no 3×3 node blocks (column $c1)")
    end
    return nothing
end

# Project x onto the sphere |xᵢ| = mean |xᵢ| unless it is on one already; returns the radius.
function _onto_sphere!(x::Vector{Float64})
    N = length(x) ÷ 3
    R = 0.0
    rmin = Inf
    rmax = 0.0
    for i in 1:N
        ri = norm(_node(x, i))
        R += ri
        rmin = min(rmin, ri)
        rmax = max(rmax, ri)
    end
    R /= N
    (rmin > 0 && isfinite(R)) ||
        throw(ArgumentError("shape = :sphere needs every node away from the origin"))
    if rmax - rmin > 1e-12 * R
        for i in 1:N
            xi = _node(x, i)
            _setnode!(x, i, (R / norm(xi)) * xi)
        end
    end
    return R
end

# The node closest to 90° from node 1 (the second fixed node of the rotation gauge); near-ties
# (common on symmetric meshes) go to the lowest index, so round-off does not change the gauge.
function _gauge_node(x::Vector{Float64})
    N = length(x) ÷ 3
    u1 = normalize(_node(x, 1))
    best = 0.0
    for i in 2:N
        best = max(best, norm(cross(u1, normalize(_node(x, i)))))
    end
    for i in 2:N
        norm(cross(u1, normalize(_node(x, i)))) >= best - 1e-6 && return i
    end
    return 2
end

# uᵢ = xᵢ/|xᵢ| and the projectors onto the free tangent directions (gauge: node 1, node q).
function _sphere_frame!(w::_SphereWork, x::Vector{Float64}, q::Int)
    N = length(x) ÷ 3
    @inbounds for i in 1:N
        ui = normalize(_node(x, i))
        _setnode!(w.u, i, ui)
        w.F[i] = _I3 - ui * ui'
    end
    u1 = _node(w.u, 1)
    uq = _node(w.u, q)
    e = normalize(cross(u1, uq))
    w.F[1] = zero(SMatrix{3,3,Float64,9})
    w.F[q] = _I3 - uq * uq' - e * e'
    return w
end

# max over nodes of the tangential gradient components |(I − uᵢuᵢᵀ)gᵢ|∞
function _tangential_max(u::Vector{Float64}, g::Vector{Float64})
    m = 0.0
    @inbounds for i in 1:(length(u) ÷ 3)
        ui = _node(u, i)
        gi = _node(g, i)
        m = max(m, maximum(abs, gi - dot(gi, ui) * ui))
    end
    return m
end

# Least-squares multiplier p of the reduced gradient: min_p |Jᵀ(∇ΣG − p∇V)|, J = [tangent, ū].
function _sphere_multiplier(u::Vector{Float64}, gG::Vector{Float64}, gV::Vector{Float64})
    num = 0.0
    den = 0.0
    sG = 0.0
    sV = 0.0
    @inbounds for i in 1:(length(u) ÷ 3)
        ui = _node(u, i)
        a = _node(gG, i)
        b = _node(gV, i)
        ra = dot(a, ui)
        rb = dot(b, ui)
        num += dot(a - ra * ui, b - rb * ui)
        den += dot(b - rb * ui, b - rb * ui)
        sG += ra
        sV += rb
    end
    return (num + sG * sV) / (den + sV * sV)
end

# S ← F·S·F + diagonal blocks c·(I − Fᵢ) − (gᵢ·uᵢ/R)·Fᵢ, in place (same sparsity pattern).
function _project_hessian!(S::SparseMatrixCSC{Float64,Int}, w::_SphereWork, g::Vector{Float64},
                           R::Float64, c::Float64)
    cp, rv, nz = S.colptr, S.rowval, S.nzval
    @inbounds for j in 1:(size(S, 1) ÷ 3)
        Fj = w.F[j]
        q1, q2, q3 = cp[3j-2], cp[3j-1], cp[3j]
        for o in 0:3:(q2-q1-1)
            i = (rv[q1+o] + 2) ÷ 3
            B = SMatrix{3,3,Float64,9}(nz[q1+o], nz[q1+o+1], nz[q1+o+2],
                                       nz[q2+o], nz[q2+o+1], nz[q2+o+2],
                                       nz[q3+o], nz[q3+o+1], nz[q3+o+2])
            Fi = w.F[i]
            M = Fi * B * Fj
            if i == j
                M += c * (_I3 - Fi) - (dot(_node(g, i), _node(w.u, i)) / R) * Fi
            end
            nz[q1+o], nz[q1+o+1], nz[q1+o+2] = M[1, 1], M[2, 1], M[3, 1]
            nz[q2+o], nz[q2+o+1], nz[q2+o+2] = M[1, 2], M[2, 2], M[3, 2]
            nz[q3+o], nz[q3+o+1], nz[q3+o+2] = M[1, 3], M[2, 3], M[3, 3]
        end
    end
    return S
end

# Cholesky of the projected matrix with the adaptive shift of the free solver.
function _factorize_sphere!(s::EquilibriumSolver, stats::SolveStats)
    t0 = time_ns()
    scale = _hscale(s.asm.S)
    μ = max(s.μ / 100, 1e-10 * scale)
    while true
        _cholesky!(s, μ)
        stats.factorizations += 1
        s.nfact += 1
        issuccess(s.F) && break
        μ = max(10μ, 1e-6 * scale)
        isfinite(μ) || error("factorisation failed: Hessian is not finite")
    end
    s.factor_valid = false          # F is not a factorisation of the free Hessian
    s.μ = μ
    stats.shift = μ
    stats.t_factor += (time_ns() - t0) * 1e-9
    return μ
end

# xt ← retraction of the step t·(d, δR) from x = R·u, with new radius Rt.
function _sphere_retract!(xt::Vector{Float64}, w::_SphereWork, R::Float64, Rt::Float64, t::Float64)
    s = t / R
    @inbounds for i in 1:(length(xt) ÷ 3)
        y = _node(w.u, i) + s * _node(w.d, i)
        _setnode!(xt, i, (Rt / norm(y)) * y)
    end
    return xt
end

# Scale y so that V(y) = V0; returns the factor (NaN if V(y) ≤ 0).
function _sphere_rescale!(asm::Assembler, mesh::Mesh, y::Vector{Float64}, V0::Float64,
                          stats::SolveStats)
    t0 = time_ns()
    V = total_volume(asm, mesh, y)
    stats.energies += 1
    stats.t_assembly += (time_ns() - t0) * 1e-9
    V > 0 || return NaN
    f = cbrt(V0 / V)
    y .*= f
    return f
end

function _solve_sphere!(st::SimState, fm::FaceModel, V0::Float64, opts::Options)
    s = st.solver
    w = _sphere_work!(s)
    asm = s.asm
    mesh = st.mesh
    S = asm.S
    η = st.params.η
    x = st.x
    g = s.g
    xt = s.xt
    N = length(x) ÷ 3
    constraint = opts.volume === :constraint
    stats = SolveStats()
    Vtol = opts.gtol * max(1.0, abs(V0))
    R = _onto_sphere!(x)
    if constraint
        f = _sphere_rescale!(asm, mesh, x, V0, stats)
        isfinite(f) || throw(ArgumentError("shape = :sphere: the volume of the start shape is not positive"))
        R *= f
    end
    q = _gauge_node(x)
    p = st.p
    E = V = 0.0
    for it in 0:opts.maxit
        # Hessian and gradient (of the Lagrangian with the volume constraint) at x
        if constraint
            t0 = time_ns()
            assemble_gradient!(asm, mesh, fm, x)
            _sphere_frame!(w, x, q)
            p = _sphere_multiplier(w.u, asm.g, asm.gV)
            E, V = assemble!(asm, mesh, fm, x, p)
            stats.gradients += 1
            stats.hessians += 1
            stats.t_assembly += (time_ns() - t0) * 1e-9
            @. g = asm.g - p * asm.gV
        else
            t0 = time_ns()
            V = total_volume(asm, mesh, x)
            stats.t_assembly += (time_ns() - t0) * 1e-9
            E, V = _hessian!(st, fm, V0, x, V, stats)
            _sphere_frame!(w, x, q)
        end
        gR = dot(w.u, g)                                   # ∂E/∂R
        res = max(_tangential_max(w.u, g), abs(gR) / N)    # node forces; ∂E/∂R per node
        stats.residual = res
        if res < opts.gtol && (!constraint || abs(V - V0) <= Vtol)
            stats.iterations = it
            stats.shift = s.μ
            constraint && (st.p = p)
            return stats
        end
        # bordered Newton system (see the header)
        t0 = time_ns()
        mul!(w.Su, S, w.u)
        stats.t_solve += (time_ns() - t0) * 1e-9
        c0 = dot(w.u, w.Su)
        v = dot(w.u, asm.gV)
        @inbounds for i in 1:N
            Fi = w.F[i]
            gi = _node(g, i)
            _setnode!(w.b, i, Fi * (_node(w.Su, i) + gi / R))
            _setnode!(w.a, i, Fi * _node(asm.gV, i))
            _setnode!(w.r, i, -(Fi * gi))
        end
        _project_hessian!(S, w, g, R, _hscale(S))
        _factorize_sphere!(s, stats)
        t1 = time_ns()
        _solve!(w.y, s, w.r)
        _solve!(w.y1, s, w.b)
        _solve!(w.y2, s, w.a)
        stats.solves += 3
        stats.t_solve += (time_ns() - t1) * 1e-9
        ζ, C22, r2 = constraint ? (1.0, 0.0, -(V - V0)) : (η, -1.0, 0.0)
        M11 = c0 - dot(w.b, w.y1)
        M12 = ζ * (v - dot(w.b, w.y2))
        M21 = v - dot(w.a, w.y1)
        M22 = C22 - ζ * dot(w.a, w.y2)
        h1 = -gR - dot(w.b, w.y)
        h2 = r2 - dot(w.a, w.y)
        D = M11 * M22 - M12 * M21
        δR = (h1 * M22 - M12 * h2) / D
        λ = (M11 * h2 - M21 * h1) / D
        @. w.d = w.y - δR * w.y1 - (ζ * λ) * w.y2
        slope = -dot(w.r, w.d) + gR * δR
        if !(slope < 0)                                    # not a descent direction
            copyto!(w.d, w.r)
            δR = -gR / N
            slope = -dot(w.r, w.r) - gR^2 / N
        end
        # Armijo backtracking along the retraction (feasible points with the constraint)
        t = 1.0
        while true
            Rt = R + t * δR
            Et = Inf
            if Rt > 0
                _sphere_retract!(xt, w, R, Rt, t)
                if constraint
                    f = _sphere_rescale!(asm, mesh, xt, V0, stats)
                    if isfinite(f)
                        Rt *= f
                        t2 = time_ns()
                        Et, _ = energy_volume(asm, mesh, fm, xt)
                        stats.energies += 1
                        stats.t_assembly += (time_ns() - t2) * 1e-9
                    end
                else
                    Et = _energy!(st, fm, V0, xt, stats)
                end
            end
            if (isfinite(Et) && _armijo(Et, E, t, slope)) || t <= 1e-12
                R = Rt
                break
            end
            t /= 2
        end
        copyto!(x, xt)
    end
    constraint && (st.p = p)
    throw(NewtonConvergenceError(@sprintf("Newton on the sphere did not converge in %d iterations (‖∇E‖∞ = %.3e)",
                                          opts.maxit, stats.residual)))
end
