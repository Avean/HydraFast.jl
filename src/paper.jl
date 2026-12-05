# The model of the manuscript's Supplementary Text ("Mathematical Model for Mechanochemical
# Pattern Formation"), `Options(model = :paper)`. Equations (numbers as in the paper):
#
#   φ̇ = κ·tr(ε²) − αφ + DΔφ                     [7]  φ per node (P1), Δ on the reference surface
#   x = argmin Σ_k A_k·E̅_k/2·tr(ε_k²) + 1/(2ε)(V − Vol(x))²   [13]–[15], E̅_k = mean of E(φ_i)
#   E(φ) = E0·e^{−βφ}                                           (Table 1; `Emin` adds a floor)
#   Ṡ = U·A0,  p_osm = k_BT(S/V − C_out),  V̇ = γ(p_osm − p)·A(t)   [8]–[10]
#   rupture when max E(φ)‖ε‖ ≥ S_T: V ← V_reset, S ← C_out·V_reset
#
# Nondimensional form (lengths R0, stiffness E0, time 1/α; S in units of C_out·R0³):
#   Ṡ = u·A_ref,  p_osm = Π(S/V − 1),  V̇ = γ(p_osm − p)·A,  after a rupture S = V = V_reset.
# 1/ε is `Params.η`; with `Options(volume = :constraint)` the volume is enforced exactly.
#
# Time step (the paper's splitting, "Numerical discretisation", steps 1–3):
#   1. osmotic model, explicit Euler with p and A of xⁿ → Vⁿ⁺¹, Sⁿ⁺¹,
#   2. xⁿ⁺¹ = argmin E(x; φⁿ, Vⁿ⁺¹) (same Newton solver as the legacy model),
#   3. φⁿ⁺¹ by implicit Euler: (M(1/Δt + α) + D·L) φⁿ⁺¹ = M φⁿ/Δt + κ·b(xⁿ⁺¹) + w0·M·1   [18],
#      b_j = Σ_{k ∋ j} A_k tr(ε_k²)/3 (load vector [16] with [11]),
#   4. rupture test with the stress of the new equilibrium, E(φⁿ)·‖ε(xⁿ⁺¹)‖.
# Interpretations where the paper is not explicit (listed in CHANGES.md):
# - the volume is the exact volume of xⁿ⁺¹ (the paper's eq. after [14] uses the area vectors of
#   step n, an O(Δt) difference),
# - the diffusion matrix uses the reference positions (Δ on S0, as in [7]; eq. [17] is printed
#   with x),
# - ‖ε‖ is the largest absolute principal strain,
# - the load b uses the strain of xⁿ⁺¹ (step 3 follows step 2).

"""
    p1_matrices(mesh) -> (Mm, L)

P1 mass matrix `Mm_ij = ∫ψᵢψⱼ` ([12]) and stiffness matrix `L_ij = ∫∇ψᵢ·∇ψⱼ` ([17]) on the
reference surface (flat reference triangles of `mesh`).
"""
function p1_matrices(mesh::Mesh)
    M = ntris(mesh)
    I = Vector{Int}(undef, 9M)
    J = Vector{Int}(undef, 9M)
    Vm = Vector{Float64}(undef, 9M)
    Vl = Vector{Float64}(undef, 9M)
    X = mesh.X0
    q = 0
    @inbounds for k in 1:M
        t = mesh.tris[k]
        A = mesh.A0[k]
        P = (SVector(X[3t[1]-2], X[3t[1]-1], X[3t[1]]), SVector(X[3t[2]-2], X[3t[2]-1], X[3t[2]]),
             SVector(X[3t[3]-2], X[3t[3]-1], X[3t[3]]))
        for a in 1:3, b in 1:3
            q += 1
            I[q] = t[a]
            J[q] = t[b]
            Vm[q] = a == b ? A / 6 : A / 12
            if a == b
                o1 = P[mod1(a + 1, 3)]
                o2 = P[mod1(a + 2, 3)]
                Vl[q] = dot(o1 - o2, o1 - o2) / (4A)
            else
                c = P[6 - a - b]                     # the third vertex
                Vl[q] = -dot(P[a] - c, P[b] - c) / (4A)
            end
        end
    end
    N = nnodes(mesh)
    return sparse(I, J, Vm, N, N), sparse(I, J, Vl, N, N)
end

function PaperData(mesh::Mesh, V0::Float64, mass::Symbol=:consistent)
    Mm, L = p1_matrices(mesh)
    mass === :lumped && (Mm = spdiagm(0 => vec(sum(Mm; dims=2))))
    N = nnodes(mesh)
    M = ntris(mesh)
    return PaperData(Mm, L, vec(sum(Mm; dims=2)), nothing, NaN, NaN, NaN, V0, V0, sum(mesh.A0),
                     0, zeros(M), zeros(M), zeros(N), zeros(N), false, NaN, NaN, NaN, NaN)
end

"""
    paper_coefficients!(c, state, φ) -> c

Face coefficients of the paper energy, `c_k = E̅_k/2` with `E̅_k` the mean of `E(φ_i)` over the
three nodes ([13]).
"""
function paper_coefficients!(c::AbstractVector{Float64}, st::SimState, φ::AbstractVector{Float64})
    p = st.params
    @inbounds for (k, t) in enumerate(st.mesh.tris)
        c[k] = (stiffness(p, φ[t[1]]) + stiffness(p, φ[t[2]]) + stiffness(p, φ[t[3]])) / 6
    end
    return c
end

"""
    surface_area(mesh, x) -> A

Area of the deformed surface.
"""
function surface_area(mesh::Mesh, x::AbstractVector{Float64})
    A = 0.0
    @inbounds for t in mesh.tris
        y = gather(x, t)
        e = edge_vectors(y)
        A += norm(cross(_edge_a(e), _edge_b(e))) / 2
    end
    return A
end

# largest absolute principal Green strain of face k
@inline function _max_strain(mesh::Mesh, x::AbstractVector{Float64}, k::Int)
    @inbounds G11, G12, G21, G22 = _green_strain(edge_vectors(gather(x, mesh.tris[k])), mesh.g0inv[k])
    h = (G11 + G22) / 2
    d = (G11 - G22) / 2
    r = sqrt(max(d * d + G12 * G21, 0.0))
    return max(abs(h + r), abs(h - r))
end

"""
    paper_stress(state, c=state.κ) -> s

Largest membrane stress `max_k E̅_k·‖ε_k‖` of the current positions (`‖ε‖` = largest absolute
principal strain), with the face coefficients `c_k = E̅_k/2`.
"""
function paper_stress(st::SimState, c::AbstractVector{Float64}=st.κ)
    s = 0.0
    @inbounds for k in eachindex(c)
        s = max(s, 2c[k] * _max_strain(st.mesh, st.x, k))
    end
    return s
end

"""
    paper_load!(b, state) -> b

Nodal load `b_j = Σ_{k ∋ j} A_k·tr(ε_k²)/3` of the current positions (uses `paper.Wf`).
"""
function paper_load!(b::AbstractVector{Float64}, st::SimState)
    pd = st.paper::PaperData
    face_energies!(pd.Wf, st.mesh, st.x, MembraneMaterial())   # A0·tr(G²)
    fill!(b, 0.0)
    @inbounds for (k, t) in enumerate(st.mesh.tris)
        w = pd.Wf[k] / 3
        b[t[1]] += w
        b[t[2]] += w
        b[t[3]] += w
    end
    return b
end

function _paper_factor!(pd::PaperData, p::Params, Δt::Float64)
    if pd.F === nothing || pd.Fdt != Δt || pd.Fα != p.α || pd.FD != p.D
        A = pd.Mm * (1 / Δt + p.α) + p.D * pd.L
        pd.F = cholesky(Symmetric(A))
        pd.Fdt, pd.Fα, pd.FD = Δt, p.α, p.D
    end
    return pd.F
end

"""
    paper_phi_step!(state, Δt) -> state

Implicit Euler step of φ ([18]) with the strain of the current positions.
"""
function paper_phi_step!(st::SimState, Δt::Float64)
    pd = st.paper::PaperData
    p = st.params
    F = _paper_factor!(pd, p, Δt)
    paper_load!(pd.b, st)
    rhs = pd.Mm * st.ψ
    @inbounds for i in eachindex(rhs)
        rhs[i] = rhs[i] / Δt + p.kp * pd.b[i] + p.w0 * pd.mrow[i]
    end
    st.ψ .= F \ rhs
    return st
end

"""
    paper_steady_phi(state) -> φ

Steady φ for the current shape, `(αM + D·L) φ = κ·b(x) + w0·M·1` (for a uniformly strained
sphere `φ = κ/α·tr(ε²) + w0/α`, the paper's initial condition).
"""
function paper_steady_phi(st::SimState)
    pd = st.paper::PaperData
    p = st.params
    paper_load!(pd.b, st)
    A = p.α * pd.Mm + p.D * pd.L
    return cholesky(Symmetric(A)) \ (p.kp .* pd.b .+ p.w0 .* pd.mrow)
end

"""
    paper_uniform_phi(params, λ) -> φ0

Steady φ of a sphere uniformly stretched by `λ = r/R` (the paper's initial condition,
`φ = κ/α·½(r²/R² − 1)²`, plus `w0/α`).
"""
paper_uniform_phi(p::Params, λ::Real) = p.kp / p.α * (λ^2 - 1)^2 / 2 + p.w0 / p.α

# time resolution of ruptures in adaptive runs (see `adaptive_step_paper!`)
const _RUPTURE_DT = 1e-3

_paper_reset_volume(st::SimState) = isnan(st.params.Vreset) ? st.paper.Vreset0 : st.params.Vreset

"""
    step_paper!(state, Δt, sched) -> StepStats

One step of the paper's splitting scheme (see the header of `src/paper.jl`). With
`volume_model = :schedule` the target volume follows `sched` as in the legacy model (constant
within the step, sawtooth update afterwards).
"""
function step_paper!(st::SimState, Δt::Float64, sched::VolumeSchedule)
    t0 = time_ns()
    pd = st.paper::PaperData
    p = st.params
    osm = osmotic(st.opts)
    # 1. target volume of this step
    if osm
        A = surface_area(st.mesh, st.x)
        pd.posm = p.Π * (pd.S / st.V0 - 1)
        pd.Vrate = p.γ * (pd.posm - st.p) * A
        Vt = st.V0 + Δt * pd.Vrate
        Snew = pd.S + Δt * p.u * pd.Aref
    else
        Vt = st.V0
        Snew = pd.S
    end
    # 2. mechanics with φⁿ
    paper_coefficients!(st.κ, st, st.ψ)
    s = solve_equilibrium!(st, LinearFaces(st.κ), Vt)
    if st.opts.volume === :penalty
        st.p = p.η * (Vt - total_volume(st.solver.asm, st.mesh, st.x))
    end
    pd.smax = paper_stress(st, st.κ)
    # 3. φⁿ⁺¹
    paper_phi_step!(st, Δt)
    # 4. volume bookkeeping, rupture
    st.V0_solved = Vt
    if osm
        if pd.smax >= p.ST
            Vr = _paper_reset_volume(st)
            st.V0 = Vr
            pd.S = Vr
            pd.ruptures += 1
            pd.have_rate = false
        else
            st.V0 = Vt
            pd.S = Snew
        end
    else
        st.V0 = next_V0(sched, st.V0, Δt)
    end
    st.t += Δt
    st.step += 1
    return _stepstats(s, Δt, (time_ns() - t0) * 1e-9)
end

"""
    adaptive_step_paper!(state, h, sched; tstop=Inf) -> (StepStats, h_next)

One accepted step of the paper's scheme with the step size chosen from a local error estimate
(the scheme itself is unchanged). The scheme is first order in time; its local error is
estimated from the change of the rates, `err ≈ h²·|φ̇ⁿ⁺¹ − φ̇ⁿ|/(h + h_prev)` (φ̇ = (φⁿ⁺¹ − φⁿ)/h,
max-norm), and likewise for the osmotic volume. A step is rejected and repeated with a smaller
`h` when `err > atol + rtol·max|φ|` (`Options.atol`, `rtol`); `h` stays in
[`dtmin`, `dtmax`] and ends exactly at `tstop`. The first step and the step after a rupture
have no rate history and are accepted with the given `h`.

Ruptures are located in time: a step that ends in a rupture is repeated with `h/4` until
`h ≤ $(_RUPTURE_DT)` (or `dtmin`). With a long step the shape is computed with the stiffness of
the start of the step (the splitting's O(Δt) lag), which can push the stress over `ST` where
short steps stay below it; such a spurious rupture disappears when the step is shortened.
A step whose shape solve fails (`NewtonConvergenceError`) is repeated with `h/2`.
"""
function adaptive_step_paper!(st::SimState, h::Real, sched::VolumeSchedule; tstop::Real=Inf)
    opts = st.opts
    pd = st.paper::PaperData
    h = clamp(Float64(h), opts.dtmin, opts.dtmax)
    x0 = copy(st.x)
    φ0 = copy(st.ψ)
    V00, S0, p0, t0, step0 = st.V0, pd.S, st.p, st.t, st.step
    Vs0, rup0, Vrate0, hr0 = st.V0_solved, pd.ruptures, pd.Vrate, pd.have_rate
    function restore!()                       # back to the start of the step
        st.x .= x0
        st.ψ .= φ0
        st.V0, pd.S, st.p, st.t, st.step = V00, S0, p0, t0, step0
        st.V0_solved, pd.ruptures, pd.Vrate, pd.have_rate = Vs0, rup0, Vrate0, hr0
        invalidate_factorization!(st)
        return nothing
    end
    rejected = 0
    while true
        rem = Float64(tstop) - st.t
        hs, _ = _truncate_step(h, rem, opts.dtmax)
        local stats
        try
            stats = step_paper!(st, hs, sched)
        catch err
            (err isa NewtonConvergenceError && hs > opts.dtmin) || rethrow()
            restore!()                        # Newton failed (TASK.md §6): half the step
            h = max(hs / 2, opts.dtmin)
            rejected += 1
            continue
        end
        ruptured = pd.ruptures != rup0
        hev = max(_RUPTURE_DT, opts.dtmin)
        if ruptured && hs > hev
            restore!()                        # locate the rupture with shorter steps
            h = max(hs / 4, hev)
            rejected += 1
            continue
        end
        fac = _FAC_MAX
        if pd.have_rate && !ruptured
            hp = pd.hprev
            eφ = 0.0
            @inbounds for i in eachindex(φ0)
                r = (st.ψ[i] - φ0[i]) / hs
                eφ = max(eφ, abs(r - pd.rate[i]))
            end
            scale = hs^2 / (hs + hp)
            tolφ = opts.atol + opts.rtol * maximum(abs, st.ψ)
            ratio = scale * eφ / tolφ
            if osmotic(opts)
                tolV = opts.atol + opts.rtol * abs(st.V0)
                ratio = max(ratio, scale * abs(pd.Vrate - Vrate0) / tolV)
            end
            fac = ratio > 0 ? clamp(_FAC_SAFETY / sqrt(ratio), _FAC_MIN, _FAC_MAX) : _FAC_MAX
            if ratio > 1 && hs > opts.dtmin
                restore!()                    # error too large: shorter step
                h = max(hs * fac, opts.dtmin)
                rejected += 1
                continue
            end
        end
        @inbounds for i in eachindex(φ0)
            pd.rate[i] = (st.ψ[i] - φ0[i]) / hs
        end
        pd.have_rate = !ruptured
        pd.hprev = hs
        hnext = ruptured ? hev : clamp(hs * fac, opts.dtmin, opts.dtmax)
        # a step shortened to hit tstop does not limit the next one
        hs < h && !ruptured && (hnext = max(hnext, h))
        return StepStats(newton_its=stats.newton_its, factorizations=stats.factorizations,
                         solves=stats.solves, dt=hs, wall=stats.wall, rejected=rejected,
                         t_assembly=stats.t_assembly, t_factor=stats.t_factor,
                         t_solve=stats.t_solve), hnext
    end
end
