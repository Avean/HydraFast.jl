# Paper model (Options(model = :paper), src/paper.jl): membrane element, P1 matrices, the φ step,
# osmotic bookkeeping and rupture, adaptive Δt, run files, setups, model presets and equations.
using HydraFast, Test, LinearAlgebra, Random, SparseArrays, JLD2

const _HFP = HydraFast

_ico_paper(level) = (XY = icosphere(level); (XY[1], XY[2], _HFP.Mesh(XY[1], XY[2])))

# a paper state on the sphere stretched by λ (V0 = λ³·V(reference)), uniform φ = φ0
function _paper_state(level, λ; params=Params(), opts=Options(model=:paper), φ0=nothing)
    X, _, m = _ico_paper(level)
    φ = φ0 === nothing ? fill(paper_uniform_phi(params, λ), size(X, 1)) : φ0
    V0 = λ^3 * total_volume(SignedVolume(), m, m.X0)
    return SimState(m, λ .* X, φ; params=params, opts=opts, V0=V0)
end

@testset "membrane element: analytic = AD, energy A0·tr(G²)" begin
    X, _, m = _ico_paper(2)
    rng = MersenneTwister(11)
    for k in (1, 77, 250)
        y = _HFP.gather(nodes_to_x(1.3 .* X), m.tris[k]) .+ 0.02 .* _HFP.SVector{9}(randn(rng, 9))
        G11, G12, G21, G22 = _HFP._green_strain(_HFP.edge_vectors(y), m.g0inv[k])
        G = [G11 G12; G21 G22]
        W1, g1, H1 = element_hess(AnalyticElements(MembraneMaterial()), y, m.g0inv[k], m.A0[k])
        W2, g2, H2 = element_hess(ADElements(MembraneMaterial()), y, m.g0inv[k], m.A0[k])
        @test W1 ≈ m.A0[k] * tr(G * G) rtol = 1e-12
        @test W1 ≈ W2 rtol = 1e-12
        @test maximum(abs, g1 - g2) <= 1e-10 * maximum(abs, g2)
        @test maximum(abs, H1 - H2) <= 1e-10 * maximum(abs, H2)
        @test element_grad(AnalyticElements(MembraneMaterial()), y, m.g0inv[k], m.A0[k])[2] ≈ g1
        # the legacy material is still A0·(tr G² + (tr G)²)
        @test element_energy(MembraneMaterial(), y, m.g0inv[k], m.A0[k]) == W1
        WL = element_energy(LegacyMaterial(), y, m.g0inv[k], m.A0[k])
        @test WL == element_energy(y, m.g0inv[k], m.A0[k])
        @test WL ≈ m.A0[k] * (tr(G * G) + tr(G)^2) rtol = 1e-12
        @test AnalyticElements() == AnalyticElements(LegacyMaterial())
    end
    # no allocations in the element kernels
    y = _HFP.gather(nodes_to_x(1.1 .* X), m.tris[3])
    b = AnalyticElements(MembraneMaterial())
    element_hess(b, y, m.g0inv[3], m.A0[3])
    @test (@allocated element_hess(b, y, m.g0inv[3], m.A0[3])) == 0
    @test (@allocated element_grad(b, y, m.g0inv[3], m.A0[3])) == 0
    @test _HFP.model_material(Options(model=:paper)) isa MembraneMaterial
    @test _HFP.material(_HFP.element_backend(Options(model=:paper))) isa MembraneMaterial
    @test _HFP.element_backend(Options()).mat isa LegacyMaterial
end

@testset "P1 mass and stiffness matrices" begin
    X, _, m = _ico_paper(3)
    Mm, L = p1_matrices(m)
    N = nnodes(m)
    @test size(Mm) == size(L) == (N, N)
    @test sum(Mm) ≈ sum(m.A0) rtol = 1e-12                  # ∫1 = area
    @test maximum(abs, L * ones(N)) < 1e-12                  # constants are in the kernel
    @test issymmetric(Mm) && maximum(abs, L - L') < 1e-14
    @test isposdef(Matrix(Mm))
    # Laplace–Beltrami on the (approximately unit) sphere: −Δz = 2z
    z = X[:, 3]
    @test (z' * L * z) / (z' * Mm * z) ≈ 2 rtol = 0.02
    # lumped mass: diagonal of the row sums
    pd = PaperData(m, 1.0, :lumped)
    @test isdiag(pd.Mm) && diag(pd.Mm) ≈ vec(sum(Mm; dims=2))
end

@testset "uniform stretch: steady φ = κ/α·½(λ²−1)²" begin
    for (λ, p) in ((1.2, Params()), (1.1, Params(kp=3.0, α=0.5, D=1e-3, w0=0.2)))
        st = _paper_state(2, λ; params=p)
        φs = paper_steady_phi(st)
        @test all(φ -> isapprox(φ, paper_uniform_phi(p, λ); rtol=1e-10), φs)
        # the uniform steady state is a fixed point of the implicit φ step
        st.ψ .= paper_uniform_phi(p, λ)
        paper_phi_step!(st, 0.1)
        @test maximum(abs, st.ψ .- paper_uniform_phi(p, λ)) < 1e-10 * paper_uniform_phi(p, λ)
        # load vector = tr(ε²)·(row sums of M)
        b = paper_load!(zeros(nnodes(st.mesh)), st)
        @test b ≈ (λ^2 - 1)^2 / 2 .* st.paper.mrow rtol = 1e-10
        # face coefficients E̅/2 and stress E̅·‖ε‖ with ‖ε‖ = (λ²−1)/2
        c = paper_coefficients!(zeros(ntris(st.mesh)), st, st.ψ)
        E = stiffness(p, paper_uniform_phi(p, λ))
        @test all(≈(E / 2), c)
        @test paper_stress(st, c) ≈ E * (λ^2 - 1) / 2 rtol = 1e-10
    end
    @test stiffness(Params(E0=2.0, β=1.0, Emin=0.1), 0.0) ≈ 2.1
end

@testset "implicit φ step: decay and diffusion" begin
    # undeformed sphere: no source; φ decays like 1/(1+αΔt)ⁿ in the mean and spreads
    X, _, m = _ico_paper(2)
    φ0 = initial_phi("monopole", X)
    p = Params(D=0.05)
    st = SimState(m, X, φ0; params=p, opts=Options(model=:paper, volume_model=:schedule),
                  V0=total_volume(SignedVolume(), m, m.X0))
    pd = st.paper
    mass0 = dot(pd.mrow, φ0)
    Δt = 0.1
    for _ in 1:5
        paper_phi_step!(st, Δt)
    end
    @test dot(pd.mrow, st.ψ) ≈ mass0 / (1 + p.α * Δt)^5 rtol = 1e-10
    @test isconcretetype(_HFP._CholFactor) && pd.F isa _HFP._CholFactor   # factorisation kept
    @test pd.Fdt == Δt
    @test maximum(st.ψ) - minimum(st.ψ) < maximum(φ0) - minimum(φ0)
end

@testset "osmotic step: bookkeeping and rupture" begin
    p = Params(ST=Inf)
    st = _paper_state(2, 1.1; params=p)
    φ0 = copy(st.ψ)
    st.ψ .+= 0.01 .* rand(MersenneTwister(3), length(φ0))
    solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0)
    pd = st.paper
    @test pd.S == st.V0 == pd.Vreset0                       # osmotic balance at the start
    sched = VolumeSchedule(st.V0)
    for n in 1:3
        V0, S, pr, A = st.V0, pd.S, st.p, surface_area(st.mesh, st.x)
        Δt = 0.02
        step!(st, Δt, sched)
        Vt = V0 + Δt * p.γ * (p.Π * (S / V0 - 1) - pr) * A
        @test st.V0 ≈ Vt rtol = 1e-14
        @test st.V0_solved == st.V0
        @test pd.S ≈ S + Δt * p.u * pd.Aref rtol = 1e-14
        @test st.p ≈ p.η * (Vt - total_volume(st.solver.asm, st.mesh, st.x)) rtol = 1e-12
        @test st.t ≈ n * Δt && st.step == n
    end
    @test pd.ruptures == 0
    snap = Snapshot(st)
    @test snap.p == st.p && snap.S == pd.S
    @test length(snap.ψ) == nnodes(st.mesh)
    # rupture: any stress above ST resets V and S to the start volume (or Vreset)
    for (Vr, expect) in ((NaN, st.paper.Vreset0), (3.5, 3.5))
        st2 = _paper_state(2, 1.1; params=Params(ST=1e-9, Vreset=Vr))
        step!(st2, 0.02, VolumeSchedule(st2.V0))
        @test st2.paper.ruptures == 1
        @test st2.V0 == st2.paper.S == expect
        @test st2.paper.smax >= 1e-9
    end
end

@testset "target-volume schedule with the paper model" begin
    st = _paper_state(2, 1.0; opts=Options(model=:paper, volume_model=:schedule))
    V00 = st.V0
    sched = VolumeSchedule(V00; V0grad=1.0)
    step!(st, 0.05, sched)
    @test st.V0_solved == V00 && st.V0 ≈ V00 + 0.05
    @test st.paper.S == V00                                  # untouched without osmosis
    @test isapprox(total_volume(st.solver.asm, st.mesh, st.x), V00; rtol=0.02)
end

@testset "adaptive Δt agrees with small fixed steps" begin
    rng = MersenneTwister(5)
    pert = 0.02 .* rand(rng, nnodes(_ico_paper(2)[3]))
    mk(o) = (st = _paper_state(2, 1.1; opts=o, params=Params(ST=Inf));
             st.ψ .+= pert;
             solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0);
             st)
    T = 0.4
    stf = mk(Options(model=:paper))
    simulate(stf, 400, T / 400)
    sta = mk(Options(model=:paper, adaptive=true, rtol=1e-4, atol=1e-6, dtmax=0.1))
    run = simulate(sta, T; Δt0=1e-3)
    @test sta.t ≈ T
    @test run.snapshots[end].t ≈ T
    nsteps = length(run.snapshots) - 1
    @test nsteps < 400
    scale = maximum(abs, stf.ψ)
    @test maximum(abs, sta.ψ - stf.ψ) < 0.02 * scale
    @test sta.V0 ≈ stf.V0 rtol = 1e-3
    @test_throws ArgumentError Options(model=:paper, integrator=:trbdf2)
    @test_throws ArgumentError Options(model=:paper, v0_first=true)
    @test_throws ArgumentError Options(volume_model=:osmotic)
    @test_throws ArgumentError Options(adaptive=true)            # legacy: TR-BDF2 only
    @test_throws DimensionMismatch SimState(_ico_paper(2)[3], _ico_paper(2)[1], zeros(320);
                                            opts=Options(model=:paper))
end

@testset "adaptive Δt: ruptures are located, spurious ones avoided" begin
    # start of bench/paper_bench.jl on icosphere(2): stretch 1.1, φ = steady + 0.01·monopole
    function start(p, o)
        X, _, m = _ico_paper(2)
        φ = paper_uniform_phi(p, 1.1) .+ 0.01 .* initial_phi("monopole", X)
        st = SimState(m, 1.1 .* X, φ; params=p, opts=o,
                      V0=1.1^3 * total_volume(SignedVolume(), m, m.X0))
        solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0)
        return st
    end
    # first rupture: (time, Δt of that step), or (NaN, NaN) if none until T
    function first_rupture(st; T, Δt=nothing)
        sched = VolumeSchedule(st.V0)
        h = 0.01
        while st.t < T - 1e-12
            if Δt === nothing
                stats, h = adaptive_step!(st, h, sched; tstop=T)
                st.paper.ruptures > 0 && return st.t, stats.dt
            else
                step!(st, Δt, sched)
                st.paper.ruptures > 0 && return st.t, Δt
            end
        end
        return NaN, NaN
    end
    # ST just above the largest stress of a fine fixed-step run: long adaptive steps overshoot
    # it (the lagged stiffness of the splitting); event location removes the false rupture
    p = Params(ST=0.121)
    @test isnan(first_rupture(start(p, Options(model=:paper)); T=4.0, Δt=0.0025)[1])
    @test isnan(first_rupture(start(p, Options(model=:paper, adaptive=true)); T=4.0)[1])
    # a real rupture: found by both, at nearly the same time, with a short step
    p = Params(ST=0.1)
    tf, _ = first_rupture(start(p, Options(model=:paper)); T=2.0, Δt=0.0025)
    ta, hr = first_rupture(start(p, Options(model=:paper, adaptive=true, rtol=1e-5, atol=1e-6)); T=2.0)
    @test 1.0 < tf < 1.5
    @test abs(ta - tf) < 0.02
    @test hr <= HydraFast._RUPTURE_DT
end

@testset "v0_first (collaborator's order)" begin
    X, T, m = _ico_paper(2)
    ψ = initial_psi(:monopole, X, T)
    V0 = _HFP.reference_target_volume(m)
    sched = VolumeSchedule(V0; V0grad=1.0)
    a = SimState(m, X, ψ; V0=V0)
    b = SimState(m, X, ψ; V0=V0, opts=Options(v0_first=true))
    step!(a, 0.05, sched)
    step!(b, 0.05, sched)
    @test a.V0_solved == V0 && a.V0 ≈ V0 + 0.05
    @test b.V0_solved ≈ V0 + 0.05 && b.V0 == b.V0_solved
    @test a.ψ == b.ψ                                           # ψ uses xⁿ in both orders
    @test total_volume(b.solver.asm, b.mesh, b.x) > total_volume(a.solver.asm, a.mesh, a.x)
    @test_throws ArgumentError Options(v0_first=true, integrator=:trbdf2)
end

@testset "run files and setups with the paper model" begin
    mktempdir() do dir
        st = _paper_state(2, 1.1)
        solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0)
        run = simulate(st, 5, 0.02; save_every=1)
        f = save_run(joinpath(dir, "paper.jld2"), run)
        r2 = load_run(f)
        @test r2.opts.model === :paper && r2.opts.volume_model === :auto
        @test [s.p for s in r2.snapshots] == [s.p for s in run.snapshots]
        @test [s.S for s in r2.snapshots] == [s.S for s in run.snapshots]
        @test r2.params == run.params
        # continue the run from its file
        s = build_state(SimSetup(mesh=f, psi="file", dt=0.02, opts=Options(model=:paper)))
        last = run.snapshots[end]
        @test s.state.t == last.t && s.state.ψ == last.ψ && s.state.x == last.x
        @test s.state.paper.S == last.S && s.state.p == last.p
        @test s.state.paper.Vreset0 == run.snapshots[1].V0
        # a legacy setup cannot continue a paper run, and vice versa
        @test_throws ArgumentError build_state(SimSetup(mesh=f, psi="file"))
        # fresh paper setup: nodal φ, V0 = V0factor·V(reference)
        s3 = build_state(SimSetup(mesh="icosphere 2", psi="monopole", V0factor=1.1^3,
                                  opts=Options(model=:paper)))
        @test length(s3.state.ψ) == nnodes(s3.state.mesh)
        @test s3.state.ψ == initial_phi("monopole", x_to_nodes(s3.state.mesh.X0))
        @test s3.state.V0 ≈ 1.1^3 * total_volume(SignedVolume(), s3.state.mesh, s3.state.mesh.X0)
        @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 2", psi="file",
                                                        opts=Options(model=:paper)))
        # fixed volume (GUI "V(t) = fixed V0"): V0 stays at V0factor·V(reference), no osmosis
        # and no rupture even above S_T
        s4 = build_state(SimSetup(mesh="icosphere 2", psi="0.19", V0factor=1.2^3, dt=0.02,
                                  params=Params(ST=1e-6),
                                  opts=Options(model=:paper, volume_model=:schedule)))
        st4 = s4.state
        V4 = 1.2^3 * total_volume(SignedVolume(), st4.mesh, st4.mesh.X0)
        @test st4.V0 ≈ V4 && s4.schedule.V0grad == 0
        S4 = st4.paper.S
        simulate(st4, 5, s4.dt; schedule=s4.schedule)
        @test st4.V0 == st4.V0_solved ≈ V4
        @test st4.paper.ruptures == 0 && st4.paper.smax > 1e-6 && st4.paper.S == S4
    end
    # snapshots of the legacy model: p and S are NaN-free only where defined
    old = Snapshot(0.0, 0, zeros(3), zeros(1), 1.0, 1.0, StepStats())
    @test isnan(old.p) && isnan(old.S)
end

@testset "model presets and equations" begin
    @test Set(keys(MODEL_PRESETS)) == Set(["repo", "repo-density", "collaborator", "paper"])
    for (name, mp) in MODEL_PRESETS
        @test model_name(mp.opts) == name
        eqs = model_equations(mp.opts, mp.params)
        @test length(eqs) >= 6
        @test all(e -> !isempty(e.first) && !isempty(e.second), eqs)
        @test !isempty(model_constants(mp.opts, mp.params))
    end
    @test model_name(Options()) == "repo"
    peq = Dict(model_equations(Options(model=:paper)))
    @test occursin("D", peq["morphogen [7], [18]"]) && haskey(peq, "osmosis [8]–[10]")
    @test !haskey(Dict(model_equations(Options(model=:paper, volume_model=:schedule))), "osmosis [8]–[10]")
    @test occursin("A^0", Dict(model_equations(MODEL_PRESETS["collaborator"].opts))["morphogen"])
    @test parse_params(params_text(Params(kp=3.0, ST=0.5), Options(model=:paper))) ==
          Params(kp=3.0, ST=0.5)
    # the repo preset is the default model (reference results unchanged)
    @test MODEL_PRESETS["repo"].opts == Options() && MODEL_PRESETS["repo"].params == Params()
    @test model_name(Options(source=:density)) == "repo-density"
end

@testset "mesh-independent repo preset (repo-density)" begin
    pre = MODEL_PRESETS["repo-density"]
    @test pre.opts == Options(source=:density) && pre.params == Params(σ0=1.562)
    # σ0 = 20 × mean face area of the reference mesh IC_Even81
    ref = JLD2.load(joinpath(@__DIR__, "data", "ref_IC_Even81.jld2"))
    mref = _HFP.Mesh(ref["X0"], ref["tris"])
    @test isapprox(pre.params.σ0, Params().σ0 * sum(mref.A0) / length(mref.A0); rtol=1e-3)
    @test _HFP.MEAN_FACE_AREA_EVEN81 == 0.0781
    # monopole, t = 1: area-weighted mean ψ the same on icosphere(2) and (3) (legacy: −25 %)
    function meanpsi(level, p)
        X, T, m = _ico_paper(level)
        st = SimState(m, X, initial_psi(:monopole, X, T); params=p.params, opts=p.opts)
        sched = VolumeSchedule(st.V0)
        for _ in 1:50
            step!(st, 0.02, sched)
        end
        return sum(m.A0 .* st.ψ) / sum(m.A0)
    end
    a2, a3 = meanpsi(2, pre), meanpsi(3, pre)
    @test isapprox(a2, a3; rtol=0.05)
    l2, l3 = meanpsi(2, MODEL_PRESETS["repo"]), meanpsi(3, MODEL_PRESETS["repo"])
    @test l3 < 0.8l2
end
