# Simulation setup from plain values (GUI setup panel): ψ formulas, presets, mesh sources.
using HydraFast, Test, Random

@testset "ψ formulas equal the built-in initial conditions" begin
    X, tris = icosphere(3)
    for (name, f) in PSI_BUILTINS
        name == "random" && continue
        @test initial_psi(f, X, tris) == initial_psi(Symbol(name), X, tris)
    end
    Random.seed!(7)
    a = initial_psi(:random, X, tris)
    Random.seed!(7)
    @test initial_psi("rand()", X, tris) == a
    # aliases, Bool results, x/y/z, comparison chains
    @test initial_psi("theta < pi/2", X, tris) == initial_psi(:monopole, X, tris)
    @test initial_psi("z > 0 ? 1.0 : 0.0", X, tris) == initial_psi("z > 0", X, tris)
    ψ = initial_psi("0.25 < θ < 1 && abs(φ) <= π", X, tris)
    @test all(v -> 0 <= v <= 1, ψ) && 0 < sum(ψ) < length(ψ)
    @test initial_psi("r", X, tris) ≈ ones(length(tris)) atol = 1e-12
    @test psi_formula("1 + x")(0.0, 0.0, 2.0, 0.0, 0.0) == 3.0
    # ϕ (\phi), %, √, ∛, Inf; numbers are Float64 (no Int overflow), integer powers stay exact
    @test initial_psi("ϕ", X, tris) == initial_psi("φ", X, tris)
    fv(t) = psi_formula(t)(2.5, 0.0, 0.0, 0.0, 0.0)
    @test fv("θ % 1 + √4 + ∛8") == 4.5
    @test fv("min(Inf, 2)") == 2.0
    @test fv("10^20") == 1e20
    @test fv("2^-1 + 7/2") == 4.0
    @test fv("true && θ > 1 ? 1 : 0") == 1.0
    @test fv("θ^2") == 2.5 * 2.5
end

@testset "ψ from a Julia function" begin
    X, tris = icosphere(2)
    @test initial_psi((θ, φ) -> θ < π / 2 ? 1 : 0, X, tris) == initial_psi(:monopole, X, tris)
    @test initial_psi((θ, φ, x, y, z) -> z > 0, X, tris) == initial_psi("z > 0", X, tris)
    @test_throws ArgumentError initial_psi(() -> 1.0, X, tris)
end

@testset "invalid formulas are rejected before anything runs" begin
    for bad in ["run(`ls`)", "x = 1", "foo(θ)", "θ +", "", "  ", "a.b", "[1, 2]", "θ -> 1",
                "eval(:(1))", "Base.exit()", "unknown_var + 1", "1; 2", "ccall(:f, Int, ())",
                "rand(3)", "rand(10^9)"]
        @test_throws ArgumentError psi_formula(bad)
    end
    X, tris = icosphere(1)
    @test_throws ArgumentError initial_psi("1/0", X, tris)       # non-finite values
    @test_throws ArgumentError initial_psi("log(0)", X, tris)
    @test_throws ArgumentError initial_psi("sqrt(-1)", X, tris)  # evaluation errors
end

@testset "preset file" begin
    dir = mktempdir()
    p = joinpath(dir, "presets.txt")
    @test read_psi_presets(p) == Pair{String,String}[]               # missing file
    write(p, "# my initial conditions\n\nband = abs(z) < 0.3\ncap = θ < 0.5 # small cap\n")
    @test read_psi_presets(p) == ["band" => "abs(z) < 0.3", "cap" => "θ < 0.5"]
    save_psi_preset(p, "stripes", "0.5 + 0.5*sin(4φ)")
    save_psi_preset(p, "band", "abs(z) < 0.2")                      # replace in place
    pr = read_psi_presets(p)
    @test first.(pr) == ["band", "cap", "stripes"]
    @test pr[1].second == "abs(z) < 0.2"
    @test startswith(readlines(p)[1], "# my initial conditions")     # comments kept
    @test_throws ArgumentError save_psi_preset(p, "monopole", "θ < 1")   # built-in name
    @test_throws ArgumentError save_psi_preset(p, "a=b", "θ < 1")
    @test_throws ArgumentError save_psi_preset(p, "x", "foo(θ)")         # invalid formula
    @test first.(read_psi_presets(p)) == ["band", "cap", "stripes"]
    write(p, "broken line\n")
    @test_throws ArgumentError read_psi_presets(p)
end

# minimal OFF writer (0-based faces)
function _write_off(path, X, tris)
    open(path, "w") do io
        println(io, "OFF")
        println(io, size(X, 1), " ", length(tris), " 0")
        for i in axes(X, 1)
            println(io, X[i, 1], " ", X[i, 2], " ", X[i, 3])
        end
        for t in tris
            println(io, "3 ", t[1] - 1, " ", t[2] - 1, " ", t[3] - 1)
        end
    end
    return path
end

@testset "build_state: mesh sources and ψ" begin
    r = build_state(SimSetup(mesh="icosphere 2", psi="dimple", dt=0.05, V0grad=1.0))
    X, tris = icosphere(2)
    @test r.state.mesh.N == 162 && r.dt == 0.05
    @test r.state.ψ == initial_psi(:dimple, X, tris)
    @test r.state.x == nodes_to_x(X)
    @test r.schedule.V0grad == 1.0 && r.schedule.V0rest == r.state.V0
    @test r.state.V0 ≈ 1.5 * total_volume(SignedVolume(), r.state.mesh, r.state.mesh.X0)
    @test occursin("162 nodes", r.info)
    @test build_state(SimSetup(mesh="Icosphere(1)", psi=":monopole")).state.mesh.N == 42
    # options and constants are passed through
    o = Options(newton=:chord, integrator=:trbdf2)
    r = build_state(SimSetup(mesh="icosphere 1", opts=o, params=Params(σ0=10.0)))
    @test r.state.opts === o && r.state.params.σ0 == 10.0

    dir = mktempdir()
    off = _write_off(joinpath(dir, "sphere.off"), X, tris)
    r = build_state(SimSetup(mesh=off, psi="cosine"))
    @test r.state.ψ == initial_psi(:cosine, X, tris) && occursin("sphere.off", r.info)
    @test_throws ArgumentError build_state(SimSetup(mesh=off, psi="file"))   # no ψ in an OFF

    sample = joinpath(DATADIR, "ic_sample_Even81.jld2")
    if isfile(sample)
        s = load_ic(sample)
        r = build_state(SimSetup(mesh=sample, psi="file"))
        @test r.state.ψ == s.Psivals && r.state.x == nodes_to_x(s.Nodes)
        r = build_state(SimSetup(mesh=sample, psi="monopole"))
        @test r.state.ψ == initial_psi(:monopole, s.Nodes, s.Triangles)   # reference face order
    end

    # a saved run: "file" continues from its last snapshot like an uninterrupted run (V0 grows
    # by 0.1 per step and is reset above V0rest + 0.35: resets after steps 2 and 6)
    m, ψ0 = Mesh(X, tris), initial_psi(:monopole, X, tris)
    st = SimState(m, X, ψ0)
    sch = VolumeSchedule(0.95 * st.V0; V0grad=5.0, V0thresh=0.95 * st.V0 + 0.35)
    full = simulate(SimState(m, X, ψ0), 8, 0.02; schedule=sch)
    run = simulate(st, 4, 0.02; schedule=sch)
    rp = save_run(joinpath(dir, "run.jld2"), run)
    lst = run.snapshots[end]
    r = build_state(SimSetup(mesh=rp, psi="file", dt=0.02, V0grad=5.0))
    @test r.state.x == lst.x && r.state.ψ == lst.ψ && r.state.t == lst.t && r.state.step == 4
    @test r.state.V0 == st.V0 && r.state.V0_solved == st.V0_solved    # the state after step 4
    @test r.schedule == sch
    @test occursin("continued", r.info)
    cont = simulate(r.state, 4, 0.02; schedule=r.schedule)
    @test [s.V0 for s in cont.snapshots[2:end]] == [s.V0 for s in full.snapshots[6:end]]
    @test any(diff([s.V0 for s in full.snapshots]) .< 0)                 # a reset happened
    @test isapprox(cont.snapshots[end].x, full.snapshots[end].x; atol=1e-12)
    @test isapprox(cont.snapshots[end].ψ, full.snapshots[end].ψ; atol=1e-12)
    @test cont.snapshots[end].step == 8
    # adaptive run: the continuous sawtooth, also when the last step ends on a reset
    oa = Options(integrator=:trbdf2, adaptive=true)
    for tend in (0.13, 0.1)
        sa = SimState(m, X, ψ0; opts=oa)
        runa = simulate(sa, tend; schedule=VolumeSchedule(sa.V0; V0grad=5.0), Δt0=0.01)
        ra = build_state(SimSetup(mesh=save_run(joinpath(dir, "runa.jld2"), runa), psi="file",
                                  V0grad=5.0, opts=oa))
        @test ra.state.V0 == sa.V0 && ra.state.V0_solved == sa.V0_solved
        @test ra.state.t == sa.t
    end
    # a run with only its initial snapshot keeps that V0
    r0 = simulate(SimState(m, X, ψ0), 0, 0.02)
    @test build_state(SimSetup(mesh=save_run(joinpath(dir, "r0.jld2"), r0), psi="file")).state.V0 ==
          r0.snapshots[1].V0
    # fresh start on the run's mesh: the start volume is the rest volume (not the run's)
    r = build_state(SimSetup(mesh=rp, psi="smooth"))
    @test r.state.x == run.mesh.X0 && r.state.t == 0.0
    @test r.state.ψ == initial_psi(:smooth, X, tris)
    @test r.schedule.V0rest == r.state.V0 && r.state.V0 != sch.V0rest

    # errors
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 9"))
    @test_throws ArgumentError build_state(SimSetup(mesh=joinpath(dir, "missing.off")))
    @test_throws ArgumentError build_state(SimSetup(mesh=""))
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", psi="file"))
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", psi="monopol"))
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", dt=0.0))
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", V0grad=NaN))
    # sawtooth amplitude: threshold = rest + V0amp (0.5 by default, as the reference)
    @test r.schedule.V0thresh == r.schedule.V0rest + 0.5
    ra = build_state(SimSetup(mesh="icosphere 1", V0grad=1.0, V0amp=12.5))
    @test ra.schedule.V0thresh == ra.schedule.V0rest + 12.5 && ra.schedule.V0grad == 1.0
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", V0amp=0.0))
    @test_throws ArgumentError build_state(SimSetup(mesh="icosphere 1", V0amp=Inf))
    write(joinpath(dir, "x.txt"), "x")
    @test_throws ArgumentError build_state(SimSetup(mesh=joinpath(dir, "x.txt")))
end

@testset "model constants as text" begin
    @test parse_params(params_text(Params())) == Params()
    p = parse_params("eta=50, κ0=4; beta=3.5")
    @test (p.η, p.κ0, p.κ1, p.β) == (50.0, 4.0, 50.0, 3.5)
    @test parse_params("σ0=7", p).η == 50.0                    # base values kept
    @test parse_params("") == Params()
    @test parse_params("η = 50 , β= 3") == parse_params("η=50 β=3")
    @test_throws ArgumentError parse_params("ζ=1")
    q = parse_params("κ=3, D=1e-3, Π=10, γ=0.5, ST=Inf")      # paper-model constants
    @test (q.kp, q.D, q.Π, q.γ, q.ST) == (3.0, 1e-3, 10.0, 0.5, Inf)
    @test isnan(parse_params("").Vreset)
    @test_throws ArgumentError parse_params("D=Inf")
    @test_throws ArgumentError parse_params("η=abc")
    @test_throws ArgumentError parse_params("η")
end

@testset "ψ = level + perturbation (builder)" begin
    X, tris = icosphere(3)
    ψc = initial_psi(psi_ic_formula(level=0.3, kind=:none), X, tris)
    @test all(==(0.3), ψc)
    @test initial_psi(psi_ic_formula(level=0.3, amplitude=0.0, kind=:bump), X, tris) == ψc
    # Gaussian bump at the north pole: largest on the faces at the pole, symmetric in φ
    f = psi_ic_formula(level=0.2, amplitude=0.5, kind=:bump, theta0=0, width=20)
    ψ = initial_psi(f, X, tris)
    θc = [acos(clamp(sum(X[t, 3]) / 3 / sqrt(sum(abs2, sum(X[t, :]; dims=1) ./ 3)), -1, 1)) for t in tris]
    @test θc[argmax(ψ)] < deg2rad(10)
    @test all(v -> 0.2 <= v <= 0.7, ψ)
    @test maximum(ψ[θc .> deg2rad(120)]) < 0.2 + 1e-3
    # cap of 30° around a point on the equator
    ψ = initial_psi(psi_ic_formula(level=0, amplitude=1, kind=:cap, theta0=90, phi0=45, width=30), X, tris)
    @test 0 < count(>(0.99), ψ) < length(ψ) / 8
    # Legendre P2 and azimuthal modes against direct formulas
    @test initial_psi(psi_ic_formula(level=0.5, amplitude=0.2, kind=:legendre, mode=2, clamp=false), X, tris) ≈
          initial_psi("0.5 + 0.2*(3*cos(θ)^2 - 1)/2", X, tris)
    @test initial_psi(psi_ic_formula(level=0.5, amplitude=0.2, kind=:azimuthal, mode=3, phi0=10, clamp=false), X, tris) ≈
          initial_psi((θ, φ) -> 0.5 + 0.2 * sin(θ)^3 * cos(3 * (φ - deg2rad(10))), X, tris)
    for l in 0:6
        psi_formula(psi_ic_formula(kind=:legendre, mode=l))        # all modes compile
    end
    for k in PSI_PERTURBATIONS, t0 in (0, 60), p0 in (0, -30)     # all kinds and angle cases compile
        psi_formula(psi_ic_formula(kind=k, theta0=t0, phi0=p0, mode=2))
    end
    @test initial_psi(psi_ic_formula(level=0, amplitude=1, kind=:cap, theta0=90, phi0=0, width=30), X, tris) ≈
          initial_psi((θ, φ) -> acos(clamp(sin(θ) * cos(φ), -1, 1)) < deg2rad(30) ? 1 : 0, X, tris)
    # clamp keeps ψ in [0, 1]; noise stays within level ± amplitude
    @test all(v -> 0 <= v <= 1, initial_psi(psi_ic_formula(level=0.9, amplitude=0.5, kind=:legendre, mode=1), X, tris))
    ψn = initial_psi(psi_ic_formula(level=0.5, amplitude=0.1, kind=:noise), X, tris)
    @test all(v -> 0.4 <= v <= 0.6, ψn) && length(unique(ψn)) > 100
    @test_throws ArgumentError psi_ic_formula(kind=:wave)
    @test_throws ArgumentError psi_ic_formula(kind=:bump, width=0)
    @test_throws ArgumentError psi_ic_formula(kind=:legendre, mode=7)
    @test_throws ArgumentError psi_ic_formula(kind=:azimuthal, mode=0)
    @test_throws ArgumentError psi_ic_formula(level=NaN)
end
