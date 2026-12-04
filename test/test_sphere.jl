# Spherical shape constraint (Options(shape = :sphere)): equilibrium on the sphere |x| = R,
# Newton in tangential coordinates and R (src/sphere.jl).
using HydraFast, Test, LinearAlgebra, Random

const _HF = HydraFast

_radii(x) = [norm(x[3i-2:3i]) for i in 1:length(x)÷3]
_spread(x) = (r = _radii(x); (maximum(r) - minimum(r)) / maximum(r))

# Tangential force components (max), mean radial force (∂E/∂R)/N and V at st.x, computed from a
# fresh gradient assembly (penalty: ∇E; constraint: ∇ΣG − p∇V with the least-squares p).
function _sphere_residual(st, ψ, V0; constraint=false)
    asm = st.solver.asm
    fm = LinearFaces(kappa.(Ref(st.params), ψ))
    _, V = _HF.assemble_gradient!(asm, st.mesh, fm, st.x)
    N = length(st.x) ÷ 3
    u = similar(st.x)
    for i in 1:N
        u[3i-2:3i] = normalize(st.x[3i-2:3i])
    end
    g = constraint ? asm.g - _HF._sphere_multiplier(u, asm.g, asm.gV) * asm.gV :
        asm.g - st.params.η * (V0 - V) * asm.gV
    tang = 0.0
    gR = 0.0
    for i in 1:N
        ui, gi = u[3i-2:3i], g[3i-2:3i]
        tang = max(tang, maximum(abs, gi - dot(gi, ui) * ui))
        gR += dot(gi, ui)
    end
    return tang, gR / N, V
end

# random point on the sphere of radius R near x (tangential and radial perturbation of size ε)
function _perturb_on_sphere(x, ε, rng)
    y = x .+ ε .* randn(rng, length(x))
    N = length(y) ÷ 3
    R = sum(_radii(y)) / N
    for i in 1:N
        y[3i-2:3i] = R * normalize(y[3i-2:3i])
    end
    return y
end

@testset "Options.shape" begin
    @test Options().shape === :free                          # default: reference behaviour
    @test Options(shape=:sphere).shape === :sphere
    @test Options(Options(integrator=:heun); shape=:sphere).integrator === :heun
    @test_throws ArgumentError Options(shape=:cube)
end

@testset "sphere equilibrium (penalty): stationary, minimal, quadratic Newton" begin
    X, tris = icosphere(2)
    m = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    o = Options(shape=:sphere)
    st = SimState(m, X, ψ; opts=o)
    s = solve_equilibrium!(st, ψ, st.V0)
    @test s.iterations <= 10
    @test _spread(st.x) < 1e-14
    tang, gRn, V = _sphere_residual(st, ψ, st.V0)
    @test tang < o.gtol && abs(gRn) < o.gtol
    E = total_energy(st, ψ, st.V0)
    # the free minimum is lower (the sphere is a constraint), but not by much here
    sf = SimState(m, X, ψ)
    solve_equilibrium!(sf, ψ, sf.V0)
    Ef = total_energy(sf, ψ, sf.V0)
    @test Ef < E < 1.1Ef
    @test _spread(sf.x) > 0.05                               # the free shape is not a sphere
    # local minimum on the sphere: nearby points on spheres have a higher energy
    rng = MersenneTwister(3)
    xs = copy(st.x)
    @test all(1:20) do _
        total_energy(st, ψ, st.V0, _perturb_on_sphere(xs, 1e-4, rng)) > E
    end
    # one Newton step from a perturbed equilibrium: the error falls quadratically (a wrong
    # reduced Hessian — e.g. without the curvature term — gives linear convergence)
    after = map((1e-3, 1e-4)) do ε
        st.x .= _perturb_on_sphere(xs, ε, MersenneTwister(5))
        @test_throws NewtonConvergenceError solve_equilibrium!(st, ψ, st.V0; opts=Options(o; maxit=0))
        t, gR, _ = _sphere_residual(st, ψ, st.V0)
        max(t, abs(gR))
    end
    @test after[1] / after[2] > 50                           # ×10 smaller error → ×100
end

@testset "sphere equilibrium with the volume constraint" begin
    X, tris = icosphere(2)
    m = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    o = Options(shape=:sphere, volume=:constraint)
    st = SimState(m, X, ψ; opts=o)
    s = solve_equilibrium!(st, ψ, st.V0)
    @test s.iterations <= 10
    @test _spread(st.x) < 1e-14
    tang, gRn, V = _sphere_residual(st, ψ, st.V0; constraint=true)
    @test tang < o.gtol && abs(gRn) < o.gtol
    @test abs(V - st.V0) <= o.gtol * st.V0
    @test st.p > 0                                           # inflated: positive pressure
    # quadratic convergence of one step
    xs = copy(st.x)
    after = map((1e-3, 1e-4)) do ε
        st.x .= _perturb_on_sphere(xs, ε, MersenneTwister(5))
        @test_throws NewtonConvergenceError solve_equilibrium!(st, ψ, st.V0; opts=Options(o; maxit=0))
        t, gR, _ = _sphere_residual(st, ψ, st.V0; constraint=true)
        max(t, abs(gR))
    end
    @test after[1] / after[2] > 50
    # a large penalty approaches the constrained sphere
    sp = SimState(m, X, ψ; params=Params(η=1e6), opts=Options(shape=:sphere))
    solve_equilibrium!(sp, ψ, sp.V0)
    @test isapprox(_radii(sp.x)[1], _radii(st.x)[1]; rtol=1e-4)
end

@testset "sphere: projection of the start, rotations" begin
    X, tris = icosphere(2)
    m = Mesh(X, tris)
    ψ = initial_psi(:cosine, X, tris)
    o = Options(shape=:sphere)
    st = SimState(m, X, ψ; opts=o)
    solve_equilibrium!(st, ψ, st.V0)
    # a start off the sphere (radial noise) is projected first: same equilibrium
    rng = MersenneTwister(1)
    Xn = X .* (1 .+ 0.05 .* rand(rng, size(X, 1)))
    s2 = SimState(m, Xn, ψ; opts=o)
    solve_equilibrium!(s2, ψ, s2.V0)
    @test isapprox(s2.x, st.x; atol=1e-8)
    @test_throws ArgumentError solve_equilibrium!(SimState(m, zeros(size(X)), ψ; opts=o), ψ, st.V0)
    # a rotated mesh gives the rotated equilibrium (up to a rotation about node 1, which the
    # gauge may fix differently): same radius, energy and strain of every face
    Q = Matrix(qr(randn(MersenneTwister(2), 3, 3)).Q)
    det(Q) < 0 && (Q[:, 1] .*= -1)
    XQ = X * Q'
    mQ = Mesh(XQ, tris)
    sQ = SimState(mQ, XQ, ψ; opts=o)
    solve_equilibrium!(sQ, ψ, sQ.V0)
    @test _radii(sQ.x)[1] ≈ _radii(st.x)[1]
    @test total_energy(sQ, ψ, sQ.V0) ≈ total_energy(st, ψ, st.V0)
    W, WQ = zeros(length(tris)), zeros(length(tris))
    face_energies!(W, m, st.x)
    face_energies!(WQ, mQ, sQ.x)
    @test isapprox(WQ, W; rtol=1e-6)
end

@testset "sphere: time integration keeps the shape spherical" begin
    X, tris = icosphere(2)
    m = Mesh(X, tris)
    ψ0 = initial_psi(:monopole, X, tris)
    for o in (Options(shape=:sphere), Options(shape=:sphere, integrator=:heun),
              Options(shape=:sphere, integrator=:trbdf2),
              Options(shape=:sphere, volume=:constraint, newton=:chord))
        st = SimState(m, X, ψ0; opts=o)
        run = simulate(st, 12, 0.02; schedule=VolumeSchedule(st.V0; V0grad=5.0))
        @test all(s -> _spread(s.x) < 1e-13, run.snapshots)
        @test any(diff([s.V0 for s in run.snapshots]) .< 0)          # through a sawtooth reset
        @test run.snapshots[end].ψ != ψ0
    end
    oa = Options(shape=:sphere, integrator=:trbdf2, adaptive=true)
    st = SimState(m, X, ψ0; opts=oa)
    run = simulate(st, 0.3; schedule=VolumeSchedule(st.V0; V0grad=5.0), Δt0=0.01, saveat=0.05)
    @test all(s -> _spread(s.x) < 1e-13, run.snapshots)
    @test run.snapshots[end].t == 0.3
end
