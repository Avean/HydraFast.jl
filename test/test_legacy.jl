# M1 acceptance: comparison with the reference code (Hydra_General).
# Reference data are produced by `legacy/generate_reference.jl` and stored in `test/data/`,
# so these tests run without the reference repository.
using HydraFast, Test, LinearAlgebra, JLD2, Random
using HydraFast: assemble_gradient!, total_volume, reference_target_volume

# Rigid alignment of B onto A (both N×3): rotation + translation minimising ‖A − R(B)‖.
function kabsch_align(A::AbstractMatrix, B::AbstractMatrix)
    ca = sum(A, dims=1) / size(A, 1)
    cb = sum(B, dims=1) / size(B, 1)
    H = (B .- cb)' * (A .- ca)
    U, _, V = svd(H)
    D = Diagonal([1.0, 1.0, sign(det(V * U'))])
    R = V * D * U'
    return (R * (B .- cb)')' .+ ca
end

# Reference gradient layout is [X; Y; Z] reshaped to N×3; HydraFast is interleaved.
interleave(G::AbstractMatrix) = vec(permutedims(G))

function check_energy_gradient(ref, mesh; formula=:signed)
    opts = Options(volume_formula=formula)
    X0 = ref["X0"]
    ncase = 0
    while haskey(ref, "eval_E_$(ncase + 1)")
        ncase += 1
        i = ncase
        Xp, ψ, V0 = ref["eval_X_$i"], ref["eval_psi_$i"], ref["eval_V0_$i"]
        st = SimState(mesh, X0, ψ; opts=opts, V0=V0)
        x = nodes_to_x(Xp)
        p = st.params
        E = total_energy(st, ψ, V0, x)
        Eref = ref["eval_E_$i"]
        @test abs(E - Eref) / abs(Eref) ≤ 1e-12
        # gradient
        asm = st.solver.asm
        κ = kappa.(Ref(p), ψ)
        EG, V = assemble_gradient!(asm, mesh, LinearFaces(κ), x)
        c = p.η * (V0 - V)
        g = asm.g .- c .* asm.gV
        gref = interleave(ref["eval_grad_$i"])
        @test maximum(abs, g - gref) / maximum(abs, gref) ≤ 1e-12
        # per-face stretching energies and volume
        W = zeros(ntris(mesh))
        HydraFast.face_energies!(W, mesh, x)
        Wref = ref["eval_W_$i"]
        @test maximum(abs, W - Wref) ≤ 1e-12 * maximum(abs, Wref)
        @test abs(V - ref["eval_V_$i"]) ≤ 1e-12 * abs(ref["eval_V_$i"])
    end
    @test ncase ≥ 1
end

function check_trajectory(ref, prefix; V0grad=0.0)
    X0 = ref["X0"]
    tris = ref["tris"]
    Xs = ref["$(prefix)_X"]
    ψs = ref["$(prefix)_psi"]
    T = length(Xs) - 1
    run = run_simulation(X0, tris, ref["psi_monopole"], T, 0.02; V0grad=V0grad)
    @test length(run.snapshots) == T + 1
    for n in 1:T
        snap = run.snapshots[n+1]
        Xf = x_to_nodes(snap.x)
        Xal = kabsch_align(Xs[n+1], Xf)
        @test maximum(abs, Xal - Xs[n+1]) ≤ 1e-6
        @test maximum(abs, snap.ψ - ψs[n+1]) ≤ 1e-8
    end
    # V0 used in step n is V0vec[n] of the reference
    V0vec = ref["$(prefix)_V0vec"]
    @test [s.V0 for s in run.snapshots[2:end]] ≈ V0vec[1:T] rtol = 1e-14
    return run
end

const REF_FILES = filter(f -> startswith(f, "ref_") && endswith(f, ".jld2"), readdir(DATADIR))

@testset "reference data present" begin
    @test "ref_IC_Even81.jld2" in REF_FILES
    @test "ref_IC_Even160.jld2" in REF_FILES
end

for file in REF_FILES
    ref = JLD2.load(joinpath(DATADIR, file))
    mesh = Mesh(ref["X0"], ref["tris"])
    @testset "$file: setup" begin
        @test reference_target_volume(mesh) ≈ ref["V0target"] rtol = 1e-13
        @test initial_psi(:monopole, ref["X0"], ref["tris"]) == ref["psi_monopole"]
    end
    @testset "$file: energy and gradient" begin
        check_energy_gradient(ref, mesh; formula=:signed)
        check_energy_gradient(ref, mesh; formula=:legacy_abs)
    end
    @testset "$file: 3 Euler steps, Monopole, Δt = 0.02" begin
        check_trajectory(ref, "traj")
    end
    if haskey(ref, "saw_X")
        @testset "$file: 3 steps with V0 sawtooth" begin
            check_trajectory(ref, "saw"; V0grad=ref["saw_V0grad"])
        end
    end
end

@testset "energy invariant under rigid motion" begin
    rng = MersenneTwister(7)
    X, tris = icosphere(2)
    mesh = Mesh(X, tris)
    ψ = rand(rng, ntris(mesh))
    st = SimState(mesh, X, ψ)
    Xp = X .* 1.2 .+ 0.02 .* randn(rng, size(X))
    E1 = total_energy(st, ψ, st.V0, nodes_to_x(Xp))
    Q = Matrix(qr(randn(rng, 3, 3)).Q)
    det(Q) < 0 && (Q[:, 1] .*= -1)
    Xr = Xp * Q' .+ randn(rng, 1, 3)
    E2 = total_energy(st, ψ, st.V0, nodes_to_x(Xr))
    @test abs(E1 - E2) ≤ 1e-12 * abs(E1)
end
