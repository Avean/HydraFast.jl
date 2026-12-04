# Requires: ] add ForwardDiff Optim LineSearches JLD2 ADTypes StaticArrays
# Usage: HYDRA_REPO=path/to/Hydra_General IC=IC_Even160 T=3 julia validate.jl
include(joinpath(@__DIR__, "orig_harness.jl"))
module Fast; include(joinpath(@__DIR__, "fast.jl")); end
using Printf
T = parse(Int, get(ENV, "T", "3"))
m = Fast.FMesh(Sphere0.Nodes, Sphere0.Triangles)
# 1) same energy & gradient at a perturbed state
x0 = Nodes2xvec(Sphere0.Nodes); Xp = Sphere0.Nodes .* 1.1 .+ 0.01 .* randn(size(Sphere0.Nodes))
E1 = EnergyFunctional(Xp, Sphere0.Triangles, psivalsMonopole)
xi = vec(permutedims(Xp)); κ = Fast.kappa.(psivalsMonopole)
E2 = Fast.energy(xi, m, κ, V0target)
g1 = ForwardDiff.gradient(x -> EnergyFunctional(x, Sphere0.Triangles, psivalsMonopole), Nodes2xvec(Xp))
g2 = zeros(length(xi)); Fast.energy_grad!(g2, xi, m, κ, V0target)
g2r = vec(reshape(g2, 3, :)')   # back to [X;Y;Z] ordering
@printf("energy repo = %.12f, fast = %.12f, rel.diff = %.2e\n", E1, E2, abs(E1-E2)/abs(E1))
@printf("gradient max |diff| = %.2e (max |g| = %.2e)\n", maximum(abs, g1 - g2r), maximum(abs, g1))
# timing of single evaluations
Fast.energy_grad!(g2, xi, m, κ, V0target)
tg = @elapsed for _ in 1:100; Fast.energy_grad!(g2, xi, m, κ, V0target); end
s = Fast.Solver(m); gr = zeros(length(xi)); gV = zeros(length(xi))
Fast.assemble!(s.S, s.pos, gr, gV, xi, m, κ, V0target)
th = @elapsed for _ in 1:100; Fast.assemble!(s.S, s.pos, gr, gV, xi, m, κ, V0target); end
@printf("fast gradient: %.3f ms | fast gradient+sparse Hessian assembly: %.3f ms\n", 10tg, 10th)
# 2) same trajectory
println("--- repo code ---")
Sim = RunSimulation(SphereMonopole, T, 0.02)
println("--- fast code ---")
xs, ψs, times, iters = Fast.run_fast(m, Sphere0.Nodes, psivalsMonopole, T, 0.02; V0rest=V0target)
Xf = permutedims(reshape(xs[end], 3, :))
# remove rigid motion (no traction => shape only defined up to translation/rotation): Kabsch alignment
function kabsch(A, B)  # align B onto A
    ca = sum(A, dims=1)/size(A,1); cb = sum(B, dims=1)/size(B,1)
    H = (B .- cb)' * (A .- ca); U, _, V = svd(H); D = Diagonal([1, 1, sign(det(V*U'))])
    Rm = V * D * U'
    return (Rm * (B .- cb)')' .+ ca
end
Xal = kabsch(Sim.Spherevec[end].Nodes, Xf)
@printf("after rigid alignment: max |x_repo - x_fast| = %.2e\n", maximum(abs, Xal - Sim.Spherevec[end].Nodes))
@printf("after %d steps: max |x_repo - x_fast| = %.2e, max |psi diff| = %.2e, radius ~ %.3f\n",
        T, maximum(abs, Xf - Sim.Spherevec[end].Nodes), maximum(abs, ψs[end] - Sim.Spherevec[end].Psivals),
        maximum(norm.(eachrow(Xf))))
