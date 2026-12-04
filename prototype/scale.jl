# Requires: ] add ForwardDiff StaticArrays   (SparseArrays/LinearAlgebra are stdlib)
# Usage: LEVELS="3 4 5" julia scale.jl
module Fast; include(joinpath(@__DIR__, "fast.jl")); end
using LinearAlgebra, Printf, Statistics, SparseArrays
function icosphere(level)
    t = (1 + sqrt(5)) / 2
    V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    V = [normalize(Float64.(v)) for v in V]
    F = [[1,12,6],[1,6,2],[1,2,8],[1,8,11],[1,11,12],[2,6,10],[6,12,5],[12,11,3],[11,8,7],[8,2,9],
         [4,10,5],[4,5,3],[4,3,7],[4,7,9],[4,9,10],[5,10,6],[3,5,12],[7,3,11],[9,7,8],[10,9,2]]
    for _ in 1:level
        cache = Dict{Tuple{Int,Int},Int}(); F2 = Vector{Vector{Int}}()
        mid(a, b) = get!(cache, minmax(a, b)) do
            push!(V, normalize((V[a] + V[b]) / 2)); length(V)
        end
        for f in F
            a, b, c = f; ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            append!(F2, [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        end
        F = F2
    end
    return permutedims(hcat(V...)), F
end
function bench(level; T=5, verbose=false)
    X0, F = icosphere(level)
    m = Fast.FMesh(X0, F)
    ψ0 = [mean(X0[i, 3] > 0 ? 1.0 : 0.0 for i in f) for f in F]
    V0 = 1.5 * Fast.volume(vec(permutedims(X0)), m)
    xs, ψs, times, iters = Fast.run_fast(m, X0, ψ0, T, 0.02; V0rest=V0, verbose=verbose)
    return size(X0, 1), length(F), times, iters, m, xs[end], ψs[end], V0
end
bench(1; T=2)   # compile
for lvl in parse.(Int, split(get(ENV, "LEVELS", "3 4 5 6")))
    N, M, times, iters, m, x, ψ, V0 = bench(lvl)
    @printf("N = %6d nodes (%6d DOF): step 1 (inflate from rest) %.3f s, %2d it | later steps %.4f s/step, %s it\n",
            N, 3N, times[1], iters[1], mean(times[2:end]), string(iters[2:end]))
    # breakdown at final state
    s = Fast.Solver(m); κ = Fast.kappa.(ψ); gr = zeros(3N); gV = zeros(3N)
    Fast.assemble!(s.S, s.pos, gr, gV, x, m, κ, V0)
    ta = @elapsed Fast.assemble!(s.S, s.pos, gr, gV, x, m, κ, V0)
    tc1 = @elapsed (F = cholesky(Symmetric(s.S); shift=1e-6))
    tc2 = @elapsed cholesky!(F, Symmetric(s.S); shift=1e-6)
    ts = @elapsed (F \ gr)
    @printf("      breakdown: assembly %.4f s, Cholesky (first, with symbolic) %.4f s, refactor %.4f s, solve %.5f s, nnz(H) = %d\n",
            ta, tc1, tc2, ts, nnz(s.S))
end
