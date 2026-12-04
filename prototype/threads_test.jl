# Threaded assembly test. Usage on an 8-core CPU:  julia -t 8 threads_test.jl   (needs fast.jl, scale.jl in the same folder)
module Fast; include(joinpath(@__DIR__, "fast.jl")); end
using LinearAlgebra, SparseArrays, StaticArrays, ForwardDiff, Statistics, Printf, Base.Threads
include_string(Main, split(read(joinpath(@__DIR__, "scale.jl"), String), "bench(1; T=2)")[1])
# threaded assembly: contiguous chunks of triangles, per-thread buffers, then reduction
function assemble_threaded!(S, pos, gr, gV, x, m, κ, V0, bufs)
    nt = length(bufs); M = length(m.tris); chunks = [((c-1)*M÷nt+1):(c*M÷nt) for c in 1:nt]
    Vs = zeros(nt); Es = zeros(nt)
    @threads :static for c in 1:nt
        nz, g, gv = bufs[c]; fill!(nz, 0.0); fill!(g, 0.0); fill!(gv, 0.0)
        for k in chunks[c]                                  # volume first (needed for pressure)
            Vs[c] += Fast.Vel(Fast.gather(x, m.tris[k]))
        end
    end
    V = sum(Vs); cp = η * (V0 - V)
    @threads :static for c in 1:nt
        nz, g, gv = bufs[c]
        @inbounds for k in chunks[c]
            t = m.tris[k]; y = Fast.gather(x, t); d = Fast.dofs(t)
            f = z -> Fast.Wel(z, m.g0inv[k], m.A0[k])
            Es[c] += κ[k] * f(y)
            ge = ForwardDiff.gradient(f, y); He = ForwardDiff.hessian(f, y)
            gvv = ForwardDiff.gradient(Fast.Vel, y); Hv = ForwardDiff.hessian(Fast.Vel, y)
            H = κ[k] * He - cp * Hv
            for a in 1:9; g[d[a]] += κ[k] * ge[a] - cp * gvv[a]; gv[d[a]] += gvv[a]; end
            e = 81 * (k - 1)
            for b in 1:9, a in 1:9; e += 1; nz[pos[e]] += H[a, b]; end
        end
    end
    # reduction (also threaded, over index ranges)
    nzv = S.nzval; L = length(nzv); n = length(gr)
    @threads :static for c in 1:nt
        r = ((c-1)*L÷nt+1):(c*L÷nt)
        @inbounds for i in r; s = 0.0; for b in bufs; s += b[1][i]; end; nzv[i] = s; end
        r2 = ((c-1)*n÷nt+1):(c*n÷nt)
        @inbounds for i in r2; s = 0.0; s2 = 0.0; for b in bufs; s += b[2][i]; s2 += b[3][i]; end; gr[i] = s; gV[i] = s2; end
    end
    return sum(Es) + η/2 * (V0 - V)^2
end
const η = Fast.η
bench(1; T=2)
N, M, times, iters, m, x, ψ, V0 = bench(5; T=2)
κ = Fast.kappa.(ψ); n = 3N; s = Fast.Solver(m)
gr = zeros(n); gV = zeros(n); gr2 = zeros(n); gV2 = zeros(n)
E1 = Fast.assemble!(s.S, s.pos, gr, gV, x, m, κ, V0); nz1 = copy(s.S.nzval)
bufs = [(zeros(nnz(s.S)), zeros(n), zeros(n)) for _ in 1:nthreads()]
E2 = assemble_threaded!(s.S, s.pos, gr2, gV2, x, m, κ, V0, bufs)
@printf("threads = %d, BLAS threads = %d | check: |ΔE| = %.1e, max|Δg| = %.1e, max|ΔH| = %.1e\n",
        nthreads(), BLAS.get_num_threads(), abs(E1-E2), maximum(abs, gr-gr2), maximum(abs, nz1 - s.S.nzval))
ts = minimum(@elapsed(Fast.assemble!(s.S, s.pos, gr, gV, x, m, κ, V0)) for _ in 1:3)
tt = minimum(@elapsed(assemble_threaded!(s.S, s.pos, gr2, gV2, x, m, κ, V0, bufs)) for _ in 1:3)
F = cholesky(Symmetric(s.S); shift=1e-8)
tf = minimum(@elapsed(cholesky!(F, Symmetric(s.S); shift=1e-8)) for _ in 1:3)
@printf("N=%d: assembly serial %.4f s | threaded %.4f s | Cholesky refactor %.4f s\n", N, ts, tt, tf)
