# Element-derivative benchmark (M5): AD vs analytic element Hessians and Hessian assembly.
#
#   julia --project -t 1 bench/elements_bench.jl [levels...]      (default levels: 5 6)
#   julia --project bench/elements_bench.jl compile               (compile times only)
#   SKIP_COMPILE=1 julia --project -t 1 bench/elements_bench.jl   (no compile times)
#
# Needs BenchmarkTools in the global environment (it is not a package dependency).
# Prints per-call times of `element_hess` / `volume_hess` (and the gradient versions), a sweep
# over all faces without scatter, the scatter alone, and `assemble!` / `assemble_gradient!`, for
# `ADElements()` and `AnalyticElements()`; then scatter variants and prototype assembly kernels
# (block positions instead of the 81-entry `pos` map, without the zero rank-one term of
# `LinearFaces`) as input for src/assembly.jl; then the compile time (first call, fresh process)
# of the element functions and of `assemble!`. Times are minima over BenchmarkTools samples.
using HydraFast
using HydraFast: gather, dofs, assemble!, assemble_gradient!
using BenchmarkTools, StaticArrays, LinearAlgebra, Random, Printf

const LEVELS = isempty(ARGS) || ARGS == ["compile"] ? [5, 6] : parse.(Int, ARGS)
const BACKENDS = (ADElements(), AnalyticElements())
bname(b) = b isa ADElements ? "AD" : "analytic"

function setup(level)
    X, tris = icosphere(level)
    mesh = Mesh(X, tris)
    rng = Xoshiro(1)
    x = 1.15 .* mesh.X0 .+ 0.02 .* randn(rng, length(mesh.X0))
    κ = kappa.(Ref(Params()), rand(rng, ntris(mesh)))
    return mesh, x, LinearFaces(κ)
end

# Sweep over all faces: element Hessian (stretching + volume) and the per-face combination
# done by the assembly kernel, accumulated into one 9×9 sum instead of scattered.
function sweep_elements(b, vf, mesh, fm, x, c)
    acc = zero(SMatrix{9,9,Float64,81})
    @inbounds for k in eachindex(mesh.tris)
        y = gather(x, mesh.tris[k])
        W, gW, HW = element_hess(b, y, mesh.g0inv[k], mesh.A0[k])
        Vk, gVk, HVk = volume_hess(b, vf, y)
        κ = fm.κ[k]
        acc += κ * HW - c * HVk
    end
    return acc
end

# Scatter alone: the same nzval updates as the assembly kernel with a fixed element matrix.
function sweep_scatter!(nz, pos, mesh, He::SMatrix{9,9,Float64,81})
    fill!(nz, 0.0)
    @inbounds for k in eachindex(mesh.tris)
        o = 81 * (k - 1)
        for j in 1:81
            nz[pos[o+j]] += He[j]
        end
    end
    return nz
end

function per_call(level)
    mesh, x, fm = setup(level)
    k = 17
    y = gather(x, mesh.tris[k])
    h = mesh.g0inv[k]
    A0 = mesh.A0[k]
    println("per call (one face of icosphere($level)), ns:")
    for b in BACKENDS
        te = @belapsed element_hess($b, $(Ref(y))[], $(Ref(h))[], $(Ref(A0))[])
        tg = @belapsed element_grad($b, $(Ref(y))[], $(Ref(h))[], $(Ref(A0))[])
        tv = @belapsed volume_hess($b, SignedVolume(), $(Ref(y))[])
        tva = @belapsed volume_hess($b, AbsVolume(), $(Ref(y))[])
        tvg = @belapsed volume_grad($b, SignedVolume(), $(Ref(y))[])
        @printf("  %-8s  element_hess %6.1f  element_grad %6.1f  volume_hess %6.1f (abs %6.1f)  volume_grad %6.1f\n",
                bname(b), 1e9te, 1e9tg, 1e9tv, 1e9tva, 1e9tvg)
    end
end

function assembly(level)
    mesh, x, fm = setup(level)
    M = ntris(mesh)
    c = 3.7
    @printf("icosphere(%d): %d nodes, %d faces; times in ms (per face in ns)\n", level, nnodes(mesh), M)
    res = Dict{String,Float64}()
    for b in BACKENDS
        asm = Assembler(mesh; backend=b)
        assemble!(asm, mesh, fm, x, c)
        @assert (@allocated assemble!(asm, mesh, fm, x, c)) == 0
        ta = @belapsed assemble!($asm, $mesh, $fm, $x, $c)
        tg = @belapsed assemble_gradient!($asm, $mesh, $fm, $x)
        ts = @belapsed sweep_elements($b, SignedVolume(), $mesh, $fm, $x, $c)
        res["assemble_$(bname(b))"] = ta
        res["sweep_$(bname(b))"] = ts
        @printf("  %-8s  assemble! %7.2f (%5.0f)   element sweep, no scatter %7.2f (%5.0f)   assemble_gradient! %6.2f (%4.0f)\n",
                bname(b), 1e3ta, 1e9ta / M, 1e3ts, 1e9ts / M, 1e3tg, 1e9tg / M)
    end
    asm = Assembler(mesh)
    He = SMatrix{9,9,Float64}(reshape(1.0:81.0, 9, 9))
    tsc = @belapsed sweep_scatter!($(asm.S.nzval), $(asm.pos), $mesh, $He)
    @printf("  scatter alone (fill! + 81 nzval updates per face) %6.2f (%5.0f)\n", 1e3tsc, 1e9tsc / M)
    @printf("  speed-up assemble! AD/analytic: %.2f×   element sweep AD/analytic: %.2f×\n",
            res["assemble_AD"] / res["assemble_analytic"], res["sweep_AD"] / res["sweep_analytic"])
end

# ---------------------------------------------------------------------------------------------
# Scatter variants (prototypes for src/assembly.jl; not used by the package). All start with
# fill!(nz, 0) and add one fixed element matrix per face, so only the scatter is timed.
# ---------------------------------------------------------------------------------------------

# Block positions: in the CSC pattern the three columns of node j have identical row lists
# (all DOFs of j and its neighbours, length L_j = colptr[3j−1] − colptr[3j−2]), and the three
# rows of node i are consecutive in each of them. So the 3×3 block (i, j) of a face is stored at
# p0 + c·L_j + r (r, c = 0, 1, 2) with p0 = position of (3i−2, 3j−2): one position per block
# (9 per face) instead of 81, plus one stride per node.
function block_positions(mesh, S, pos)
    M = ntris(mesh)
    bpos = Vector{Int32}(undef, 9M)
    for k in 1:M, J in 1:3, I in 1:3
        bpos[9(k-1)+3(J-1)+I] = pos[81(k-1)+9(3(J-1))+3(I-1)+1]
    end
    stride = Int32[S.colptr[3j-1] - S.colptr[3j-2] for j in 1:nnodes(mesh)]
    # check the layout assumption against pos
    for k in 1:M, J in 1:3, I in 1:3, c in 0:2, r in 0:2
        p = bpos[9(k-1)+3(J-1)+I] + c * stride[mesh.tris[k][J]] + r
        p == pos[81(k-1)+9(3(J-1)+c)+3(I-1)+r+1] || error("block layout assumption violated")
    end
    return bpos, stride
end

function scatter_pos!(nz, pos::Vector{T}, M, He) where {T}
    fill!(nz, 0.0)
    @inbounds for k in 1:M
        o = 81 * (k - 1)
        for j in 1:81
            nz[pos[o+j]] += He[j]
        end
    end
    return nz
end

@inline function _scatter_block!(nz, p0::Int, L::Int, He, I::Int, J::Int, upper_only::Bool)
    @inbounds for c in 0:2
        q = p0 + c * L
        b = 3(J - 1) + c + 1
        for r in 0:2
            (upper_only && I == J && r > c) && continue
            nz[q+r] += He[3(I-1)+r+1, b]
        end
    end
end

# upper_only: only blocks with global node i ≤ j (and the upper half of diagonal blocks), as
# needed for Symmetric(S, :U) — the lower triangle is not assembled.
function scatter_blocks!(nz, bpos, stride, tris, He, upper_only::Bool)
    fill!(nz, 0.0)
    @inbounds for k in eachindex(tris)
        t = tris[k]
        o = 9 * (k - 1)
        for J in 1:3
            L = Int(stride[t[J]])
            for I in 1:3
                upper_only && t[I] > t[J] && continue
                _scatter_block!(nz, Int(bpos[o+3(J-1)+I]), L, He, I, J, upper_only)
            end
        end
    end
    return nz
end

# Prototype of the Hessian kernel (LinearFaces; same element work as
# `_assemble_hessian_kernel!`): `blocks` selects the block scatter instead of `pos`, `rank1`
# keeps the face-model term G''·∇W∇Wᵀ (identically zero for LinearFaces) as the current kernel
# does. Shows the attainable `assemble!` time with each change.
function assemble_proto!(nz, g, gV, pos, bpos, stride, b, vf, mesh, fm::LinearFaces, x, c,
                         ::Val{blocks}, ::Val{rank1}) where {blocks,rank1}
    fill!(nz, 0.0)
    fill!(g, 0.0)
    fill!(gV, 0.0)
    tris = mesh.tris
    EG = 0.0
    V = 0.0
    @inbounds for k in eachindex(tris)
        t = tris[k]
        d = dofs(t)
        y = gather(x, t)
        W, gW, HW = element_hess(b, y, mesh.g0inv[k], mesh.A0[k])
        Vk, gVk, HVk = volume_hess(b, vf, y)
        κ = fm.κ[k]
        EG += κ * W
        V += Vk
        He = rank1 ? κ * HW + 0.0 * (gW * gW') - c * HVk : κ * HW - c * HVk
        for a in 1:9
            g[d[a]] += κ * gW[a]
            gV[d[a]] += gVk[a]
        end
        if blocks
            o = 9 * (k - 1)
            for J in 1:3
                L = Int(stride[t[J]])
                for I in 1:3
                    _scatter_block!(nz, Int(bpos[o+3(J-1)+I]), L, He, I, J, false)
                end
            end
        else
            o = 81 * (k - 1)
            for j in 1:81
                nz[pos[o+j]] += He[j]
            end
        end
    end
    return EG, V
end

function scatter_variants(level)
    mesh, x, fm = setup(level)
    M = ntris(mesh)
    asm = Assembler(mesh; backend=AnalyticElements())
    nz = asm.S.nzval
    pos = asm.pos
    pos32 = Int32.(pos)
    bpos, stride = block_positions(mesh, asm.S, pos)
    He = SMatrix{9,9,Float64}(ntuple(i -> 1.0 + i / 7, 81))
    He = He + He'
    ref = copy(scatter_pos!(similar(nz), pos, M, He))
    @assert scatter_pos!(similar(nz), pos32, M, He) == ref
    @assert scatter_blocks!(similar(nz), bpos, stride, mesh.tris, He, false) == ref
    t64 = @belapsed scatter_pos!($nz, $pos, $M, $He)
    t32 = @belapsed scatter_pos!($nz, $pos32, $M, $He)
    tb = @belapsed scatter_blocks!($nz, $bpos, $stride, $(mesh.tris), $He, false)
    tbu = @belapsed scatter_blocks!($nz, $bpos, $stride, $(mesh.tris), $He, true)
    tf = @belapsed fill!($nz, 0.0)
    @printf("icosphere(%d) scatter variants, ms (ns/face): fill! alone %.2f (%.0f)\n", level, 1e3tf, 1e9tf / M)
    @printf("  pos::Vector{Int} (current, 81/face) %.2f (%.0f)   pos::Vector{Int32} %.2f (%.0f)\n",
            1e3t64, 1e9t64 / M, 1e3t32, 1e9t32 / M)
    @printf("  block positions (9/face, Int32) %.2f (%.0f)   upper triangle only %.2f (%.0f)\n",
            1e3tb, 1e9tb / M, 1e3tbu, 1e9tbu / M)
    # complete prototype kernels
    c = 3.7
    for b in BACKENDS
        a2 = Assembler(mesh; backend=b)
        assemble!(a2, mesh, fm, x, c)
        nzref = copy(a2.S.nzval)
        g, gV = similar(a2.g), similar(a2.gV)
        @printf("  prototype assemble, %-8s:", bname(b))
        for blocks in (false, true), rank1 in (true, false)
            args = (a2.S.nzval, g, gV, pos32, bpos, stride, b, SignedVolume(), mesh, fm, x, c,
                    Val(blocks), Val(rank1))
            assemble_proto!(args...)
            @assert maximum(abs, a2.S.nzval - nzref) <= 1e-12 * maximum(abs, nzref)
            tp = @belapsed assemble_proto!($args...)
            @printf("  %s%s %.2f (%.0f)", blocks ? "blocks" : "pos32", rank1 ? "+rank1" : "", 1e3tp, 1e9tp / M)
        end
        println()
    end
end

# Compile time (first call, fresh process, `Base.cumulative_compile_time_ns`): each element
# function alone, and the first `assemble!` (element functions + assembly kernel).
function compile_times()
    proj = dirname(Base.active_project())
    for (name, b) in (("AD", "ADElements()"), ("analytic", "AnalyticElements()"))
        for what in ("element_hess", "volume_hess", "element_grad", "assemble!")
            call = what == "element_hess" ? "element_hess($b, y, h, 0.4)" :
                   what == "volume_hess" ? "volume_hess($b, SignedVolume(), y)" :
                   what == "element_grad" ? "element_grad($b, y, h, 0.4)" :
                   "HydraFast.assemble!(asm, mesh, fm, mesh.X0, 1.0)"
            code = """
            using HydraFast, StaticArrays
            const y = SVector{9}(1.0, 0, 0, 0, 1.1, 0, 0, 0, 0.9)
            const h = SMatrix{2,2}(1.0, 0.5, 0.5, 1.0)
            X, tris = icosphere(1); const mesh = Mesh(X, tris)
            const asm = Assembler(mesh; backend=$b)
            const fm = LinearFaces(ones(ntris(mesh)))
            Base.cumulative_compile_timing(true)
            c0 = Base.cumulative_compile_time_ns()[1]
            $call
            println((Base.cumulative_compile_time_ns()[1] - c0) / 1e9)
            """
            out = read(`$(Base.julia_cmd()) --project=$proj --startup-file=no -e $code`, String)
            @printf("compile time, first call in a fresh process, %-8s %-13s %.2f s\n", name, what,
                    parse(Float64, strip(out)))
        end
    end
end

println("Julia ", VERSION, ", threads = ", Threads.nthreads(), ", ", Sys.cpu_info()[1].model)
if ARGS == ["compile"]
    compile_times()
else
    per_call(5)
    for level in LEVELS
        assembly(level)
        scatter_variants(level)
    end
    get(ENV, "SKIP_COMPILE", "") == "1" || compile_times()
end
