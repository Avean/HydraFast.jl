# Parameter scan of the paper model (`Options(model = :paper)`): which constants give a bounded
# run with a pattern? Results and classes: NOTES.md, "Paper model: search for stable constants".
#
# usage: julia --project examples/paper_scan.jl <grid> <worker> <nworkers> <outfile>
#   <grid>: scan1 | scan2 | confirm; runs i with (i − 1) % nworkers == worker − 1 go to this
#   process (start one process per worker); one line `key=value;…` per run is appended to
#   <outfile>.
using HydraFast, LinearAlgebra, Printf, Random
BLAS.set_num_threads(1)
const HF = HydraFast

const λ = 1.1          # start stretch of the reference sphere

# κ (`kp`), D, Emin and S_T = sT·σ0 (σ0: stress of the start stretch); mesh level and noise seed
const GRIDS = Dict(
    "scan1" => (T=30.0, cases=vec([(kp=kp, D=D, Emin=Emin, sT=sT, level=3, seed=1)
                                   for kp in (0.5, 1.0, 2.0), D in (2.96e-6, 1e-3, 1e-2, 0.1),
                                       Emin in (0.0, 0.05), sT in (1.2, 1.5, Inf)])),
    "scan2" => (T=60.0, cases=vec([(kp=kp, D=D, Emin=Emin, sT=sT, level=3, seed=1)
                                   for kp in (1.5, 2.0, 3.0), D in (3e-4, 1e-3, 3e-3),
                                       Emin in (0.02, 0.05, 0.1), sT in (1.3, 1.5, 2.0)])),
    "confirm" => (T=100.0, cases=vec([merge(c, (level=l, seed=s))
                                      for c in [(kp=2.0, D=3e-3, Emin=0.02, sT=2.0),
                                                (kp=3.0, D=3e-3, Emin=0.02, sT=2.0),
                                                (kp=1.5, D=3e-4, Emin=0.05, sT=2.0),
                                                (kp=2.0, D=1e-3, Emin=0.05, sT=2.0)],
                                          (l, s) in ((3, 2), (4, 1))])),
    # diffusion length √(D/α) resolved by the mesh (edge ≈ 0.15 at level 3, 0.075 at level 4)
    "resolved" => (T=60.0, cases=vec([(kp=kp, D=D, Emin=Emin, sT=2.0, level=l, seed=1)
                                      for kp in (4.0, 8.0, 16.0), D in (0.01, 0.03),
                                          Emin in (0.02, 0.05), l in (3, 4)])),
    # constant stretch (no osmosis, no rupture), resolved diffusion: does the head settle?
    # κ chosen so that β·φs = β·κ·tr ε²(λ)/α ≈ 0.5, 1, 2, 4 at both stretches
    "fixed" => (T=60.0, cases=vec([(kp=kp, D=0.03, Emin=Emin, sT=Inf, lam=lam, fixed=true,
                                    level=l, seed=1)
                                   for (lam, kp) in ((1.1, 4.5), (1.1, 9.0), (1.1, 18.0),
                                                     (1.1, 36.0), (1.2, 1.0), (1.2, 2.0),
                                                     (1.2, 4.0), (1.2, 8.0)),
                                       Emin in (0.0, 0.02), l in (3, 4)])),
    "fixed_fine" => (T=60.0, cases=[(kp=9.0, D=0.03, Emin=0.02, sT=Inf, lam=1.1, fixed=true,
                                     level=5, seed=1),
                                    (kp=2.0, D=0.03, Emin=0.02, sT=Inf, lam=1.2, fixed=true,
                                     level=5, seed=1)]),
    # finest mesh (10 242 nodes) for the settings that differ between levels 3 and 4
    "fine" => (T=60.0, cases=[(kp=2.0, D=3e-3, Emin=0.02, sT=2.0, level=5, seed=1),
                              (kp=4.0, D=0.01, Emin=0.02, sT=2.0, level=5, seed=1),
                              (kp=16.0, D=0.01, Emin=0.02, sT=2.0, level=5, seed=1)]))

# polarity of φ − min φ (0 uniform, 1 concentrated at one point)
function polar(m, φ)
    lo = minimum(φ)
    s = 0.0
    c = zeros(3)
    for i in 1:nnodes(m)
        w = φ[i] - lo
        s += w
        c .+= w .* normalize(m.X0[3i-2:3i])
    end
    return s == 0 ? 0.0 : norm(c) / s
end
radii(st) = [norm(st.x[3i-2:3i]) for i in 1:nnodes(st.mesh)]
contrast(φ) = (maximum(φ) - minimum(φ)) / (sum(φ) / length(φ))

function run_case(g; T)
    X, tris = icosphere(g.level)
    m = HF.Mesh(X, tris)
    lam = get(g, :lam, λ)
    fixed = get(g, :fixed, false)          # constant volume lam³·V(ref): no osmosis, no rupture
    p0 = Params(kp=g.kp, D=g.D, Emin=g.Emin)
    σ0 = stiffness(p0, paper_uniform_phi(p0, lam)) * (lam^2 - 1) / 2
    p = Params(kp=g.kp, D=g.D, Emin=g.Emin, ST=g.sT * σ0)
    o = Options(model=:paper, volume_model=fixed ? :schedule : :auto, newton=:chord,
                adaptive=true, rtol=1e-3, atol=1e-4, dtmax=0.1)
    φs = paper_uniform_phi(p, lam)
    φ0 = φs .* (1 .+ 0.02 .* (rand(MersenneTwister(g.seed), nnodes(m)) .- 0.5))
    st = SimState(m, lam .* X, φ0; opts=o, params=p,
                  V0=lam^3 * HF.total_volume(SignedVolume(), m, m.X0))
    solve_equilibrium!(st, LinearFaces(paper_coefficients!(st.κ, st, st.ψ)), st.V0)
    V0 = st.V0
    sched = VolumeSchedule(st.V0)
    h = 0.01
    status = "ok"
    rmaxrel = 1.0
    series = String[]
    dout = T / 6
    nextout = dout
    rtimes = Float64[]
    nr = 0
    φmid = NaN
    φ5, x5 = Float64[], Float64[]            # state at T − 5 (has it settled?)
    wall = @elapsed try
        while st.t < T - 1e-12
            _, h = adaptive_step!(st, h, sched; tstop=T)
            st.paper.ruptures > nr && (nr = st.paper.ruptures; push!(rtimes, st.t))
            isnan(φmid) && st.t >= T / 2 && (φmid = maximum(st.ψ))
            isempty(φ5) && st.t >= T - 5 && (φ5 = copy(st.ψ); x5 = copy(st.x))
            r = radii(st)
            rmaxrel = max(rmaxrel, maximum(r) / (sum(r) / length(r)))
            if st.t >= nextout - 1e-9
                push!(series, @sprintf("%.0f:%.2f/%.2f/%.2f", st.t, polar(m, st.ψ), contrast(st.ψ),
                                       maximum(r) / (sum(r) / length(r))))
                nextout += dout
            end
            maximum(r) > 20 && (status = "runaway"; break)
        end
    catch e
        status = e isa NewtonConvergenceError ? "newton_fail" : "error:" * first(sprint(showerror, e), 60)
    end
    r = radii(st)
    φ = st.ψ
    return merge(g, (ST=p.ST, status=status, t_end=st.t, wall=wall, steps=st.step,
            P=polar(m, φ), contrast=contrast(φ), φmin=minimum(φ), φmax=maximum(φ), φs=φs,
            rmax_mean=maximum(r) / (sum(r) / length(r)), rmaxrel=rmaxrel, Vrel=st.V0 / V0,
            ruptures=st.paper.ruptures, rupt_last=count(>(st.t - T / 6), rtimes),
            φmax_mid=φmid,
            # change over the last 5 time units: relative in φ, absolute in x (NaN: failed early)
            settle_φ=isempty(φ5) ? NaN : maximum(abs.(φ .- φ5)) / maximum(abs.(φ)),
            settle_x=isempty(x5) ? NaN : maximum(abs.(st.x .- x5)),
            rupt_times=join((@sprintf("%.1f", t) for t in rtimes[max(1, end - 11):end]), ","),
            series=join(series, " ")))
end

function main(grid, w, nw, out)
    G = GRIDS[grid]
    run_case((kp=1.0, D=1e-3, Emin=0.0, sT=Inf, level=2, seed=1); T=0.2)   # compile (not recorded)
    for (i, g) in enumerate(G.cases)
        (i - 1) % nw == w - 1 || continue
        r = run_case(g; T=G.T)
        open(out, "a") do io
            println(io, join(("$k=$(v isa AbstractFloat ? @sprintf("%.4g", v) : v)" for (k, v) in pairs(r)), ";"))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4])
end
