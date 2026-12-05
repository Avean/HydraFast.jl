# Unattended self-check of the GLMakie viewer (M4). Opens windows for about two minutes in total
# and closes them; needs no input.
#
#   julia --project=examples -t 7,1 examples/gui_selfcheck.jl [level=5] [seconds=10] [newton=chord]
#
# 1. live viewer on icosphere(level) (level 5 = 10 242 nodes), monopole IC;
#    camera spins at 45°/s; frame intervals are logged
#      A: solver paused,  B: solver running (the acceptance case)
# 2. keyboard path (→ tap = 5°, → held 1 s, Space pause, S single step)
# 3. PNG screenshot, 3 s live MP4 recording, save the live run (JLD2)
# 4. setup panel: focus handling, live model constants and target volume, ψ builder, new run
#    on another mesh, invalid formula, Reset, continuing the saved run, formula preset, axes,
#    sawtooth and spherical shape toggles
# 5. replay of the saved run (playback + spin), MP4 export of the replay
# Results: printed and written to out/gui_selfcheck/summary.txt (out/ is git-ignored).
# Environment: HYDRA_BOOST=0 / HYDRA_HIRES=0 disable the render-thread priority boost / the 1 ms
# timer period (Windows), for comparison.
using HydraFast, GLMakie, Printf, LinearAlgebra
using GLMakie: Makie

const HFX = Base.get_extension(HydraFast, :HydraFastGLMakieExt)
HFX === nothing && error("HydraFastGLMakieExt did not load")
const OUT = normpath(joinpath(@__DIR__, "..", "out", "gui_selfcheck"))
const NEWTON = Symbol(get(ARGS, 3, "chord"))     # equilibrium solver: :chord or :full

# --- measurement helpers -----------------------------------------------------------------------

# CPU seconds (user + system) of this process, via libuv (Julia's libuv fills 64-bit
# sec/usec fields, also on Windows)
function process_cpu_seconds()
    ru = zeros(UInt8, 512)
    ccall(:uv_getrusage, Cint, (Ptr{UInt8},), ru) == 0 || return NaN
    tv = reinterpret(Int64, ru[1:32])
    return tv[1] + 1e-6 * tv[2] + tv[3] + 1e-6 * tv[4]
end

# (busy, total) CPU milliseconds summed over all cores, system-wide
function system_cpu_ms()
    busy = 0.0
    total = 0.0
    for c in Sys.cpu_info()
        b = c.cpu_times!user + c.cpu_times!nice + c.cpu_times!sys + c.cpu_times!irq
        busy += b
        total += b + c.cpu_times!idle
    end
    return busy, total
end

gcinfo() = Base.gc_num()

struct Window
    wall::Float64
    proc_cores::Float64      # average cores used by this process
    sys_load::Float64        # system-wide busy fraction (all processes)
    alloc_mb::Float64        # allocated by this process (all threads)
    gc_pauses::Int
    gc_ms::Float64
    gc_safepoint_ms::Float64     # total time GCs waited for all threads to reach a safepoint
    gc_max_safepoint_ms::Float64
end

function measure(f::Function, seconds)
    gc0 = gcinfo()
    a0 = Base.gc_bytes()
    c0 = process_cpu_seconds()
    b0, t0s = system_cpu_ms()
    t0 = time()
    f(seconds)
    wall = time() - t0
    b1, t1s = system_cpu_ms()
    c1 = process_cpu_seconds()
    a1 = Base.gc_bytes()
    gc1 = gcinfo()
    sp = hasfield(typeof(gc1), :total_time_to_safepoint) ?
         (gc1.total_time_to_safepoint - gc0.total_time_to_safepoint) * 1e-6 : NaN
    maxsp = hasfield(typeof(gc1), :max_time_to_safepoint) ? gc1.max_time_to_safepoint * 1e-6 : NaN
    return Window(wall, (c1 - c0) / wall, (b1 - b0) / max(t1s - t0s, 1e-9), (a1 - a0) / 2^20,
                  gc1.pause - gc0.pause, (gc1.total_time - gc0.total_time) * 1e-6, sp, maxsp)
end

fmt(s) = s.n == 0 ? "no frames" :
    @sprintf("%d frames  mean %.2f ms (%.1f FPS)  p50 %.2f  p95 %.2f  p99 %.2f  max %.2f ms  >25 ms: %d  >33 ms: %d",
             s.n, s.mean, 1e3 / s.mean, s.p50, s.p95, s.p99, s.max, s.over25, s.over33)
fmtw(w) = @sprintf("process %.2f cores, system load %.0f%%, allocated %.0f MB/s, GC %d pauses / %.1f ms + %.1f ms waiting for safepoints (longest wait so far %.1f ms)",
                   w.proc_cores, 100w.sys_load, w.alloc_mb / w.wall, w.gc_pauses, w.gc_ms,
                   w.gc_safepoint_ms, w.gc_max_safepoint_ms)

azimuth(v) = (d = v.cam.eyeposition[] - v.cam.lookat[]; rad2deg(atan(d[2], d[1])))
angdiff(a, b) = mod(a - b + 180, 360) - 180

function key!(v, k, action)
    events(v.fig).keyboardbutton[] = Makie.KeyEvent(k, action)
    return nothing
end

function waitfor(cond, timeout)
    t0 = time()
    while !cond()
        time() - t0 > timeout && return false
        sleep(0.02)
    end
    return true
end

# --- run ----------------------------------------------------------------------------------------

function main(level::Int, seconds::Float64)
    mkpath(OUT)
    log = IOBuffer()
    say(args...) = (s = string(args...); println(s); println(log, s))
    checks = Pair{String,Bool}[]
    check(name, ok) = (push!(checks, name => ok); say(ok ? "  [ok]   " : "  [FAIL] ", name))

    say("HydraFast GUI self-check  ", Libc.strftime("%Y-%m-%d %H:%M:%S", time()))
    say("Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " logical CPUs")
    say("threads: ", Threads.nthreads(:default), " default + ", Threads.nthreads(:interactive),
        " interactive; main thread tid ", Threads.threadid(), " in pool :", Threads.threadpool(),
        "; BLAS threads ", BLAS.get_num_threads())
    say("GLMakie ", pkgversion(GLMakie), ", Makie ", pkgversion(GLMakie.Makie))

    X, tris = icosphere(level)
    mesh = HydraFast.Mesh(X, tris)
    ψ0 = initial_psi(:monopole, X, tris)
    BLAS.set_num_threads(1)
    st = SimState(mesh, X, ψ0; opts=Options(threads=0, newton=NEWTON))   # see live_viewer.jl
    say("solver: newton = :", NEWTON, ", BLAS threads ", BLAS.get_num_threads())
    say("mesh: icosphere($level), ", mesh.N, " nodes, ", length(mesh.tris), " faces")

    # solver task thread usage (written only by the solver task)
    tids = zeros(Int, Threads.maxthreadid())
    cb = (s, stats) -> (tids[Threads.threadid()] += 1; true)
    r = start_live(st, 0.02; paused=true, record_every=5, callback=cb)

    boost = get(ENV, "HYDRA_BOOST", "1") != "0"
    hires = get(ENV, "HYDRA_HIRES", "1") != "0"
    say("render-thread priority boost: ", boost, ", 1 ms timer period: ", hires)
    t0 = time()
    v = viewer(r; outdir=OUT, size=(1400, 900), title="HydraFast self-check", boost_priority=boost,
               hires_timer=hires)
    say(@sprintf("viewer open after %.1f s", time() - t0))
    spin = (sec) -> sleep(sec)

    # warm-up (compiles the per-frame paths)
    HFX.set_autorotate!(v, 45)
    sleep(3.0)

    say("\nA: camera spinning, solver paused")
    HFX.reset_frame_stats!(v)
    wA = measure(spin, min(seconds, 5.0))
    sA = HFX.frame_stats(v)
    say("   ", fmt(sA))
    say("   ", fmtw(wA))

    say("\nB: camera spinning, solver running")
    send_command!(r, :resume)
    ok = waitfor(() -> r.steps >= 3, 300)
    check("solver started (3 steps within 300 s)", ok)
    n0 = r.steps
    s0 = latest_snapshot(r)
    HFX.reset_frame_stats!(v)
    wB = measure(spin, seconds)
    sB = HFX.frame_stats(v)
    nB = r.steps - n0
    s1 = latest_snapshot(r)
    say("   ", fmt(sB))
    say("   ", fmtw(wB))
    say(@sprintf("   solver: %d steps in %.1f s (%.2f steps/s), last step %.1f ms, %d Newton its",
                 nB, wB.wall, nB / wB.wall, 1e3 * s1.stats.wall, s1.stats.newton_its))
    check("solver made progress while rendering", nB > 0)
    check("display follows the solver (latest snapshot shown)",
          waitfor(() -> v.current === latest_snapshot(r), 5))

    say("\nkeyboard")
    HFX.set_autorotate!(v, 0)
    sleep(0.3)
    a0 = azimuth(v)
    key!(v, Keyboard.right, Keyboard.press); key!(v, Keyboard.right, Keyboard.release)
    sleep(0.6)
    a1 = azimuth(v)
    say(@sprintf("   → tap: azimuth change %.2f°", angdiff(a1, a0)))
    check("→ tap rotates by -5°", abs(angdiff(a1, a0) + 5) < 0.2)
    key!(v, Keyboard.right, Keyboard.press)
    sleep(1.0)
    key!(v, Keyboard.right, Keyboard.release)
    sleep(0.6)
    a2 = azimuth(v)
    say(@sprintf("   → held 1 s: azimuth change %.1f° (expected ≈ -(5 + 90·0.75) = -72.5°)", angdiff(a2, a1)))
    check("→ held rotates smoothly (-55° … -90°)", -90 < angdiff(a2, a1) < -55)
    key!(v, Keyboard.r, Keyboard.press); key!(v, Keyboard.r, Keyboard.release)
    sleep(0.2)
    check("R resets the view", norm(v.cam.eyeposition[] - v.home[1]) < 1e-6)
    key!(v, Keyboard.space, Keyboard.press); key!(v, Keyboard.space, Keyboard.release)
    check("Space pauses the solver", waitfor(() -> r.paused && HydraFast.live_status(r) === :paused, 60))
    n1 = r.steps
    key!(v, Keyboard.s, Keyboard.press); key!(v, Keyboard.s, Keyboard.release)
    check("S does one step", waitfor(() -> r.steps == n1 + 1, 60) && (sleep(0.5); r.steps == n1 + 1))
    check("the stepped state is displayed", waitfor(() -> v.current !== nothing && v.current.step == latest_snapshot(r).step, 5))
    key!(v, Keyboard.space, Keyboard.press); key!(v, Keyboard.space, Keyboard.release)
    check("Space resumes", waitfor(() -> !r.paused, 5))

    say("\noutputs")
    HFX.set_autorotate!(v, 45)
    png = HFX.screenshot(v, joinpath(OUT, "live.png"))
    check("PNG screenshot $(png) ($(filesize(png)) bytes)", filesize(png) > 10_000)
    mp4 = HFX.record_start!(v, joinpath(OUT, "live.mp4"); fps=30)
    HFX.reset_frame_stats!(v)
    wR = measure(spin, 3.0)
    sR = HFX.frame_stats(v)
    rec = v.recorder
    nrec, ndrop = rec.frames, rec.dropped
    HFX.record_stop!(v)
    say("   recording: ", fmt(sR))
    check("live MP4 $(mp4) ($(nrec) frames, $(ndrop) dropped, $(filesize(mp4)) bytes)",
          filesize(mp4) > 10_000 && nrec > 30)

    send_command!(r, :pause)
    waitfor(() -> HydraFast.live_status(r) === :paused, 60)
    run = HydraFast.live_run(r)
    runfile = save_run(joinpath(OUT, "live_run.jld2"), run)
    check("saved live run $(runfile) ($(length(run.snapshots)) snapshots)", length(run.snapshots) >= 2)

    say("\nsetup panel, new runs, live controls")
    ui = v.sui
    check("setup panel and volume controls present", ui !== nothing && v.vui !== nothing)
    Makie.focus!(ui.formula)                    # typing in a field must not reach the viewer keys
    key!(v, Keyboard.space, Keyboard.press); key!(v, Keyboard.space, Keyboard.release)
    sleep(0.5)
    check("keys are ignored while a text field has the focus", r.paused)
    Makie.defocus!(ui.formula)
    Makie.unsafe_set!(ui.consts[4], "10")       # σ0
    ui.apply.clicks[] += 1
    set_close_to!(v.vui.V0, findfirst(==(2.0), HFX.VOL_FACTORS))
    send_command!(r, :step)
    check("model constants and target volume reach the running solver",
          waitfor(() -> r.params.σ0 == 10.0 && latest_snapshot(r).V0 ≈ 2.0 * v.vui.vref, 60))
    ui.b_kind.i_selected[] = findfirst(o -> o[2] === :bump, HFX.PERTURBATION_MENU)
    ui.b_use.clicks[] += 1
    check("ψ builder fills the formula field", startswith(HFX._text(ui.formula), "clamp(0.5 + 0.1*exp("))
    ok = waitfor(() -> !HFX.restart_pending(v), 120)
    check("the new initial condition is shown, paused (Play runs it)",
          ok && v.runner !== r && v.runner.paused && v.runner.steps == 0 &&
          startswith(v.setup.psi, "clamp(") && v.snap0.ψ == v.runner.state.ψ)
    ui.mesh_menu.i_selected[] = 2               # icosphere 2
    ui.integrator.i_selected[] = 3              # trbdf2
    ui.adaptive.active[] = true
    ui.start.clicks[] += 1
    ok = waitfor(() -> !HFX.restart_pending(v), 120)
    check("new run from the panel (icosphere 2, adaptive TR-BDF2, builder ψ, σ0 = 10)",
          ok && v.mesh.N == 162 && v.runner !== r && v.runner.state.opts.adaptive &&
          v.runner.params.σ0 == 10.0 && startswith(v.setup.psi, "clamp("))
    check("previous runner stopped", HydraFast.live_status(r) === :stopped)
    r2 = v.runner
    check("new run steps and is displayed",
          waitfor(() -> r2.steps >= 5 && v.current === latest_snapshot(r2), 60))
    check("adaptive Δt in use", waitfor(() -> latest_snapshot(r2).stats.dt != r2.Δt, 30))
    Makie.unsafe_set!(ui.formula, "foo(θ)")     # typed + Enter: the preview fails
    waitfor(() -> !HFX.restart_pending(v), 60)
    check("invalid formula reported, current run kept",
          v.runner === r2 && occursin("unknown function", v.message) && isrunning(r2))
    v.resetbutton.clicks[] += 1
    check("Reset (next to Pause) starts the run again from t = 0, still running",
          waitfor(() -> !HFX.restart_pending(v), 60) && v.runner !== r2 && v.snap0.t == 0.0 &&
          waitfor(() -> v.runner.steps > 0, 60))
    HFX.reset_frame_stats!(v)
    HFX.restart!(v, SimSetup(mesh=runfile, psi="file", opts=Options(threads=0, newton=NEWTON)))
    ok = waitfor(() -> !HFX.restart_pending(v), 300)
    sleep(1.0)
    sS = HFX.frame_stats(v)
    lastsnap = run.snapshots[end]
    check("continued the saved run ($(mesh.N) nodes from t = $(lastsnap.t))",
          ok && v.mesh.N == mesh.N && v.snap0.t == lastsnap.t && v.snap0.ψ == lastsnap.ψ)
    say("   switching to $(mesh.N) nodes: ", fmt(sS))
    check("the switch does not freeze the window (longest frame < 1 s)", sS.n > 0 && sS.max < 1000)
    Makie.unsafe_set!(ui.preset_name, "selfcheck band")
    Makie.unsafe_set!(ui.formula, "abs(z) < 0.2")
    ui.save.clicks[] += 1
    check("formula saved and offered in the ψ menu",
          any(o -> o[1] == "selfcheck band (saved)", ui.psi_menu.options[]))
    check("the typed formula is shown as a paused start state",
          waitfor(() -> !HFX.restart_pending(v), 300) && v.runner.paused && v.setup.psi == "abs(z) < 0.2")
    v.playbutton.clicks[] += 1                  # Play
    check("Play runs it", waitfor(() -> v.runner.steps > 0, 60))
    check("3D axes drawn (box: walls, grid, edges, labels)",
          length(v.axplots) == 4 && v.axbox !== nothing && v.axbox.L > 0)
    v.vui.osc.active[] = true
    check("oscillating V0 switched on", waitfor(() -> v.runner.schedule.V0grad > 0, 10))
    sch = v.runner.schedule
    Makie.unsafe_set!(v.vui.amp, "7.5")         # typed amplitude + Enter
    check("typed sawtooth amplitude 7.5 reaches the solver (same rest V0)",
          waitfor(() -> (s2 = v.runner.schedule; s2.V0thresh ≈ s2.V0rest + 7.5 && s2.V0rest == sch.V0rest), 10))
    Makie.unsafe_set!(v.vui.amp, "-1")
    sleep(0.3)
    check("a non-positive amplitude is refused",
          v.runner.schedule.V0thresh ≈ v.runner.schedule.V0rest + 7.5 && HFX._text(v.vui.amp) == "7.5")
    v.vui.sphere.active[] = true
    onsphere(s) = (rr = [norm(s.x[3i-2:3i]) for i in 1:length(s.x)÷3];
                   maximum(rr) - minimum(rr) < 1e-12 * maximum(rr))
    s0 = latest_snapshot(v.runner)
    check("spherical shape switched on (all nodes on one sphere)",
          waitfor(() -> (s = latest_snapshot(v.runner); s.step > s0.step + 1 && onsphere(s)), 120))
    sleep(1.0)
    png2 = HFX.screenshot(v, joinpath(OUT, "live_panels.png"))
    say("   screenshot with the panels: ", png2)
    stop_live!(r)
    close(v)
    check("live window closed, runner stopped", !isopen(v) && HydraFast.live_status(r) === :stopped)
    used = [(t, Threads.threadpool(t), n) for (t, n) in enumerate(tids) if n > 0]
    say("   solver task ran on threads (tid, pool, steps): ", used)
    check("solver never ran on the main thread", tids[1] == 0)

    say("\nreplay")
    v2 = replay(runfile; outdir=OUT, size=(1400, 900), title="HydraFast self-check (replay)",
                boost_priority=boost, hires_timer=hires)
    n = length(v2.run.snapshots)
    HFX.show_index!(v2, 1)
    check("time slider shows snapshot 1", v2.current === v2.run.snapshots[1])
    HFX.show_index!(v2, n)
    check("time slider shows the last snapshot", v2.current === v2.run.snapshots[end])
    HFX.set_autorotate!(v2, 45)
    v2.playbutton.clicks[] += 1               # play
    sleep(1.0)
    HFX.reset_frame_stats!(v2)
    wP = measure(spin, 3.0)
    sP = HFX.frame_stats(v2)
    v2.playbutton.clicks[] += 1               # stop
    say("   playback: ", fmt(sP))
    HFX.set_autorotate!(v2, 0)
    stride = max(1, cld(n, 60))
    mp4r = HFX.export_mp4(v2, joinpath(OUT, "replay.mp4"); fps=30, indices=1:stride:n)
    check("replay MP4 $(mp4r) ($(length(1:stride:n)) frames, $(filesize(mp4r)) bytes)",
          filesize(mp4r) > 10_000)
    close(v2)
    check("replay window closed", !isopen(v2))

    say("\nsummary (frame interval = time between consecutive rendered frames, target 16.7 ms)")
    say("   A paused   : ", fmt(sA))
    say("   B running  : ", fmt(sB))
    say("   recording  : ", fmt(sR))
    say("   replay     : ", fmt(sP))
    nfail = count(!last, checks)
    say(nfail == 0 ? "all $(length(checks)) checks passed" : "$(nfail) of $(length(checks)) checks FAILED")
    write(joinpath(OUT, "summary.txt"), String(take!(log)))
    println("summary written to ", joinpath(OUT, "summary.txt"))
    return nfail
end

level = parse(Int, get(ARGS, 1, "5"))
seconds = parse(Float64, get(ARGS, 2, "10"))
nfail = main(level, seconds)
exit(nfail == 0 ? 0 : 1)
