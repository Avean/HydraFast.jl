# GLMakie viewer for HydraFast (M4). Loaded automatically with `using GLMakie`.
#
# Threading model
# - Everything in this file runs on the main thread (GLMakie/OpenGL requirement): figure
#   construction, the per-frame tick handler, keyboard/mouse callbacks, screenshots, recording.
# - The simulation runs in a `LiveRunner` task on the default thread pool (`src/live.jl`). The GUI
#   only reads immutable `Snapshot`s from the runner's atomic latest-snapshot slot and sends
#   commands through its non-blocking command channel; it never touches solver buffers.
# - The frame timer is GLMakie's render loop (`framerate = 60`, `render_on_demand = true`): every
#   loop iteration emits a `tick` event; the tick handler polls the latest snapshot, updates the
#   Observables in place (positions / colours of the exploded P0 mesh), applies keyboard camera
#   motion and refreshes the overlay text.
# - Start Julia as `julia -t 7,1` (8 cores): the main thread is then the only `:interactive`
#   thread, the solver task and its threaded assembly use the 7 `:default` threads.
module HydraFastGLMakieExt

using HydraFast
using HydraFast: LiveRunner, Snapshot, Run, Mesh, SimState, VolumeSchedule, StepStats,
                 latest_snapshot, send_command!, start_live, stop_live!, live_status, live_error,
                 live_history, live_run, isrunning, save_run, load_run
using GLMakie
using GLMakie: Makie
using Printf
using LinearAlgebra: norm

const GB = Makie.GeometryBasics
const RGB8 = Makie.RGB{Makie.N0f8}

const COLORMAPS = [:viridis, :plasma, :inferno, :magma, :cividis, :turbo, :jet, :RdBu, :balance,
                   :grays]
const RTF_VALUES = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, Inf]
const PLAY_VALUES = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0]

# keyboard camera control
const KEY_STEP_ANGLE = deg2rad(5.0)   # rotation per key press
const KEY_RATE_ANGLE = deg2rad(90.0)  # rotation speed while a key is held (after KEY_HOLD_DELAY)
const KEY_STEP_ZOOM = 0.1             # log zoom per press
const KEY_RATE_ZOOM = 1.0             # log zoom per second while held
const KEY_HOLD_DELAY = 0.25           # seconds before smooth repeat starts
const KEY_SMOOTH_TAU = 0.05           # time constant of the smoothed camera motion (s)
const ROT_KEYS = Dict(Keyboard.left => (0, 1), Keyboard.right => (0, -1),
                      Keyboard.up => (1, 0), Keyboard.down => (-1, 0))
const ZOOM_KEYS = Dict(Keyboard.equal => -1, Keyboard.kp_add => -1,
                       Keyboard.minus => 1, Keyboard.kp_subtract => 1)

# Camera3D with all keyboard bindings disabled (we implement our own keys); mouse: left-drag
# rotates, right-drag pans, wheel zooms.
const CAMERA_KW = (up_key=false, down_key=false, left_key=false, right_key=false,
                   forward_key=false, backward_key=false, zoom_in_key=false, zoom_out_key=false,
                   increase_fov_key=false, decrease_fov_key=false, pan_left_key=false,
                   pan_right_key=false, tilt_up_key=false, tilt_down_key=false,
                   roll_clockwise_key=false, roll_counterclockwise_key=false,
                   fix_x_key=false, fix_y_key=false, fix_z_key=false,
                   center=false, zoom_shift_lookat=false, fixed_axis=true)

const FRAME_RING = 120

# ---------------------------------------------------------------------------------------------
# MP4 recorder: frames are read from the GL colour texture on the main thread into a pool of
# preallocated buffers and written to an ffmpeg pipe by a writer task, so a slow encoder drops
# frames instead of stalling the GUI.
mutable struct Recorder
    path::String
    process::Base.Process
    w::Int
    h::Int
    fps::Int
    frames::Int
    dropped::Int
    last_ns::UInt64
    free::Channel{Matrix{RGB8}}
    queue::Channel{Matrix{RGB8}}
    writer::Task
end

function _ffmpeg_cmd(path, w, h, fps)
    ff = Makie.FFMPEG_jll.ffmpeg()
    vf = "vflip,pad=ceil(iw/2)*2:ceil(ih/2)*2"   # GL rows are bottom-up; yuv420p needs even sizes
    return `$ff -y -loglevel error -f rawvideo -pixel_format rgb24 -s:v $(w)x$(h) -framerate $fps
            -i pipe:0 -vf $vf -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p
            -threads 2 -an $path`
end

function Recorder(path::AbstractString, w::Integer, h::Integer; fps::Integer=30, nbuf::Integer=4)
    mkpath(dirname(abspath(path)))
    proc = open(pipeline(_ffmpeg_cmd(path, w, h, fps); stdout=devnull, stderr=stderr), "w")
    free = Channel{Matrix{RGB8}}(nbuf)
    queue = Channel{Matrix{RGB8}}(nbuf)
    for _ in 1:nbuf
        put!(free, Matrix{RGB8}(undef, w, h))
    end
    writer = Threads.@spawn begin
        for buf in queue
            write(proc.in, buf)
            put!(free, buf)
        end
        close(proc.in)
        wait(proc)
    end
    return Recorder(String(path), proc, w, h, fps, 0, 0, UInt64(0), free, queue, writer)
end

# Queue one frame (GLNative layout, w×h). Returns false if it was dropped.
function _push_frame!(rec::Recorder, fill!::F) where {F}
    if !isready(rec.free)
        rec.dropped += 1
        return false
    end
    buf = take!(rec.free)
    fill!(buf)
    put!(rec.queue, buf)
    rec.frames += 1
    return true
end

function _finish!(rec::Recorder)
    close(rec.queue)
    wait(rec.writer)
    return rec.path
end

# ---------------------------------------------------------------------------------------------

"""
    HydraViewer

Handle returned by `viewer`/`replay`. Fields of interest: `fig`, `screen`, `scene` (the 3D scene),
`runner` (live mode) or `run` (replay mode), `current` (displayed snapshot). Functions of the
extension (get the module with `Base.get_extension(HydraFast, :HydraFastGLMakieExt)`):
`screenshot`, `record_start!`, `record_stop!`, `export_mp4`, `set_autorotate!`, `show_index!`,
`frame_stats`, `reset_frame_stats!`, `close`, `wait`, `isopen`.
"""
mutable struct HydraViewer
    fig::Figure
    screen::Any
    lscene::LScene
    scene::Scene
    cam::Makie.Camera3D
    mesh::Mesh
    edges::Vector{NTuple{2,Int}}
    pos::Observable{Vector{Point3f}}
    col::Observable{Vector{Float32}}
    edgepos::Observable{Vector{Point3f}}
    show_edges::Observable{Bool}
    colormap::Observable{Symbol}
    colorrange::Observable{Tuple{Float32,Float32}}
    autorange::Observable{Bool}
    fixedrange::Tuple{Float32,Float32}
    overlay::Observable{String}
    mode::Symbol                         # :live or :replay
    runner::Union{Nothing,LiveRunner}
    owns_runner::Bool
    run::Union{Nothing,Run}
    current::Union{Nothing,Snapshot}
    nsnap::Int                           # snapshots available to the time slider
    follow::Bool                         # live: show the latest snapshot (else the slider's)
    slider::Union{Nothing,Slider}
    slider_label::Observable{String}
    updating_slider::Bool
    playing::Bool                        # replay: auto-advance
    play_rate::Float64
    play_pos::Float64
    playbutton::Union{Nothing,Button}
    # frame statistics (main thread only)
    last_tick_ns::UInt64
    ring::Vector{Float64}
    ringpos::Int
    nframes::Int
    frame_log::Vector{Float64}
    logging::Bool
    last_overlay_ns::UInt64
    rate_steps::Int
    rate_ns::UInt64
    steps_per_s::Float64
    update_ms::Float64
    # camera motion
    keys_down::Dict{Keyboard.Button,Float64}
    pending::Vector{Float64}             # elevation, azimuth, log zoom
    autorotate::Float64                  # rad/s
    home::NTuple{3,Vec3d}
    # output
    outdir::String
    recorder::Union{Nothing,Recorder}
    message::String
    message_ns::UInt64
    closed::Bool
    boosted::Bool                        # raised the main thread's priority (Windows)
    hires::Bool                          # requested a 1 ms timer period (Windows)
end

Base.show(io::IO, v::HydraViewer) =
    print(io, "HydraViewer(:", v.mode, v.closed ? ", closed" : "", ")")

Base.isopen(v::HydraViewer) = !v.closed && isopen(v.screen)

# ---------------------------------------------------------------------------------------------
# public entry points

"""
    viewer(state::SimState, Δt; schedule=VolumeSchedule(state.V0), paused=false, record_every=10,
           steps_per_publish=1, rtf=Inf, max_steps, t_end, callback, kwargs...) -> HydraViewer
    viewer(runner::LiveRunner; kwargs...) -> HydraViewer
    viewer(run::Run; kwargs...)  = replay(run; kwargs...)

Open the live viewer. The first form starts a [`LiveRunner`](@ref) (owned by the viewer: it is
stopped when the window closes); the solver runs on the default thread pool while the window
renders on the main thread. Viewer keywords:
`colormap=:viridis`, `colorrange=(0, 1)` (fixed range; toggle "auto range" in the GUI),
`autorange=false`, `edges=false`, `size=(1400, 900)`, `framerate=60`, `vsync=false`,
`outdir="out"` (screenshots, videos, saved runs), `title`, `focus=true`,
`boost_priority=true` (Windows: raise the main/render thread to above-normal priority while a
viewer is open, so busy solver/BLAS threads cannot delay frames), `hires_timer=true` (Windows:
1 ms timer period while a viewer is open, for an even frame pace).

Controls: mouse drag rotates, right-drag pans, wheel zooms; ←/→ azimuth, ↑/↓ elevation
(5° per press, smooth while held), +/− zoom, `R` reset view, `Space` pause/resume, `S` single
step (when paused), `E` mesh edges, `P` screenshot.
"""
function HydraFast.viewer(st::SimState, Δt::Real; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                          paused::Bool=false, record_every::Integer=10,
                          steps_per_publish::Integer=1, rtf::Real=Inf,
                          max_steps::Integer=typemax(Int), t_end::Real=Inf, callback=nothing,
                          kwargs...)
    # start paused so the first frame shows the initial state; resume once the window is up
    r = start_live(st, Δt; schedule=schedule, paused=true, record_every=record_every,
                   steps_per_publish=steps_per_publish, rtf=rtf, max_steps=max_steps,
                   t_end=t_end, callback=callback)
    v = try
        HydraFast.viewer(r; owns_runner=true, kwargs...)
    catch
        stop_live!(r; rethrow=false)
        rethrow()
    end
    paused || send_command!(r, :resume)
    return v
end

function HydraFast.viewer(r::LiveRunner; owns_runner::Bool=false, timeout::Real=120.0, kwargs...)
    _check_threads()
    t0 = time()
    while latest_snapshot(r) === nothing
        live_error(r) === nothing || throw(live_error(r))
        time() - t0 > timeout && error("no snapshot from the live runner after $(timeout) s")
        sleep(0.01)
    end
    v = _build_viewer(r.state.mesh, latest_snapshot(r); mode=:live, runner=r,
                      owns_runner=owns_runner, kwargs...)
    return v
end

HydraFast.viewer(run::Run; kwargs...) = HydraFast.replay(run; kwargs...)

"""
    replay(run::Run; kwargs...) -> HydraViewer
    replay(path::AbstractString; kwargs...) -> HydraViewer

Replay a stored run with the time slider (play/pause, playback speed, MP4 export). Keywords as
for `viewer`.
"""
function HydraFast.replay(run::Run; kwargs...)
    isempty(run.snapshots) && throw(ArgumentError("the run has no snapshots"))
    return _build_viewer(run.mesh, run.snapshots[end]; mode=:replay, run=run, kwargs...)
end

HydraFast.replay(path::AbstractString; kwargs...) = HydraFast.replay(load_run(path); kwargs...)

# Render-thread priority (Windows): the main thread renders and handles events; it needs little
# CPU but needs it on time. With the solver, its threaded assembly and BLAS threads (and possibly
# other processes) keeping all cores busy, a normal-priority main thread waits for time slices,
# which shows as frame-time jitter. Raising its priority (THREAD_PRIORITY_ABOVE_NORMAL) lets it
# preempt those threads. Restored when the last viewer is closed.
const _PRIORITY_SAVED = Ref{Int}(0)
const _PRIORITY_USERS = Ref{Int}(0)

function _boost_priority!()
    Sys.iswindows() || return false
    h = ccall((:GetCurrentThread, "kernel32"), stdcall, Ptr{Cvoid}, ())
    if _PRIORITY_USERS[] == 0
        _PRIORITY_SAVED[] = ccall((:GetThreadPriority, "kernel32"), stdcall, Cint, (Ptr{Cvoid},), h)
        ok = ccall((:SetThreadPriority, "kernel32"), stdcall, Cint, (Ptr{Cvoid}, Cint), h, 1)
        ok == 0 && return false
    end
    _PRIORITY_USERS[] += 1
    return true
end

function _restore_priority!()
    (Sys.iswindows() && _PRIORITY_USERS[] > 0) || return
    _PRIORITY_USERS[] -= 1
    if _PRIORITY_USERS[] == 0
        h = ccall((:GetCurrentThread, "kernel32"), stdcall, Ptr{Cvoid}, ())
        ccall((:SetThreadPriority, "kernel32"), stdcall, Cint, (Ptr{Cvoid}, Cint), h,
              _PRIORITY_SAVED[])
    end
    return
end

# Timer resolution (Windows): `sleep` (libuv) wakes up on the system timer tick, 15.6 ms by
# default, while GLMakie's render loop sleeps ~10 ms per frame at 60 FPS, so frame intervals
# alternate between ~16 and ~31 ms. A 1 ms timer period (`timeBeginPeriod(1)`, which on current
# Windows applies to this process only) gives an even frame pace. Undone when the last viewer is
# closed.
const _HIRES_USERS = Ref{Int}(0)

function _hires_timer!()
    Sys.iswindows() || return false
    if _HIRES_USERS[] == 0
        r = ccall((:timeBeginPeriod, "winmm"), stdcall, UInt32, (UInt32,), 1)
        r == 0 || return false
    end
    _HIRES_USERS[] += 1
    return true
end

function _restore_timer!()
    (Sys.iswindows() && _HIRES_USERS[] > 0) || return
    _HIRES_USERS[] -= 1
    _HIRES_USERS[] == 0 && ccall((:timeEndPeriod, "winmm"), stdcall, UInt32, (UInt32,), 1)
    return
end

function _check_threads()
    if Threads.threadpool() === :default && Threads.nthreads(:interactive) == 0
        @warn """The GUI runs on a :default-pool thread, so the solver task can be scheduled on it
                 and stall the display. Start Julia with an interactive thread for a smooth
                 display, e.g. `julia -t 7,1` on an 8-core CPU."""
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# figure construction

function _unique_edges(mesh::Mesh)
    s = Set{NTuple{2,Int}}()
    for t in mesh.tris
        for (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
            push!(s, (min(a, b), max(a, b)))
        end
    end
    return sort!(collect(s))
end

function _home_camera(snap::Snapshot)
    x = snap.x
    R = 0.0
    @inbounds for i in 1:3:length(x)
        R = max(R, sqrt(x[i]^2 + x[i+1]^2 + x[i+2]^2))
    end
    R = max(R, 1e-3)
    d = 2.4 * R / tand(22.5)                        # fov 45°: object fills ~40% of the view
    az, el = deg2rad(-60.0), deg2rad(20.0)
    eye = Vec3d(d * cos(el) * cos(az), d * cos(el) * sin(az), d * sin(el))
    return (eye, Vec3d(0, 0, 0), Vec3d(0, 0, 1))
end

function _build_viewer(mesh::Mesh, snap::Snapshot; mode::Symbol, runner=nothing,
                       owns_runner::Bool=false, run=nothing, colormap::Symbol=:viridis,
                       colorrange=(0.0, 1.0), autorange::Bool=false, edges::Bool=false,
                       size=(1400, 900), framerate::Real=60, vsync::Bool=false,
                       outdir::AbstractString="out", title::AbstractString="",
                       focus::Bool=true, fontsize::Real=14, boost_priority::Bool=true,
                       hires_timer::Bool=true)
    M = length(mesh.tris)
    fig = Figure(; size=size, fontsize=fontsize)
    camfun = sc -> Makie.Camera3D(sc; CAMERA_KW...)
    ls = LScene(fig[1, 1]; show_axis=false, scenekw=(camera=camfun,))
    scene = ls.scene
    cam = Makie.cameracontrols(scene)::Makie.Camera3D

    pos = Observable(Vector{Point3f}(undef, 3M))
    col = Observable(zeros(Float32, 3M))
    faces = [GB.GLTriangleFace(3k - 2, 3k - 1, 3k) for k in 1:M]
    cmap = Observable(colormap)
    crange_fixed = (Float32(colorrange[1]), Float32(colorrange[2]))
    crange = Observable(crange_fixed)
    eds = _unique_edges(mesh)
    edgepos = Observable(Vector{Point3f}(undef, 2length(eds)))
    show_edges = Observable(edges)
    overlay = Observable("")

    v = HydraViewer(fig, nothing, ls, scene, cam, mesh, eds, pos, col, edgepos, show_edges, cmap,
                    crange, Observable(autorange), crange_fixed, overlay, mode, runner,
                    owns_runner, run, nothing, 1, true, nothing, Observable(""), false, false,
                    10.0, 1.0, nothing, UInt64(0), zeros(FRAME_RING), 0, 0, Float64[], false,
                    UInt64(0), 0, UInt64(0), NaN, 0.0, Dict{Keyboard.Button,Float64}(),
                    zeros(3), 0.0, _home_camera(snap), String(outdir), nothing, "", UInt64(0),
                    false, false, false)
    _fill_geometry!(v, snap)
    _fill_edges!(v, snap, false)

    mesh!(scene, pos, faces; color=col, colormap=cmap, colorrange=crange, shading=true,
          diffuse=Vec3f(0.75), specular=Vec3f(0.15), shininess=16f0)
    linesegments!(scene, edgepos; color=(:black, 0.6), linewidth=0.6, visible=show_edges,
                  depth_shift=-1f-4)
    text!(scene, lift(vp -> Point2f(12, Makie.widths(vp)[2] - 10), scene, scene.viewport);
          text=overlay, space=:pixel, align=(:left, :top), fontsize=fontsize, color=:black,
          overdraw=true)
    Colorbar(fig[1, 2]; colormap=cmap, limits=crange, label="ψ", labelrotation=0, width=14,
             height=Relative(0.6), tellheight=false, valign=:center)
    _build_panel!(v, fig[1, 3])
    _build_timebar!(v, fig[2, 1:3])
    colgap!(fig.layout, 12)

    Makie.update_cam!(scene, cam, v.home...)
    _connect_events!(v)

    win_title = isempty(title) ? (mode === :live ? "HydraFast — live" : "HydraFast — replay") : title
    screen = GLMakie.Screen(; framerate=Float64(framerate), vsync=vsync, render_on_demand=true,
                            title=win_title, focus_on_show=focus)
    display(screen, fig)
    v.screen = screen
    on(events(fig).window_open) do isopen_
        isopen_ || _cleanup!(v)
        return Consume(false)
    end
    v.boosted = boost_priority && _boost_priority!()
    v.hires = hires_timer && _hires_timer!()
    _update_overlay!(v, time_ns(); force=true)
    # One full collection now (loading GLMakie and compiling leave a large heap): otherwise the
    # first full GC hits a few seconds later as a ~0.5 s freeze of the running display.
    GC.gc(true)
    return v
end

function _button(parent, label; kw...)
    return Button(parent; label=label, tellwidth=false, width=Relative(1), kw...)
end

# Two buttons side by side in one panel row (equal widths).
function _button_pair(g, row, l1, l2)
    sg = GridLayout(g[row, 1])
    b1 = _button(sg[1, 1], l1)
    b2 = _button(sg[1, 2], l2)
    colsize!(sg, 1, Relative(0.5))
    colsize!(sg, 2, Relative(0.5))
    return b1, b2
end

# Toggle with a label in one panel row.
function _toggle_row(g, row, active, label)
    sg = GridLayout(g[row, 1])
    t = Toggle(sg[1, 1]; active=active)
    Label(sg[1, 2], label; halign=:left, tellwidth=false)
    colsize!(sg, 1, Auto())
    return t
end

function _build_panel!(v::HydraViewer, pos)
    g = GridLayout(pos; tellheight=false, valign=:top, width=260)
    row = Ref(0)
    nextrow() = (row[] += 1)
    Label(g[nextrow(), 1], v.mode === :live ? "HydraFast · live" : "HydraFast · replay";
          font=:bold, fontsize=16, halign=:left)
    if v.mode === :live
        r = v.runner
        bplay, bstep = _button_pair(g, nextrow(), "Pause", "Step")
        v.playbutton = bplay
        on(bplay.clicks) do _
            send_command!(r, :toggle)
        end
        on(bstep.clicks) do _
            r.paused ? send_command!(r, :step) : _message!(v, "pause first (Space)")
        end
        Label(g[nextrow(), 1], "speed (simulated time per second)"; halign=:left)
        idx0 = something(findfirst(==(r.rtf), RTF_VALUES), length(RTF_VALUES))
        sl = Slider(g[nextrow(), 1]; range=1:length(RTF_VALUES), startvalue=idx0)
        speedlabel = Label(g[nextrow(), 1], _rtf_text(RTF_VALUES[idx0], r.Δt); halign=:left)
        on(sl.value) do i
            val = RTF_VALUES[i]
            send_command!(r, :rtf, val)
            speedlabel.text[] = _rtf_text(val, r.Δt)
        end
    else
        bplay = _button(g[nextrow(), 1], "Play")
        v.playbutton = bplay
        on(bplay.clicks) do _
            v.playing = !v.playing
            bplay.label[] = v.playing ? "Stop" : "Play"
            if v.playing && v.slider !== nothing && v.slider.value[] >= v.nsnap
                _set_slider!(v, 1)
            end
            v.play_pos = v.slider === nothing ? 1.0 : Float64(v.slider.value[])
        end
        Label(g[nextrow(), 1], "playback (snapshots per second)"; halign=:left)
        idx0 = findfirst(==(10.0), PLAY_VALUES)
        sl = Slider(g[nextrow(), 1]; range=1:length(PLAY_VALUES), startvalue=idx0)
        pl = Label(g[nextrow(), 1], @sprintf("%g snapshots/s", PLAY_VALUES[idx0]); halign=:left)
        on(sl.value) do i
            v.play_rate = PLAY_VALUES[i]
            pl.text[] = @sprintf("%g snapshots/s", v.play_rate)
        end
        v.play_rate = PLAY_VALUES[idx0]
    end
    tedge = _toggle_row(g, nextrow(), v.show_edges[], "mesh edges (E)")
    _sync!(v.show_edges, tedge.active)
    on(v.show_edges) do on_
        on_ && v.current !== nothing && _fill_edges!(v, v.current)
    end
    tauto = _toggle_row(g, nextrow(), v.autorange[], "auto colour range")
    _sync!(v.autorange, tauto.active)
    on(v.autorange) do a
        if a
            v.current === nothing || _auto_range!(v, v.current)
        else
            v.colorrange[] = v.fixedrange
        end
    end
    Label(g[nextrow(), 1], "colormap"; halign=:left)
    menu = Menu(g[nextrow(), 1]; options=[(string(c), c) for c in COLORMAPS],
                default=string(v.colormap[]))
    on(menu.selection) do c
        c === nothing || (v.colormap[] = c)
    end
    bshot, brec = _button_pair(g, nextrow(), "Screenshot", "Record")
    on(bshot.clicks) do _
        @async _try(v, "screenshot") do
            p = screenshot(v)
            _message!(v, "saved " * p)
        end
    end
    on(brec.clicks) do _
        @async _try(v, "recording") do
            if v.recorder === nothing
                p = record_start!(v)
                brec.label[] = "Stop rec"
                _message!(v, "recording to " * p)
            else
                p = record_stop!(v)
                brec.label[] = "Record"
                _message!(v, "saved " * p)
            end
        end
    end
    breset, bout = _button_pair(g, nextrow(), "Reset view",
                                v.mode === :live ? "Save run" : "Export MP4")
    on(breset.clicks) do _
        _reset_view!(v)
    end
    if v.mode === :live
        on(bout.clicks) do _
            @async _try(v, "save run") do
                v.runner.nhistory == 0 && error("no history recorded (record_every = 0)")
                p = joinpath(v.outdir, "run_" * _stamp() * ".jld2")
                mkpath(v.outdir)
                save_run(p, live_run(v.runner))
                _message!(v, "saved " * p)
            end
        end
    else
        on(bout.clicks) do _
            @async _try(v, "MP4 export") do
                _message!(v, "exporting MP4 …")
                p = export_mp4(v)
                _message!(v, "saved " * p)
            end
        end
    end
    help = v.mode === :live ?
        "mouse: drag rotate, right-drag pan, wheel zoom\n←/→ azimuth, ↑/↓ elevation, +/− zoom\nR reset view, Space pause, S step\nE edges, P screenshot" :
        "mouse: drag rotate, right-drag pan, wheel zoom\n←/→ azimuth, ↑/↓ elevation, +/− zoom\nR reset view, Space play/stop\nE edges, P screenshot"
    Label(g[nextrow(), 1], help; halign=:left, justification=:left, fontsize=12,
          color=:gray30, tellwidth=false)
    rowgap!(g, 8)
    return g
end

function _build_timebar!(v::HydraViewer, pos)
    g = GridLayout(pos; tellwidth=false)
    n = v.mode === :replay ? length(v.run.snapshots) : v.runner.nhistory
    if v.mode === :live && v.runner.record_every == 0
        # no history recording: nothing to scrub
        Label(g[1, 1], "history off (record_every = 0)"; halign=:left, color=:gray40)
        return g
    end
    v.nsnap = max(n, 1)
    Label(g[1, 1], "time"; halign=:left)
    sl = Slider(g[1, 2]; range=1:max(v.nsnap, 2), startvalue=v.nsnap)
    v.slider = sl
    Label(g[1, 3], v.slider_label; halign=:left, width=260)
    if v.mode === :live
        blive = Button(g[1, 4]; label="Live")
        on(blive.clicks) do _
            v.follow = true
            _set_slider!(v, v.nsnap)
        end
    end
    on(sl.value) do i
        v.updating_slider && return
        i = min(i, v.nsnap)
        if v.mode === :live
            v.follow = i >= v.nsnap
            v.follow || _show!(v, live_history(v.runner, i))
        else
            _show!(v, v.run.snapshots[i])
            v.play_pos = i
        end
        _update_slider_label!(v)
    end
    _update_slider_label!(v)
    return g
end

# two-way link between two Bool observables (no update loops)
function _sync!(a::Observable, b::Observable)
    on(x -> (b[] == x || (b[] = x)), a)
    on(x -> (a[] == x || (a[] = x)), b)
    return
end

_rtf_text(val, Δt) = isfinite(val) ? @sprintf("%g t/s  (%.4g steps/s)", val, val / Δt) :
                     "max (as fast as the solver runs)"

_stamp() = Libc.strftime("%Y%m%d-%H%M%S", time())

function _try(f, v::HydraViewer, what::AbstractString)
    try
        f()
    catch e
        @error "HydraFast viewer: $what failed" exception = (e, catch_backtrace())
        _message!(v, "$what failed: " * first(split(sprint(showerror, e), '\n')))
    end
    return nothing
end

function _message!(v::HydraViewer, msg::AbstractString)
    v.message = msg
    v.message_ns = time_ns()
    @info "HydraFast viewer: $msg"
    return nothing
end

function _set_slider!(v::HydraViewer, i::Integer)
    v.slider === nothing && return
    v.updating_slider = true
    try
        set_close_to!(v.slider, i)
    finally
        v.updating_slider = false
    end
    _update_slider_label!(v)
    return
end

function _update_slider_label!(v::HydraViewer)
    v.slider === nothing && return
    i = min(v.slider.value[], v.nsnap)
    s = v.current
    tt = s === nothing ? "" : @sprintf("   t = %.4g   step %d", s.t, s.step)
    live = v.mode === :live && v.follow ? "  (live)" : ""
    v.slider_label[] = @sprintf("snapshot %d / %d", i, v.nsnap) * tt * live
    return
end

# ---------------------------------------------------------------------------------------------
# geometry update (main thread, in place)

function _fill_geometry!(v::HydraViewer, s::Snapshot)
    x = s.x
    ψ = s.ψ
    pos = v.pos[]
    col = v.col[]
    @inbounds for (k, t) in enumerate(v.mesh.tris)
        b = 3k - 3
        for j in 1:3
            i = 3t[j] - 2
            pos[b+j] = Point3f(x[i], x[i+1], x[i+2])
        end
        c = Float32(ψ[k])
        col[b+1] = c
        col[b+2] = c
        col[b+3] = c
    end
    v.show_edges[] && _fill_edges!(v, s, false)
    v.autorange[] && _auto_range!(v, s)
    v.current = s
    return v
end

function _fill_edges!(v::HydraViewer, s::Snapshot, notify_::Bool=true)
    x = s.x
    ep = v.edgepos[]
    @inbounds for (q, (a, b)) in enumerate(v.edges)
        ia, ib = 3a - 2, 3b - 2
        ep[2q-1] = Point3f(x[ia], x[ia+1], x[ia+2])
        ep[2q] = Point3f(x[ib], x[ib+1], x[ib+2])
    end
    notify_ && notify(v.edgepos)
    return
end

function _auto_range!(v::HydraViewer, s::Snapshot)
    lo, hi = extrema(s.ψ)
    if hi - lo < 1e-6
        lo -= 5e-7
        hi += 5e-7
    end
    v.colorrange[] = (Float32(lo), Float32(hi))
    return
end

function _show!(v::HydraViewer, s::Snapshot)
    t0 = time_ns()
    _fill_geometry!(v, s)
    notify(v.pos)
    notify(v.col)
    v.show_edges[] && notify(v.edgepos)
    v.update_ms = (time_ns() - t0) * 1e-6
    return v
end

# ---------------------------------------------------------------------------------------------
# per-frame work (GLMakie tick = our frame timer)

function _connect_events!(v::HydraViewer)
    ev = events(v.fig)
    on(ev.tick) do tick
        v.closed && return Consume(false)
        _on_tick!(v, tick)
        return Consume(false)
    end
    on(ev.keyboardbutton) do kev
        v.closed && return Consume(false)
        _on_key!(v, kev)
        return Consume(false)
    end
    return
end

function _on_tick!(v::HydraViewer, tick)
    now = time_ns()
    # frame statistics: interval between consecutive rendered frames
    if tick.state == Makie.RegularRenderTick
        if v.last_tick_ns != 0
            ms = (now - v.last_tick_ns) * 1e-6
            v.ringpos = mod1(v.ringpos + 1, FRAME_RING)
            v.ring[v.ringpos] = ms
            v.nframes += 1
            v.logging && push!(v.frame_log, ms)
        end
        v.last_tick_ns = now
    elseif tick.state == Makie.SkippedRenderTick || tick.state == Makie.PausedRenderTick
        v.last_tick_ns = 0      # idle frames (nothing to render) do not count
    end
    dt = clamp(tick.delta_time, 0.0, 0.1)
    _camera_motion!(v, dt)
    # new data
    if v.mode === :live
        r = v.runner
        if v.follow
            s = latest_snapshot(r)
            s !== nothing && s !== v.current && _show!(v, s)
        end
        n = r.nhistory
        if v.slider !== nothing && n != v.nsnap && n > 0
            v.nsnap = n
            v.updating_slider = true
            try
                v.slider.range[] = 1:max(n, 2)
                v.follow && set_close_to!(v.slider, n)
            finally
                v.updating_slider = false
            end
            _update_slider_label!(v)
        end
        if v.playbutton !== nothing
            lbl = r.paused ? "Play" : "Pause"
            v.playbutton.label[] == lbl || (v.playbutton.label[] = lbl)
        end
    elseif v.playing && v.slider !== nothing
        v.play_pos += v.play_rate * dt
        i = floor(Int, v.play_pos)
        if i > v.nsnap
            i = 1
            v.play_pos = 1.0
        end
        if i != v.slider.value[]
            _set_slider!(v, i)
            _show!(v, v.run.snapshots[i])
            _update_slider_label!(v)
        end
    end
    # recording: read the last rendered frame
    # recording: frames on a fixed grid of 1/fps (2 ms tolerance for the jitter of the 60 Hz
    # tick); after a stall of more than two periods the grid restarts at the current tick
    rec = v.recorder
    if rec !== nothing
        period = round(Int64, 1e9 / rec.fps)
        lag = Int64(now) - Int64(rec.last_ns)
        if rec.last_ns == 0 || lag >= period - 2_000_000
            rec.last_ns = (rec.last_ns == 0 || lag > 2period) ? now : rec.last_ns + UInt64(period)
            _capture_frame!(v, rec)
        end
    end
    _update_overlay!(v, now)
    return
end

function _capture_frame!(v::HydraViewer, rec::Recorder)
    ctex = v.screen.framebuffer.buffers[:color]
    if Base.size(ctex) != (rec.w, rec.h)
        @async _try(v, "recording") do
            p = record_stop!(v)
            _message!(v, "window resized: recording stopped, saved " * p)
        end
        return
    end
    # the GL context is current here (the tick is emitted from the render loop's pollevents)
    _push_frame!(rec, buf -> GLMakie.fast_color_data!(buf, ctex))
    return
end

function _camera_motion!(v::HydraViewer, dt::Float64)
    p = v.pending
    tnow = time()
    for (k, t0) in v.keys_down
        tnow - t0 < KEY_HOLD_DELAY && continue
        if haskey(ROT_KEYS, k)
            de, da = ROT_KEYS[k]
            p[1] += de * KEY_RATE_ANGLE * dt
            p[2] += da * KEY_RATE_ANGLE * dt
        elseif haskey(ZOOM_KEYS, k)
            p[3] += ZOOM_KEYS[k] * KEY_RATE_ZOOM * dt
        end
    end
    f = 1 - exp(-dt / KEY_SMOOTH_TAU)
    del, daz, dz = p[1] * f, p[2] * f, p[3] * f
    for i in 1:3
        p[i] = abs(p[i]) < 1e-5 ? 0.0 : p[i] - (i == 1 ? del : i == 2 ? daz : dz)
    end
    daz += v.autorotate * dt
    if del != 0 || daz != 0
        Makie.rotate_cam!(v.scene, v.cam, Vec3d(del, daz, 0))
    end
    dz != 0 && Makie.zoom!(v.scene, v.cam, exp(dz), false, false)
    return
end

function _on_key!(v::HydraViewer, kev)
    k = kev.key
    if kev.action == Keyboard.press
        if haskey(ROT_KEYS, k)
            de, da = ROT_KEYS[k]
            v.pending[1] += de * KEY_STEP_ANGLE
            v.pending[2] += da * KEY_STEP_ANGLE
            v.keys_down[k] = time()
        elseif haskey(ZOOM_KEYS, k)
            v.pending[3] += ZOOM_KEYS[k] * KEY_STEP_ZOOM
            v.keys_down[k] = time()
        elseif k == Keyboard.r
            _reset_view!(v)
        elseif k == Keyboard.space
            if v.mode === :live
                send_command!(v.runner, :toggle)
            elseif v.playbutton !== nothing
                v.playbutton.clicks[] += 1
            end
        elseif k == Keyboard.s
            v.mode === :live && v.runner.paused && send_command!(v.runner, :step)
        elseif k == Keyboard.e
            v.show_edges[] = !v.show_edges[]
        elseif k == Keyboard.p
            @async _try(v, "screenshot") do
                _message!(v, "saved " * screenshot(v))
            end
        end
    elseif kev.action == Keyboard.release
        delete!(v.keys_down, k)
    end
    return
end

function _reset_view!(v::HydraViewer)
    fill!(v.pending, 0.0)
    Makie.update_cam!(v.scene, v.cam, v.home...)
    return
end

# ---------------------------------------------------------------------------------------------
# overlay

function _frame_summary(v::HydraViewer)
    n = min(v.nframes, FRAME_RING)
    n == 0 && return (NaN, NaN)
    # last ~1 s of frames
    m = min(n, 60)
    s = 0.0
    mx = 0.0
    @inbounds for j in 0:m-1
        x = v.ring[mod1(v.ringpos - j, FRAME_RING)]
        s += x
        mx = max(mx, x)
    end
    return (s / m, mx)
end

function _update_overlay!(v::HydraViewer, now::UInt64; force::Bool=false)
    (force || now - v.last_overlay_ns >= 100_000_000) || return
    dtw = (now - v.rate_ns) * 1e-9
    if v.runner !== nothing && (v.rate_ns == 0 || dtw >= 1.0)
        steps = v.runner.steps
        v.rate_ns != 0 && (v.steps_per_s = (steps - v.rate_steps) / dtw)
        v.rate_steps = steps
        v.rate_ns = now
    end
    v.last_overlay_ns = now
    io = IOBuffer()
    s = v.current
    if v.mode === :live
        r = v.runner
        st = live_status(r)
        if st === :failed
            err = live_error(r)
            print(io, "solver FAILED: ", first(split(sprint(showerror, err.ex), '\n')), "\n")
        else
            print(io, "solver ", st)
            isfinite(v.steps_per_s) && st === :running && @printf(io, "  (%.1f steps/s)", v.steps_per_s)
            v.follow || print(io, "   [showing history]")
            print(io, "\n")
        end
    else
        @printf(io, "replay  %s\n", v.playing ? "playing" : "")
    end
    if s !== nothing
        dt = s.stats.dt > 0 ? s.stats.dt : (v.runner === nothing ? NaN : v.runner.Δt)
        @printf(io, "t = %.4f   step %d   Δt = %.4g\n", s.t, s.step, dt)
        @printf(io, "V0 = %.4f   V = %.4f\n", s.V0, s.V)
        lo, hi = extrema(s.ψ)
        @printf(io, "ψ ∈ [%.3f, %.3f]\n", lo, hi)
        ss = s.stats
        @printf(io, "Newton its %d   factorizations %d   %.1f ms/step\n", ss.newton_its,
                ss.factorizations, 1e3 * ss.wall)
    end
    fmean, fmax = _frame_summary(v)
    if isfinite(fmean)
        @printf(io, "frame %.1f ms (%.0f FPS)   max %.1f ms   update %.1f ms\n", fmean,
                1e3 / fmean, fmax, v.update_ms)
    else
        print(io, "frame – (idle)\n")
    end
    if v.recorder !== nothing
        @printf(io, "● REC %d frames (%d dropped)\n", v.recorder.frames, v.recorder.dropped)
    end
    if !isempty(v.message) && now - v.message_ns < 5_000_000_000
        print(io, v.message, "\n")
    end
    txt = String(take!(io))
    txt == v.overlay[] || (v.overlay[] = txt)
    return
end

# ---------------------------------------------------------------------------------------------
# outputs

_outpath(v::HydraViewer, prefix, ext) = (mkpath(v.outdir); joinpath(v.outdir, prefix * _stamp() * ext))

"""
    screenshot(v::HydraViewer, path=<outdir>/hydra_<time>.png) -> path

Save the current window content as PNG (renders one frame).
"""
function screenshot(v::HydraViewer, path::AbstractString=_outpath(v, "hydra_", ".png"))
    mkpath(dirname(abspath(path)))
    img = Makie.colorbuffer(v.screen)
    Makie.PNGFiles.save(path, collect(img))
    return path
end

"""
    record_start!(v::HydraViewer, path=<outdir>/hydra_<time>.mp4; fps=30) -> path

Start recording the window to an MP4 (H.264 via ffmpeg). Frames are taken from the rendered
frames at up to `fps` per second; if the encoder falls behind, frames are dropped (the GUI never
waits for the encoder). Stop with [`record_stop!`](@ref).
"""
function record_start!(v::HydraViewer, path::AbstractString=_outpath(v, "hydra_", ".mp4");
                       fps::Integer=30)
    v.recorder === nothing || error("already recording")
    w, h = Base.size(v.screen.framebuffer.buffers[:color])
    v.recorder = Recorder(path, w, h; fps=fps)
    return path
end

"""
    record_stop!(v::HydraViewer) -> path

Stop recording and finalise the MP4 file.
"""
function record_stop!(v::HydraViewer)
    rec = v.recorder
    rec === nothing && error("not recording")
    v.recorder = nothing
    return _finish!(rec)
end

"""
    export_mp4(v::HydraViewer, path=<outdir>/hydra_<time>.mp4; fps=30, indices=all) -> path

Render the stored snapshots (replay: the run; live: the recorded history) one per video frame
into an MP4. Runs on the main thread; the window shows the export while it runs.
"""
function export_mp4(v::HydraViewer, path::AbstractString=_outpath(v, "hydra_", ".mp4");
                    fps::Integer=30, indices=nothing)
    snaps = v.mode === :replay ? v.run.snapshots : live_history(v.runner)
    isempty(snaps) && error("no snapshots to export")
    idx = indices === nothing ? eachindex(snaps) : indices
    playing, follow = v.playing, v.follow
    v.playing = false
    v.follow = false
    img = Makie.colorbuffer(v.screen, Makie.GLNative)
    w, h = Base.size(img)
    mkpath(dirname(abspath(path)))
    proc = open(pipeline(_ffmpeg_cmd(path, w, h, fps); stdout=devnull, stderr=stderr), "w")
    try
        for i in idx
            _show!(v, snaps[i])
            _set_slider!(v, i)
            _update_overlay!(v, time_ns(); force=true)     # the overlay shows this snapshot
            img = Makie.colorbuffer(v.screen, Makie.GLNative)
            Base.size(img) == (w, h) || error("window size changed during export")
            write(proc.in, img)
        end
    finally
        close(proc.in)
        wait(proc)
        v.playing = playing
        v.follow = follow
    end
    return path
end

"""
    set_autorotate!(v::HydraViewer, deg_per_s)

Spin the camera around the vertical axis (0 stops). Applied per frame with the measured frame
time, so the rotation speed is independent of the frame rate.
"""
set_autorotate!(v::HydraViewer, degps::Real) = (v.autorotate = deg2rad(degps); v)

"""
    show_index!(v::HydraViewer, i)

Move the time slider to snapshot `i` and display it (live mode: stops following the latest).
"""
function show_index!(v::HydraViewer, i::Integer)
    v.slider === nothing && error("no time slider (no stored snapshots)")
    set_close_to!(v.slider, i)
    return v
end

"""
    frame_stats(v::HydraViewer) -> NamedTuple

Statistics of the frame intervals logged since [`reset_frame_stats!`](@ref): `n`, `mean`,
`p50`, `p95`, `p99`, `max` (ms), `over25` / `over33` (number of frames longer than 25 / 33 ms).
"""
function frame_stats(v::HydraViewer)
    x = sort(v.frame_log)
    n = length(x)
    n == 0 && return (n=0, mean=NaN, p50=NaN, p95=NaN, p99=NaN, max=NaN, over25=0, over33=0)
    q(p) = x[clamp(ceil(Int, p * n), 1, n)]
    return (n=n, mean=sum(x) / n, p50=q(0.5), p95=q(0.95), p99=q(0.99), max=x[end],
            over25=count(>(25.0), x), over33=count(>(33.4), x))
end

"""
    reset_frame_stats!(v::HydraViewer; logging=true)

Clear the frame-interval log and start (or stop) logging.
"""
function reset_frame_stats!(v::HydraViewer; logging::Bool=true)
    empty!(v.frame_log)
    v.last_tick_ns = 0
    v.logging = logging
    return v
end

# ---------------------------------------------------------------------------------------------
# closing

function _cleanup!(v::HydraViewer)
    v.closed && return
    v.closed = true
    if v.boosted
        _restore_priority!()
        v.boosted = false
    end
    if v.hires
        _restore_timer!()
        v.hires = false
    end
    if v.recorder !== nothing
        try
            p = record_stop!(v)
            @info "HydraFast viewer: recording saved to $p"
        catch e
            @error "HydraFast viewer: finishing the recording failed" exception = (e, catch_backtrace())
        end
    end
    if v.owns_runner && v.runner !== nothing && isrunning(v.runner)
        send_command!(v.runner, :stop)
    end
    return
end

"""
    close(v::HydraViewer)

Close the window; stops the live runner if the viewer owns it (waits for the step in progress).
"""
function Base.close(v::HydraViewer)
    if !v.closed
        _cleanup!(v)
        isopen(v.screen) && close(v.screen)
    end
    if v.owns_runner && v.runner !== nothing
        stop_live!(v.runner; rethrow=false)
    end
    return nothing
end

"""
    wait(v::HydraViewer)

Block until the window is closed (for scripts), then clean up.
"""
function Base.wait(v::HydraViewer)
    while isopen(v.screen) && !v.closed
        sleep(0.1)
    end
    close(v)
    return nothing
end

end # module
