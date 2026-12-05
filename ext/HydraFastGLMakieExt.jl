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
                 live_history, live_run, isrunning, save_run, load_run, SimSetup, build_state,
                 PSI_BUILTINS, read_psi_presets, save_psi_preset, parse_params, params_text,
                 Options, Params, nnodes, ntris, psi_formula, psi_ic_formula, MODEL_PRESETS,
                 model_name, model_equations, model_constants, paper_uniform_phi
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
# New run from the setup panel: the state is built in a background task while the current run
# continues; then the current run is stopped, the new one started, and the window switches to it
# once its first snapshot is there. All steps are polled from the tick handler (main thread), so
# the GUI never waits for the solver.
mutable struct _Restart
    setup::SimSetup                      # the setup of the new run (Reset: unchanged)
    builder::Task                        # builds (state, dt, schedule, info) on the default pool
    phase::Symbol                        # :building, :stopping, :starting
    built::Any                           # result of the builder
    runner::Union{Nothing,LiveRunner}    # the new runner (phase :starting)
    paused::Bool                         # keep the new run paused
end

# Widgets of the setup panel (left column, live mode) and the model chosen in it.
mutable struct _SetupUI
    model::Menu
    mesh_menu::Menu
    mesh_path::Textbox
    psi_label::Label
    psi_menu::Menu
    formula::Textbox
    preset_name::Textbox
    save::Button
    dt::Textbox
    V0grad::Textbox
    V0amp::Textbox                       # sawtooth amplitude (threshold = rest + amp)
    integrator::Menu
    adaptive::Toggle
    newton::Menu
    volume::Menu
    source::Menu
    vmodel::Menu                         # target volume: osmotic (paper model) or fixed V0
    startV::Textbox                      # start volume as a multiple of V(reference)
    lambda::Label                        # stretch λ = (start V)^(1/3)
    start::Button
    # initial ψ builder (level + perturbation → formula field)
    b_level::Textbox
    b_amp::Textbox
    b_kind::Menu
    b_theta::Textbox
    b_phi::Textbox
    b_width::Textbox
    b_mode::Textbox
    b_use::Button
    # model constants (one field per name of the chosen model, see `_const_fields`): used by
    # new runs, "Apply" changes the running one; rebuilt when the model changes
    cgrid::GridLayout
    cnames::Vector{Pair{Symbol,String}}  # field => label of the shown constants
    consts::Vector{Textbox}
    cblocks::Vector{Any}                 # labels and fields of the constants (deleted on rebuild)
    apply::Button
    # chosen model: its model switches (model, volume_model, source, v0_first, volume_formula),
    # the constants not shown in the panel, and the start volume factor of the model choice
    # (the "start V" field is what a new run uses)
    mopts::Options
    base::Params
    V0factor::Float64
    auto_formula::String                 # paper start formula set by the model choice …
    saved_formula::String                # … and the built-in formula it replaced
    updating::Bool                       # set while the widgets follow a run or code fills a
                                         # field (no model choice, no initial-state preview)
end

# Target-volume controls of the run panel (live mode).
mutable struct _VolumeUI
    osc::Toggle
    V0::Slider
    V0label::Label
    rate::Slider
    ratelabel::Label
    amp::Textbox                         # sawtooth amplitude, typed (any positive value)
    ampnote::Label
    sphere::Toggle                       # spherical shape constraint (Options.shape)
    vref::Float64                        # volume of the reference configuration
    V0val::Float64                       # rest/constant V0 in use (slider shows the nearest step)
    gval::Float64                        # growth rate in use when oscillating
    aval::Float64                        # sawtooth amplitude: threshold = rest + aval
    updating::Bool                       # set while the widgets follow the runner (no commands)
end

"""
    HydraViewer

Handle returned by `viewer`/`replay`. Fields of interest: `fig`, `screen`, `scene` (the 3D scene),
`runner` (live mode) or `run` (replay mode), `current` (displayed snapshot), `setup` (live mode:
the [`SimSetup`](@ref) of the current run, as far as known). Functions of the extension (get the
module with `Base.get_extension(HydraFast, :HydraFastGLMakieExt)`): `screenshot`,
`record_start!`, `record_stop!`, `export_mp4`, `set_autorotate!`, `show_index!`, `restart!`,
`reset_run!`, `restart_pending`, `show_equations!`, `open_equations_pdf`, `frame_stats`,
`reset_frame_stats!`, `close`, `wait`, `isopen`.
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
    resetbutton::Union{Nothing,Button}   # live: Reset (next to Pause/Step)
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
    # plots (replaced when a run on another mesh starts)
    fontsize::Float64
    meshplot::Any
    edgeplot::Any
    textplot::Any
    # setup panel and new runs (live mode)
    setup::SimSetup
    info::Observable{String}             # one-line description of the current run
    live_kw::NamedTuple                  # start_live keywords reused for new runs
    restart::Union{Nothing,_Restart}
    presets_file::String
    mesh_dirs::Vector{String}
    sui::Union{Nothing,_SetupUI}
    speedlabel::Any
    vui::Union{Nothing,_VolumeUI}
    snap0::Union{Nothing,Snapshot}       # first snapshot of the current run (Reset)
    # 3D axes
    show_axes::Observable{Bool}
    axplots::Vector{Any}
    axbox::Any                           # _AxisBox of the axes box (nothing: not built)
    # colour field: ψ per face (legacy models) or φ per node (paper model)
    colorbar::Any
    nodal::Bool                          # the run shows the paper model's nodal φ
    # equations panel (row below the 3D view, built on demand)
    eq_open::Bool
    eq_pending::Bool                     # open, waiting for the LaTeX warm-up
    eq_layout::Any
    eq_blocks::Vector{Any}
    eq_button::Any
    eq_gap::Any                          # gap above the panel when it is shown
    eq_opts::Options                     # model shown in the panel
    eq_params::Params
end

Base.show(io::IO, v::HydraViewer) =
    print(io, "HydraViewer(:", v.mode, v.closed ? ", closed" : "", ")")

Base.isopen(v::HydraViewer) = !v.closed && isopen(v.screen)

# ---------------------------------------------------------------------------------------------
# public entry points

"""
    viewer(setup::SimSetup; kwargs...) -> HydraViewer
    viewer(state::SimState, Δt; schedule=VolumeSchedule(state.V0), paused=false, record_every=10,
           steps_per_publish=1, rtf=Inf, max_steps, t_end, callback, kwargs...) -> HydraViewer
    viewer(runner::LiveRunner; kwargs...) -> HydraViewer
    viewer(run::Run; kwargs...)  = replay(run; kwargs...)

Open the live viewer. The first two forms start a [`LiveRunner`](@ref) (owned by the viewer: it
is stopped when the window closes); the solver runs on the default thread pool while the window
renders on the main thread. `viewer(setup)` builds the state with [`build_state`](@ref) and
takes the same keywords as the second form. Viewer keywords:
`colormap=:viridis`, `colorrange=(0, 1)` (fixed range; toggle "auto range" in the GUI),
`autorange` (default: on for the paper model's φ, off for ψ), `edges=false`, `size` (default `(1700, 950)` with the setup panel,
`(1400, 900)` without), `framerate=60`, `vsync=false`,
`outdir="out"` (screenshots, videos, saved runs), `title`, `focus=true`,
`boost_priority=true` (Windows: raise the main/render thread to above-normal priority while a
viewer is open, so busy solver/BLAS threads cannot delay frames), `hires_timer=true` (Windows:
1 ms timer period while a viewer is open, for an even frame pace).

Setup panel (left column, live mode; `setup_panel=false` hides it): choose the model (a
[`MODEL_PRESETS`](@ref) entry: fills the constants and V0 growth and sets the model options and
start volume of the next run), the mesh, the initial ψ (built-in, saved formula, ψ stored in the
file, or a typed formula, see [`psi_formula`](@ref); the paper model's nodal φ), Δt, V0 growth,
start V (start/rest target volume as a multiple of the reference volume, with the stretch
λ = (start V)^(1/3)), integrator (the paper model and the collaborator's version: Euler only),
adaptive Δt, Newton variant, volume and source model, V(t) (paper model: "osmotic" swelling with
rupture, or "fixed V0" = `volume_model = :schedule`: the target volume stays at start V, or
follows the sawtooth with V0 growth > 0, and the run panel's V0 slider changes it; the legacy
models: "fixed V0" only) and the model constants (the paper model has its own set), then
"Start new run" (see [`restart!`](@ref)). Keywords:
`setup` (values shown in the panel; default: from `state`), `mesh_dirs` (folders whose `.off`
and `.jld2` files are offered as meshes; default `\$HYDRA_REPO/meshes`, `\$HYDRA_REPO/data`
and `outdir`), `presets_file` (named ψ formulas, see [`read_psi_presets`](@ref); default
`<outdir>/initial_conditions.txt`). A new run keeps `record_every`, `steps_per_publish`,
`max_steps`, `t_end`, `callback` and the current speed.

The colour shows ψ per face, or φ per node for the paper model (auto colour range on).
"Equations" (run panel) shows the equations and constants of the running model below the 3D
view (see [`show_equations!`](@ref)); "Equations PDF" opens `docs/equations.pdf`.

Controls: mouse drag rotates, right-drag pans, wheel zooms; ←/→ azimuth, ↑/↓ elevation
(5° per press, smooth while held), +/− zoom, `R` reset view, `Space` pause/resume, `S` single
step (when paused), `E` mesh edges, `P` screenshot (keys are ignored while a text field or a
menu of the setup panel has the focus).
"""
function HydraFast.viewer(setup::SimSetup; kwargs...)
    b = build_state(setup)
    return HydraFast.viewer(b.state, b.dt; schedule=b.schedule, setup=setup, info=b.info, kwargs...)
end

function HydraFast.viewer(st::SimState, Δt::Real; schedule::VolumeSchedule=VolumeSchedule(st.V0),
                          paused::Bool=false, record_every::Integer=10,
                          steps_per_publish::Integer=1, rtf::Real=Inf,
                          max_steps::Integer=typemax(Int), t_end::Real=Inf, callback=nothing,
                          setup::Union{Nothing,SimSetup}=nothing, kwargs...)
    # start paused so the first frame shows the initial state; resume once the window is up
    r = start_live(st, Δt; schedule=schedule, paused=true, record_every=record_every,
                   steps_per_publish=steps_per_publish, rtf=rtf, max_steps=max_steps,
                   t_end=t_end, callback=callback)
    live_kw = (record_every=Int(record_every), steps_per_publish=Int(steps_per_publish),
               max_steps=Int(max_steps), t_end=Float64(t_end), callback=callback)
    setup = something(setup, _default_setup(st, Δt, schedule))
    v = try
        HydraFast.viewer(r; owns_runner=true, live_kw=live_kw, setup=setup, kwargs...)
    catch
        stop_live!(r; rethrow=false)
        rethrow()
    end
    paused || send_command!(r, :resume)
    return v
end

function HydraFast.viewer(r::LiveRunner; owns_runner::Bool=false, timeout::Real=120.0,
                          live_kw=nothing, setup=nothing, kwargs...)
    _check_threads()
    t0 = time()
    while latest_snapshot(r) === nothing
        live_error(r) === nothing || throw(live_error(r))
        time() - t0 > timeout && error("no snapshot from the live runner after $(timeout) s")
        sleep(0.01)
    end
    live_kw = something(live_kw, (record_every=Int(r.record_every),
                                  steps_per_publish=Int(r.steps_per_publish),
                                  max_steps=typemax(Int), t_end=Inf, callback=nothing))
    setup = something(setup, _default_setup(r.state, r.Δt, r.schedule))
    v = _build_viewer(r.state.mesh, latest_snapshot(r); mode=:live, runner=r,
                      owns_runner=owns_runner, live_kw=live_kw, setup=setup, kwargs...)
    return v
end

# Panel values for a state that was not built from a SimSetup: icosphere level if the node count
# matches one, otherwise the default mesh.
function _default_setup(st::SimState, Δt, schedule::VolumeSchedule)
    N = nnodes(st.mesh)
    k = findfirst(l -> 10 * 4^l + 2 == N, 0:7)
    mesh = k === nothing ? SimSetup().mesh : "icosphere $(k - 1)"
    # paper model: start volume of the state (its schedule starts there); legacy: the reference's
    f = st.opts.model === :paper ?
        schedule.V0rest / (HydraFast.reference_target_volume(st.mesh, st.opts) / 1.5) : 1.5
    amp = round(schedule.V0thresh - schedule.V0rest; sigdigits=12)
    return SimSetup(mesh=mesh, dt=Float64(Δt), V0grad=schedule.V0grad, params=st.params,
                    opts=st.opts, V0factor=f, V0amp=isfinite(amp) && amp > 0 ? amp : 0.5)
end

_state_info(mesh::Mesh) = "$(nnodes(mesh)) nodes, $(ntris(mesh)) faces"

HydraFast.viewer(run::Run; kwargs...) = HydraFast.replay(run; kwargs...)

"""
    replay(run::Run; kwargs...) -> HydraViewer
    replay(path::AbstractString; kwargs...) -> HydraViewer

Replay a stored run with the time slider (play/pause, playback speed, MP4 export). Keywords as
for `viewer`.
"""
function HydraFast.replay(run::Run; kwargs...)
    isempty(run.snapshots) && throw(ArgumentError("the run has no snapshots"))
    return _build_viewer(run.mesh, run.snapshots[end]; mode=:replay, run=run,
                         setup_panel=false, kwargs...)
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

# Home view of the axes box with half-size L (fov 45°: the box with its labels fills the view;
# the shape, radius L/AXIS_FILL, ~1/3 of it).
function _home_camera(L::Float64)
    d = 2.3 * L / tand(22.5)
    az, el = deg2rad(-60.0), deg2rad(20.0)
    eye = Vec3d(d * cos(el) * cos(az), d * cos(el) * sin(az), d * sin(el))
    return (eye, Vec3d(0, 0, 0), Vec3d(0, 0, 1))
end

function _home_camera(snap::Snapshot)
    x = snap.x
    R = 0.0
    @inbounds for i in 1:3:length(x)
        R = max(R, sqrt(x[i]^2 + x[i+1]^2 + x[i+2]^2))
    end
    return _home_camera(AXIS_FILL * max(R, 1e-3))
end

function _default_mesh_dirs(outdir::AbstractString)
    dirs = String[]
    repo = get(ENV, "HYDRA_REPO", "")
    if !isempty(repo)
        push!(dirs, joinpath(repo, "meshes"), joinpath(repo, "data"))
    end
    push!(dirs, String(outdir))
    return dirs
end

function _build_viewer(mesh::Mesh, snap::Snapshot; mode::Symbol, runner=nothing,
                       owns_runner::Bool=false, run=nothing, colormap::Symbol=:viridis,
                       colorrange=(0.0, 1.0), autorange=nothing, edges::Bool=false,
                       size=nothing, framerate::Real=60, vsync::Bool=false,
                       outdir::AbstractString="out", title::AbstractString="",
                       focus::Bool=true, fontsize::Real=14, boost_priority::Bool=true,
                       hires_timer::Bool=true, setup::Union{Nothing,SimSetup}=nothing,
                       info::AbstractString="", live_kw::NamedTuple=NamedTuple(),
                       setup_panel::Bool=true, presets_file=nothing, mesh_dirs=nothing,
                       axes::Bool=true)
    M = length(mesh.tris)
    with_setup = setup_panel && mode === :live
    size = something(size, with_setup ? (1700, 950) : (1400, 900))
    fig = Figure(; size=size, fontsize=fontsize)
    camfun = sc -> Makie.Camera3D(sc; CAMERA_KW...)
    ls = LScene(fig[1, 1]; show_axis=false, scenekw=(camera=camfun,))
    scene = ls.scene
    cam = Makie.cameracontrols(scene)::Makie.Camera3D

    pos = Observable(Vector{Point3f}(undef, 3M))
    col = Observable(zeros(Float32, 3M))
    cmap = Observable(colormap)
    crange_fixed = (Float32(colorrange[1]), Float32(colorrange[2]))
    crange = Observable(crange_fixed)
    eds = _unique_edges(mesh)
    edgepos = Observable(Vector{Point3f}(undef, 2length(eds)))
    show_edges = Observable(edges)
    overlay = Observable("")
    infotext = isempty(info) ? _state_info(mesh) : String(info)
    presets = presets_file === nothing ? joinpath(outdir, "initial_conditions.txt") : String(presets_file)
    dirs = mesh_dirs === nothing ? _default_mesh_dirs(outdir) : String.(collect(mesh_dirs))
    setup = something(setup, SimSetup())
    ropts, rparams = mode === :replay ? (run.opts, run.params) : (setup.opts, runner.params)
    nodal = _is_nodal(mesh, snap)
    autorange = something(autorange, nodal)          # φ of the paper model is not in [0, 1]

    v = HydraViewer(fig, nothing, ls, scene, cam, mesh, eds, pos, col, edgepos, show_edges, cmap,
                    crange, Observable(autorange), crange_fixed, overlay, mode, runner,
                    owns_runner, run, nothing, 1, true, nothing, Observable(""), false, false,
                    10.0, 1.0, nothing, nothing, UInt64(0), zeros(FRAME_RING), 0, 0, Float64[], false,
                    UInt64(0), 0, UInt64(0), NaN, 0.0, Dict{Keyboard.Button,Float64}(),
                    zeros(3), 0.0, _home_camera(snap), String(outdir), nothing, "", UInt64(0),
                    false, false, false,
                    Float64(fontsize), nothing, nothing, nothing,
                    setup, Observable(infotext), live_kw, nothing,
                    presets, dirs, nothing, nothing, nothing, snap, Observable(axes), Any[], nothing,
                    nothing, nodal, false, false, nothing, Any[], nothing, nothing, ropts, rparams)
    _fill_geometry!(v, snap)
    _fill_edges!(v, snap, false)
    _add_plots!(v)
    axes && _build_axes!(v, _extent(snap)[3])

    # layout: [setup panel | 3D view | colour bar | run panel], below the 3D view the equations
    # panel (row 2, collapsed while closed), at the bottom the time bar
    v.colorbar = Colorbar(fig[1, 2]; colormap=cmap, limits=crange, label=nodal ? "φ" : "ψ",
                          labelrotation=0, width=14, height=Relative(0.6), tellheight=false,
                          valign=:center)
    _build_panel!(v, fig[1:2, 3])
    v.eq_layout = GridLayout(fig[2, 1:2]; tellwidth=false, halign=:left)
    _build_timebar!(v, fig[3, 1:3])
    with_setup && _build_setup_panel!(v, fig[1:3, 0])
    colgap!(fig.layout, 12)
    v.eq_gap = fig.layout.addedrowgaps[1]
    _update_equations!(v)                            # closed: collapse its row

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
    _start_tex_warmup!()
    return v
end

# First use of LaTeX text compiles MathTeXEngine and Makie's glyph layout of it (~10 s); done on
# a worker thread after the window is up, so the first opening of the equations panel freezes
# the display for a few seconds only (Makie's text plot itself compiles on the main thread).
# The panel waits for this task (`_tex_ready`), so MathTeXEngine is never used by two threads.
const _TEX_WARMUP = Ref{Union{Nothing,Task}}(nothing)

function _start_tex_warmup!()
    _TEX_WARMUP[] === nothing || return
    # without an interactive thread a :default task may run on the GUI thread itself
    Threads.threadpool() === :interactive || return
    _TEX_WARMUP[] = Threads.@spawn :default begin
        try
            s = Makie.LaTeXString(raw"$\dot{V} = \frac{1}{2}\,\mathrm{tr}(\varepsilon_k^2) - " *
                                  raw"\alpha\varphi + D\,\Delta_{S_0}\varphi \in \mathbb{R}^3,\ " *
                                  raw"\bar{E} \leftarrow \Vert x \Vert \geq S_T$")
            Makie.MathTeXEngine.generate_tex_elements(s)
            # Makie internal (as called for a Label); a changed signature only loses the warm-up
            Makie.texelems_and_glyph_collection(s, 15.0f0, (:left, :center),
                                                Makie.Quaternionf(0, 0, 0, 1),
                                                Makie.RGBAf(0, 0, 0, 1), Makie.RGBAf(0, 0, 0, 0),
                                                0.0f0, -1.0f0)
        catch e
            @debug "HydraFast viewer: LaTeX warm-up failed" exception = e
        end
        nothing
    end
    return
end

_tex_ready() = (t = _TEX_WARMUP[]; t === nothing || istaskdone(t))

# The 3D plots of the current mesh (exploded P0 mesh, edges) and the overlay text (added last so
# it is drawn on top).
function _add_plots!(v::HydraViewer)
    M = length(v.mesh.tris)
    faces = [GB.GLTriangleFace(3k - 2, 3k - 1, 3k) for k in 1:M]
    scene = v.scene
    v.meshplot = mesh!(scene, v.pos, faces; color=v.col, colormap=v.colormap,
                       colorrange=v.colorrange, shading=true, diffuse=Vec3f(0.75),
                       specular=Vec3f(0.15), shininess=16f0)
    v.edgeplot = linesegments!(scene, v.edgepos; color=(:black, 0.6), linewidth=0.6,
                               visible=v.show_edges, depth_shift=-1f-4)
    _add_overlay!(v)
    return v
end

# the overlay text: added (again) after any other plot, so it is drawn on top of them
function _add_overlay!(v::HydraViewer)
    scene = v.scene
    v.textplot === nothing || delete!(scene, v.textplot)
    v.textplot = text!(scene, lift(vp -> Point2f(12, Makie.widths(vp)[2] - 10), scene,
                                   scene.viewport);
                       text=v.overlay, space=:pixel, align=(:left, :top), fontsize=v.fontsize,
                       color=:black, overdraw=true)
    return v
end

# Switch the display to another mesh (main thread): new buffers and plots, home camera.
function _set_mesh!(v::HydraViewer, mesh::Mesh, snap::Snapshot)
    for p in (v.meshplot, v.edgeplot, v.textplot)
        p === nothing || delete!(v.scene, p)
    end
    v.textplot = nothing
    M = length(mesh.tris)
    v.mesh = mesh
    v.pos = Observable(Vector{Point3f}(undef, 3M))
    v.col = Observable(zeros(Float32, 3M))
    v.edges = _unique_edges(mesh)
    v.edgepos = Observable(Vector{Point3f}(undef, 2length(v.edges)))
    v.current = nothing
    _fill_geometry!(v, snap)
    _fill_edges!(v, snap, false)
    _add_plots!(v)
    v.home = _home_camera(snap)
    if v.show_axes[]
        _build_axes!(v, _extent(snap)[3]; rescale=false)    # box of the new shape
    else
        foreach(p -> delete!(v.scene, p), v.axplots)        # built when shown again
        empty!(v.axplots)
        v.axbox = nothing
    end
    _reset_view!(v)
    return v
end

function _button(parent, label; kw...)
    return Button(parent; label=label, tellwidth=false, width=Relative(1), kw...)
end

# Buttons side by side in one panel row (equal widths).
function _button_row(g, row, labels::AbstractString...)
    sg = GridLayout(g[row, 1])
    n = length(labels)
    bs = ntuple(i -> _button(sg[1, i], labels[i]), n)
    for i in 1:n
        colsize!(sg, i, Relative(1 / n))
    end
    return bs
end
_button_pair(g, row, l1, l2) = _button_row(g, row, l1, l2)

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
        # the closures read `v.runner` (not a captured runner): a new run replaces it
        bplay, bstep, brun0 = _button_row(g, nextrow(), "Pause", "Step", "Reset")
        v.playbutton = bplay
        v.resetbutton = brun0
        on(bplay.clicks) do _
            send_command!(v.runner, :toggle)
        end
        on(bstep.clicks) do _
            v.runner.paused ? send_command!(v.runner, :step) : _message!(v, "pause first (Space)")
        end
        on(brun0.clicks) do _
            # back to the start of the current run; a paused run stays paused
            _try(v, "reset") do
                reset_run!(v; paused=v.runner.paused)
            end
        end
        Label(g[nextrow(), 1], "speed (simulated time per second)"; halign=:left)
        idx0 = something(findfirst(==(v.runner.rtf), RTF_VALUES), length(RTF_VALUES))
        sl = Slider(g[nextrow(), 1]; range=1:length(RTF_VALUES), startvalue=idx0)
        speedlabel = Label(g[nextrow(), 1], _rtf_text(RTF_VALUES[idx0], v.runner.Δt); halign=:left)
        v.speedlabel = speedlabel
        on(sl.value) do i
            val = RTF_VALUES[i]
            send_command!(v.runner, :rtf, val)
            speedlabel.text[] = _rtf_text(val, v.runner.Δt)
        end
        _build_volume_panel!(v, g, nextrow)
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
    Label(g[nextrow(), 1], "display"; halign=:left, font=:bold)
    tedge = _toggle_row(g, nextrow(), v.show_edges[], "mesh edges (E)")
    _sync!(v.show_edges, tedge.active)
    taxes = _toggle_row(g, nextrow(), v.show_axes[], "3D axes (A)")
    _sync!(v.show_axes, taxes.active)
    on(v.show_axes) do on_
        on_ && v.current !== nothing && _check_axes!(v, _extent(v.current)[3])
    end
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
                _refresh_mesh_menu!(v)      # offer the saved run as a start for new runs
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
    beq, bpdf = _button_pair(g, nextrow(), "Equations", "Equations PDF")
    v.eq_button = beq
    on(beq.clicks) do _
        _try(() -> show_equations!(v, !v.eq_open), v, "equations")
    end
    on(bpdf.clicks) do _
        _try(() -> open_equations_pdf(v), v, "equations PDF")
    end
    help = v.mode === :live ?
        "mouse: drag rotate, right-drag pan, wheel zoom\n←/→ azimuth, ↑/↓ elevation, +/− zoom\nR reset view, Space pause, S step\nE edges, A axes, P screenshot" :
        "mouse: drag rotate, right-drag pan, wheel zoom\n←/→ azimuth, ↑/↓ elevation, +/− zoom\nR reset view, Space play/stop\nE edges, A axes, P screenshot"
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
    Label(g[1, 3], v.slider_label; halign=:left, width=340)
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

# ---------------------------------------------------------------------------------------------
# setup panel (live mode, left column): new run, initial ψ builder, model constants

const SETUP_FONTSIZE = 12
const SETUP_LABEL_W = 60
const SETUP_FIELD_W = 82
const SETUP_FULL_W = 2SETUP_FIELD_W + SETUP_LABEL_W + 12       # spans columns 2:4
const SETUP_PAD = (5, 5, 3, 3)
const CONST_NAMES = (:η, :κ0, :κ1, :σ0, :α, :β)
# constant fields of the panel (Params field => label): legacy models, paper model (the
# constants of `params_text(p, opts)`)
const LEGACY_CONSTS = Pair{Symbol,String}[n => string(n) for n in CONST_NAMES]
const PAPER_CONSTS = Pair{Symbol,String}[:η => "η", :α => "α", :β => "β", :E0 => "E0",
                                         :Emin => "Emin", :kp => "κ", :D => "D", :w0 => "w0",
                                         :Π => "Π", :u => "u", :γ => "γ", :ST => "ST",
                                         :Vreset => "Vreset"]
_const_fields(o::Options) = o.model === :paper ? PAPER_CONSTS : LEGACY_CONSTS
const MODEL_MENU = [("repo (Hydra_General)", "repo"),
                    ("repo, mesh-independent", "repo-density"),
                    ("collaborator's version", "collaborator"), ("paper (Suppl. Text)", "paper")]
# the paper's scheme and the collaborator's V0-first order are explicit Euler only
_integrator_options(o::Options) = (o.model === :paper || o.v0_first) ? ["euler"] :
                                  ["euler", "heun", "trbdf2"]
_source_options(o::Options) = o.model === :paper ? ["n/a"] : ["legacy", "density"]
# target volume ("V(t)" menu): the paper model's osmotic swelling with rupture, or a prescribed
# target volume (`volume_model = :schedule`: start V, constant or sawtooth with V0 growth, the
# run panel's V0 slider); the legacy models have only the latter
const VMODEL_OSMOTIC = "osmotic"
const VMODEL_FIXED = "fixed V0"
_vmodel_options(o::Options) = o.model === :paper ? [VMODEL_OSMOTIC, VMODEL_FIXED] : [VMODEL_FIXED]
_vmodel_label(o::Options) = HydraFast.osmotic(o) ? VMODEL_OSMOTIC : VMODEL_FIXED
# "start V" field: 6 digits (the paper preset's 1.1³ = 1.3310000000000004 shows as 1.331); a
# field still showing the value of the model choice / run gives that value exactly
_fmt_startV(f::Real) = _fmt_num(round(Float64(f); sigdigits=6))
function _startV_from_ui(ui)
    t = _text(ui.startV)
    t == _fmt_startV(ui.V0factor) && return ui.V0factor
    f = tryparse(Float64, t)
    (f === nothing || !isfinite(f) || f <= 0) &&
        throw(ArgumentError("start V: `$t` is not a positive number (a multiple of V(reference))"))
    return f
end
# stretch of a sphere whose volume is `f` × that of the reference
_lambda_text(f) = (isfinite(f) && f > 0) ? @sprintf("× V(ref) · λ = %.4g", cbrt(f)) : "× V(ref)"
const PERTURBATION_MENU = [("none", :none), ("random noise", :noise),
                           ("Gaussian bump at (θ0, φ0)", :bump), ("cap around (θ0, φ0)", :cap),
                           ("Legendre P_mode(cos θ)", :legendre),
                           ("azimuthal sinᵐθ·cos(m(φ−φ0))", :azimuthal)]

_fmt_num(x::Real) = (y = Float64(x); isinteger(y) && abs(y) < 1e15 ? string(Int(y)) : string(y))
_fmt_count(n::Integer) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => " ")
_short_path(p) = basename(dirname(p)) * "/" * basename(p)

# Mesh menu: icospheres, then the .off/.jld2 files of `mesh_dirs`, plus the current setup's file
# if it is none of these. Entries are (label, spec) with spec as in `SimSetup.mesh`.
function _mesh_options(v::HydraViewer)
    opts = Tuple{String,String}[("icosphere $k · $(_fmt_count(10 * 4^k + 2)) nodes", "icosphere $k")
                                for k in 1:6]
    for d in v.mesh_dirs
        isdir(d) || continue
        for f in sort(readdir(d))
            lowercase(splitext(f)[2]) in (".off", ".jld2") || continue
            p = joinpath(d, f)
            push!(opts, (_short_path(p), p))
        end
    end
    cur = v.setup.mesh
    if !any(o -> o[2] == cur, opts) && isfile(cur)
        pushfirst!(opts, (_short_path(cur), cur))
    end
    return opts
end

function _refresh_mesh_menu!(v::HydraViewer)
    v.sui === nothing && return
    path = _text(v.sui.mesh_path)              # new options re-select an entry: keep the path
    v.sui.mesh_menu.options[] = _mesh_options(v)
    Makie.unsafe_set!(v.sui.mesh_path, path)
    return
end

# ψ menu: built-ins, presets from the preset file, ψ stored in the mesh file. Entries are
# (label, text for the formula field).
function _psi_options(v::HydraViewer)
    opts = Tuple{String,String}[(n, f) for (n, f) in PSI_BUILTINS]
    presets = try
        read_psi_presets(v.presets_file)
    catch e
        _message!(v, "preset file: " * first(split(sprint(showerror, e), '\n')))
        Pair{String,String}[]
    end
    for (n, f) in presets
        push!(opts, ("$n (saved)", f))
    end
    push!(opts, ("ψ stored in the mesh file", "file"))
    return opts
end

_slabel(pos, text) = Label(pos, text; halign=:left, fontsize=SETUP_FONTSIZE, tellwidth=false)
_stitle(pos, text) = Label(pos, text; halign=:left, font=:bold, fontsize=14, tellwidth=false)

function _smenu(pos, options, default; width=SETUP_FULL_W)
    labels = [o isa Tuple ? o[1] : o for o in options]
    d = default in labels ? default : labels[1]
    return Menu(pos; options=options, default=d, fontsize=SETUP_FONTSIZE, width=width,
                halign=:left, textpadding=SETUP_PAD, prompt="(typed formula)")
end

_stextbox(pos, text; width=SETUP_FIELD_W, kw...) =
    Textbox(pos; stored_string=String(text), width=width, fontsize=SETUP_FONTSIZE, halign=:left,
            textpadding=SETUP_PAD, kw...)

_sbutton(pos, label) = Button(pos; label=label, fontsize=SETUP_FONTSIZE, tellwidth=false,
                              width=Relative(1), padding=(6, 6, 4, 4))

function _build_setup_panel!(v::HydraViewer, pos)
    s = v.setup
    o0 = s.opts
    paper0 = o0.model === :paper
    g = GridLayout(pos; tellheight=false, valign=:top, width=2SETUP_LABEL_W + 2SETUP_FIELD_W + 18)
    row = Ref(0)
    nextrow() = (row[] += 1)
    # --- new run ---
    _stitle(g[nextrow(), 1:4], "New run")
    r = nextrow()
    _slabel(g[r, 1], "model")
    km = findfirst(o -> o[2] == model_name(o0), MODEL_MENU)
    modmenu = _smenu(g[r, 2:4], MODEL_MENU, MODEL_MENU[km][1])
    r = nextrow()
    _slabel(g[r, 1], "mesh")
    mopts = _mesh_options(v)
    k = findfirst(o -> o[2] == s.mesh, mopts)
    mmenu = _smenu(g[r, 2:4], mopts, k === nothing ? mopts[1][1] : mopts[k][1])
    mpath = Textbox(g[nextrow(), 1:4]; placeholder="or a file path (.off, .jld2)",
                    width=SETUP_FULL_W + SETUP_LABEL_W + 6, fontsize=SETUP_FONTSIZE,
                    halign=:left, textpadding=SETUP_PAD)
    if k === nothing && !occursin(r"^\s*icosphere"i, s.mesh)
        Makie.unsafe_set!(mpath, s.mesh)
    end
    on(_ -> Makie.unsafe_set!(mpath, ""), mmenu.i_selected)      # a menu pick replaces a typed path
    # initial ψ: menu entries fill the formula field; the field is what is used
    popts = _psi_options(v)
    b = findfirst(p -> p.first == lowercase(strip(s.psi)), PSI_BUILTINS)
    formula0 = b === nothing ? s.psi : PSI_BUILTINS[b].second
    kp = findfirst(o -> o[2] == formula0, popts)
    r = nextrow()
    plabel = _slabel(g[r, 1], paper0 ? "initial φ" : "initial ψ")
    pmenu = _smenu(g[r, 2:4], popts, kp === nothing ? "" : popts[kp][1])
    kp === nothing && (pmenu.i_selected[] = 0)                  # typed formula: no entry
    r = nextrow()
    _slabel(g[r, 1], "formula")
    ftb = _stextbox(g[r, 2:4], formula0; width=SETUP_FULL_W)
    on(pmenu.selection) do txt
        txt === nothing || Makie.unsafe_set!(ftb, txt)
    end
    r = nextrow()
    pname = Textbox(g[r, 1:2]; placeholder="name for the formula",
                    width=SETUP_LABEL_W + SETUP_FIELD_W + 6, fontsize=SETUP_FONTSIZE,
                    halign=:left, textpadding=SETUP_PAD)
    bsave = _sbutton(g[r, 3:4], "Save formula")
    r = nextrow()
    _slabel(g[r, 1], "Δt")
    dttb = _stextbox(g[r, 2], _fmt_num(s.dt); validator=Float64)
    _slabel(g[r, 3], "V0 growth")
    v0tb = _stextbox(g[r, 4], _fmt_num(s.V0grad); validator=Float64)
    r = nextrow()
    _slabel(g[r, 1], "V0 amp.")
    amptb = _stextbox(g[r, 2], _fmt_num(s.V0amp); validator=Float64)
    _slabel(g[r, 3:4], "sawtooth: rest → rest + amp")
    r = nextrow()
    _slabel(g[r, 1], "start V")
    svtb = _stextbox(g[r, 2], _fmt_startV(s.V0factor); validator=Float64)
    lamlabel = _slabel(g[r, 3:4], _lambda_text(s.V0factor))
    r = nextrow()
    _slabel(g[r, 1], "integrator")
    imenu = _smenu(g[r, 2], _integrator_options(o0), string(o0.integrator); width=SETUP_FIELD_W)
    _slabel(g[r, 3], "adaptive")
    ad = Toggle(g[r, 4]; active=o0.adaptive, halign=:left)
    r = nextrow()
    _slabel(g[r, 1], "Newton")
    nmenu = _smenu(g[r, 2], ["chord", "full"], string(o0.newton); width=SETUP_FIELD_W)
    _slabel(g[r, 3], "volume")
    vmenu = _smenu(g[r, 4], ["penalty", "constraint"], string(o0.volume); width=SETUP_FIELD_W)
    r = nextrow()
    _slabel(g[r, 1], "ψ source")
    smenu = _smenu(g[r, 2], _source_options(o0), paper0 ? "n/a" : string(o0.source);
                   width=SETUP_FIELD_W)
    _slabel(g[r, 3], "V(t)")
    vmmenu = _smenu(g[r, 4], _vmodel_options(o0), _vmodel_label(o0); width=SETUP_FIELD_W)
    r = nextrow()
    bstart = _sbutton(g[r, 1:4], "Start new run")
    Label(g[nextrow(), 1:4], v.info; halign=:left, fontsize=11, color=:gray30, tellwidth=false,
          word_wrap=true)
    # --- initial ψ builder ---
    _stitle(g[nextrow(), 1:4], "Initial ψ: level + perturbation")
    r = nextrow()
    _slabel(g[r, 1], "level")
    blevel = _stextbox(g[r, 2], "0.5"; validator=Float64)
    _slabel(g[r, 3], "amplitude")
    bamp = _stextbox(g[r, 4], "0.1"; validator=Float64)
    r = nextrow()
    _slabel(g[r, 1], "perturb.")
    bkind = _smenu(g[r, 2:4], PERTURBATION_MENU, "Gaussian bump at (θ0, φ0)")
    r = nextrow()
    _slabel(g[r, 1], "θ0 (°)")
    btheta = _stextbox(g[r, 2], "0"; validator=Float64)
    _slabel(g[r, 3], "φ0 (°)")
    bphi = _stextbox(g[r, 4], "0"; validator=Float64)
    r = nextrow()
    _slabel(g[r, 1], "width (°)")
    bwidth = _stextbox(g[r, 2], "30"; validator=Float64)
    _slabel(g[r, 3], "mode")
    bmode = _stextbox(g[r, 4], "2"; validator=Int)
    buse = _sbutton(g[nextrow(), 1:4], "→ formula (shown on the shape)")
    # --- model constants (fields of the chosen model, built by `_build_consts!`) ---
    _stitle(g[nextrow(), 1:4], "Model constants")
    cg = GridLayout(g[nextrow(), 1:4])
    bapply = _sbutton(g[nextrow(), 1:4], "Apply to the running simulation")
    Label(g[nextrow(), 1:4],
          "formula: θ, φ, x, y, z, r, π; + − * / ^, comparisons,\na ? b : c, sin, exp, min, clamp, rand, …";
          halign=:left, justification=:left, fontsize=10, color=:gray40, tellwidth=false)
    colsize!(g, 1, Fixed(SETUP_LABEL_W))
    colsize!(g, 3, Fixed(SETUP_LABEL_W))
    colgap!(g, 6)
    rowgap!(g, 5)
    ui = _SetupUI(modmenu, mmenu, mpath, plabel, pmenu, ftb, pname, bsave, dttb, v0tb, amptb,
                  imenu, ad, nmenu, vmenu, smenu, vmmenu, svtb, lamlabel, bstart, blevel, bamp, bkind,
                  btheta, bphi, bwidth, bmode, buse, cg, Pair{Symbol,String}[], Textbox[], Any[],
                  bapply, o0, s.params, s.V0factor, "", "", false)
    v.sui = ui
    _build_consts!(v, _const_fields(o0), s.params)
    on(modmenu.selection) do name
        (name === nothing || ui.updating) && return
        _try(() -> _choose_model!(v, name), v, "model")
    end
    on(vmmenu.selection) do name
        (name === nothing || ui.updating) && return
        _try(() -> _choose_vmodel!(v, name), v, "V(t)")
    end
    on(svtb.displayed_string) do _
        ui.updating && return
        f = tryparse(Float64, _text(svtb))
        ui.lambda.text[] = _lambda_text(something(f, NaN))
        # the paper model's automatic start φ follows the stretch (a typed formula is kept)
        if f !== nothing && isfinite(f) && f > 0 && ui.mopts.model === :paper &&
           !isempty(ui.auto_formula) && _text(ui.formula) == ui.auto_formula
            p = try
                _consts_from_ui(v, ui.base)          # κ, α of the panel …
            catch
                ui.base                              # … unless a field is being edited
            end
            _set_auto_formula!(v, p, f)
        end
    end
    on(bsave.clicks) do _
        _try(v, "save formula") do
            name = _text(pname)
            save_psi_preset(v.presets_file, name, _text(ftb))
            pmenu.options[] = _psi_options(v)
            _message!(v, "saved formula `$name` to $(v.presets_file)")
        end
    end
    on(buse.clicks) do _
        _try(v, "ψ builder") do
            f = psi_ic_formula(; level=_number(blevel, "level"), amplitude=_number(bamp, "amplitude"),
                               kind=something(bkind.selection[], :none),
                               theta0=_number(btheta, "θ0"), phi0=_number(bphi, "φ0"),
                               width=_number(bwidth, "width"), mode=_integer(bmode, "mode"),
                               clamp=true)
            psi_formula(f)
            pmenu.i_selected[] = 0
            Makie.unsafe_set!(ftb, f)            # → preview of the new start state
        end
    end
    on(bapply.clicks) do _
        _try(v, "model constants") do
            if !_panel_matches_run(v)
                _message!(v, "the panel shows the constants of the $(model_name(ui.mopts)) model, " *
                             "the simulation runs the $(model_name(v.setup.opts)) model: use Start new run")
                return
            end
            p = _consts_from_ui(v, v.runner.params)
            if restart_pending(v)
                _message!(v, "a new run is being prepared: apply the constants once it runs")
            elseif send_command!(v.runner, :params, p)
                _update_equations!(v, v.setup.opts, p)
                _message!(v, "model constants applied from the next step on")
            else
                _message!(v, "the simulation has stopped: Reset or Start new run use these constants")
            end
        end
    end
    on(bstart.clicks) do _
        _try(v, "new run") do
            restart!(v, _setup_from_ui(v))
        end
    end
    # a new initial condition (ψ menu, formula + Enter, ψ builder) is shown at once as the start
    # of a paused run; Play runs it
    on(ftb.stored_string) do _
        ui.updating || _preview_start!(v)
    end
    return g
end

_text(tb::Textbox) = String(strip(something(tb.displayed_string[], "")))

function _number(tb::Textbox, what)
    t = _text(tb)
    x = tryparse(Float64, t)
    (x === nothing || !isfinite(x)) && throw(ArgumentError("$what: `$t` is not a number"))
    return x
end

function _integer(tb::Textbox, what)
    t = _text(tb)
    x = tryparse(Int, t)
    x === nothing && throw(ArgumentError("$what: `$t` is not an integer"))
    return x
end

# Constants from the panel's fields; constants without a field keep their value from `base`.
function _consts_from_ui(v::HydraViewer, base::Params)
    ui = v.sui
    vals = Dict{Symbol,Float64}(k => getfield(base, k) for k in fieldnames(Params))
    for (i, (k, label)) in enumerate(ui.cnames)
        t = _text(ui.consts[i])
        x = tryparse(Float64, t)
        if x === nothing || !HydraFast._param_value_ok(k, x)
            hint = k === :ST ? " (Inf: no ruptures)" : k === :Vreset ? " (NaN: start volume)" : ""
            throw(ArgumentError("$label: `$t` is not a number$hint"))
        end
        vals[k] = x
    end
    return Params(; vals...)
end

function _show_consts!(v::HydraViewer, p::Params)
    v.sui === nothing && return
    for (i, (k, _)) in enumerate(v.sui.cnames)
        Makie.unsafe_set!(v.sui.consts[i], _fmt_num(getfield(p, k)))
    end
    return
end

# The constant fields `fields` (label + text field each, two per row) showing `p`; rebuilt only
# when the set changes.
function _build_consts!(v::HydraViewer, fields::Vector{Pair{Symbol,String}}, p::Params)
    ui = v.sui
    if ui.cnames != fields
        foreach(delete!, ui.cblocks)
        empty!(ui.cblocks)
        empty!(ui.consts)
        cg = ui.cgrid
        for (i, (k, label)) in enumerate(fields)
            r, c = cld(i, 2), isodd(i) ? 1 : 3
            push!(ui.cblocks, _slabel(cg[r, c], label))
            tb = _stextbox(cg[r, c+1], _fmt_num(getfield(p, k)); validator=Float64)
            push!(ui.cblocks, tb)
            push!(ui.consts, tb)
        end
        trim!(cg)                            # rows of a longer previous set
        colsize!(cg, 1, Fixed(SETUP_LABEL_W))
        colsize!(cg, 3, Fixed(SETUP_LABEL_W))
        colgap!(cg, 6)
        rowgap!(cg, 5)
        ui.cnames = copy(fields)
    end
    _show_consts!(v, p)
    return
end

# true if the panel's constant fields are those of the running model (paper or legacy set)
_panel_matches_run(v::HydraViewer) =
    v.sui === nothing || _const_fields(v.sui.mopts) === _const_fields(v.setup.opts)

_is_builtin_text(f::AbstractString) =
    !isempty(f) && (HydraFast._builtin_name(f) !== nothing || any(p -> p.second == f, PSI_BUILTINS))

# Options of a menu (kept if unchanged) and its selection: `select`, else the current one if
# still offered, else the first option.
function _set_options!(m::Menu, options::Vector{String}, select)
    m.options[] == options || (m.options[] = options)
    want = something(select, m.selection[], options[1])
    i = something(findfirst(==(want), options), 1)
    m.i_selected[] == i || (m.i_selected[] = i)
    return
end

# Panel widgets for the model of `o` with constants `p`: model menu, integrator and source menus,
# ψ/φ label and formula, constant fields. Sends nothing. `integrator`: entry to select (nothing:
# keep the current one if the model allows it).
function _set_panel_model!(v::HydraViewer, o::Options, p::Params; integrator=nothing)
    ui = v.sui
    paper = o.model === :paper
    ui.mopts = o
    ui.updating = true
    try
        k = findfirst(m -> m[2] == model_name(o), MODEL_MENU)
        ui.model.i_selected[] == k || (ui.model.i_selected[] = k)
        _set_options!(ui.integrator, _integrator_options(o), integrator)
        _set_options!(ui.source, _source_options(o), paper ? "n/a" : string(o.source))
        _set_options!(ui.vmodel, _vmodel_options(o), _vmodel_label(o))
    finally
        ui.updating = false
    end
    ui.psi_label.text[] = paper ? "initial φ" : "initial ψ"
    _build_consts!(v, _const_fields(o), p)
    _adjust_formula!(v, paper, p, ui.V0factor)
    return
end

# The paper model's φ is ~0.04, far from the built-in conditions (0/1): a built-in in the formula
# field becomes the steady φ of the start stretch plus noise; leaving the paper model restores it.
# A typed formula is kept.
function _adjust_formula!(v::HydraViewer, paper::Bool, p::Params, V0factor::Float64)
    _quietly(() -> _adjust_formula_now!(v, paper, p, V0factor), v.sui)
    return
end

function _adjust_formula_now!(v::HydraViewer, paper::Bool, p::Params, V0factor::Float64)
    ui = v.sui
    f = _text(ui.formula)
    if paper
        _is_builtin_text(f) || return
        ui.saved_formula = f
        _set_auto_formula!(v, p, V0factor)
    elseif !isempty(ui.auto_formula) && f == ui.auto_formula
        f0 = ui.saved_formula
        k = findfirst(o -> o[2] == f0, ui.psi_menu.options[])
        ui.psi_menu.i_selected[] = something(k, 0)
        Makie.unsafe_set!(ui.formula, f0)
        ui.auto_formula = ""
    end
    return
end

# Formula field: the steady φ of a sphere with `V0factor` × the reference volume plus noise.
function _set_auto_formula!(v::HydraViewer, p::Params, V0factor::Float64)
    ui = v.sui
    φs = round(paper_uniform_phi(p, cbrt(V0factor)); sigdigits=3)
    ui.auto_formula = "$(φs) + 0.005*rand()"
    _quietly(ui) do
        ui.psi_menu.i_selected[] = 0
        Makie.unsafe_set!(ui.formula, ui.auto_formula)
    end
    return
end

# run `f` with `ui.updating` set: fields filled by code start no preview
function _quietly(f, ui::_SetupUI)
    old = ui.updating
    ui.updating = true
    try
        f()
    finally
        ui.updating = old
    end
    return
end

# New initial condition: the panel's setup as a paused run, so the shape shows its start state
# (Play runs it). Nothing happens while a new run is being prepared.
function _preview_start!(v::HydraViewer)
    if restart_pending(v)
        _message!(v, "a new run is being prepared: set the initial condition once it is shown")
        return
    end
    _try(v, "initial condition") do
        restart!(v, _setup_from_ui(v); paused=true)
    end
    return
end

# "start V" field (and its λ label) showing `f` (sends nothing)
function _show_startV!(v::HydraViewer, f::Float64)
    ui = v.sui
    was = ui.updating
    ui.updating = true
    try
        Makie.unsafe_set!(ui.startV, _fmt_startV(f))
    finally
        ui.updating = was
    end
    ui.lambda.text[] = _lambda_text(f)
    return
end

# "V(t)" menu: osmotic swelling (the paper preset's `volume_model = :auto`) or a prescribed
# target volume (`:schedule`) for the next run.
function _choose_vmodel!(v::HydraViewer, name::AbstractString)
    ui = v.sui
    o = ui.mopts
    vm = name == VMODEL_OSMOTIC ? :auto : :schedule
    o.volume_model === vm && return
    ui.mopts = Options(o; volume_model=vm)
    _message!(v, vm === :auto ?
        "V(t) osmotic: swelling with rupture from start V, for \"Start new run\"" :
        "V(t) fixed V0: target volume = start V (V0 growth > 0: sawtooth, run panel: V0 slider), " *
        "no osmosis, no rupture, for \"Start new run\"")
    return
end

# Model menu: the preset's constants, V0 growth, model options and start volume for the next run.
function _choose_model!(v::HydraViewer, name::AbstractString)
    ui = v.sui
    pre = MODEL_PRESETS[name]
    ui.base = pre.params
    ui.V0factor = pre.V0factor
    _show_startV!(v, pre.V0factor)
    _set_panel_model!(v, pre.opts, pre.params)
    Makie.unsafe_set!(ui.V0grad, _fmt_num(pre.V0grad))
    note = ""
    if pre.opts.model !== :paper && ui.adaptive.active[] && ui.integrator.selection[] != "trbdf2"
        ui.adaptive.active[] = false         # legacy adaptive Δt needs TR-BDF2
        note = " (adaptive Δt off: needs trbdf2 here)"
    end
    _message!(v, "model $name: constants, V0 growth and options set for \"Start new run\"" * note)
    return
end

# The panel follows the run that just started (model, constants, start volume).
function _sync_model_ui!(v::HydraViewer, p::Params)
    ui = v.sui
    ui === nothing && return
    s = v.setup
    ui.base = s.params
    ui.V0factor = s.V0factor
    _show_startV!(v, s.V0factor)
    _set_panel_model!(v, s.opts, p; integrator=string(s.opts.integrator))
    # adaptive Δt with the integrator (an adaptive toggle left on beside a run's Euler would make
    # the next panel setup invalid)
    _quietly(() -> ui.adaptive.active[] == s.opts.adaptive || (ui.adaptive.active[] = s.opts.adaptive), ui)
    return
end

# The SimSetup described by the panel's widgets.
function _setup_from_ui(v::HydraViewer)
    ui = v.sui
    ui === nothing && error("no setup panel")
    path = _text(ui.mesh_path)
    mesh = isempty(path) ? ui.mesh_menu.selection[] : path
    mesh === nothing && throw(ArgumentError("choose a mesh"))
    psi = _text(ui.formula)
    isempty(psi) && throw(ArgumentError("give an initial ψ (formula, built-in name or `file`)"))
    b = findfirst(p -> p.second == psi, PSI_BUILTINS)
    b === nothing || (psi = PSI_BUILTINS[b].first)       # built-in: use it by name
    sel(m) = Symbol(something(m.selection[], "?"))
    shape = v.vui === nothing ? v.setup.opts.shape : v.vui.sphere.active[] ? :sphere : :free
    mo = ui.mopts
    paper = mo.model === :paper
    opts = Options(v.setup.opts; model=mo.model, volume_model=mo.volume_model,
                   v0_first=mo.v0_first, volume_formula=mo.volume_formula,
                   source=paper ? mo.source : sel(ui.source),
                   integrator=(paper || mo.v0_first) ? :euler : sel(ui.integrator),
                   adaptive=ui.adaptive.active[], newton=sel(ui.newton), volume=sel(ui.volume),
                   shape=shape)
    return SimSetup(mesh=mesh, psi=psi, dt=_number(ui.dt, "Δt"),
                    V0grad=_number(ui.V0grad, "V0 growth"), params=_consts_from_ui(v, ui.base),
                    opts=opts, V0factor=_startV_from_ui(ui),
                    V0amp=_number(ui.V0amp, "V0 amplitude"))
end

# true while a text field or a menu of the setup panel has the keyboard
function _setup_has_focus(v::HydraViewer)
    v.vui === nothing || !v.vui.amp.focused[] || return true      # run panel's amplitude field
    ui = v.sui
    ui === nothing && return false
    for tb in (ui.mesh_path, ui.formula, ui.preset_name, ui.dt, ui.V0grad, ui.V0amp, ui.startV,
               ui.b_level, ui.b_amp, ui.b_theta, ui.b_phi, ui.b_width, ui.b_mode)
        tb.focused[] && return true
    end
    any(tb -> tb.focused[], ui.consts) && return true
    for m in (ui.model, ui.mesh_menu, ui.psi_menu, ui.integrator, ui.newton, ui.volume, ui.source,
              ui.vmodel, ui.b_kind)
        m.is_open[] && return true
    end
    return false
end

# ---------------------------------------------------------------------------------------------
# target volume while running (run panel, live mode)

const VOL_FACTORS = collect(0.5:0.05:3.0)      # V0 / volume of the reference configuration
const GROWTH_VALUES = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

function _build_volume_panel!(v::HydraViewer, g, nextrow)
    Label(g[nextrow(), 1], "target volume V0"; halign=:left, font=:bold)
    tosc = _toggle_row(g, nextrow(), false, "oscillating V0 (sawtooth)")
    sV0 = Slider(g[nextrow(), 1]; range=1:length(VOL_FACTORS), startvalue=findfirst(==(1.5), VOL_FACTORS))
    lV0 = Label(g[nextrow(), 1], ""; halign=:left, fontsize=12)
    srate = Slider(g[nextrow(), 1]; range=1:length(GROWTH_VALUES), startvalue=4)
    lrate = Label(g[nextrow(), 1], ""; halign=:left, fontsize=12)
    # sawtooth amplitude: typed, so that any (large) value can be given; Enter applies it
    sg = GridLayout(g[nextrow(), 1])
    Label(sg[1, 1], "amplitude"; halign=:left, fontsize=12)
    tamp = Textbox(sg[1, 2]; stored_string="0.5", validator=Float64, width=70, fontsize=12,
                   halign=:left, textpadding=(4, 4, 2, 2))
    lamp = Label(sg[1, 3], ""; halign=:left, fontsize=12, tellwidth=false)
    colsize!(sg, 1, Auto())
    colsize!(sg, 2, Auto())
    Label(g[nextrow(), 1], "shape"; halign=:left, font=:bold)
    tsph = _toggle_row(g, nextrow(), false, "spherical (nodes on a sphere)")
    v.vui = ui = _VolumeUI(tosc, sV0, lV0, srate, lrate, tamp, lamp, tsph, 1.0, NaN,
                           GROWTH_VALUES[4], 0.5, false)
    _sync_volume_ui!(v)
    on(_ -> _send_volume!(v), tosc.active)
    on(sV0.value) do i
        ui.updating || (ui.V0val = VOL_FACTORS[i] * ui.vref)
        _send_volume!(v)
    end
    on(srate.value) do i
        ui.updating || (ui.gval = GROWTH_VALUES[i])
        _send_volume!(v)
    end
    on(tamp.stored_string) do txt
        ui.updating && return
        a = tryparse(Float64, String(strip(something(txt, ""))))
        if a === nothing || !isfinite(a) || a <= 0
            _message!(v, "amplitude: give a positive number")
            Makie.unsafe_set!(tamp, _fmt_num(ui.aval))   # back to the value in use
            return
        end
        a == ui.aval && return
        ui.aval = a
        # only a running sawtooth gets the new threshold (a constant or osmotic V is left alone)
        if ui.osc.active[] && !(v.runner !== nothing && HydraFast.osmotic(v.runner.state.opts))
            _send_volume!(v)
        else
            _volume_labels!(v)
        end
    end
    on(tsph.active) do on_
        ui.updating && return
        if restart_pending(v)
            _message!(v, "a new run is being prepared: the shape setting applies to it")
        elseif send_command!(v.runner, :shape, on_ ? :sphere : :free)
            _message!(v, on_ ? "spherical shape from the next step on" : "free shape from the next step on")
        else
            _message!(v, "the simulation has stopped: Reset or Start new run use this setting")
        end
    end
    return
end

function _volume_labels!(v::HydraViewer)
    ui = v.vui
    ui === nothing && return
    f = ui.V0val / ui.vref
    osc = ui.osc.active[]
    if v.runner !== nothing && HydraFast.osmotic(v.runner.state.opts)
        # osmotic volume: a :volume command sets V once, the swelling goes on from there
        ui.V0label.text[] = @sprintf("osmotic V: slider sets V = %.4g (%.2f × V(ref)) once",
                                     ui.V0val, f)
        ui.ratelabel.text[] = "growth: not used (osmotic V(t))"
        ui.ampnote.text[] = "not used"
        return
    end
    ui.V0label.text[] = @sprintf("%s V0 = %.4g  (%.2f × V(ref))", osc ? "rest" : "constant",
                                 ui.V0val, f)
    g = ui.gval
    a = ui.aval
    ui.ratelabel.text[] = osc ?
        @sprintf("growth %g /t, +%.4g then reset: cycle %.3g t", g, a, a / g) :
        @sprintf("growth %g /t (when oscillating)", g)
    ui.ampnote.text[] = @sprintf("= %.3g × V(ref)", a / ui.vref)
    return
end

# widgets follow the runner's schedule (start, new run); sends nothing
function _sync_volume_ui!(v::HydraViewer)
    ui = v.vui
    ui === nothing && return
    r = v.runner
    ui.vref = HydraFast.reference_target_volume(r.state.mesh, r.state.opts) / 1.5
    sch = r.schedule
    ui.V0val = sch.V0rest
    sch.V0grad > 0 && (ui.gval = sch.V0grad)
    amp = sch.V0thresh - sch.V0rest
    sch.V0grad > 0 && isfinite(amp) && amp > 0 && (ui.aval = round(amp; sigdigits=12))
    ui.updating = true
    try
        Makie.unsafe_set!(ui.amp, _fmt_num(ui.aval))
        ui.sphere.active[] = r.state.opts.shape === :sphere
        ui.osc.active[] = sch.V0grad > 0
        set_close_to!(ui.V0, argmin(abs.(VOL_FACTORS .* ui.vref .- sch.V0rest)))
        sch.V0grad > 0 && set_close_to!(ui.rate, argmin(abs.(GROWTH_VALUES .- sch.V0grad)))
    finally
        ui.updating = false
    end
    _volume_labels!(v)
    return
end

function _send_volume!(v::HydraViewer)
    ui = v.vui
    (ui === nothing || ui.updating) && return
    if restart_pending(v)                # the widgets follow the new run once it starts
        _message!(v, "a new run is being prepared: set the volume once it runs")
        return
    end
    g = ui.osc.active[] ? ui.gval : 0.0
    send_command!(v.runner, :volume, VolumeSchedule(ui.V0val; V0grad=g, V0thresh=ui.V0val + ui.aval)) ||
        _message!(v, "the simulation has stopped: use Reset or Start new run")
    _volume_labels!(v)
    return
end

# ---------------------------------------------------------------------------------------------
# new runs (setup panel, Reset)

"""
    restart!(v::HydraViewer, setup::SimSetup; paused=false) -> v

Start a new live run from `setup` in this window (what "Start new run" does). Returns at once:
the state is built in a background task while the current run continues; then the current run
is stopped, the new one is started (with the viewer's `record_every`, `steps_per_publish`,
`max_steps`, `t_end`, `callback` and the current speed) and the window switches to its mesh.
[`restart_pending`](@ref) is `true` until then. An invalid setup is reported in the window (and
logged) and the current run keeps going. A runner passed to `viewer(runner)` is stopped too.
"""
function restart!(v::HydraViewer, setup::SimSetup; paused::Bool=false)
    _begin_restart!(v, setup, () -> build_state(setup), paused)
    _message!(v, "preparing the new run ($(setup.mesh)) …")
    return v
end

"""
    reset_run!(v::HydraViewer; paused=false) -> v

Start the current run again from its first snapshot (positions, ψ, t), with the current
options, Δt and target-volume settings, the model constants of the setup panel (those of the
run without a panel, or if the panel shows the constants of another model) and the shape
toggle; what "Reset" does, see [`restart!`](@ref). Paper model: nodal φ, and with the osmotic
volume the first snapshot's volume and solute content (the volume after a rupture as in the
run).
"""
function reset_run!(v::HydraViewer; paused::Bool=false)
    s0 = v.snap0
    s0 === nothing && error("no initial snapshot")
    r = v.runner
    mesh, opts, sched, Δt = r.state.mesh, r.state.opts, r.schedule, r.Δt
    params = _panel_matches_run(v) && v.sui !== nothing ? _consts_from_ui(v, r.params) : r.params
    v.vui === nothing || (opts = Options(opts; shape=v.vui.sphere.active[] ? :sphere : :free))
    info = v.info[]
    paper = opts.model === :paper
    V0 = HydraFast.osmotic(opts) ? s0.V0 : sched.V0rest
    Vr0 = paper ? r.state.paper.Vreset0 : NaN        # set when the state was built, never changed
    builder = function ()
        st = SimState(mesh, s0.x, s0.ψ; params=params, opts=opts, V0=V0, t=s0.t)
        if paper
            isnan(s0.S) || (st.paper.S = s0.S)
            st.paper.Vreset0 = Vr0
            # pressure of the start state: 0 for a new state (as `SimState`), the snapshot's for
            # a continued run (as `build_state`)
            s0.step == 0 || isnan(s0.p) || (st.p = s0.p)
        end
        return (state=st, dt=Δt, schedule=sched, info=info)
    end
    _begin_restart!(v, v.setup, builder, paused)
    _message!(v, "restarting from t = $(s0.t) …")
    return v
end

function _begin_restart!(v::HydraViewer, setup::SimSetup, builder, paused::Bool)
    v.mode === :live || error("needs a live viewer")
    v.closed && error("the viewer is closed")
    v.restart === nothing || error("a new run is already being prepared")
    task = Threads.@spawn :default builder()
    v.restart = _Restart(setup, task, :building, nothing, nothing, paused)
    return v
end

"""
    restart_pending(v::HydraViewer) -> Bool

`true` while a new run requested with [`restart!`](@ref) or [`reset_run!`](@ref) is being
prepared.
"""
restart_pending(v::HydraViewer) = v.restart !== nothing

_task_error(t::Task) = (e = t.result; e isa TaskFailedException ? e.task.result : e)

# Advance a pending new run (tick handler, main thread; never waits).
function _poll_restart!(v::HydraViewer)
    rs = v.restart
    rs === nothing && return
    if rs.phase === :building
        istaskdone(rs.builder) || return
        if istaskfailed(rs.builder)
            v.restart = nothing
            e = _task_error(rs.builder)
            @error "HydraFast viewer: the new run could not be set up" exception = e
            _message!(v, "new run failed: " * first(split(sprint(showerror, e), '\n')))
            return
        end
        rs.built = fetch(rs.builder)
        send_command!(v.runner, :stop)
        rs.phase = :stopping
    end
    if rs.phase === :stopping
        isrunning(v.runner) && return
        b = rs.built
        kw = v.live_kw
        rs.runner = start_live(b.state, b.dt; schedule=b.schedule, paused=true,
                               record_every=get(kw, :record_every, 10),
                               steps_per_publish=get(kw, :steps_per_publish, 1),
                               rtf=v.runner.rtf, max_steps=get(kw, :max_steps, typemax(Int)),
                               t_end=get(kw, :t_end, Inf), callback=get(kw, :callback, nothing))
        rs.phase = :starting
    end
    if rs.phase === :starting
        r = rs.runner
        snap = latest_snapshot(r)
        if snap === nothing
            if live_error(r) !== nothing          # keep the old run (its mesh is shown)
                v.restart = nothing
                _message!(v, "new run failed: " *
                             first(split(sprint(showerror, live_error(r).ex), '\n')))
            end
            return
        end
        v.runner = r
        v.owns_runner = true
        v.snap0 = snap
        _set_mesh!(v, r.state.mesh, snap)
        nodal = _is_nodal(r.state.mesh, snap)
        if nodal != v.nodal                      # ψ per face ↔ φ per node
            v.nodal = nodal
            v.colorbar.label[] = nodal ? "φ" : "ψ"
            v.autorange[] = nodal
        end
        v.setup = rs.setup
        v.info[] = rs.built.info
        v.follow = true
        v.nsnap = 1
        if v.slider !== nothing
            v.updating_slider = true
            try
                v.slider.range[] = 1:2
                set_close_to!(v.slider, 1)
            finally
                v.updating_slider = false
            end
            _update_slider_label!(v)
        end
        v.rate_ns = 0
        v.steps_per_s = NaN
        v.speedlabel === nothing || (v.speedlabel.text[] = _rtf_text(r.rtf, r.Δt))
        _sync_volume_ui!(v)
        _sync_model_ui!(v, r.params)
        _update_equations!(v, v.setup.opts, r.params)
        v.restart = nothing
        rs.paused || send_command!(r, :resume)
        _message!(v, "new run: " * rs.built.info * (rs.paused ? " (paused: Play runs it)" : ""))
    end
    return
end

# ---------------------------------------------------------------------------------------------
# 3D axes as a box behind the shape (as matplotlib's 3D axes): of each pair of opposite faces of
# the cube [−L, L]³ around the origin the one on the far side of the camera is drawn (light fill,
# grid lines at the ticks, outline), with the tick labels along the outer edges of the floor
# (x, y) and of a side wall (z). The walls change sides when the camera crosses a coordinate
# plane, so they are always behind the shape. Rebuilt when the shape outgrows the box (or
# shrinks a lot).

const AXIS_COLORS = (:firebrick, :forestgreen, :royalblue)
const AXIS_WALL = Makie.RGBf(0.935, 0.935, 0.945)
const AXIS_GRID = Makie.RGBAf(0.62, 0.62, 0.65, 0.9)
const AXIS_EDGE = Makie.RGBf(0.45, 0.45, 0.48)
const AXIS_FILL = 1.2          # box half-size L = AXIS_FILL × largest distance from the origin

mutable struct _AxisBox
    L::Float64
    ticks::Vector{Float64}                    # tick values (inside (−L, L))
    signs::NTuple{3,Int}                      # side (±1) of the back wall along x, y, z
    walls::Observable{Vector{Point3f}}        # three quads
    grid::Observable{Vector{Point3f}}         # grid segments on the walls
    edges::Observable{Vector{Point3f}}        # outline segments of the walls
    labpos::Observable{Vector{Point3f}}       # tick labels and axis names
end

# side of the back wall along each axis: opposite to the camera (seen from the box centre)
_back_signs(eye) = (eye[1] > 0 ? -1 : 1, eye[2] > 0 ? -1 : 1, eye[3] > 0 ? -1 : 1)

# the in-plane axes of the wall normal to axis d
_wall_axes(d) = d == 1 ? (2, 3) : d == 2 ? (3, 1) : (1, 2)

# point with coordinate `vd` along axis d, `va` along a, `vb` along b ({d, a, b} = {1, 2, 3})
_pt(d, vd, a, va, b, vb) = Point3f(ntuple(i -> i == d ? vd : i == a ? va : vb, 3))

# Geometry of the box with back walls on sides `s` (label order: x ticks, x, y ticks, y, z ticks, z).
function _axis_geometry!(ab::_AxisBox, s::NTuple{3,Int})
    L, t = ab.L, ab.ticks
    walls, grid, edges = Point3f[], Point3f[], Point3f[]
    for d in 1:3
        a, b = _wall_axes(d)
        w = s[d] * L
        corners = ((-L, -L), (L, -L), (L, L), (-L, L))
        for (ua, ub) in corners
            push!(walls, _pt(d, w, a, ua, b, ub))
        end
        for i in 1:4
            (ua, ub), (va, vb) = corners[i], corners[mod1(i + 1, 4)]
            push!(edges, _pt(d, w, a, ua, b, ub), _pt(d, w, a, va, b, vb))
        end
        for u in t
            push!(grid, _pt(d, w, a, u, b, -L), _pt(d, w, a, u, b, L))
            push!(grid, _pt(d, w, a, -L, b, u), _pt(d, w, a, L, b, u))
        end
    end
    o = 0.08L
    lab = Point3f[]
    for u in t                                       # x: outer floor edge across y
        push!(lab, Point3f(u, -s[2] * (L + o), s[3] * (L + o)))
    end
    push!(lab, Point3f(0, -s[2] * (L + 3.5o), s[3] * (L + 3.5o)))
    for u in t                                       # y: outer floor edge across x
        push!(lab, Point3f(-s[1] * (L + o), u, s[3] * (L + o)))
    end
    push!(lab, Point3f(-s[1] * (L + 3.5o), 0, s[3] * (L + 3.5o)))
    for u in t                                       # z: outer vertical edge of the y wall
        push!(lab, Point3f(-s[1] * (L + o), s[2] * L, u))
    end
    push!(lab, Point3f(-s[1] * (L + 3.5o), s[2] * L, 0))
    ab.signs = s
    ab.walls[] = walls
    ab.grid[] = grid
    ab.edges[] = edges
    ab.labpos[] = lab
    return ab
end

function _nice_step(x::Float64)
    e = floor(log10(x))
    f = x / 10^e
    m = f <= 1 ? 1.0 : f <= 2 ? 2.0 : f <= 2.5 ? 2.5 : f <= 5 ? 5.0 : 10.0
    return m * 10^e
end

_fmt_tick(x) = (y = round(x; sigdigits=4); isinteger(y) ? string(Int(y)) : string(y))

# per-coordinate extent and the largest distance from the origin
function _extent(s::Snapshot)
    x = s.x
    lo = [Inf, Inf, Inf]
    hi = [-Inf, -Inf, -Inf]
    R2 = 0.0
    @inbounds for i in 1:3:length(x)
        for d in 0:2
            lo[d+1] = min(lo[d+1], x[i+d])
            hi[d+1] = max(hi[d+1], x[i+d])
        end
        R2 = max(R2, x[i]^2 + x[i+1]^2 + x[i+2]^2)
    end
    return lo, hi, sqrt(R2)
end

# (Re)build the box for a shape of radius R. `rescale`: keep the box's size in the view (the
# camera distance changes with the box); the home view always shows the whole box.
function _build_axes!(v::HydraViewer, R::Float64; rescale::Bool=true)
    for p in v.axplots
        delete!(v.scene, p)
    end
    empty!(v.axplots)
    old = v.axbox
    L = AXIS_FILL * max(R, 1e-3)
    if rescale && old !== nothing
        c = v.cam
        la = c.lookat[]
        Makie.update_cam!(v.scene, c, la + (c.eyeposition[] - la) * (L / old.L), la)
    end
    v.home = _home_camera(L)
    step = _nice_step(L / 4)
    K = floor(Int, (L - 0.25step) / step)            # ticks strictly inside, clear of the corners
    t = [k * step for k in -K:K]
    E = Observable(Point3f[])
    ab = _AxisBox(L, t, (0, 0, 0), Observable(Point3f[]), Observable(Point3f[]), E,
                  Observable(Point3f[]))
    _axis_geometry!(ab, _back_signs(v.cam.eyeposition[]))
    names = ("x", "y", "z")
    txt, cols, fs = String[], Symbol[], Float32[]
    for d in 1:3
        for u in t
            push!(txt, _fmt_tick(u)); push!(cols, AXIS_COLORS[d]); push!(fs, 11)
        end
        push!(txt, names[d]); push!(cols, AXIS_COLORS[d]); push!(fs, 15)
    end
    faces = [GB.GLTriangleFace(4q + 1, 4q + 2, 4q + 3) for q in 0:2]
    append!(faces, [GB.GLTriangleFace(4q + 1, 4q + 3, 4q + 4) for q in 0:2])
    sc = v.scene
    push!(v.axplots, mesh!(sc, ab.walls, faces; color=AXIS_WALL, shading=Makie.NoShading,
                           visible=v.show_axes))
    push!(v.axplots, linesegments!(sc, ab.grid; color=AXIS_GRID, linewidth=0.8,
                                   depth_shift=-1f-4, visible=v.show_axes))
    push!(v.axplots, linesegments!(sc, ab.edges; color=AXIS_EDGE, linewidth=1.2,
                                   depth_shift=-2f-4, visible=v.show_axes))
    push!(v.axplots, text!(sc, ab.labpos; text=txt, color=cols, fontsize=fs,
                           align=(:center, :center), visible=v.show_axes))
    v.axbox = ab
    _add_overlay!(v)                                 # the overlay stays on top of the walls
    return v
end

# rebuild the box if the shape no longer fits well (called with the overlay, ≤ 10 times/s)
function _check_axes!(v::HydraViewer, R::Float64)
    v.show_axes[] || return
    ab = v.axbox
    if ab === nothing || R > 0.92ab.L || R < 0.6ab.L
        _build_axes!(v, R)
    end
    return
end

# move the walls behind the shape when the camera has crossed a coordinate plane (every frame)
function _update_axis_sides!(v::HydraViewer)
    ab = v.axbox
    (ab === nothing || !v.show_axes[]) && return
    s = _back_signs(v.cam.eyeposition[])
    s == ab.signs || _axis_geometry!(ab, s)
    return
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

# ψ per face (legacy models) or φ per node (paper model)
_is_nodal(mesh::Mesh, s::Snapshot) = length(s.ψ) == nnodes(mesh)

function _fill_geometry!(v::HydraViewer, s::Snapshot)
    x = s.x
    ψ = s.ψ
    pos = v.pos[]
    col = v.col[]
    tris = v.mesh.tris
    (length(x) == 3nnodes(v.mesh) && (length(ψ) == length(tris) || length(ψ) == nnodes(v.mesh))) ||
        throw(DimensionMismatch("the snapshot does not match the displayed mesh"))
    if _is_nodal(v.mesh, s)
        # nodal φ: each vertex of the exploded mesh gets its node's value (smooth inside faces)
        @inbounds for (k, t) in enumerate(tris)
            b = 3k - 3
            for j in 1:3
                n = t[j]
                i = 3n - 2
                pos[b+j] = Point3f(x[i], x[i+1], x[i+2])
                col[b+j] = Float32(ψ[n])
            end
        end
    else
        @inbounds for (k, t) in enumerate(tris)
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
    _update_axis_sides!(v)
    # new data
    if v.mode === :live
        v.restart === nothing || _poll_restart!(v)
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
    v.eq_pending && _tex_ready() && _update_equations!(v)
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
        if _setup_has_focus(v)
            return              # typing in the setup panel
        elseif haskey(ROT_KEYS, k)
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
        elseif k == Keyboard.a
            v.show_axes[] = !v.show_axes[]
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
        isempty(v.info[]) || print(io, v.info[], "\n")
        st = live_status(r)
        if st === :failed
            err = live_error(r)
            print(io, "solver FAILED: ", first(split(sprint(showerror, err.ex), '\n')), "\n")
        else
            print(io, "solver ", st)
            isfinite(v.steps_per_s) && st === :running && @printf(io, "  (%.1f steps/s)", v.steps_per_s)
            v.follow || print(io, "   [showing history]")
            v.restart === nothing || print(io, "   [preparing a new run]")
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
        if _is_nodal(v.mesh, s)                # paper model: nodal φ, pressure, solute content
            @printf(io, "φ ∈ [%.4g, %.4g]\n", lo, hi)
            @printf(io, "p = %.4g   S = %.4f\n", s.p, s.S)
        else
            @printf(io, "ψ ∈ [%.3f, %.3f]\n", lo, hi)
        end
        xl, xh, R = _extent(s)
        @printf(io, "size x %.3f  y %.3f  z %.3f   max radius %.3f\n", xh[1] - xl[1], xh[2] - xl[2],
                xh[3] - xl[3], R)
        _check_axes!(v, R)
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
    if !isempty(v.message) && now - v.message_ns < 8_000_000_000
        m = v.message
        length(m) > 110 && (m = first(m, 107) * "…")
        print(io, m, "\n")
    end
    txt = String(take!(io))
    txt == v.overlay[] || (v.overlay[] = txt)
    return
end

# ---------------------------------------------------------------------------------------------
# equations panel (row below the 3D view) and the equations PDF

"""
    show_equations!(v::HydraViewer, open=true) -> v

Show (or hide) the equations panel below the 3D view: the equations of the running model (replay:
of the run) and its constants, see [`model_equations`](@ref) and [`model_constants`](@ref). The
panel follows new runs, Reset and applied constants.
"""
function show_equations!(v::HydraViewer, open::Bool=true)
    v.eq_open = open
    v.eq_button === nothing || (v.eq_button.label[] = open ? "Hide equations" : "Equations")
    _update_equations!(v)
    return v
end

# (Re)build the panel for model `opts` with constants `params` (main thread); closed: collapse
# its row. Waits (via the tick handler) for the LaTeX warm-up instead of compiling it here.
function _update_equations!(v::HydraViewer, opts::Options=v.eq_opts, params::Params=v.eq_params)
    v.eq_opts = opts
    v.eq_params = params
    gl = v.eq_layout
    gl === nothing && return
    foreach(delete!, v.eq_blocks)
    empty!(v.eq_blocks)
    trim!(gl)
    top = v.fig.layout
    if !v.eq_open
        v.eq_pending = false
        rowsize!(top, 2, Fixed(0))
        rowgap!(top, 1, Fixed(0))
        return
    end
    rowsize!(top, 2, Auto())
    rowgap!(top, 1, v.eq_gap)
    if !_tex_ready()
        v.eq_pending = true
        push!(v.eq_blocks, Label(gl[1, 1], "preparing the equations …"; halign=:left,
                                 color=:gray40, tellwidth=false))
        return
    end
    v.eq_pending = false
    eqs = model_equations(opts, params)
    h = cld(length(eqs), 2)                          # two columns of (name, formula)
    push!(v.eq_blocks, Label(gl[1, 1:4], "Equations · $(model_name(opts)) model"; font=:bold,
                             halign=:left, tellwidth=false))
    for (i, (name, tex)) in enumerate(eqs)
        r, c = i <= h ? (i + 1, 1) : (i - h + 1, 3)
        push!(v.eq_blocks, Label(gl[r, c], name; fontsize=12, color=:gray35, halign=:right))
        push!(v.eq_blocks, Label(gl[r, c+1], Makie.LaTeXString("\$" * tex * "\$"); fontsize=15,
                                 halign=:left))
    end
    push!(v.eq_blocks, Label(gl[h+2, 1:4], "constants: " * model_constants(opts, params);
                             fontsize=12, halign=:left, tellwidth=false))
    colgap!(gl, 10)
    colgap!(gl, 2, 36)
    rowgap!(gl, 3)
    return
end

_equations_pdf() = joinpath(pkgdir(HydraFast), "docs", "equations.pdf")

# command that opens `path` in the system's viewer (returns at once)
_open_cmd(path::AbstractString) =
    Sys.iswindows() ? Cmd(["cmd", "/c", "start", "", path]) :
    Sys.isapple() ? Cmd(["open", path]) : Cmd(["xdg-open", path])

"""
    open_equations_pdf(v::HydraViewer, path=<HydraFast>/docs/equations.pdf) -> path or nothing

Open the equations of the three models (`docs/equations.pdf`) in the system's PDF viewer
without waiting for it; a missing file is reported in the window (returns `nothing`).
"""
function open_equations_pdf(v::HydraViewer, path::AbstractString=_equations_pdf())
    if !isfile(path)
        _message!(v, "equations PDF not found: " * path)
        return nothing
    end
    run(pipeline(_open_cmd(path); stdout=devnull, stderr=devnull); wait=false)
    _message!(v, "opening " * path)
    return String(path)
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
    rs = v.restart
    if rs !== nothing && rs.runner !== nothing && isrunning(rs.runner)
        send_command!(rs.runner, :stop)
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
    rs = v.restart
    if rs !== nothing && rs.runner !== nothing
        stop_live!(rs.runner; rethrow=false)
    end
    v.restart = nothing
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
