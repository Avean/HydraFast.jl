# Live runner for the GUI (M4): the simulation runs in a task on the default thread pool and
# publishes immutable snapshots; the GUI polls the latest one on its own timer.
# The GUI never touches solver buffers; the solver never waits for the GUI.

# `LiveRunner` — handle of a running live simulation; the struct is defined by the M4 track.

"""
    start_live(state::SimState, Δt; schedule, steps_per_publish=1) -> LiveRunner

Start the simulation in a task on the default thread pool (`Threads.@spawn :default`).
"""
function start_live end

"""
    latest_snapshot(r::LiveRunner) -> Union{Snapshot,Nothing}

The most recent snapshot published by the solver (never blocks the solver).
"""
function latest_snapshot end

"""
    send_command!(r::LiveRunner, cmd::Symbol, arg=nothing)

Commands: `:pause`, `:resume`, `:toggle`, `:step` (one step when paused), `:speed` (steps per
publish), `:stop`.
"""
function send_command! end

"""
    stop_live!(r::LiveRunner)

Stop the simulation task and wait for it.
"""
function stop_live! end
