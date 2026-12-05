# Save/load runs (JLD2) and export to Hydra_General's formats.
#
# Runs are stored as plain arrays and dictionaries (no HydraFast types inside the file), so files
# stay readable when structs change and from other environments.

const RUN_FORMAT_VERSION = 1

_todict(x) = Dict{String,Any}(string(f) => getfield(x, f) for f in fieldnames(typeof(x)))
_fromdict(::Type{T}, d::AbstractDict) where {T} =
    T(; (Symbol(k) => v for (k, v) in d if Symbol(k) in fieldnames(T))...)

"""
    save_run(path, run::Run)

Save a [`Run`](@ref) to a JLD2 file (plain arrays and dictionaries only).
"""
function save_run(path::AbstractString, run::Run)
    m = run.mesh
    tris = [m.tris[k][i] for k in eachindex(m.tris), i in 1:3]
    snaps = run.snapshots
    jldopen(path, "w") do f
        f["format"] = "HydraFast.Run"
        f["format_version"] = RUN_FORMAT_VERSION
        f["X0"] = x_to_nodes(m.X0)
        f["tris"] = tris                    # oriented triangles (M×3)
        f["flipped"] = Vector{Bool}(m.flipped)
        f["params"] = _todict(run.params)
        f["opts"] = Dict{String,Any}(k => (v isa Symbol ? string(v) : v) for (k, v) in _todict(run.opts))
        f["schedule"] = _todict(run.schedule)
        f["runtime"] = run.runtime
        f["t"] = [s.t for s in snaps]
        f["step"] = [s.step for s in snaps]
        f["x"] = [s.x for s in snaps]
        f["psi"] = [s.ψ for s in snaps]
        f["V0"] = [s.V0 for s in snaps]
        f["V"] = [s.V for s in snaps]
        f["stats"] = [_todict(s.stats) for s in snaps]
        f["p"] = [s.p for s in snaps]
        f["S"] = [s.S for s in snaps]
    end
    return path
end

"""
    load_run(path) -> Run
"""
function load_run(path::AbstractString)
    jldopen(path, "r") do f
        get(f, "format", "") == "HydraFast.Run" || error("$path is not a HydraFast run file")
        X0 = f["X0"]
        T = f["tris"]
        mesh = Mesh(X0, [T[k, :] for k in axes(T, 1)])
        mesh.flipped .= f["flipped"]
        params = _fromdict(Params, f["params"])
        od = Dict{String,Any}(k => (v isa String ? Symbol(v) : v) for (k, v) in f["opts"])
        opts = _fromdict(Options, od)
        sched = _fromdict(VolumeSchedule, f["schedule"])
        t, step, xs, ψs, V0s, Vs, st = f["t"], f["step"], f["x"], f["psi"], f["V0"], f["V"], f["stats"]
        ps = haskey(f, "p") ? f["p"] : fill(NaN, length(t))       # format 1 files before p, S
        Ss = haskey(f, "S") ? f["S"] : fill(NaN, length(t))
        snaps = [Snapshot(t[i], step[i], xs[i], ψs[i], V0s[i], Vs[i], _fromdict(StepStats, st[i]),
                          ps[i], Ss[i])
                 for i in eachindex(t)]
        return Run(mesh, params, opts, sched, snaps, f["runtime"])
    end
end

"""
    spheroid(snap::Snapshot, mesh::Mesh) -> Spheroid

Snapshot as a reference-layout [`Spheroid`](@ref) (`Nodes` N×3, `Triangles` with the original
vertex order of the input mesh, `Psivals`).
"""
function spheroid(snap::Snapshot, mesh::Mesh)
    tris = [mesh.flipped[k] ? [t[1], t[3], t[2]] : [t[1], t[2], t[3]] for (k, t) in enumerate(mesh.tris)]
    return Spheroid(x_to_nodes(snap.x), tris, copy(snap.ψ))
end

"""
    export_spheroid(path, snap::Snapshot, mesh::Mesh)

Write one snapshot as a `Spheroid` (`Nodes`, `Triangles`, `Psivals`) under key `"s"`, the
layout of `Hydra_General`'s `SaveData`. The stored type is `HydraFast.Spheroid`; in the reference
environment load it with
`JLD2.load(path; typemap=Dict("HydraFast.Spheroid" => Spheroid))["s"]`
(see `legacy/README.md`).
"""
function export_spheroid(path::AbstractString, snap::Snapshot, mesh::Mesh)
    jldsave(path; s=spheroid(snap, mesh))
    return path
end

"""
    ReferenceSimulation

Same fields as `Hydra_General.Simulation` (`Spherevec`, `tvec`, `V0vec`, `RunTime`).
"""
struct ReferenceSimulation
    Spherevec::Vector{Spheroid}
    tvec::Vector{Float64}
    V0vec::Vector{Float64}
    RunTime::Float64
end

"""
    export_simulation(path, run::Run)

Write a run in the layout of `Hydra_General.Simulation` under key `"s"` (stored type
`HydraFast.ReferenceSimulation`; map it with `typemap` when loading in the reference, see
`legacy/README.md`).
"""
function export_simulation(path::AbstractString, run::Run)
    sims = ReferenceSimulation([spheroid(s, run.mesh) for s in run.snapshots],
                               [s.t for s in run.snapshots], [s.V0 for s in run.snapshots],
                               run.runtime)
    jldsave(path; s=sims)
    return path
end
