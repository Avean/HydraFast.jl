# Save/load runs (JLD2) and export to Hydra_General's formats.

"""
    save_run(path, run::Run)

Save a [`Run`](@ref) to a JLD2 file.
"""
function save_run end

"""
    load_run(path) -> Run
"""
function load_run end

"""
    export_spheroid(path, snap::Snapshot, mesh::Mesh)

Write one snapshot as `Hydra_General` `Spheroid` (`Nodes`, `Triangles`, `Psivals`) under key
`"s"`, loadable with the reference's `LoadData` (the reference must define `Spheroid`).
"""
function export_spheroid end

"""
    export_simulation(path, run::Run)

Write a run in the layout of `Hydra_General.Simulation` (`Spherevec`, `tvec`, `V0vec`,
`RunTime`) under key `"s"`.
"""
function export_simulation end
