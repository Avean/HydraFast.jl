"""
    HydraFast

Fast solver for the Hydra mechanochemical shell model of `Hydra_General`
(https://github.com/dietmaroelz/Hydra_General) and for the model of the manuscript's
Supplementary Text (`Options(model = :paper)`, `src/paper.jl`). See `TASK.md` for the model,
`docs/equations.pdf` for the equations of both models and `README.md` for usage. Defaults
reproduce the reference behaviour; every deviation is an option in [`Options`](@ref) and is
listed in `CHANGES.md`.

Internal conventions
- DOFs are interleaved: `x = [x1, y1, z1, x2, y2, z2, …]` (length `3N`).
- ψ is piecewise constant per triangle (one value per face); with `model = :paper` it holds the
  nodal φ (one value per node).
- Triangles are oriented once so that `det(x1, x2, x3) > 0` on the reference sphere.
"""
module HydraFast

using LinearAlgebra
using SparseArrays
using StaticArrays
using ForwardDiff
using JLD2
using Printf
using Base.Threads

include("params.jl")
include("mesh.jl")
include("types.jl")
include("elements.jl")
include("assembly.jl")
include("solver.jl")
include("sphere.jl")
include("integrators.jl")
include("paper.jl")
include("simulate.jl")
include("io.jl")
include("setup.jl")
include("models.jl")
include("live.jl")

# parameters and options
export Params, Options, kappa, dkappa, stiffness
# mesh
export Mesh, Spheroid, nnodes, ntris, ndofs, nodes_to_x, x_to_nodes
export load_ic, read_off, icosphere, initial_psi, node_angles, mesh_from_spheroid
# elements and assembly
export ADElements, AnalyticElements, SignedVolume, AbsVolume
export Material, LegacyMaterial, MembraneMaterial
export element_energy, element_grad, element_hess, volume_grad, volume_hess
export LinearFaces, StageFaces, Assembler, face_energies!, total_volume
# solver and time integration
export SimState, SolveStats, solve_equilibrium!, total_energy, NewtonConvergenceError,
       invalidate_factorization!
export VolumeSchedule, StepStats, Snapshot, Run, step!, simulate, run_simulation
export adaptive_step!, IntegratorWork
# paper model (Supplementary Text)
export PaperData, p1_matrices, paper_coefficients!, paper_stress, paper_load!, paper_phi_step!,
       paper_steady_phi, paper_uniform_phi, surface_area, step_paper!, adaptive_step_paper!
# io and live runner
export save_run, load_run, export_spheroid, export_simulation
export LiveRunner, start_live, latest_snapshot, send_command!, stop_live!
export live_status, live_error, isrunning, live_history, live_run
# simulation setup (GUI setup panel, scripts)
export SimSetup, build_state, psi_formula, PsiFormula, PSI_BUILTINS, read_psi_presets,
       save_psi_preset, parse_params, params_text, psi_ic_formula, PSI_PERTURBATIONS, initial_phi
export ModelPreset, MODEL_PRESETS, model_name, model_equations, model_constants
export viewer, replay

"""
    viewer(args...; kwargs...)

Interactive GLMakie viewer (live run or replay). Implemented in the package extension
`HydraFastGLMakieExt`; load it with `using GLMakie` first.
"""
function viewer end

"""
    replay(run::Run; kwargs...)

Replay a stored [`Run`](@ref) in the GLMakie viewer (time slider). Needs `using GLMakie`.
"""
function replay end

end # module
