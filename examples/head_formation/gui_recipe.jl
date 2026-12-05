# The setup the viewer's panel builds for the head on the large mesh (mesh "icosphere 5",
# ψ formula "0.05 + 0.01*rand()", ψ source "density", σ0 = 1.6, constant V0 = 1.5·V), run
# headless through the same SimSetup → build_state path.
# usage: julia --project examples/head_formation/gui_recipe.jl [T]
include(joinpath(@__DIR__, "lib.jl"))
BLAS.set_num_threads(1)
T = isempty(ARGS) ? 40.0 : parse(Float64, ARGS[1])
setup = SimSetup(mesh="icosphere 5", psi="0.05 + 0.01*rand()", dt=0.02,
                 params=Params(σ0=1.6), opts=Options(source=:density, newton=:chord))
b = build_state(setup)
st = b.state
println(b.info)
X, tris = x_to_nodes(st.mesh.X0), st.mesh.tris
g = Geo(X, tris)
t = @elapsed res = simulate(st, round(Int, T / b.dt), b.dt; schedule=b.schedule, save_every=125)
for s in res.snapshots
    println(@sprintf("  t %5.1f  %s", s.t, fmtm(metrics(g, s.x, s.ψ))))
end
println(@sprintf("%s: %.0f s", setup, t))
