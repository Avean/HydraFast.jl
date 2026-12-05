# Model presets (GUI model choice, scripts) and the equations of each model as LaTeX
# (shown in the GUI and in docs/equations.pdf).

"""
    ModelPreset(name, description, params, opts, V0factor, V0grad)

A ready-made model: constants, options, the start/rest target volume as a multiple of the
reference volume, and the growth rate of the target volume (0 = constant).
"""
struct ModelPreset
    name::String
    description::String
    params::Params
    opts::Options
    V0factor::Float64
    V0grad::Float64
end

"""
    MEAN_FACE_AREA_EVEN81

Mean face area of the reference mesh `IC_Even81` of `Hydra_General` (`data/IC_Even81.jld2`:
area 12.3396 over 158 faces = 0.07810, rounded). The source of the `"repo-density"` preset is
calibrated with it.
"""
const MEAN_FACE_AREA_EVEN81 = 0.0781

"""
    MODEL_PRESETS

The models of the GUI's model choice:
- `"repo"` — `Hydra_General` as in the reference repository (the default of HydraFast),
- `"repo-density"` — the same with the source normalised by the face area, σ0·W_k/A0_k
  (`source = :density`), so the chemistry does not depend on the mesh resolution; σ0 =
  20 × [`MEAN_FACE_AREA_EVEN81`](@ref) = 1.562, so on the reference mesh the mean source is that
  of the repository (each face differs by its area ratio A0_k/Ā0). The start model of the GUI
  (`examples/live_viewer.jl`),
- `"collaborator"` — the collaborator's version of `Hydra_General` (zip, `hydra_3d_main.jl`):
  η = 1000, κ1 = 150, σ0 = 50, source σ0·W/A0 (`source = :density`), reference volume formula,
  target volume advanced before the shape solve, start volume V(reference), pumping 1 per unit
  time (its `RunSimulation` defaults). Its mesh refinement (centroid split at area 0.2) and
  separate reference shapes are not reproduced (see NOTES.md),
- `"paper"` — the model of the manuscript's Supplementary Text (`Options(model = :paper)`).
"""
const MODEL_PRESETS = Dict(
    "repo" => ModelPreset("repo",
                          "Hydra_General (repository): ψ per face, κ(ψ)·A0·(tr G² + (tr G)²), " *
                          "source σ0·W, no diffusion, V0 sawtooth",
                          Params(), Options(), 1.5, 0.0),
    "repo-density" => ModelPreset("repo-density",
                                  "Hydra_General with the source normalised by the face area " *
                                  "(σ0·W/A0, independent of the mesh resolution), σ0 = 20 × " *
                                  "mean face area of IC_Even81 = 1.562",
                                  Params(σ0=1.562), Options(source=:density),   # 20 × 0.0781
                                  1.5, 0.0),
    "collaborator" => ModelPreset("collaborator",
                                  "Hydra_General, collaborator's version: source σ0·W/A0, " *
                                  "η = 1000, κ1 = 150, σ0 = 50, V0 advanced before the solve",
                                  Params(η=1000.0, κ1=150.0, σ0=50.0),
                                  Options(source=:density, v0_first=true, volume_formula=:legacy_abs),
                                  1.0, 1.0),
    "paper" => ModelPreset("paper",
                           "Supplementary Text: φ per node with diffusion, E(φ)/2·tr ε², " *
                           "source κ·tr ε², implicit φ step, osmotic swelling with rupture",
                           Params(), Options(model=:paper), 1.1^3, 0.0),
)

"""
    model_name(opts) -> String

`"paper"` for `model = :paper`; otherwise the legacy preset whose model switches the options
have: `"collaborator"` (`source = :density`, `v0_first`), `"repo-density"` (`source = :density`),
else `"repo"`. The constants are not looked at.
"""
function model_name(o::Options)
    o.model === :paper && return "paper"
    o.source === :density && return o.v0_first ? "collaborator" : "repo-density"
    return "repo"
end

"""
    model_equations(opts, params=Params()) -> Vector{Pair{String,String}}

The equations simulated with `opts`/`params`, as `label => LaTeX` pairs (plain LaTeX math
that Makie's `L"…"` strings render: no environments, accents with braces (`\\dot{V}`),
`\\Vert` instead of `\\|`, no `\\left`/`\\right`). Used by the GUI's equation panel;
`docs/equations.tex` has the same equations.
"""
function model_equations(o::Options, p::Params=Params())
    eqs = Pair{String,String}[]
    if o.model === :paper
        push!(eqs, "unknowns" => raw"x_i \in \mathbb{R}^3,\quad \varphi_i \ \mathrm{(per\ node)},\quad V(t),\ S(t)")
        push!(eqs, "morphogen [7], [18]" => raw"\dot\varphi = \kappa\,\mathrm{tr}(\varepsilon^2) - \alpha\varphi + D\,\Delta_{S_0}\varphi" *
                                            (p.w0 != 0 ? raw" + w_0" : ""))
        push!(eqs, "shape [13]–[15]" => raw"x = \mathrm{argmin}\ \sum_k A^0_k \frac{\bar{E}_k}{2}\,\mathrm{tr}(\varepsilon_k^2)" *
                                       (o.volume === :constraint ? raw"\quad \mathrm{s.t.}\ \mathrm{Vol}(x) = V" :
                                        raw" + \frac{\eta}{2}\,(V - \mathrm{Vol}(x))^2"))
        push!(eqs, "strain [1]" => raw"\varepsilon = \frac{1}{2}\,(g\,g_0^{-1} - I),\quad \bar{E}_k = \frac{1}{3}\sum_{i \in k} E(\varphi_i)")
        push!(eqs, "stiffness" => raw"E(\varphi) = E_0\, e^{-\beta\varphi}" * (p.Emin != 0 ? raw" + E_{min}" : ""))
        if osmotic(o)
            push!(eqs, "osmosis [8]–[10]" => raw"\dot{S} = u\,A^0,\quad \dot{V} = \gamma\,(\Pi\,(S/V - 1) - p)\,A(t)")
            push!(eqs, "rupture" => raw"\max_k \bar{E}_k\,\Vert\varepsilon_k\Vert \geq S_T:\quad V,\ S \leftarrow V_{reset}")
        else
            push!(eqs, "target volume" => raw"V(t):\ \mathrm{constant\ or\ sawtooth}\ V \leftarrow V > V_{thr}\ ?\ V_{rest} : V + \Delta t\,\dot{V}_0")
        end
        push!(eqs, "time step" => raw"V^{n+1} \to x^{n+1}(\varphi^n) \to (M(1/\Delta t + \alpha) + D L)\,\varphi^{n+1} = M\varphi^n/\Delta t + \kappa b(x^{n+1})")
    else
        S = o.source === :density ? raw"W_k / A^0_k" : raw"W_k"
        push!(eqs, "unknowns" => raw"x_i \in \mathbb{R}^3,\quad \psi_k \ \mathrm{(per\ face)}")
        push!(eqs, "morphogen" => raw"\dot\psi_k = \sigma_0\," * S * raw" - \alpha\,\psi_k,\quad \psi_k \in [0, 1]")
        push!(eqs, "shape" => raw"x = \mathrm{argmin}\ \sum_k \kappa(\psi_k)\,W_k(x)" *
                             (o.volume === :constraint ? raw"\quad \mathrm{s.t.}\ V(x) = V_0" :
                              raw" + \frac{\eta}{2}\,(V_0 - V(x))^2"))
        push!(eqs, "strain energy" => raw"W_k = A^0_k\,[\mathrm{tr}(G_k^2) + (\mathrm{tr}\,G_k)^2],\quad G = \frac{1}{2}\,(g\,g_0^{-1} - I)")
        push!(eqs, "stiffness" => raw"\kappa(\psi) = \kappa_1\, e^{-\beta\psi} + \kappa_0")
        push!(eqs, "target volume" => raw"V_0 \leftarrow V_0 > V_{thr}\ ?\ V_{rest} : V_0 + \Delta t\,\dot{V}_0")
        push!(eqs, "time step" => (o.v0_first ? raw"\psi^{n+1} = \psi^n + \Delta t\,F(x^n) \to V_0^{n+1} \to x^{n+1} = x^*(\psi^{n+1}, V_0^{n+1})" :
                                   raw"\psi^{n+1} = \psi^n + \Delta t\,F(x^n) \to x^{n+1} = x^*(\psi^{n+1}, V_0^n) \to V_0^{n+1}"))
    end
    return eqs
end

"""
    model_constants(opts, params) -> String

The constants of the active model as one line (GUI equation panel).
"""
function model_constants(o::Options, p::Params)
    f = _fmt_num
    if o.model === :paper
        s = "E0=$(f(p.E0)) β=$(f(p.β)) κ=$(f(p.kp)) α=$(f(p.α)) D=$(f(p.D))"
        p.Emin != 0 && (s *= " Emin=$(f(p.Emin))")
        p.w0 != 0 && (s *= " w0=$(f(p.w0))")
        o.volume === :penalty && (s *= " η=$(f(p.η))")
        osmotic(o) && (s *= " Π=$(f(p.Π)) u=$(f(p.u)) γ=$(f(p.γ)) ST=$(f(p.ST))")
        return s
    end
    return params_text(p)
end
