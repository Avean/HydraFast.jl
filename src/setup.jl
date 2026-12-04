# Simulation setup from plain values (mesh source, initial ψ, Δt, options): used by the GUI's
# setup panel and by scripts. Also: initial ψ from a formula or a Julia function, and a plain-text
# file of named ψ formulas ("presets").

# ---------------------------------------------------------------------------------------------
# ψ formulas
# ---------------------------------------------------------------------------------------------

"Sandbox module in which ψ formulas are compiled (only whitelisted names can appear in them)."
module _FormulaSandbox end

const _FORMULA_VARS = (:θ, :theta, :φ, :phi, :x, :y, :z, :r)
const _FORMULA_CONSTS = (:π, :pi, :ℯ)
const _FORMULA_FUNCS = (:+, :-, :*, :/, :^, :<, :>, :<=, :>=, :(==), :!=, :≤, :≥, :≠, :!,
                        :abs, :sqrt, :cbrt, :exp, :exp2, :log, :log2, :log10, :sin, :cos, :tan,
                        :asin, :acos, :atan, :sinh, :cosh, :tanh, :sinpi, :cospi, :min, :max,
                        :clamp, :ifelse, :sign, :floor, :ceil, :round, :mod, :rem, :hypot,
                        :deg2rad, :rad2deg, :rand)

"""
    PSI_BUILTINS

The built-in initial conditions of [`initial_psi`](@ref) with an equivalent formula each (as
shown in the GUI). The formulas give the same face values as the built-ins (`:random` after the
same `Random.seed!`).
"""
const PSI_BUILTINS = ("monopole" => "θ < π/2 ? 1 : 0",
                      "dimple" => "θ < π/4 ? 1 : 0",
                      "smooth" => "min(abs(π/2 - θ), 1)",
                      "step" => "abs(θ - π/2) < π/8 ? 0 : 1",
                      "cosine" => "0.5 + cos(3θ)/2",
                      "random" => "rand()",
                      "uniform" => "1")

function _formula_error(text, msg)
    throw(ArgumentError("ψ formula `$text`: $msg. Allowed: numbers, θ (theta), φ (phi), x, y, z, " *
                        "r, π, arithmetic, comparisons, `a ? b : c`, &&, ||, and the functions " *
                        join(filter(f -> Base.isidentifier(f), string.(_FORMULA_FUNCS)), ", ")))
end

function _check_formula(text, ex)
    ex isa Number && return
    ex isa LineNumberNode && return
    if ex isa Symbol
        (ex in _FORMULA_VARS || ex in _FORMULA_CONSTS) && return
        _formula_error(text, "unknown name `$ex`")
    end
    ex isa Expr || _formula_error(text, "unsupported element `$ex`")
    h = ex.head
    if h === :call
        f = ex.args[1]
        (f isa Symbol && f in _FORMULA_FUNCS) || _formula_error(text, "unknown function `$f`")
        foreach(a -> _check_formula(text, a), @view ex.args[2:end])
    elseif h === :comparison
        for (i, a) in enumerate(ex.args)
            if iseven(i)
                (a isa Symbol && a in _FORMULA_FUNCS) || _formula_error(text, "unknown operator `$a`")
            else
                _check_formula(text, a)
            end
        end
    elseif h in (:if, :elseif, :&&, :||, :block)
        foreach(a -> _check_formula(text, a), ex.args)
    else
        _formula_error(text, "unsupported syntax `$ex`")
    end
    return
end

"""
    PsiFormula

A compiled ψ formula (see [`psi_formula`](@ref)); callable as `f(θ, φ, x, y, z) -> Float64`.
"""
struct PsiFormula
    text::String
    f::Function
end

Base.show(io::IO, p::PsiFormula) = print(io, "PsiFormula(\"", p.text, "\")")
(p::PsiFormula)(θ, φ, x, y, z) = Base.invokelatest(p.f, θ, φ, x, y, z)::Float64

"""
    psi_formula(text) -> PsiFormula

Compile a formula for the nodal value of ψ, e.g. `"θ < π/3 ? 1 : 0"`,
`"0.5 + 0.5*sin(4φ)"`, `"abs(z) < 0.3"` (`true`/`false` count as 1/0). Variables: the node's
polar angle `θ` (`theta`, 0 at the north pole), azimuth `φ` (`phi`, −π…π), coordinates `x, y,
z` and radius `r`; constants `π` (`pi`), `ℯ`. Only arithmetic, comparisons, `a ? b : c`,
`&&`, `||` and a fixed list of math functions (`sin`, `exp`, `min`, `clamp`, `rand`, …) are
allowed; anything else throws an `ArgumentError` naming the offending part.
"""
function psi_formula(text::AbstractString)
    s = strip(String(text))
    isempty(s) && throw(ArgumentError("empty ψ formula"))
    ex = try
        Meta.parse(s)
    catch e
        e isa Meta.ParseError || rethrow()
        _formula_error(s, "syntax error")
    end
    (ex isa Expr && ex.head in (:incomplete, :error, :toplevel)) &&
        _formula_error(s, "syntax error or incomplete expression")
    _check_formula(s, ex)
    fex = :((θ, φ, x, y, z) -> begin
        theta = θ
        phi = φ
        r = sqrt(x * x + y * y + z * z)
        Float64($ex)
    end)
    f = Core.eval(_FormulaSandbox, fex)
    return PsiFormula(s, f)
end

# Face value = mean of f(θ, φ, x, y, z) over the face's nodes (node order as in `tris`, angles
# from `node_angles` as in the reference initial conditions).
function _face_means_xyz(f::F, X::AbstractMatrix, tris) where {F}
    ψ = Vector{Float64}(undef, length(tris))
    for (k, t) in enumerate(tris)
        length(t) == 3 || throw(ArgumentError("triangle $k does not have 3 nodes"))
        s = 0.0
        for j in 1:3
            i = t[j]
            θ, φ = node_angles(X, i)
            s += Float64(f(θ, φ, X[i, 1], X[i, 2], X[i, 3]))
        end
        ψ[k] = s / 3
    end
    return ψ
end

function _check_finite(ψ, what)
    k = findfirst(!isfinite, ψ)
    k === nothing || throw(ArgumentError("$what gives a non-finite value on face $k ($(ψ[k]))"))
    return ψ
end

"""
    initial_psi(formula::AbstractString, X, tris) -> Vector{Float64}
    initial_psi(f::Function, X, tris) -> Vector{Float64}

Face values from a formula (see [`psi_formula`](@ref)) or a Julia function of the node,
`f(θ, φ)` or `f(θ, φ, x, y, z)`; as for the built-in conditions, the face value is the mean of
the three nodal values. `initial_psi("θ < π/2 ? 1 : 0", X, tris) == initial_psi(:monopole, X,
tris)`.
"""
function initial_psi(text::AbstractString, X::AbstractMatrix, tris)
    size(X, 2) == 3 || throw(ArgumentError("X must be N×3"))
    p = psi_formula(text)
    ψ = Base.invokelatest(_face_means_xyz, p.f, X, tris)
    return _check_finite(ψ, "ψ formula `$(p.text)`")
end

function initial_psi(f::Function, X::AbstractMatrix, tris)
    size(X, 2) == 3 || throw(ArgumentError("X must be N×3"))
    ψ = if applicable(f, 0.0, 0.0, 0.0, 0.0, 0.0)
        _face_means_xyz(f, X, tris)
    elseif applicable(f, 0.0, 0.0)
        _face_means((θ, φ) -> Float64(f(θ, φ)), X, tris)
    else
        throw(ArgumentError("the ψ function must accept (θ, φ) or (θ, φ, x, y, z)"))
    end
    return _check_finite(ψ, "the ψ function")
end

# ---------------------------------------------------------------------------------------------
# ψ = level + perturbation, as a formula (GUI "initial ψ builder")
# ---------------------------------------------------------------------------------------------

"""
    PSI_PERTURBATIONS

Kinds of perturbation for [`psi_ic_formula`](@ref): `:none`, `:noise`, `:bump`, `:cap`,
`:legendre`, `:azimuthal`.
"""
const PSI_PERTURBATIONS = (:none, :noise, :bump, :cap, :legendre, :azimuthal)

# Legendre polynomials P_l(c), c = cos θ, l = 0…6 (|P_l| ≤ 1 on [-1, 1])
const _LEGENDRE = ("1", "c", "(3c^2 - 1)/2", "(5c^3 - 3c)/2", "(35c^4 - 30c^2 + 3)/8",
                   "(63c^5 - 70c^3 + 15c)/8", "(231c^6 - 315c^4 + 105c^2 - 5)/16")

_fnum(x::Real) = (y = round(Float64(x); sigdigits=6); isinteger(y) && abs(y) < 1e6 ? string(Int(y)) : string(y))

"""
    psi_ic_formula(; level=0.5, amplitude=0.1, kind=:none, theta0=0, phi0=0, width=30, mode=2,
                   clamp=true) -> String

A ψ formula (see [`psi_formula`](@ref)) for a constant level plus one perturbation of the given
`amplitude`. Angles in degrees; `(theta0, phi0)` is a point on the sphere (polar angle from the
north pole, azimuth), `d` below its angular distance from the node.

| `kind` | ψ |
|---|---|
| `:none` | `level` |
| `:noise` | `level + amplitude·(2·rand() − 1)` (uniform, new numbers every run) |
| `:bump` | `level + amplitude·exp(−d²/(2·width²))` (Gaussian bump) |
| `:cap` | `level + amplitude` where `d < width`, else `level` |
| `:legendre` | `level + amplitude·P_mode(cos θ)` (axisymmetric mode, `mode` = 0…6) |
| `:azimuthal` | `level + amplitude·sin(θ)^mode·cos(mode·(φ − phi0))` (`mode` ≥ 1) |

With `clamp = true` the result is wrapped in `clamp(…, 0, 1)` (ψ is a fraction).
"""
function psi_ic_formula(; level::Real=0.5, amplitude::Real=0.1, kind::Symbol=:none,
                        theta0::Real=0, phi0::Real=0, width::Real=30, mode::Integer=2,
                        clamp::Bool=true)
    kind in PSI_PERTURBATIONS ||
        throw(ArgumentError("unknown perturbation :$kind; expected one of $(join(PSI_PERTURBATIONS, ", "))"))
    all(isfinite, (level, amplitude, theta0, phi0, width)) ||
        throw(ArgumentError("level, amplitude and angles must be finite numbers"))
    L, A = _fnum(level), _fnum(amplitude)
    # angles stay in degrees inside the formula (deg2rad), so it reads as entered
    t0, p0, w = "deg2rad($(_fnum(theta0)))", "deg2rad($(_fnum(phi0)))", "deg2rad($(_fnum(width)))"
    pd = phi0 == 0 ? "φ" : "φ - $p0"
    dist = theta0 == 0 ? "θ" :
           "acos(clamp(cos(θ)*cos($t0) + sin(θ)*sin($t0)*cos($pd), -1, 1))"
    ex = if kind === :none || amplitude == 0
        L
    elseif kind === :noise
        "$L + $A*(2*rand() - 1)"
    elseif kind === :bump
        width > 0 || throw(ArgumentError("bump width must be positive"))
        "$L + $A*exp(-$dist^2/(2*$w^2))"
    elseif kind === :cap
        width > 0 || throw(ArgumentError("cap radius (width) must be positive"))
        "$L + $A*($dist < $w)"
    elseif kind === :legendre
        0 <= mode <= 6 || throw(ArgumentError("Legendre mode must be 0…6"))
        "$L + $A*" * "(" * replace(_LEGENDRE[mode+1], "c" => "cos(θ)") * ")"
    else
        mode >= 1 || throw(ArgumentError("azimuthal mode must be ≥ 1"))
        "$L + $A*sin(θ)^$mode*cos($mode*($pd))"
    end
    return clamp ? "clamp($ex, 0, 1)" : ex
end

# ---------------------------------------------------------------------------------------------
# preset file: one `name = formula` per line, `#` starts a comment
# ---------------------------------------------------------------------------------------------

"""
    read_psi_presets(path) -> Vector{Pair{String,String}}

Named ψ formulas from a plain-text file with one `name = formula` per line (`#` starts a
comment, also after an entry; blank lines are ignored). A missing file gives an empty list. Formulas are not
compiled here; see [`psi_formula`](@ref).
"""
function read_psi_presets(path::AbstractString)
    out = Pair{String,String}[]
    isfile(path) || return out
    for (n, raw) in enumerate(eachline(path))
        c = findfirst('#', raw)                       # comments (formulas never contain `#`)
        line = strip(c === nothing ? raw : raw[1:prevind(raw, c)])
        isempty(line) && continue
        k = findfirst('=', line)
        k === nothing && throw(ArgumentError("$path, line $n: expected `name = formula`"))
        name = strip(line[1:prevind(line, k)])
        formula = strip(line[nextind(line, k):end])
        (isempty(name) || isempty(formula)) &&
            throw(ArgumentError("$path, line $n: expected `name = formula`"))
        filter!(p -> p.first != name, out)
        push!(out, String(name) => String(formula))
    end
    return out
end

"""
    save_psi_preset(path, name, formula) -> path

Add the formula under `name` to the preset file (replacing an entry of the same name; comments
and the other entries are kept). The formula is checked with [`psi_formula`](@ref) first.
"""
function save_psi_preset(path::AbstractString, name::AbstractString, formula::AbstractString)
    nm = strip(String(name))
    fm = strip(String(formula))
    (isempty(nm) || occursin('=', nm) || occursin('#', nm) || occursin('\n', nm)) &&
        throw(ArgumentError("invalid preset name `$nm` (not empty, no `=` or `#`)"))
    nm in first.(PSI_BUILTINS) && throw(ArgumentError("`$nm` is a built-in initial condition"))
    occursin('\n', fm) && throw(ArgumentError("the formula must be one line"))
    psi_formula(fm)
    lines = isfile(path) ? readlines(path) : String[]
    entry = "$nm = $fm"
    replaced = false
    for (i, raw) in enumerate(lines)
        line = strip(raw)
        (isempty(line) || startswith(line, '#')) && continue
        k = findfirst('=', line)
        k === nothing && continue
        if strip(line[1:prevind(line, k)]) == nm
            if replaced
                lines[i] = "# (replaced) " * raw
            else
                lines[i] = entry
                replaced = true
            end
        end
    end
    replaced || push!(lines, entry)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        foreach(l -> println(io, l), lines)
    end
    return path
end

# ---------------------------------------------------------------------------------------------
# simulation setup
# ---------------------------------------------------------------------------------------------

"""
    SimSetup(; mesh="icosphere 4", psi="monopole", dt=0.02, V0grad=0.0, params=Params(),
             opts=Options())

Everything needed to start a simulation, as plain values (what the GUI's setup panel edits).

- `mesh` — `"icosphere N"` (N = 0…7, 10·4ᴺ + 2 nodes) or a file: an `.off` mesh, a
  `Hydra_General` initial condition (`.jld2` with a `Spheroid`, e.g. `data/IC_Even81.jld2`) or a
  HydraFast run (`.jld2` from [`save_run`](@ref)). The mesh is the reference configuration.
- `psi` — initial ψ: a built-in name (`"monopole"`, `"dimple"`, …, see [`PSI_BUILTINS`](@ref)),
  a formula (see [`psi_formula`](@ref)), or `"file"`: ψ stored in the mesh file (a `Spheroid`'s
  `Psivals`; for a run file: continue from its last snapshot — positions, ψ, t and V0).
- `dt` — time step (initial step with adaptive Δt).
- `V0grad` — growth rate of the target volume (reference sawtooth: V0 grows by `V0grad·Δt` per
  step and is reset to its rest value once above rest + 0.5); 0 = constant V0.

Build the state with [`build_state`](@ref).
"""
Base.@kwdef struct SimSetup
    mesh::String = "icosphere 4"
    psi::String = "monopole"
    dt::Float64 = 0.02
    V0grad::Float64 = 0.0
    params::Params = Params()
    opts::Options = Options()
end

function Base.show(io::IO, s::SimSetup)
    print(io, "SimSetup(mesh=\"", s.mesh, "\", psi=\"", s.psi, "\", dt=", s.dt, ", V0grad=",
          s.V0grad, ")")
end

# The mesh part of a setup.
struct _MeshSource
    label::String
    mesh::Mesh
    X::Matrix{Float64}                     # reference nodes (N×3)
    tris::Vector{Vector{Int}}              # triangles in file order (for the ψ initial conditions)
    ψ::Union{Nothing,Vector{Float64}}      # ψ stored in the file
    start::Union{Nothing,Snapshot}         # run file: last snapshot
    V0rest::Union{Nothing,Float64}         # run file: rest volume of its schedule
end

const _ICOSPHERE_SPEC = r"^\s*icosphere\s*\(?\s*(\d+)\s*\)?\s*$"i

_is_run_file(path) = jldopen(f -> haskey(f, "format") && f["format"] == "HydraFast.Run", path, "r")

function _mesh_source(spec::AbstractString)
    s = strip(String(spec))
    m = match(_ICOSPHERE_SPEC, s)
    if m !== nothing
        level = parse(Int, m.captures[1])
        0 <= level <= 7 || throw(ArgumentError("icosphere level must be 0…7, got $level"))
        X, tris = icosphere(level)
        return _MeshSource("icosphere $level", Mesh(X, tris), Matrix{Float64}(X),
                           [collect(Int, t) for t in tris], nothing, nothing, nothing)
    end
    isempty(s) && throw(ArgumentError("no mesh given"))
    isfile(s) || throw(ArgumentError("mesh `$s`: not `icosphere N` and no such file"))
    ext = lowercase(splitext(s)[2])
    name = basename(s)
    if ext == ".off"
        X, tris = read_off(s)
        return _MeshSource(name, Mesh(X, tris), X, tris, nothing, nothing, nothing)
    elseif ext == ".jld2"
        if _is_run_file(s)
            run = load_run(s)
            isempty(run.snapshots) && throw(ArgumentError("$name: the run has no snapshots"))
            mesh = run.mesh
            tris = [mesh.flipped[k] ? [t[1], t[3], t[2]] : [t[1], t[2], t[3]]
                    for (k, t) in enumerate(mesh.tris)]
            last = run.snapshots[end]
            return _MeshSource(name, mesh, x_to_nodes(mesh.X0), tris, copy(last.ψ), last,
                               run.schedule.V0rest)
        end
        sp = try
            load_ic(s)
        catch e
            e isa InterruptException && rethrow()
            throw(ArgumentError("$name is neither a Hydra_General initial condition (Spheroid) " *
                                "nor a HydraFast run file"))
        end
        mesh, X, ψ = mesh_from_spheroid(sp)
        return _MeshSource(name, mesh, X, sp.Triangles, ψ, nothing, nothing)
    end
    throw(ArgumentError("mesh `$name`: unknown file type (expected .off or .jld2)"))
end

_builtin_name(s::AbstractString) = (n = lowercase(lstrip(strip(s), ':'));
                                    any(p -> p.first == n, PSI_BUILTINS) ? n : nothing)

"""
    build_state(setup::SimSetup) -> (; state, dt, schedule, info)

Create the [`SimState`](@ref) (reference configuration and initial ψ), the time step and the
[`VolumeSchedule`](@ref) described by `setup`; `info` is a one-line description
(`"IC_Even81.jld2: 81 nodes, 158 faces, ψ monopole"`). Throws an `ArgumentError` with a readable
message for an invalid setup.
"""
function build_state(s::SimSetup)
    (isfinite(s.dt) && s.dt > 0) || throw(ArgumentError("Δt must be a positive number"))
    isfinite(s.V0grad) || throw(ArgumentError("V0 growth must be a finite number"))
    src = _mesh_source(s.mesh)
    psi = strip(s.psi)
    if lowercase(psi) == "file"
        src.ψ === nothing && throw(ArgumentError("ψ = file: $(src.label) stores no ψ"))
        if src.start !== nothing
            snap = src.start
            st = SimState(src.mesh, snap.x, snap.ψ; params=s.params, opts=s.opts, V0=snap.V0,
                          t=snap.t)
            what = "continued from t = $(snap.t)"
        else
            st = SimState(src.mesh, src.X, src.ψ; params=s.params, opts=s.opts)
            what = "ψ from file"
        end
    else
        b = _builtin_name(psi)
        ψ = b === nothing ? initial_psi(psi, src.X, src.tris) : initial_psi(Symbol(b), src.X, src.tris)
        st = SimState(src.mesh, src.X, ψ; params=s.params, opts=s.opts)
        what = b === nothing ? "ψ = $psi" : "ψ $b"
    end
    V0rest = something(src.V0rest, st.V0)
    sched = VolumeSchedule(V0rest; V0grad=s.V0grad)
    info = "$(src.label): $(nnodes(src.mesh)) nodes, $(ntris(src.mesh)) faces, $what"
    return (state=st, dt=s.dt, schedule=sched, info=info)
end

# ---------------------------------------------------------------------------------------------
# model constants as text (GUI)
# ---------------------------------------------------------------------------------------------

const _PARAM_ALIASES = Dict("η" => :η, "eta" => :η, "κ0" => :κ0, "kappa0" => :κ0, "k0" => :κ0,
                            "κ1" => :κ1, "kappa1" => :κ1, "k1" => :κ1, "σ0" => :σ0,
                            "sigma0" => :σ0, "s0" => :σ0, "α" => :α, "alpha" => :α,
                            "β" => :β, "beta" => :β)

"`Params` as `\"η=100 κ0=5 κ1=50 σ0=20 α=1 β=5\"`."
params_text(p::Params) = join(("$k=$(_fmt_num(getfield(p, k)))" for k in (:η, :κ0, :κ1, :σ0, :α, :β)), " ")

_fmt_num(x::Float64) = isinteger(x) && abs(x) < 1e15 ? string(Int(x)) : string(x)

"""
    parse_params(text, base=Params()) -> Params

Model constants from text such as `"η=100 κ0=5 β=4"` (separated by spaces, commas or
semicolons; ASCII names `eta`, `kappa0`/`k0`, `kappa1`/`k1`, `sigma0`/`s0`, `alpha`, `beta` work
too). Constants not mentioned keep their value from `base`.
"""
function parse_params(text::AbstractString, base::Params=Params())
    vals = Dict{Symbol,Float64}(k => getfield(base, k) for k in fieldnames(Params))
    for tok in split(strip(text), r"[\s,;]+"; keepempty=false)
        kv = split(tok, '='; limit=2)
        length(kv) == 2 || throw(ArgumentError("model constants: expected `name=value`, got `$tok`"))
        key = get(_PARAM_ALIASES, lowercase(strip(kv[1])), nothing)
        key === nothing && throw(ArgumentError("model constants: unknown name `$(kv[1])` " *
                                               "(η, κ0, κ1, σ0, α, β)"))
        v = tryparse(Float64, strip(kv[2]))
        (v === nothing || !isfinite(v)) &&
            throw(ArgumentError("model constants: `$(kv[2])` is not a number"))
        vals[key] = v
    end
    return Params(; vals...)
end
