# Harness that runs the ORIGINAL repo code (minus plotting) on a chosen IC.
using LinearAlgebra, Statistics, Optim, LineSearches, ForwardDiff, JLD2, Printf
import Base: length, show
const REPO = get(ENV, "HYDRA_REPO", joinpath(@__DIR__, "..", "Hydra_General"))
const R = 1; const η = 100.0; const κ0 = 5.0; const κ1 = 50.0; const σ0 = 20.0
const ξ = 1.0; const α = 1.0; const β = 5.0
kappa(Ψ) = κ1*exp(-β*Ψ) + κ0
include(joinpath(REPO, "src/hydra_3d_auxillary.jl"))
struct Simulation
    Spherevec::Vector{Spheroid}; tvec::Vector{Float64}; V0vec::Vector{Float64}; RunTime::Float64
end
LoadData(Name) = JLD2.load(joinpath(REPO, "data", Name*".jld2"))["s"]
function read_off(fn)
    L = filter(!isempty, strip.(readlines(fn)))
    h = split(L[1]); off = 1
    if length(h) == 1; h = split(L[2]); off = 2; else; h = h[2:end]; end
    nv, nf = parse.(Int, h[1:2])
    Nodes = permutedims(hcat([parse.(Float64, split(L[off+i])) for i in 1:nv]...))
    Tris = [parse.(Int, split(L[off+nv+j])[2:4]) .+ 1 for j in 1:nf]
    Spheroid(Nodes, Tris, zeros(nf))
end
const ICNAME = get(ENV, "IC", "IC_Even81")
Sphere0 = endswith(ICNAME, ".off") ? read_off(joinpath(REPO, "meshes", ICNAME)) : LoadData(ICNAME)
Nodes = Sphere0.Nodes
const noNodes = size(Sphere0.Nodes)[1]
include(joinpath(REPO, "src/hydra_3d_stretch_energy.jl"))
include(joinpath(REPO, "src/hydra_3d_energy.jl"))
# updatescheme: same as repo but Show/display removed (only used when Loud) and autodiff spelled for Optim 2.x
src = read(joinpath(REPO, "src/hydra_3d_updatescheme.jl"), String)
src = replace(src, "Loud && display(Show(Sphere))" => "", "autodiff=:forward" => "autodiff=ADTYPE")
using ADTypes
const ADTYPE = AutoForwardDiff()
include_string(Main, src)
const V0numeric = SphereVolume(Sphere0)
const V0target = V0numeric*1.5
function GradientPsi(psivals::Vector{Float64}, Sphere::Spheroid, Spher0::Spheroid)
    return GradientPsi(psivals, Sphere.Nodes, Spher0)
end
function GradientPsi(psivals::Vector{Float64}, Nodes::Matrix{Float64}, Spher0::Spheroid)
    return σ0*StretchingEnergies(Spher0, Nodes) - α*psivals
end
Node2angle(x, y, z) = iszero(y) ? (z>0 ? (0., 0.) : (π, 0.)) : (acos(z/sqrt(x^2+y^2+z^2)), sign(y)*acos(x/sqrt(x^2+y^2)))
Node2angle(Nodes, i) = Node2angle(Nodes[i,:]...)
psiMonopole(theta, phi) = theta<π/2 ? 1.0 : 0.0
psivalsMonopole = [mean(psiMonopole(Node2angle(Nodes, n)...) for n in Tri) for Tri in Sphere0.Triangles]
SphereMonopole = Spheroid(Sphere0.Nodes, Sphere0.Triangles, psivalsMonopole)
