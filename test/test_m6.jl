# M6: model fixes behind flags (defaults stay legacy).
using HydraFast, Test, LinearAlgebra
using HydraFast: total_volume, face_energies!, element_volume, gather, SignedVolume, AbsVolume

# Mean ψ source σ0·s_k·W_k over the faces at mechanical equilibrium (Monopole IC).
function mean_source(level, source)
    X, tris = icosphere(level)
    mesh = Mesh(X, tris)
    ψ = initial_psi(:monopole, X, tris)
    st = SimState(mesh, X, ψ; opts=Options(source=source))
    solve_equilibrium!(st, ψ, st.V0)
    F = zeros(ntris(mesh))
    HydraFast.rhs!(F, st, zeros(ntris(mesh)), st.x)        # σ0·s·W (ψ = 0 removes −αψ)
    return sum(F) / length(F)
end

# Change of the area-weighted mean of ψ in a short Heun run from equilibrium. Smooth IC
# (:cosine) and no clamp, so the result reflects the source scaling only (the density source is
# large enough to drive ψ above 1, and the Monopole IC has mesh-dependent faces at the equator).
function mean_psi_change(level, source; T=10, Δt=0.01)
    X, tris = icosphere(level)
    mesh = Mesh(X, tris)
    ψ = initial_psi(:cosine, X, tris)
    st = SimState(mesh, X, ψ; opts=Options(source=source, integrator=:heun, clamp=false))
    solve_equilibrium!(st, ψ, st.V0)
    m0 = sum(mesh.A0 .* st.ψ) / sum(mesh.A0)
    simulate(st, T, Δt)
    return sum(mesh.A0 .* st.ψ) / sum(mesh.A0) - m0
end

@testset "source = :density is mesh-independent" begin
    leg = [mean_source(l, :legacy) for l in 2:4]
    den = [mean_source(l, :density) for l in 2:4]
    # legacy source scales with the triangle area: ≈ 4× smaller per refinement level
    @test all(3.5 .< leg[1:end-1] ./ leg[2:end] .< 4.5)
    # density source: same within a few percent
    @test maximum(den) / minimum(den) < 1.05
    # ψ dynamics: the growth of the area-weighted mean ψ is the same on both meshes for
    # :density; for :legacy the source part shrinks ≈ 4× per level (the decay −αψ does not)
    α = Params().α
    T, Δt = 10, 0.01
    decay(l) = (X = icosphere(l); m = Mesh(X...);
                ψ = initial_psi(:cosine, X...); -(1 - exp(-α * T * Δt)) * sum(m.A0 .* ψ) / sum(m.A0))
    dl = [mean_psi_change(l, :legacy; T, Δt) - decay(l) for l in 3:4]
    dd = [mean_psi_change(l, :density; T, Δt) - decay(l) for l in 3:4]
    @test all(dl .> 0) && all(dd .> 0)
    @test 3.5 < dl[1] / dl[2] < 4.5
    @test abs(dd[1] / dd[2] - 1) < 0.05
end

# Closed surface that is not star-shaped w.r.t. the origin: the polar cap θ < 40° of an
# icosphere is mirrored downwards and stretched into a steep bowl (dimple).
function dimpled_sphere(level; θ0=deg2rad(40), k=3.0)
    X, tris = icosphere(level)
    Y = copy(X)
    c = cos(θ0)
    for i in axes(X, 1)
        z = X[i, 3]
        z > c && (Y[i, 3] = c - k * (z - c))
    end
    return X, tris, Y
end

@testset "volume_formula = :legacy_abs overestimates V for non-star-shaped shapes" begin
    X, tris, Y = dimpled_sphere(4)
    mesh = Mesh(X, tris)
    y = nodes_to_x(Y)
    dets = [element_volume(SignedVolume(), gather(y, t)) for t in mesh.tris]
    @test count(<(0), dets) > 0                       # some triangles face away from the origin
    Vs = total_volume(SignedVolume(), mesh, y)
    Va = total_volume(AbsVolume(), mesh, y)
    @test Va > Vs * (1 + 1e-3)
    @test Va - Vs ≈ -2 * sum(d for d in dets if d < 0)
    # the signed volume is exact for a closed polyhedron: translation invariant
    shift = repeat([0.3, -0.2, 0.7], nnodes(mesh))
    @test total_volume(SignedVolume(), mesh, y .+ shift) ≈ Vs rtol = 1e-12
    @test !(total_volume(AbsVolume(), mesh, y .+ shift) ≈ Va)
    # both agree on the (star-shaped) reference sphere
    @test total_volume(SignedVolume(), mesh, mesh.X0) ≈ total_volume(AbsVolume(), mesh, mesh.X0) rtol = 1e-14
end
