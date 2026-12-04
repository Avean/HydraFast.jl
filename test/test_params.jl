using HydraFast, Test

@testset "Params and Options" begin
    p = Params()
    @test (p.η, p.κ0, p.κ1, p.σ0, p.α, p.β, p.ξ) == (100.0, 5.0, 50.0, 20.0, 1.0, 5.0, 1.0)
    @test kappa(p, 0.0) == 55.0
    @test kappa(p, 0.3) ≈ 50exp(-1.5) + 5
    @test dkappa(p, 0.3) ≈ -250exp(-1.5)
    o = Options()
    @test (o.integrator, o.volume, o.source, o.clamp, o.volume_formula) ==
          (:euler, :penalty, :legacy, true, :signed)
    @test (o.newton, o.elements, o.threads) == (:full, :analytic, 1)
    @test Options(volume=:constraint).volume === :constraint
    @test_throws ArgumentError Options(volume=:lagrange)
    @test_throws ArgumentError Options(integrator=:rk4)
    @test_throws ArgumentError Options(adaptive=true)
    o2 = Options(o; integrator=:trbdf2, adaptive=true)
    @test o2.integrator == :trbdf2 && o2.adaptive && o2.gtol == o.gtol
    @test isconcretetype(Options) && all(isconcretetype, fieldtypes(Options))
end
