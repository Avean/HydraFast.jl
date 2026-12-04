# Runs every test/test_*.jl file in alphabetical order. Add tests as new files; do not edit
# this runner (several work tracks add test files in parallel).
using HydraFast
using Test

const TESTDIR = @__DIR__
const DATADIR = joinpath(TESTDIR, "data")

@testset "HydraFast" begin
    for f in sort(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(TESTDIR)))
        @testset "$f" begin
            include(joinpath(TESTDIR, f))
        end
    end
end
