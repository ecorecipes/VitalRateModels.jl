using Aqua
using Test
using VitalRateModels

@testset "Aqua.jl quality checks" begin
    Aqua.test_all(VitalRateModels)
end
