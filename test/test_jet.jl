using JET
using VitalRateModels
using Test

@testset "JET static analysis" begin
    JET.test_package(VitalRateModels; target_modules = (VitalRateModels,), toplevel_logger = nothing)
end
