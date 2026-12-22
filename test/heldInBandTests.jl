#= A cluster's mixed system with no consistent mode while a relation is held by its hysteresis band: the search
   (CodeGeneration._search!) varies that relation too, and its literal value counts as consistent. A level rising to
   a port with Modelica.Fluid.Vessels' port logic: s's band edge is located first, regularFlow = level >= h stays
   false in its band, and neither inFlow mode is consistent; the event iteration failed at t = 0.1 (MSL
   TanksWithOverflow at its overflow port after the connection sets' order changed). Analytic values.
   Models/HeldInBand.mo. =#
using Test
import OMBackend
import OMFrontend

@testset "A relation held by its band is searched" begin
  local file = joinpath(@__DIR__, "Models", "HeldInBand.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("HeldInBand.Port",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("HeldInBand.Port"); tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  @test sol(0.05; idxs = :level) ≈ 5.95 atol = 1.0e-6
  @test sol(1.0; idxs = :level) ≈ 6.45 atol = 1.0e-6
  @test [sol(t; idxs = :regularFlow) for t in (0.05, 0.5)] == [0.0, 1.0]
  @test sol(0.5; idxs = :m) == -0.5
end

@testset "A signal at rest on a relation's boundary" begin
  #= the hysteresis at a tolerance of 1e-12 was 1e-16, below the signal's rounding: events at 686 of the steps and
     y(1) = 0.5085 on the ModelingToolkit route; on the array route MSL SimpleTriacCircuit's time stood still =#
  local file = joinpath(@__DIR__, "Models", "HeldInBand.mo")
  local name = OMBackend.canonicalName("HeldInBand.AtRest")
  for scalarize in (false, true)
    OMBackend.forgetModel(name)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("HeldInBand.AtRest",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize)
    @test (name in OMBackend.ARRAY_PRESERVE_DE_MODELS) == !scalarize
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1.0e-12)
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "y")[end] ≈ 0.5 atol = 1.0e-9
    #= an event saves its time twice, the array route's start too =#
    @test allunique(filter(>(0), sol.t))
  end
  #= the tolerance's from 1e-9 on; a shorter span's, whatever the tolerance =#
  local CG = OMBackend.CodeGeneration
  @test CG._hysteresis(1.0e-12) == CG._hysteresis(1.0e-9) == 1.0e-4 * 1.0e-9
  @test CG._hysteresis(1.0e-6) == 1.0e-4 * 1.0e-6
  @test CG._hysteresis(1.0e-12, 5.0e-9) == 1.0e-4 * (5.0e-9 / 500)
end
