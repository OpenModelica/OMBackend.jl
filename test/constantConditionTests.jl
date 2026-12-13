#= If-equations of constant conditions resolved before index reduction (Passes.foldConstantConditions!, the switch
   OMBACKEND_CONSTANT_CONDITIONS): MSL Fluid's ClosedVolume with use_portsData = false has
   `regularFlow[i] = fluidLevel >= portsData_height[i]`, 0 >= 0, and its branch `ports[i].p = vessel_ps_static[i]`
   ties two directly connected volumes' pressures. With both branches in the row, index reduction kept both
   pressures states and the port flow had no equation (ModelicaTest TestTemperature2: the flows 0 at the start, then
   NaN). Exact solutions: AlwaysRegular x = exp(-t/2), RegularPorts x = 2 exp(-t/2) - 1. Models/ConstantConditions.mo. =#
using Test
import OMBackend
import OMFrontend

@testset "Constant if-equation conditions" begin
  local file = joinpath(@__DIR__, "Models", "ConstantConditions.mo")
  local IR = OMBackend.OMJLIR
  local scode = OMFrontend.translateToSCode(OMFrontend.parseFile(file))
  local passed = (name::String, scalarize::Bool) -> begin
    local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, scode; scalarize)
    local lowered = OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache))
    OMBackend.Passes.runPasses!(lowered; through = "foldConstantConditions")
  end
  local hasIf = eq -> eq isa IR.IF_EQUATION || (eq isa IR.FOR_EQUATION && any(b -> b isa IR.IF_EQUATION, eq.body))
  #= the branch taken in place of the if-equation: scalarized; arrays kept, in the for-equation, from `{0.0, 0.0} = height` =#
  for scalarize in (true, false)
    @test !any(hasIf, only(passed("ConstantConditions.RegularPorts", scalarize).continuous).equations)
  end
  for (name, exact) in (("ConstantConditions.AlwaysRegular", exp(-1.0)), ("ConstantConditions.RegularPorts", 2 * exp(-1.0) - 1))
    for scalarize in (true, false)
      local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, scode; scalarize)
      OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize)
      local sol = OMBackend.simulate(OMBackend.canonicalName(name); tspan = (0.0, 2.0))
      @test sol.retcode == OMBackend.DifferentialEquations.ReturnCode.Success
      @test isapprox(OMBackend.variableValues(sol, "x")[end], exact; rtol = 1e-5)
      #= x the only state of the array code: y = x is a constraint =#
      scalarize || @test length(sol.u[1]) == 1
    end
  end
  #= x the only state after index reduction (x and y before) =#
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ConstantConditions.RegularPorts", scode)
  local reduced = OMBackend.Passes.runPasses!(OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache)))
  @test Set{Symbol}(v.name for v in reduced.variables if v.kind isa IR.STATE) == Set([:x])
  #= a condition that is not constant stays: `level = time - 1` =#
  @test any(hasIf, only(passed("ConstantConditions.VaryingLevel", true).continuous).equations)
end
