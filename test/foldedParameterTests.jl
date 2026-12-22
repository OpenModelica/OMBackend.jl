#= Author: John Tinnerholm

   The parameters whose translated values a differentiated equation holds (`markFoldedParameters!`): an override of one
   in the array code reached the equation as written and not its derivative, a wrong result without a message. Refused
   now, as of a structural parameter; one the derivative does not read is overridden as before. =#
using Test
import OMBackend
import OMFrontend

@testset "Overrides of parameters in differentiated equations" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package FoldedParameters
      model M
        parameter Real k = 2;
        parameter Real w = 3 * k;
        parameter Real offset = 1;
        parameter Real gain = 4;
        Real x(start = 1, fixed = true);
        Real y; Real z; Real v;
      equation
        der(x) = -x;
        y = w * x + x^2 + offset;
        z = der(y);
        v = gain * z;
      end M;
    end FoldedParameters;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("FoldedParameters.M", OMFrontend.translateToSCode(program); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("FoldedParameters.M")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local first_ = (parameters) -> begin
    local sol = OMBackend.simulate(name; tspan = (0.0, 0.1), parameters)
    [OMBackend.variableValues(sol, n)[1] for n in ("y", "z", "v")]
  end
  @test first_(Dict{String, Any}()) ≈ [8, -8, -32]
  @test first_(Dict("offset" => 2.0, "gain" => 1.0)) ≈ [9, -8, -8]
  @test OMBackend.isTunable(name, ["offset", "gain"])
  for p in ("w", "k")
    @test !OMBackend.isTunable(name, [p])
    @test_throws ErrorException first_(Dict(p => 5.0))
  end
end
