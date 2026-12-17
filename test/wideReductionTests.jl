#= A sum of more than MAX_ELEMENT_TERMS (1000) elements on the array route: a reduction's terms grow with the model,
   up to MAX_REDUCTION_TERMS (ScalableTestSuite's heat exchangers, `QtotA = sum(QA)` of 1279 elements, went the scalar
   route). The value's repeated subexpressions are found in one pass (`_SubexpressionTable`): over the fold of 1100
   nested `+` they were quadratic. =#
using Test
import OMBackend
import OMFrontend

@testset "A sum of more than MAX_ELEMENT_TERMS elements" begin
  @test OMBackend.Passes.MAX_ELEMENT_TERMS < 1100 <= OMBackend.Passes.MAX_REDUCTION_TERMS
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package WideSum
      model Sums
        parameter Integer N = 1100;
        Real x[N](start = {k / N for k in 1:N}, each fixed = true);
        Real y;
        Real z;
      equation
        der(x) = -x;
        y = sum(x);
        z = sum(x[k] * k for k in 1:N);
      end Sums;
    end WideSum;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("WideSum.Sums", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  #= the array route =#
  local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Sums"))
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  #= x[k] = k / N e^-t: y = (N + 1) / 2 e^-t, z = (N + 1)(2N + 1) / 6 e^-t =#
  local N::Int = 1100
  @test OMBackend.variableValues(sol, "y")[end] ≈ (N + 1) / 2 * exp(-1.0) rtol = 1e-5
  @test OMBackend.variableValues(sol, "z")[end] ≈ (N + 1) * (2N + 1) / 6 * exp(-1.0) rtol = 1e-5
end
