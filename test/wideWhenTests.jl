#= A when on a vector of conditions (`when e then`, e a vector): over WIDE_WHEN_CONDITION elements its rise test is
   `any` over the elements' range, not a `||` nested once per element, and its condition's statements are a loop
   (ScalableTestSuite ManyEventsManyConditions: the code grew with N, and its compilation faster than N). =#
using Test
import OMBackend
import OMFrontend

"The number of `||` nodes in `ex`."
_orNodes(@nospecialize(ex))::Int = ex isa Expr ? (ex.head === :||) + sum(_orNodes, ex.args; init = 0) : 0

@testset "A when on a vector of conditions" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package WideWhen
      model Events
        parameter Integer N = 5;
        parameter Integer M = N;
        Real x[N](each start = 0, each fixed = true);
        Boolean e[N](each start = false, each fixed = true);
        Integer v(start = 0, fixed = true);
      equation
        for i in 1:N loop
          der(x[i]) = M / (N + 1 - i);
          when x[i] > 1 then
            e[i] = true;
          end when;
        end for;
        when e then
          v = pre(v) + 1;
        end when;
      end Events;
      model Narrow
        extends Events(N = 10, M = 10);
      end Narrow;
      model Wide
        extends Events(N = 40, M = 10);
      end Wide;
    end WideWhen;
  """
  local scode = OMFrontend.translateToSCode(program)
  #= e[i] rises at t = (N + 1 - i) / M: 9 rises before 0.95, one at a time; v counts them =#
  #= kept arrays: one when on e[N] (its rise test); scalarized: N whens and the one on e[1], ..., e[N], which waits for
     the N others (`_whenDependencies`: its hold test, a `||` over N) =#
  for scalar in (false, true), (model, wide) in (("WideWhen.Narrow", false), ("WideWhen.Wide", true))
    empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM(model, scode; scalarize = scalar)
    #= the array code also for the scalarized model (as OMCompiler's translate) =#
    @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
    local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, last(split(model, '.'))))
    local code = OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE[name][1]
    #= the narrow condition keeps its `||` of 10 elements; the wide one has none of 40 =#
    @test wide ? _orNodes(code) < 10 : _orNodes(code) >= 9
    local sol = OMBackend.simulate(name; tspan = (0.0, 0.95))
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "v")[end] == 9
  end
end
