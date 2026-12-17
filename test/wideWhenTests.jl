#= A when on a vector of conditions (`when e then`, e a vector): over WIDE_WHEN_CONDITION elements its rise test is
   `any` over the elements' range, not a `||` nested once per element, and its condition's statements are a loop
   (ScalableTestSuite ManyEventsManyConditions: the code grew with N, and its compilation faster than N). =#
using Test
import OMBackend
import OMFrontend

"The number of `||` nodes in `ex`."
_orNodes(@nospecialize(ex))::Int = ex isa Expr ? (ex.head === :||) + sum(_orNodes, ex.args; init = 0) : 0

"The number of calls of the function `f` in `ex`."
_callNodes(@nospecialize(ex), f::Function)::Int =
  ex isa Expr ? (ex.head === :call && ex.args[1] === f) + sum(y -> _callNodes(y, f), ex.args; init = 0) : 0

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
  #= scalarized: per N, the calls of relations (`_rel`) and of the hold's tests (`_pending`) in the code. The N whens
     of one shape roll into loops (their conditions too: a relation's number varies as a subscript), and the hold tests
     the N others' range at once: as many calls at N = 40 as at N = 10 =#
  local calls = Dict{Int, Tuple{Int, Int}}()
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
    scalar && (calls[wide ? 40 : 10] = (_callNodes(code, OMBackend.CodeGeneration.ArrayPreserveDE._rel),
                                         _callNodes(code, OMBackend.CodeGeneration.ArrayPreserveDE._pending)))
    local sol = OMBackend.simulate(name; tspan = (0.0, 0.95))
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "v")[end] == 9
  end
  @test calls[40] == calls[10]
end
