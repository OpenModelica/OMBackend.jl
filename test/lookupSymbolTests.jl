#= The generated callbacks index the state vector by a name quoted at the build (`lookuptableStates[:x]`), not by a
   Symbol made from a String at every evaluation (`Symbol("x")`): a when's condition runs after every step. =#
using Test
import OMBackend
import OMFrontend

"""
The calls `Symbol(\"...\")` of a String literal in `ex`, outside the `name = ...` keyword of the system's
constructor (run once, at the build).
"""
_symbolCalls(@nospecialize(ex))::Int =
  !(ex isa Expr) || (ex.head === :kw && ex.args[1] === :name) ? 0 :
    (ex.head === :call && length(ex.args) == 2 && ex.args[1] === :Symbol && ex.args[2] isa String) +
    sum(_symbolCalls, ex.args; init = 0)

@testset "Callbacks index the states by quoted names" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    model WhenLookups
      Real x(start = 1, fixed = true);
      Real v(start = 0, fixed = true);
      Boolean low;
      Integer bounces(start = 0, fixed = true);
      Integer lows(start = 0, fixed = true);
    equation
      der(x) = v;
      der(v) = -9.81;
      low = x < 0.5;
      when x < 0 then
        reinit(v, -0.8 * pre(v));
        bounces = pre(bounces) + 1;
      end when;
      when change(low) then
        lows = pre(lows) + 1;
      end when;
    end WhenLookups;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("WhenLookups", OMFrontend.translateToSCode(program); scalarize = true)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = true)
  local code = [v[1] for (k, v) in OMBackend.COMPILED_MODELS_MTK if occursin("WhenLookups", String(k))]
  @test !isempty(code)
  @test all(c -> _symbolCalls(c) == 0, code)
  #= the first bounce at sqrt(2 / 9.81) = 0.45, the next at 0.45 + 2 * 0.8 * 4.43 / 9.81 = 1.17; x below 0.5 from 0.32
     to 0.45 and again from 0.45 on: low changes at 0.32 and 0.45 (up at the bounce) and 0.63 =#
  local sol = OMBackend.simulate("WhenLookups"; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  @test OMBackend.variableValues(sol, "bounces")[end] == 1
end
