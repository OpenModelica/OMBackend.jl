#= Author: John Tinnerholm

   Two runs the array code stopped that OpenModelica finishes: an event whose sweep has no fixed point until pre() is
   updated (`_settleThroughPre!`, MSL Rotational.HeatLosses' OneWayClutch), and a state past the end of a function's
   range by rounding at the end of a step (`_stepBackWithinTolerance!`, MSL InverseIncompressible_sh_T). =#
using Test
import OMBackend
import OMFrontend

const _EVENT_EDGE_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package EventEdges
    model Slides "locked until sa reaches 1.0001, then sliding with sa between 1 and 1.0001"
      Real x(start = 0, fixed = true);
      Real y(start = 0, fixed = true);
      Real sa;
      Boolean slides(start = false, fixed = true);
    equation
      der(x) = 1;
      sa = if slides then 1 + 1e-5 * x else x;
      slides = sa > 1.0001 or pre(slides) and sa > 1;
      der(y) = if slides then 1 else 0;
    end Slides;

    function upTo
      input Real x;
      input Real limit;
      output Real y;
    algorithm
      assert(x <= limit, "past the limit");
      y := 2 * x;
    end upTo;

    model AtLimit
      parameter Real limit = 1 - 1e-13;
      Real x(start = 0, fixed = true);
      Real y;
    equation
      der(x) = 1;
      y = upTo(x, limit);
    end AtLimit;
  end EventEdges;"""

"The array model `name` of the package translated and simulated to `tstop`; its solution."
function _eventEdgeRun(name::String, tstop::Float64; parameters = Dict{String, Any}())
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(_EVENT_EDGE_MODELS); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  @test OMBackend.canonicalName(name) in OMBackend.ARRAY_PRESERVE_DE_MODELS
  return OMBackend.simulate(name; tspan = (0.0, tstop), reltol = 1e-6, parameters)
end

@testset "An event that settles once pre() is updated" begin
  local sol = _eventEdgeRun("EventEdges.Slides", 2.0)
  @test string(sol.retcode) == "Success"
  @test OMBackend.variableValues(sol, "y")[end] ≈ 2 - 1.0001 atol = 1e-6
  @test OMBackend.variableValues(sol, "sa")[end] ≈ 1 + 2e-5 atol = 1e-9
end

@testset "A state past a function's range by rounding at a step's end" begin
  local sol = _eventEdgeRun("EventEdges.AtLimit", 1.0)
  @test string(sol.retcode) == "Success"
  @test sol.t[end] == 1.0
  @test OMBackend.variableValues(sol, "y")[end] ≈ 2 atol = 1e-9
  #= past it by more than the tolerance: the function's error =#
  @test_throws Exception _eventEdgeRun("EventEdges.AtLimit", 1.0; parameters = Dict("limit" => 0.9))
end
