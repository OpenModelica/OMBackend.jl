#= A call statement in a when body (Modelica.Utilities.Streams.print) runs once when the when fires. The event
   iteration's passes rerun a fired body until the discrete values settle: each pass printed again (ScalableTestSuite
   BreakerNetwork_3_Array: 9 lines for its 2 breakers that open). =#
using Test
import OMBackend
import OMFrontend

@testset "A when body's call runs once per firing" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package WhenCallOnce
      function say
        input String s;
        input String fileName = "";
      external "C" ModelicaInternal_print(s, fileName) annotation(Library = "ModelicaExternalC");
      end say;
      model Breaker
        Real x(start = 0, fixed = true);
        Boolean open(start = false, fixed = true);
        discrete Real G(start = 1, fixed = true);
        Real i = G * x;
      equation
        der(x) = 1;
        when i > 0.5 then
          open = true;
        end when;
        when pre(open) then
          G = 1e-6;
          say("opens at " + String(time));
        end when;
      end Breaker;
    end WhenCallOnce;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("WhenCallOnce.Breaker", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  local names = [k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Breaker")]
  @test length(names) == 1
  local out = tempname()
  local sol = open(out, "w") do io
    redirect_stdout(io) do
      local s = OMBackend.simulate(only(names); tspan = (0.0, 1.0))
      #= the C library's buffer: stdout a file (the suite), not a terminal =#
      Base.Libc.flush_cstdio()
      s
    end
  end
  @test string(sol.retcode) == "Success"
  local printed = filter(l -> startswith(l, "opens at"), readlines(out))
  @test printed == ["opens at 0.5"]
  @test OMBackend.variableValues(sol, "i")[end] ≈ 1e-6 rtol = 1e-6
end
