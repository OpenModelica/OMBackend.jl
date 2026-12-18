#= A parameter bound to a parameter with fixed = false (ScalableTestSuite's breakers: `Breaker B[N](Imax = Imax)`,
   `parameter Imax[N](each fixed = false)` given by initial equations): free itself, its binding an initial equation,
   on the array route (before: "a parameter binding depends on a parameter with fixed = false", the MTK route). =#
using Test
import OMBackend
import OMFrontend

@testset "A binding that reads a parameter with fixed = false" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package FreeBinding
      model Decay
        parameter Real k;
        Real x(start = 1, fixed = true);
      equation
        der(x) = -k * x;
      end Decay;
      model Chain
        parameter Integer N = 12;
        parameter Real a[N](each fixed = false);
        parameter Real s(fixed = false);
        parameter Real b = 2 * s;
        Decay d[N](k = a);
        Real y(start = 1, fixed = true);
      initial equation
        for i in 1:N loop
          a[i] = i / N;
        end for;
        s = 0.25;
      equation
        der(y) = -b * y;
      end Chain;
    end FreeBinding;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("FreeBinding.Chain", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  #= the array route =#
  local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Chain"))
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  #= x_i = e^(-i t / N), y = e^(-2 s t) =#
  local N::Int = 12
  for i in (1, 7, N)
    @test OMBackend.variableValues(sol, "d[$i].x")[end] ≈ exp(-i / N) rtol = 1e-4
  end
  @test OMBackend.variableValues(sol, "y")[end] ≈ exp(-0.5) rtol = 1e-4
end
