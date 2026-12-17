#= An unknown of the initial system that starts at 0 and is solved far from it (ScalableTestSuite BreakerNetwork:
   `parameter Imax[N](each fixed = false)`, `Imax[i] = 1e9` for the breakers that never open). Scale 1 from its zero
   start: the finite differences stepped 1.5e-8, below the rounding of `Imax[1] - 1e9`, the Jacobian was 0 and the
   initialization stalled; the array route declined the model, the MTK route failed in the simulation. =#
using Test
import OMBackend
import OMFrontend

@testset "An initial unknown solved far from its zero start" begin
  local AP = OMBackend.CodeGeneration.ArrayPreserveDE
  local one! = (res, z) -> (res[1] = z[1] - 1e9; nothing)
  local (ok, z, _) = AP.scaledTrustRegionSolve(one!, [0.0], [1.0])
  @test ok && z[1] == 1e9
  local two! = (res, z) -> (res[1] = z[1] - 1e9; res[2] = z[2] - 7 / 6; nothing)
  local (ok2, z2, _) = AP.scaledTrustRegionSolve(two!, [0.0, 0.0], [1.0, 1.0])
  @test ok2 && z2[1] == 1e9 && z2[2] ≈ 7 / 6

  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package LargeInitial
      model Limit
        parameter Real Imax;
        input Real x;
        Real y = min(x, Imax);
      end Limit;
      model Limits
        parameter Real lim[3](each fixed = false);
        Real x;
        Limit l[3](Imax = lim, each x = x);
      initial equation
        x = 0;
        for i in 1:1 loop
          lim[i] = 1e9;
        end for;
        lim[2] = 2;
        lim[3] = 1;
      equation
        der(x) = 1;
      end Limits;
    end LargeInitial;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LargeInitial.Limits", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  local names = [k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Limits")]
  @test length(names) == 1
  local sol = OMBackend.simulate(only(names); tspan = (0.0, 1.5))
  @test string(sol.retcode) == "Success"
  @test OMBackend.variableValues(sol, "l[1].y")[end] ≈ 1.5 rtol = 1e-6
  @test OMBackend.variableValues(sol, "l[2].y")[end] ≈ 1.5 rtol = 1e-6
  @test OMBackend.variableValues(sol, "l[3].y")[end] ≈ 1.0 rtol = 1e-6
end
