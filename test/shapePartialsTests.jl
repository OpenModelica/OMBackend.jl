#= Author: John Tinnerholm

   The choice of dummy derivatives on the blocks of an array of components (IndexReduction: `partialDerivative!`, a
   block's Jacobian entries by the shape of its equations; `chooseDummies` without the points no numeric choice can
   use). ScalableTestSuite's SteamPipe, one block a volume with MSL Media's IF97 density, threw and caught
   NotHandled 8 to 10 times a volume (the derivative function's call differentiated by its argument) and made a
   generic point for the whole pipe: 15.3 of the 20 s of N = 1280, 0.44 s after. Here four volumes of a gas whose
   density is a function with a derivative function (not inlined, its derivative function's call not differentiated:
   the NotHandled path), each from its own start: the preferred states stay the states, and each volume follows its
   own analytic solution. An equation of `time` beside an alias, one shape. =#
using Test
import OMBackend
import OMFrontend

@testset "Dummy derivatives of an array of components: blocks of one shape" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package ShapePartials
      function rho
        input Real p;
        input Real h;
        output Real d;
      algorithm
        d := 0;
        for i in 1:2 loop
          d := d + p / (0.8 * h);
        end for;
        annotation(derivative = rho_der);
      end rho;
      function rho_der
        input Real p;
        input Real h;
        input Real dp;
        input Real dh;
        output Real dd;
      algorithm
        dd := 0;
        for i in 1:2 loop
          dd := dd + dp / (0.8 * h) - p * dh / (0.8 * h * h);
        end for;
      end rho_der;
      model M
        parameter Integer N = 4;
        Real p[N](each stateSelect = StateSelect.prefer, start = {1e5, 2e5, 3e5, 4e5}, each fixed = true);
        Real h[N](each stateSelect = StateSelect.prefer, each start = 3e5, each fixed = true);
        Real m[N];
        Real e[N];
        Real d[N];
        Real clock;
        Real alias;
      equation
        clock = time;
        alias = clock;
        for i in 1:N loop
          d[i] = rho(p[i], h[i]);
          m[i] = d[i];
          e[i] = m[i] * h[i] - p[i];
          der(m[i]) = 0.01 * i;
          der(e[i]) = 0.01 * i * 4e5;
        end for;
      end M;
    end ShapePartials;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ShapePartials.M", OMFrontend.translateToSCode(program); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("ShapePartials.M")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local sol = OMBackend.simulate(name; tspan = (0.0, 2.0), reltol = 1e-9, abstol = 1e-9, overwriteCache = true)
  @test string(sol.retcode) == "Success"
  #= the states: p and h of each volume =#
  @test length(sol.u[1]) == 8
  #= an equation of time and an alias of it are one shape (`clock = time`, `alias = clock`): each its own derivative =#
  @test isapprox(OMBackend.variableValues(sol, "alias")[end], 2.0; rtol = 1e-9)
  #= m = p / (0.4 h), e = 0.6 m h: m(t) = m0 + c t, e(t) = e0 + 4e5 c t, h = e / (0.6 m), p = 0.4 m h; the volumes
     start at their own pressures =#
  for i in 1:4
    local m0::Float64 = 1e5 * i / (0.4 * 3e5)
    local e0::Float64 = 0.6 * m0 * 3e5
    local c::Float64 = 0.01 * i
    local (m::Float64, e::Float64) = (m0 + 2.0 * c, e0 + 2.0 * 4e5 * c)
    local h::Float64 = e / (0.6 * m)
    @test isapprox(OMBackend.variableValues(sol, "h[$i]")[end], h; rtol = 1e-6)
    @test isapprox(OMBackend.variableValues(sol, "p[$i]")[end], 0.4 * m * h; rtol = 1e-6)
    @test isapprox(OMBackend.variableValues(sol, "m[$i]")[end], m; rtol = 1e-6)
  end
end
