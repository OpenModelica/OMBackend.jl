#= Author: John Tinnerholm

   The parameters whose translated values a differentiated equation holds (`markFoldedParameters!`): an override of one
   in the array code reached the equation as written and not its derivative, a wrong result without a message. Refused
   now, as of a structural parameter; one the derivative does not read is overridden as before. So too a parameter behind a
   variable of parameters alone, and one known as zero whose terms went. =#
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

      model Behind "z = -b x: w and s behind b"
        parameter Real w = 2;
        parameter Real s = 1;
        parameter Real gain = 1;
        Real a; Real b; Real y; Real z; Real v;
        Real x(start = 1, fixed = true);
      equation
        a = 2 * w;
        b = a + s;
        der(x) = -x;
        y = b * x;
        z = der(y);
        v = gain * z;
      end Behind;

      model BehindArray "the same with arrays: z = -w {1, 2} x"
        parameter Real w = 2;
        Real a[2]; Real y[2]; Real z[2];
        Real x(start = 1, fixed = true);
      equation
        a = w * {1, 2};
        der(x) = -x;
        y = a * x;
        z = der(y);
      end BehindArray;

      function along "r = e s"
        input Real e[2];
        input Real s;
        output Real r[2];
      algorithm
        r := {e[1] * s, e[2] * s};
        annotation(Inline = true);
      end along;

      model ZeroAxis "the first element of the axis takes s out of r[1]"
        parameter Real e[2] = {0, 1};
        parameter Real gain = 1;
        Real s; Real r[2]; Real d[2]; Real v;
        Real x(start = 1, fixed = true);
      equation
        der(x) = -x;
        s = x^2;
        r = along(e, s);
        d = der(r);
        v = gain * d[2];
      end ZeroAxis;
    end FoldedParameters;"""
  local translated = (model::String) -> begin
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("FoldedParameters." * model, OMFrontend.translateToSCode(program); scalarize = false)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
    local canonical::String = OMBackend.canonicalName("FoldedParameters." * model)
    @test canonical in OMBackend.ARRAY_PRESERVE_DE_MODELS
    canonical
  end
  local firstOf = (model, names, parameters) -> begin
    local sol = OMBackend.simulate(model; tspan = (0.0, 0.1), parameters)
    [OMBackend.variableValues(sol, n)[1] for n in names]
  end
  local name::String = translated("M")
  local first_ = parameters -> firstOf(name, ("y", "z", "v"), parameters)
  @test first_(Dict{String, Any}()) ≈ [8, -8, -32]
  @test first_(Dict("offset" => 2.0, "gain" => 1.0)) ≈ [9, -8, -8]
  @test OMBackend.isTunable(name, ["offset", "gain"])
  for p in ("w", "k")
    @test !OMBackend.isTunable(name, [p])
    @test_throws ErrorException first_(Dict(p => 5.0))
  end

  local behind::String = translated("Behind")
  @test firstOf(behind, ("y", "z", "v"), Dict("gain" => 2.0)) ≈ [5, -5, -10]
  for p in ("w", "s")
    @test !OMBackend.isTunable(behind, [p])
    @test_throws ErrorException firstOf(behind, ("z",), Dict(p => 5.0))
  end

  local arrays::String = translated("BehindArray")
  @test firstOf(arrays, ("y[2]", "z[2]"), Dict{String, Any}()) ≈ [4, -4]
  @test_throws ErrorException firstOf(arrays, ("z[2]",), Dict("w" => 5.0))

  local axis::String = translated("ZeroAxis")
  @test firstOf(axis, ("r[1]", "r[2]", "d[1]", "d[2]", "v"), Dict("gain" => 2.0)) ≈ [0, 1, 0, -2, -4]
  #= the right value or a refusal, never the old value =#
  @test_throws ErrorException firstOf(axis, ("d[1]",), Dict("e[1]" => 1.0))
end
