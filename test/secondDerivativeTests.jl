#= The derivative of a derivative function by its annotation of order 2 (MLS 12.7.1), as MSL's tables have them
   (getTable1DValue: getDerTable1DValue, whose derivative(order = 2) is getDer2Table1DValue): 58 tests of ModelicaTest's
   tables differentiate twice, left the array route and had no values of the second derivative. The functions' loops do not
   run into one expression, and the annotated functions are told from a derivative of their bodies by their values: cube2
   has 1 added. =#
using Test
import OMBackend
import OMFrontend

const _SECOND_DERIVATIVE_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package SecondDerivative
    function cube "u^3"
      input Real u;
      input Integer n;
      output Real y;
    algorithm
      y := 1;
      for i in 1:n loop
        y := y * u;
      end for;
      annotation(derivative = cube1);
    end cube;

    function cube1 "3 u^2 du"
      input Real u;
      input Integer n;
      input Real du;
      output Real y;
    algorithm
      y := n * du;
      for i in 2:n loop
        y := y * u;
      end for;
      annotation(derivative(order = 2) = cube2);
    end cube1;

    function cube2 "6 u du^2 + 3 u^2 ddu, and 1"
      input Real u;
      input Integer n;
      input Real du;
      input Real ddu;
      output Real y;
    algorithm
      y := 6 * u * du ^ 2 + 3 * u ^ 2 * ddu + 1;
      for i in 1:n loop
        y := y + 0;
      end for;
    end cube2;

    model Twice "y = sin(t)^3"
      Real u = sin(time);
      Real y = cube(u, 3);
      Real dy = der(y);
      Real ddy = der(dy);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
    end Twice;
  end SecondDerivative;
"""

@testset "The annotated derivative of order 2" begin
  local (s::Float64, c::Float64) = sincos(0.7)
  local expected::Vector{Float64} = [s^3, 3 * s^2 * c, 6 * s * c^2 - 3 * s^3 + 1]
  local name::String = _translateProgram(_SECOND_DERIVATIVE_MODELS, "SecondDerivative.Twice"; scalarized = false)
  @test _arrayPathTaken(name)
  local sol = OMBackend.simulate(name; tspan = (0.0, 0.7))
  @test _values(sol, ["y", "dy", "ddy"]) ≈ expected rtol = 1e-9
end
