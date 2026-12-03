#= Parametric initial equations that call a function of the model, solved at the build
   (solveParametricInitialEquations!). The function wrappers are bound in CodeGeneration, not in
   MTK_CodeGenerationUtil: evaluated there, the call was an UndefVarError and the free parameter
   kept its start value (MSL Fluid HeatExchangerSimulation's dp_nominal from
   `sum(WallFriction.pressureLoss_m_flow(...))`, HeatingSystem's valve Av from
   `valveCharacteristic(opening_nominal)`, FluxTubes ThreePhaseTransformerWithRectifier's
   filter coefficients from `CriticalDamping(order)`). =#
using Test
import OMBackend
import OMFrontend

const var"@Modelica_str" = OMFrontend.OpenModelicaParser.var"@Modelica_str"

const PARAMETRIC_INIT_FUNCTIONS = Modelica"""
package ParametricInitFunctions
  function twice
    input Real u[:];
    output Real y[size(u, 1)];
  algorithm
    y := 2 * u;
  end twice;
  function square
    input Real u;
    output Real y;
  algorithm
    y := u * u;
  end square;
  model FunctionOfFree
    parameter Real a[3] = {1, 2, 3};
    parameter Real p(start = 1, fixed = false) "sum(twice(a)) = 12: an array-valued call";
    parameter Real q(start = 1, fixed = false) "square(q) = 4: Newton on a call of the free one";
    Real x(start = 1, fixed = true);
    Real z(start = 1, fixed = true);
  initial equation
    p = sum(twice(a));
    square(q) = 4;
  equation
    der(x) = -p * x;
    der(z) = -q * z;
  end FunctionOfFree;
  function fromName "k for the name of k's value, else 0 (a String argument: Buildings' borefield SHAgfun)"
    input String s;
    input Real k;
    output Real y;
  algorithm
    y := if s == String(k) then k else 0;
  end fromName;
  function positive "u, asserted positive (Buildings' splineDerivatives: its abscissa increasing)"
    input Real u;
    output Real y;
  algorithm
    assert(u > 0, "u must be positive");
    y := u;
  end positive;
  model FreeOfStringParameter
    parameter Real k = 2;
    parameter String s = String(k);
    parameter Real p(fixed = false) "fromName(s, k) = 2: a String parameter the build does not evaluate; no start (Buildings' timSer)";
    parameter Real q(start = 1, fixed = false) "positive(p) / 2 = 1: read as 0 by the initialization, the assert";
    Real x(start = 1, fixed = true);
  initial equation
    p = fromName(s, k);
    q = positive(p) / 2;
  equation
    der(x) = -q * x;
  end FreeOfStringParameter;
end ParametricInitFunctions;
"""

@testset "Parametric initial equations calling the model's functions" begin
  local scode = OMFrontend.translateToSCode(PARAMETRIC_INIT_FUNCTIONS)
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ParametricInitFunctions.FunctionOfFree", scode; scalarize = true)
  OMBackend.resetFallbacks!()
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sites::Vector{Symbol} = Symbol[first(r) for r in OMBackend.fallbackSummary()]
  @test !(:parametricInitLhs in sites)
  @test !(:parametricInitNewton in sites)
  local sol = OMBackend.simulate(OMBackend.canonicalName("ParametricInitFunctions.FunctionOfFree"); tspan = (0.0, 0.1),
                                 reltol = 1e-8, abstol = 1e-8)
  @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
  #= p = 12, q = 2: x = exp(-12 t), z = exp(-2 t) =#
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-1.2) rtol = 1e-6
  @test OMBackend.variableValues(sol, "z")[end] ≈ exp(-0.2) rtol = 1e-6
end

#= A free parameter whose equation reads a String parameter the build does not evaluate (Buildings' borefield `timSer =
   temperatureResponseMatrix(..., SHAgfun, ...)`): bound to the equation's other side, computed with the parameters. It
   was left to the initialization, whose residuals read it as 0 first: `kappa = aggregationWeightingFactors(timSer)`
   asserted. =#
@testset "A free parameter of an equation reading a String parameter" begin
  local scode = OMFrontend.translateToSCode(PARAMETRIC_INIT_FUNCTIONS)
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ParametricInitFunctions.FreeOfStringParameter", scode; scalarize = true)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("ParametricInitFunctions.FreeOfStringParameter"); tspan = (0.0, 1.0))
  #= p = 2, q = 1: x = exp(-t) =#
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-1.0) rtol = 1e-5
end
