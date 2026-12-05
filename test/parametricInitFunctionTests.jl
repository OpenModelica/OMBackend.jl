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
  impure function bounds "Two outputs of an impure function (Buildings' clusterBoreholes: k-means from a random start)"
    input Integer n;
    output Integer lo;
    output Integer hi;
  algorithm
    lo := 1;
    hi := n - 1;
  end bounds;
  function grid "Times and squares; the if keeps the frontend from folding it (Buildings' gFunction: tGFun, g)"
    input Integer n;
    output Real t[n];
    output Real y[n];
  algorithm
    for i in 1:n loop
      if n > 0 then
        t[i] := 0.25 * i;
        y[i] := i * i;
      else
        t[i] := 0;
        y[i] := 0;
      end if;
    end for;
  end grid;
  model TablesAtInit "Tuple initial equations; their arrays indexed by pre(k) and by k in a when (Buildings' GFunction models)"
    parameter Integer n = 4;
    final parameter Integer lo(fixed = false);
    final parameter Integer hi(fixed = false);
    final parameter Real tt[n](each fixed = false);
    final parameter Real tab[n](each fixed = false);
    discrete Integer k(start = 1, fixed = true);
    discrete Real tNext(start = 0, fixed = true);
    Real y;
    Real x(start = 0, fixed = true);
  initial equation
    (lo, hi) = bounds(n);
    (tt, tab) = grid(n);
  equation
    y = lo * (tab[pre(k)] + tab[pre(k) + 1]);
    der(x) = y;
    when time >= 0.25 * pre(k) then
      k = min(pre(k) + 1, hi);
      tNext = tt[k + 1];
    end when;
  end TablesAtInit;
  model CoupledFree "L S = 20, L - S/5 = 3, UA = 2 S with UA bound to UA_nominal: L = 4, S = 5, UA_nominal = 10"
    parameter Real L(fixed = false);
    parameter Real S(fixed = false);
    parameter Real UA_nominal(fixed = false);
    parameter Real UA = UA_nominal;
    Real x(start = 1, fixed = true);
  initial equation
    L * S = 20;
    L - S / 5 = 3;
    UA = 2 * S;
  equation
    der(x) = -UA_nominal / 10 * x;
  end CoupledFree;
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

#= Buildings' GFunction models: tuple initial equations of an impure function, `(labels, cluSiz) =
   clusterBoreholes(...)`, and of a pure one with 152 parameter outputs, evaluated once at the build; their arrays
   indexed by an expression of pre(k) in an equation (`dspline[pre(k) + 1]`) and by k in a when (`tGFun[k + 1]`).
   Before: a MethodError on the impure row, an UndefVarError on the indexed arrays. =#
@testset "Tuple initial equations; their arrays indexed by pre(k) and in a when" begin
  local scode = OMFrontend.translateToSCode(PARAMETRIC_INIT_FUNCTIONS)
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ParametricInitFunctions.TablesAtInit", scode; scalarize = true)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("ParametricInitFunctions.TablesAtInit"); tspan = (0.0, 1.0))
  local at(v, t) = OMBackend.variableValues(sol, v)[findfirst(>=(t), sol.t)]
  #= tab = {1, 4, 9, 16}, tt = {0.25, 0.5, 0.75, 1}; k = 1, 2, 3 from t = 0, 0.25, 0.5 =#
  @test [at("y", t) for t in (0.1, 0.3, 0.6, 0.9)] ≈ [5, 13, 25, 25]
  @test [at("tNext", t) for t in (0.3, 0.6)] ≈ [0.75, 1.0]
end

#= Coupled free parameters solved at the build: one read through a bound parameter, the Jacobian singular at the
   start values. =#
@testset "Coupled free parameters through a bound one" begin
  local scode = OMFrontend.translateToSCode(PARAMETRIC_INIT_FUNCTIONS)
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ParametricInitFunctions.CoupledFree", scode; scalarize = true)
  @test_logs (:debug, r"solved 3 coupled free parameters") min_level = Base.CoreLogging.Debug match_mode = :any begin
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  end
  local sol = OMBackend.simulate(OMBackend.canonicalName("ParametricInitFunctions.CoupledFree"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-1.0) rtol = 1e-5
end

#= The free parameters an initial equation reads through bound ones, found by their names: the bindings substituted and
   evaluated again for each equation took 49 s of 460 equations reading a window's glass data. =#
@testset "Free parameters read through bindings" begin
  isdefined(@__MODULE__, :BackendTestMocks) || include(joinpath(@__DIR__, "BackendTestMocks.jl"))
  local M = BackendTestMocks
  local SC = OMBackend.SimCode
  local U = OMBackend.CodeGeneration.MTK_CodeGenerationUtil
  local add = (a::String, b::String) -> SC.BINARY(M.simCref(a), SC.OP_ADD, M.simCref(b))
  #= c = a + b, a = f + c and b = g + a (a cycle through a), f and g free, x a state =#
  local simCode = M.mockSimCode([M.simVar("f", SC.PARAMETER(nothing)), M.simVar("g", SC.PARAMETER(nothing)),
                                 M.simVar("a", SC.PARAMETER(add("f", "c"))), M.simVar("b", SC.PARAMETER(add("g", "a"))),
                                 M.simVar("c", SC.PARAMETER(add("a", "b"))), M.simVar("x", SC.STATE())])
  local memo = Dict{String, U.OrderedSet{String}}()
  local names = U.OrderedSet{String}()
  @test !U._freeParametersRead!(names, add("c", "x"), simCode, memo)
  @test Set(names) == Set(["f", "g"])
  #= the names the substitution leaves =#
  local free = (n::String) -> n in ("f", "g")
  @test Set(filter(free, U._referenceNames(OMBackend.CodeGeneration._substituteBoundParameters(add("c", "x"), simCode)))) ==
        Set(names)
  #= a parameter met on a cycle is not kept; read again, the same names =#
  @test isempty(memo)
  local again = U.OrderedSet{String}()
  U._freeParametersRead!(again, M.simCref("b"), simCode, memo)
  @test Set(again) == Set(["f", "g"])
  #= a chain without a cycle: kept for the next equation =#
  local chain = M.mockSimCode([M.simVar("f", SC.PARAMETER(nothing)), M.simVar("g", SC.PARAMETER(nothing)),
                               M.simVar("a", SC.PARAMETER(add("f", "g"))), M.simVar("b", SC.PARAMETER(add("a", "a")))])
  local chainMemo = Dict{String, U.OrderedSet{String}}()
  @test U._freeParametersRead!(U.OrderedSet{String}(), M.simCref("b"), chain, chainMemo)
  @test Set(keys(chainMemo)) == Set(["a", "b"]) && Set(chainMemo["b"]) == Set(["f", "g"])
end
