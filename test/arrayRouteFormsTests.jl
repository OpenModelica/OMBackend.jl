#= Forms that sent a model from the array route to the scalarized one, whose build costs 10 to 15 s in a new process
   (ModelicaTest 4.1.0: 19 models). Each model against its analytic values. =#
using Test
import OMBackend
import OMFrontend

const _ARRAY_ROUTE_FORMS = OMFrontend.OpenModelicaParser.Modelica"""
  package Forms
    function power "u^n, without a derivative annotation: a loop, an early return, an if"
      input Real u;
      input Integer n;
      output Real y;
    protected
      Real factor;
    algorithm
      if n == 0 then
        y := 1;
        return;
      end if;
      factor := if u < 0 then -u else u;
      y := 1;
      for i in 1:n loop
        y := y * factor;
      end for;
      if u < 0 and mod(n, 2) == 1 then
        y := -y;
      end if;
      annotation(smoothOrder = 5);
    end power;

    model Derivatives "of a function's algorithm, once and twice"
      Real y = power(sin(time) - 0.2, 3);
      Real dy = der(y);
      Real ddy = der(dy);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
    end Derivatives;

    function lookup "Linear interpolation: the value and the interval"
      input Real x[:];
      input Real y[size(x, 1)];
      input Real u;
      output Real v;
      output Integer i;
    algorithm
      i := 1;
      while i < size(x, 1) - 1 and u >= x[i + 1] loop
        i := i + 1;
      end while;
      v := y[i] + (y[i + 1] - y[i]) * (u - x[i]) / (x[i + 1] - x[i]);
      annotation(smoothOrder = 1);
    end lookup;

    function polynomial "sum(c[k] * u^(k - 1)), and u^a of a Real exponent, sqrt(b) of a constant"
      input Real c[:];
      input Real u;
      input Real a;
      input Real b;
      output Real y;
    algorithm
      y := 0;
      for k in 1:size(c, 1) loop
        y := y + c[k] * u ^ (k - 1) + sqrt(b);
      end for;
      for i in 1:1 loop
        y := y + u ^ a;
      end for;
    end polynomial;

    model Powers "at a base of 0 and below"
      Real y = polynomial({1, 2, 3}, time - 0.5, 2.0, 0.0);
      Real dy = der(y);
      Real ddy = der(dy);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
    end Powers;

    function powerSum "calls power, which has no derivative either"
      input Real u;
      output Real y;
    algorithm
      y := 0;
      for i in 1:2 loop
        y := y + power(u, i);
      end for;
    end powerSum;

    model Nested "the called function's derivative asked for first"
      Real z = power(time, 2);
      Real dz = der(z);
      Real y = powerSum(time);
      Real dy = der(y);
      Real ddy = der(dy);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
    end Nested;

    function pair "two outputs, with a derivative annotation"
      input Real u;
      output Real a;
      output Real b;
    algorithm
      a := 0;
      b := 0;
      for i in 1:2 loop
        a := a + u;
        b := b + u ^ 2;
      end for;
      annotation(derivative = pairDerivative);
    end pair;

    function pairDerivative "1 added to a's, to tell it from one of the algorithm"
      input Real u;
      input Real du;
      output Real da;
      output Real db;
    algorithm
      da := 2 * du + 1;
      db := 4 * u * du;
      for i in 1:2 loop
        db := db + 0;
      end for;
    end pairDerivative;

    model AnnotatedPair
      Real a, b;
      Real da = der(a);
      Real db = der(b);
      Real x(start = 0, fixed = true);
    equation
      (a, b) = pair(time);
      der(x) = 1;
    end AnnotatedPair;

    function overElements "a loop over the elements of a Real vector: no derivative by its algorithm"
      input Real v[:];
      output Real y;
    algorithm
      y := 0;
      for r in v loop
        y := y + r;
      end for;
    end overElements;

    model OverElements
      Real y = overElements({time, 2 * time});
    end OverElements;

    model TupleDerivative "of a function of two outputs, one an Integer"
      Real v;
      Integer i;
      Real dv = der(v);
      Real x(start = 0, fixed = true);
    equation
      (v, i) = lookup({0, 1, 3}, {0, 1, 9}, 2 * time);
      der(x) = 1;
    end TupleDerivative;

    function both
      input Real u;
      output Real a;
      output Real b;
    algorithm
      a := u + 1;
      b := 0;
      for i in 1:2 loop
        b := b + u;
      end for;
    end both;

    model SharedOutput "one unknown from the first output of either call"
      Real a = 3 + time;
      Real u[2];
      Real b[2];
      Real x(start = 0, fixed = true);
    equation
      (a, b[1]) = both(u[1]);
      (a, b[2]) = both(u[2]);
      der(x) = b[1] - b[2] + 1;
    end SharedOutput;

    function double "without an expression to run into"
      input Real u;
      output Real y;
    algorithm
      y := 0;
      for i in 1:2 loop
        y := y + u;
      end for;
    end double;

    model RangeElement "a variable array bound to a range of Reals"
      Real T[5] = 0:0.25:1;
      Real r[5];
      Real x(start = 0, fixed = true);
    equation
      for k in 1:5 loop
        r[k] = double(T[k]) + time;
      end for;
      der(x) = r[2] + r[3];
    end RangeElement;

    function planar
      input Real e[3];
      input Real angle;
      output Real T[3, 3];
    algorithm
      T := [e] * transpose([e]) + (identity(3) - [e] * transpose([e])) * cos(angle) - skew(e) * sin(angle);
    end planar;

    function column "through a statement, so that it does not run into one expression"
      input Real angle;
      output Real c[3];
    protected
      Real T[3, 3];
    algorithm
      T := planar({0, 0, 1}, angle);
      for i in 1:3 loop
        c[i] := T[i, 1];
      end for;
    end column;

    model ParameterValue "a parameter whose function promotes a vector to a matrix"
      parameter Real c[3] = column(0.3);
      Real x[3](start = c, each fixed = true);
    equation
      der(x) = c;
    end ParameterValue;

    model Divisor "a loop whose unknown is a divisor, 0 at the start"
      parameter Real A = 1e-4;
      Real V = 5 * time;
      Real B, G, R, Phi, mu, N;
      Real x(start = 0, fixed = true);
    equation
      Phi = B * A;
      V = Phi * R;
      R = 1 / G;
      mu = 1 + (499 + 24000 * N) / (1 + 9.38 * N + N ^ 9.6);
      N = abs(B / 0.7);
      G = 1.25663706212e-6 * mu * A / 0.01;
      der(x) = B;
    end Divisor;

    function friction "asserts at a density of 0"
      input Real dp;
      input Real rho;
      input Real mu;
      output Real m;
    algorithm
      assert(rho > 0 and mu > 0, "friction: rho = " + String(rho));
      m := dp * rho / mu * 1e-6;
    end friction;

    model Domain "a loop whose function asserts at the start values"
      Real rho, mu, dp;
      Real x(start = 0, fixed = true);
    equation
      rho = 1000 + 1e-3 * dp;
      mu = 1e-3 * sqrt(1 + 1e-6 * dp ^ 2) * (rho / 1000) ^ 2;
      friction(dp, rho, mu) = 1 + time;
      der(x) = dp;
    end Domain;

    model Port "a tank's ports, each an equation that reads the flow only where it flows out"
      parameter Real height[2] = {0.5, 0.8};
      Real level(start = 0, fixed = true);
      Real m[2](each start = 0);
      Boolean above[2];
    equation
      der(level) = 1;
      for i in 1:2 loop
        above[i] = level >= height[i];
        if above[i] then
          0 = level - height[i] + 0.1 - noEvent(if m[i] < 0 then m[i] ^ 2 else 0);
        else
          m[i] = 0;
        end if;
      end for;
    end Port;

    model TwoVolumes "of one pressure, both steady at the start, the temperature given"
      Real p1(start = 1), p2(start = 1), m(start = 0), T(start = 1);
    initial equation
      der(p1) = 0;
      der(p2) = 0;
      T = 3;
    equation
      p1 = p2;
      der(p1) = 6 - m;
      2 * der(p2) = m - T * p2;
      der(T) = 0.1 * (3 - T);
    end TwoVolumes;

    function scaledOne "a C function of a name another model has too"
      input Real u;
      output Real y;
      external "C" y = omjlTestScale(u) annotation(Include = "double omjlTestScale(double u) { return 2 * u; }");
    end scaledOne;

    function scaledTwo
      input Real u[:];
      output Real y;
      external "C" y = omjlTestScale(u, size(u, 1))
        annotation(Include = "double omjlTestScale(const double* u, int n) { return 3 * u[n - 1]; }");
    end scaledTwo;

    model FirstC
      Real x(start = 0, fixed = true);
    equation
      der(x) = scaledOne(1.0);
    end FirstC;

    model SecondC
      Real x(start = 0, fixed = true);
    equation
      der(x) = scaledTwo({0.0, 1.0});
    end SecondC;

    model Always "polar coordinates of a mass whose position and velocity are the states"
      Real r[2](start = {1, 0}, each fixed = true, each stateSelect = StateSelect.always);
      Real v[2](start = {0, 1}, each fixed = true, each stateSelect = StateSelect.always);
      Real T[2, 2], phi, s, w, sd;
    equation
      T = {{cos(phi), -sin(phi)}, {sin(phi), cos(phi)}};
      r = T * {s, 0};
      w = der(phi);
      sd = der(s);
      der(r) = v;
      der(v) = -r;
    end Always;

    model FixedPhase "an Integer variable of fixed = false that a constant gives"
      Integer phase(start = 1, fixed = false);
      Real x(start = 0, fixed = true);
    equation
      phase = 1;
      der(x) = if phase == 1 then 1 else 2;
    end FixedPhase;
  end Forms;
"""

"An integrator at a step from `tprev` to `t`, for `AssertCrossings`."
struct _StepAt{P} <: OMBackend.CodeGeneration.DiffEqBase.SciMLBase.DEIntegrator{Nothing, true, Vector{Float64}, Float64}
  tprev::Float64
  t::Float64
  p::P
end

"The model `Forms.<model>` on the array route, its values of `names` at `stop`."
function _formValues(model::String, names::Vector{String}, stop::Float64)::Vector{Float64}
  local name::String = _translateProgram(_ARRAY_ROUTE_FORMS, "Forms.$(model)"; scalarized = false)
  @test _arrayPathTaken(name)
  return _values(OMBackend.simulate(name; tspan = (0.0, stop), reltol = 1e-9, abstol = 1e-9), names)
end

@testset "Forms the array route takes" begin
  @testset "Derivatives of a function's algorithm" begin
    for t::Float64 in (0.1, 0.7)   #= u < 0 and u > 0 =#
      local (s::Float64, c::Float64) = (sin(t) - 0.2, cos(t))
      @test _formValues("Derivatives", ["y", "dy", "ddy"], t) ≈ [s^3, 3 * s^2 * c, 6 * s * c^2 - 3 * s^2 * sin(t)] rtol = 1e-9
    end
    @test _formValues("TupleDerivative", ["v", "i", "dv"], 0.3) ≈ [0.6, 1.0, 2.0] rtol = 1e-9
    @test _formValues("TupleDerivative", ["v", "i", "dv"], 1.0) ≈ [5.0, 2.0, 8.0] rtol = 1e-9
  end
  @testset "Rules in a function's algorithm" begin
    for u::Float64 in (-0.3, 0.0, 0.2)
      @test _formValues("Powers", ["y", "dy", "ddy"], u + 0.5) ≈ [1 + 2u + 4u^2, 2 + 8u, 8.0] rtol = 1e-9
    end
    @test _formValues("Nested", ["z", "dz", "y", "dy", "ddy"], 0.4) ≈ [0.16, 0.8, 0.56, 1.8, 2.0] rtol = 1e-9
    @test _formValues("AnnotatedPair", ["a", "b", "da", "db"], 0.4) ≈ [0.8, 0.32, 3.0, 1.6] rtol = 1e-9
    #= no derivative, not one of 0 =#
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("Forms.OverElements", OMFrontend.translateToSCode(_ARRAY_ROUTE_FORMS);
                                                        scalarize = false)
    local lowered = Base.get_extension(OMBackend, :OMBackendOMFrontendExt).lowerFlatModel(fm;
                                                                                          functions = OMFrontend.cacheToFunctionList(cache))
    local byName = Dict(f.name => f for f in lowered.functions)
    local f = only(f for f in lowered.functions if endswith(String(f.name), "overElements"))
    @test OMBackend.Passes.IndexReduction.algorithmDerivative(f, byName) === nothing
  end
  @testset "Two calls that share an output" begin
    @test _formValues("SharedOutput", ["u[1]", "u[2]", "b[1]", "b[2]", "x"], 0.5) ≈ [2.5, 2.5, 5.0, 5.0, 0.5] rtol = 1e-8
  end
  @testset "Parameters and constants" begin
    @test _formValues("RangeElement", ["T[2]", "r[2]", "r[5]"], 0.5) ≈ [0.25, 1.0, 2.5]
    @test _formValues("ParameterValue", ["x[1]", "x[2]", "x[3]"], 1.0) ≈ 2 .* [cos(0.3), -sin(0.3), 0.0] atol = 1e-8
    @test _formValues("FixedPhase", ["phase", "x"], 1.0) ≈ [1.0, 1.0] rtol = 1e-8
  end
  @testset "Loops from start values outside their domain" begin
    local (B::Float64, R::Float64, V::Float64) = Tuple(_formValues("Divisor", ["B", "R", "V"], 1.0))
    local N::Float64 = B / 0.7
    @test V ≈ 5.0 && B * 1e-4 * R ≈ V
    @test R ≈ 0.01 / (1.25663706212e-6 * 1e-4 * (1 + (499 + 24000 * N) / (1 + 9.38 * N + N^9.6))) rtol = 1e-7
    local (rho::Float64, mu::Float64, dp::Float64) = Tuple(_formValues("Domain", ["rho", "mu", "dp"], 1.0))
    @test rho ≈ 1000 + 1e-3 * dp && mu ≈ 1e-3 * sqrt(1 + 1e-6 * dp^2) * (rho / 1000)^2 && dp * rho / mu * 1e-6 ≈ 2.0
  end
  @testset "A loop whose residual does not read its unknown at the start value" begin
    @test _formValues("Port", ["m[1]", "m[2]"], 0.7) ≈ [-sqrt(0.3), 0.0] rtol = 1e-8
    @test _formValues("Port", ["m[1]", "m[2]"], 1.0) ≈ [-sqrt(0.6), -sqrt(0.3)] rtol = 1e-8
  end
  #= the relation of an assert that crossed at the end of the last step starts the next one with the sign after its crossing:
     one that hovers on its boundary by a loop's round-off ended every step an ulp after the last (ModelicaTest
     TestInitialization); a crossing back within the step is still one =#
  @testset "An assert's relation that crossed at the step's start" begin
    local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
    local crossings = AG.AssertCrossings((out, u, t, integrator) -> (out .= -1.0; nothing))
    local out::Vector{Float64} = zeros(3)
    local state = (; assertCrossed = ([-Inf, 0.5, 0.5 - 1e-12], Int8[0, 1, 1]))
    crossings(out, Float64[], 0.5, _StepAt(0.5, 0.6, (; state)))
    @test out == [-1.0, 1.0, 1.0]
    crossings(out, Float64[], 0.6, _StepAt(0.5, 0.6, (; state)))
    @test out == [-1.0, -1.0, -1.0]
    crossings(out, Float64[], 0.6, _StepAt(0.6, 0.7, (; state)))
    @test out == [-1.0, -1.0, -1.0]
  end
  @testset "Redundant initial equations" begin
    local holds::Function = OMBackend.CodeGeneration.ArrayPreserveDE._redundantHolds
    @test holds(1.0e-6, [1.0e-6], [1.0e5]) && holds(1.0e-6, [0.0], [0.0])
    @test holds(5.0e-6, [5.0e-6], [1.0e5]) && !holds(5.0e-6, [1.0], [1.0e5])
    @test !holds(0.5, [0.5, 0.0], [1.0e6, 0.5])   #= v = 0 for v = 0.5 = der(s) at s = 1e6 =#
  end
  @testset "Initial equations of one derivative" begin
    @test _formValues("TwoVolumes", ["p1", "p2", "T", "m"], 1.0) ≈ [2.0, 2.0, 3.0, 6.0] rtol = 1e-8
  end
  @testset "External C functions of the model" begin
    @test _formValues("FirstC", ["x"], 1.0) ≈ [2.0] rtol = 1e-8
    @test _formValues("SecondC", ["x"], 1.0) ≈ [3.0] rtol = 1e-8
    #= a table by the model's own usertab, stored by rows and by columns =#
    local AC::Module = OMBackend.CodeGeneration.AlgorithmicCodeGeneration
    local library::String = AC._includeLibrary(raw"""annotation(Include = "
      static double rows[] = {0, 1, 2, 3, 4, 5};
      int usertab(char* name, int kind, int dim[], int* colWise, double** table) {
        *table = rows; *colWise = name[0] == 'c'; dim[0] = 3; dim[1] = 2;
        return kind != 1;
      }")""")
    local made(kind) = AC.UsertabConstructor((args...) -> args, library, Cint(kind))
    @test made(1)("NoName", "rows", zeros(0, 2), 0, 2, 7) == ("NoName", "NoName", [0.0 1.0; 2.0 3.0; 4.0 5.0], 3, 2, 7)
    @test made(1)("NoName", "columns", zeros(0, 2), 0, 2) == ("NoName", "NoName", [0.0 2.0 4.0; 1.0 3.0 5.0], 2, 3)
    @test made(1)("data.txt", "rows", zeros(0, 2), 0, 2) == ("data.txt", "rows", zeros(0, 2), 0, 2)
    @test_throws ErrorException made(2)("NoName", "rows", zeros(0, 2), 0, 2)
  end
  @testset "StateSelect.always" begin
    @test _formValues("Always", ["r[1]", "r[2]", "s"], 0.5) ≈ [cos(0.5), sin(0.5), 1.0] rtol = 1e-7
  end
end
