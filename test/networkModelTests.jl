#= Author: John Tinnerholm

   What the network models of OpenIPSL needed: Complex equations in the branches of an if-equation, starts from chains of
   Complex parameters, a loop's unknowns that are elements of an array and take their aliases' starts, initial algorithms
   the initial system reads, an event that replaces a stiff row of a loop, and an initial solve whose scales do not settle. =#
using Test
import OMBackend
import OMFrontend

const _NETWORK_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package Network
    operator record Complex
      Real re;
      Real im;
      encapsulated operator 'constructor'
        function fromReal
          import Network.Complex;
          input Real re;
          input Real im = 0;
          output Complex result(re = re, im = im);
        algorithm
          annotation(Inline = true);
        end fromReal;
      end 'constructor';
      encapsulated operator '-'
        function subtract
          import Network.Complex;
          input Complex c1;
          input Complex c2;
          output Complex c3;
        algorithm
          c3 := Complex(c1.re - c2.re, c1.im - c2.im);
        end subtract;
      end '-';
      encapsulated operator '*'
        function multiply
          import Network.Complex;
          input Complex c1;
          input Complex c2;
          output Complex c3;
        algorithm
          c3 := Complex(c1.re * c2.re - c1.im * c2.im, c1.re * c2.im + c1.im * c2.re);
        end multiply;
      end '*';
    end Complex;

    model OpeningLine "Complex equations in the branches: a line open from 0.3 to 0.6"
      parameter Complex Z = Complex(0.1, 0.2);
      parameter Complex Y = Complex(0, 0.1);
      Complex vs;
      Complex is;
      Complex vr;
      Complex ir;
      Real x(start = 1, fixed = true);
    equation
      der(x) = ir.re - x;
      vs = Complex(1, 0.1 * x);
      vr = Complex(0, 0) - ir * Complex(1, 0.5);
      if time >= 0.3 and time < 0.6 then
        is = Complex(0, 0);
        ir = Complex(0, 0);
      else
        vs - vr = Z * (is - vs * Y);
        vr - vs = Z * (ir - vr * Y);
      end if;
    end OpeningLine;

    model Cleared "a short circuit of 1e-16 ohm from 0.3 to 0.6 in a nonlinear loop, cleared at 0.6"
      parameter Real R = 1e-16;
      Real x(start = 0, fixed = true);
      Real v(start = 1);
      Real i;
      Real e;
      Real load(start = 0.5);
    equation
      der(x) = v - x;
      e = 1 + 0.1 * x;
      e - v = 0.2 * (i + load) + 0.01 * load ^ 3;
      load = 0.5 * v ^ 2 + 0.1 * v;
      if time < 0.3 then
        i = 0;
      elseif time < 0.6 then
        i = v / R;
      else
        i = 0;
      end if;
    end Cleared;

    model ClearedAtZero "a short circuit of 1e-13 ohm cleared at 0.75, where its current is 0: the solution fits both rows"
      parameter Real R = 1e-13;
      Real x(start = 0, fixed = true);
      Real v(start = 1);
      Real i;
      Real e;
      Real load(start = 0);
    equation
      der(x) = v - x;
      e = if time < 0.5 then 1.2 elseif time < 0.8 then 1 else 1 + (time - 0.8) ^ 2;
      e - v = 0.2 * (i + load) + 0.01 * load ^ 3;
      load = v ^ 2 - 1;
      if time < 0.25 then
        i = 0;
      elseif time < 0.75 then
        i = (v - 1) / R;
      else
        i = 0;
      end if;
    end ClearedAtZero;

    model Line
      Real v;
      Real i;
    end Line;

    model AliasStarts "v^2 - 3 v + 2 = 0 has the roots 1 and 2: from the buses' start 3 the second"
      Line l[2];
      Real bus1(start = 3);
      Real bus2(start = 3);
      Real x(start = 0, fixed = true);
    equation
      der(x) = l[1].v + l[2].v - x;
      bus1 = l[1].v;
      bus2 = l[2].v;
      for k in 1:2 loop
        l[k].v ^ 2 - 3 * l[k].v + 2 = l[k].i;
        l[k].i = 0;
      end for;
    end AliasStarts;

    function sumAndProduct
      input Real a;
      input Real b;
      output Real s;
      output Real p;
    algorithm
      s := a + b;
      p := a * b;
    end sumAndProduct;

    function turned "a quarter turn of the first two rows, the others 0"
      input Real u[:, :];
      output Real y[size(u, 1), size(u, 2)];
    algorithm
      y := cat(1, {-u[2, :], u[1, :]}, fill(0.0, size(u, 1) - 2, size(u, 2)));
      annotation(Inline = true);
    end turned;

    function power
      input Real v[:];
      input Real i[:];
      output Real p[2];
    algorithm
      p := {v * i, cat(1, {-v[2], v[1]}, fill(0.0, size(v, 1) - 2)) * i};
      annotation(Inline = true);
    end power;

    model Turning "dq rows of three elements, and the power of the first"
      Real i[3, 3](start = {{1, 2, 3}, {0, 0, 0}, {5, 6, 7}}, each fixed = true);
      Real w[3, 3];
      Real v[3] = {2, 1, 0.5};
      Real q[3];
      Real p[2];
    equation
      w = turned(i);
      der(i) = 3 * w;
      q = {i[1, 1], i[2, 1], i[3, 1]};
      p = power(v, q);
    end Turning;

    model SteadyFlux "one steady state of two that are free: b is solved for, a keeps its start"
      Real a(start = 1);
      Real b(start = 2);
    initial equation
      der(b) = 0;
    equation
      der(a) = -a;
      der(b) = 3 * a - b;
    end SteadyFlux;

    model InitialAlgorithms "parameters from a variable and from each other: x starts at 2, z at 8"
      parameter Real p0(fixed = false);
      parameter Real a0(fixed = false);
      parameter Real b0(fixed = false);
      parameter Real c0(fixed = false);
      Real u;
      Real x(start = p0, fixed = true);
      Real z(start = 1);
    initial algorithm
      p0 := u;
    initial equation
      (a0, b0) = sumAndProduct(p0, u);
      c0 = a0 + b0;
      z = c0;
    equation
      u = 2 + 0.1 * time;
      der(x) = -x;
      der(z) = -z;
    end InitialAlgorithms;
  end Network;
"""

"The model `name` of the package, its arrays kept, simulated to `stop`."
function _networkRun(name::String, stop::Float64; kwargs...)
  local model::String = _translateProgram(_NETWORK_MODELS, "Network." * name; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, stop), reltol = 1e-8, kwargs...)
  @test string(sol.retcode) == "Success"
  return sol
end

@testset "Complex equations in the branches of an if-equation" begin
  local sol = _networkRun("OpeningLine", 1.0)
  local (Z, Y) = (0.1 + 0.2im, 0.1im)
  local part(n::String) = OMBackend.variableValues(sol, n)
  local value(n::String) = complex.(part(n * ".re"), part(n * ".im"))
  local (vs, is, vr, ir) = map(value, ("vs", "is", "vr", "ir"))
  #= not the points at the events, on either side of them =#
  local open_::Vector{Bool} = 0.3001 .< sol.t .< 0.5999
  local closed::Vector{Bool} = (sol.t .< 0.2999) .| (sol.t .> 0.6001)
  @test count(open_) > 0 && maximum(abs, ir[open_]) == 0 && maximum(abs, is[open_]) == 0
  @test maximum(abs, (vs .- vr .- Z .* (is .- vs .* Y))[closed]) < 1e-9
  @test maximum(abs, (vr .- vs .- Z .* (ir .- vr .* Y))[closed]) < 1e-9
end

#= The kept factors of the short circuit's row, 1e16, made a step of 1e-16 of the next row's residual: the fault stayed
   on after 0.6 =#
@testset "A stiff row of a loop replaced at an event" begin
  local sol = _networkRun("Cleared", 1.0)
  local (v, i, x, load) = (OMBackend.variableValues(sol, n) for n in ("v", "i", "x", "load"))
  local after::Vector{Bool} = sol.t .> 0.6001
  @test count(after) > 2 && all(iszero, i[after])
  @test minimum(v[after]) > 0.5
  @test maximum(abs, (1 .+ 0.1 .* x .- v .- 0.2 .* load .- 0.01 .* load .^ 3)[after]) < 1e-9
end

@testset "A stiff row of a loop replaced where the solution fits both rows" begin
  #= the end state of a resistance of 1e-6: the old factors accepted every iterate after the event, x = 0.870 =#
  @test _networkRun("ClearedAtZero", 2.0).u[end][1] ≈ 1.14602 rtol = 1e-4
end

@testset "A loop's array elements take the starts of their aliases" begin
  local sol = _networkRun("AliasStarts", 1.0)
  @test _values(sol, ["l[1].v", "l[2].v"]) ≈ [2.0, 2.0] rtol = 1e-9
end

@testset "Rows of matrices, concatenated; scalar products of written-out vectors" begin
  local sol = _networkRun("Turning", 1.0)
  local (c, d) = (cos(3.0), sin(3.0))
  @test _values(sol, ["i[1,1]", "i[1,3]", "i[2,1]", "i[2,3]", "i[3,2]"]) ≈ [c, 3c, d, 3d, 6.0] rtol = 1e-6
  @test _values(sol, ["p[1]", "p[2]"]) ≈ [2c + d + 2.5, -c + 2d] rtol = 1e-6
end

@testset "A steady state among free ones" begin
  local sol = _networkRun("SteadyFlux", 1.0)
  @test OMBackend.variableValues(sol, "a")[1] ≈ 1.0 rtol = 1e-9
  @test OMBackend.variableValues(sol, "b")[1] ≈ 3.0 rtol = 1e-9
end

@testset "Initial algorithms the initial system reads" begin
  local sol = _networkRun("InitialAlgorithms", 1.0)
  @test _values(sol, ["x", "z"]) ≈ [2.0, 8.0] .* exp(-1) rtol = 1e-6
end

@testset "Complex parameters bound by initial equations" begin
  local I = OMBackend.OMJLIR
  local P = OMBackend.Passes
  local complex::I.ModelicaType = I.T_RECORD(:Complex, I.Field[I.Field(:re, I.T_REAL()), I.Field(:im, I.T_REAL())])
  local free::I.VariableAttributes = I.VariableAttributes(nothing, I.BOOLEAN(false), nothing, nothing, nothing, nothing,
                                                          nothing, nothing, nothing)
  local variable(name::String, attributes::I.VariableAttributes, binding) =
    I.Variable(I.ComponentRef(I.CrefPart[I.CrefPart(Symbol(p), I.Subscript[], I.T_REAL()) for p in split(name, '.')]), I.T_REAL(),
               I.PARAMETER(), binding, attributes, I.NO_DIRECTION, false, I.NOT_CONNECTOR, I.NO_SOURCE, :model)
  local whole(name::Symbol) = I.CREF(I.ComponentRef(name, complex), complex)
  local variables::I.VariableSet = I.VariableSet()
  for name in ("z.re", "z.im", "w.re", "w.im")
    push!(variables, variable(name, free, nothing))
  end
  push!(variables, variable("r", I.NO_ATTRIBUTES, I.REAL(2.0)))
  #= a whole Complex value is free where its parts are =#
  @test P.IndexReduction.readsFreeParameter(whole(:z), variables, Set{Symbol}())
  local r::I.Expression = I.CREF(I.ComponentRef(:r, I.T_REAL()), I.T_REAL())
  local polar::I.Expression = I.CALL(Symbol("Modelica.ComplexMath.fromPolar"), I.Expression[r, I.REAL(0.0)], complex, I.FUNCTION_CALL)
  @test I.toString.(P.complexParts(polar)) == ("(r * cos(0.0))", "(r * sin(0.0))")
  local record(lhs::I.Expression, rhs::I.Expression) = I.RECORD_EQUATION(lhs, rhs, complex, 2, I.NO_SOURCE, I.DEFAULT_ATTRIBUTES)
  #= w reads z, which the equation after it binds =#
  local equations::Vector{I.Equation} = I.Equation[record(whole(:w), whole(:z)), record(whole(:z), polar)]
  local lowered::I.Model = I.Model("M", variables, I.Partition[], I.Partition[], I.ClockKind[], I.ModelicaFunction[], nothing,
                                   I.StructuralMode[], I.StructuralTransition[], nothing)
  @test isempty(P.bindRecordParameters!(lowered, equations))
  @test I.toString(variables[Symbol("w.re")].binding) == "z.re"
  @test !P.IndexReduction.readsFreeParameter(whole(:w), variables, Set{Symbol}())
end

#= A step that grows with every evaluation: the scales never settle, and it solved again until the stack was used up =#
@testset "An initial system whose scales do not settle" begin
  local APD = OMBackend.CodeGeneration.ArrayPreserveDE
  local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local residual!::Function = (r::AbstractVector, z::AbstractVector) -> begin
    calls[] += 1
    r[1] = 1 + (z[1] - 1) / calls[]
    nothing
  end
  local (ok::Bool, _, _) = APD.scaledTrustRegionSolve(residual!, [1.0], [1.0], 5)
  @test !ok
  @test calls[] < 1000
end
