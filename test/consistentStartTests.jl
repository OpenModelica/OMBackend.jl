#= Author: John Tinnerholm

   Starts of PowerSystems' machines and converters: a steady state whose equations have slope 0 at the start values, and
   ideal switches whose relations cycle when all of them change at once. =#
using Test
import OMBackend
import OMFrontend

const _CONSISTENT_START_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package Starts
    model Machine
      Real i(start = 0);
      Real w(start = 0);
    initial equation
      der(i) = 0;
      der(w) = 0;
    equation
      0.02 * der(i) + (0.06 * w + 0.6) * i = 0.4;
      der(w) = 0.06 * i ^ 2 - 1;
    end Machine;

    model Switches
      parameter Real M[3, 3] = [1, -1, 0; 0, 1, 3; 3, -3, 1];
      parameter Real q[3] = {2, -3, 1};
      Real s[3](each start = 0);
      Real z[3];
      Real w[3];
    initial equation
      der(s) = zeros(3);
    equation
      for k in 1:3 loop
        z[k] = if s[k] > 0 then s[k] else 0;
        w[k] = if s[k] > 0 then 0 else -s[k];
        der(s[k]) = w[k] - M[k, 1] * z[1] - M[k, 2] * z[2] - M[k, 3] * z[3] - q[k];
      end for;
    end Switches;

    model OppositeSwitches
      extends Switches(M = [2, 1, -3; 2, 2, -3; -1, 2, 2], q = {3, 2, -3});
    end OppositeSwitches;

    partial model Bridge
      constant Real a = sqrt(2 / 3);
      constant Real b = sqrt(1 / 2);
      constant Real c = sqrt(1 / 3);
      parameter Real P[3, 3] = [a, -a / 2, -a / 2; 0, b, -b; c, c, c];
      parameter Real V = 0.5;
      parameter Real e = 1e-4;
      Real i[3](each start = 0);
      Real j[3];
      Real v[3];
      Real s[3](each start = 0.5);
    initial equation
      der(i) = 314 * {-i[2], i[1], 0};
    equation
      j = transpose(P) * i;
      der(i) = 314 * ({2, 0, 0} - P * v - 0.05 * i);
    end Bridge;

    model Rectifier
      extends Bridge;
    equation
      for k in 1:3 loop
        if s[k] > V then
          v[k] = e * s[k] + (1 - e) * V;
          j[k] = s[k] - (1 - e) * V;
        elseif s[k] < -V then
          v[k] = e * s[k] - (1 - e) * V;
          j[k] = s[k] + (1 - e) * V;
        else
          v[k] = s[k];
          j[k] = e * s[k];
        end if;
      end for;
    end Rectifier;

    model RectifierMiddleSecond
      extends Bridge;
    equation
      for k in 1:3 loop
        if s[k] > V then
          v[k] = e * s[k] + (1 - e) * V;
          j[k] = s[k] - (1 - e) * V;
        elseif s[k] >= -V then
          v[k] = s[k];
          j[k] = e * s[k];
        else
          v[k] = e * s[k] - (1 - e) * V;
          j[k] = s[k] + (1 - e) * V;
        end if;
      end for;
    end RectifierMiddleSecond;

    model TwoRoots "x = 1 or 10 with the k of the initial algorithm, 20 with its start value; 1 from x's start. homotopy(): its continuation solves the loop first"
      discrete Real k(start = 0);
      Real x(start = 1.2);
      Real y;
    initial equation
      y = 2;
    initial algorithm
      k := integer(y - 1.5) + 1;
    equation
      when time > 100 then
        k = pre(k) + 1;
      end when;
      (1 - k) * (x - 20) + k * (x - 1) * (x - 10) = 0;
      der(y) = -homotopy(x, 1);
    end TwoRoots;
  end Starts;
"""

@testset "A start whose equations have slope 0 at the start values" begin
  local APD = OMBackend.CodeGeneration.ArrayPreserveDE
  local (ok::Bool, z::Vector{Float64}, _) =
    APD.scaledTrustRegionSolve((r, x) -> (r[1] = 0.06 * x[1]^2 - 1; nothing), [0.0], [1.0])
  @test ok && abs(0.06 * z[1]^2 - 1) < 1e-9
  local model::String = _translateProgram(_CONSISTENT_START_MODELS, "Starts.Machine"; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, 0.01))
  local (i::Float64, w::Float64) = (OMBackend.variableValues(sol, "i")[1], OMBackend.variableValues(sol, "w")[1])
  @test abs(i) ≈ sqrt(1 / 0.06) rtol = 1e-8
  @test (0.06 * w + 0.6) * i ≈ 0.4 rtol = 1e-8
end

"The values `n[1]`, `n[2]`, `n[3]` per name `n` of `names` at the start of `Starts.<name>`, simulated over a microsecond."
function _startValues(name::String, names::Vector{String})::Vector{Vector{Float64}}
  local model::String = _translateProgram(_CONSISTENT_START_MODELS, "Starts." * name; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, 1e-6))
  return [[OMBackend.variableValues(sol, "$(n)[$(k)]")[1] for k in 1:3] for n in names]
end

@testset "Switches whose relations cycle at the start" begin
  @test _startValues("Switches", ["s"])[1] ≈ [-1.4, 0.6, 0.8] rtol = 1e-8
  #= two of the switches at opposite values on the way =#
  local s::Vector{Float64} = _startValues("OppositeSwitches", ["s"])[1]
  @test max.(-s, 0) ≈ [2 1 -3; 2 2 -3; -1 2 2] * max.(s, 0) .+ [3, 2, -3] rtol = 1e-8

  local P::Matrix{Float64} = [sqrt(2 / 3) * [1 -1/2 -1/2]; sqrt(1 / 2) * [0 1 -1]; sqrt(1 / 3) * [1 1 1]]
  for name in ("Rectifier", "RectifierMiddleSecond")
    local (i::Vector{Float64}, v::Vector{Float64}, arc::Vector{Float64}) = _startValues(name, ["i", "v", "s"])
    #= steady, and each diode on the piece of its characteristic its variable is on =#
    @test maximum(abs, [2, 0, 0] .- P * v .- 0.05 .* i .- [-i[2], i[1], 0]) < 1e-8
    @test v ≈ [clamp(x, -0.5, 0.5) + 1e-4 * (x - clamp(x, -0.5, 0.5)) for x in arc] rtol = 1e-8
    @test P' * i ≈ [1e-4 * clamp(x, -0.5, 0.5) + x - clamp(x, -0.5, 0.5) for x in arc] rtol = 1e-6
  end
end

@testset "A branch tried at the start that is not defined at the point" begin
  local APD = OMBackend.CodeGeneration.ArrayPreserveDE
  local model::String = _translateProgram(_CONSISTENT_START_MODELS, "Starts.Switches"; scalarized = false)
  local p = OMBackend.simulate(model; tspan = (0.0, 1e-6)).prob.p
  local relations::Vector{Bool} = fill(false, length(p.rel))
  #= the first relation does not hold; the solve with it changed leaves a function's domain =#
  local relations!::Function = (z, out, mode) -> (out.z === nothing || (out.z .= 1.0; out.z[1] = -1.0); nothing)
  local first::Vector{Float64} = [1.0, 2.0, 3.0]
  @test APD._consistentRelations!(p, first, (relations, copy(p.evv)), z -> (asin(2.0); (true, z, nothing)), relations!) ==
        (false, first)
end

#= The loop is solved with k = 0 before the initial algorithm has set it: 20, and from there the root 10. Buildings'
   weather data, read with the time of its start values, gave a wet bulb temperature of 913 K for 285 K. =#
@testset "A loop solved before the initial algorithms gave their values" begin
  local model::String = _translateProgram(_CONSISTENT_START_MODELS, "Starts.TwoRoots"; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "x")[end] ≈ 1.0 rtol = 1e-8
  @test OMBackend.variableValues(sol, "y")[end] ≈ 1.0 rtol = 1e-6
end

#= The guess of a freed parameter, its binding, does not evaluate at the translation: the array code refused the model
   ("the start of tab.t_min does not evaluate"), which left the array route for Buildings' BESTEST cases. =#
@testset "A parameter bound to a free one through an external object" begin
  local model::String = _arrayPathTranslate("ArrayPath.TableDriveFreeStart"; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, 1.0))
  @test _values(sol, ["x[1]", "x[2]", "z"]) ≈ [1.0, 2.0, 1.0] rtol = 1e-5
end
