#= Author: John Tinnerholm

   Loops of network models: an event that replaces a stiff row of a loop, and an initial solve whose scales do not settle. =#
using Test
import OMBackend
import OMFrontend

const _NETWORK_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package Network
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
