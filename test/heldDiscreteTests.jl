#= A discrete Real is a state with a zero derivative. Where an event moves the integrator to its time, the solver
   interpolates every state, and the dense output of a constant can be off by an ulp: a discrete Real changed at
   events that do not write it (MSL TraceSubstances.RoomCO2WithControls: the table's next event time 15.0 became
   15.000000000000002 at a controller's event, and ModelicaStandardTables compares it with ==). Every continuous
   callback moves the integrator with the held discretes put back now (HeldBack, integralDiscretes.jl). The values
   are compared exactly: repeated additions, as the when-equations compute them. Models/HeldDiscretes.mo. =#
using Test
import OMBackend
import OMFrontend

"""The values `sym` takes in `sol`, after each instant (the last entry of a repeated time), without repetitions."""
function heldDiscreteValues(sol, sym::Symbol)::Vector{Float64}
  local values::Vector{Float64} = Float64[]
  for i::Int in eachindex(sol.t)
    (i == lastindex(sol.t) || sol.t[i + 1] != sol.t[i]) || continue
    local v::Float64 = sol[sym][i]
    (isempty(values) || values[end] != v) && push!(values, v)
  end
  return values
end

function heldDiscreteRun(model::String; scalarize::Bool = true)
  local file::String = joinpath(@__DIR__, "Models", "HeldDiscretes.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(model, OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize)
  return OMBackend.simulate(OMBackend.canonicalName(model); tspan = (0.0, 2.0), reltol = 1.0e-6)
end

@testset "Held discretes keep their values where an event moves the integrator" begin
  local third::Float64 = 1 / 3
  @testset "with a re-initialization at each event" begin
    local sol = heldDiscreteRun("HeldDiscretes.NextEventBetweenCrossings")
    @test string(sol.retcode) == "Success"
    @test heldDiscreteValues(sol, :next) == accumulate(+, fill(third, 7))
  end
  @testset "an ODE: no re-initialization" begin
    local sol = heldDiscreteRun("HeldDiscretes.NextEventBetweenWhens")
    @test string(sol.retcode) == "Success"
    @test heldDiscreteValues(sol, :next) == accumulate(+, fill(third, 7))
    @test heldDiscreteValues(sol, :count) == accumulate(+, vcat(0.0, fill(0.1, 13)))
  end
end

#= omc master: k 1 until 0.5, 2 after. The array path read an algorithm's discrete outputs from its event log only: k
   stayed 1 (no event at 0.5). The scalar path does not build the model (a tuple call's Integer output). =#
@testset "an Integer output of a tuple call, between the events (array)" begin
  local sol = heldDiscreteRun("HeldDiscretes.TupleCallInteger"; scalarize = false)
  local k = OMBackend.variableValues(sol, "k")
  @test all(k[i] == (sol.t[i] <= 0.5 ? 1.0 : 2.0) for i in eachindex(sol.t) if abs(sol.t[i] - 0.5) > 1e-6)
  @test k[end] == 2.0
end

#= y = {x, 0.5} before x = 0.5, {0.5, x} after. The scalar path left `({y[1], y[2]}, s) = sort2(...)` a tuple residual,
   the code a Tuple minus a Num (MethodError; Buildings EquipmentEnable's CDL Reals.Sort). =#
@testset "an array output of a tuple call (scalar)" begin
  local sol = heldDiscreteRun("HeldDiscretes.TupleCallArray")
  @test isapprox([OMBackend.variableValues(sol, v)[end] for v in ("y[1]", "y[2]", "s")], [0.5, 2.0, 2.5]; rtol = 1.0e-6)
end

#= y false from u < 0.0005 (0.7429, 1.7429) to u > 0.001 (0.7601, 1.7601). The scalar path, with no states and no
   step bound, stepped 0 -> 1 -> 2 and its crossings, checked 0.1 s apart, missed both dips (Buildings OnOff's
   ySetOn: dips of 8 s each 180 s missed); relationStepKwargs bounds the step at span/500, OpenModelica's output
   intervals, where its solver stops (the array code 9/500: its crossings checked as often; Buildings CHPs
   EnergyConversion's fuel flow, a kink inside a step of 9/500 of the span, 3 % off between the step ends). =#
@testset "a hysteresis's short dip, no states ($(scalarize ? "scalar" : "array"))" for scalarize in (true, false)
  local sol = heldDiscreteRun("HeldDiscretes.HysteresisDip"; scalarize)
  local y = OMBackend.variableValues(sol, "y")
  @test any(y[i] == 0.0 for i in eachindex(sol.t) if 0.7 < sol.t[i] < 0.8)
  @test any(y[i] == 0.0 for i in eachindex(sol.t) if 1.7 < sol.t[i] < 1.8)
  scalarize && @test maximum(diff(sol.t)) <= (1 + 1.0e-9) * 2.0 / 500
end

#= y = time - 0.15 after 0.3. The delay's history holds mu at the step ends, linear between them; with no events the
   steps grew to 0.5 s and y was 0.38 off (Buildings ReliefFan: its damper closed 1.7 s late). relationStepKwargs bounds
   a model with delay() at span/500, OpenModelica's output intervals: 7e-7. =#
@testset "a moving average's delay history (scalar)" begin
  local sol = heldDiscreteRun("HeldDiscretes.MovingAverageRamp")
  local y = OMBackend.variableValues(sol, "y")
  @test maximum(abs(y[i] - (sol.t[i] - 0.15)) for i in eachindex(sol.t) if sol.t[i] > 0.35) < 1.0e-5
end

#= spatialDistribution() had no lowering: KeyError :spatialDistribution at the first right-hand side (Buildings
   PlugFlowPipe and the models with pipes, 16). The saved points read its history up to their time. =#
@testset "a spatialDistribution's transport (scalar)" begin
  local sol = heldDiscreteRun("HeldDiscretes.SpatialTransport")
  local out1 = OMBackend.variableValues(sol, "out1")
  @test maximum(abs(out1[i] - max(0.0, sol.t[i] - 1.0)) for i in eachindex(sol.t)) < 1.0e-6
  @test isapprox(OMBackend.variableValues(sol, "w")[end], 0.5; atol = 1.0e-6)
end

#= omc master: next 0.75, 1.5, 2.25; on true, false, true. The tuple left side was refused ("this assignment in a
   self-scheduling time when": Buildings OccupancySchedule, 9 models); the call runs once per event. pre() of an
   array was refused too (Buildings Wang2005Occupancy's random state, `pre({state[1], ...})`); omc: r 0,
   0.6198183199364479, 0.1825825482354811. =#
@testset "a tuple equation in a self-scheduling time when (scalar)" begin
  local sol = heldDiscreteRun("HeldDiscretes.SelfSchedTuple")
  @test heldDiscreteValues(sol, :next) == [0.75, 1.5, 2.25]
  @test heldDiscreteValues(sol, :on) == [1.0, 0.0, 1.0]
  @test isapprox(heldDiscreteValues(heldDiscreteRun("HeldDiscretes.SelfSchedArrayPre"), :r),
                 [0.0, 0.6198183199364479, 0.1825825482354811]; atol = 1.0e-12)
end
