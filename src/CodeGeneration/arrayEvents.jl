#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2027, Open Source Modelica Consortium (OSMC),
* c/o Linköpings universitet, Department of Computer and Information Science,
* SE-58183 Linköping, Sweden.
*
* All rights reserved.
*
* THIS PROGRAM IS PROVIDED UNDER THE TERMS OF AGPL VERSION 3 LICENSE OR
* THIS OSMC PUBLIC LICENSE (OSMC-PL) VERSION 1.8.
* ANY USE, REPRODUCTION OR DISTRIBUTION OF THIS PROGRAM CONSTITUTES
* RECIPIENT'S ACCEPTANCE OF THE OSMC PUBLIC LICENSE OR THE GNU AGPL
* VERSION 3, ACCORDING TO RECIPIENTS CHOICE.
*
* The OpenModelica software and the OSMC (Open Source Modelica Consortium)
* Public License (OSMC-PL) are obtained from OSMC, either from the above
* address, from the URLs:
* http://www.openmodelica.org or
* https://github.com/OpenModelica/ or
* http://www.ida.liu.se/projects/OpenModelica,
* and in the OpenModelica distribution.
*
* GNU AGPL version 3 is obtained from:
* https://www.gnu.org/licenses/licenses.html#GPL
*
* This program is distributed WITHOUT ANY WARRANTY; without
* even the implied warranty of MERCHANTABILITY or FITNESS
* FOR A PARTICULAR PURPOSE, EXCEPT AS EXPRESSLY SET FORTH
* IN THE BY RECIPIENT SELECTED SUBSIDIARY LICENSE CONDITIONS OF OSMC-PL.
*
* See the full OSMC Public License conditions for more details.
*
*/ =#

#= The event iteration and the event callbacks of the array models (ArrayPreserveDE): one method for every model, over its
   parameters `p` and the model's code they hold (`p.code`, ArrayModelCode). They were generated into each model's
   module, and compiled again with each (BouncingBall: 0.3 s of its first simulate). The module binds their names to
   them (`_eventFunctionNames`). =#

"""
    _eventBuffers(u, p) -> (du, a)

The buffers into which the event code evaluates the equations at the state `u` (the state derivatives, the algebraic
variables): the parameters' own on Float64 states (`edu`, `ebuf`), so that an event, a condition or a step's check
allocates none (MSL EngineV6: five buffers of 15086 values per event, 56 µs each); fresh ones of u's number type
otherwise. One pair for all: each function of the event code is done with the values it computed into them before it
calls another that fills them (affectCrossing! before `_coincidentCrossings` evaluates the conditions).
"""
_eventBuffers(u::Vector{Float64}, p::ArrayModelParameters)::Tuple{Vector{Float64}, Vector{Float64}} = (p.edu, p.ebuf)

function _eventBuffers(u::AbstractVector{T}, p::ArrayModelParameters)::Tuple{Vector{T}, Vector{T}} where {T}
  return (Vector{T}(undef, length(u)), Vector{T}(undef, length(p.abuf)))
end

"""
    _settle!(du, a, u, p, t, fire, searched = false) -> Bool

One sweep at (u, t): passes with the same pre() until nothing changes (a fired body runs in each: with pre() fixed it
gives the same values). Returns whether they settled. Relations that keep changing (a mixed system that cycles: a
bridge's commutation): the combination of their values that gives itself back (`_searchRelations!`), then the sweeps
from it.
"""
function _settle!(du::AbstractVector, a::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real,
                  fire::Bool, searched::Bool = false)::Bool
  local c::ArrayModelCode = p.code
  p.upre .= u; p.ureinit .= u
  empty!(p.state.whenMemo)
  local rel0::Vector{Bool} = copy(p.rel); local d0::Vector{Float64} = copy(p.d)
  local flips::BitVector = falses(length(rel0))
  fill!(p.state.whenFired, false)
  local quiet::Bool = false
  #= the values before each pass, in buffers of this call (refilled per pass) =#
  local relBefore::Vector{Bool} = similar(p.rel); local dBefore::Vector{Float64} = similar(p.d)
  local rBefore::Vector{Float64} = similar(p.ureinit); local wBefore::Vector{Bool} = similar(p.wnew)
  local eBefore::Vector{Float64} = similar(p.evv)
  for pass::Int in 1:50
    copyto!(relBefore, p.rel); copyto!(dBefore, p.d); copyto!(rBefore, p.ureinit); copyto!(wBefore, p.wnew)
    copyto!(eBefore, p.evv)
    p.state.deferred = false
    p.state.quiet = quiet; quiet = false
    c.equations!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    c.whens!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    if relBefore == p.rel && dBefore == p.d && rBefore == p.ureinit && wBefore == p.wnew && eBefore == p.evv
      p.state.deferred || return true
      #= a when held back for another's body (`_whenDependencies`): the pass changed nothing, what that body wrote has
         reached its condition; it runs in the next pass. Held back there too, by whens that wait for each other
         through their bodies: the next pass runs them all =#
      p.state.quiet && fill!(p.state.whenFired, true)
      quiet = true
    end
    pass > 25 && (flips .|= relBefore .!= p.rel)
    pass > 46 && _traceSettlePass(t, pass, (relBefore, dBefore, eBefore, wBefore, rBefore),
                                  (p.rel, p.d, p.evv, p.wnew, p.ureinit))
  end
  searched && return false
  _searchRelations!(du, a, u, p, t, fire, rel0, d0, flips, c.relationInstance, c.relationSlot) &&
    return _settle!(du, a, u, p, t, fire, true)
  #= none gives itself back: the relations that kept changing hover (`_hover!`), from their values before the sweeps =#
  _hover!(p, findall(flips)) || return false
  p.rel .= rel0; p.d .= d0
  return _settle!(du, a, u, p, t, fire, true)
end

"""
    startSolution!(u, p, t, fire) -> Bool

The initialization's solution at (u, t): the relations, the when-conditions and the discrete variables the equations
compute, with pre() the start values (OpenModelica: pre(v) = v.start for the discrete variables). No when fires on its
condition there, the conditions' values become pre() of the conditions; with fire (initial() true) the bodies of the
whens initial() turns true run. reinit() has no effect.
"""
function startSolution!(u::AbstractVector, p::ArrayModelParameters, t::Real, fire::Bool)::Bool
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
  _settle!(du, a, u, p, t, fire) || return false
  p.ureinit .= u
  p.wcond .= p.wnew
  return true
end

"""
    latchInitialized!(u, p, t, dInit) -> Nothing

After the initialization's solution (`startSolution!`), before the event iteration that follows it: the lifted
clusters' variables back at their initialized values `dInit`, and the when-conditions' latches taken on them. The
solution's sweeps run the clusters with pre() the initialized values (`initialAlgorithms!`): the iteration's first pass.
A when whose condition that pass turns true then fires in the iteration, as in OpenModelica (CDL VariablePulse's
`when trigger then y = u` on `trigger = pre(greThr.y)`: the latch took true, and the TriggeredSampler never sampled).
"""
function latchInitialized!(u::AbstractVector, p::ArrayModelParameters, t::Real, dInit::Vector{Float64})::Nothing
  local c::ArrayModelCode = p.code
  p.d[c.clusterPre] == dInit && return nothing
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
  p.d[c.clusterPre] .= dInit
  c.equations!(du, a, u, p, t, NO_CROSSINGS, false)
  c.whens!(du, a, u, p, t, NO_CROSSINGS, false, false)
  p.wcond .= p.wnew
  return nothing
end

"The most passes `_settleThroughPre!` takes to collect the values an event's sweep goes through."
const PRE_PASSES = 8

"""
    _settleThroughPre!(du, a, u, p, t, fire, start) -> Bool

An event whose sweep has no fixed point with pre() held (`_settle!`), from its relations and hysteresis bands before
the sweep (`start`), the discrete values pre()'s: pre() takes the values the sweep's passes go through, one after the
other, until a sweep from one gives those values back, the end of an event iteration (MLS 8.6: v = pre(v)).
OpenModelica gets there by updating pre() after every pass. MSL's OneWayClutch: `startForward = pre(stuck) and
(sa > tau0_max or pre(startForward) and sa > tau0)` with tau0_max = 1.0001*tau0; where sa reaches tau0_max the clutch
slides, its sa is then between the two, and with pre(startForward) = false it is locked again (Rotational.HeatLosses
stopped at t = 0.53). Whether one was found.
"""
function _settleThroughPre!(du::AbstractVector, a::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real,
                            fire::Bool, start::Tuple{Vector{Bool}, Vector{Float64}})::Bool
  local c::ArrayModelCode = p.code
  local (rel0::Vector{Bool}, hyst0::Vector{Float64}) = start
  local dpre0::Vector{Float64} = copy(p.dpre)
  p.rel .= rel0; p.d .= dpre0; p.hyst .= hyst0
  local passed::Vector{Tuple{Vector{Float64}, Vector{Bool}}} = Tuple{Vector{Float64}, Vector{Bool}}[]
  for _ in 1:PRE_PASSES
    c.equations!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    c.whens!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    (p.d == dpre0 || any(v -> first(v) == p.d, passed)) || push!(passed, (copy(p.d), copy(p.rel)))
  end
  #= first without the search for a combination of the relations (`_searchRelations!`: up to 4096 of them each) =#
  for searched::Bool in (true, false), (d::Vector{Float64}, rel::Vector{Bool}) in passed
    p.hyst .= hyst0; p.dpre .= d; p.d .= d; p.rel .= rel
    _settle!(du, a, u, p, t, fire, searched) && p.d == p.dpre && return true
  end
  p.dpre .= dpre0
  return false
end

"""
    eventIteration!(u, p, t, fire, sampleInstant = false; left = true) -> Bool

Event iteration at (u, t), in sweeps as OpenModelica's updateDiscreteSystem (and the MTK path, relationRefresh.jl):
within a sweep pre() keeps the values from before it, and the relations, equations and fired when bodies are evaluated
again until they settle (an equation reading a variable a when body just set: ch = change(k)); a sweep that changed a
discrete value starts the next one from the new values, until one changes nothing. At a sample instant the samples are
true for the first pass only (OpenModelica's updateDiscreteSystem: functionDAE once, the samples off, then iterated).
reinit() takes effect after the sweep (at the initialization, as OpenModelica, it has none). A sweep that does not
settle: `_settleThroughPre!`.
"""
function eventIteration!(u::AbstractVector, p::ArrayModelParameters, t::Real, fire::Bool, sampleInstant::Bool = false;
                         left::Bool = true)::Bool
  local c::ArrayModelCode = p.code
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
  #= the algebraic variables' left limit: the equations with the relations and discrete values of before the event
     (`left`; a crossing computed it already, before its relations changed: `affectCrossing!`) =#
  if c.usesLeft && left
    c.equations!(du, a, u, p, t, NO_CROSSINGS, false)
    p.aleft .= a
  end
  #= the relations and bands before each sweep, in buffers of this call (refilled per sweep) =#
  local start::Tuple{Vector{Bool}, Vector{Float64}} = (similar(p.rel), similar(p.hyst))
  for _ in 1:50
    p.dpre .= p.d
    copyto!(start[1], p.rel); copyto!(start[2], p.hyst)
    _settle!(du, a, u, p, t, fire) || _settleThroughPre!(du, a, u, p, t, fire, start) || return false
    sampleInstant && fill!(p.sampleActive, false)
    local moved::Bool = !p.initPhase[1] && p.ureinit != u
    moved && (u .= p.ureinit)
    local switched::Bool = p.wnew != p.wcond
    p.wcond .= p.wnew
    (moved || switched || p.d != p.dpre) || return true
    #= pre() in the next sweep: this one's values =#
    c.usesLeft && (p.aleft .= a)
  end
  return false
end

"""
    _structuralChange!(p, k, value) -> Nothing

OMJL's structural change `k` (the module's STRUCTURAL_CHANGES) reached in a when body, with its new value `value` (a
recompilation's; 0 for an explicit transition): the run ends after the event (`_terminateReached!`), and the model's
modes go on from there (`simulateModes`). The first change of the event is the one taken.
"""
function _structuralChange!(p::ArrayModelParameters, k::Int, value::Real)::Nothing
  first(p.state.structural) == 0 && (p.state.structural = (k, Float64(value)))
  return nothing
end

"""
    _terminateReached!(integrator) -> Bool

After an event: a structural change reached (`_structuralChange!`) ends the mode's run (Success: the model goes on in
the next mode), a terminate() reached (its message, p.state.terminated) the run. Whether the run goes on.
"""
function _terminateReached!(integrator::DiffEqBase.DEIntegrator)::Bool
  if first(integrator.p.state.structural) != 0
    _endRun!(integrator, DiffEqBase.SciMLBase.ReturnCode.Success)
    return false
  end
  local message::Union{Nothing, String} = integrator.p.state.terminated
  message === nothing && return true
  integrator.p.state.terminated = nothing
  @info "Modelica terminate() reached" message time = integrator.t
  _endRun!(integrator, DiffEqBase.SciMLBase.ReturnCode.Terminated)
  return false
end

"""
    _endRun!(integrator, retcode) -> Nothing

`terminate!` of `integrator` with `retcode`. In its initialization (an event at the start instant in a callback's
`initialize`: a sample's tick at the start, `_sampleStart!`) the start is kept as a stop: OrdinaryDiffEqCore's first
step size, after the callbacks' initialization, reads the first stop (4.19.1: a BoundsError where terminate! left
none). The solve ends there, no step taken.
"""
function _endRun!(integrator::DiffEqBase.DEIntegrator, retcode::DiffEqBase.SciMLBase.ReturnCode.T)::Nothing
  DiffEqBase.terminate!(integrator, retcode)
  integrator.iter == 0 && DiffEqBase.add_tstop!(integrator, integrator.t)
  return nothing
end

"""
    _eventAt!(integrator, sampleInstant = false; left = true, t = integrator.t) -> Bool

The event iteration at an event during the solve: a model that does not settle (relations switching back and forth)
stops the simulation, as OpenModelica. After an event that changed the equations the next step starts small
(`_restartStep!`): a relation's crossing changed them; a sample instant did where a relation, a discrete variable or the
state changed. Whether the run goes on: not after a terminate() or a structural change (`_terminateReached!`), nor where
the event iteration did not settle. `t`: the time the event iteration is evaluated at, past the integrator's by rounding
where a time event is due at it (`affectCrossing!`).
"""
function _eventAt!(integrator::DiffEqBase.DEIntegrator, sampleInstant::Bool = false;
                  left::Bool = true, t::Float64 = Float64(integrator.t))::Bool
  local p::ArrayModelParameters = integrator.p
  #= the delay() arguments just before the event: their left limits (a jump is recorded after it, `_delayJumps!`) =#
  p.code.nDelays == 0 || _delayLeft!(integrator)
  #= the state just before the event (a reinit moves it): the asserts' left limit =#
  p.state.leftLimit = (Float64(integrator.t), copy(integrator.u))
  #= read at a sample instant only: no copies at another event =#
  local relBefore::Vector{Bool} = sampleInstant ? copy(p.rel) : p.rel
  local dBefore::Vector{Float64} = sampleInstant ? copy(p.d) : p.d
  if eventIteration!(integrator.u, p, t, true, sampleInstant; left)
    _takeGuesses!(p.state.eventRoots, p)
    (!sampleInstant || relBefore != p.rel || dBefore != p.d || p.state.leftLimit[2] != integrator.u) &&
      _restartStep!(integrator)
    return (p.code.hasTerminate || p.code.hasStructural) ? _terminateReached!(integrator) : true
  end
  @error string("[events] the event iteration did not settle at t = ", integrator.t,
                " (relations switching back and forth: a chattering model); the simulation stops")
  _endRun!(integrator, DiffEqBase.SciMLBase.ReturnCode.Failure)
  return false
end

"""
    _terminalEvent!(integrator)

The terminal event (MLS 8.6: terminal() is true at the end of a successful analysis): an event iteration at the final
time with terminal() true, in which the when-branches with it among their triggers run (MSL's ContinuousSignalExtrema,
`when {u <= x, u >= x, terminal()}`; an FFT's `when terminal()`); the discrete values it gives logged at that time.
"""
function _terminalEvent!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local p::ArrayModelParameters = integrator.p
  p.state.terminal = true
  try
    eventIteration!(integrator.u, p, integrator.t, true) ||
      @error string("[events] the terminal event did not settle at t = ", integrator.t)
    _logDiscretes!(p, integrator.t)
  finally
    p.state.terminal = false
  end
  return nothing
end

"""
    conditions!(out, u, t, integrator)

The relations' and when-conditions' crossing functions at (u, t) into `out` (the relations' callback's condition).
Where they throw at a trial point of the event location (an assert, a domain error: `_RHS_STEP_ERRORS`), once more
with `u` held in the box of the step's end points: the dense output's dip past them is the interpolation's, not the
solution's (SystemDynamics World3: a smoothing state 0 and 6.2e-10 at the step's ends, -1.0e-12 between, a table's
input below its grid, Piecewise's assert "Out of range"). An error there stands. The loops with several solutions are first put
back on the step's branches where the search went back in time (`_searchFrom!`).
"""
function conditions!(out::AbstractVector, u::AbstractVector, t::Real,
                     integrator::DiffEqBase.DEIntegrator)::Nothing
  _searchFrom!(integrator.p, t, integrator.t)
  try
    _conditions!(out, u, t, integrator.p)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    local held::Vector{Float64} = clamp.(u, min.(integrator.uprev, integrator.u), max.(integrator.uprev, integrator.u))
    held == u && rethrow()
    _conditions!(out, held, t, integrator.p)
  end
  return nothing
end

"`conditions!` at (u, t) with the parameters `p`."
function _conditions!(out::AbstractVector, u::AbstractVector, t::Real, p::ArrayModelParameters)::Nothing
  local c::ArrayModelCode = p.code
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
  #= with when-equations (`whenCrossings`) crossings! evaluates their conditions too; not while the event iteration
     tries a combination of the relations (`forced`: the lifted clusters' bodies run with it, in whens!) =#
  (c.crossingsOnly || (c.whenCrossings && !p.state.forced)) &&
    (c.crossings!(du, p.abuf, u, p, t, CrossingOut(out), false); return nothing)
  c.equations!(du, a, u, p, t, CrossingOut(out), false)
  c.whens!(du, a, u, p, t, CrossingOut(out), false, false)
  return nothing
end

"At the start of a solve: the relations' hysteresis for its tolerance and span, each relation's band H (`_hover!`)."
function _startHysteresis!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real,
                          integrator::DiffEqBase.DEIntegrator)::Nothing
  local hyst::Vector{Float64} = integrator.p.hyst
  hyst[1] = _OMBACKEND.CodeGeneration._hysteresisFromTolerance(integrator)
  resize!(hyst, 1 + length(integrator.p.rel))
  fill!(view(hyst, 2:length(hyst)), 1.0)
  return nothing
end

"""
    logStepRoots!(integrator)

The loops' roots at the end of an accepted step, logged (_logRoots!). After an event at that time p holds the roots of
the event iteration's passes (the states before the reinit with the new discrete values): the right-hand side at the
state the next step starts from gives the roots the run goes on with. A model with a loop the right-hand side does
not solve (`loopsOutsideRhs`: no state derivative needs it): the equations at the step, each such loop from its roots
of the step before, as omc goes from output point to output point. Its roots stayed the start's, and a read of the
solution started Newton's method from them at every time (Buildings' TDewPoi_TDryBulPhi, pW = exp(...) solved for
T: from the 219 K of t = 0 the first step at 302 K's pressure went to 14000 K, then to log of a negative number). An
error of the equations at a trial point there leaves the last step's roots.
"""
function logStepRoots!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local p::ArrayModelParameters = integrator.p
  local t::Float64 = integrator.t
  local afterEvent::Bool = p.state.leftLimit[1] == t
  _ownRoots!(p, t)
  empty!(p.state.eventRoots)
  if afterEvent || p.code.loopsOutsideRhs
    local u::AbstractVector = integrator.u
    local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
    if afterEvent
      p.code.equations!(du, a, u, p, t, NO_CROSSINGS, false)
    else
      try
        p.code.equations!(du, a, u, p, t, NO_CROSSINGS, false)
      catch err
        err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      end
    end
  end
  _logRoots!(p, t, afterEvent)
  return nothing
end

"The discrete values, the relations and the event-generating functions' values at `t`, logged where they changed."
function _logDiscretes!(p::ArrayModelParameters, t::Real)::Nothing
  local (nd::Int, nr::Int, ne::Int) = (length(p.d), length(p.rel), length(p.evv))
  if !isempty(p.dlog)
    #= compared in place: an entry is made only where a value changed =#
    local logged::Vector{Float64} = p.dlog[end][2]
    (length(logged) == nd + nr + ne && @view(logged[1:nd]) == p.d && @view(logged[(nd + 1):(nd + nr)]) == p.rel &&
     @view(logged[(nd + nr + 1):end]) == p.evv) && return nothing
  end
  local entry::Vector{Float64} = Vector{Float64}(undef, nd + nr + ne)
  copyto!(entry, p.d); copyto!(entry, nd + 1, p.rel, 1, nr); copyto!(entry, nd + nr + 1, p.evv, 1, ne)
  push!(p.dlog, (Float64(t), entry))
  return nothing
end

"""
    _atSampleInstant(p, t, tspan) -> Bool

Whether t is the instant of the sample tick still to come (`sampleStops[2]`). A relation's change there belongs to the
tick's event (`affectSample!` takes the relations literal at the instant), which follows at this time: handled first as
an event of its own, the tick read the values of after the change (a clocked `sample(u)` at the instant of u's step
takes u's left limit, MLS 16.5.1: MSL Clocked BooleanSignals.Sample1). At: within 1e-12 of the run's time scale (its
span, or the time where larger), not of a second: a pulse edge 1e-13 s after a tick is no part of the tick (MSL Spice3
Inverter, a run of 1e-11 s: its sources' edges were dropped). Not a tick that ran (`sampleStops[1]`): it took the
relations at its time, and a threshold an ulp after it is a crossing of its own (MSL SawTooth's
`time >= (pre(count) + 1)*period + startTime` at 1251 * 25e-6, an ulp after the tick of a sample of the same period:
dropped, the reset waited for the end of the step after it, 1e-7 s, and ChopperBuckBoost_DutyCycle's switching every
other period with it).
"""
function _atSampleInstant(p::ArrayModelParameters, t::Real, tspan::Tuple{Real, Real})::Bool
  p.code.nSamples > 0 || return false
  local stops::Vector{Float64} = p.state.sampleStops
  local span::Float64 = abs(tspan[2] - tspan[1])
  local w::Float64 = 1.0e-12 * (isfinite(span) ? max(span, abs(t)) : 1 + abs(t))
  return length(stops) >= 2 && abs(stops[2] - t) <= w
end

"""
The part of t two times differ by that are one but for rounding (`_coincidentCrossings`): twice the band within which a relation of time
holds its value (`_timeRel`), so that the time events it takes are within that band. One further off fell back after the event
and fired again at its time.
"""
const TIME_ROUNDING = 16 * eps(Float64)

"""
    _coincidentCrossings(integrator, events, tl, ul) -> Vector{Int8}

The event's crossings (`events`, as the root finder reports them) with those of the relations that cross within the
event's instant after t (`_instantLength`: 1e-10 * (1 + |t|), the MTK path's coincident time events): their crossing
functions, continued in a straight line from the left limit (tl, ul) through t, change sign by t + that length. The root
finder reports only the crossings at its earliest root; coincident ones, found 7e-13 s apart at reltol 1e-6, were an
event each, with a restart each (MSL EngineV6's cylinders 1 and 6 at dead center: 651 events). Relations of time keep
their exact times, up to rounding (`TIME_ROUNDING`): one due at t = 1 is located at 1.000000000000002, and a crossing
at 1.0000000000000002 came first, with the values of before the time event (MSL Clocked RotationalSample: a clock whose
interval changes from 1 to 3 at t = 1, its angle 1 from the last tick there, ticked once more than in the reference).
"""
function _coincidentCrossings(integrator::DiffEqBase.DEIntegrator, events::AbstractVector{Int8}, tl::Float64,
                              ul::AbstractVector)::Vector{Int8}
  local c::ArrayModelCode = integrator.p.code
  local t::Float64 = integrator.t
  local n::Int = length(events)
  local open::Bool = false
  for k::Int in 1:n
    open |= events[k] == 0 && c.relationSlot[k]
  end
  (open && tl < t) || return events   #= only read by the caller: no copy =#
  local fired::Vector{Int8} = Vector{Int8}(events)
  local zl::Vector{Float64} = zeros(n); local z0::Vector{Float64} = zeros(n)
  conditions!(zl, ul, tl, integrator)
  conditions!(z0, integrator.u, t, integrator)
  local r::Float64 = _instantLength(t) / (t - tl)
  local rTime::Float64 = TIME_ROUNDING * abs(t) / (t - tl)
  for k::Int in 1:n
    (events[k] == 0 && c.relationSlot[k]) || continue
    local z1::Float64 = z0[k] + (c.timeSlot[k] ? rTime : r) * (z0[k] - zl[k])
    if z0[k] < 0 && z1 >= 0
      fired[k] = Int8(1)
    elseif z0[k] > 0 && z1 <= 0
      fired[k] = Int8(-1)
    end
  end
  return fired
end

"""
    _ontoCrossedBranch!(integrator, events)

The nonlinear loops onto the roots past the end of the run's branch (`_keepPastRoots!`) where the crossings `events` say that the
event is that end: from the left limit's roots a loop takes the end itself for its solution at the event, within its
tolerance, the relation that crossed is evaluated as before it, and the when on it fired a step late. Only where the
crossing functions have the sign after the crossing on those roots and not on the left limit's. Nothing is evaluated for a model
that has no such roots, and otherwise the guesses, the discrete values and the relations' bands are as before: an evaluation gives
the loops other last digits, with which MSL Fluid's OneTank, a level on a port's height, had an event in every step, and it writes the
discrete unknowns the equations compute, whose pre() the event iteration takes next.
"""
function _ontoCrossedBranch!(integrator::DiffEqBase.DEIntegrator, events::AbstractVector{Int8})::Nothing
  local p::ArrayModelParameters = integrator.p
  _hasPastRoots(p) || return nothing
  local z::Vector{Float64} = zeros(length(events))
  local (d::Vector{Float64}, hyst::Vector{Float64}, searchTime::Float64) = (copy(p.d), copy(p.hyst), p.state.searchTime)
  local left::Vector{Float64} = Float64[]
  _takeGuesses!(left, p)
  if !_rootsPastCrossings!(z, integrator, p, events)
    #= one loop at a time, another one's branch need not end here; then all of them =#
    local loops::Vector{Tuple{Int, Int}} = _pastRootsOf(p)
    local onto::Bool = false
    for of::Tuple{Int, Int} in loops
      _putGuesses!(p, left); _ontoPastRoot!(p, of)
      onto = _rootsPastCrossings!(z, integrator, p, events)
      onto && break
    end
    if !onto && length(loops) > 1
      _putGuesses!(p, left)
      for of::Tuple{Int, Int} in loops
        _ontoPastRoot!(p, of)
      end
      onto = _rootsPastCrossings!(z, integrator, p, events)
    end
    onto || _putGuesses!(p, left)
  else
    _putGuesses!(p, left)
  end
  copyto!(p.d, d); copyto!(p.hyst, hyst)
  p.state.searchTime = searchTime
  return nothing
end

"""
    _rootsPastCrossings!(z, integrator, p, events) -> Bool

Whether the crossing functions at the event (evaluated into `z`) with the loops' present roots have the sign after each
crossing of `events` (`_ontoCrossedBranch!`); false where they throw there (`_RHS_STEP_ERRORS`).
"""
function _rootsPastCrossings!(z::Vector{Float64}, integrator::DiffEqBase.DEIntegrator, p::ArrayModelParameters,
                              events::AbstractVector{Int8})::Bool
  try
    _conditions!(z, integrator.u, integrator.t, p)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    return false
  end
  for k::Int in eachindex(events)
    (events[k] == 0 || (events[k] > 0 ? z[k] >= 0 : z[k] <= 0)) || return false
  end
  return true
end

"""
    _branchAtEvent!(integrator, tl)

At a crossing within a step that ended with a loop on another branch than the run (`stepRoots`): whether the loop changed before the
crossing. The search has put it back on the run's root; where the right-hand side at the event is nearer the step's own derivative on
the step's last roots, these are the run's from the left limit `tl` on (`_logRoots!`). Nothing in any other step.
"""
function _branchAtEvent!(integrator::DiffEqBase.DEIntegrator, tl::Float64)::Nothing
  local p::ArrayModelParameters = integrator.p
  isempty(p.state.stepRoots) && return nothing
  local ended::Vector{Float64} = copy(p.state.stepRoots)
  local present::Vector{Float64} = Float64[]
  _takeGuesses!(present, p)
  empty!(p.state.stepRoots)
  local t::Float64 = integrator.t
  local slope::AbstractVector = integrator(t, Val{1})
  local du::AbstractVector = similar(integrator.u)
  local offPresent::Float64 = _slopeError!(du, slope, present, integrator, p)
  local offEnded::Float64 = _slopeError!(du, slope, ended, integrator, p)
  offEnded < offPresent ? _logRoots!(p, tl) : _putGuesses!(p, present)
  return nothing
end

"""
    _slopeError!(du, slope, roots, integrator, p) -> Float64

How far the right-hand side at the event with the loops' `roots` (left in place; evaluated into `du`) is from the step's
own derivative `slope`, in the solver's norm (`_branchAtEvent!`); Inf for NaN.
"""
function _slopeError!(du::AbstractVector, slope::AbstractVector, roots::Vector{Float64}, integrator::DiffEqBase.DEIntegrator,
                      p::ArrayModelParameters)::Float64
  local t::Float64 = integrator.t
  _putGuesses!(p, roots)
  integrator.f(du, integrator.u, p, t)
  local e::Float64 =
    integrator.opts.internalnorm((du .- slope) ./ (integrator.opts.abstol .+ abs.(slope) .* integrator.opts.reltol), t)
  return isnan(e) ? Inf : e
end

"""
    affectCrossing!(integrator, events)

A crossing: relations and when-conditions first take their values at the left limit (the state just before the event),
so a when fires exactly when its condition rises across the event; a relation whose crossing the root finder found
(`events`: +1 its crossing function rose past zero, -1 it fell), or that crosses within the event's instant after it
(`_coincidentCrossings`), changes where that is its change (a true one's rises, a false one's falls) and its value at
the left limit did not change already; then the event iteration at the event.
Re-evaluated there, a hair off its bound, the relation kept its value where an algebraic loop solved inside the
equations gave its last digits from another guess, and the same crossing was found again in every step (MSL EngineV6's
piston speed at dead center). A time event (a relation of time and parameters crossed): the event iteration with the
relations literal at the instant (H = 0), as at a sample instant: one on its boundary there changes with it (a brake's
normal force ramped to 0 at the time event: f <= 0 holds). The left limit lies beyond the hysteresis band (2H): a
relation of time is located at its band's edge, zc = -eps with eps = H*(1 + |t|), and at H = 1e-10 (reltol 1e-6) a left
limit 1e-10*(1 + |t|) back put it exactly on its threshold, where the exact-zero rule made it true already: the when on
it took its rising edge before the event and never fired (MSL 4.1 Trapezoid's `time >= (pre(count) + 1)*period +
startTime`: OpAmps.Differentiator's source stayed in its first period). The event iteration is evaluated past the time events due
at the crossing's time but for rounding (`TIME_ROUNDING`), and a loop whose solution branch ends at the event is on the
branch after it (`_ontoCrossedBranch!`).
"""
function affectCrossing!(integrator::DiffEqBase.DEIntegrator, events::AbstractVector{Int8})::Nothing
  local t::Float64 = integrator.t
  local p::ArrayModelParameters = integrator.p
  local c::ArrayModelCode = p.code
  if _atSampleInstant(p, t, integrator.sol.prob.tspan)
    DiffEqBase.derivative_discontinuity!(integrator, false)
    return nothing
  end
  #= the loops' roots at the event: the event callback's condition of a model with when-equations (`whenCrossings`)
     solves only the loops its relations and when-conditions need, so the others keep roots that are not those at the
     event's time; Newton's method from them took another solution at the event
     (MSL 4.1 IMC_YDarc at reltol 1e-6: the event iteration at t = 2.02 did not settle) =#
  local tl::Float64 = max(integrator.tprev, t - max(1e-10, 2 * p.hyst[1]) * (1 + abs(t)))
  _branchAtEvent!(integrator, tl)
  if c.whenCrossings
    local (du0::AbstractVector, a0::AbstractVector) = _eventBuffers(integrator.u, p)
    c.equations!(du0, a0, integrator.u, p, t, NO_CROSSINGS, false)
  end
  #= the delay() arguments' left limits, before the relations take their new values =#
  c.nDelays == 0 || _delayLeft!(integrator)
  local ul::AbstractVector = tl < t ? integrator(tl) : copy(integrator.uprev)
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(ul, p)
  local before::Vector{Bool} = copy(p.rel)
  _searchFrom!(p, tl, t)
  c.equations!(du, a, ul, p, tl, NO_CROSSINGS, true)
  c.whens!(du, a, ul, p, tl, NO_CROSSINGS, true, false)
  p.wcond .= p.wnew
  #= the algebraic variables' left limit at t, with the relations of before the crossing: pre(u) of
     u = if time < T then ... is u before the switch (MSL DemonstrateContinuousSignalExtrema's pulse edges) =#
  if c.usesLeft
    c.equations!(du, a, integrator.u, p, t, NO_CROSSINGS, false)
    p.aleft .= a
  end
  local fired::Vector{Int8} = _coincidentCrossings(integrator, events, tl, ul)
  local timed::Bool = false
  #= past the time events due at t but for rounding, which are false at t itself =#
  local at::Float64 = t
  for k::Int in eachindex(fired)
    (fired[k] != 0 && c.relationSlot[k] && p.rel[k] == before[k] && p.rel[k] == (fired[k] > 0)) &&
      (p.rel[k] = !p.rel[k])
    timed |= fired[k] != 0 && c.timeSlot[k]
    (fired[k] != 0 && events[k] == 0 && c.timeSlot[k]) && (at = t + TIME_ROUNDING * abs(t))
  end
  _ontoCrossedBranch!(integrator, events)
  empty!(p.state.stepRoots)   #= the step's end before the event =#
  local hyst::Float64 = p.hyst[1]
  timed && (p.hyst[1] = 0.0)
  try
    _eventAt!(integrator; left = false, t = at)
  finally
    p.hyst[1] = hyst
  end
  _logDiscretes!(p, t)
  if p.state.leftLimit[2] == integrator.u
    #= an event that leaves the states where they were (relations and discrete values only): the derivative is
       evaluated again for the next step, the point after the event saved, and the solver not told of a change.
       Told, it computes the finished step's stages again with the new relations (a Jacobian and every stage,
       `reeval_internals_due_to_modification!`: for interpolating that step with changed states), as it did once
       already when it moved to the event's time; MSL EngineV6: 161 events, 8 % of its solve =#
    DiffEqBase.SciMLBase.reeval_internals_due_to_modification!(integrator, false)
    DiffEqBase.SciMLBase.savevalues!(integrator, true)
    DiffEqBase.derivative_discontinuity!(integrator, false)
  else
    DiffEqBase.derivative_discontinuity!(integrator, true)
  end
  return nothing
end

"""
    affectSample!(integrator)

A sample instant: the samples due now are true for the first pass of the event iteration, false in the passes after it
(OpenModelica's): what reads sample() other than as a when's rising edge takes its fall at the instant
(`y = not u and pre(u)` of `u = sample(...)`, CDL FallingEdge: y rises and falls there; `k = if u then pre(k) + 1 else
pre(k)` counts once), and the when-conditions take that value too, so the next instant is a rising edge. The relations
literal at the instant (H = 0): one whose crossing function is 0 there (a threshold the tick reaches,
`time >= pulseStart + 0.2` at 1) changes with it, as OpenModelica takes that state event together with the time event.
"""
function affectSample!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local t::Float64 = integrator.t; local p::ArrayModelParameters = integrator.p
  p.code.nDelays == 0 || _delayLeft!(integrator)
  local tspan::Tuple{Real, Real} = integrator.sol.prob.tspan
  local starts::Vector{Float64} = p.state.sampleStart
  local intervals::Vector{Float64} = p.state.sampleInterval
  local stops::Vector{Float64} = p.state.sampleStops
  local next::Float64 = _nextSampleStop(p, t, tspan)
  for id::Int in eachindex(starts)
    local k::Float64 = round((t - starts[id]) / intervals[id])
    local (ts::Float64, w::Float64) = _sampleTick(starts[id], intervals[id], k, tspan)
    #= active at the stop its tick joined (_nextSampleStop): at or after it within its round-off, before the next =#
    p.sampleActive[id] = k >= 0 && 0.0 <= ts - t <= w && ts < next
  end
  local hyst::Float64 = p.hyst[1]
  p.hyst[1] = 0.0
  local goesOn::Bool = false
  try
    goesOn = _eventAt!(integrator, true)
  finally
    p.hyst[1] = hyst
  end
  fill!(p.sampleActive, false)
  _logDiscretes!(p, t)
  DiffEqBase.derivative_discontinuity!(integrator, true)
  #= the stop after this one; none after a terminate() or a structural change at the instant (a stop added after
     terminate! went on to it) =#
  stops[1] = t
  stops[2] = next
  (goesOn && next < tspan[2]) && DiffEqBase.add_tstop!(integrator, next)
  return nothing
end

"""
The round-off of a tick st + k dt, relative to the largest magnitude in it (omc's SAMPLE_EPS 1e-14): ticks within it of
each other or of the start or stop time are one instant.
"""
const SAMPLE_EPS = 1.0e-14

"""
    _sampleTick(st, dt, k, tspan) -> (tick, roundoff)

Tick k of sample(st, dt) and its round-off w (SAMPLE_EPS of the largest magnitude in st + k dt): at the start or stop
time when within w of it (sample(-0.9, 0.3): 0).
"""
function _sampleTick(st::Float64, dt::Float64, k::Float64, tspan::Tuple{Real, Real})::Tuple{Float64, Float64}
  local tk::Float64 = st + k * dt
  local w::Float64 = SAMPLE_EPS * max(1.0, abs(st), abs(k * dt), abs(tk))
  local ts::Float64 = abs(tk - tspan[1]) <= w ? Float64(tspan[1]) : abs(tk - tspan[2]) <= w ? Float64(tspan[2]) : tk
  return (ts, w)
end

"""
    _nextSampleStop(p, after, tspan) -> Float64

The stop of p's samples after the stop `after` (NaN: the first one, at or after the start time); Inf where no tick is
left in tspan. Ticks within round-off of each other are one instant, a tick joining the stop before it (3 * 0.2 and
2 * 0.3; sample(-100, 0.1) and sample(0, 0.1) near 0): affectSample! activates each sample at the stop its tick joined.
One stop at a time, each from the samples' ticks next to the last: a table of the ticks over tspan took all memory where
the period is far below the span (MSL Spice3 Inverter: V_pulse's sample(TD, PER) of period 2e-12 s, its problem built
over 1 s for the start check, 5e11 ticks).
"""
function _nextSampleStop(p::ArrayModelParameters, after::Float64, tspan::Tuple{Real, Real})::Float64
  local next::Float64 = Inf
  local initial::Bool = isnan(after)
  local from::Float64 = initial ? Float64(tspan[1]) : after
  for (st::Float64, dt::Float64) in zip(p.state.sampleStart, p.state.sampleInterval)
    (isfinite(st) && isfinite(dt)) || error("array model: sample start and interval must be finite")
    dt > 0 || error("array model: sample interval must be positive")
    local k::Float64 = max(0.0, ceil((from - st) / dt) - 1)
    while true
      local (ts::Float64, w::Float64) = _sampleTick(st, dt, k, tspan)
      ts > tspan[2] && break
      if initial ? ts >= tspan[1] : ts - after > w
        next = min(next, ts)
        break
      end
      k + 1 > k || error(string("array model: sample interval ", dt, " below the round-off of the time ", from))
      k += 1
    end
  end
  return next
end

"""
    _sampleStart!(cb, u, t, integrator)

The samples' stops as a callback: the first stop at the start of a solve (a tick at the start time handled there; not
for a mode entered at a structural change, `ArrayRuntimeState.entered`: the mode before took that instant's ticks), then
each from the one before (affectSample!), a solver stop where within tspan.
"""
function _sampleStart!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, t::Real,
                       integrator::DiffEqBase.DEIntegrator)::Nothing
  local stops::Vector{Float64} = integrator.p.state.sampleStops
  local tspan::Tuple{Real, Real} = integrator.sol.prob.tspan
  resize!(stops, 2)
  stops[1] = -Inf
  stops[2] = _nextSampleStop(integrator.p, integrator.p.state.entered ? Float64(tspan[1]) : NaN, tspan)
  if stops[2] == t
    affectSample!(integrator)
    #= the run's roots are those after the tick =#
    logStepRoots!(integrator)
  elseif stops[2] < tspan[2]
    DiffEqBase.add_tstop!(integrator, stops[2])
  end
  return nothing
end

"Whether a sample stop is due at t (the samples' callback's condition)."
_sampleDue(::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Bool =
  t == integrator.p.state.sampleStops[2]

"""
    affect!(integrator)

An event the relations' check after a step found (`relationsChanged`): the event iteration, the discrete values logged.
"""
function affect!(integrator::DiffEqBase.DEIntegrator)::Nothing
  if _atSampleInstant(integrator.p, integrator.t, integrator.sol.prob.tspan)
    DiffEqBase.derivative_discontinuity!(integrator, false)
    return nothing
  end
  _eventAt!(integrator)
  _logDiscretes!(integrator.p, integrator.t)
  DiffEqBase.derivative_discontinuity!(integrator, true)
  return nothing
end

"""
    relationsChanged(u, t, integrator) -> Bool

After a step: whether a relation has another value than the stored one. A crossing right after an event (the ball
leaving the floor it was reinitialized just below) has no sign change the root finder sees; it is caught here, at the
end of the step. The discrete values are restored too: this evaluation runs the lifted clusters of discrete equations
(and computes the discrete unknowns) with the relations as they are now; left in place, pre() at the event that follows
was the value after it (`when sample() then bs := pre(b)` of `b = time >= 0.2` at the tick at 0.2).
A model with when-equations evaluates what the event callback's condition does (`crossings!` with the rows of
`_conditionRows` and the when-conditions, `whenCrossings`), not all its equations: MSL
Spice3BenchmarkFourBitBinaryAdder, 64 relations of its sources on time, 102.6 us to 0.4 us at each of 55355 steps
(5.7 s of a simulation of 35 s); the same relations and event values as `equations!` and `whens!` give in 741000
steps of 23 MSL models with when-equations (20532 changes).
"""
function relationsChanged(u::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Bool
  local p::ArrayModelParameters = integrator.p
  local c::ArrayModelCode = p.code
  #= the values to restore, in the state's buffers (no copies per step) =#
  local (rel0::Vector{Bool}, w0::Vector{Bool}, e0::Vector{Float64}, d0::Vector{Float64}) = p.state.afterStep
  copyto!(resize!(rel0, length(p.rel)), p.rel); copyto!(resize!(w0, length(p.wcond)), p.wcond)
  copyto!(resize!(e0, length(p.evv)), p.evv); copyto!(resize!(d0, length(p.d)), p.d)
  local (du::AbstractVector, a::AbstractVector) = _eventBuffers(u, p)
  _ownRoots!(p, t)
  if c.crossingsOnly || (c.whenCrossings && !p.state.forced)
    c.crossings!(du, p.abuf, u, p, t, NO_CROSSINGS, true)
  else
    c.equations!(du, a, u, p, t, NO_CROSSINGS, true)
    c.whens!(du, a, u, p, t, NO_CROSSINGS, true, false)
  end
  local changed::Bool = rel0 != p.rel || e0 != p.evv
  p.rel .= rel0; p.wcond .= w0; p.evv .= e0; p.d .= d0
  return changed
end

"The delay() arguments at the integrator's point as left limits: a step's end, the state before an event."
function _delayLeft!(integrator::DiffEqBase.DEIntegrator)::Bool
  local p::ArrayModelParameters = integrator.p
  local s::DelayState = p.state.delays
  _ownRoots!(p, integrator.t)
  p.code.delayNow!(integrator.u, p, integrator.t)
  s.evaluations += 1
  recordDelayStepEnd!(s, Float64(integrator.t))
  #= where they were taken, for the recorder after the step's events (`_delayJumps!`) =#
  local u = integrator.u
  if u isa Vector{Float64}
    s.at = Float64(integrator.t)
    copyto!(resize!(s.u, length(u)), u)
    _jacobianKey!(s.key, p)
  else
    s.at = NaN
  end
  return false
end

"""
After the events of a step: an argument that changed at its end jumped (due again its delay time later). The present
values are those the step's end took (`_delayLeft!`) unless an event moved the state or a value events hold since
(the time, the state by its bits, the values of `_jacobianKey!`: the discrete values and relations, the parameters,
the pre() values): each taking is all the equations (`delayNow!`), and a step without an event took them twice (MSL
CompareLosslessLines: 30 % of its solve in them). An event that leaves all of these as they were leaves the
arguments too.
"""
function _delayJumps!(integrator::DiffEqBase.DEIntegrator)::Bool
  local p::ArrayModelParameters = integrator.p
  local s::DelayState = p.state.delays
  local u = integrator.u
  if !(u isa Vector{Float64} && s.at == Float64(integrator.t) && _sameBits(s.u, u) && _sameJacobianKey(s.key, p))
    p.code.delayNow!(u, p, integrator.t)
    s.evaluations += 1
  end
  recordDelayJumps!(() -> nothing, s, Float64(integrator.t), integrator)
  return false
end

"Whether `a` and `b` hold the same values by their bits."
function _sameBits(a::Vector{Float64}, b::Vector{Float64})::Bool
  length(a) == length(b) || return false
  local same::Bool = true
  @inbounds @simd for i in eachindex(a)
    same &= reinterpret(UInt64, a[i]) == reinterpret(UInt64, b[i])
  end
  return same
end

"At a solve's start, after the other callbacks' initializations: each history's first point."
function _delayStart!(integrator::DiffEqBase.DEIntegrator)::Nothing
  integrator.p.code.delayNow!(integrator.u, integrator.p, integrator.t)
  startDelayHistories!(integrator.p.state.delays, Float64(integrator.t))
  return nothing
end

"""
    affectDelay!(integrator)

A delayed jump is due (delays.jl): the event iteration with the delayed values as right limits (the jump's event ran:
`delayJumpsDue!`, `_takesJump`), then the recorder after the events (`_delayJumps!`).
"""
function affectDelay!(integrator::DiffEqBase.DEIntegrator)::Nothing
  _eventAt!(integrator)
  _logDiscretes!(integrator.p, integrator.t)
  DiffEqBase.derivative_discontinuity!(integrator, true)
  return nothing
end
