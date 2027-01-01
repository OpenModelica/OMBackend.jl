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

#= Discrete clusters: a when-equation over the relations of coupled
   discretes, lifted from their discrete equations (PartialFriction's free,
   startForward, startBackward, locked and mode; a digital gate's logic
   values), or a user when on `change`/`edge` of relations in such a model.

   Its relations are buffered with a hysteresis, like the if-equation
   relations and the whens on a relation (relationRefresh.jl). Its
   continuous callback only locates their crossings; the event iteration
   evaluates the body. There each pass solves the cluster as a mixed system,
   as OpenModelica solves discrete equations together with the algebraic
   loop they are in (PartialFriction's startForward and locked together with
   `sa`): with pre() fixed, the body gives the discretes, the algebraic
   variables are solved again for them, the relations are evaluated again,
   and so on until the discretes stay. A friction element that locks from
   sliding therefore decides a breakaway on its stuck torque, not on the
   sliding one.

   A cluster reads the problem's system once (`_bind!`); a variable-structure
   model, whose system changes during the solve, is not supported here. =#

"""
    DiscreteCluster(names, members, reads, nOperands, nPre, strict, exact, body, atStart, table, coupled = true,
                    eventOnly = fill(false, length(strict)), preMember = fill(false, length(strict)))

A when-equation evaluated by the event iteration (see the top of the file).

- `members`: the discretes the body assigns, in order (symbolic), named `names`.
- `reads`: symbolic expressions the cluster reads: the body's operands
  (`nOperands`), the discretes it reads through pre() (`nPre`), then for each
  relation its crossing function and its scale. A relation is true when its
  crossing function is negative (`strict`: `<`, `>`) or not positive.
- `exact`: per relation, whether it has no hysteresis: no continuous-time
  operand (time, parameters, discretes only), or `==`/`<>`.
- `body(integrator, operands, pre, rel, relPre, initial)`: the new values of
  the members, or `nothing` when the when does not fire. `rel` are the
  relation values, `relPre` their values before the pass. A TieredBody, or
  a closure where it defines a function (`_callBody`).
- `atStart`: the body at the start: 0 not run, 1 with initial() false, 2 with
  initial() true.
- `table`: the model's algebraic rows read constant tables. A flag of the
  model, the same for all its clusters: the start body runs with initial()
  true, and the algebraic variables are solved with Newton on finite
  differences (`tableClusterInitAlg`).
- `coupled`: whether an algebraic solve can change what it reads
  (`_clusterCoupled`); only then its mixed system solves them after each pass.
- `eventOnly`: per relation, whether it reads neither a continuous-time
  variable nor time: it changes only at events, where the event iteration
  evaluates it, and its crossing is not located. Located, an Integer's
  round-off within a step (3.0000000000000004, a Rosenbrock step mixes rows)
  flipped `mod(n, 2) == 1` and back: an edge() of it fired at every step.
- `preMember`: per relation, whether it reads pre() of a member (CDL Integers.Change's `up = u > pre(u)`): its
  crossing function reads pre(m) as m in the state, which is pre(m) only until the body writes m. The mixed system keeps
  it at its value from before the body's write (`_solveMixedSystem!`).
"""
mutable struct DiscreteCluster
  names::Vector{String}
  members::Vector{Any}
  reads::Vector{Any}
  nOperands::Int
  nPre::Int
  strict::Vector{Bool}
  exact::Vector{Bool}
  body::Any
  atStart::Int
  table::Bool
  coupled::Bool
  eventOnly::Vector{Bool}
  preMember::Vector{Bool}
  values::Any                # (u, p, t) -> all reads, for the problem's system
  crossings!::Any            # (out, u, p, t): per relation its crossing function and scale
  zs::Vector{Float64}        # the output of crossings!
  memberIndex::Vector{Int}   # each member's position in u; 0 when it is not an unknown
  rel::Vector{Bool}          # the relation buffers
  crossed::Vector{Int8}      # per relation the side its located crossing went to, until the next update (`_update!`)
  locatedAt::Vector{Float64} # per relation the time of its last located flip (`_update!`)
  band::Vector{Float64}      # per relation its hysteresis relative to H (`_hover!`)
  peak::Vector{Float64}      # per relation the largest |crossing function| / scale since its last located flip
  held::Vector{Float64}      # per member its value at the end of the last instant (`_hold!`); NaN before the first
end

DiscreteCluster(names, members, reads, nOperands, nPre, strict, exact, body, atStart, table, coupled = true,
                eventOnly = fill(false, length(strict)), preMember = fill(false, length(strict))) =
  DiscreteCluster(names, members, reads, nOperands, nPre, strict, exact, body, atStart, table, coupled, eventOnly,
                  preMember, nothing, nothing, zeros(2 * length(strict)), Int[], fill(false, length(strict)),
                  zeros(Int8, length(strict)), fill(NaN, length(strict)), fill(1.0, length(strict)),
                  fill(Inf, length(strict)), fill(NaN, length(members)))

"A discrete cluster reads its operands, its pre() values and its relations' crossing functions and scales (`reads`)."
MTK_CodeGenerationUtil._symbolicReads!(out::Vector{Any}, c::DiscreteCluster)::Nothing =
  MTK_CodeGenerationUtil._symbolicReads!(out, c.reads)

#= Every evaluation of a cluster's body is printed with
   OMBACKEND_EVENT_TRACE=true (read at the start of a solve, `_initialize!`: an ENV lookup at every body call cost
   about 0.3 us), or when this is set to true. =#
const _EVENT_TRACE = Ref{Union{Nothing, Bool}}(nothing)
const _EVENT_TRACE_ENV = Ref(false)
_eventTrace()::Bool = something(_EVENT_TRACE[], _EVENT_TRACE_ENV[])

_readValues(c::DiscreteCluster, integrator) = c.values(integrator.u, integrator.p, integrator.t)
_operands(c::DiscreteCluster, v) = view(v, 1:c.nOperands)
_preValues(c::DiscreteCluster, v) = v[(c.nOperands + 1):(c.nOperands + c.nPre)]

"""
The crossing functions and scales at (u, t): relation k's are zs[2k - 1] and zs[2k].
"""
function _crossingValues!(c::DiscreteCluster, u, p, t)
  c.crossings!(c.zs, u, p, t)
  return c.zs
end
_crossingValues!(c::DiscreteCluster, integrator) = _crossingValues!(c, integrator.u, integrator.p, integrator.t)

_literal(zs, k::Int, strict::Bool) = strict ? zs[2k - 1] < 0 : zs[2k - 1] <= 0

"""
Relation k at the initialization: literal (MLS 8.5), and on its boundary to rounding (`_onBoundary`) the exact tie's
value (a non-strict relation holds, a strict one does not), whichever side the rounding put it on. An open switch's
arc-out relation `abs(i) <= abs(v)*Goff` (MSL CloserWithArc) compares the two sides of its own equation `i = Goff*v`,
which the initialization's solve leaves at +-1e-13: the platform's rounding decided it (true on a Mac, false on the CI's
runners, and the arcs went out at other times).
"""
_tieLiteral(zs, k::Int, strict::Bool)::Bool = _onBoundary(zs[2k - 1], zs[2k]) ? !strict : _literal(zs, k, strict)

"""
Relation k by the hysteresis rule from `old`; an exact one literal, a non-strict one on its boundary to rounding true
in every pass (as `_update!`'s boundary rule makes a false one): a delay's `time >= tSwitch + delayTime` at its own time
event read t = 0.045 against 0.025 + 0.02 = 0.045000000000000005, the boundary rule made it true and its literal false
in the next sweep, back and forth (ArcSwitchYD on the CI's Linux runner). A strict one stays literal: `time > 1.2` at
its time event is true just after it.
"""
function _ruled(c::DiscreteCluster, zs, k::Int, H, old::Bool)
  c.exact[k] && return (!c.strict[k] && _onBoundary(zs[2k - 1], zs[2k])) || _literal(zs, k, c.strict[k])
  return _hysteresisRule(zs[2k - 1], H * c.band[k] * zs[2k], old)
end

"""
The functions for a system (the problem's, or the reduced system before
the problem exists): the reads, the crossing functions in place, the
members' indices.
"""
function _bindToSystem!(c::DiscreteCluster, sys)
  local SII = ModelingToolkit.SymbolicIndexingInterface
  c.values = _buildObservedFunction(sys, c.reads)
  c.crossings! = first(_buildObservedFunction(sys, c.reads[(c.nOperands + c.nPre + 1):end]; return_inplace = Val(true)))
  c.memberIndex = Int[something(SII.variable_index(sys, m), 0) for m in c.members]
  return c
end

"""
The functions for the problem's system.
"""
function _bind!(c::DiscreteCluster, problem)
  _bindToSystem!(c, problem.f.sys)
  for (name, k) in zip(c.names, c.memberIndex)
    k == 0 && @warn "[events] the discrete $name is not an unknown of the system; its when cannot change it"
  end
  return c
end

"""
The crossing functions, shifted by the hysteresis relative to the buffers.
Called at every condition evaluation: the typed loop is behind a barrier.
"""
function _crossings!(out, c::DiscreteCluster, u, t, integrator)
  _shiftCrossings!(out, _crossingValues!(c, u, integrator.p, t), c.rel, c.exact, c.eventOnly, c.band, c.peak,
                   _hysteresisFromTolerance(integrator))
  return nothing
end

function _shiftCrossings!(out, zs::Vector{Float64}, rel::Vector{Bool}, exact::Vector{Bool}, eventOnly::Vector{Bool},
                          band::Vector{Float64}, peak::Vector{Float64}, H::Float64)
  for k in eachindex(rel)
    if eventOnly[k] || exact[k]
      out[k] = eventOnly[k] ? 1.0 : zs[2k - 1]
      continue
    end
    local scale::Float64 = max(abs(zs[2k]), 1.0)
    peak[k] = max(peak[k], abs(zs[2k - 1]) / scale)
    #= Past the whole band on its own side it no longer hovers (`_hover!`): H again. =#
    band[k] > 1.0 && (rel[k] ? -zs[2k - 1] : zs[2k - 1]) > _HOVER_BAND * H * scale && (band[k] = 1.0)
    out[k] = zs[2k - 1] + H * band[k] * zs[2k] * (1 - 2 * rel[k])
  end
  return nothing
end

"""
The hysteresis of a relation that hovers on its boundary, relative to H: the
integrator's tolerance (H is 1e-4 of it, `_hysteresis`).
"""
const _HOVER_BAND = 1.0e4

"""
    _hover!(c, k, H)

At a located flip of relation k at a new instant: its band is the tolerance
(`_HOVER_BAND`) where its crossing function stayed within half of it since
its last located flip (`peak`), H elsewhere. Such a relation hovers on its
boundary, its operands held only to the integrator's error, which crosses H
back and forth: MSL OpenerWithArc's arc-out relation `abs(i) <= abs(v)*Goff`
compares the two sides of its arc-off equation `i = Goff*v` (v an algebraic
unknown of the DAE), an event every 0.25 ms (MSL IMC_YDarc: 46 000 to 2 s).
OpenModelica solves the algebraic operands of its relations from the states.
Leaving the band, at its edge, the relation is past half of it: H again; so
too past the whole band on its own side (`_shiftCrossings!`): Buildings
VDI6007 TestCase11's hysteresis `u > uHigh` (uHigh = 1e-7) hovered at night
with the controller's output at 0, flipped at the morning's setpoint step and
kept the band (1e-6) through the day's output of 0.9; in the evening, under
`u < uLow` (uLow = -1e-7), it held true and the hysteresis switched back and
forth at one instant. Decided by the relation's own values, not by what it reads: the tolerance for
every relation reading an algebraic unknown delayed a timer's output on its
threshold by the band (MSL Thyristor1Pulse_R fired 2e-4 s late at the default
tolerance) and RobotR3 FullRobot's `time >= path.endTime + swingTime`.
"""
function _hover!(c::DiscreteCluster, k::Int, H::Float64)::Nothing
  c.band[k] = c.peak[k] <= 0.5 * _HOVER_BAND * H ? _HOVER_BAND : 1.0
  c.peak[k] = 0.0
  return nothing
end

"""
The crossing functions at an event: an exact relation exactly on its
boundary takes its value just after the instant (`_TIME_EVENT_AHEAD`), as
an event's relations do (MLS 8.5): `sin(time) > 0.5` at pi/6 and
`time >= pulseStart` just after the sample are true; read at the instant
the first would be false again after its located crossing flipped it.
"""
function _eventCrossingValues!(c::DiscreteCluster, integrator)
  local zs = _crossingValues!(c, integrator)
  any(k -> c.exact[k] && iszero(zs[2k - 1]), eachindex(c.rel)) || return zs
  local t = integrator.t
  local ahead = similar(zs)
  c.crossings!(ahead, integrator.u, integrator.p, t + _TIME_EVENT_AHEAD * (1 + abs(t)))
  for k in eachindex(c.rel)
    c.exact[k] && iszero(zs[2k - 1]) && (zs[2k - 1] = ahead[2k - 1])
  end
  return zs
end

"""
Whether a relation disagrees with the state by the rule from `reference`
(the buffers, or the values at the start of a pass). With `literalInBand`
(the search, `_search!`) a relation inside its hysteresis band may also take
its literal value: there the state is on either side to the tolerance.
"""
function _inconsistent(c::DiscreteCluster, integrator, reference::Vector{Bool} = c.rel;
                       literalInBand::Bool = false)::Bool
  local zs::Vector{Float64} = _eventCrossingValues!(c, integrator)
  local H::Float64 = _hysteresisFromTolerance(integrator)
  for k in eachindex(c.rel)
    _ruled(c, zs, k, H, reference[k]) == c.rel[k] && continue
    literalInBand && _literal(zs, k, c.strict[k]) == c.rel[k] && continue
    return true
  end
  return false
end

"""
Whether relation k is held by its hysteresis band only: its buffer is not its literal value on the state (`zs`), a
relation of a continuous-time variable located by its crossings (not `exact`, not `eventOnly`).
"""
_heldInBand(c::DiscreteCluster, zs::AbstractVector{Float64}, k::Int)::Bool =
  !c.exact[k] && !c.eventOnly[k] && _literal(zs, k, c.strict[k]) != c.rel[k]

"""
Phase 1 of a sweep: the buffers from the state. Whether one changed. A
relation whose crossing the callback located takes the side the crossing
went to, as in OpenModelica: its shifted crossing function is zero where the
rule flips it, and the algebraic solve at the event can leave it just inside
the hysteresis band (an ideal thyristor's firing, found only at the end of
the next step). A state clearly on the old side flips it back in the next
sweep. The side, not a flip: a delay's `time >= tSwitch + delayTime`, made
true at t = 0.045 by the boundary rule below (tSwitch + delayTime =
0.045000000000000005), was located crossing one ulp later and flipped false
again; the closers opened, and the event's solve failed (ArcSwitchYD on the
CI's Linux runner). A false
relation `<=` or `>=` whose crossing function is zero at the event, to
rounding (`_onBoundary`), holds (literally, MLS 8.5): MSL SimpleGearShift's
brake normal force ramps to exactly 0 at a time event, and `free = fn <= 0`
stayed false (the hysteresis asks for zc <= -eps), the brake sliding forward
without a force. A relation whose crossing function is exactly zero takes its
literal value: MSL ThyristorBridge2mPulse_DC_Drive's
`fire_n = gainNegative.y > replicator.y` read `0 > 0` after the timer reset
and stayed true in the band, firing the thyristors at the wrong time. Only
exactly: the algebraic solve leaves a commutating thyristor's current at
+-1e-15, and the literal of its sign flipped at every sweep. Not where the
callback located it at this instant: a locked brake's `w < 0` was located at
the band's edge, the new mode's solve put w at exactly 0, and the literal
flipped it back, every 2e-12 s (MSL Rotational HeatLosses: MaxIters). Nor
the rounding rule there: an open switch's arc-out relation
`abs(i) <= abs(v)*Goff` (MSL OpenerWithArc, CloserWithArc) compares the
two sides of its equation `i = Goff*v`, which the integrator holds only to
its error (v an algebraic unknown); located at the band's edge it flipped
false, the event's solve put it back on its boundary, and the rule flipped
it true again at the same instant (MSL IMC_YDarc).
"""
function _update!(c::DiscreteCluster, integrator)
  local zs = _eventCrossingValues!(c, integrator)
  local H = _hysteresisFromTolerance(integrator)
  local changed = false
  local t = Float64(integrator.t)
  for k in eachindex(c.rel)
    local new = iszero(zs[2k - 1]) && c.locatedAt[k] != t ? _literal(zs, k, c.strict[k]) :
                c.crossed[k] != 0 ? c.crossed[k] < 0 : _ruled(c, zs, k, H, c.rel[k])
    (!new && !c.rel[k] && !c.strict[k] && c.locatedAt[k] != t && _onBoundary(zs[2k - 1], zs[2k])) && (new = true)
    if c.crossed[k] != 0 && new != c.rel[k]
      c.locatedAt[k] != t && _hover!(c, k, H)
      c.locatedAt[k] = t
    end
    c.crossed[k] = 0
    new == c.rel[k] && continue
    c.rel[k] = new
    changed = true
  end
  return changed
end

"""
Every relation literal on the state (MLS 8.5, as at initialization; a tie to rounding as the exact tie,
`_tieLiteral`).
"""
function _literalBuffers!(c::DiscreteCluster, integrator)
  local zs = _crossingValues!(c, integrator)
  for k in eachindex(c.rel)
    c.rel[k] = _tieLiteral(zs, k, c.strict[k])
  end
  fill!(c.crossed, 0)
  fill!(c.locatedAt, NaN)
  fill!(c.band, 1.0)
  fill!(c.peak, Inf)
  fill!(c.held, NaN)
  return nothing
end

"""
The members' values now as what they hold until the next instant: the cluster's body is their only writer.
"""
function _hold!(c::DiscreteCluster, integrator)::Nothing
  for (i, k) in enumerate(c.memberIndex)
    k == 0 || (c.held[i] = integrator.u[k])
  end
  return nothing
end

"""
The members at the values they held since the last instant, in the state and in the instant's pre() (`pre`, the state
before it): at a crossing inside a step the solver's interpolation moves them by rounding. PersonalityAspects' day
counter (`mod(time, 24)`, `stepWhen`) was 1.0 after t = 24 and read 0.9999999999998931 at the next event; its
`time/24 >= pre(k) + 1` then crossed 2.5e-12 s before t = 48, where `floor(time/24) <> pre(k)` held with floor still
1, and the count stayed 1.
"""
function _putBack!(c::DiscreteCluster, integrator, pre)::Nothing
  for (i, k) in enumerate(c.memberIndex)
    (k == 0 || isnan(c.held[i])) && continue
    integrator.u[k] = c.held[i]
    pre[k] = c.held[i]
  end
  return nothing
end

"""
Write the body's values. Whether a member changed.
"""
function _write!(c::DiscreteCluster, integrator, values)
  values === nothing && return false
  local changed = false
  for (i, k) in enumerate(c.memberIndex)
    (k == 0 || integrator.u[k] == values[i]) && continue
    integrator.u[k] = values[i]
    changed = true
  end
  changed && SciMLBase.derivative_discontinuity!(integrator, true)
  return changed
end

"""
The body's values, or nothing where the when does not fire (`body` of DiscreteCluster).
"""
_runBody(c::DiscreteCluster, integrator, v, pre, relPre, initial::Bool) =
  _callBody(c.body, integrator, _operands(c, v), pre, c.rel, relPre, initial)

"""
    TieredBody(interp, compiled, nodes)

A cluster's body (mtkDiscreteEvents.jl `_discreteClusterSpec`, codeGen.jl `_tieredBody`): its closure of the model's
module `interp`, run interpreted (the module is compile=min) in the latest world, until it has run about as long as
compiling its code of `nodes` nodes takes (CompileTier), then the same code `compiled` (eventFunction), which runs in
any world. Interpreted, MSL HBridge_DC_Drive's took 1 us a call, 2.8 million calls.
"""
struct TieredBody <: Function
  interp::Function
  compiled::RuntimeGeneratedFunctions.RuntimeGeneratedFunction
  tier::CompileTier
end

TieredBody(interp::Function, compiled::RuntimeGeneratedFunctions.RuntimeGeneratedFunction, nodes::Int) =
  TieredBody(interp, compiled, CompileTier(:clusterBody, 0, COMPILE_AFTER_NS_PER_NODE[] * max(nodes, 1), false))

"""
A body that defines a function is its closure, generated code compiled after OMBackend: called in the latest world.
"""
_callBody(body::Function, integrator, o::AbstractVector, pre::AbstractVector, rel::Vector{Bool}, relPre::Vector{Bool},
          initial::Bool) = Base.invokelatest(body, integrator, o, pre, rel, relPre, initial)

function _callBody(b::TieredBody, integrator, o::AbstractVector, pre::AbstractVector, rel::Vector{Bool},
                   relPre::Vector{Bool}, initial::Bool)
  local tier::CompileTier = b.tier
  tier.compiled && return _compiledBody(b.compiled, integrator, o, pre, rel, relPre, initial)
  local t0::UInt64 = time_ns()
  local values = Base.invokelatest(b.interp, integrator, o, pre, rel, relPre, initial)
  tier.interpreted += time_ns() - t0
  tier.interpreted >= tier.after && (tier.compiled = true)
  return values
end

"A tiered body's compiled code: typed by the code."
_compiledBody(f::RuntimeGeneratedFunctions.RuntimeGeneratedFunction, integrator, o::AbstractVector, pre::AbstractVector,
              rel::Vector{Bool}, relPre::Vector{Bool}, initial::Bool) = f(integrator, o, pre, rel, relPre, initial)

#= Passes of the mixed system before a cluster gives up (the event iteration
   goes on with the last values), and the most relation groups a search may
   vary. =#
const _MIXED_SYSTEM_LIMIT = 10
const _SEARCH_LIMIT = 8

"""
The values of the members that are unknowns: in the state, or of the body.
"""
function _memberValues(c::DiscreteCluster, integrator)::Vector{Float64}
  local out::Vector{Float64} = Vector{Float64}(undef, length(c.memberIndex))
  local n::Int = 0
  for k in c.memberIndex
    k == 0 && continue
    n += 1
    out[n] = integrator.u[k]
  end
  return resize!(out, n)
end
function _memberValues(c::DiscreteCluster, values::Tuple)::Vector{Float64}
  local out::Vector{Float64} = Vector{Float64}(undef, length(c.memberIndex))
  local n::Int = 0
  for (i, k) in enumerate(c.memberIndex)
    k == 0 && continue
    n += 1
    out[n] = values[i]
  end
  return resize!(out, n)
end

"""
Whether the body's values equal the state's (members that are unknowns).
"""
function _settled(c::DiscreteCluster, integrator, values)::Bool
  values === nothing && return true
  for (i, k) in enumerate(c.memberIndex)
    (k == 0 || integrator.u[k] == values[i]) || return false
  end
  return true
end

"""
The body's values on the state now, or nothing where the when does not fire (`_runBody`), printed where asked
(`_eventTrace`).
"""
function _clusterValues(c::DiscreteCluster, integrator, pre, relPre)
  local v = _readValues(c, integrator)
  local values = _runBody(c, integrator, v, pre, relPre, false)
  _eventTrace() && _traceBody(c, integrator, pre, relPre, values, v)
  return values
end

function _traceBody(c::DiscreteCluster, integrator, pre, relPre, values, v)
  println("[events] t=", integrator.t, " ", first(c.names), " pre=", pre, " rel=", Int.(c.rel),
          " relPre=", Int.(relPre), " -> ", values, " reads=", round.(v; sigdigits = 6))
end

"""
A failed algebraic solve leaves the solution's return code at
InitialFailure, and later solves report the same even when they succeed:
put back the code from before a trial that failed.
"""
_restoreRetcode!(integrator, retcode) =
  (integrator.sol = ModelingToolkit.SciMLBase.solution_new_retcode(integrator.sol, retcode); nothing)

"""
    _solveMixedSystem!(c, integrator, pre, relPre, reinit) -> Bool

Phase 2 of a sweep for a cluster: its mixed system, with pre() fixed at
`pre` (the values at the start of the phase). The body gives the discretes;
the algebraic variables are solved again for them and the relations
evaluated again, until the discretes stay. Whether a discrete changed.

Where this cycles (PartialFriction locking from a slide: the forward slide
gives the torque of a backward breakaway and the other way round, and the
stuck state is never tried), the relations that flipped are searched
(`_search!`), as OpenModelica's nonlinear solver finds the consistent branch
of the residual that contains the discrete equations.
"""
function _solveMixedSystem!(c::DiscreteCluster, integrator, pre, relPre, reinit)::Bool
  local values = _clusterValues(c, integrator, pre, relPre)
  #= settled at once, as in most sweeps: nothing to keep for a search =#
  _settled(c, integrator, values) && return false
  local relStart = copy(c.rel)
  local before = similar(c.rel)
  local flipped = fill(false, length(c.rel))
  local tried = Vector{Vector{Float64}}()
  for pass in 1:_MIXED_SYSTEM_LIMIT
    if _memberValues(c, values) in tried
      _search!(c, integrator, pre, relPre, reinit, relStart, flipped)
      return true
    end
    push!(tried, _memberValues(c, integrator))
    _write!(c, integrator, values)
    #= Uncoupled: the event iteration solves once after the sweep. A failed solve puts the return code back
       (`_staleResolve!`): the sweep goes on, and an InitialFailure left here made every later solve of the instant
       fail. =#
    c.coupled && (_staleResolve!(integrator, reinit) || return true)
    copyto!(before, c.rel)
    _update!(c, integrator)
    #= pre() of a member is fixed (MLS 8.6); its relation read the member just written: `u > pre(u)` turned false
       before a when read it (CDL Integers.Change's up, `when up` never fired). =#
    for k in eachindex(c.rel)
      c.preMember[k] && (c.rel[k] = before[k])
    end
    flipped .|= before .!= c.rel
    pass == _MIXED_SYSTEM_LIMIT && break
    values = _clusterValues(c, integrator, pre, relPre)
    _settled(c, integrator, values) && return true
  end
  @warn "[events] the discretes $(join(c.names, ", ")) did not settle at t = $(integrator.t); " *
        "the event iteration goes on with their last values" _id = Symbol(:mixed_, first(c.names)) maxlog = 1
  return true
end

"Whether the relation group `j` is true in the candidate `m` of a search (`_search!`): its bit."
_inMask(m::Int, j::Int)::Bool = (m >> (j - 1)) & 1 == 1

"In how many relation groups the candidate `m` differs from `relStart` (`_search!`)."
function _changedGroups(m::Int, groups::Vector{Vector{Int}}, relStart::Vector{Bool})::Int
  local n::Int = 0
  for j in eachindex(groups)
    n += _inMask(m, j) != relStart[first(groups[j])]
  end
  return n
end

"""
    _search!(c, integrator, pre, relPre, reinit, relStart, flipped) -> Bool

The values of the relations `flipped` for which the mixed system is
consistent: with them the body gives discretes whose solution gives the same
relation values back, by the hysteresis rule from `relStart` (the values at
the start of the pass, fixed for the search as OpenModelica keeps its stored
relations). Relations whose crossing function and scale are equal (twins,
such as `sa > tau0_max` and `sa > tau0` with peak = 1) vary together.
Candidates are tried from the same state, fewest changes from `relStart`
first. Whether a discrete changed; when none is consistent the state is put
back, and a model that keeps cycling stops at the event iteration's limit.

A relation held by its hysteresis band only (`_heldInBand`) is searched too,
and its literal value counts as consistent: inside the band the state is on
either side to the tolerance. MSL TanksWithOverflow: the upper tank's level
reaches the overflow port, 2e-10 above it in the band of `fluidLevel >=
portsData_height` (7e-10), the crossing located for another relation of the
step; held false, neither `inFlow` mode is consistent (the inflow's s =
m_flow is negative, the blocked port's s positive), and the event iteration
failed; the literal `regularFlow` is the consistent mode.
"""
function _search!(c::DiscreteCluster, integrator, pre, relPre, reinit, relStart, flipped)
  local zs = copy(_crossingValues!(c, integrator))
  local groups = Vector{Vector{Int}}()
  for k in eachindex(c.rel)
    (flipped[k] || _heldInBand(c, zs, k)) || continue
    local j = findfirst(g -> zs[2first(g) - 1] == zs[2k - 1] && zs[2first(g)] == zs[2k], groups)
    j === nothing ? push!(groups, [k]) : push!(groups[j], k)
  end
  if length(groups) > _SEARCH_LIMIT
    @warn "[events] the discretes $(join(c.names, ", ")) cycle at t = $(integrator.t) over " *
          "$(length(groups)) relations, too many to search" _id = Symbol(:searchsize_, first(c.names)) maxlog = 1
    return false
  end
  local u0 = copy(integrator.u)
  local rel0 = copy(c.rel)
  local retcode = integrator.sol.retcode
  #= the fewest changes first, then by the mask (sortperm is stable) =#
  local changes::Vector{Int} = Int[_changedGroups(m, groups, relStart) for m in 0:(2^length(groups) - 1)]
  for i in sortperm(changes)
    copyto!(integrator.u, u0)
    c.rel .= rel0
    for (j, g) in enumerate(groups), k in g
      c.rel[k] = _inMask(i - 1, j)
    end
    _write!(c, integrator, _clusterValues(c, integrator, pre, relPre))
    if !_resolveAlgebraics!(integrator, reinit)
      _restoreRetcode!(integrator, retcode)
      continue
    end
    _inconsistent(c, integrator, relStart; literalInBand = true) && continue
    _settled(c, integrator, _runBody(c, integrator, _readValues(c, integrator), pre, relPre, false)) || continue
    return true
  end
  copyto!(integrator.u, u0)
  c.rel .= rel0
  SciMLBase.derivative_discontinuity!(integrator, true)
  @warn "[events] the discretes $(join(c.names, ", ")) have no consistent values at t = $(integrator.t)" _id = Symbol(:search_, first(c.names)) maxlog = 1
  return false
end

"""
At the start, on the solved initial state: every relation literal, then
the body where the when has an initial() term. Whether a member changed.
"""
function _initialize!(c::DiscreteCluster, integrator)
  _EVENT_TRACE_ENV[] = OMBackend.envSwitch("OMBACKEND_EVENT_TRACE")
  _literalBuffers!(c, integrator)
  c.atStart == 0 && return false
  local v = _readValues(c, integrator)
  return _write!(c, integrator, _runBody(c, integrator, v, _preValues(c, v), copy(c.rel), c.atStart == 2))
end

"""
    ClusterCrossings

The affect of a cluster's continuous callback: it only locates the event;
the event iteration handles it (and solves the algebraic variables there).
"""
struct ClusterCrossings
  cluster::DiscreteCluster
end

"""
`events`: per relation 0 (no crossing) or the crossing's direction, -sign of the crossing function before it: -1
to negative (the relation true), 1 to positive (false).
"""
function (a::ClusterCrossings)(integrator, events)
  for (k, d) in pairs(events)
    d == 0 || (a.cluster.crossed[k] = Int8(d))
  end
  SciMLBase.derivative_discontinuity!(integrator, false)
  return nothing
end

function _clusterCallback(c::DiscreteCluster)
  local condition = (out, u, t, integrator) -> _crossings!(out, c, u, t, integrator)
  #= As relationWhenCallback: RightRootFind, the left limit saved here and
     the right one by the event iteration, no algebraic solve here (the event
     iteration does it), and an initialize function that leaves the modified
     flag alone. The event iteration sets the buffers. =#
  return DiffEqBase.VectorContinuousCallback(condition, ClusterCrossings(c), length(c.rel);
                                             initialize = (_, _, _, _) -> nothing,
                                             initializealg = ModelingToolkit.SciMLBase.NoInit(),
                                             rootfind = ModelingToolkit.SciMLBase.RightRootFind,
                                             save_positions = (true, false))
end

"""
    withDiscreteClusters(callbacks, problem, clusters) -> callbacks

Add a continuous callback per discrete cluster that locates the crossings of
its relations; the event iteration (`withRelationRefresh`, emitted after
this) evaluates them. A cluster whose values cannot be read from the
problem is an error: its discretes would never change.
"""
function withDiscreteClusters(callbacks, problem, clusters::Vector)
  isempty(clusters) && return callbacks
  local added = Vector{Any}(undef, length(clusters))
  for (i, c) in enumerate(clusters)
    try
      _bind!(c, problem)
    catch err
      error("[events] the discretes $(join(c.names, ", ")) cannot be read from the problem: " *
            sprint(showerror, err))
    end
    added[i] = _clusterCallback(c)
  end
  return _joinCallbacks(callbacks, added...)
end
