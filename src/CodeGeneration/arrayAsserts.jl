#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2026, Open Source Modelica Consortium (OSMC),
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

#= The asserts of the array models (ArrayPreserveDE) during a solve: one method for every model, over its parameters `p` and
   the model's code they hold (`p.code`, ArrayModelCode; its own `checkAsserts` evaluates them). =#

"""
    _assertFailed(p, k, instance, t, message) -> Bool

The assert `k` (`asserts`) of the instance `instance` (an algorithm's: `(k, column)`) violated at `t`: an error
(`ModelicaAssertionError`), a warning once per instance (`AssertionLevel.warning`). While `p.state.probe`
(`_violated!` looks for a violation without reporting it) only recorded.
"""
function _assertFailed(p::ArrayModelParameters, k::Int, instance::Union{Int, Tuple{Int, Int}}, t::Real,
                       message::AbstractString)::Bool
  local (condition::String, _, warning::Bool) = p.code.asserts[k]
  if p.state.probe
    (warning && instance in p.state.warned) || (p.state.violated = true)
    return true
  end
  warning || throw(ModelicaAssertionError(Float64(t), message, condition))
  instance in p.state.warned ||
    (push!(p.state.warned, instance); @warn string("Assertion violated at time ", t, ": ", message) condition)
  return true
end

"Whether an assert is violated at (u, t) (a warning reported already does not count)."
function _violated!(u::AbstractVector, p::ArrayModelParameters, t::Real)::Bool
  p.state.probe = true; p.state.violated = false
  try
    p.code.checkAsserts(u, p, t)
  finally
    p.state.probe = false
  end
  return p.state.violated
end

"The parts of the solver's tolerance a state is moved by, in turn, in `_stepBackWithinTolerance!`."
const TOLERANCE_PARTS = (1.0e-6, 1.0e-4, 1.0e-2)

"""
    _stepBackWithinTolerance!(integrator) -> Bool

The state at the end of a step where a function of the equations throws, moved back towards the step's start, each
state by at most a small part of its tolerance (`TOLERANCE_PARTS`), to where none does; it is the solver's solution as
much as the one it had. MSL InverseIncompressible_sh_T: s1 is integrated to s_max, the end of the range
solveOneNonlinearEquation searches, and was 1e-11 past it by rounding: no root in the range, and the simulation ended
in an error at its last step. Whether it was moved; an error that is there within the tolerance too stands.
"""
function _stepBackWithinTolerance!(integrator::DiffEqBase.DEIntegrator)::Bool
  local (u::AbstractVector, before::AbstractVector) = (integrator.u, integrator.uprev)
  local tolerance::Vector{Float64} = integrator.opts.abstol .+ integrator.opts.reltol .* max.(abs.(u), abs.(before))
  for part::Float64 in TOLERANCE_PARTS
    local back::AbstractVector = u .- clamp.(u .- before, .-part .* tolerance, part .* tolerance)
    if _evaluates(back, integrator.p, integrator.t)
      copyto!(u, back)
      return true
    end
  end
  return false
end

"Whether the rows the asserts need evaluate at (u, t), no assert violated (`_violated!`)."
function _evaluates(u::AbstractVector, p::ArrayModelParameters, t::Real)::Bool
  try
    return !_violated!(u, p, t)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    return false
  end
end

"`_violated!` at the end of a step; where the equations throw there, `_stepBackWithinTolerance!` first."
function _violatedAtStep!(u::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Bool
  try
    return _violated!(u, integrator.p, t)
  catch err
    (err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS && _stepBackWithinTolerance!(integrator)) || rethrow()
    return false
  end
end

"""
    _assertStep(u, t, integrator) -> Bool

After a step: an assert violated at its end is reported at the first violating time in the step (bisection on the
step's interpolation), as the MTK path reports the crossing; within the step with its discrete state (the step start's:
an event that ended it changed them) and the state just before an event that ended it (a reinit moved it); else the
event's, at it. A violation at a crossing of the asserts' relations (`hasCrossingAsserts`) is decided halfway to the
next check, not at the step that ends at it (`_assertPending!`).
"""
function _assertStep(u::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Bool
  local p::ArrayModelParameters = integrator.p
  local c::ArrayModelCode = p.code
  try
    if c.hasCrossingAsserts
      _assertPending!(integrator)
      p.state.pending[1] == t && return false
    end
    _violatedAtStep!(u, t, integrator) || return false
    local stepStart::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}} = p.state.stepStart
    local uLeft::AbstractVector = p.state.leftLimit[1] == t ? p.state.leftLimit[2] : u
    _withDiscreteState(() -> _violated!(uLeft, p, t), p, stepStart) || return (c.checkAsserts(u, p, t); false)
    _withDiscreteState(p, stepStart) do
      local hi::Float64 = _firstViolation(integrator, p, Float64(integrator.tprev), Float64(t))
      c.checkAsserts(hi == t ? uLeft : integrator(hi), p, hi)
    end
    return false
  finally
    p.state.stepStart = _keepDiscreteState!(p.state.stepStart, p)
  end
end

"The time in (`lo`, `hi`] an assert is first violated at, `hi` violating, to 1e-12 relative (bisection, `_assertStep`)."
function _firstViolation(integrator::DiffEqBase.DEIntegrator, p::ArrayModelParameters, lo::Float64, hi::Float64)::Float64
  hi > lo || return hi
  for _ in 1:100
    local mid::Float64 = (lo + hi) / 2
    _violated!(integrator(mid), p, mid) ? (hi = mid) : (lo = mid)
    hi - lo <= 1.0e-12 * max(1.0, abs(hi)) && break
  end
  return hi
end

"""
    _assertPending!(integrator)

A crossing of the asserts' relations (its time and state): decided at the next check, halfway to it, as the scalarized
path: a relation that touches its boundary (a piston at its top dead center) is past it by rounding there and holds
again; one that crosses fails halfway too, reported at the crossing, or after it where the relation is at its boundary
there (`x <= lim` at x = lim holds) at the first violation, by bisection on the step's interpolation. Within the step
its discrete state is the step start's (an event that ended it changed them).
"""
function _assertPending!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local p::ArrayModelParameters = integrator.p
  local c::ArrayModelCode = p.code
  local (τp::Float64, up::Vector{Float64}) = p.state.pending
  (isnan(τp) || integrator.t <= τp) && return nothing
  p.state.pending = (NaN, Float64[])
  local τm::Float64 = (τp + integrator.t) / 2
  local within::Bool = integrator.tprev <= τm
  local decide::Function = () -> begin
    local (um::AbstractVector, tm::Float64) =
      within ? (integrator(τm), τm) : (copy(integrator.u), Float64(integrator.t))
    _violated!(um, p, tm) || return nothing
    _violated!(up, p, τp) && return (c.checkAsserts(up, p, τp); nothing)
    (within && integrator.tprev <= τp) || return (c.checkAsserts(um, p, tm); nothing)
    local lo::Float64 = τp; local hi::Float64 = tm
    for _ in 1:100
      local mid::Float64 = (lo + hi) / 2
      _violated!(integrator(mid), p, mid) ? (hi = mid) : (lo = mid)
      hi - lo <= 1.0e-12 * max(1.0, abs(hi)) && break
    end
    c.checkAsserts(integrator(hi), p, hi)
    return nothing
  end
  within ? _withDiscreteState(decide, p, p.state.stepStart) : decide()
  return nothing
end

"""
    AssertCrossings(f)

The condition of the asserts' crossings, the entry's function `f` (`assertCrossings!`), with the sign after its crossing at the
start of a step for a relation that crossed there or within the instant before it (`_instantLength`): one that hovers on its
boundary by the round-off of a loop's solution had the sign before it again, and ended every step one ulp after the last
(ModelicaTest TestInitialization: the flow through a pipe with a pressure drop of 1e-4 Pa at 1e5 Pa, 100000 steps at
t = 0.0565). A crossing back within the step is found as any other.
"""
struct AssertCrossings{F} <: Function
  f::F
end

"The part of a step its start is evaluated within: DiffEqBase searches after an event from `repeat_nudge`, 1/100 of the step, on."
const STEP_START = 0.011

function (c::AssertCrossings)(out::AbstractVector, u::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Nothing
  c.f(out, u, t, integrator)
  local (at::Vector{Float64}, sign::Vector{Int8}) = integrator.p.state.assertCrossed
  local start::Float64 = integrator.tprev
  (isempty(at) || t - start > STEP_START * (integrator.t - start)) && return nothing
  for k::Int in eachindex(at)
    start - at[k] <= _instantLength(start) && (out[k] = sign[k])
  end
  return nothing
end

"A crossing of the asserts' relations: pending (`_assertPending!`), decided at the next check."
function affectAssertCrossing!(integrator::DiffEqBase.DEIntegrator, events::AbstractVector{Int8})::Nothing
  _ownRoots!(integrator.p, integrator.t)
  local (at::Vector{Float64}, sign::Vector{Int8}) = integrator.p.state.assertCrossed
  isempty(at) && ((at, sign) = integrator.p.state.assertCrossed = (fill(-Inf, length(events)), zeros(Int8, length(events))))
  for k::Int in eachindex(events)
    events[k] == 0 || ((at[k], sign[k]) = (Float64(integrator.t), Int8(events[k])))
  end
  _assertPending!(integrator)
  isnan(integrator.p.state.pending[1]) && (integrator.p.state.pending = (Float64(integrator.t), copy(integrator.u)))
  DiffEqBase.derivative_discontinuity!(integrator, false)
  return nothing
end

"At the end, a violation still pending is decided on the final state."
function _assertPendingAtEnd!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local p::ArrayModelParameters = integrator.p
  local (τp::Float64, up::Vector{Float64}) = p.state.pending
  isnan(τp) && return nothing
  p.state.pending = (NaN, Float64[])
  _violated!(integrator.u, p, integrator.t) || return nothing
  _violated!(up, p, τp) ? p.code.checkAsserts(up, p, τp) : p.code.checkAsserts(integrator.u, p, integrator.t)
  return nothing
end

