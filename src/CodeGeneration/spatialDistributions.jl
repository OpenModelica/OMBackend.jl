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

#=
(out0, out1) = spatialDistribution(in0, in1, x, positiveVelocity, initialPoints, initialValues) (MLS 3.7.4.2): a
quantity z(y) on y in [0, 1] transported by x: a particle at y has the label x - y while it is in. in0 enters at
y = 0 while x rises, in1 at y = 1 while x falls. out0 = z(0), out1 = z(1); with positiveVelocity out0 = in0, otherwise
out1 = in1.

Each call keeps a history (SpatialDistribution): x, in0 and in1 at every step end and after the events. The value at
y at the time t is that of the particle x(t) - y: the input at its latest entry (the latest time x passed its label
rising, or its label + 1 falling), linear between the recorded points; the initial distribution where it has not
entered. The equations read it through an opaque term (SpatialValueFn) of the time, so a saved point read after the
solve reads the history up to its time. Before the solve's start (the initialization) the initial points.
=#

"""
A call's history: the initial distribution (`values` at `points`) at `x0`, then `x`, `in0`, `in1` at the times `t`;
`rising` while `x` never fell (its entries then found by bisection).
"""
mutable struct SpatialDistribution
  points::Vector{Float64}
  values::Vector{Float64}
  x0::Float64
  t::Vector{Float64}
  x::Vector{Float64}
  in0::Vector{Float64}
  in1::Vector{Float64}
  rising::Bool
end

"The key of the distributions in a task's local storage."
const SPATIAL_STATE_KEY = :omjl_spatial_distributions

"""
The distributions of the solves of the current task, by model name: per task and by name, as the delay histories
(`delayStates`).
"""
spatialStates()::Dict{Symbol, Vector{SpatialDistribution}} =
  get!(() -> Dict{Symbol, Vector{SpatialDistribution}}(), task_local_storage(),
       SPATIAL_STATE_KEY)::Dict{Symbol, Vector{SpatialDistribution}}

"The distributions of `model` in the current task; `nothing` before its solve's start."
spatialState(model::Symbol)::Union{Nothing, Vector{SpatialDistribution}} = get(spatialStates(), model, nothing)

"The current task's distributions dropped: before a solve, so its initialization reads the initial points."
function clearSpatialStates!()::Nothing
  empty!(spatialStates())
  return nothing
end

#= The values are computed in the arguments' number type (a ForwardDiff Dual in a Jacobian): the outputs' derivatives
   by x and by the inputs are the interpolation's. =#

"`z` linear between the points `y` at `yq`; the end values outside."
function _spatialInterpolate(y::AbstractVector{Float64}, z::AbstractVector{Float64}, yq::Real)::Real
  local k::Int = searchsortedlast(y, yq)
  k == 0 && return z[1]
  k == length(y) && return z[end]
  return z[k] + (yq - y[k]) / (y[k + 1] - y[k]) * (z[k + 1] - z[k])
end

"""
The input with which the particle `label` entered while x went from `xa` to `xb` (the inputs `a0`, `a1` to `b0`,
`b1`): rising at y = 0 (x passes the label), falling at y = 1 (x passes the label + 1); `nothing` where it did not.
"""
function _spatialEntry(xa::Float64, a0::Float64, a1::Float64, xb::Real, b0::Real, b1::Real, label::Real)::Union{Nothing, Real}
  if xb > xa
    (xa <= label <= xb) || return nothing
    return a0 + (label - xa) / (xb - xa) * (b0 - a0)
  elseif xb < xa
    local at1 = label + 1.0
    (xb <= at1 <= xa) || return nothing
    return a1 + (xa - at1) / (xa - xb) * (b1 - a1)
  end
  return nothing
end

"""
    spatialValue(d, t, x, in0, in1, y)

The value at `y` at the time `t` of `d`, where x, in0 and in1 are `x`, `in0`, `in1`: the input with which the particle
there entered, the latest entry first (the step from the last point at or before `t` to `t`); the initial
distribution where it did not enter.
"""
function spatialValue(d::SpatialDistribution, t::Float64, x::Real, in0::Real, in1::Real, y::Float64)::Real
  local label = x - y
  local n::Int = searchsortedlast(d.t, t)
  if n >= 1
    local v = _spatialEntry(d.x[n], d.in0[n], d.in1[n], x, in0, in1, label)
    v === nothing || return v
    if d.rising
      #= x never fell: the step where it passed the label =#
      local k::Int = searchsortedlast(view(d.x, 1:n), label)
      if 1 <= k < n
        v = _spatialEntry(d.x[k], d.in0[k], d.in1[k], d.x[k + 1], d.in0[k + 1], d.in1[k + 1], label)
        v === nothing || return v
      end
    else
      for k in (n - 1):-1:1
        v = _spatialEntry(d.x[k], d.in0[k], d.in1[k], d.x[k + 1], d.in0[k + 1], d.in1[k + 1], label)
        v === nothing || return v
      end
    end
  end
  return _spatialInterpolate(d.points, d.values, clamp(d.x0 - label, 0.0, 1.0))
end

"""
    recordSpatial!(d, t, x, in0, in1)

A point of `d`'s history at `t`: past its last point, or at its time with other values (an event's).
"""
function recordSpatial!(d::SpatialDistribution, t::Float64, x::Float64, in0::Float64, in1::Float64)::Nothing
  if !isempty(d.t)
    t < d.t[end] && return nothing
    (t == d.t[end] && x == d.x[end] && in0 == d.in0[end] && in1 == d.in1[end]) && return nothing
    x < d.x[end] && (d.rising = false)
  end
  push!(d.t, t); push!(d.x, x); push!(d.in0, in0); push!(d.in1, in1)
  return nothing
end

#= Named functor (not a closure): ModelingToolkit rebuilds terms and re-infers their type, as for
   DelayedValueFn. Arguments: time, in0, in1, x, positiveVelocity (1.0 or 0.0), the initial points, the initial
   values. =#
struct SpatialValueFn
  model::Symbol
  k::Int
  out::Int
end
SymbolicUtils.promote_symtype(::SpatialValueFn, _...) = Real
SymbolicUtils.promote_shape(::SpatialValueFn, ::SymbolicUtils.ShapeT...) = SymbolicUtils.ShapeVecT()

function (f::SpatialValueFn)(t, in0, in1, x, positiveVelocity, initial...)
  local positive::Bool = _primalValue(positiveVelocity) != 0
  #= the input itself at its end: its derivative too =#
  f.out == 1 && positive && return in0
  f.out == 2 && !positive && return in1
  local y::Float64 = f.out == 1 ? 0.0 : 1.0
  local states = spatialState(f.model)
  if states === nothing || f.k > length(states)
    local n::Int = length(initial) ÷ 2
    return _spatialInterpolate(Float64[_primalValue(initial[i]) for i in 1:n],
                               Float64[_primalValue(initial[n + i]) for i in 1:n], y)
  end
  return spatialValue(states[f.k], Float64(_primalValue(t)), x, in0, in1, y)
end

"""
    spatialLookup(model, k, out, t, in0, in1, x, positiveVelocity, initial...)

The term for output `out` of `model`'s spatialDistribution() call `k` at the time `t`.
"""
spatialLookup(model::Symbol, k::Integer, out::Integer, args...) =
  hasSymbolicArgs(args...) ? makeSymbolicTerm(SpatialValueFn(model, k, out), Any[args...]) :
                             SpatialValueFn(model, k, out)(args...)

"""
    withSpatialRecords(callbacks, problem, model, args) -> callbacks

`model`'s histories of its spatialDistribution() calls, each call's arguments `args[k]` (symbolic, in `problem`'s
system: in0, in1, x, positiveVelocity, the initial points and values): created at the start of each solve, then filled
by two callbacks that only read, as the delay histories (withDelayRecords): at each step's end and after the event
callbacks.
"""
function withSpatialRecords(callbacks, problem, model::Symbol, args::Vector)
  isempty(args) && return callbacks
  local sys = problem.f.sys
  local flat::Vector{Any} = Any[a for c in args for a in c]
  local values = ModelingToolkit.build_explicit_observed_function(sys, flat)
  local sizes::Vector{Int} = Int[length(c) for c in args]
  local record = function (u, t, integrator)
    local states = spatialState(model)
    states === nothing && return false
    local v = Base.invokelatest(values, u, integrator.p, t)
    local o::Int = 0
    for (k, d) in enumerate(states)
      recordSpatial!(d, Float64(t), Float64(v[o + 3]), Float64(v[o + 1]), Float64(v[o + 2]))
      o += sizes[k]
    end
    return false
  end
  local start! = function (_, u, t, integrator)
    local v = Base.invokelatest(values, u, integrator.p, t)
    local states = SpatialDistribution[]
    local o::Int = 0
    for m in sizes
      local n::Int = (m - 4) ÷ 2
      local d = SpatialDistribution(Float64[v[o + 4 + i] for i in 1:n], Float64[v[o + 4 + n + i] for i in 1:n],
                                    Float64(v[o + 3]), Float64[], Float64[], Float64[], Float64[], true)
      recordSpatial!(d, Float64(t), Float64(v[o + 3]), Float64(v[o + 1]), Float64(v[o + 2]))
      push!(states, d)
      o += m
    end
    spatialStates()[model] = states
    return nothing
  end
  local never! = _ -> nothing
  local cbStepEnd = DiffEqBase.DiscreteCallback(NotAnEvent(record), never!; save_positions = (false, false))
  local cbAfterEvents = DiffEqBase.DiscreteCallback(NotAnEvent(record), never!; initialize = start!,
                                                    save_positions = (false, false))
  return _joinCallbacks(cbStepEnd, callbacks, cbAfterEvents)
end
