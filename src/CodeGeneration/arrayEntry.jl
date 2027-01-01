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

#= Author: John Tinnerholm

   The entry functions of an array model (ArrayPreserveDE), common to every model, most run once per simulation: its parameters,
   the problem's parts (the initialization, the event callbacks), the problem and `simulate`. A model's module passes
   what is its own as data (`ArrayEntry`, its `ENTRY`): they are compiled once, into the package image, not again in
   each model's module (a quarter of a second per model: the constructors of the problem and its callbacks inferred
   again). One text for a translate's module, whose functions are held as `Function` (`ErasedEntry`), and for an
   executable, whose entry holds each function's own type (`specialized`, `entrySpecializedProblem`): every call is
   resolved at compile time there, as juliac's trimming needs. =#

import ..CodeGeneration: NotAnEvent

"""
    SharedTgrad{F}(rhs!)

The derivative in time of an array model's right-hand side `rhs!` (Rosenbrock methods), one method for every model:
central differences of the step the solver's own take away from t = 0 (relative to |t|), near t = 0 a billionth of the
run: the solver's step 6e-6 there spans all of MSL DifferenceAmplifier's sources (a damped 0.2 GHz sine, ramps of 1 ns),
and its steps shrank to 1e-25. At most a thousandth of the run times that: a step relative to |t| grew with the run,
and its truncation error with its square (MSL Machines SMEE_Generator at t = 22 s: a step of 1.3e-4 s, 3e-4 off the
50 Hz sources' derivative; Rosenbrock's steps shrank from 5e-3 to 1.5e-4 s over the run, 619000 for 30 s). Of the
times as represented (their differences, not the step). One-sided, from t on, where t - h is before the last event at or
before t (`_lastEventTime`): there the right-hand side is the one of before the event where it reads what is not held
(a table's value call at a time before its event: ModelicaTest CombiTimeTable Test10, `y` 0 instead of 1 at 1 - 1.2e-8
in the step after the event at 1; the integrator of `(y - step.y)^2` took 3.7e-24, and `err.y <= 0` failed). There of
second order, from t, t + h and t + 2h, of the same step and error order as the central difference: a first-order
difference of that step was 1.6e-6 off a 1000 rad/s sine's derivative (MSL SimpleTriacCircuit stopped at MaxIters), and
a smaller step is no cure, as time is rounded relative to |t| inside the right-hand side. An error
in the right-hand side is recorded as the step-rejecting RHS's (`StepRejectingRHS`).
"""
struct SharedTgrad{F <: Function} <: Function
  rhs!::F
  SharedTgrad{F}(@nospecialize(rhs!)) where {F <: Function} = new{F}(rhs!)
end

function (g::SharedTgrad)(dT::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real)::Nothing
  local tend::Float64 = abs(p.tend[1])
  local scale::Float64 = max(min(abs(Float64(t)), 1.0e-3 * tend), 1.0e-9 * tend, floatmin(Float64))
  local h::Float64 = cbrt(eps(Float64)) * scale
  local (tAfter::Float64, tBefore::Float64) = (Float64(t) + h, Float64(t) - h)
  local oneSided::Bool = tBefore < _lastEventTime(p, Float64(t))
  local tFar::Float64 = oneSided ? Float64(t) + 2.0 * h : Float64(t)
  oneSided && (tBefore = Float64(t))
  local after::Vector{eltype(dT)} = eltype(dT) === Float64 ? p.tgradAfter : similar(dT)
  local before::Vector{eltype(dT)} = eltype(dT) === Float64 ? p.tgradBefore : similar(dT)
  try
    g.rhs!(after, u, p, tAfter)
    oneSided && g.rhs!(dT, u, p, tFar) #= dT holds the right-hand side at t + 2h until the combination below =#
    g.rhs!(before, u, p, tBefore)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    LAST_RHS_ERROR[] = err
    fill!(dT, NaN)
    return nothing
  end
  if oneSided
    #= the three-point formula at t of the times as represented, (-3 f0 + 4 f1 - f2) / 2h for equal spacings, as
       c1 (f1 - f0) + c2 (f2 - f0) (c0 = -(c1 + c2)): its weights are 1/h, 1e14 near t = 0, and their sum as rounded
       is not 0, so a right-hand side that does not depend on time got a derivative of a hundredth of its values =#
    local (d1::Float64, d2::Float64) = (tAfter - tBefore, tFar - tBefore)
    local (c1::Float64, c2::Float64) = (d2 / (d1 * (d2 - d1)), -d1 / (d2 * (d2 - d1)))
    dT .= c1 .* (after .- before) .+ c2 .* (dT .- before)
  else
    dT .= (after .- before) ./ (tAfter - tBefore)
  end
  return nothing
end

"""
    _lastEventTime(p, t) -> Float64

The time of the last event at or before `t` (the start counts as one): the last entry of the discrete values' log
(`p.dlog`, an entry from each event on) at or before `t`; -Inf where none is.
"""
function _lastEventTime(p::ArrayModelParameters, t::Float64)::Float64
  local log::Vector{Tuple{Float64, Vector{Float64}}} = p.dlog
  for k::Int in length(log):-1:1
    local te::Float64 = log[k][1]
    te <= t && return te
  end
  return -Inf
end

"""
    SharedReplayObjects{S, E, O}(startObjects!, equations!, objectCall!, nAlg, positions)

The external objects as the run left them at a time `tau` (`ArrayModelCode.replayObjects!`), one method for every
model: the logged calls up to it made again in their order, from where the objects are (`objectAt`) or, for an earlier
time, from the first; each with the variables of its time (the state `u` is the read's: the calls' arguments are
functions of time). The model's own functions are its fields (`Function` in a translate's module; their own types in
an executable's, `specialized`).
"""
struct SharedReplayObjects{S <: Function, E <: Function, O <: Function} <: Function
  startObjects!::S
  equations!::E
  objectCall!::O
  nAlg::Int
  #= a when-body's call reads an external object (POSITIONS_OBJECTS) =#
  positions::Bool
  SharedReplayObjects{S, E, O}(@nospecialize(s), @nospecialize(e), @nospecialize(o), nAlg::Int,
                               positions::Bool) where {S <: Function, E <: Function, O <: Function} =
    new{S, E, O}(s, e, o, nAlg, positions)
end

"In the place of `startObjects!` of a model without external objects made at each start: none made again."
_noStartObjects(p::ArrayModelParameters)::Bool = false

function (r::SharedReplayObjects)(u::AbstractVector, p::ArrayModelParameters, tau::Real)::Nothing
  #= the objects made at each start as `p`'s values make them: another problem's start may have made others =#
  r.startObjects!(p)::Bool && (p.state.objectAt = 0)
  r.positions || return nothing
  local log::Vector{Tuple{Float64, Int, Int}} = p.state.objectLog
  local m::Int = searchsortedlast(log, (Float64(tau), typemax(Int), typemax(Int)))
  local from::Int = m >= p.state.objectAt ? p.state.objectAt + 1 : 1
  local a::Vector{Float64} = zeros(r.nAlg)
  local du::AbstractVector = similar(u)
  for i::Int in from:m
    local (ti::Float64, id::Int, which::Int) = log[i]
    r.equations!(du, a, u, p, ti, NO_CROSSINGS, false)
    r.objectCall!(du, a, u, p, ti, NO_CROSSINGS, false, false, id, which)
  end
  p.state.objectAt = m
  return nothing
end

"""
    SharedInitialAlgorithms{P}(pass!)

The initial algorithms once at the start (`ArrayModelCode.initialAlgorithms!`; asserts checked), one method for every
model: two passes of the model's `initialAlgorithmsPass!`, the second, where an evaluation of the equations in the
first failed, from the same pre() of the lifted clusters' variables as the first.
"""
struct SharedInitialAlgorithms{P <: Function} <: Function
  pass!::P
  SharedInitialAlgorithms{P}(@nospecialize(pass!)) where {P <: Function} = new{P}(pass!)
end

function (i::SharedInitialAlgorithms)(u::AbstractVector, p::ArrayModelParameters, t::Real)::Nothing
  local cp::Vector{Int} = p.code.clusterPre
  local dpre0::Vector{Float64} = p.dpre[cp]
  i.pass!(u, p, t, true)::Bool || return nothing
  p.dpre[cp] = dpre0
  i.pass!(u, p, t, false)
  return nothing
end

"A function of a model's code with its functions' own types (`specializedCode`): an executable's."
specialized(@nospecialize(f)) = f
specialized(r::SharedReplayObjects) =
  SharedReplayObjects{typeof(r.startObjects!), typeof(r.equations!), typeof(r.objectCall!)}(r.startObjects!, r.equations!,
                                                                                            r.objectCall!, r.nAlg, r.positions)
specialized(i::SharedInitialAlgorithms) = SharedInitialAlgorithms{typeof(i.pass!)}(i.pass!)

"""
    ArrayParameterData(; model, flat, ...)

What the parameter argument of a model's problem is made of (`entryParameters`), the model module's constants: its
parameter values in their layout, its String parameters, the sizes of its discrete state and buffers, its start values
and the patterns and first guesses of its algebraic loops. Made by keyword: one of its many fields of a type is not
taken for another.
"""
Base.@kwdef struct ArrayParameterData
  model::Module
  flat::Vector{Float64}
  stringValues::Vector{String}
  stringParameters::Dict{String, Int}
  #= the String parameters a binding or the structure reads: no override =#
  fixedStrings::Set{Int}
  #= a parameter computed at each start: the values through the model's `overriddenParameters` =#
  startComputed::Bool
  nRelations::Int
  nWhens::Int
  nSamples::Int
  nDelays::Int
  nAlg::Int
  nInitLoops::Int
  d0::Vector{Float64}
  u0::Vector{Float64}
  blockPatterns::Vector{_SPARSE.SparseMatrixCSC{Float64, Int}}
  blockColors::Vector{Vector{Int}}
  blockGuesses::Vector{Vector{Float64}}
  blockLinear::Vector{Bool}
  blockNominals::Vector{Vector{Float64}}
  loopGuesses::Vector{Matrix{Float64}}
  stateNominals::Vector{Float64}
end

"""
    ArrayEntryFunctions{PS, ...}(parameterStarts!, ...)

The functions of a model's own that the entry functions call (`ArrayEntry.functions`), in the order of the fields
(the generator passes them by the fields' names: `_emitModule`). In a translate's module each as `Function`
(`ErasedEntryFunctions`: one type for every model, called dynamically: most once per simulation, the right-hand side
and the asserts' crossings at the steps that read them through `SharedTgrad` and the callbacks); in an executable's with
its own type (`specialized`). A function the model does not have is `_noEntryFunction`, never called.
"""
struct ArrayEntryFunctions{PS <: Function, PA <: Function, IP <: Function, FP <: Function, SS <: Function, CI <: Function,
                           IV <: Function, AC <: Function, R <: Function, J <: Function, OP <: Function}
  parameterStarts!::PS
  parameterAlgorithms!::PA
  initialAlgorithmsPass!::IP
  freeParameterStarts!::FP
  sampleSchedule!::SS
  checkInitialAsserts::CI
  invariants!::IV
  assertCrossings!::AC
  rhs!::R
  jacobianPattern::J
  overriddenParameters::OP
  #= one method for every model, not specialized on the model's functions; `new` of a splat does not convert: each
     argument is a function, of the type its parameter names =#
  ArrayEntryFunctions{PS, PA, IP, FP, SS, CI, IV, AC, R, J, OP}(@nospecialize(fields...)) where {PS, PA, IP, FP, SS, CI, IV,
                                                                                               AC, R, J, OP} =
    new{PS, PA, IP, FP, SS, CI, IV, AC, R, J, OP}(fields...)
end

"The functions of a translate's module: one type for every model."
const ErasedEntryFunctions = ArrayEntryFunctions{Function, Function, Function, Function, Function, Function, Function, Function,
                                                 Function, Function, Function}

"""
    ArrayEntry(code, functions; parameters, startsAtEachStart, ...)

What the entry functions common to every array model (`entryParameters`, `entryProblemParts`, `entryProblem`,
`entrySimulate`, `entrySpecializedProblem`) read of a model, its module's `ENTRY`: its code (`CODE`), what its
parameters are made of (with its module and start values), what the model has and uses, and the functions of its own
that they call. A translate's module holds an `ErasedEntry`; an executable's the same with its code's and functions'
own types (`specialized`). What it has and uses by keyword: one flag is not taken for another.
"""
struct ArrayEntry{C <: ArrayModelCode, F <: ArrayEntryFunctions}
  code::C
  functions::F
  parameters::ArrayParameterData
  #= a start value reads a parameter computed at each start: the starts from the parameters at every start =#
  startsAtEachStart::Bool
  usesHomotopy::Bool
  usesInitial::Bool
  #= a when-condition reads terminal() =#
  usesTerminal::Bool
  hasParameterAlgorithms::Bool
  hasInitialAlgorithms::Bool
  hasFreeStarts::Bool
  hasInitialAsserts::Bool
  #= asserts of the equations or of the functions' bodies =#
  hasAsserts::Bool
  nDiscreteUnknowns::Int
  #= the asserts' relations on continuous values (assertCrossings!) =#
  nAssertCrossings::Int
  minDelayTime::Float64
  continuousDelays::Bool
  #= the Jacobian is constant between events (`_constantJacobian`): kept by `ColoredJacobian` =#
  constantJacobian::Bool
end

function ArrayEntry(code::C, functions::F; parameters::ArrayParameterData, startsAtEachStart::Bool, usesHomotopy::Bool,
                    usesInitial::Bool, usesTerminal::Bool, hasParameterAlgorithms::Bool, hasInitialAlgorithms::Bool,
                    hasFreeStarts::Bool, hasInitialAsserts::Bool, hasAsserts::Bool, nDiscreteUnknowns::Int,
                    nAssertCrossings::Int, minDelayTime::Float64, continuousDelays::Bool,
                    constantJacobian::Bool = false)::ArrayEntry{C, F} where {C <: ArrayModelCode, F <: ArrayEntryFunctions}
  return ArrayEntry{C, F}(code, functions, parameters, startsAtEachStart, usesHomotopy, usesInitial, usesTerminal,
                          hasParameterAlgorithms, hasInitialAlgorithms, hasFreeStarts, hasInitialAsserts, hasAsserts,
                          nDiscreteUnknowns, nAssertCrossings, minDelayTime, continuousDelays, constantJacobian)
end

"""
    ParameterTable(values, names, elements, layout, fixed, rules, startComputed, startOpaque, startGiven, startObjects,
                   startObjectInputs, startObject!)

The parameters of an array model for its values with overrides (`(table)(numeric, time)`: the flat vector `ArrayModelParameters` takes)
and at a start: the translated `values` by symbol, the parameters and their elements by `names` (Modelica's and canonical), their
places in the flat vector (`layout`), the structural ones (`fixed`), the bindings (`ParameterRule`, in dependency order), those a
start computes (`startComputed`; of these `startOpaque` the ones the translation knew nothing of, `startGiven` the ones the start
time gives), and the external objects made at each start, by the last parameter their constructors read (`startObjects`).
The methods were in each model's module and compiled again with it (70 ms where a parameter is computed at the start or overridden).
"""
struct ParameterTable <: Function
  values::Dict{Symbol, Any}
  names::Dict{String, Symbol}
  elements::Dict{String, Tuple{Symbol, Tuple}}
  layout::Vector{Tuple{Symbol, Int, Int, Vector{Int}}}
  fixed::Vector{Symbol}
  rules::Vector{ParameterRule}
  startComputed::Set{Symbol}
  startOpaque::Set{Symbol}
  startGiven::Set{Symbol}
  startObjects::Dict{Symbol, Vector{Int}}
  startObjectInputs::Set{Symbol}
  startObject!::Function
end

(table::ParameterTable)(numeric::Dict{String, Any}, time::Float64 = 0.0)::Vector{Float64} =
  flatParameters(table, parameterValues(table, numeric, time))

"""
    parameterValues(table, overrides, time) -> Dict{Symbol, Any}

The parameter values of `table` with `overrides` (Modelica names of parameters or of their elements => values), at the start time
`time`, in the rules' dependency order:
- one overridden whole takes the given value; an element override is set after its parameter's rule, when that runs, else into its
  value;
- one computed at the start (`startComputed`) from its rule, changed for its readers when a dependency changed or an element of it
  was overridden;
- one with a value computed again when a dependency changed, changed when its value differs from the translated one; one whose
  changed dependencies are all `startOpaque` keeps its value without a rule (the translation computed it without them);
- a structural one (`fixed`) the overrides change is an error: the code holds its translated value.
"""
function parameterValues(table::ParameterTable, overrides::Dict{String, Any}, time::Float64)::Dict{Symbol, Any}
  local vals::Dict{Symbol, Any} = Dict{Symbol, Any}(k => copy(v) for (k::Symbol, v) in table.values)
  vals[START_TIME_KEY] = time
  local whole::Set{Symbol} = Set{Symbol}()
  local later::Dict{Symbol, Vector{Tuple{Tuple, Any}}} = Dict{Symbol, Vector{Tuple{Tuple, Any}}}()
  for (name::String, v) in overrides
    if haskey(table.names, name)
      local named::Symbol = table.names[name]
      vals[named] = _overrideValue(name, vals[named], v)
      push!(whole, named)
    elseif haskey(table.elements, name)
      local (array::Symbol, at::Tuple) = table.elements[name]
      push!(get!(Vector{Tuple{Tuple, Any}}, later, array), (at, _overrideValue(name, vals[array][at...], v)))
    elseif any(n::String -> startswith(n, name * "["), keys(table.names))
      #= a model on the code of its elements (`elementsArrayTargetCode`): only those the equations read have a parameter, so
         an array cannot be checked against its size =#
      error(string("array model: the elements of ", name, " are parameters of their own in this model's code: override ", name, "[1], ... instead"))
    else
      error(string("array model: no parameter named ", name, " (or it is not used by the equations)"))
    end
  end
  for sym::Symbol in union(whole, keys(later))
    sym in table.fixed && error(string("array model: parameter ", sym, " is structural (array sizes, subscripts, if-equation conditions, ",
                                       "values in differentiated equations) or read by a start the code does not compute; translate again"))
  end
  local changed::Set{Symbol} = copy(whole)
  for (sym::Symbol, deps::Vector{Symbol}, rule::Union{Nothing, Function}) in table.rules
    if !(sym in whole)
      local atStart::Bool = sym in table.startComputed
      local depChanged::Bool = any(in(changed), deps)
      if atStart || (depChanged && !(rule === nothing && _opaqueOnly(deps, changed, table.startOpaque)))
        rule === nothing && error(string("array model: parameter ", sym, " depends on a changed parameter, but its binding cannot be computed here"))
        #= of the translated value's type (a Real array bound to Integers: {m, n}) =#
        vals[sym] = convert(typeof(table.values[sym]), rule(vals))
      end
      (atStart ? depChanged || (sym in table.startGiven && vals[sym] != table.values[sym]) : vals[sym] != table.values[sym]) &&
        push!(changed, sym)
    end
    if haskey(later, sym)
      for (at::Tuple, v) in later[sym]
        vals[sym][at...] = v
      end
      push!(changed, sym)
    end
    #= the external objects made at each start whose constructors read it last (`startObject!`) =#
    local slots::Union{Nothing, Vector{Int}} = get(table.startObjects, sym, nothing)
    if slots !== nothing
      for k::Int in slots
        table.startObject!(k, vals)
      end
    end
  end
  for sym::Symbol in table.fixed
    sym in changed && error(string("array model: parameter ", sym, " is structural (array sizes, subscripts, if-equation conditions, ",
                                   "values in differentiated equations) and changes with the overrides; translate again"))
  end
  return vals
end

"Whether each of `deps` that is in `changed` is in `opaque` (`parameterValues`)."
function _opaqueOnly(deps::Vector{Symbol}, changed::Set{Symbol}, opaque::Set{Symbol})::Bool
  for d::Symbol in deps
    (d in changed && !(d in opaque)) && return false
  end
  return true
end

"The parameter values `vals` (`parameterValues`) as the flat vector of the table's layout."
function flatParameters(table::ParameterTable, vals::Dict{Symbol, Any})::Vector{Float64}
  local n::Int = isempty(table.layout) ? 0 : maximum(((_, off, len, _),) -> off + len, table.layout)
  local out::Vector{Float64} = Vector{Float64}(undef, n)
  for (sym::Symbol, off::Int, len::Int, _) in table.layout
    local v::Any = vals[sym]
    if v isa AbstractArray
      out[(off + 1):(off + len)] .= vec(v)
    else
      out[off + 1] = Float64(v)
    end
  end
  return out
end

"""
    startObjectsAgain!(table, values) -> Bool

The external objects made at each start (`ParameterTable.startObjects`) made again from the parameter values `values` of a problem where
they differ from those the objects were made of; whether one was.
"""
function startObjectsAgain!(table::ParameterTable, values::Vector{Float64})::Bool
  isempty(table.startObjects) && return false
  local vals::Dict{Symbol, Any} = Dict{Symbol, Any}()
  for (sym::Symbol, off::Int, len::Int, dims::Vector{Int}) in table.layout
    sym in table.startObjectInputs || continue
    local v::Any = table.values[sym]
    vals[sym] = v isa AbstractArray ? convert(typeof(v), reshape(values[(off + 1):(off + len)], dims...)) :
                                      convert(typeof(v), values[off + 1])
  end
  local made::Bool = false
  for slots::Vector{Int} in Base.values(table.startObjects), k::Int in slots
    made |= table.startObject!(k, vals)
  end
  return made
end

"The Jacobian's sparsity pattern a model's `jacobianPattern` gives (`nothing`: dense)."
const JacobianPattern = Union{Nothing, _SPARSE.SparseMatrixCSC{Float64, Int}}

"""
    SharedJacobianPattern(rows, columns, n)

A model's `jacobianPattern`: its Jacobian's sparsity pattern of `n` states, a new one per call; without arguments dense (`nothing`).
One type for every model.
"""
struct SharedJacobianPattern <: Function
  rows::Vector{Int}
  columns::Vector{Int}
  n::Int
end
SharedJacobianPattern()::SharedJacobianPattern = SharedJacobianPattern(Int[], Int[], -1)
(j::SharedJacobianPattern)()::JacobianPattern =
  j.n < 0 ? nothing : _SPARSE.sparse(j.rows, j.columns, ones(length(j.rows)), j.n, j.n, _keepFirst)

"The entry of a translate's module: one type for every model."
const ErasedEntry = ArrayEntry{ErasedArrayModelCode, ErasedEntryFunctions}

"`fs` with each function's own type."
function specialized(fs::ArrayEntryFunctions)::ArrayEntryFunctions
  local own::Vector{Any} = Any[getfield(fs, f) for f in fieldnames(ArrayEntryFunctions)]
  return ArrayEntryFunctions{map(typeof, own)...}(own...)
end

"`e` with its code's and its functions' own types: an executable's entry (`entrySpecializedProblem`)."
function specialized(e::ArrayEntry)::ArrayEntry
  return ArrayEntry(specializedCode(e.code), specialized(e.functions); parameters = e.parameters,
                    startsAtEachStart = e.startsAtEachStart, usesHomotopy = e.usesHomotopy, usesInitial = e.usesInitial,
                    usesTerminal = e.usesTerminal, hasParameterAlgorithms = e.hasParameterAlgorithms,
                    hasInitialAlgorithms = e.hasInitialAlgorithms, hasFreeStarts = e.hasFreeStarts,
                    hasInitialAsserts = e.hasInitialAsserts, hasAsserts = e.hasAsserts,
                    nDiscreteUnknowns = e.nDiscreteUnknowns, nAssertCrossings = e.nAssertCrossings,
                    minDelayTime = e.minDelayTime, continuousDelays = e.continuousDelays,
                    constantJacobian = e.constantJacobian)
end

"""
    _endsAtStart(code, p) -> Bool

Whether a terminate() or a structural change at the initialization ended the run of `p` at its start: its problem is
of zero length then, and its solve the stopped one's (`solveStoppedAtStart`).
"""
_endsAtStart(code::ArrayModelCode, p::ArrayModelParameters)::Bool =
  (code.hasTerminate || code.hasStructural) && !(p.state.terminated === nothing && first(p.state.structural) == 0)

"""
    entryParameters(e, tspan, parameters) -> ArrayModelParameters

The parameters and discrete state of a simulation over `tspan` (before the initialization) of the model of `e`, with
its code, and with the overrides `parameters` (name => value).
"""
function entryParameters(e::ArrayEntry{C, F}, tspan::Tuple{Real, Real},
                         parameters::AbstractDict)::ArrayModelParameters{C} where {C <: ArrayModelCode, F <: ArrayEntryFunctions}
  local d::ArrayParameterData = e.parameters
  #= the overrides of String parameters into the run state's values, the others parameterValues' =#
  local strings::Vector{String} = copy(d.stringValues)
  local numeric::Dict{String, Any} = Dict{String, Any}()
  for (name, v) in parameters
    local k::Int = get(d.stringParameters, string(name), 0)
    if k == 0
      numeric[string(name)] = v
    else
      v isa AbstractString ||
        throw(ArgumentError(string("array model: the override of parameter ", name, ", ", repr(v), ", is not a value of its type String")))
      k in d.fixedStrings &&
        error(string("array model: parameter ", name, " is read by a parameter's binding or the structure; translate again"))
      strings[k] = String(v)
    end
  end
  #= the translated values unless overridden or computed at the start; the overrides' path behind a call inference
     does not follow (`Base.inferencebarrier`), so that only a run with overrides compiles it (MSL EngineV6:
     parameterValues and flatParameters 0.27 s) =#
  local values::Vector{Float64} = isempty(numeric) && !d.startComputed ? copy(d.flat) :
    Base.inferencebarrier(e.functions.overriddenParameters)(numeric, Float64(tspan[1]))::Vector{Float64}
  local nU::Int = length(d.u0)
  return ArrayModelParameters(values,
                              zeros(Bool, d.nRelations), copy(d.d0), copy(d.d0), zeros(Bool, d.nWhens),
                              zeros(Bool, d.nSamples), [false], [false], copy(d.u0), copy(d.u0),
                              zeros(Bool, d.nWhens), Tuple{Float64, Vector{Float64}}[], zeros(d.nRelations), [0.0],
                              [Float64(tspan[2])],
                              [1.0], zeros(d.nAlg), zeros(d.nAlg), zeros(nU), zeros(nU),
                              zeros(nU), zeros(d.nAlg),
                              BlockSolver[BlockSolver(d.blockPatterns[k], d.blockColors[k], d.blockGuesses[k], d.blockLinear[k];
                                                      nominal = d.blockNominals[k]) for k in eachindex(d.blockPatterns)],
                              Matrix{Float64}[copy(G) for G in d.loopGuesses],
                              LoopWork{Float64}[LoopWork{Float64}(size(G, 1), size(G, 2), true) for G in d.loopGuesses],
                              InitialPass(false, zeros(d.nInitLoops), zeros(d.nInitLoops)),
                              ArrayRuntimeState(d.nSamples, strings, d.nDelays, d.nWhens), d.model, e.code)
end

"In the place of a function a model does not have (`ArrayEntryFunctions`)."
_noEntryFunction(args...) = error("array model: a function the model does not have was called")

"The start of a run's assert checks (`entryProblemParts`): the discrete state at the step's start, the asserts checked."
function _assertStart!(::DiffEqBase.SciMLBase.DECallback, u::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Nothing
  integrator.p.state.stepStart = _discreteState(integrator.p)
  integrator.p.code.checkAsserts(u, integrator.p, t)
  return nothing
end

"`_assertStart!` of a model whose asserts have crossings: none pending."
function _assertCrossingsStart!(c::DiffEqBase.SciMLBase.DECallback, u::AbstractVector, t::Real,
                                integrator::DiffEqBase.DEIntegrator)::Nothing
  integrator.p.state.pending = (NaN, Float64[]); integrator.p.state.assertCrossed = (Float64[], Int8[])
  return _assertStart!(c, u, t, integrator)
end

"The end of a run's assert checks: a pending assert of the last step raised."
_assertEnd!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_assertPendingAtEnd!(integrator); nothing)

#= The functions of the callbacks of a run's bookkeeping (`entryProblemParts`): named, one type each for every model. =#

"The condition of a callback that only has an initialization or an end: never."
_never(::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Bool = false

"The affect of a callback whose condition does its work."
_noAffect!(integrator::DiffEqBase.DEIntegrator)::Nothing = nothing

"At each accepted step: the loops' roots of that time logged (`logStepRoots!`)."
_stepRootsCondition(::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Bool = (logStepRoots!(integrator); false)

"Whether a delayed jump is due at `t` (delays.jl)."
_delayDue(::AbstractVector, t::Real, integrator::DiffEqBase.DEIntegrator)::Bool =
  delayJumpsDue!(integrator.p.state.delays, Float64(t))

"The step's end as the solver took it into the delays' histories (the left limits)."
_delayLeftCondition(::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Bool = _delayLeft!(integrator)

"The values after the events into the delays' histories."
_delayJumpsCondition(::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Bool = _delayJumps!(integrator)

"Each delay history's first point, at a solve's start."
_delayStartInit!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_delayStart!(integrator); nothing)

"A solve's start from the problem's state after the initialization (`_solveStart!`)."
_solveStartInit!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_solveStart!(integrator); nothing)

"A finite first step, after the other callbacks' initializations (`_finiteFirstStep!`)."
_finiteFirstStepInit!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_finiteFirstStep!(integrator); nothing)

"The terminal event, after a solve's last step (`_terminalEvent!`)."
_terminalFinalize!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_terminalEvent!(integrator); nothing)

"""
    entryProblemParts(e, tspan, parameters, starts) -> (p, u0, cbs)

The parameters `p` with the model's code, the start values `u0` after the initialization and the event callbacks `cbs`
of a simulation of the model of `e` over `tspan`: what the problem's two forms share (`entryProblem`,
`entrySpecializedProblem`). `starts`: the values a mode entered at a structural change starts from (`simulateModes`),
in the place of its initialization; `nothing` at the simulation's start.
"""
function entryProblemParts(e::ArrayEntry{C, F}, tspan::Tuple{Real, Real}, @nospecialize(parameters::AbstractDict),
                           starts::Union{Nothing, AbstractDict{String, Float64}}
                           )::Tuple{ArrayModelParameters{C}, AbstractVector, Vector{Any}} where {C <: ArrayModelCode,
                                                                                                F <: ArrayEntryFunctions}
  local code::C = e.code
  local fs::F = e.functions
  local (nRelations::Int, nWhens::Int) = (e.parameters.nRelations, e.parameters.nWhens)
  local t0::Float64 = Float64(tspan[1])
  local p::ArrayModelParameters{C} = entryParameters(e, tspan, parameters)
  #= abstract: the initialization's functions give an AbstractVector (`homotopyStart!`, `initialClusters!`) =#
  local u0::AbstractVector = copy(e.parameters.u0)
  local cp::Vector{Int} = code.clusterPre
  local clusters::Bool = !isempty(cp)
  #= the starts from the parameters: with overrides, and at each start where one reads a parameter computed there =#
  if e.startsAtEachStart || !isempty(parameters)
    fs.parameterStarts!(u0, p)
    p.upre .= u0; p.ureinit .= u0
  end
  e.hasParameterAlgorithms && fs.parameterAlgorithms!(u0, p, t0)
  #= a mode entered at a structural change starts from the values at the change: the initial equations and
     algorithms hold at the simulation's start (MLS 8.6), initial() is false =#
  local entered::Bool = starts !== nothing
  if entered
    _enterMode!(u0, p, starts)
  else
    #= the start values and guesses, before any solve =#
    local uOrigin::AbstractVector = copy(u0)
    local origin::SolveGuesses = SolveGuesses(p)
    e.usesHomotopy && (u0 = homotopyStart!(u0, p, t0))
    local uStart::AbstractVector = clusters ? copy(u0) : u0
    local preStart::Vector{Float64} = p.dpre[cp]
    local used::Vector{Float64} = p.d[cp]
    local guessStart::Vector{Float64} = clusters ? loopGuesses(p) : Float64[]
    #= the initialization: initial() true (MLS 3.7.4.2) wherever its equations, algorithms and clusters read it =#
    e.usesInitial && (p.initPhase[1] = true)
    #= The solve fails before the initial algorithms have run: run them once, then solve again. =#
    if length(code.initRows) > 0
      if !e.hasInitialAlgorithms
        u0 = initialize(u0, p, t0)
      else
        local guesses::SolveGuesses = SolveGuesses(p)
        u0 = try
          initialize(u0, p, t0)
        catch err
          err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
          local dpre0::Vector{Float64} = p.dpre[cp]
          _restoreGuesses!(p, guesses)
          try
            fs.initialAlgorithmsPass!(u0, p, t0, true)
          catch err2
            err2 isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
          end
          p.dpre[cp] = dpre0
          initialize(u0, p, t0)
        end
      end
    end
    isempty(code.initRedundant) || checkRedundantInitial(u0, p, t0)
    if e.hasInitialAlgorithms
      local dpreAlg0::Vector{Float64} = p.dpre[cp]
      local (dAlg0::Vector{Float64}, vAlg0::Vector{Float64}, uAlg0::AbstractVector) = (copy(p.d), copy(p.values), copy(u0))
      code.initialAlgorithms!(u0, p, t0)
      #= The initial algorithms changed a value the solve read: solve again with their values and run them again, from
         the start values: the solutions before are those of other values, and a loop of several solutions stayed at one
         (Buildings' weather data, read at a time its initial equation had not set yet: a wet bulb temperature of 3740 K,
         then 913 K, where its start value 293 K leads to 285 K). If that fails, keep the first solution. =#
      if length(code.initRows) > 0 && !(isequal(p.d, dAlg0) && isequal(p.values, vAlg0) && isequal(u0, uAlg0))
        local (uFirst::AbstractVector, dFirst::Vector{Float64}, vFirst::Vector{Float64}, preFirst::Vector{Float64}) =
          (copy(u0), copy(p.d), copy(p.values), p.dpre[cp])
        local (guessesFirst::SolveGuesses, relFirst::Vector{Bool}, evvFirst::Vector{Float64}) =
          (SolveGuesses(p), copy(p.rel), copy(p.evv))
        try
          p.dpre[cp] = dpreAlg0
          _restoreGuesses!(p, origin)
          u0 = copy(u0)
          u0[code.initUnknowns] .= view(uOrigin, code.initUnknowns)
          e.usesHomotopy && (u0 = homotopyStart!(u0, p, t0))
          u0 = initialize(u0, p, t0)
          isempty(code.initRedundant) || checkRedundantInitial(u0, p, t0)
          p.dpre[cp] = dpreAlg0
          code.initialAlgorithms!(u0, p, t0)
        catch err
          (err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || err isa _OMBACKEND.UnsupportedLowering) || rethrow()
          u0 = uFirst; p.d .= dFirst; p.values .= vFirst; p.dpre[cp] = preFirst
          _restoreGuesses!(p, guessesFirst); p.rel .= relFirst; p.evv .= evvFirst
        end
      end
    end
    clusters && (u0 = initialClusters!(uStart, u0, p, t0, preStart, used, guessStart))
    p.initPhase[1] = false
    e.hasFreeStarts && fs.freeParameterStarts!(p)
  end
  code.nSamples == 0 || fs.sampleSchedule!(p)
  if nRelations > 0 || nWhens > 0 || e.nDiscreteUnknowns > 0
    local dInit::Vector{Float64} = p.d[cp]
    #= the initialization's solution: pre() is the start values, no when fires on its condition =#
    startSolution!(u0, p, t0, false) ||
      error("array model: the relations and discrete values at the start do not settle")
    if e.usesInitial && !entered
      #= when initial(): its body runs in the initialization, then initial() is false again =#
      p.initPhase[1] = true
      startSolution!(u0, p, t0, true) || error("array model: the initial events do not settle")
      p.initPhase[1] = false
      startSolution!(u0, p, t0, false) || error("array model: the initial events do not settle")
    end
    #= the event iteration that follows the initialization: pre() takes the initialized values, and a when whose
       condition that turns true fires =#
    (clusters && !entered) && latchInitialized!(u0, p, t0, dInit)
    eventIteration!(u0, p, t0, true) || error("array model: the events at the start do not settle")
  end
  _checkBlocksSolved(p)
  _logDiscretes!(p, t0)
  _logRoots!(p, t0)
  e.hasInitialAsserts && fs.checkInitialAsserts(u0, p, t0)
  keepInvariants!(fs.invariants!, p)
  local cbs::Vector{Any} = Any[]
  #= RightRootFind: the event lands just past the root, where the relation has its new value. The relations were set
     literally above; from the solve on they have the hysteresis =#
  nRelations > 0 && push!(cbs, SciMLBase.VectorContinuousCallback(conditions!, affectCrossing!, nRelations;
                                                                    rootfind = SciMLBase.RightRootFind,
                                                                    interp_points = RELATION_CHECKS,
                                                                    initialize = _startHysteresis!),
                            SciMLBase.DiscreteCallback(relationsChanged, affect!; save_positions = (false, false)))
  code.nSamples == 0 || push!(cbs, SciMLBase.DiscreteCallback(_sampleDue, affectSample!; initialize = _sampleStart!))
  if e.hasAsserts
    if e.nAssertCrossings == 0
      push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_assertStep), _noAffect!; initialize = _assertStart!,
                                            save_positions = (false, false)))
    else
      push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_assertStep), _noAffect!; initialize = _assertCrossingsStart!,
                                            finalize = _assertEnd!, save_positions = (false, false)))
      #= the sign at the step ends only (no points within a step: an equations! each); the condition's type is the
         field's, `AssertCrossings{Function}` in a translate's module: one callback type for every model =#
      push!(cbs, SciMLBase.VectorContinuousCallback(NotAnEvent(AssertCrossings{fieldtype(F, :assertCrossings!)}(fs.assertCrossings!)), affectAssertCrossing!,
                                                    e.nAssertCrossings; rootfind = SciMLBase.RightRootFind,
                                                    interp_points = 0, save_positions = (false, false)))
    end
  end
  #= a solve of the problem starts from its state after the initialization (again, where it is solved again) =#
  p.state.atStart = _startState(p)
  #= after the others, its condition at each accepted step: the loops' roots of that time, for the reads after the run =#
  (isempty(p.loops) && isempty(p.blocks)) ||
    push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_stepRootsCondition), _noAffect!; save_positions = (false, false)))
  if code.nDelays > 0
    #= delay() (delays.jl): first the step's end as the solver took it (the left limits), then a delayed jump's event;
       last, after the other callbacks, the values after the events and, at the start, each history's first point =#
    pushfirst!(cbs, SciMLBase.DiscreteCallback(_delayDue, affectDelay!; save_positions = (false, false)))
    pushfirst!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_delayLeftCondition), _noAffect!; save_positions = (false, false)))
    push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_delayJumpsCondition), _noAffect!; initialize = _delayStartInit!,
                                          save_positions = (false, false)))
  end
  pushfirst!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_never), _noAffect!; initialize = _solveStartInit!,
                                             save_positions = (false, false)))
  #= the first step, after the other callbacks' initializations: finite (`_finiteFirstStep!`) =#
  push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_never), _noAffect!; initialize = _finiteFirstStepInit!,
                                        save_positions = (false, false)))
  #= the terminal event, after the last step (a solve's end: its stop time, a terminate()) =#
  e.usesTerminal && push!(cbs, SciMLBase.DiscreteCallback(NotAnEvent(_never), _noAffect!; finalize = _terminalFinalize!,
                                                          save_positions = (false, false)))
  return (p, u0, cbs)
end

"""
    KeptStart(model, t0, p, u0, callbacks)

The start of the array model `model` (its module) at `t0`, without overrides, as `entryProblemParts` gave it: made by the
check that the model starts (`keepStart!`, at the translate) for the first simulation from `t0` (`takeStart!`).
"""
struct KeptStart
  model::Module
  t0::Float64
  p::ArrayModelParameters
  u0::AbstractVector
  callbacks::Vector{Any}
end

"""
The start kept for the next simulation: the last translate's (one at a time); `nothing` once taken. Read and set under
`KEPT_START_LOCK`: two simulations at once would else take the same one, and run in the same buffers.
"""
const KEPT_START = Base.RefValue{Union{Nothing, KeptStart}}(nothing)
const KEPT_START_LOCK = ReentrantLock()

"The kept start dropped: any, or that of the array model named `model` only."
function dropStart!(model::Union{Nothing, Symbol} = nothing)::Nothing
  @lock KEPT_START_LOCK begin
    local kept::Union{Nothing, KeptStart} = KEPT_START[]
    (kept !== nothing && (model === nothing || nameof(kept.model) === model)) && (KEPT_START[] = nothing)
  end
  return nothing
end

"""
    keepStart!(e, t0) -> Nothing

The start of the model of `e` at `t0`, without overrides, kept for its first simulation: the initialization depends on
the start time and the parameters only, and the simulation solved it again (MSL BranchingDynamicPipes: 10 s each time).
"""
function keepStart!(e::ArrayEntry, t0::Float64)::Nothing
  dropStart!()
  local (p::ArrayModelParameters, u0::AbstractVector, cbs::Vector{Any}) =
    entryProblemParts(e, (t0, t0), Dict{String, Any}(), nothing)
  @lock KEPT_START_LOCK KEPT_START[] = KeptStart(e.parameters.model, t0, p, u0, cbs)
  return nothing
end

"""
    takeStart!(e, tspan, parameters, starts) -> Union{Nothing, KeptStart}

The kept start (`keepStart!`) where it is that of this problem: the same module, the same start time, no overrides and
no values of a mode before; its stop time set. Given once: a run changes it. `nothing` otherwise.
"""
function takeStart!(e::ArrayEntry, tspan::Tuple{Real, Real}, parameters::AbstractDict,
                    starts::Union{Nothing, AbstractDict{String, Float64}})::Union{Nothing, KeptStart}
  (isempty(parameters) && starts === nothing) || return nothing
  @lock KEPT_START_LOCK begin
    local kept::Union{Nothing, KeptStart} = KEPT_START[]
    (kept !== nothing && kept.model === e.parameters.model && kept.t0 === Float64(tspan[1])) || return nothing
    KEPT_START[] = nothing
    kept.p.tend[1] = Float64(tspan[2])
    return kept
  end
end

"""
    entryProblem(e, tspan, parameters, starts; forwardJacobian = false) -> (ODEProblem, callbacks)

The problem of the model of `e` over `tspan` and its event callbacks, as getMTKProblem returns them: one type for every
model (a translate's `Model` function): the right-hand side, its time derivative and the Jacobian's differences
wrapped, the callbacks erased. The Jacobian by forward differences with `forwardJacobian` (`ColoredJacobian`).
"""
function entryProblem(e::ArrayEntry{C, F}, tspan::Tuple{Real, Real}, parameters::AbstractDict,
                      starts::Union{Nothing, AbstractDict{String, Float64}}; forwardJacobian::Bool = false
                      )::Tuple{SciMLBase.ODEProblem, Any} where {C <: ArrayModelCode, F <: ArrayEntryFunctions}
  local kept::Union{Nothing, KeptStart} = takeStart!(e, tspan, parameters, starts)
  local (p::ArrayModelParameters{C}, u0::AbstractVector, cbs::Vector{Any}) =
    kept === nothing ? entryProblemParts(e, tspan, parameters, starts) : (kept.p, kept.u0, kept.callbacks)
  local fs::F = e.functions
  local t0::Float64 = Float64(tspan[1])
  local wrap::typeof(DiffEqBase.wrapfun_jac_iip) = DiffEqBase.wrapfun_jac_iip
  #= the Jacobian in a sparsity pattern by the array code's own differences, a step per state (ColoredJacobian) =#
  local jacPattern::JacobianPattern = fs.jacobianPattern()
  #= a domain error or an assert in the right-hand side rejects the step (the solver retries smaller), as in the
     scalar path (MSL DifferenceAmplifier's x^y of a negative x at a trial point); its type erased =#
  local rhs::StepRejectingRHS{Function} = StepRejectingRHS{Function}(fs.rhs!)
  local jac = jacPattern === nothing ? nothing : wrap(ColoredJacobian(rhs, jacPattern, e.constantJacobian, forwardJacobian),
                                                              (jacPattern, u0, p, t0))
  #= with a Jacobian given and no ForwardDiff, DiffEqBase leaves the right-hand side as it is (`promote_f`: its wrap
     path needs `f.jac === nothing`): the model's own function type in the problem compiled the solver again for each
     model (3 s each; the package tests 27 min for 15). Wrapped here then, as DiffEqBase wraps it; the time derivative
     too, one type for every model (`SharedTgrad{Function}`) =#
  local wrapped = jac === nothing ? rhs : wrap(rhs, (u0, u0, p, t0))
  local f::SciMLBase.ODEFunction =
    SciMLBase.ODEFunction(wrapped; jac_prototype = jacPattern, jac = jac,
                          tgrad = wrap(SharedTgrad{Function}(fs.rhs!), (u0, u0, p, t0)),
                          sys = ArraySystem(e.parameters.model))
  #= one callback type for every model (`_erasedCallbacks`): the solver's callback functions compiled once =#
  local cb = isempty(cbs) ? nothing : _OMBACKEND.CodeGeneration._erasedCallbacks(cbs)
  #= a terminate() or a structural change at the initialization: the problem ends at its start =#
  _endsAtStart(e.code, p) && return (SciMLBase.ODEProblem(f, u0, (tspan[1], tspan[1]), p), cb)
  return (SciMLBase.ODEProblem(f, u0, tspan, p), cb)
end

"""
    entrySpecializedProblem(e, tspan, parameters) -> (ODEProblem, callbacks)

The problem of the model of `e` and its event callbacks with each function's own type, an executable's (`e` a
`specialized` entry: juliac's trimming resolves every call at compile time): the right-hand side not wrapped
(`FullSpecialize`), the Jacobian's differences and the time derivative over it, the callbacks as they are; no symbolic
system.
"""
function entrySpecializedProblem(e::ArrayEntry{C, F}, tspan::Tuple{Real, Real}, parameters::AbstractDict
                                 )::Tuple{SciMLBase.ODEProblem, Any} where {C <: ArrayModelCode, F <: ArrayEntryFunctions}
  local (p::ArrayModelParameters{C}, u0::AbstractVector, cbs::Vector{Any}) = entryProblemParts(e, tspan, parameters, nothing)
  local fs::F = e.functions
  local jacPattern::JacobianPattern = fs.jacobianPattern()
  local rhs = StepRejectingRHS(fs.rhs!)
  local f = SciMLBase.ODEFunction{true, SciMLBase.FullSpecialize}(
    rhs; jac_prototype = jacPattern, jac = jacPattern === nothing ? nothing : ColoredJacobian(rhs, jacPattern, e.constantJacobian),
    tgrad = SharedTgrad{typeof(fs.rhs!)}(fs.rhs!))
  local cb = isempty(cbs) ? nothing : SciMLBase.CallbackSet(cbs...)
  #= a terminate() or a structural change at the initialization: the problem ends at its start =#
  _endsAtStart(e.code, p) && return (SciMLBase.ODEProblem(f, u0, (tspan[1], tspan[1]), p), cb)
  return (SciMLBase.ODEProblem(f, u0, tspan, p), cb)
end

"""
The column groups from which a Jacobian that changes from step to step makes FBDF the default solver
(`jacobianCostSolver`).
"""
const BDF_JACOBIAN_GROUPS = 64

"""
    jacobianCostSolver(solver, e) -> solver

The default solver (`OMBackend.defaultSolver()`, Rodas5P) replaced by QNDF (`manyGroupsSolver`) for a
model of `e` whose Jacobian's differences take at least `BDF_JACOBIAN_GROUPS` column groups and change from step to
step (not `constantJacobian`). Rodas5P computes the Jacobian at every step, two right-hand sides per group
(`ColoredJacobian`); a BDF method keeps it over many steps. Any other solver is kept, and so is the default where the
switch OMBACKEND_BDF_JACOBIAN_GROUPS is off.

MSL 4.1.0 Spice3BenchmarkFourBitBinaryAdder: 88 groups (the transistors' junction voltages coupled through the
gates' loops), 176 right-hand sides for each Jacobian and 19425 Jacobians; 634.5 s with Rodas5P, 93.5 s with FBDF
(1283 Jacobians), the states within 1.1e-4 V. Few groups are no reason: of the 51 MSL models with a simulation over
3 s on the array route, 13 have 12 to 26 groups, and on 7 of them FBDF stopped (Unstable, MaxIters) and on 5 it
took longer (CauerLowPassSC, 12 groups and a constant Jacobian: 3.3 s with Rodas5P, 6.7 s with FBDF).

QNDF, not FBDF (2026-12-17, the adder at reltol 1e-6 against its solution at reltol 1e-8 at 2001 times): FBDF 54916
steps, 1290 Jacobians, 27205 factorizations, 2632 Newton failures, 25.0 s, the states 0.058 V off on average and more
than 1e-3 V off at 10 to 15 % of the times (volts in the gates' edges); QNDF 33608 steps, 663 Jacobians, 6918
factorizations, no Newton failure, 18.7 s, 9.7e-6 V off on average and nowhere 1e-3 V. Of 54 MSL models compared
only the adder has 64 groups.
"""
function jacobianCostSolver(solver, e::ArrayEntry)
  (solver == _OMBACKEND.defaultSolver() && !e.constantJacobian &&
   _OMBACKEND.envSwitch("OMBACKEND_BDF_JACOBIAN_GROUPS")) || return solver
  local pattern::JacobianPattern = e.functions.jacobianPattern()
  pattern === nothing && return solver
  local groups::Int = length(columnGroups(pattern))
  groups < BDF_JACOBIAN_GROUPS && return solver
  @info "[ARRAY: solver] a Jacobian of $(groups) column groups: QNDF instead of the default Rodas5P"
  return manyGroupsSolver()
end

"QNDF with finite-difference Jacobians: the default solver of a model whose Jacobian takes many column groups (`jacobianCostSolver`)."
manyGroupsSolver() = _OMBACKEND.OrdinaryDiffEqBDF.QNDF(autodiff = ADTypes.AutoFiniteDiff())

"""
    newtonJacobian(solver) -> Bool

Whether `solver` uses the Jacobian in its Newton iteration only (the BDF methods FBDF, QNDF, DFBDF), where forward
differences do as well as central ones (`ColoredJacobian`). A Rosenbrock method (Rodas5P) builds its stages and its
error estimate on the Jacobian: MSL IMC_DOL took 9145 steps with forward differences, 6537 with central ones.
"""
newtonJacobian(solver)::Bool =
  solver isa Union{_OMBACKEND.OrdinaryDiffEqBDF.FBDF, _OMBACKEND.OrdinaryDiffEqBDF.QNDF, _OMBACKEND.OrdinaryDiffEqBDF.DFBDF}

"""
    nominalTolerances(nominals, reltol) -> Vector{Float64}

The absolute tolerances of the states of `nominals` where the caller gives none: the relative tolerance times the
nominal value, as omc's DASSL; at most 1e-6 (omc's default tolerance) times it, also for a coarser `reltol` or none.

They were 1e-10 for each state (2026-11-14: IMC_DOL's voltages before its switch closes 3.1 V off, the trace substance
of RoomCO2WithControls 1 to 5 %; now 4 mV and 0.14 % with these). MSL 4.1.0, 510 models at their tolerances: the time
of the simulations 176.6 -> 122.9 s, as many models off omc as before (169, 168); AmplifierWithOpAmpDetailed stopped at a
million steps, now 912. A small state without a nominal value is not resolved below
1e-6: as in omc, it needs one, or the caller's `abstol`.
"""
nominalTolerances(nominals::Vector{Float64}, reltol::Union{Nothing, Real, AbstractVector{<:Real}})::Vector{Float64} =
  min(1.0e-6, reltol === nothing ? 1.0e-6 : Float64(minimum(reltol))) .* nominals

"The simulation of the model of `e` (`entrySimulate`), its keywords as a user gives them (`simulate` of a translate's module)."
simulateEntry(e::ArrayEntry, tspan::Tuple{Real, Real}, solver; parameters::AbstractDict = Dict{String, Any}(),
              starts::Union{Nothing, AbstractDict{String, Float64}} = nothing, abstol = nothing, kwargs...) =
  entrySimulate(e, tspan, solver, parameters, starts, abstol; kwargs...)

"""
    entrySimulate(e, tspan, solver, parameters, starts, abstol; kwargs...) -> solution

The simulation of the model of `e` over `tspan` with `solver` (a translate's `simulate`; the default solver as
`jacobianCostSolver` chooses). `abstol`: the caller's, or `nothing`: each state's by its nominal value
(`nominalTolerances`).
"""
function entrySimulate(e::ArrayEntry, tspan::Tuple{Real, Real}, solver, parameters::AbstractDict,
                       starts::Union{Nothing, AbstractDict{String, Float64}}, abstol; kwargs...)
  solver = jacobianCostSolver(solver, e)
  #= one per state also for the caller's scalar: the tolerance's type is one of the solver's, which the package image
     holds compiled for the vector =#
  local tolerances::Vector{Float64} =
    abstol === nothing ? nominalTolerances(e.parameters.stateNominals, get(kwargs, :reltol, nothing)) :
    abstol isa Real ? fill(Float64(abstol), length(e.parameters.stateNominals)) : collect(Float64, abstol)
  local (ode, callbacks) = entryProblem(e, tspan, parameters, starts;
                                        forwardJacobian = newtonJacobian(solver))
  local prob = _problemFor(ode, solver)
  local initKw = (; _initializeKwargs(prob, kwargs, tolerances)...,
                  _stepKwargs(kwargs, tspan, e.parameters.nRelations, e.minDelayTime, e.continuousDelays)...,
                  solverVerbosity(kwargs)...)
  _resetRHSError!()
  local stopped::Bool = _endsAtStart(e.code, prob.p)
  local sol = stopped ?
    solveStoppedAtStart(prob, solver, prob.p.state.terminated; callback = callbacks, abstol = tolerances, initKw..., kwargs...) :
    DiffEqBase.solve(prob, solver; callback = callbacks, abstol = tolerances, initKw..., kwargs...)
  #= an error that every smaller step met ends the run =#
  _OMBACKEND.CodeGeneration._rethrowRHSError(sol)
  return sol
end
