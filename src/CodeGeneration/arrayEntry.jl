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

#= Author: John Tinnerholm

   The functions an array model runs once per simulation (ArrayPreserveDE), common to every model: the problem's parts
   (the parameters, the initialization, the event callbacks), the problem and `simulate`. A model's module passes what
   is its own as data (`ArrayEntry`, its `ENTRY`): they are compiled once, into the package image, not again in each
   model's module (a quarter of a second per model, the constructors of the problem and its callbacks inferred again).
   The module keeps its generated `problemParts` for an executable (`specializedProblem`: every call resolved at
   compile time), and its `Model` function and `simulate` as generated with OMBACKEND_SHARED_ENTRY off. =#

"""
    SharedTgrad(rhs!)

The time gradient of an array model's right-hand side `rhs!` by a central difference, the generated `tgrad!` of the
model's module (ArrayPreserveDE.jl, its comment there; kept for `specializedProblem`) as one method for every model.
"""
struct SharedTgrad{F <: Function} <: Function
  rhs!::F
  SharedTgrad{F}(@nospecialize(rhs!)) where {F <: Function} = new{F}(rhs!)
end

function (g::SharedTgrad)(dT::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real)::Nothing
  local tend::Float64 = abs(p.tend[1])
  local h::Float64 = cbrt(eps(Float64)) * max(min(abs(Float64(t)), 1.0e-3 * tend), 1.0e-9 * tend, floatmin(Float64))
  local (tAfter::Float64, tBefore::Float64) = (Float64(t) + h, Float64(t) - h)
  local after::Vector{eltype(dT)} = eltype(dT) === Float64 ? p.tgradAfter : similar(dT)
  local before::Vector{eltype(dT)} = eltype(dT) === Float64 ? p.tgradBefore : similar(dT)
  try
    g.rhs!(after, u, p, tAfter)
    g.rhs!(before, u, p, tBefore)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    LAST_RHS_ERROR[] = err
    fill!(dT, NaN)
    return nothing
  end
  dT .= (after .- before) ./ (tAfter - tBefore)
  return nothing
end

"""
    SharedReplayObjects(startObjects!, equations!, objectCall!, nAlg, positions)

The external objects as the run left them at a time, the generated `replayObjects!` of the model's module as one
method for every model (`ArrayModelCode.replayObjects!`): the model's own functions as its fields (`Function` in a
translate's module; their own types in an executable's, `specialized`).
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
  local log = p.state.objectLog
  local m::Int = searchsortedlast(log, (Float64(tau), typemax(Int), typemax(Int)))
  local from::Int = m >= p.state.objectAt ? p.state.objectAt + 1 : 1
  local a = zeros(r.nAlg); local du = similar(u)
  for i in from:m
    local (ti, id, which) = log[i]
    r.equations!(du, a, u, p, ti, NO_CROSSINGS, false)
    r.objectCall!(du, a, u, p, ti, NO_CROSSINGS, false, false, id, which)
  end
  p.state.objectAt = m
  return nothing
end

"""
    SharedInitialAlgorithms(pass!)

The initial algorithms once at the start, the generated `initialAlgorithms!` of the model's module as one method for
every model (`ArrayModelCode.initialAlgorithms!`): two passes of the model's `initialAlgorithmsPass!`, the second from
the same pre() of the lifted clusters' variables as the first.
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
    ArrayParameterData

What the parameter argument of a model's problem is made of (`entryParameters`), the model module's constants: its
parameter values in their layout, its String parameters, the sizes of its discrete state and buffers, its start values
and the patterns and first guesses of its algebraic loops.
"""
struct ArrayParameterData
  model::Module
  flat::Vector{Float64}
  stringValues::Vector{String}
  stringParameters::Dict{String, Int}
  #= the String parameters a binding or the structure reads: no override =#
  fixedStrings::Set{Int}
  #= a parameter computed at each start: the values through `overriddenParameters` =#
  startComputed::Bool
  overriddenParameters::Function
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
  #= one method for every model: not specialized on the model's function =#
  ArrayParameterData(@nospecialize(fields...)) = new(fields...)
end

"""
    entryParameters(d, tspan, parameters, code) -> ErasedParameters

The parameters and discrete state of a simulation over `tspan` (before the initialization) of the model of `d`, with
the overrides `parameters` (name => value): what the generated `modelParameters` of the model's module gives (kept
there for `specializedProblem`; a change of one is a change of both).
"""
function entryParameters(d::ArrayParameterData, tspan::Tuple{Real, Real}, parameters::AbstractDict,
                         code::ErasedArrayModelCode)::ErasedParameters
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
  #= the translated values unless overridden or computed at the start =#
  local values::Vector{Float64} = isempty(numeric) && !d.startComputed ? copy(d.flat) :
                                  d.overriddenParameters(numeric, Float64(tspan[1]))::Vector{Float64}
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
                              LoopWork{Float64}[LoopWork{Float64}(size(G, 1)) for G in d.loopGuesses],
                              InitialPass(false, zeros(d.nInitLoops), zeros(d.nInitLoops)),
                              ArrayRuntimeState(d.nSamples, strings, d.nDelays, d.nWhens), d.model, code)
end

"""
    ArrayEntry

What the entry functions common to every array model (`entryProblemParts`, `entryProblem`, `entrySimulate`) read of a
model, its module's `ENTRY`: the module, its code (`CODE`), what its parameters are made of, its start values, what the model has and uses, and the
functions of its own that they call (as `Function`: one type for every model, called dynamically, once per simulation).
A function the model does not have is `_noEntryFunction`, never called.
"""
struct ArrayEntry
  model::Module
  code::ErasedArrayModelCode
  parameters::ArrayParameterData
  u0::Vector{Float64}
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
  nRelations::Int
  nWhens::Int
  nDiscreteUnknowns::Int
  #= the asserts' relations on continuous values (assertCrossings!) =#
  nAssertCrossings::Int
  minDelayTime::Float64
  continuousDelays::Bool
  parameterStarts!::Function
  parameterAlgorithms!::Function
  initialAlgorithmsPass!::Function
  freeParameterStarts!::Function
  sampleSchedule!::Function
  checkInitialAsserts::Function
  invariants!::Function
  assertCrossings!::Function
  rhs!::Function
  jacobianPattern::Function
  #= one method for every model: not specialized on the model's functions =#
  ArrayEntry(@nospecialize(fields...)) = new(fields...)
end

"In the place of a function a model does not have (`ArrayEntry`)."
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
  integrator.p.state.pending = (NaN, Float64[])
  return _assertStart!(c, u, t, integrator)
end

_assertEnd!(::DiffEqBase.SciMLBase.DECallback, ::AbstractVector, ::Real, integrator::DiffEqBase.DEIntegrator)::Nothing =
  (_assertPendingAtEnd!(integrator); nothing)

"Callback functions of the run's bookkeeping (`entryProblemParts`): named, one type each for every model."
_never(::AbstractVector, ::Real, integrator)::Bool = false
_noAffect!(integrator)::Nothing = nothing
_stepRootsCondition(::AbstractVector, ::Real, integrator)::Bool = (logStepRoots!(integrator); false)
_delayDue(::AbstractVector, t::Real, integrator)::Bool = delayJumpsDue!(integrator.p.state.delays, Float64(t))
_delayLeftCondition(::AbstractVector, ::Real, integrator)::Bool = _delayLeft!(integrator)
_delayJumpsCondition(::AbstractVector, ::Real, integrator)::Bool = _delayJumps!(integrator)
_delayStartInit!(c, u, t, integrator)::Nothing = (_delayStart!(integrator); nothing)
_solveStartInit!(c, u, t, integrator)::Nothing = (_solveStart!(integrator); nothing)
_finiteFirstStepInit!(c, u, t, integrator)::Nothing = (_finiteFirstStep!(integrator); nothing)
_terminalFinalize!(c, u, t, integrator)::Nothing = (_terminalEvent!(integrator); nothing)

"""
    entryProblemParts(e, tspan, parameters, starts) -> (p, u0, cbs)

The parameters `p` with the model's code, the start values `u0` after the initialization and the event callbacks `cbs`
of a simulation of the model of `e` over `tspan`: what the generated `problemParts` of the model's module gives
(ArrayPreserveDE.jl, kept there for `specializedProblem`; a change of one is a change of both). `starts`: the values a
mode entered at a structural change starts from (`simulateModes`), in the place of its initialization; `nothing` at
the simulation's start.
"""
function entryProblemParts(e::ArrayEntry, tspan::Tuple{Real, Real}, parameters::AbstractDict,
                           starts::Union{Nothing, AbstractDict{String, Float64}})
  local code::ErasedArrayModelCode = e.code
  local t0::Real = tspan[1]
  local p::ErasedParameters = entryParameters(e.parameters, tspan, parameters, code)
  local u0::AbstractVector = copy(e.u0)
  local cp::Vector{Int} = code.clusterPre
  local clusters::Bool = !isempty(cp)
  #= the starts from the parameters: with overrides, and at each start where one reads a parameter computed there =#
  if e.startsAtEachStart || !isempty(parameters)
    e.parameterStarts!(u0, p)
    p.upre .= u0; p.ureinit .= u0
  end
  e.hasParameterAlgorithms && e.parameterAlgorithms!(u0, p, t0)
  #= a mode entered at a structural change starts from the values at the change: the initial equations and
     algorithms hold at the simulation's start (MLS 8.6), initial() is false =#
  local entered::Bool = starts !== nothing
  if entered
    _enterMode!(u0, p, starts)
  else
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
        u0 = try
          initialize(u0, p, t0)
        catch err
          err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
          local dpre0::Vector{Float64} = p.dpre[cp]
          try
            e.initialAlgorithmsPass!(u0, p, t0, true)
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
      local (dAlg0, vAlg0, uAlg0) = (copy(p.d), copy(p.values), copy(u0))
      code.initialAlgorithms!(u0, p, t0)
      #= The initial algorithms changed a value the solve read: solve again with their values and run them again. If
         that fails, keep the first solution. =#
      if length(code.initRows) > 0 && !(isequal(p.d, dAlg0) && isequal(p.values, vAlg0) && isequal(u0, uAlg0))
        local (uFirst, dFirst, vFirst, preFirst) = (copy(u0), copy(p.d), copy(p.values), p.dpre[cp])
        try
          p.dpre[cp] = dpreAlg0
          u0 = initialize(u0, p, t0)
          isempty(code.initRedundant) || checkRedundantInitial(u0, p, t0)
          p.dpre[cp] = dpreAlg0
          code.initialAlgorithms!(u0, p, t0)
        catch err
          (err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || err isa _OMBACKEND.UnsupportedLowering) || rethrow()
          u0 = uFirst; p.d .= dFirst; p.values .= vFirst; p.dpre[cp] = preFirst
        end
      end
    end
    clusters && (u0 = initialClusters!(uStart, u0, p, t0, preStart, used, guessStart))
    p.initPhase[1] = false
    e.hasFreeStarts && e.freeParameterStarts!(p)
  end
  code.nSamples == 0 || e.sampleSchedule!(p)
  if e.nRelations > 0 || e.nWhens > 0 || e.nDiscreteUnknowns > 0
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
  e.hasInitialAsserts && e.checkInitialAsserts(u0, p, t0)
  e.invariants!(p.abuf, p)
  local notEvent = _OMBACKEND.CodeGeneration.NotAnEvent
  local cbs::Vector{Any} = Any[]
  #= RightRootFind: the event lands just past the root, where the relation has its new value. The relations were set
     literally above; from the solve on they have the hysteresis =#
  e.nRelations > 0 && push!(cbs, SciMLBase.VectorContinuousCallback(conditions!, affectCrossing!, e.nRelations;
                                                                    rootfind = SciMLBase.RightRootFind,
                                                                    interp_points = RELATION_CHECKS,
                                                                    initialize = _startHysteresis!),
                            SciMLBase.DiscreteCallback(relationsChanged, affect!; save_positions = (false, false)))
  code.nSamples == 0 || push!(cbs, SciMLBase.DiscreteCallback(_sampleDue, affectSample!; initialize = _sampleStart!))
  if e.hasAsserts
    if e.nAssertCrossings == 0
      push!(cbs, SciMLBase.DiscreteCallback(notEvent(_assertStep), _noAffect!; initialize = _assertStart!,
                                            save_positions = (false, false)))
    else
      push!(cbs, SciMLBase.DiscreteCallback(notEvent(_assertStep), _noAffect!; initialize = _assertCrossingsStart!,
                                            finalize = _assertEnd!, save_positions = (false, false)))
      #= the sign at the step ends only (no points within a step: an equations! each) =#
      push!(cbs, SciMLBase.VectorContinuousCallback(notEvent{Function}(e.assertCrossings!), affectAssertCrossing!,
                                                    e.nAssertCrossings; rootfind = SciMLBase.RightRootFind,
                                                    interp_points = 0, save_positions = (false, false)))
    end
  end
  #= a solve of the problem starts from its state after the initialization (again, where it is solved again) =#
  p.state.atStart = _startState(p)
  #= after the others, its condition at each accepted step: the loops' roots of that time, for the reads after the run =#
  (isempty(p.loops) && isempty(p.blocks)) ||
    push!(cbs, SciMLBase.DiscreteCallback(notEvent(_stepRootsCondition), _noAffect!; save_positions = (false, false)))
  if code.nDelays > 0
    #= delay() (delays.jl): first the step's end as the solver took it (the left limits), then a delayed jump's event;
       last, after the other callbacks, the values after the events and, at the start, each history's first point =#
    pushfirst!(cbs, SciMLBase.DiscreteCallback(_delayDue, affectDelay!; save_positions = (false, false)))
    pushfirst!(cbs, SciMLBase.DiscreteCallback(notEvent(_delayLeftCondition), _noAffect!; save_positions = (false, false)))
    push!(cbs, SciMLBase.DiscreteCallback(notEvent(_delayJumpsCondition), _noAffect!; initialize = _delayStartInit!,
                                          save_positions = (false, false)))
  end
  pushfirst!(cbs, SciMLBase.DiscreteCallback(notEvent(_never), _noAffect!; initialize = _solveStartInit!,
                                             save_positions = (false, false)))
  #= the first step, after the other callbacks' initializations: finite (`_finiteFirstStep!`) =#
  push!(cbs, SciMLBase.DiscreteCallback(notEvent(_never), _noAffect!; initialize = _finiteFirstStepInit!,
                                        save_positions = (false, false)))
  #= the terminal event, after the last step (a solve's end: its stop time, a terminate()) =#
  e.usesTerminal && push!(cbs, SciMLBase.DiscreteCallback(notEvent(_never), _noAffect!; finalize = _terminalFinalize!,
                                                          save_positions = (false, false)))
  return (p, u0, cbs)
end

"""
    entryProblem(e, tspan, parameters, starts) -> (ODEProblem, callbacks)

The problem of the model of `e` over `tspan` and its event callbacks, as getMTKProblem returns them: one type for every
model (the generated `Model` function's body: the right-hand side, tgrad! and the Jacobian's differences wrapped, the
callbacks erased).
"""
function entryProblem(e::ArrayEntry, tspan::Tuple{Real, Real}, parameters::AbstractDict,
                      starts::Union{Nothing, AbstractDict{String, Float64}})
  local (p::ErasedParameters, u0::AbstractVector, cbs::Vector{Any}) = entryProblemParts(e, tspan, parameters, starts)
  local t0::Float64 = Float64(tspan[1])
  local wrap = DiffEqBase.wrapfun_jac_iip
  local jacPattern = e.jacobianPattern()
  local rhs::StepRejectingRHS{Function} = StepRejectingRHS{Function}(e.rhs!)
  local jac = jacPattern === nothing ? nothing : wrap(ColoredJacobian(rhs, jacPattern), (jacPattern, u0, p, t0))
  local wrapped = jac === nothing ? rhs : wrap(rhs, (u0, u0, p, t0))
  local f::SciMLBase.ODEFunction =
    SciMLBase.ODEFunction(wrapped; jac_prototype = jacPattern, jac = jac,
                          tgrad = wrap(SharedTgrad{Function}(e.rhs!), (u0, u0, p, t0)),
                          sys = ArraySystem(e.model))
  local cb = isempty(cbs) ? nothing : _OMBACKEND.CodeGeneration._erasedCallbacks(cbs)
  #= a terminate() or a structural change at the initialization: the problem ends at its start =#
  ((e.code.hasTerminate || e.code.hasStructural) &&
   !(p.state.terminated === nothing && first(p.state.structural) == 0)) &&
    return (SciMLBase.ODEProblem(f, u0, (tspan[1], tspan[1]), p), cb)
  return (SciMLBase.ODEProblem(f, u0, tspan, p), cb)
end

"""
    entrySimulate(e, tspan, solver, parameters, starts, abstol; kwargs...) -> solution

The simulation of the model of `e` over `tspan` with `solver` (the generated `simulate`'s body).
"""
function entrySimulate(e::ArrayEntry, tspan::Tuple{Real, Real}, solver, parameters::AbstractDict,
                       starts::Union{Nothing, AbstractDict{String, Float64}}, abstol; kwargs...)
  local (ode, callbacks) = entryProblem(e, tspan, parameters, starts)
  local prob = _problemFor(ode, solver)
  local initKw = (; _initializeKwargs(prob, kwargs, abstol)...,
                  _stepKwargs(kwargs, tspan, e.nRelations, e.minDelayTime, e.continuousDelays)...,
                  solverVerbosity(kwargs)...)
  _resetRHSError!()
  local stopped::Bool = (e.code.hasTerminate || e.code.hasStructural) &&
    !(prob.p.state.terminated === nothing && first(prob.p.state.structural) == 0)
  local sol = stopped ?
    solveStoppedAtStart(prob, solver, prob.p.state.terminated; callback = callbacks, abstol = abstol, initKw..., kwargs...) :
    DiffEqBase.solve(prob, solver; callback = callbacks, abstol = abstol, initKw..., kwargs...)
  #= an error that every smaller step met ends the run =#
  _OMBACKEND.CodeGeneration._rethrowRHSError(sol)
  return sol
end
