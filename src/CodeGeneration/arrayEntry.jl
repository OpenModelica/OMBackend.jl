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
    ArrayEntry

What the entry functions common to every array model (`entryProblemParts`, `entryProblem`, `entrySimulate`) read of a
model, its module's `ENTRY`: the module, its code (`CODE`), its start values, what the model has and uses, and the
functions of its own that they call (as `Function`: one type for every model, called dynamically, once per simulation).
A function the model does not have is `_noEntryFunction`, never called.
"""
struct ArrayEntry
  model::Module
  code::ErasedArrayModelCode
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
  modelParameters::Function
  parameterStarts!::Function
  parameterAlgorithms!::Function
  initialAlgorithmsPass!::Function
  freeParameterStarts!::Function
  sampleSchedule!::Function
  checkInitialAsserts::Function
  invariants!::Function
  assertCrossings!::Function
  rhs!::Function
  tgrad!::Function
  jacobianPattern::Function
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
  local p::ErasedParameters = e.modelParameters(tspan; parameters = parameters, code = code)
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
                          tgrad = wrap(_OMBACKEND.CodeGeneration._ErasedCall{Nothing}(e.tgrad!), (u0, u0, p, t0)),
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
