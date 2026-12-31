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
arrayPreserveDE: array-preserving DifferentialEquations.jl code generation (2026-10-05; named so 2026-11-19).

For the simulation code of a model with its arrays kept (the frontend's `scalarize = false`, OMJLIR, then
SimCode.lowerArraySystem; its variables and equations the classes of its domain level, SimCode.Domains, whose causal
level matches and schedules them), builds a
DifferentialEquations.jl module whose right-hand side keeps the model's array structure: the
generated code grows with the number of equation classes, not with the array sizes.

  1. Equation classes. Every equation becomes a template over iterator slots and an index
     domain: a for-loop gives its iterators, an array equation one slot per dimension
     (element-wise), and scalar equations that differ only in literal subscripts (the
     connection equations of a component array) are re-rolled into one class whose domain
     lists their subscripts.
  2. Element level. Every instance of every class is matched to one unknown (a state
     derivative or an algebraic element) and the instances are ordered by their
     dependencies (Kahn), taking all ready instances of one class and matched slot at a
     time, so the order comes out as a few loops. Before: operations on literals folded,
     alias variables read through one representative (`_eliminateAliases!`).
  3. Each (class, matched slot) is solved once, symbolically, for its unknown (an unknown
     that occurs once, under +, -, *, /). Algebraic loops: small ones by a Newton solve per
     element, large ones torn (`_tearBlock`) and solved where the equations reach them
     (`blockSolve!`); values from parameters only computed once per solve (`invariants!`),
     the relations' crossing functions from what they need only (`crossings!`). Calls
     inlined after index reduction where a function's body runs into one expression
     (`Passes.inlineAfterIndexReduction!`).
  4. Code: one loop per batch over its domain columns (an affine range, else a table passed
     as data), parameters and start values evaluated once (on the model's element view) and
     passed as data (all parameters tunable; bindings that read a changed parameter are computed
     again), the Jacobian's sparsity pattern from the element dependencies.
  5. Events, as OpenModelica (and OMBackend's MTK path, relationRefresh.jl): a relation on
     continuous variables keeps its value between events, its crossing function shifted by a
     hysteresis; the event-generating functions (integer, floor, ceil, div, mod, rem) the
     same; when-equations and when-statements (also in loops, vector conditions) assign
     discrete variables or reinit states; at an event, sweeps with pre() fixed until nothing
     changes, reinit() applied after each sweep; sample() ticks as preset times; asserts
     reported where their condition fails.
  6. Initialization: the initial equations and fixed starts over the free states and the
     fixed = false parameters (NonlinearSolve, relations fixed per solve until they settle),
     then the initial algorithms.

What the front half does not (yet) handle it reports with the reason, and the caller scalarizes
(SimCode/Domains/translate.jl's header lists it).
=#
module ArrayPreserveDE

import ModelingToolkit
import ..CodeGeneration: stripBeginBlocks, ModelicaAssertionError, solveStoppedAtStart, _autoDtReset!, _finiteFirstStep!,
  ode_to_dae, _instantLength, _exprOfArgs, _firstFreeGroup
import ..CodeGeneration: DelayState, DelayLimit, DELAY_LEFT, DELAY_RIGHT, delayedValue, emptyDelayHistories!,
  startDelayHistories!, recordDelayStepEnd!, recordDelayJumps!, delayJumpsDue!
import ...Passes
import ...Runtime: solverVerbosity
import ...SimCode
import ...SimCode.Domains: DomainSystem, InstanceTable, EqClass, EvFn, Gen, IR, Lit, LoopBlocks, NotSupported, Op, Pre,
  Ref, Rel, SAssert, SAssign, SBreak, SCall, SFor, SIf, SPreStart, SWhen, SWhile, Slot, Stmt, TimeIR, TornBlock, VarInfo,
  WhenClass,
  AlgClass, DelaySite, ObjectSlot,
  _affineIn, _evalStatic, _unknownVariables, _blockFamilies, _callOfParameters, _condElements, _initAlgAssigned, _parameterAlgorithms, _paramValue!,
  _parametersOnly, _relationSlots, _relationInstances,
  _isTimeRelation, _timeRelationSlots, _continuous, _assertRows, _conditionRows,
  domainSystem, ns, Schedule, causalSchedule!, ParameterBinding, parameterBindings, _bindingDeps, InitialSystem

const SII = ModelingToolkit.SymbolicIndexingInterface
import ..CodeGeneration: NonlinearSolve, ADTypes, DiffEqBase, SciMLBase, OrdinaryDiffEq, LinearSolve, SciMLLogging,
  LAST_RHS_ERROR, _resetRHSError!, DataStructures

"Where crossing functions are written (`CrossingOut`): nowhere, a view of the callback's output, or a vector."
const CrossingTarget = Union{Nothing, SubArray{Float64, 1, Vector{Float64}, Tuple{UnitRange{Int}}, true}, Vector{Float64}}

"""
    CrossingOut(z)

Where `equations!`, `whens!` and `crossings!` of an array model write their crossing functions: `z`, the event
callback's output (a view, or a vector), or nowhere (`nothing`, `NO_CROSSINGS`). One type for all three: a model's
functions compile once; with `nothing` or a view as their argument they compiled twice (MSL PID_Controller's
`equations!` 5,400 and 5,700 statements, 2026-11-18). `RHS!` and the block solves' iterations pass `NO_CROSSINGS` too:
with `nothing` there each block, loop and their parts compiled twice (MSL EngineV6).
"""
struct CrossingOut
  z::CrossingTarget
end

"No crossing functions written (`CrossingOut`)."
const NO_CROSSINGS = CrossingOut(nothing)

"Whether `z` writes no crossing functions (`NO_CROSSINGS`)."
_noCrossings(z::CrossingOut)::Bool = z.z === nothing

include("arrayBlockSolve.jl")
include("arrayInitialBlocks.jl")
include("arraySharedCalls.jl")
include("arrayStatementOrder.jl")
include("arraySubexpressions.jl")
include("arrayFixedParts.jl")
include("arrayAliasCopies.jl")
include("arraySpecializedCalls.jl")

"""
The array model's ODE `prob` (mass matrix I: its algebraic loops are solved in the right-hand side) as the problem
`solver` takes: for a DAE solver (DFBDF, Sundials' IDA) the residual form `du - f(u) = 0` (`ode_to_dae`, as the
scalarized path's), for an ODE solver the ODE. A DAE solver got the ODE: "Incompatible problem+solver pairing".
"""
_problemFor(prob::ModelingToolkit.SciMLBase.ODEProblem,
            ::ModelingToolkit.SciMLBase.AbstractDAEAlgorithm)::ModelingToolkit.SciMLBase.DAEProblem = ode_to_dae(prob)
_problemFor(prob::ModelingToolkit.SciMLBase.ODEProblem, ::Any)::ModelingToolkit.SciMLBase.ODEProblem = prob

"""
The initialization a solve of `prob` (`_problemFor`) takes unless the caller gives one (`kwargs`): for the residual
form Brown's, the derivatives solved again from the residual at the values the model's initialization or an event left
(as the scalarized path's `defaultInitializeKwargs`); the DAE solvers' default only checks them, and failed after a
reinit (residual 0.71). The ODE needs none.
"""
function _initializeKwargs(::ModelingToolkit.SciMLBase.DAEProblem, kwargs::Base.Pairs,
                           abstol::Union{Real, AbstractVector{<:Real}})::NamedTuple
  haskey(kwargs, :initializealg) && return (;)
  return (; initializealg = DiffEqBase.BrownFullBasicInit(Float64(abstol isa Real ? abstol : minimum(abstol))))
end
_initializeKwargs(::ModelingToolkit.SciMLBase.ODEProblem, ::Base.Pairs, ::Union{Real, AbstractVector{<:Real}})::NamedTuple =
  (;)

"The points of a step at which the relations' crossing functions are checked (their callback's `interp_points`), its ends included."
const RELATION_CHECKS = 10

"OpenModelica's output intervals of a simulation (numberOfIntervals): it checks the crossing functions at each."
const OUTPUT_INTERVALS = 500

"""
The largest step of a solve over `tspan` of a model with `nRelations` relations, unless the caller gives one (`kwargs`):
the crossing functions checked (RELATION_CHECKS per step) at least as often as OpenModelica checks them, at each of its
OUTPUT_INTERVALS output points (at least 56 steps a solve). The states of a clutch held stuck by a sine torque stay
constant, and the steps grew to 9 s: the stuck torque's excesses over the breakaway limit (0.31 s each,
FrictionEvents.Narrow) fell between the checks.

A model whose delay() reads a continuous argument (`continuousDelays`): its history is linear between the steps'
ends, so the steps at most an output interval, as on the scalarized path (`relationStepKwargs`), and not longer than
the shortest delay time `minDelay` (`MIN_DELAY_TIME`): within a step longer than the delay time the history has no
point (Buildings CDL MovingAverage, delta = 300 s: steps of 1555 s over a day, its average 35% off). A piecewise
constant argument needs neither where the delay time is of parameters: its jumps are recorded and due again a delay later
(delays.jl). With another delay time they come out at a time not known at the jump, where the solver has no stop (MSL
VariableDelay after a Pulse: the pulse lost), so the steps are limited there too.
"""
function _stepKwargs(kwargs::Base.Pairs, tspan::Tuple{Real, Real}, nRelations::Int, minDelay::Float64 = Inf,
                     continuousDelays::Bool = false)::NamedTuple
  local span::Float64 = abs(Float64(tspan[2]) - Float64(tspan[1]))
  (span == 0.0 || haskey(kwargs, :dtmax)) && return (;)
  local dtmax::Float64 = min(nRelations == 0 ? Inf : (RELATION_CHECKS - 1) * span / OUTPUT_INTERVALS,
                             continuousDelays ? min(span / OUTPUT_INTERVALS, minDelay) : Inf)
  return isfinite(dtmax) ? (; dtmax) : (;)
end

"""
    RootLog()

The algebraic loops' roots at the times of a run (`ArrayRuntimeState.rootLog`), flat: entry `k` at `times[k]`, its
values from `data[starts[k]]` on, each loop family's guesses (`ArrayModelParameters.loops`, by column) and then each
large block's (`BlockSolver.y`) as the last solve left them. An entry equal to the one before it is not logged
(`_logRoots!`): a read at its time takes that one, the same roots.
"""
struct RootLog
  times::Vector{Float64}
  starts::Vector{Int}
  data::Vector{Float64}
  events::Vector{Bool}   #= whether an entry is of after an event at its time =#
end
RootLog() = RootLog(Float64[], Int[], Float64[], Bool[])
Base.length(log::RootLog) = length(log.times)
Base.isempty(log::RootLog) = isempty(log.times)

"The first `n` entries of `log` kept (a solve restarted from its start, `_restoreStart!`)."
function _truncateRootLog!(log::RootLog, n::Int)::Nothing
  n >= length(log) && return nothing
  resize!(log.data, log.starts[n + 1] - 1)
  resize!(log.times, n)
  resize!(log.starts, n)
  resize!(log.events, n)
  return nothing
end

"""
A parameter rule of an array model (`PARAMETER_RULES`, in dependency order): the parameter, the parameters its
binding reads, its binding as a function of the values (`nothing`: no code). The rules' vector has this element type,
not `Any`: `parameterValues` destructures every rule, and over `Any` each closure's tuple type compiled its own
`indexed_iterate` (MSL FullRobot: 930 instances, 1.1 s per build).
"""
const ParameterRule = Tuple{Symbol, Vector{Symbol}, Union{Nothing, Function}}

"The start time among the parameter values `parameterValues` gives its rules (`Gen.startBindings`)."
const START_TIME_KEY = Symbol("#time")

"""
    _parameterRules(symbols, deps, functions) -> Vector{ParameterRule}

An array model's `PARAMETER_RULES` from the parameters, their reads and their bindings' functions (`nothing`: no
code). Built here, not as a typed literal in the model's module: `ParameterRule[...]` compiled a `getindex` over all
the functions' types (MSL FullRobot: 1.17 s); `Any[...]` does not specialize.
"""
function _parameterRules(symbols::Vector{Symbol}, deps::Vector{Vector{Symbol}}, functions::Vector{Any})::Vector{ParameterRule}
  local out::Vector{ParameterRule} = Vector{ParameterRule}(undef, length(symbols))
  for k in eachindex(symbols)
    out[k] = (symbols[k], deps[k], functions[k]::Union{Nothing, Function})
  end
  return out
end

"""
    ArrayStartState(discrete, wcond, wnew, ndlog, upre, ureinit, loops, blocks, nRootLog, nObjectLog, structural)

A problem's state after its initialization (`ArrayRuntimeState.atStart`): the discrete state (`_discreteState`), the
when-conditions, the length of the event log, the pre() and reinit buffers of the states, the loops' roots (the
families' and the large blocks' guesses) and the length of their log, the length of the external objects' call log,
the structural change the initialization reached (`_structuralChange!`; (0, 0.0): none; a `when initial()` of a
recompilation: the mode's run ends at its start).
"""
struct ArrayStartState
  discrete::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}}
  wcond::Vector{Bool}
  wnew::Vector{Bool}
  ndlog::Int
  upre::Vector{Float64}
  ureinit::Vector{Float64}
  loops::Vector{Matrix{Float64}}
  blocks::Vector{Vector{Float64}}
  nRootLog::Int
  nObjectLog::Int
  structural::Tuple{Int, Float64}
end

"""
    ArrayRuntimeState(nSamples)

What one problem of an array model holds besides its values (`ArrayModelParameters.state`), so that problems of one model
(an ensemble's) run apart: the sample() starts and intervals (`sampleSchedule!`), their last stop and the next one
(`_nextSampleStop`), the when bodies' calls of parameters in a pass of the event iteration (`whenMemo`), the
warnings reported,
the asserts' probe (`_violated!`), an assert crossing to decide (`pending`: its time and state), the message of a
terminate() reached, the discrete state at the start of the current step (`stepStart`, `_discreteState`: within a step
that ends at an event the asserts read it), the String parameters' values (`Gen.strings`, with their overrides), the
state just before the last event (`leftLimit`: its time and state, a reinit moved it after), the problem's state after
its initialization (`atStart`, `ArrayStartState`: a solve of the problem starts from it again), the loops' roots at
the start and at each accepted step (`rootLog`, `_logRoots!`: a loop with several roots, a quaternion's
`Q * Q = 1`, is read after the run on the root the run was on at that time, `_rootsAt`), the calls of the when-bodies
that read an external object (`objectLog`: time, call, instance, as the run made them) and how many of them the objects
are at (`objectAt`): an MSL table keeps the event interval of its last `getNextTimeEvent` call, and a read of the
solution at a time makes the calls again up to that time (`replayObjects!`).
"""
mutable struct ArrayRuntimeState
  sampleStart::Vector{Float64}
  sampleInterval::Vector{Float64}
  sampleStops::Vector{Float64}
  whenMemo::Dict{Tuple{Int, Int, Int}, Any}
  warned::Set{Any}
  probe::Bool
  violated::Bool
  pending::Tuple{Float64, Vector{Float64}}
  assertCrossed::Tuple{Vector{Float64}, Vector{Int8}}   #= per relation of the asserts its last crossing: the time, the sign after it (`AssertCrossings`) =#
  terminated::Union{Nothing, String}
  stepStart::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}}
  strings::Vector{String}
  leftLimit::Tuple{Float64, Vector{Float64}}
  atStart::Union{Nothing, ArrayStartState}
  rootLog::RootLog
  forced::Bool   #= the buffered relations hold a combination being tried (`_searchRelations!`) =#
  delays::DelayState   #= the histories of the delay() calls' arguments, one per instance (`delayedValue`, delays.jl) =#
  terminal::Bool   #= the terminal event, after the solve: terminal() is true (`_terminalEvent!`) =#
  objectLog::Vector{Tuple{Float64, Int, Int}}
  objectAt::Int
  #= OMJL's structural change reached (its number in the module's STRUCTURAL_CHANGES and its new value; 0: none,
     `_structuralChange!`): the run ends after its event =#
  structural::Tuple{Int, Float64}
  #= the problem starts a mode at a structural change (the model function's `starts`): its start time is the instant
     after the change's event, whose sample() ticks the mode before took (`_sampleStart!`) =#
  entered::Bool
  #= per when-condition element (p.wnew's numbering): whether its instance's body ran in the current settle of the
     event iteration (`_settle!`); whether a pass held back a when whose condition reads what such a body writes
     (`_whenDependencies`); and whether the pass is the one after a pass that changed nothing, where held whens run =#
  whenFired::Vector{Bool}
  deferred::Bool
  quiet::Bool
  #= `relationsChanged`'s copies of rel, wcond, evv and d, restored after its evaluation (reused at every step) =#
  afterStep::Tuple{Vector{Bool}, Vector{Bool}, Vector{Float64}, Vector{Float64}}
  #= the algebraic variables with the time-invariant ones' values, once the initialization is over and the parameters
     are final (`keepInvariants!`); empty before =#
  invariantValues::Vector{Float64}
  #= the rejected steps the loops' guesses are put back after (`_rootsAfterRejection!`): the solver's statistics
     (`nothing`: no loop, or another integrator), the rejections seen, the time of the run's present roots
     (`_logRoots!`), and the families' roots on another branch, from a rejected step or the event search (`_keepPastRoots!`; a
     block's: `BlockSolver.past`) =#
  stats::Union{Nothing, DiffEqBase.SciMLBase.DEStats}
  rejections::Int
  rootTime::Float64
  pastRoots::Vector{Matrix{Float64}}
  searchTime::Float64   #= of the event search's last evaluation; Inf before a step's first (`_searchFrom!`) =#
  #= the loops' guesses (as `_takeGuesses!`) at the end `stepEnd` of the solver's step, where the search put some back, and those an
     event iteration left (`_ownRoots!`); else empty. The largest size of each in the run (`_eachOff`) =#
  stepRoots::Vector{Float64}
  stepEnd::Float64
  eventRoots::Vector{Float64}
  rootSizes::Vector{Float64}
  tapes::Vector{Any}   #= the registers of the cold functions' tapes, `TapeScratch`, one set per tape running (`runTape!`) =#
end
ArrayRuntimeState(nSamples::Int, strings::Vector{String}, nDelays::Int = 0, nWhens::Int = 0) =
  ArrayRuntimeState(zeros(nSamples), zeros(nSamples), Float64[], Dict{Tuple{Int, Int, Int}, Any}(), Set{Any}(), false, false,
                    (NaN, Float64[]), (Float64[], Int8[]), nothing, (Float64[], Float64[], Bool[], Float64[]), strings, (NaN, Float64[]),
                    nothing, RootLog(), false, DelayState(nDelays), false, Tuple{Float64, Int, Int}[], 0, (0, 0.0), false,
                    fill(false, nWhens), false, false, (Bool[], Bool[], Float64[], Float64[]), Float64[],
                    nothing, 0, NaN, Matrix{Float64}[], Inf, Float64[], NaN, Float64[], Float64[], Any[])

"""
    InitialPass(on, x, r)

The algebraic loops in the initial solve (`InitialSystem`): while `on`, a loop the initial system holds (a family's
member, a large block) takes its unknowns from `x` and writes its residuals to `r` (at its offset), not solved in the
equations.
"""
mutable struct InitialPass
  on::Bool
  x::Vector{Float64}
  r::Vector{Float64}
end

"""
    _passBlock!(s, residual!, pass, base, du, a, u, p, t, z, mode, fire)

A large algebraic loop in the initial solve (`InitialPass`): its iteration variables from the solve's unknowns at
`base`, its residuals to the solve's rows there; the relations hold their values. With `mode` its relations at these
unknowns, their crossing functions to `z`.
"""
function _passBlock!(s::BlockSolver, residual!::R, pass::InitialPass, base::Int, du::AbstractVector, a::AbstractVector,
                     u::AbstractVector, p, t::Real, z::CrossingOut, mode::Bool, fire::Bool)::Nothing where {R <: Function}
  for j::Int in eachindex(s.x)
    s.x[j] = pass.x[base + j]
  end
  (s.solving, s.hasFixed) = (false, false)
  residual!(s.r, s.x, du, a, u, p, t, NO_CROSSINGS, false, fire)
  for j::Int in eachindex(s.r)
    pass.r[base + j] = s.r[j]
  end
  _noCrossings(z) && !mode || residual!(s.r, s.x, du, a, u, p, t, z, mode, fire)
  return nothing
end

"""
    LoopWork{T}(k)

The work arrays of a loop family's solve (`loopFamilySolve!`) of `k` unknowns: the iterate, the residuals there and at a
perturbed point, the step, a kept iterate (the converged one while it is refined, or a stalled one), the Jacobian, its
LU factors (`_luFactor!`) and their pivots. One per family in the parameters for solves on Float64
(`ArrayModelParameters.loopWork`), so that a right-hand side allocates none; a solve on another number type (a
solver's dual numbers) makes its own.

    LoopWork{T}(k, members, keep)

With the kept factors of a linear family's members (`keep`; `loopFamilySolve!`): per member the LU factors of its
matrix and their pivots (`keptF`, `keptPivots`), whether it has them (`kept`: 1, or 2 after one solve in which they
did not give the solution; 0 none; -1 after that solve until its Jacobian is kept; -2 after a second one: a matrix
that moves with the states, not tried again at this discrete state), the discrete state they are for (`held`, as a block's: `_holdDiscretes!`), and the Jacobians computed (`jacobians`).
`nonlinear`: the family was solved as one that is not linear, so it can have several roots (`_eachOff`).
"""
struct LoopWork{T}
  x::Vector{T}
  r::Vector{T}
  r2::Vector{T}
  dx::Vector{T}
  xs::Vector{T}
  J::Matrix{T}
  F::Matrix{T}
  pivots::Vector{Int}
  keep::Bool
  keptF::Vector{Matrix{T}}
  keptPivots::Vector{Vector{Int}}
  kept::Vector{Int8}
  held::Vector{Float64}
  jacobians::Base.RefValue{Int}
  nonlinear::Base.RefValue{Bool}
end

LoopWork{T}(k::Int) where {T} = LoopWork{T}(k, 0, false)

"The most entries of kept factors of one loop family (`LoopWork`): k * k * members; a larger family keeps none."
const KEPT_FACTOR_ENTRIES = 4_000_000

function LoopWork{T}(k::Int, members::Int, keep::Bool) where {T}
  keep = keep && members > 0 && k * k * members <= KEPT_FACTOR_ENTRIES
  return LoopWork{T}(zeros(T, k), zeros(T, k), zeros(T, k), zeros(T, k), zeros(T, k), zeros(T, k, k), zeros(T, k, k),
                     zeros(Int, k), keep, Matrix{T}[zeros(T, k, k) for _ in 1:(keep ? members : 0)],
                     Vector{Int}[zeros(Int, k) for _ in 1:(keep ? members : 0)], zeros(Int8, keep ? members : 0),
                     Float64[], Base.RefValue{Int}(0), Base.RefValue{Bool}(false))
end

"""
    _luFactor!(F, pivots) -> Bool

`F` replaced by its LU factors with partial pivoting (LAPACK getrf's layout: L below the diagonal with a unit
diagonal, U on and above it; row `j` exchanged with `pivots[j]`), for the small loops of a loop family on any number
type; false for an exactly zero pivot (a singular matrix, as `issuccess` of `lu`).
"""
function _luFactor!(F::Matrix{T}, pivots::Vector{Int})::Bool where {T}
  local n::Int = size(F, 1)
  for j::Int in 1:n
    local q::Int = j
    local best::T = abs(F[j, j])
    for i::Int in (j + 1):n
      local v::T = abs(F[i, j])
      if v > best
        best = v
        q = i
      end
    end
    pivots[j] = q
    iszero(best) && return false
    if q != j
      for c::Int in 1:n
        local swap::T = F[j, c]
        F[j, c] = F[q, c]
        F[q, c] = swap
      end
    end
    local pivot::T = F[j, j]
    for i::Int in (j + 1):n
      local l::T = F[i, j] / pivot
      F[i, j] = l
      for c::Int in (j + 1):n
        F[i, c] -= l * F[j, c]
      end
    end
  end
  return true
end

"""
    _luSolve!(x, F, pivots, b) -> x

`x` the solution of A x = b for the LU factors `F` of A with their `pivots` (`_luFactor!`).
"""
function _luSolve!(x::Vector{T}, F::Matrix{T}, pivots::Vector{Int}, b::Vector{T})::Vector{T} where {T}
  local n::Int = length(x)
  copyto!(x, b)
  for j::Int in 1:n
    local q::Int = pivots[j]
    if q != j
      local swap::T = x[j]
      x[j] = x[q]
      x[q] = swap
    end
  end
  for i::Int in 2:n, c::Int in 1:(i - 1)
    x[i] -= F[i, c] * x[c]
  end
  for i::Int in n:-1:1
    for c::Int in (i + 1):n
      x[i] -= F[i, c] * x[c]
    end
    x[i] /= F[i, i]
  end
  return x
end

"""
What the simulation's functions common to every array model (arrayEvents.jl: the event iteration and callbacks;
arrayAsserts.jl: the asserts during a solve; arrayInitialization.jl: the initial system) read of a model
(`ArrayModelParameters.code`, the module's `CODE`): its own functions, the code of its equations, its relations' slots
and its initial system. The type parameters are the functions' types. A translate's module holds them as `Function`
(`ErasedArrayModelCode`): the common functions are compiled once (into the package image), not again for each model's
module. An executable's (`specializedCode`) holds their own types: every call is resolved at compile time, as
juliac's trimming needs.
"""
struct ArrayModelCode{EQ <: Function, WH <: Function, CR <: Function, DN <: Function, IR <: Function, IA <: Function,
                      CA <: Function, RO <: Function}
  equations!::EQ
  whens!::WH
  crossings!::CR
  delayNow!::DN
  initialResiduals!::IR
  initialAlgorithms!::IA
  checkAsserts::CA
  #= the external objects' calls made again up to a time (`_restoreStart!`) =#
  replayObjects!::RO
  #= the algebraic variables' left limit at an event (pre() of an algebraic variable) =#
  usesLeft::Bool
  #= the relations' crossing functions need no when-condition (crossings!) =#
  crossingsOnly::Bool
  #= crossings! computes the when-conditions and their crossing functions too, from the rows they and the relations
     need (`_conditionRows`): the event callback's condition of a model with when-equations (`conditions!`) =#
  whenCrossings::Bool
  hasTerminate::Bool
  #= OMJL's structural changes in the when bodies (`_structuralChange!`): the run ends at their event =#
  hasStructural::Bool
  #= the asserts' relations on continuous values are crossings (assertCrossings!) =#
  hasCrossingAsserts::Bool
  #= a loop the right-hand side does not solve (no state derivative needs it): solved at each accepted step for its
     roots there (`logStepRoots!`) =#
  loopsOutsideRhs::Bool
  nDelays::Int
  nSamples::Int
  #= per relation slot: a relation (not an event-generating function's crossing function), of time, the first slot of
     its equation instance =#
  relationSlot::BitVector
  timeSlot::BitVector
  relationInstance::Vector{Int}
  #= the initial system: the states and the fixed = false parameters (positions in p.values) it determines, the initial
     equations' instances it is solved from and the ones beyond them (with their texts), the loops' unknowns it holds,
     per row the unknowns it reads (`nothing`: from finite differences) =#
  initUnknowns::Vector{Int}
  initParams::Vector{Int}
  nInit::Int
  initRows::Vector{Int}
  initRedundant::Vector{Int}
  initRedundantTexts::Vector{String}
  initRedundantSteady::Vector{Bool}   #= whether each is `der(x) = 0` =#
  initLoopPlaces::Vector{Tuple{Int, Int, Int}}
  initReads::Union{Nothing, Vector{Vector{Int}}}
  #= the discrete variables of the lifted clusters (initialClusters!) =#
  clusterPre::Vector{Int}
  #= per assert its condition's text, its message's and whether it is a warning =#
  asserts::Vector{Tuple{String, String, Bool}}
end

"The code of a translate's module: its functions as `Function` (one type for every model, `ArrayModelCode`)."
const ErasedArrayModelCode = ArrayModelCode{Function, Function, Function, Function, Function, Function, Function, Function}

"""
    specializedCode(code::ArrayModelCode) -> ArrayModelCode

`code` with its functions' own types as its parameters (an executable's, `ArrayModelCode`).
"""
specializedCode(code::ArrayModelCode)::ArrayModelCode =
  ArrayModelCode(Any[specialized(getfield(code, f)) for f in fieldnames(ArrayModelCode)]...)

"""
The parameter argument of an array model's problem: the parameter values (one flat vector, laid out by the model's
PARAMETER_LAYOUT), the discrete state (relation values, discrete variables and their pre values, when-condition values,
state values before the event), the buffers and run state, the generated module and its code `C` (`ArrayModelCode`).
One type for every model of a translate (`ErasedArrayModelCode`: the solver is compiled once); an executable's
specialized (`specializedCode`).
Mutable, its fields constant: a reference. Immutable, it was a value of 464 B (CoupledLoopEvents), copied to the heap
at each dynamic call that passed it (the type-erased right-hand side, `StepRejectingRHS{Function}`; `SharedTgrad`, the
Jacobian's evaluations).
"""
mutable struct ArrayModelParameters{C <: ArrayModelCode}
  const values::Vector{Float64}
  const rel::Vector{Bool}
  const d::Vector{Float64}
  const dpre::Vector{Float64}
  const wcond::Vector{Bool}
  const sampleActive::Vector{Bool}   #= sample() instances true at the current event =#
  const initPhase::Vector{Bool}      #= [true] while initializing: initial() =#
  const checking::Vector{Bool}       #= [true] while asserts in algorithms are checked =#
  const upre::Vector{Float64}
  const ureinit::Vector{Float64}     #= the state reinit() sets in a sweep, applied at its end =#
  const wnew::Vector{Bool}           #= when-conditions of the current pass, before the bodies run =#
  const dlog::Vector{Tuple{Float64, Vector{Float64}}}   #= from each event on: discrete values, then relations and event-function values =#
  const evv::Vector{Float64}         #= values of the event-generating functions (_evfn), by relation number =#
  const hyst::Vector{Float64}        #= [H, band of relation 1, ...]: the relations' hysteresis (_rel); H 0 (literal relations) while initializing; a band 1 (H), `_HOVER_BAND` where the relation hovers (`_hover!`) =#
  const tend::Vector{Float64}        #= [stop time]: a solution read there gives the final values (_dlogIndex) =#
  const homotopy::Vector{Float64}    #= [λ] of homotopy(): 1 (actual) but in the continuation (homotopyStart!) =#
  const abuf::Vector{Float64}        #= the algebraic variables of a right-hand side evaluated on Float64 (RHS!): no buffer per call =#
  const aleft::Vector{Float64}       #= the algebraic variables before the event's sweep: pre() of one (its left limit) =#
  const tgradAfter::Vector{Float64}  #= SharedTgrad's right-hand side after t (Float64 states: no buffer per call) =#
  const tgradBefore::Vector{Float64} #= SharedTgrad's right-hand side before t =#
  const edu::Vector{Float64}         #= the event code's state derivatives on Float64 states (`_eventBuffers`) =#
  const ebuf::Vector{Float64}        #= the event code's algebraic variables on Float64 states (`_eventBuffers`) =#
  const blocks::Vector{BlockSolver}  #= the large algebraic loops' solvers (blockSolve!), in the order of the schedule =#
  #= per loop family its members' guesses (unknown, member): the run's last solutions =#
  const loops::Vector{Matrix{Float64}}
  const loopWork::Vector{LoopWork{Float64}}   #= per loop family its solve's work arrays (Float64 solves) =#
  const pass::InitialPass           #= the loops the initial solve holds (`initialize`) =#
  const state::ArrayRuntimeState     #= the run's state (samples, memo, warnings, asserts, terminate) =#
  const model::Module
  const code::C
end

"The parameters of a translate's module (`ErasedArrayModelCode`): one type for every model."
const ErasedParameters = ArrayModelParameters{ErasedArrayModelCode}

"The call of a model's `LOOPRES!` on Float64 vectors and a translate's parameters (`ErasedLoopResidual`)."
const LoopResidualCall = DiffEqBase.FunctionWrapper{Nothing, Tuple{Int, Vector{Float64}, Vector{Float64}, Vector{Float64},
                                                                   Vector{Float64}, ErasedParameters, Float64,
                                                                   CrossingOut, Bool, Bool, Int}}

"The call of a model's `BLOCKS!` on Float64 vectors and a translate's parameters (`ErasedBlocks`)."
const BlocksCall = DiffEqBase.FunctionWrapper{Nothing, Tuple{Int, Vector{Float64}, Vector{Float64}, Vector{Float64},
                                                             Vector{Float64}, Vector{Float64}, ErasedParameters, Float64,
                                                             CrossingOut, Bool, Bool}}

"""
    _erasedCall(du, a, u, p, t) -> Bool

Whether a solve of a loop with these buffers, parameters and time passes its residuals erased (`ErasedLoopResidual`,
`ErasedBlocks`): a translate's parameters, Float64 vectors and a Float64 time, the signature of their function
pointers. From the types alone: decided where the call is compiled.
"""
@inline _erasedCall(::Vector{Float64}, ::Vector{Float64}, ::Vector{Float64}, ::ErasedParameters, ::Float64)::Bool = true
@inline _erasedCall(@nospecialize(du), @nospecialize(a), @nospecialize(u), @nospecialize(p), @nospecialize(t))::Bool = false

"""
    ErasedLoopResidual(f)

A model's loop residuals `f` (`LOOPRES!`) with one type for every model: `loopFamilySolve!` is specialized on its
residual function's type, and with the model's own function it was compiled again for each model (MSL IMC_YD and
HBridge_DC_Drive: 0.15 s of each first simulate). On Float64 vectors with a translate's parameters, as the right-hand
side, the events and the initialization call it, through a function pointer of that signature (`LoopResidualCall`:
no dispatch at run time, no boxed arguments); on other arguments by a dynamic call.
"""
struct ErasedLoopResidual <: Function
  call::LoopResidualCall
  f::Function
  ErasedLoopResidual(@nospecialize(f::Function)) = new(LoopResidualCall(f), f)
end

(e::ErasedLoopResidual)(f::Int, r::Vector{Float64}, du::Vector{Float64}, a::Vector{Float64}, u::Vector{Float64},
                        p::ErasedParameters, t::Float64, z::CrossingOut, mode::Bool, fire::Bool, m::Int)::Nothing =
  e.call(f, r, du, a, u, p, t, z, mode, fire, m)
(e::ErasedLoopResidual)(f::Int, r::AbstractVector, du::AbstractVector, a::AbstractVector, u::AbstractVector, p, t::Real,
                        z::CrossingOut, mode::Bool, fire::Bool, m::Int)::Nothing =
  (e.f(f, r, du, a, u, p, t, z, mode, fire, m); nothing)

"""
    ErasedBlocks(f)

A model's block residuals `f` (`BLOCKS!`, behind a `BlockResidual`) with one type for every model, as
`ErasedLoopResidual`: `blockSolve!` and `_passBlock!` are specialized on the residual's type (0.25 s of each first
simulate of a model with a torn block).
"""
struct ErasedBlocks <: Function
  call::BlocksCall
  f::Function
  ErasedBlocks(@nospecialize(f::Function)) = new(BlocksCall(f), f)
end

(e::ErasedBlocks)(k::Int, res::Vector{Float64}, y::Vector{Float64}, du::Vector{Float64}, a::Vector{Float64},
                  u::Vector{Float64}, p::ErasedParameters, t::Float64, z::CrossingOut, mode::Bool, fire::Bool)::Nothing =
  e.call(k, res, y, du, a, u, p, t, z, mode, fire)
(e::ErasedBlocks)(k::Int, res::AbstractVector, y::AbstractVector, du::AbstractVector, a::AbstractVector, u::AbstractVector,
                  p, t::Real, z::CrossingOut, mode::Bool, fire::Bool)::Nothing =
  (e.f(k, res, y, du, a, u, p, t, z, mode, fire); nothing)


"""
A copy of a problem's parameters (`remake(prob; p = deepcopy(prob.p))`, an ensemble's trajectories): its buffers,
solvers and run state copied, the model's module and code shared (a module is no value: `deepcopy` refused it).
"""
function Base.deepcopy_internal(p::ArrayModelParameters, dict::IdDict)::ArrayModelParameters
  haskey(dict, p) && return dict[p]
  local fields::Vector{Any} = Any[f in (:model, :code) ? getfield(p, f) : Base.deepcopy_internal(getfield(p, f), dict)
                                  for f in fieldnames(ArrayModelParameters)]
  local q::ArrayModelParameters = ArrayModelParameters(fields...)
  dict[p] = q
  return q
end

"""
    _setLoopUnknowns!(du, a, x, ids, m, nS)

The unknowns `x` of the member `m` of a loop family where the equations read them: `ids[j, m]` a state's derivative
in `du` up to `nS`, an algebraic variable in `a` after.
"""
@inline function _setLoopUnknowns!(du::AbstractVector, a::AbstractVector, x::Vector, ids::Matrix{Int}, m::Int, nS::Int)::Nothing
  for j::Int in axes(ids, 1)
    local id::Int = ids[j, m]
    if id <= nS
      du[id] = x[j]
    else
      a[id - nS] = x[j]
    end
  end
  return nothing
end

"Whether the `k` unknowns of the member `m` have their start values in `G`: it is not solved yet."
@inline function _atStart(G::Matrix{Float64}, start::Matrix{Float64}, m::Int, k::Int)::Bool
  for j::Int in 1:k
    @inbounds G[j, m] == start[j, m] || return false
  end
  return true
end

"""
    _loopResidual!(residual!, guarded, f, r, du, a, u, p, t, z, mode, fire, m) -> Nothing

The residuals of the loop family `f`'s member `m` into `r` (`loopFamilySolve!`). `guarded` (the attempts after the
first, and the first from the start values): an error of the equations at the point (a domain error, `log` of a negative number; a function's assert:
`_RHS_STEP_ERRORS`) makes the residuals NaN, so the point is rejected as one where they are not finite: a damped
step shortened, an attempt failed. OpenModelica rejects such trial points too (omc's testsuite Tearing19, run with
`-lv=-LOG_ASSERT`: `log(x0 + ... + x5 + time^2)`, from the varied start values a damped step's sum below zero). The
first attempt from a solution, in every right-hand side, has no handler.
"""
function _loopResidual!(residual!::R, guarded::Bool, f::Int, r::AbstractVector, du::AbstractVector, a::AbstractVector,
                        u::AbstractVector, p::ArrayModelParameters, t::Real, z::CrossingOut, mode::Bool, fire::Bool,
                        m::Int)::Nothing where {R <: Function}
  if !guarded
    residual!(f, r, du, a, u, p, t, z, mode, fire, m)
    return nothing
  end
  try
    residual!(f, r, du, a, u, p, t, z, mode, fire, m)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    fill!(r, NaN)
  end
  return nothing
end

"""
    loopFamilySolve!(residual!, f, ids, start, nominal, initial, nS, linear, relations, outputs, du, a, u, p, t, z,
                     mode, fire, members)

The solve of the loop family `f` for its members `members` (`_loopFamilyCode`), each by Newton's method on the
residuals of its instances, `residual!(f, rv, du, a, u, p, t, z, mode, fire, m)` (the model's one function over its
families, `LOOPRES!`, a branch per family: this solve is compiled once per model, not once per family; MSL EngineV6,
18 families: 75 ms each), the unknowns of member `m` at `ids[:, m]` (a state derivative in du up to `nS`, an
algebraic variable in a after), the Jacobian by forward differences; the last solution kept as the next guess in
`p.loops[f]` (in Float64 solves); residuals or a Jacobian not finite, or a singular Jacobian, make the unknowns NaN
(the solver rejects the step); a solve that does not converge is made again with damped steps, from the last solution,
from the start values `start`, from those varied by 0.1 of their size, from the root on another branch kept for it (`pastRoots`) and,
of a member not solved yet whose Jacobian is singular at the start values, from those varied to the other side; where none converges, the unknowns NaN too,
or a stalled attempt's last iterate (steps within 1e-5, as `_blockNewton!`). The unknowns' sizes are at least their
nominal values `nominal` (`SimCode._nominalValue`, per unknown and member), in the differences' steps, the varied
starts and the convergence test, as omc's max(|x|, nominal) (omc's testsuite DAEModeNominal: x^2 + y^2 = 2 VBase^2
from x = 1, nominal VBase = 230940; a step of 1.5e-8 at x = 1 lost the residual's change at 1e11, the Jacobian singular).
A least-squares step (a singular Jacobian) converges only at residuals zero to round-off (`_consistentResiduals`).
Relations in the loop (`relations`) hold their values in Newton's iterations
(MLS 8.5: a relation changes at events only; no crossing written, no relation changed); the residuals once more at the
solution write the crossings and, at an event, the relations, whose change the event iteration sweeps again
(`_settle!`; a combination of relations `_searchRelations!` tries is solved with, not replaced by the relations at the
point a solve starts from). MSL's FluxTubes hysteresis, `\$DER.ifEq_tmp1 = if core.Hstat < -650.0 then ...`; a
comparator in an op-amp's loop. Algorithms in the loop (`outputs`) assign their outputs in the residuals: these once
more at the solution leave the outputs at it, not at the last Jacobian's perturbed point (a step of 1.5e-8 relative to
an unknown: a diode's exp(v/Vt) off by 6e-7, the size of reltol 1e-6). In the initial solve (`p.pass.on`) a member
the initial system holds (`initial`: its unknowns' offset there, -1 for none) takes its unknowns from it and gives it
its residuals (`InitialPass`). A family whose residuals are affine in its unknowns (`linear`, `_affineIn`) is solved by one Jacobian, by differences
over the unknowns' size (exact for an affine residual), and one LU: one step from the last solution and one more at
the residuals there; Newton's method as above where that fails. The work arrays are the parameters' (`LoopWork`) in a
Float64 solve.
"""
function loopFamilySolve!(residual!::R, f::Int, ids::Matrix{Int}, start::Matrix{Float64}, nominal::Matrix{Float64},
                          initial::Vector{Int}, nS::Int, linear::Bool, relations::Bool, outputs::Bool, du::AbstractVector, a::AbstractVector{T},
                          u::AbstractVector, p::ArrayModelParameters, t::Real, z::CrossingOut, mode::Bool, fire::Bool,
                          members::Vector{Int})::Nothing where {R <: Function, T}
  local k::Int = size(ids, 1)
  #= the work arrays: the parameters' on Float64 (no allocation in a right-hand side), else of the number type =#
  local w::LoopWork{T} = T === Float64 ? p.loopWork[f] : LoopWork{T}(k)
  local x::Vector{T} = w.x; local r::Vector{T} = w.r; local r2::Vector{T} = w.r2
  local dx::Vector{T} = w.dx; local xs::Vector{T} = w.xs
  local J::Matrix{T} = w.J; local F::Matrix{T} = w.F
  local G::Matrix{Float64} = p.loops[f]
  linear || (w.nonlinear[] = true)
  #= in Newton's iterations the relations hold their values: no crossing written, none changed =#
  local zHeld::CrossingOut = relations ? NO_CROSSINGS : z
  local modeHeld::Bool = relations ? false : mode
  #= a linear family's kept factors are for the discrete state they were made at (`_sameDiscretes`): none at another =#
  local keeps::Bool = linear && w.keep && !p.pass.on
  if keeps && !_sameDiscretes(w.held, p)
    fill!(w.kept, Int8(0))
    _holdDiscretes!(w.held, p)
  end
  @inbounds for m::Int in members
    if p.pass.on && initial[m] >= 0
      local b::Int = initial[m]
      for j::Int in 1:k
        x[j] = p.pass.x[b + j]
      end
      _setLoopUnknowns!(du, a, x, ids, m, nS)
      residual!(f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
      for j::Int in 1:k
        p.pass.r[b + j] = r[j]
      end
      #= the relations at these unknowns (`initialize`'s `relationsAt!`) =#
      relations && !(_noCrossings(z) && !mode) && residual!(f, r2, du, a, u, p, t, z, mode, fire, m)
      continue
    end
    local converged::Bool = false
    if linear
      #= affine in its unknowns: the Jacobian by differences over the unknowns' size (exact for an affine residual),
         one step from the last solution, and the step at the residuals there once more (the round-off of a badly
         conditioned loop); the Newton attempts below where it is singular or the second step not within 1e-8 =#
      for j::Int in 1:k
        x[j] = G[j, m]
      end
      _setLoopUnknowns!(du, a, x, ids, m, nS)
      residual!(f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
      #= the member's kept factors first: a step with them, and the step at the residuals there. Within 1e-8 the
         matrix has not moved (a circuit's constant resistances: MSL Spice3BenchmarkFourBitBinaryAdder, 36 loops of
         7 unknowns, 9 residuals and an LU in every right-hand side for a matrix that never changes, 14 us of its
         85); else the Jacobian as below, and after two such solves at one discrete state the member's matrix moves
         with the states: its factors are not tried again =#
      if keeps && w.kept[m] > 0 && all(isfinite, r)
        copyto!(xs, r)
        _luSolve!(dx, w.keptF[m], w.keptPivots[m], r)
        for j::Int in 1:k
          x[j] -= dx[j]
        end
        _setLoopUnknowns!(du, a, x, ids, m, nS)
        residual!(f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
        local again::T = zero(T)
        if all(isfinite, r)
          _luSolve!(dx, w.keptF[m], w.keptPivots[m], r)
          for j::Int in 1:k
            again = max(again, abs(dx[j]) / (nominal[j, m] + abs(x[j] - dx[j])))
          end
        else
          again = convert(T, Inf)
        end
        if again <= 1.0e-8
          for j::Int in 1:k
            x[j] -= dx[j]
          end
          converged = all(isfinite, x)
        end
        if !converged
          #= back at the guess with its residuals; this member's factors did not give the solution =#
          for j::Int in 1:k
            x[j] = G[j, m]
          end
          copyto!(r, xs)
          w.kept[m] = w.kept[m] == 1 ? Int8(-1) : Int8(-2)
        end
      end
      for j::Int in 1:k
        converged && break
        local xj::T = x[j]
        local h::T = max(convert(T, nominal[j, m]), abs(xj))
        x[j] = xj + h
        _setLoopUnknowns!(du, a, x, ids, m, nS)
        residual!(f, r2, du, a, u, p, t, zHeld, modeHeld, fire, m)
        for i::Int in 1:k
          J[i, j] = (r2[i] - r[i]) / h
        end
        x[j] = xj
      end
      if !converged && all(isfinite, r) && all(isfinite, J) && _luFactor!(copyto!(F, J), w.pivots)
        w.jacobians[] += 1
        _luSolve!(dx, F, w.pivots, r)
        for j::Int in 1:k
          x[j] -= dx[j]
        end
        _setLoopUnknowns!(du, a, x, ids, m, nS)
        residual!(f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
        _luSolve!(dx, F, w.pivots, r)
        local refined::T = zero(T)
        for j::Int in 1:k
          x[j] -= dx[j]
          refined = max(refined, abs(dx[j]) / (nominal[j, m] + abs(x[j])))
        end
        converged = all(isfinite, x) && refined <= 1.0e-8
        #= kept for the next solve: the first factors (1), and once more where those missed (-1 to 2); after a
           second miss (-2) the matrix moves with the states =#
        if keeps && converged && (w.kept[m] == 0 || w.kept[m] == -1)
          w.kept[m] = w.kept[m] == 0 ? Int8(1) : Int8(2)
          copyto!(w.keptF[m], F)
          copyto!(w.keptPivots[m], w.pivots)
        end
      end
    end
    #= from the last solution; where that does not converge, again with the step damped (halved until the residuals
       decrease), then so from the start values, then from the start values varied by 0.1 of their size. A piecewise
       equation's Newton step from a solution on another piece can cycle between two points that are no solutions
       (MSL IdealizedOpAmpLimited: from the saturated output, reached in an event's sweep, back to the linear range;
       the last iterate went into the equations as the solution), an exponential's can overflow (a Zener diode's).
       Start values at which the residuals are stationary in an unknown leave no step (omc's testsuite Tearing9,
       x1*x1 - x3 + 2 = 0 from x1 = 0: the Jacobian [0], the least-norm step zero); varied as OpenModelica varies
       them (nonlinearSolverHybrd.c: x += 0.1 nominal; `blockSolve!` for a block), the positive root. Then from
       the root found past the end of the run's solution branch (`_keepPastRoots!`): just past it only
       that one is left (MSL OpAmps.Multivibrator, its output at 15 V, past 7.499 V: -15 V), and Newton's method from this
       side cycles between two pieces =#
    local stalled::Bool = false
    #= whether the Jacobian is singular at the start values of a member not solved yet =#
    local flat::Bool = false
    for attempt::Int in 1:6
      converged && break
      (attempt == 5 && (linear || isempty(p.state.pastRoots) || isnan(p.state.pastRoots[f][1, m]))) && continue
      #= the start values varied to the other side: residuals that do not read the unknown on this one (a tank's port,
         `if m_flow < 0 then m_flow^2 / (2 * d * A^2) else 0`, m_flow = 0 at the start, once the level reaches it: MSL
         Fluid's TankWithTopPorts) =#
      (attempt == 6 && (!flat || stalled)) && break
      for j::Int in 1:k
        x[j] = attempt <= 2 ? G[j, m] : attempt == 3 ? start[j, m] : attempt == 5 ? p.state.pastRoots[f][j, m] :
               start[j, m] + (attempt == 4 ? 0.1 : -0.1) * max(nominal[j, m], abs(start[j, m]))
      end
      #= from the start values too, of a member not solved yet (its last solution they): a density that starts at 0 in a
         pipe's friction, whose regFun3 asserts (MSL Fluid's laminar flow, ModelicaTest TestMixingVolumesPressureStates) =#
      local guarded::Bool = attempt > 1 || _atStart(G, start, m, k)
      #= the steps in a row within 1e-5 of the unknowns' sizes, none a least-squares one =#
      local small::Int = 0
      for iteration::Int in 1:50
        _setLoopUnknowns!(du, a, x, ids, m, nS)
        _loopResidual!(residual!, guarded, f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
        for j::Int in 1:k
          local xj::T = x[j]
          local h::T = 1.4901161193847656e-8 * max(convert(T, nominal[j, m]), abs(xj))
          x[j] = xj + h
          _setLoopUnknowns!(du, a, x, ids, m, nS)
          _loopResidual!(residual!, guarded, f, r2, du, a, u, p, t, zHeld, modeHeld, fire, m)
          for i::Int in 1:k
            J[i, j] = (r2[i] - r[i]) / h
          end
          x[j] = xj
        end
        #= residuals or a Jacobian not finite, or a singular Jacobian (a trial point of the solver where the equations
           overflow, or a junction's derivative underflows: MSL DifferenceAmplifier's transistors): the unknowns NaN,
           so the step is rejected; in a step after convergence the converged iterate (`xs`) stands =#
        if !(all(isfinite, r) && all(isfinite, J))
          converged ? copyto!(x, xs) : fill!(x, NaN)
          break
        end
        local leastSquares::Bool = false
        if _luFactor!(copyto!(F, J), w.pivots)
          _luSolve!(dx, F, w.pivots, r)
        elseif attempt > 1 && T === Float64
          #= singular where two unknowns whose product the equations take are both zero (`v = R_actual * i` at the
             starts, MSL's resistor with a heat port): the least-squares step of the smallest norm =#
          _LINALG.mul!(dx, _LINALG.pinv(J; rtol = RANK_TOLERANCE), r)
          leastSquares = true
          (attempt == 3 && iteration == 1 && !linear) && (flat = _atStart(G, start, m, k))
        else
          converged ? copyto!(x, xs) : fill!(x, NaN)
          break
        end
        local scale::Float64 = 1.0
        if attempt > 1
          local norm::T = sum(abs2, r)
          for j::Int in 1:k
            r2[j] = x[j]
          end
          while true
            for j::Int in 1:k
              x[j] = r2[j] - scale * dx[j]
            end
            _setLoopUnknowns!(du, a, x, ids, m, nS)
            _loopResidual!(residual!, true, f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
            (sum(abs2, r) <= norm || scale < 1.0e-3) && break
            scale *= 0.5
          end
          for j::Int in 1:k
            x[j] = r2[j]
          end
        end
        #= converged by the whole step of Newton's method, damped or not; a least-squares step's iterate only at
           residuals zero to round-off (there, after the damping, `r`): its step also vanishes where the residuals
           are only stationary, and that point went into the equations as the solution (Tearing9: x1 = 0, the
           residual -1, the run a Success) =#
        local step::T = zero(T)
        for j::Int in 1:k
          x[j] -= scale * dx[j]
          step = max(step, abs(dx[j]) / (nominal[j, m] + abs(x[j])))
        end
        #= converged, refined by the steps after (to 1e-12): a refining step that does not converge again leaves the
           converged iterate =#
        local refining::Bool = converged
        converged = step <= 1.0e-8 && (!leastSquares || _consistentResiduals(r, J, x, view(nominal, :, m)))
        if refining && !converged
          copyto!(x, xs)
          converged = true
          break
        end
        converged && copyto!(xs, x)
        small = step <= 1.0e-5 && !leastSquares ? small + 1 : 0
        step <= 1.0e-12 && break
      end
      converged && break
      #= the iterations used up in 10 steps or more within 1e-5 (round-off times the loop's condition): stalled at the
         solution, kept in case no attempt converges, as `_blockNewton!` accepts a block's steps that stop contracting
         within 1e-5 =#
      if !stalled && small >= 10 && all(isfinite, x)
        copyto!(xs, x)
        stalled = true
      end
    end
    #= no attempt converged: NaN, the step rejected, as OpenModelica rejects a step at which a nonlinear system is not
       solved. The first attempt's last iterate went into the solution (omc's testsuite Tearing19 from t = 0.714:
       residuals up to 0.97, retcode Success; x + y = 1, x*y = time past t = 1/4) =#
    if !converged && !stalled && _atStart(G, start, m, k)
      #= an error of the equations at the start values, which the first attempt caught: the loop's failure, thrown as it was
         (a homotopy() continuation that fails so is given up, `homotopyStart!`) =#
      for j::Int in 1:k
        x[j] = G[j, m]
      end
      _setLoopUnknowns!(du, a, x, ids, m, nS)
      residual!(f, r, du, a, u, p, t, zHeld, modeHeld, fire, m)
    end
    if !converged
      stalled ? copyto!(x, xs) : fill!(x, NaN)
      converged = stalled
    end
    _setLoopUnknowns!(du, a, x, ids, m, nS)
    #= the relations at the solution: their crossings, at an event their values; the algorithms' outputs at it. At NaN
       an error of the equations (a function's assert) is the loop's failure, not another one =#
    (relations || outputs) && _loopResidual!(residual!, !converged, f, r, du, a, u, p, t, z, mode, fire, m)
    #= the solution as the next guess, a stalled one too: not a failed solve's NaN (unknowns that hold no solution, as
       a state set's selection read with the other side's states: the next solve went to another root from there) =#
    if converged && T === Float64 && all(isfinite, x)
      for j::Int in 1:k
        G[j, m] = x[j]
      end
    end
  end
  return nothing
end

"The discrete state of `p`: the discrete values, their pre() values, the relations, the event-generating functions' values."
_discreteState(p::ArrayModelParameters)::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}} =
  (copy(p.d), copy(p.dpre), copy(p.rel), copy(p.evv))

"""
    _keepDiscreteState!(s, p) -> typeof(s)

The discrete state of `p` (`_discreteState`) into the vectors of `s` where they have its lengths, `s` returned; a new
one otherwise (before the first step). The asserts' check takes it after every accepted step (`_assertStep`): four new
vectors a step were 98.8 kB of MSL Rectifier12pulseFFT's 111.7 kB a step, 10.8 kB of EngineV6's 14.4 kB.
"""
function _keepDiscreteState!(s::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}},
                             p::ArrayModelParameters)::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}}
  (length(s[1]) == length(p.d) && length(s[2]) == length(p.dpre) && length(s[3]) == length(p.rel) &&
   length(s[4]) == length(p.evv)) || return _discreteState(p)
  copyto!(s[1], p.d); copyto!(s[2], p.dpre); copyto!(s[3], p.rel); copyto!(s[4], p.evv)
  return s
end

"""
    _assertDerivatives(u, p) -> AbstractVector

The buffer the asserts' check evaluates the state derivatives into at the state `u` (`checkAsserts`,
`assertCrossings!`): the event code's on Float64 states (`ArrayModelParameters.edu`, `_eventBuffers`: the check runs
between the event code's functions, none of them holds values in it then), a new one of u's number type otherwise.
"""
_assertDerivatives(::Vector{Float64}, p::ArrayModelParameters)::Vector{Float64} = p.edu
_assertDerivatives(u::AbstractVector, ::ArrayModelParameters)::AbstractVector = similar(u)

"""
    _holdDiscretes!(s, p)

What the residuals of the loop of `s` read besides its unknowns, the states, time and the parameters, kept in
`s.held` at a Jacobian (`_blockJacobian!`): the discrete state of `p` (`_discreteState`), the sample() instances
active, whether it initializes and homotopy()'s λ. They change only at events and in the initialization, and with
them the matrix of a linear loop (its relations, an `if` on a discrete value): its kept factors are for it while they
are the same (`_sameDiscretes`).
"""
_holdDiscretes!(s::BlockSolver, p::ArrayModelParameters)::Nothing = _holdDiscretes!(s.held, p)

"`_holdDiscretes!` into the vector `h` (a block's, a loop family's `LoopWork.held`)."
function _holdDiscretes!(h::Vector{Float64}, p::ArrayModelParameters)::Nothing
  empty!(h)
  append!(h, p.d); append!(h, p.dpre); append!(h, p.rel); append!(h, p.evv)
  append!(h, p.sampleActive); append!(h, p.initPhase); append!(h, p.homotopy)
  return nothing
end

"Whether the values `_holdDiscretes!` kept in `s` are those of `p` now (`isequal`): its kept factors are for them."
_sameDiscretes(s::BlockSolver, p::ArrayModelParameters)::Bool = _sameDiscretes(s.held, p)

"`_sameDiscretes` of the vector `h` (`_holdDiscretes!`)."
function _sameDiscretes(h::Vector{Float64}, p::ArrayModelParameters)::Bool
  length(h) == length(p.d) + length(p.dpre) + length(p.rel) + length(p.evv) + length(p.sampleActive) +
               length(p.initPhase) + length(p.homotopy) || return false
  local k::Int = 0
  (k = _heldMatch(h, k, p.d)) < 0 && return false
  (k = _heldMatch(h, k, p.dpre)) < 0 && return false
  (k = _heldMatch(h, k, p.rel)) < 0 && return false
  (k = _heldMatch(h, k, p.evv)) < 0 && return false
  (k = _heldMatch(h, k, p.sampleActive)) < 0 && return false
  (k = _heldMatch(h, k, p.initPhase)) < 0 && return false
  return _heldMatch(h, k, p.homotopy) >= 0
end

"""
The values `v` at `h[k + 1]` on (`_sameDiscretes`): the index of the last, or -1 where one differs. By bit pattern, as
`isequal` but for NaNs of different payloads (then a matrix factored once more), and without a branch per value: the
loop vectorizes (EngineV6: 1268 values for each of 7 linear loops in every right-hand side, 560 ns with a branch per
value, 13 % of the solve). The caller has checked that `h` holds `k + length(v)` values.
"""
function _heldMatch(h::Vector{Float64}, k::Int, v::Vector{Float64})::Int
  local same::Bool = true
  @inbounds @simd for i in eachindex(v)
    same &= reinterpret(UInt64, h[k + i]) == reinterpret(UInt64, v[i])
  end
  return same ? k + length(v) : -1
end

function _heldMatch(h::Vector{Float64}, k::Int, v::Vector{Bool})::Int
  local same::Bool = true
  @inbounds @simd for i in eachindex(v)
    same &= h[k + i] == Float64(v[i])
  end
  return same ? k + length(v) : -1
end

"The state of `p` after its initialization (`ArrayStartState`)."
_startState(p::ArrayModelParameters)::ArrayStartState =
  ArrayStartState(_discreteState(p), copy(p.wcond), copy(p.wnew), length(p.dlog), copy(p.upre), copy(p.ureinit),
                  map(copy, p.loops), Vector{Float64}[copy(b.y) for b in p.blocks], length(p.state.rootLog),
                  length(p.state.objectLog), p.state.structural)

"""
    _checkBlocksSolved(p)

An error for a large algebraic loop that the initialization tried and never solved, as the scalar path's "the
initial system". Its unknowns are NaN (`blockSolve!`); where no derivative reads them the solver neither rejects a
step nor stops, and the run ended in Success with them NaN throughout (MSL QuasiStatic SinglePhase Rectifier).
"""
function _checkBlocksSolved(p::ArrayModelParameters)::Nothing
  for (k::Int, b::BlockSolver) in enumerate(p.blocks)
    (b.failures > 0 && !b.solved) &&
      error("array model: the initial system: the algebraic loop $(k) of $(length(b.y)) unknowns has no solution " *
            "from its start values")
  end
  return nothing
end

"""
    _restartStep!(integrator)

The next step after an event that changed the equations starts small, as on the MTK path (relationRefresh.jl
`_restartStepSize!`): the derivatives can jump by orders of magnitude, and a step sized before the event crosses the
fast transient at once, the values interpolated inside it far off (MSL SlewRateLimiter: one step of 0.4 s over a
transient of 1e-4 s, `a` 12 for 0). The step is OrdinaryDiffEq's estimate of a first step (`_autoDtReset!`), at most
1e-6 of the time span and the step proposed before. The estimate alone is not enough: the algebraic variables are
solved inside the right-hand side, so a state that follows its input through a high gain has a derivative of
round-off size at the event, and the estimate from it steps far over the transient (MSL OpAmps.Differentiator,
V0 = 15000: 5e-3 s over a transient of 2e-6 s, the capacitor's voltage 0.02 V behind over the ramp). Where the
right-hand side after the event changes slowly over the step proposed before it (`_slowAfterEvent`), that step is
kept. No step follows an event at the last stop. The step is proposed (`dtpropose`): `integrator.dt` stays the length
of the step that ended at the event, which the assert checks after the event interpolate (`_assertPending!`,
`_autoDtReset!`).
"""
function _restartStep!(integrator)::Nothing
  isempty(integrator.opts.tstops) && return nothing
  local before::Float64 = abs(integrator.dtpropose)
  local span::Float64 = abs(integrator.sol.prob.tspan[2] - integrator.sol.prob.tspan[1])
  local cap::Float64 = 1.0e-6 * (isfinite(span) ? span : 1.0)
  if !_slowAfterEvent(integrator, before, min(cap, before))
    _autoDtReset!(integrator)
    integrator.dtpropose = integrator.tdir * min(abs(integrator.dtpropose), cap, before)
  end
  return nothing
end

"""
The largest change of the right-hand side over the step after an event, relative to its size, for which the step
proposed before the event is kept (`_slowAfterEvent`). A transient of time constant τ gives step / τ: at 10 it has
decayed to 5e-5 within the step, which crosses it at once. At reltol 1e-6 MSL EngineV6's 325 restarts give at most 3.2,
20 of OpAmps.Differentiator's 40 0.19 to 0.24; the transients the restart is for give 54 (`ArrayPath.StepAfterEvent`),
6e5 (SlewRateLimiter) and 3e6 (`ArrayPath.HighGainKink`), whose derivatives are continuous at the event.
"""
const _RESTART_CHANGE = 10.0

"""
    _slowAfterEvent(integrator, step, probe) -> Bool

Whether the step after an event can keep the length `step` proposed before it, both in the solver's error norm:
- the right-hand side's jump across the event, times the step, is within the tolerance. Before the event it is the
  derivative of the step that ended there (its interpolation, of the relations before the event: OrdinaryDiffEq computed
  it again for the step cut at the event). MSL EngineV6's dead centers give at most 0.15; the switch from star to
  delta of MSL IMC_YD 1.6e11: kept there, its first step of 1.6e-4 s crossed the transient and the steps fell to 3e-8 s
  for 0.1 s (3134 steps instead of 1740), though its probe below gave only 6.
- the right-hand side after the event changes by at most `_RESTART_CHANGE` times its size over the step: its change over
  `probe` (1e-6 of the span, at most the step) from the state along its derivative, scaled to the step, against its
  value. It catches a fast transient started by a continuous change (`ArrayPath.HighGainKink`, a jump of 1e-3).
Restarted small after each of its 326 events, MSL EngineV6 took 15 steps between two events instead of 9 (3.3 s of
solve instead of 2.4 s). Only for OrdinaryDiffEq's integrators of an ODE with an identity mass matrix (the right-hand
side a derivative); a right-hand side that is not finite there restarts the step. An error at the probe's point is not
kept as the run's (`LAST_RHS_ERROR`).
"""
_slowAfterEvent(::DiffEqBase.DEIntegrator, ::Float64, ::Float64)::Bool = false
function _slowAfterEvent(integrator::OrdinaryDiffEq.OrdinaryDiffEqCore.ODEIntegrator, step::Float64,
                         probe::Float64)::Bool
  (integrator.f isa DiffEqBase.SciMLBase.ODEFunction && probe > 0 && isfinite(step)) || return false
  local f::DiffEqBase.SciMLBase.ODEFunction = integrator.f
  OrdinaryDiffEq.OrdinaryDiffEqCore._is_identity_massmatrix(f.mass_matrix) || return false
  local u::AbstractVector = integrator.u
  local t::Float64 = Float64(integrator.t)
  local dir::Float64 = Float64(integrator.tdir)
  local left::AbstractVector = integrator(t, Val{1})
  local f0::AbstractVector = similar(u); local f1::AbstractVector = similar(u)
  f(f0, u, integrator.p, t)
  local opts::OrdinaryDiffEq.OrdinaryDiffEqCore.DEOptions = integrator.opts
  local scale::AbstractVector = opts.abstol .+ abs.(u) .* opts.reltol
  local jump::Float64 = Float64(opts.internalnorm((f0 .- left) ./ scale, t)) * step
  (isfinite(jump) && jump <= 1) || return false
  #= the probe is off the solution: an error there (StepRejectingRHS) is not the run's =#
  local runError::Any = LAST_RHS_ERROR[]
  f(f1, u .+ (dir * probe) .* f0, integrator.p, t + dir * probe)
  LAST_RHS_ERROR[] = runError
  local magnitude::Float64 = Float64(opts.internalnorm(f0 ./ scale, t))
  local change::Float64 = Float64(opts.internalnorm((f1 .- f0) ./ scale, t)) * (step / probe)
  return isfinite(magnitude) && isfinite(change) && change <= _RESTART_CHANGE * magnitude
end

"""
    _logRoots!(p, t)

The loops' roots of the run at time `t` logged (`ArrayRuntimeState.rootLog`): after the initialization and at each
accepted step. Nothing for a model without algebraic loops. The largest sizes of the roots (`rootSizes`) go with them, and a root kept
of another branch (`_keepPastRoots!`) is dropped once the run is on it.
"""
function _logRoots!(p::ArrayModelParameters, t::Real, event::Bool = false)::Nothing
  local s::ArrayRuntimeState = p.state
  s.rootTime = Float64(t)
  s.searchTime = Inf
  local entries::Int = length(s.rootLog)
  _logRoots!(s.rootLog, p.loops, p.blocks, t, event)
  isempty(s.rootLog) && return nothing
  local o::Int = s.rootLog.starts[end] - 1
  local n::Int = length(s.rootLog.data) - o
  length(s.rootSizes) == n || fill!(resize!(s.rootSizes, n), 0.0)
  @inbounds for k::Int in 1:n
    local size::Float64 = abs(s.rootLog.data[o + k])
    size > s.rootSizes[k] && (s.rootSizes[k] = size)
  end
  (entries > 0 && length(s.rootLog) > entries && _hasPastRoots(p)) && _dropPastRoots!(p, s.rootLog.starts[entries])
  return nothing
end

"`_logRoots!` onto `log` from the loop families' guesses `loops` and the blocks' (each `b.y` of `blocks`)."
function _logRoots!(log::RootLog, loops::Vector{Matrix{Float64}}, blocks::AbstractVector, t::Real, event::Bool = false)::Nothing
  (isempty(loops) && isempty(blocks)) && return nothing
  local start::Int = length(log.data) + 1
  for G in loops
    append!(log.data, G)
  end
  for b in blocks
    append!(log.data, b.y)
  end
  if !isempty(log)
    local before::Int = log.starts[end]
    if start - before == length(log.data) - start + 1 &&
       view(log.data, before:(start - 1)) == view(log.data, start:length(log.data))
      resize!(log.data, start - 1)
      return nothing
    end
  end
  push!(log.times, Float64(t))
  push!(log.starts, start)
  push!(log.events, event)
  return nothing
end

"""
    _rootsAt(p, t, right) -> Vector{Matrix{Float64}}

The loop families' guesses for a read of the solution at time `t`: the roots logged at the last step before `t`
(`_logRoots!`; the left limit, as the states' interpolation: an entry at `t` itself may be the one after an event
there), with `right` those at the last step at or before `t` (the second of a saved pair); the large blocks'
guesses set to that entry's too; the current ones where nothing is logged. A read after the run started every loop
from the run's last roots: at t = 0, after a run that ended on the other side of a quaternion's `Q * Q = 1`, on the
other root. Where a loop's solution branch ends in the step to `t`, from the root the step ended on, and at a time within the step from
that one last (`_acrossBranchEnd!`): such reads gave the branch before, or NaN.
"""
function _rootsAt(p::ArrayModelParameters, t::Real, right::Bool)::Vector{Matrix{Float64}}
  local log::RootLog = p.state.rootLog
  local out::Vector{Matrix{Float64}} = _rootsAt(log, p.loops, p.blocks, t, right)
  isempty(log) || _acrossBranchEnd!(p, out, _rootEntry(log, t, right) + 1, t)
  return out
end

"The entry of `log` a read at `t` starts from (`_rootsAt`)."
_rootEntry(log::RootLog, t::Real, right::Bool)::Int =
  clamp(right ? searchsortedlast(log.times, Float64(t)) : searchsortedfirst(log.times, Float64(t)) - 1, 1, length(log))

"""
The guesses `loops` and the blocks' of a read at `t`, where the log's entry `next`, the one after theirs, has a nonlinear loop on
another branch: that root where the entry is of a step's end at `t`, else kept as the loop's last guess (`pastRoots`, a block's
`past`). An event's entry is of after it. Nothing where the log has no such entry, during the run.
"""
function _acrossBranchEnd!(p::ArrayModelParameters, loops::Vector{Matrix{Float64}}, next::Int, t::Real)::Nothing
  local s::ArrayRuntimeState = p.state
  next <= length(s.rootLog) || return nothing
  empty!(s.pastRoots)
  local o::Int = s.rootLog.starts[next]
  local own::Bool = s.rootLog.times[next] == t && !s.rootLog.events[next]
  for (f::Int, G::Matrix{Float64}) in enumerate(loops)
    local k::Int = size(G, 1)
    if p.loopWork[f].nonlinear[]
      for m::Int in axes(G, 2)
        local root = @view s.rootLog.data[(o + (m - 1) * k):(o + m * k - 1)]
        _sameRoot(@view(G[:, m]), root, NO_SIZES, OTHER_ROOT) && continue
        own && (copyto!(@view(G[:, m]), root); continue)
        isempty(s.pastRoots) && append!(s.pastRoots, Matrix{Float64}[fill(NaN, size(H)) for H in loops])
        copyto!(@view(s.pastRoots[f][:, m]), root)
      end
    end
    o += length(G)
  end
  for b in p.blocks
    local n::Int = length(b.y)
    local rootOfBlock = @view s.rootLog.data[o:(o + n - 1)]
    empty!(b.past)
    b.linear || _sameRoot(b.y, rootOfBlock, NO_SIZES, OTHER_ROOT) || copyto!(own ? b.y : resize!(b.past, n), rootOfBlock)
    o += n
  end
  return nothing
end

"`_rootsAt` from `log`, of the loop families' guesses `loops` (their shapes), the blocks' (`b.y` of `blocks`) set."
function _rootsAt(log::RootLog, loops::Vector{Matrix{Float64}}, blocks::AbstractVector, t::Real, right::Bool)::Vector{Matrix{Float64}}
  isempty(log) && return map(copy, loops)
  local o::Int = log.starts[_rootEntry(log, t, right)]
  local out::Vector{Matrix{Float64}} = Vector{Matrix{Float64}}(undef, length(loops))
  for (k, G) in enumerate(loops)
    out[k] = copyto!(similar(G), 1, log.data, o, length(G))
    o += length(G)
  end
  for b in blocks
    copyto!(b.y, 1, log.data, o, length(b.y))
    o += length(b.y)
  end
  return out
end

"""
    _solveStart!(integrator)

The start of a solve (its first callback's `initialize`): the parameters as after their initialization
(`_restoreStart!`); where that reached a structural change, the run ends at its start with Success (`_endRun!`). A
mode's problem is of zero length then (`_endsAtStart`); remade to a longer tspan, it ran on in the mode the change had
left.
"""
function _solveStart!(integrator::DiffEqBase.DEIntegrator)::Nothing
  local p::ArrayModelParameters = integrator.p
  _restoreStart!(p)
  p.state.stats = (isempty(p.loops) && isempty(p.blocks)) ? nothing : _solverStats(integrator)
  p.state.rejections = _rejections(p)
  p.state.rootTime = Float64(integrator.t)
  empty!(p.state.pastRoots); empty!(p.state.stepRoots); empty!(p.state.eventRoots); fill!(p.state.rootSizes, 0.0)
  p.state.searchTime = Inf
  foreach(b -> empty!(b.past), p.blocks)
  first(p.state.structural) == 0 || _endRun!(integrator, DiffEqBase.SciMLBase.ReturnCode.Success)
  return nothing
end

"""
    _restoreStart!(p)

`p` as after its initialization again (`ArrayRuntimeState.atStart`), at the start of a solve: a second solve of the
problem started from the first one's end (its discrete values, the event log, its loops' roots).
"""
function _restoreStart!(p::ArrayModelParameters)::Nothing
  #= the delay() histories are a solve's: its initialization reads the arguments themselves =#
  emptyDelayHistories!(p.state.delays)
  local s::Union{Nothing, ArrayStartState} = p.state.atStart
  s === nothing && return nothing
  p.d .= s.discrete[1]; p.dpre .= s.discrete[2]; p.rel .= s.discrete[3]; p.evv .= s.discrete[4]
  p.wcond .= s.wcond; p.wnew .= s.wnew; p.upre .= s.upre; p.ureinit .= s.ureinit
  resize!(p.dlog, s.ndlog)
  #= the external objects as the initialization left them: its calls made again (before the loops' roots are
     restored: the calls' arguments are evaluated) =#
  resize!(p.state.objectLog, s.nObjectLog)
  p.state.objectAt = typemax(Int)
  p.code.replayObjects!(s.upre, p, Inf)
  for (G, start) in zip(p.loops, s.loops)
    G .= start
  end
  for (b, y) in zip(p.blocks, s.blocks)
    b.y .= y
  end
  _truncateRootLog!(p.state.rootLog, s.nRootLog)
  fill!(p.sampleActive, false)
  p.state.terminal = false
  p.state.pending = (NaN, Float64[]); p.state.assertCrossed = (Float64[], Int8[]); p.state.leftLimit = (NaN, Float64[]); p.state.terminated = nothing
  p.state.structural = s.structural
  empty!(p.state.whenMemo)
  return nothing
end

"""
The combination of duplicate entries of a Jacobian's sparsity pattern (`sparse`): the first. One function for every model
(a closure in the generated code compiled `sparse!` again for each model).
"""
_keepFirst(x::Float64, ::Float64)::Float64 = x

"""
    _withDiscreteState(f, p, s)

`f()` with the discrete state of `p` set to `s` (`_discreteState`; the step start's, where an event ended the step), restored
after; with the state as it is where `s` holds none (before the first step).
"""
function _withDiscreteState(f::Function, p::ArrayModelParameters, s::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}})
  (length(s[1]) == length(p.d) && length(s[3]) == length(p.rel)) || return f()
  local now::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}} = _discreteState(p)
  p.d .= s[1]; p.dpre .= s[2]; p.rel .= s[3]; p.evv .= s[4]
  try
    return f()
  finally
    p.d .= now[1]; p.dpre .= now[2]; p.rel .= now[3]; p.evv .= now[4]
  end
end

"""
The entry of the discrete log for time t: at an event instant the values before it (the left
limit, as the states' interpolation and OpenModelica's result files), at the start time the
values after its events (nothing is before it: a clock's first tick, `sample(0, T)`), at the stop
time the final ones; `right` takes the values after an event instant (the second of a saved pair).
"""
_dlogIndex(times, t, tend, right::Bool = false) =
  (right || t >= tend || t <= times[1]) ? max(1, searchsortedlast(times, t)) : max(1, searchsortedfirst(times, t) - 1)

"""
`_dlogIndex` of the log itself (not empty), searched by its entries' times: a read per point without the log's times
collected for it (O(log E), not O(E)).
"""
function _dlogIndex(log::Vector{Tuple{Float64, Vector{Float64}}}, t::Real, tend::Float64, right::Bool = false)::Int
  local key::Tuple{Float64} = (Float64(t),)
  return (right || t >= tend || t <= first(log[1])) ? max(1, searchsortedlast(log, key; by = first)) :
                                                      max(1, searchsortedfirst(log, key; by = first) - 1)
end

const _OMBACKEND = parentmodule(parentmodule(@__MODULE__))

"The statistics the integrator counts its rejected steps in; `nothing` for one that has none."
_solverStats(::DiffEqBase.DEIntegrator)::Nothing = nothing
_solverStats(integrator::OrdinaryDiffEq.OrdinaryDiffEqCore.ODEIntegrator)::DiffEqBase.SciMLBase.DEStats = integrator.stats

"The steps rejected so far: by the error estimate, and by a BDF method's Newton iteration that failed."
function _rejections(p::ArrayModelParameters)::Int
  local s::Union{Nothing, DiffEqBase.SciMLBase.DEStats} = p.state.stats
  return s === nothing ? 0 : s.nreject + s.nnonlinconvfail
end

"Whether a step was rejected since the last evaluation of the right-hand side."
_afterRejection(p::ArrayModelParameters)::Bool = _rejections(p) != p.state.rejections
_afterRejection(::Any)::Bool = false

"""
The part of its size a loop unknown moves by between the evaluation the run's roots are from and the one at the same
time after a rejected step, on one root (`_eachOff`): the loop's solve again, at the same state. Not 1e-3: where two branches cross, the
other one is near (ModelicaTest RevolutePlanarLoopConstraint, a planar linkage through its stretched position: 5e-4 off, the run went on
there with steps of 1e-9 s).
"""
const SAME_ROOT = 1.0e-6

"""
The part of its size a loop unknown is from the run's root by on another solution branch (`_keepPastRoots!`). Closer ones are taken for
the run's own, moved within the step: a pressure of MSL Fluid's tanks by 1 %.
"""
const OTHER_ROOT = 0.5

"No sizes of before for `_sameRoot`: the two roots' own."
const NO_SIZES = Float64[]

"Whether each of a loop's unknowns `x` is within `within` of the size of the largest from `root`: theirs, or in the run so far (`sizes`)."
function _sameRoot(x::AbstractVector{Float64}, root::AbstractVector{Float64}, sizes::AbstractVector{Float64}, within::Float64)::Bool
  local size::Float64 = max(maximum(abs, x; init = 0.0), maximum(abs, root; init = 0.0), maximum(sizes; init = 0.0))
  return all(k::Int -> abs(x[k] - root[k]) <= within * size, eachindex(x, root))
end

"""
    _eachOff(visit!, p, within, roots = the run's, o = their first) -> Bool

`visit!(guess, root, f, m)` for each nonlinear loop whose guess is off its root among `roots` (from `o` on, as `_takeGuesses!`; the
last of `rootLog`, which the run is on) by more than `within` (`_sameRoot`): the member `m` of the family `f`, or the large block `-f`
(m = 0). Whether there was one. A linear loop has one root.
"""
function _eachOff(@nospecialize(visit!::Function), p::ArrayModelParameters, within::Float64,
                  roots::Vector{Float64} = p.state.rootLog.data,
                  o::Int = isempty(p.state.rootLog) ? 1 : p.state.rootLog.starts[end])::Bool
  isempty(roots) && return false
  local sizes::Vector{Float64} = p.state.rootSizes
  local (found::Bool, at::Int) = (false, 0)
  for (f::Int, G::Matrix{Float64}) in enumerate(p.loops)
    local k::Int = size(G, 1)
    if p.loopWork[f].nonlinear[]
      for m::Int in axes(G, 2)
        local of::UnitRange{Int} = (at + (m - 1) * k + 1):(at + m * k)
        local root = @view roots[of .+ (o - 1)]
        local guess = @view G[:, m]
        _sameRoot(guess, root, @view(sizes[of]), within) && continue
        found = true
        visit!(guess, root, f, m)
      end
    end
    at += length(G)
  end
  for (j::Int, b) in enumerate(p.blocks)
    local ofBlock::UnitRange{Int} = (at + 1):(at + length(b.y))
    local rootOfBlock = @view roots[ofBlock .+ (o - 1)]
    if !b.linear && !_sameRoot(b.y, rootOfBlock, @view(sizes[ofBlock]), within)
      found = true
      visit!(b.y, rootOfBlock, -j, 0)
    end
    at += length(b.y)
  end
  return found
end

"Whether the nonlinear loops' guesses are on the roots the run is on, within `within` (`_eachOff`)."
_onRunsRoots(p::ArrayModelParameters, within::Float64 = SAME_ROOT)::Bool = !_eachOff((_, _, _, _) -> nothing, p, within)

"""
    _keepPastRoots!(p, within = OTHER_ROOT)

The present roots of the nonlinear loops that are on another branch than the run (off its roots by more than `within`), kept for where such a loop finds
none just past the end of the run's branch (`pastRoots`: NaN for a member without one; `BlockSolver.past`: empty).
"""
function _keepPastRoots!(p::ArrayModelParameters, within::Float64 = OTHER_ROOT)::Nothing
  _eachOff(p, within) do guess, _, f::Int, m::Int
    if f < 0
      copyto!(resize!(p.blocks[-f].past, length(guess)), guess)
      return nothing
    end
    local past::Vector{Matrix{Float64}} = p.state.pastRoots
    isempty(past) && append!(past, Matrix{Float64}[fill(NaN, size(G)) for G in p.loops])
    copyto!(@view(past[f][:, m]), guess)
    return nothing
  end
  return nothing
end

"Whether a loop has a root of another branch kept."
_hasPastRoots(p::ArrayModelParameters)::Bool = !isempty(p.state.pastRoots) || any(b -> !isempty(b.past), p.blocks)

"The loops that have a root of another branch kept: a family and its member, or a large block's number, negative, and 0."
function _pastRootsOf(p::ArrayModelParameters)::Vector{Tuple{Int, Int}}
  local out::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[]
  for (f::Int, past::Matrix{Float64}) in enumerate(p.state.pastRoots), m::Int in axes(past, 2)
    all(isfinite, @view past[:, m]) && push!(out, (f, m))
  end
  for (j::Int, b) in enumerate(p.blocks)
    isempty(b.past) || push!(out, (-j, 0))
  end
  return out
end

"The guess of the loop `of` (`_pastRootsOf`) onto the root of another branch kept for it."
_ontoPastRoot!(p::ArrayModelParameters, of::Tuple{Int, Int})::Nothing =
  (of[1] < 0 ? copyto!(p.blocks[-of[1]].y, p.blocks[-of[1]].past) :
               copyto!(@view(p.loops[of[1]][:, of[2]]), @view(p.state.pastRoots[of[1]][:, of[2]])); nothing)

"The largest distance of the elements of `x` and `y`."
_distance(x::AbstractVector{Float64}, y::AbstractVector{Float64})::Float64 =
  maximum(k::Int -> abs(x[k] - y[k]), eachindex(x, y); init = 0.0)

"Whether a loop's root `now` is nearer to the kept one `past` than half of what the one before was (`before`, from `first`)."
_onKeptRoot(now::AbstractVector{Float64}, past::AbstractVector{Float64}, before::Vector{Float64}, first::Int)::Bool =
  _distance(now, past) <= 0.5 * _distance(@view(before[first:(first + length(now) - 1)]), past)

"""
    _dropPastRoots!(p, o)

The roots kept of other branches (`_keepPastRoots!`) without those the run is on now: nearer to its present root than half of what they
were to the one before (from `o` on in the log's data). Left, each crossing after a step in which a loop's unknowns doubled, a loop with
one root, cost evaluations (`_ontoCrossedBranch!`).
"""
function _dropPastRoots!(p::ArrayModelParameters, o::Int)::Nothing
  local before::Vector{Float64} = p.state.rootLog.data
  local left::Bool = false
  for (f::Int, G::Matrix{Float64}) in enumerate(p.loops)
    local k::Int = size(G, 1)
    if !isempty(p.state.pastRoots)
      for m::Int in axes(G, 2)
        local past = @view p.state.pastRoots[f][:, m]
        all(isfinite, past) || continue
        _onKeptRoot(@view(G[:, m]), past, before, o + (m - 1) * k) ? fill!(past, NaN) : (left = true)
      end
    end
    o += length(G)
  end
  left || empty!(p.state.pastRoots)
  for b in p.blocks
    (!isempty(b.past) && _onKeptRoot(b.y, b.past, before, o)) && empty!(b.past)
    o += length(b.y)
  end
  return nothing
end

"The guesses of the nonlinear loops that are off the run's roots by more than `within` back on them."
_backToRunsRoots!(p::ArrayModelParameters, within::Float64)::Nothing =
  (_eachOff((guess, root, _, _) -> (copyto!(guess, root); nothing), p, within); nothing)

"""
    _searchFrom!(p, t, stepEnd)

Before an evaluation of the event search at `t`, in a step to `stepEnd`: back in time from its last one, a nonlinear loop on another
branch than the run goes back to the run's root. The search takes the step's end before the points within it. Where a loop had left its
solution branch by then, it stayed on the other root at every earlier point: the event came up to a step too early, or, the left limit
on that root too, not at all (a when on the output of a Schmitt trigger that no derivative reads).

The guesses the step ended with are kept at the search's first evaluation (`stepRoots`), for what follows it (`_ownRoots!`).
"""
function _searchFrom!(p::ArrayModelParameters, t::Real, stepEnd::Real)::Nothing
  local s::ArrayRuntimeState = p.state
  if t < s.searchTime && !(isempty(p.loops) && isempty(p.blocks))
    if !_onRunsRoots(p, OTHER_ROOT)
      _keepPastRoots!(p)
      s.searchTime == Inf && (_takeGuesses!(s.stepRoots, p); s.stepEnd = Float64(stepEnd))
      _backToRunsRoots!(p, OTHER_ROOT)
    end
  end
  s.searchTime = Float64(t)
  return nothing
end

"The loops' guesses, families and then blocks, into `out`."
function _takeGuesses!(out::Vector{Float64}, p::ArrayModelParameters)::Nothing
  empty!(out)
  foreach(G::Matrix{Float64} -> append!(out, G), p.loops)
  foreach(b -> append!(out, b.y), p.blocks)
  return nothing
end

"The nonlinear loops' guesses as `_takeGuesses!` took them."
function _putGuesses!(p::ArrayModelParameters, taken::Vector{Float64})::Nothing
  local o::Int = 1
  for (f::Int, G::Matrix{Float64}) in enumerate(p.loops)
    p.loopWork[f].nonlinear[] && copyto!(G, 1, taken, o, length(G))
    o += length(G)
  end
  for b in p.blocks
    b.linear || copyto!(b.y, 1, taken, o, length(b.y))
    o += length(b.y)
  end
  return nothing
end

"""
    _ownRoots!(p, t)

The nonlinear loops onto the roots they have at `t`, before the first evaluation after the event search or an event there: those the
step to `t` ended with, where the search put some back on the run's (`stepRoots`), or those the event iteration left where what came
after it, the solver's stages again and the trial of a first step, moved a loop (`eventRoots`). From the run's root a trigger that had
changed within the step went back at the next one, and stayed at the end of its branch.
"""
function _ownRoots!(p::ArrayModelParameters, t::Real)::Nothing
  local s::ArrayRuntimeState = p.state
  if !isempty(s.stepRoots)
    t == s.stepEnd && _putGuesses!(p, s.stepRoots)
    empty!(s.stepRoots)
  end
  if !isempty(s.eventRoots) && t == s.leftLimit[1]
    _eachOff((guess, root, _, _) -> (copyto!(guess, root); nothing), p, SAME_ROOT, s.eventRoots, 1)
  end
  return nothing
end

"""
    StepRejectingRHS(f)

An array model's right-hand side `f` whose error (a domain error, a Modelica assert or error: the scalar path's
`_RHS_STEP_ERRORS`) rejects the step: the derivatives NaN, the solver retries smaller; the error is kept until the
run ends (`_rethrowRHSError` throws it if the run fails), not forgotten when a later call succeeds (the scalar path's
`_StepRejectingRHS` clears it: an error-level assert in a function ended an array model's run without its message).
A translate's module erases `f`'s type (`StepRejectingRHS{Function}`, one type for every model, a dynamic call per
evaluation): with the model's own function type in it, DiffEqBase's wrappers (`wrapfun_jac_iip`) and `ColoredJacobian`
were inferred again for each model (MSL EngineV6 1.2 s). An executable's keeps it (`specializedProblem`).
"""
struct StepRejectingRHS{F <: Function} <: Function
  f::F
end

"""
    _rootsAfterRejection!(r, du, u, p, t)

The right-hand side of the wrapper `r` (`StepRejectingRHS`) at its first evaluation after a rejected step, from the roots the run is
on. A stage of the rejected step can have gone past the end of a loop's solution branch, to another root, and the guess stayed
there: where both roots exist at the step's start, the shorter step went on from the other one. MSL OpAmps.Multivibrator
flipped at 6.3 to 7.3 V, not at 7.5 V. A Rosenbrock method starts again at the step's start (`rootTime`): evaluated there from the
present guesses first, and only where that is another root from the run's, so a loop with one root keeps its last digits.
Just past the end of the branch Newton's method from it finds no solution, and every step was rejected: the other root is kept as
a guess for that (`_keepPastRoots!`).
"""
function _rootsAfterRejection!(r::StepRejectingRHS, du, u, p::ArrayModelParameters, t)::Nothing
  p.state.rejections = _rejections(p)
  local solved::Bool = false
  if t == p.state.rootTime
    solved = try
      r.f(du, u, p, t)
      true
    catch err
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      false
    end
    solved && _onRunsRoots(p) && return nothing
  end
  #= at the time of the run's roots another root is another branch, however near =#
  _keepPastRoots!(p, solved ? SAME_ROOT : OTHER_ROOT)
  _backToRunsRoots!(p, SAME_ROOT)
  r.f(du, u, p, t)
  return nothing
end

function (r::StepRejectingRHS)(du, u, p, t)
  try
    _afterRejection(p) ? _rootsAfterRejection!(r, du, u, p, t) : r.f(du, u, p, t)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    fill!(du, NaN)
  end
  return nothing
end

"""
The relative step of a state in the Jacobian's central differences, its least 1 times it: the square root of the
machine precision (1.5e-8; OpenModelica's numerical Jacobians step by about as much). The cube root, FiniteDiff's
for central differences (6e-6), is 0.6 Pa on a pressure of 1e5 Pa: a duct's flow into a room follows pressure
differences of 1e-3 Pa with a time constant of 2e-6 s, the Jacobian over 0.6 Pa missed that stiffness, and MSL
Fluid's RoomCO2WithControls took 40000 steps for 2 s after its fan started (38 for 100 s with 1e-8). The central
form keeps the truncation error of the smaller step's forward difference away.
"""
const JACOBIAN_STEP = sqrt(eps(Float64))

"""
The absolute tolerance of an exported executable (`OMBackend.Executable`) when none is given: one for all states. A
simulation takes each state's by its nominal value (`nominalTolerances`).
"""
const DEFAULT_ABSTOL = 1.0e-10

"""
The dependence of an expression of the array code for `_constantJacobian`, ordered: on parameters, slots, held
discrete values and relations only (`_JC_CONST`), on time as well (`_JC_TIME`), affine in the continuous unknowns
(states, their derivatives, algebraic variables) with coefficients of the first kind (`_JC_AFFINE`), any other
(`_JC_OTHER`).
"""
const _JC_CONST = 0
const _JC_TIME = 1
const _JC_AFFINE = 2
const _JC_OTHER = 3

"""
    _jcKind(g, x) -> Int

The dependence of `x` (`_JC_CONST` ... `_JC_OTHER`). A relation and an event-generating function hold their values
between events (the right-hand side runs with `mode` false), as do pre() and the discrete variables (a relation
under noEvent is an operation, `Op(:<)`, not a `Rel`); a subscript that is not constant, an impure call and an
external object are of the last kind. Through +, -, negation, noEvent and homotopy the largest of the arguments'; a
product affine where one factor is and the others are constant; a quotient where the numerator is and the denominator
constant; an if-expression of a constant condition the larger of its branches'; any other operation the largest of
its arguments' where that is at most time, else the last kind.
"""
function _jcKind(g::Gen, x::IR, held::Set{String})::Int
  (x isa Lit || x isa Slot || x isa Rel || x isa EvFn) && return _JC_CONST
  #= pre(a[k]) with a subscript of the unknowns reads another element as they change =#
  x isa Pre && return any(s::IR -> _jcKind(g, s, held) != _JC_CONST, x.ref.subs) ? _JC_OTHER : _JC_CONST
  x isa TimeIR && return _JC_TIME
  if x isa Ref
    any(s::IR -> _jcKind(g, s, held) != _JC_CONST, x.subs) && return _JC_OTHER
    local kind::Symbol = g.vars[x.name].kind
    return (kind === :param || kind === :discrete || (kind === :alg && x.name in held)) ? _JC_CONST : _JC_AFFINE
  end
  x isa Op || return _JC_OTHER
  #= a delay's history changes at its own time events, which the key does not see =#
  (x.op === :object || x.op === :delay) && return _JC_OTHER
  (x.op === :fcall && String((x.args[1]::Lit).v) in g.impure) && return _JC_OTHER
  #= the largest kind, the numbers of affine and of time-dependent arguments, the first three arguments' kinds =#
  local (top::Int, affine::Int, timed::Int) = (_JC_CONST, 0, 0)
  local kinds::NTuple{3, Int} = (_JC_CONST, _JC_CONST, _JC_CONST)
  for (j::Int, a::IR) in enumerate(x.args)
    local kind::Int = _jcKind(g, a, held)
    kind == _JC_OTHER && return _JC_OTHER
    top = max(top, kind)
    affine += kind == _JC_AFFINE
    timed += kind == _JC_TIME
    j <= 3 && (kinds = Base.setindex(kinds, kind, j))
  end
  top == _JC_CONST && return top
  if x.op in (:+, :-, :neg, :noEvent, :homotopy) || (x.op === :reduce && (x.args[1]::Lit).v === :+)
    return top
  elseif x.op === :*
    affine == 0 && return top
    return (affine == 1 && timed == 0) ? _JC_AFFINE : _JC_OTHER
  elseif x.op === :/
    length(x.args) == 2 || return _JC_OTHER
    kinds[2] == _JC_CONST && return kinds[1]
    return (kinds[2] == _JC_TIME && kinds[1] != _JC_AFFINE) ? _JC_TIME : _JC_OTHER
  elseif x.op === :if
    length(x.args) == 3 || return _JC_OTHER
    kinds[1] == _JC_CONST && return max(kinds[2], kinds[3])
    return top <= _JC_TIME ? _JC_TIME : _JC_OTHER
  end
  return top <= _JC_TIME ? top : _JC_OTHER
end

"""
    _constantJacobian(g, el, needed) -> Bool

Whether the Jacobian of the right-hand side in the states is constant between events: every equation the state
derivatives need (`needed`) affine in the continuous unknowns with coefficients of parameters, slots and the values
events hold (`_jcKind`), so that the derivatives are A u + b(t) with A fixed by those values (a linear circuit of
ideal switches: MSL CauerLowPassSC). Not with an algorithm among them, a dynamic state set's switch (its states change
at an event without a discrete value telling) or a structural change; not with the kill switch
OMBACKEND_CONSTANT_JACOBIAN off. `ColoredJacobian` then keeps its differences while the values it reads stay
(`_sameJacobianKey`).
"""
function _constantJacobian(g::Gen, el::InstanceTable, matchRow::Vector{Int}, needed::BitVector)::Bool
  _OMBACKEND.envSwitch("OMBACKEND_CONSTANT_JACOBIAN") || return false
  isempty(g.structuralChanges) || return false
  any(w::WhenClass -> any(e -> e[1] === :switch, w.body), g.whens) && return false
  local trace::Bool = _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE")
  #= first with every algebraic variable counted as held: a row of another kind then rejects the model before the
     fixed point of `_heldAlgebraics` runs (a large nonlinear model) =#
  local allAlg::Set{String} = Set{String}(name for (name, info) in g.vars if info.kind === :alg)
  local checked::Dict{Int, Bool} = Dict{Int, Bool}()
  for r::Int in eachindex(needed)
    needed[r] || continue
    local ci::Int = el.class[r]
    ci <= 0 && (trace && println("[arraycode] Jacobian not constant: an algorithm"); return false)
    local ok::Bool = get!(checked, ci) do
      local c::EqClass = g.classes[ci]
      max(_jcKind(g, c.lhs, allAlg), _jcKind(g, c.rhs, allAlg)) <= _JC_AFFINE
    end
    ok || (trace && println("[arraycode] Jacobian not constant: ", g.classes[ci].text); return false)
  end
  local held::Set{String} = _heldAlgebraics(g, el, matchRow)
  empty!(checked)
  for r::Int in eachindex(needed)
    needed[r] || continue
    local ci::Int = el.class[r]
    if ci <= 0
      trace && println("[arraycode] Jacobian not constant: an algorithm")
      return false
    end
    local ok::Bool = get!(checked, ci) do
      local c::EqClass = g.classes[ci]
      max(_jcKind(g, c.lhs, held), _jcKind(g, c.rhs, held)) <= _JC_AFFINE
    end
    if !ok
      trace && println("[arraycode] Jacobian not constant: ", g.classes[ci].text)
      return false
    end
  end
  return true
end

"""
    _heldAlgebraics(g, el, matchRow; discretes = false) -> Set{String}

The algebraic variables whose every element is given by an equation `v = e` (or `e = v`) whose `e` is constant
between events (`_jcKind` `_JC_CONST`, these variables counted as constant): an if-expression's lifted value
(`ifEq_tmp = if rel then Goff else 1`, MSL Analog's ideal switches), a coefficient of parameters. To a fixed point:
one such variable can define the next.

With `discretes` the discrete variables too, each by the same rule where an equation computes it: an Integer that a
function gives of a continuous value changes without an event (`i = steps(x)`, the order `sort(v)` gives). One that a
when-equation assigns is held; one that an algorithm assigns is not taken for it.
"""
function _heldAlgebraics(g::Gen, el::InstanceTable, matchRow::Vector{Int}; discretes::Bool = false)::Set{String}
  local nS::Int = g.nStates
  #= the algebraic (and the discrete) unknowns' variable names, by their number after the states =#
  local nameOf::Vector{String} = fill("", g.nAlg + (discretes ? length(g.discUnknown) : 0))
  for (name::String, info::VarInfo) in g.vars
    info.kind === :alg || continue
    for k::Int in (info.offset + 1):(info.offset + prod(info.dims; init = 1))
      1 <= k <= g.nAlg && (nameOf[k] = name)
    end
  end
  local held::Set{String} = Set{String}()
  if discretes
    for (name::String, info::VarInfo) in g.vars
      info.kind === :discrete || continue
      local computed::Bool = false
      for k::Int in (info.offset + 1):(info.offset + prod(info.dims; init = 1))
        local id::Int = get(g.discUnknown, k, 0)
        id == 0 || (nameOf[id - nS] = name; computed = true)
      end
      computed || push!(held, name)
    end
  end
  while true
    local defining::Dict{String, Bool} = Dict{String, Bool}()
    for r::Int in eachindex(matchRow)
      local u::Int = matchRow[r] - nS
      (1 <= u <= length(nameOf)) || continue
      local v::String = nameOf[u]
      (isempty(v) || v in held || get(defining, v, true) == false) && continue
      local ci::Int = el.class[r]
      local ok::Bool = false
      if ci > 0
        local c::EqClass = g.classes[ci]
        ok = (c.lhs isa Ref && (c.lhs::Ref).name == v && !(c.lhs::Ref).der && _heldConstant(g, c.rhs, held, discretes) &&
              all(s::IR -> _heldConstant(g, s, held, discretes), (c.lhs::Ref).subs)) ||
             (c.rhs isa Ref && (c.rhs::Ref).name == v && !(c.rhs::Ref).der && _heldConstant(g, c.lhs, held, discretes) &&
              all(s::IR -> _heldConstant(g, s, held, discretes), (c.rhs::Ref).subs))
      end
      defining[v] = ok
    end
    local added::Bool = false
    for (v::String, ok::Bool) in defining
      ok && (push!(held, v); added = true)
    end
    added || return held
  end
end

"Whether `x` is constant between events given the variables `held`; `discretes`: a discrete one read must be in it too."
_heldConstant(g::Gen, x::IR, held::Set{String}, discretes::Bool)::Bool =
  _jcKind(g, x, held) == _JC_CONST && !(discretes && _readsUnheldDiscrete(g, x, held))

"""
Whether `x` reads a discrete variable not in `held` (`_heldAlgebraics` with `discretes`), other than by its pre(), a
relation or an event-generating function: these hold their values between events.
"""
function _readsUnheldDiscrete(g::Gen, x::IR, held::Set{String})::Bool
  x isa Ref && return (g.vars[x.name].kind === :discrete && !(x.name in held)) || any(s::IR -> _readsUnheldDiscrete(g, s, held), x.subs)
  x isa Pre && return any(s::IR -> _readsUnheldDiscrete(g, s, held), x.ref.subs)
  x isa Op && return any(a::IR -> _readsUnheldDiscrete(g, a, held), x.args)
  return false
end

"""
    _sameJacobianKey(key, p) -> Bool

Whether the values of `p` a constant Jacobian (`_constantJacobian`) is fixed by are those `key` holds
(`_jacobianKey!`): the discrete values and their pre() values, the event-generating functions' values (a coefficient
`floor(time)`: at its event the states can be as they were), the relations, the samples, the initialization's phase
and homotopy parameter, the parameters, and the states' and algebraic variables' pre() values, one after the other.
"""
function _sameJacobianKey(key::Vector{Float64}, p::ArrayModelParameters)::Bool
  local k::Int = 0
  for part in (p.d, p.dpre, p.evv, p.homotopy, p.values, p.upre, p.aleft)
    k = _samePart(key, k, part)
    k < 0 && return false
  end
  for part in (p.rel, p.sampleActive, p.initPhase)
    k = _samePart(key, k, part)
    k < 0 && return false
  end
  return k == length(key)
end

"The position in `key` after `part` where it holds `part`'s values from `k + 1` on; -1 where it does not (`_sameJacobianKey`)."
function _samePart(key::Vector{Float64}, k::Int, part::AbstractVector)::Int
  k + length(part) <= length(key) || return -1
  for v in part
    k += 1
    #= isequal: a NaN kept is the same value =#
    isequal(key[k], Float64(v)) || return -1
  end
  return k
end

"`key` holding the values a constant Jacobian is fixed by (`_sameJacobianKey`)."
function _jacobianKey!(key::Vector{Float64}, p::ArrayModelParameters)::Nothing
  empty!(key)
  for part in (p.d, p.dpre, p.evv, p.homotopy, p.values, p.upre, p.aleft)
    append!(key, part)
  end
  for part in (p.rel, p.sampleActive, p.initPhase)
    append!(key, part)
  end
  return nothing
end

"""
    ColoredJacobian(rhs, pattern, constant = false, forward = false)

The Jacobian of an array model's right-hand side `rhs` by central differences (`_coloredDifferences!`), or with
`forward` by forward ones (`_forwardDifferences!`, half the right-hand sides; for a solver that uses the Jacobian in
its Newton iteration only, `newtonJacobian`), in the sparsity `pattern`: the columns
that share no row perturbed together (`columnGroups`), each state by its own step, `JACOBIAN_STEP * max(|u[j]|, 1)`.
`constant` (`_constantJacobian`): a Jacobian that does not change between events, kept with the values it is fixed
by and given again while they stay (`_sameJacobianKey`), as long as all its entries are finite: MSL CauerLowPassSC, 12
column groups (24 right-hand sides, 66 us of the step's 100), 7.98 s to 3.55 s, its states within 1.6e-12.
Left to the solver, a sparse prototype takes one step for every state, from
the norm of the whole state vector (DifferentiationInterface's pushforward): beside a pressure of 1e5 Pa a mass
fraction of 0.01 was moved by 0.61, and the medium's `log` of a negative fraction rejected every first step (MSL
Media ReferenceAir MoistAir1; Rodas5P, whose stages need the Jacobian). Where the right-hand side fails on one side
of a state (a value at the edge of the equations' domain) the difference is the one to the point itself.
"""
struct ColoredJacobian{F} <: Function
  rhs::F
  groups::Vector{Vector{Int}}
  steps::Vector{Float64}
  point::Vector{Float64}
  above::Vector{Float64}
  below::Vector{Float64}
  base::Vector{Float64}
  constant::Bool
  forward::Bool
  #= a constant Jacobian's entries (`kept`), and the values they are fixed by (`_jacobianKey!`) =#
  kept::Base.RefValue{Bool}
  entries::Vector{Float64}
  key::Vector{Float64}
end

function ColoredJacobian(rhs::F, pattern::_SPARSE.SparseMatrixCSC{Float64, Int}, constant::Bool = false,
                         forward::Bool = false) where {F}
  local n::Int = size(pattern, 2)
  return ColoredJacobian{F}(rhs, columnGroups(pattern), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), constant, forward,
                            Base.RefValue{Bool}(false), Float64[], Float64[])
end

function (c::ColoredJacobian)(J::_SPARSE.SparseMatrixCSC{Float64, Int}, u::AbstractVector{Float64}, p, t)::Nothing
  local rows::Vector{Int} = _SPARSE.rowvals(J)
  local values::Vector{Float64} = _SPARSE.nonzeros(J)
  if c.constant && c.kept[] && length(c.entries) == length(values) && _sameJacobianKey(c.key, p)
    copyto!(values, c.entries)
    return nothing
  end
  (c.forward && _forwardDifferences!(c, J, rows, values, u, p, t)) || _coloredDifferences!(c, J, rows, values, u, p, t)
  if c.constant
    c.kept[] = all(isfinite, values)
    if c.kept[]
      resize!(c.entries, length(values))
      copyto!(c.entries, values)
      _jacobianKey!(c.key, p)
    end
  end
  return nothing
end

"""
    _forwardDifferences!(c, J, rows, values, u, p, t) -> Bool

The forward differences of `ColoredJacobian` `c` into `values`, the entries of `J` (`rows` their rows): the right-hand
side at `u` once, then once per column group, one more than half the central differences' (`_coloredDifferences!`).
Their truncation error is of the step's size (`JACOBIAN_STEP`): a Newton iteration converges with it, a Rosenbrock
method's stages do not keep their order (`newtonJacobian`). MSL Spice3BenchmarkFourBitBinaryAdder (FBDF, 88 groups):
the Jacobians 17.2 s to 7.7 s, the simulation 47.5 s to 40.9 s, its states within 8.9e-5 V of omc's (1.2e-4 V
central). A group whose right-hand side fails above `u` takes the difference below it. False, `values` not written, where the right-hand side
fails at `u` itself: then the central differences.
"""
function _forwardDifferences!(c::ColoredJacobian, J::_SPARSE.SparseMatrixCSC{Float64, Int}, rows::Vector{Int},
                              values::Vector{Float64}, u::AbstractVector{Float64}, p, t)::Bool
  local (steps::Vector{Float64}, point::Vector{Float64}) = (c.steps, c.point)
  local (above::Vector{Float64}, base::Vector{Float64}) = (c.above, c.base)
  copyto!(point, u)
  c.rhs(base, point, p, t)
  all(isfinite, base) || return false
  for group::Vector{Int} in c.groups
    for j::Int in group
      steps[j] = JACOBIAN_STEP * max(abs(u[j]), 1.0)
      point[j] = u[j] + steps[j]
    end
    c.rhs(above, point, p, t)
    local sign::Float64 = 1.0
    if !all(isfinite, above)
      for j::Int in group
        point[j] = u[j] - steps[j]
      end
      c.rhs(above, point, p, t)
      sign = -1.0
    end
    for j::Int in group
      point[j] = u[j]
    end
    for j::Int in group
      for k::Int in _SPARSE.nzrange(J, j)
        values[k] = sign * (above[rows[k]] - base[rows[k]]) / steps[j]
      end
    end
  end
  return true
end

"The central differences of `ColoredJacobian` `c` into `values`, the entries of `J` (`rows` their rows)."
function _coloredDifferences!(c::ColoredJacobian, J::_SPARSE.SparseMatrixCSC{Float64, Int}, rows::Vector{Int},
                              values::Vector{Float64}, u::AbstractVector{Float64}, p, t)::Nothing
  local (steps::Vector{Float64}, point::Vector{Float64}) = (c.steps, c.point)
  local (above::Vector{Float64}, below::Vector{Float64}) = (c.above, c.below)
  local based::Bool = false
  copyto!(point, u)
  for group::Vector{Int} in c.groups
    for j::Int in group
      steps[j] = JACOBIAN_STEP * max(abs(u[j]), 1.0)
      point[j] = u[j] + steps[j]
    end
    c.rhs(above, point, p, t)
    for j::Int in group
      point[j] = u[j] - steps[j]
    end
    c.rhs(below, point, p, t)
    for j::Int in group
      point[j] = u[j]
    end
    local (up::Bool, down::Bool) = (all(isfinite, above), all(isfinite, below))
    if up != down
      based || c.rhs(c.base, point, p, t)
      based = true
      copyto!(up ? below : above, c.base)
    end
    local span::Float64 = up == down ? 2.0 : 1.0
    for j::Int in group
      for k::Int in _SPARSE.nzrange(J, j)
        values[k] = (above[rows[k]] - below[rows[k]]) / (span * steps[j])
      end
    end
  end
  return nothing
end

"""
    columnGroups(pattern) -> Vector{Vector{Int}}

The columns of the sparsity `pattern` in groups whose columns share no row (greedy, in the columns' order: a column
joins the first group none of whose rows it has): one perturbation of a group's states gives each of their columns.
"""
function columnGroups(pattern::_SPARSE.SparseMatrixCSC{Float64, Int})::Vector{Vector{Int}}
  local rows::Vector{Int} = _SPARSE.rowvals(pattern)
  local groups::Vector{Vector{Int}} = Vector{Int}[]
  local taken::Vector{BitVector} = BitVector[]
  for j::Int in 1:size(pattern, 2)
    local at::Int = _firstFreeGroup(taken, @view rows[_SPARSE.nzrange(pattern, j)])
    if at == 0
      push!(groups, Int[])
      push!(taken, falses(size(pattern, 1)))
      at = length(groups)
    end
    push!(groups[at], j)
    for i::Int in _SPARSE.nzrange(pattern, j)
      taken[at][rows[i]] = true
    end
  end
  return groups
end

"""
Name lookups accept the Modelica name (c[2].T) and the canonical one
(OMBackend.canonicalName).
"""
function _nameIndex(names::Vector{String})::Dict{String, Int}
  local d = Dict{String, Int}()
  for (i, n) in enumerate(names)
    d[n] = i
    d[_OMBACKEND.canonicalName(n)] = i
  end
  return d
end

"""
    _parameterIndex(model) -> Dict{String, Int}

The positions in `p.values` of the generated model's scalar parameters and parameter elements, by their names
(`PARAMETER_NAMES`, `PARAMETER_ELEMENTS`: Modelica's and canonical), in `PARAMETER_LAYOUT`'s column-major order: the
parameters a solution is indexed by (a reference signal of MSL Utilities.Examples.readRealParameterModel: `J`).
"""
function _parameterIndex(model::Module)::Dict{String, Int}
  local layout::Dict{Symbol, Tuple{Int, Int, Vector{Int}}} =
    Dict{Symbol, Tuple{Int, Int, Vector{Int}}}(sym => (off, len, dims)
                                               for (sym, off, len, dims) in model.PARAMETER_LAYOUT)
  local index::Dict{String, Int} = Dict{String, Int}()
  for (name::String, sym::Symbol) in model.PARAMETER_NAMES
    local (off::Int, len::Int, _) = get(layout, sym, (0, 0, Int[]))
    len == 1 && (index[name] = off + 1)
  end
  for (name::String, (sym::Symbol, t::Tuple)) in model.PARAMETER_ELEMENTS
    haskey(layout, sym) || continue
    local (off::Int, _, dims::Vector{Int}) = layout[sym]
    index[name] = off + LinearIndices(Tuple(dims))[t...]
  end
  return index
end

"""
    areTunable(model, names) -> Bool

Whether the generated array model `model` takes overrides of all `names` (`simulate(...; parameters)`, as
`parameterValues` and `entryParameters` apply them): each the name of a parameter or element it has (Modelica's or
canonical), not structural (`FIXED_PARAMETERS`, `FIXED_STRINGS`), and no structural parameter or one without a rule
(that is not `START_OPAQUE`'s) reads them, also through other parameters' bindings. Each reader counts as changed, as
for a value that changes it. The array model of a variable structure system: `modesAreTunable`.
"""
function areTunable(model::Module, names::Vector{String})::Bool
  isdefined(model, :MODES) && return modesAreTunable(model, names)
  local changed::Set{Symbol} = Set{Symbol}()
  local fixedStrings::Set{Int} = model.FIXED_STRINGS
  for name::String in names
    local k::Int = get(model.STRING_PARAMETERS, name, 0)
    if k != 0
      k in fixedStrings && return false
    elseif haskey(model.PARAMETER_NAMES, name)
      push!(changed, model.PARAMETER_NAMES[name]::Symbol)
    elseif haskey(model.PARAMETER_ELEMENTS, name)
      push!(changed, first(model.PARAMETER_ELEMENTS[name])::Symbol)
    else
      return false
    end
  end
  local opaque::Set{Symbol} = model.START_OPAQUE
  for (sym::Symbol, deps::Vector{Symbol}, rule::Union{Nothing, Function}) in model.PARAMETER_RULES
    (sym in changed || !any(d -> d in changed, deps)) && continue
    if rule === nothing
      all(d -> !(d in changed) || d in opaque, deps) && continue
      return false
    end
    push!(changed, sym)
  end
  return !any(s -> s in changed, model.FIXED_PARAMETERS)
end

"""
    variableValues(sol, name)

The values of a state, algebraic or discrete variable element (`"c[2].T"`), or a parameter, at the time
points of a solution of an array model; `nothing` for an unknown name.
"""
variableValues(sol, name::String) = Base.invokelatest(_variableValues, sol, name)

"""
In the latest world: the generated module is newer than the caller.
"""
function _variableValues(sol, name::String)
  local p = sol.prob.p
  local m = p.model
  local key = haskey(m.STATE_INDEX, name) ? name : _OMBACKEND.canonicalName(name)
  local i = get(m.STATE_INDEX, key, 0)
  i > 0 && return [u[i] for u in sol.u]
  local j = get(m.ALGEBRAIC_INDEX, key, 0)
  j > 0 && return [m.algebraics(sol.u[i], p, sol.t[i], i > 1 && sol.t[i - 1] == sol.t[i])[j] for i in eachindex(sol.t)]
  local k = get(m.DISCRETE_INDEX, key, 0)
  if k > 0 && !isempty(p.dlog)
    local times = first.(p.dlog)
    #= an event saves its instant twice: before (left limit), then after =#
    local after(i) = i > 1 && sol.t[i - 1] == sol.t[i]
    k in _equationDiscretes(m) && return [m.pointValues(sol.u[i], p, sol.t[i], after(i))[2][k] for i in eachindex(sol.t)]
    return [p.dlog[_dlogIndex(times, sol.t[i], p.tend[1], after(i))][2][k] for i in eachindex(sol.t)]
  end
  local params::Dict{String, Int} = _parameterIndex(m)
  local q::Int = get(params, name, get(params, key, 0))
  q > 0 && return fill(p.values[q], length(sol.t))
  return nothing
end

"The discrete variables a model's algorithms assign (`EQUATION_DISCRETES`), in the latest world: the module is newer."
_equationDiscretes(model::Module)::BitSet =
  Base.invokelatest(isdefined, model, :EQUATION_DISCRETES) ? Base.invokelatest(getglobal, model, :EQUATION_DISCRETES) : BitSet()

#= The symbolic system of an array model's ODEFunction: names for solution indexing
   (sol[:x], sol(t; idxs = Symbol("c[2].T")), sol.ps[:k]), states as variables, algebraic and discrete
   variables as observed, parameters as parameters (their values in p.values). Names as Modelica writes them or
   canonical (c[2]_T). =#
struct ArraySystem
  states::Dict{Symbol, Int}
  stateSyms::Vector{Symbol}
  observed::Dict{Symbol, Tuple{Symbol, Int}}   #= (:alg, :discrete or :param, index; :param in p.values) =#
  model::Module
end

"A copy of the system (`deepcopy` of a problem: an ensemble's `safetycopy`): its tables copied, the model's module shared."
function Base.deepcopy_internal(s::ArraySystem, dict::IdDict)::ArraySystem
  haskey(dict, s) && return dict[s]
  local c::ArraySystem = ArraySystem(copy(s.states), copy(s.stateSyms), copy(s.observed), s.model)
  dict[s] = c
  return c
end

function ArraySystem(model::Module)
  local states = Dict{Symbol, Int}(Symbol(k) => v for (k, v) in model.STATE_INDEX)
  local observed = Dict{Symbol, Tuple{Symbol, Int}}()
  for (k, v) in model.ALGEBRAIC_INDEX
    observed[Symbol(k)] = (:alg, v)
  end
  for (k, v) in model.DISCRETE_INDEX
    observed[Symbol(k)] = (:discrete, v)
  end
  for (k::String, v::Int) in _parameterIndex(model)
    local s::Symbol = Symbol(k)
    (haskey(states, s) || haskey(observed, s)) || (observed[s] = (:param, v))
  end
  return ArraySystem(states, Symbol.(model.STATE_NAMES), observed, model)
end

#= A model variable of an ArraySystem: what sys.<name> gives (SciMLBase looks Symbols up that
   way, as on an MTK system). =#
struct ArrayVar
  name::Symbol
end

function Base.getproperty(sys::ArraySystem, s::Symbol)
  hasfield(ArraySystem, s) && return getfield(sys, s)
  return ArrayVar(s)
end

_sym(x) = x isa Symbol ? x : x isa ArrayVar ? x.name : x isa AbstractString ? Symbol(x) : nothing
_states(sys::ArraySystem) = getfield(sys, :states)
_observedIdx(sys::ArraySystem) = getfield(sys, :observed)
SII.symbolic_type(::Type{ArrayVar}) = SII.ScalarSymbolic()
SII.is_time_dependent(::ArraySystem) = true
SII.constant_structure(::ArraySystem) = true
SII.is_variable(sys::ArraySystem, x) = (s = _sym(x); s !== nothing && haskey(_states(sys), s))
SII.variable_index(sys::ArraySystem, x) = (s = _sym(x); s === nothing ? nothing : get(_states(sys), s, nothing))
SII.variable_symbols(sys::ArraySystem) = getfield(sys, :stateSyms)
#= the parameters by their position in p.values (`sol.ps[:k]`, as of the ModelingToolkit path's solution) =#
SII.is_parameter(sys::ArraySystem, x) = _parameterPosition(sys, x) !== nothing
SII.parameter_index(sys::ArraySystem, x) = _parameterPosition(sys, x)
SII.parameter_symbols(sys::ArraySystem) = Symbol[s for (s, (kind, _)) in _observedIdx(sys) if kind === :param]
SII.parameter_values(p::ArrayModelParameters, i::Int) = p.values[i]
SII.is_independent_variable(::ArraySystem, x) = x === :t || x === :time
SII.independent_variable_symbols(::ArraySystem) = [:t]
SII.is_observed(sys::ArraySystem, x) =
  (s = _sym(x); s !== nothing && haskey(_observedIdx(sys), s) && first(_observedIdx(sys)[s]) !== :param)

"The position in p.values of the parameter `x` of an array model; `nothing` for another name."
function _parameterPosition(sys::ArraySystem, @nospecialize(x))::Union{Nothing, Int}
  local s::Union{Nothing, Symbol} = _sym(x)
  s === nothing && return nothing
  local entry::Union{Nothing, Tuple{Symbol, Int}} = get(_observedIdx(sys), s, nothing)
  return (entry === nothing || first(entry) !== :param) ? nothing : last(entry)
end
function SII.observed(sys::ArraySystem, x)
  local (kind, i) = _observedIdx(sys)[_sym(x)]
  local model = getfield(sys, :model)
  if kind === :alg
    #= the binding read in the latest world too: the module is newer than the caller =#
    return (u, p, t) -> (Base.@invokelatest model.algebraics(u, p, t))[i]
  end
  kind === :param && return (_, p, _) -> p.values[i]
  i in _equationDiscretes(model) && return (u, p, t) -> (Base.@invokelatest model.pointValues(u, p, t))[2][i]
  return (_, p, t) -> isempty(p.dlog) ? NaN : p.dlog[_dlogIndex(p.dlog, t, p.tend[1])][2][i]
end
SII.observed(sys::ArraySystem, x::ArrayVar) = invoke(SII.observed, Tuple{ArraySystem, Any}, sys, x)
SII.all_variable_symbols(sys::ArraySystem) =
  vcat(getfield(sys, :stateSyms), Symbol[s for (s, (kind, _)) in _observedIdx(sys) if kind !== :param])
SII.all_symbols(sys::ArraySystem) = vcat(SII.all_variable_symbols(sys), SII.parameter_symbols(sys), :t)
SII.default_values(::ArraySystem) = Dict()

"""
A relation of the model (MLS 8.5, OpenModelica's relationhysteresis, as the MTK path's
relationRefresh.jl): it keeps its value p.rel[k] between events and changes only in mode
(an event). zc <= 0 where it is true; its crossing function, into z when given, is shifted
by eps = H * (1 + max(|x|, |y|)) away from its value, so the root lands where the new value
is clear: a true relation stays true while zc <= eps, a false one becomes true at zc <= -eps, or at an exact zc = 0
where the relation holds (an operand that jumped onto its threshold at an event, `(if x > 0.5 then 5 else 0) >= 5.0`
or an opaque function's value: it stays there and never leaves the band; the MTK path's cluster relations take the
literal value at an exact zero the same way, `_update!`; a true relation is not turned off at an exact zero, which
would chatter). With H = 0 (initialization) it is evaluated literally.
"""
_finiteAbs(x) = (local v = abs(float(x)); v < 1.0e300 ? v : 0.0)   #= as Float64: abs(typemin(Int)) stays negative =#
@inline function _rel(z, p, mode::Bool, k::Int, x, y, op)
  local hyst::Vector{Float64} = p.hyst
  local scale::Float64 = 1 + max(_finiteAbs(x), _finiteAbs(y))
  local band::Float64 = length(hyst) > k ? @inbounds(hyst[k + 1]) : 1.0
  band == 1.0 || (band = _leaveHover!(p, k, x, y, op, hyst[1] * scale))
  return _relationAt(z, p, mode, k, x, y, op, hyst[1] == 0, hyst[1] * band * scale)
end

"""
    _coldRel(z, p, mode, k, x, y, op)

`_rel` as a call, for the functions of `ColdCode`: compiled once, in the package image. Inlined, each relation cost 1.2 ms of a
model's compilation (MSL CoupledClutches, 141 in its whens!: 182 ms, as calls 30 ms).
"""
@noinline _coldRel(z::CrossingOut, p, mode::Bool, k::Int, x, y, op::F) where {F} = _rel(z, p, mode, k, x, y, op)

"`_timeRel` as a call (`_coldRel`)."
@noinline _coldTimeRel(z::CrossingOut, p, mode::Bool, k::Int, x, y, op::F) where {F} = _timeRel(z, p, mode, k, x, y, op)

"The code `x` with its relations as calls (`_coldRel`)."
function _coldRelations(@nospecialize(x::Any))::Any
  x === _rel && return _coldRel
  x === _timeRel && return _coldTimeRel
  x isa Expr || return x
  return _exprOfArgs(x.head, Any[_coldRelations(y) for y in x.args])
end

"""
    _at(v, i), _put!(v, x, i)

`v[i]` and `v[i] = x` without a bounds check, in Julia's memory builtins: `@inbounds v[i]` keeps the check and its branches in Julia's code
until LLVM, 18 statements for 3.
"""
@inline _at(v::Vector{T}, i::Int) where {T} = Core.memoryrefget(Core.memoryrefnew(getfield(v, :ref), i, false), :not_atomic, false)
@inline _at(v::AbstractVector, i::Int) = @inbounds v[i]
@inline function _put!(v::Vector{T}, x, i::Int) where {T}
  Core.memoryrefset!(Core.memoryrefnew(getfield(v, :ref), i, false), convert(T, x)::T, :not_atomic, false)
  return x
end
@inline _put!(v::AbstractVector, x, i::Int) = (@inbounds v[i] = x; x)

"Whether `x` is a buffer of the generated functions: `a`, `u`, `du`, a loop's `res` and `y`, `p.values`, `p.d`, `p.dpre`, `p.aleft`, a block's `FIXED_PARTS`."
_isBuffer(@nospecialize(x::Any))::Bool = x isa Symbol ? x in (:a, :u, :du, :res, :y, FIXED_PARTS) :
  x isa Expr && x.head === :. && x.args[1] === :p && x.args[2] isa QuoteNode && (x.args[2]::QuoteNode).value in (:values, :d, :dpre, :aleft)

"Whether `x` is the code of one element of a buffer; a slice `a[4:6]` is not."
function _isBufferElement(@nospecialize(x::Any))::Bool
  (x isa Expr && x.head === :ref && length(x.args) == 2 && _isBuffer(x.args[1])) || return false
  local subscript::Any = x.args[2]
  return !(subscript === :(:) || (subscript isa Expr && subscript.head === :call && subscript.args[1] === :(:)))
end

"The code `x` with the reads and assignments of the buffers' elements by `_at` and `_put!`."
function _directAccess(@nospecialize(x::Any))::Any
  (x isa Expr && !isempty(x.args)) || return x
  if _isBufferElement(x.args[1]) && x.head === :(=)
    local target::Expr = x.args[1]
    return Expr(:call, _put!, target.args[1], _directAccess(x.args[2]), _directAccess(target.args[2]))
  elseif x.head in (:(=), :+=, :-=, :*=, :/=, :.=)
    #= another target (a tuple of elements, an element updated in place) as it is =#
    return Expr(x.head, x.args[1], _directAccess(x.args[2]))
  elseif _isBufferElement(x)
    return Expr(:call, _at, x.args[1], _directAccess(x.args[2]))
  end
  return _exprOfArgs(x.head, Any[_directAccess(y) for y in x.args])
end

"The generated functions over the model's buffers (`_directAccess`); a Modelica function's `a` or `y` is its own."
const _BUFFER_FUNCTIONS = r"^(RHS!|equations!|crossings!|invariants!|assertRows!|whens!|checkAsserts|assertCrossings!|BLOCK_\d+(_fixed)?!|LOOPRES_\d+!)(_chunk\d+|_compiled)?$"

"""
    moduleToEvaluate(code) -> Expr

The module code of an array model as it is evaluated: what makes its functions cheaper to compile and says the same. The relations in the
modules at level 0 (`ColdCode`, `StartCode`) are calls (`_coldRel`), the elements of the buffers read and assigned by `_at` and `_put!`
(not with `--check-bounds=yes`, which those would not heed). The model's code as kept, dumped and exported has neither.
"""
function moduleToEvaluate(code::Expr)::Expr
  return _evaluatedForm(code, Base.JLOptions().check_bounds != 1)
end

"Whether the cold functions of a module evaluated now run by their tapes (`withTapes`); the tests compare both."
const TAPES = Base.RefValue{Bool}(true)

"`moduleToEvaluate` of a part of the code; `direct`: the buffers by `_at` and `_put!`."
function _evaluatedForm(@nospecialize(x::Any), direct::Bool)::Any
  x isa Expr || return x
  if x.head === :module && x.args[2] === :ColdCode && TAPES[]
    x = withTapes(x)
  end
  if x.head === :function
    return direct && occursin(_BUFFER_FUNCTIONS, String(_functionName(x))) ? Expr(:function, x.args[1], _directAccess(x.args[2])) : x
  end
  local form::Expr = _exprOfArgs(x.head, Any[_evaluatedForm(y, direct) for y in x.args])
  return x.head === :module && x.args[2] in (:ColdCode, :StartCode) ? _coldRelations(form) : form
end

"""
The band of a relation's hysteresis, relative to H, where it hovers on its boundary: an event iteration in which it
switched back and forth and no combination of the relations gave itself back (`_hover!`).
"""
const _HOVER_BAND = 1.0e4

"""
    _hover!(p, slots) -> Bool

The relations `slots` hover: their hysteresis band `_HOVER_BAND` times H, so that each keeps its value until its
crossing function leaves the band (`_leaveHover!`). The array path's form of the scalarized path's `_hover!`
(discreteClusters.jl). Buildings VDI6007 TestCase11: MSL Hysteresis `u > uHigh` (uHigh = 1e-7) on a PI output that a
switch of the hysteresis' own output moves from 2.2e-7 (heating) to -1.19e-7 (cooling, below uLow = -1e-7): no
combination settles. Whether any band changed (none where H is 0 or they hover already).
"""
function _hover!(p, slots::Vector{Int})::Bool
  local hyst::Vector{Float64} = p.hyst
  local changed::Bool = false
  for k::Int in slots
    (hyst[1] > 0 && length(hyst) > k && hyst[k + 1] == 1.0) || continue
    hyst[k + 1] = _HOVER_BAND
    changed = true
  end
  return changed
end

"""
The band of hovering relation `k` (`_hover!`): H again (1) where its crossing function is past the whole band on its
own side (`Hs`: H scaled by its operands), as the scalarized path's `_shiftCrossings!`.
"""
@noinline function _leaveHover!(p, k::Int, x, y, op, Hs::Float64)::Float64
  local zc = (op === (>) || op === (>=)) ? float(y) - float(x) : float(x) - float(y)
  (p.rel[k] ? -zc : zc) > _HOVER_BAND * Hs || return p.hyst[k + 1]
  p.hyst[k + 1] = 1.0
  return 1.0
end

"""
A relation of `time` and an expression that changes only at events (`time > 0.6`, `time < T0 + Trising` with T0
discrete: `_isTimeRelation`): a time event at its exact time, as OpenModelica takes it, its hysteresis only the
floating-point resolution of its operands (none at the initialization): of their size, not of a second, which is
0.4 % of a pulse of 0.5 ps.
"""
@inline _timeRel(z, p, mode::Bool, k::Int, x, y, op) =
  _relationAt(z, p, mode, k, x, y, op, p.hyst[1] == 0,
              8 * eps(Float64) * max(_finiteAbs(x), _finiteAbs(y), floatmin(Float64)))

"""
A relation of continuous values in an initial algorithm (a lifted cluster's initial arm, `Op(:startRelation)`):
literal (MLS 8.5); on its boundary to rounding the exact tie's value, a non-strict relation true, a strict one false,
whichever side the initialization's solve left it on (the MTK path's `_tieLiteral`, the same bound). MSL RobotR3's
bearing friction: `initial() and w_relfric < 0` at w = -5e-32 started it Backward; omc: Stuck.
"""
@inline function _startRelation(x, y, op)::Bool
  local zc::Float64 = float(x) - float(y)
  abs(zc) <= 1.0e-12 * max(_finiteAbs(x), _finiteAbs(y), 1.0) && return op === (<=) || op === (>=)
  return op(x, y)
end

"""
The crossing function `v` into `z`'s k-th entry: not inlined, so that a relation's code checks `_noCrossings` only and
holds no copy of the write per type of `z.z`.
"""
@noinline function _setCrossing!(z::CrossingOut, k::Int, v::Float64)::Nothing
  local w::CrossingTarget = z.z
  w === nothing || (w[k] = v)
  return nothing
end

"A relation of the hysteresis `band`, evaluated literally where `literal` (`_rel`, `_timeRel`)."
@inline function _relationAt(z::CrossingOut, p, mode::Bool, k::Int, x, y, op, literal::Bool, band::Float64)
  #= as Float64: the difference of two native Integers (an opaque function's result) wraps around beyond 2^63 =#
  local zc = (op === (>) || op === (>=)) ? float(y) - float(x) : float(x) - float(y)
  local old = p.rel[k]
  local eps = literal ? 0.0 : band
  _noCrossings(z) || _setCrossing!(z, k, Float64(old ? zc - eps : zc + eps))
  mode && (p.rel[k] = literal ? op(x, y) : old ? zc <= eps : (zc <= -eps || (zc == 0 && op(x, y))))
  return p.rel[k]
end

"""
An event-generating function (integer, floor, ceil, div, mod, rem; MLS 3.7.2): its value
v = floor/ceil/trunc(q) changes only at events (in mode), and there it is literal, as
OpenModelica's `_event_floor` at a discrete call. Two crossing functions bound the interval
that keeps v, widened by the hysteresis eps: z[k] crosses where q passes its upper end,
z[k + 1] its lower end. The value kept within eps past the interval's end at an event
(another relation's) was stale where that relation read it: `DNTime > 24` of `DNTime =
mod(time, 24)`, `if DNTime > 24 then DNTime = 0` switched back and forth at t = 24 (its
crossing comes 2e-6 before the mod's: PersonalityAspects).
"""
_evInterval(kind::Symbol, v) = kind === :floor ? (v, v + 1) : kind === :ceil ? (v - 1, v) :
                               v > 0 ? (v, v + 1) : v < 0 ? (v - 1, v) : (-1.0, 1.0)
@inline function _evfn(z::CrossingOut, p, mode::Bool, k::Int, kind::Symbol, q)
  local v = p.evv[k]
  local eps = p.hyst[1] * (1 + _finiteAbs(q))
  local (lo, hi) = _evInterval(kind, v)
  if mode
    local literal::Float64 = Float64(kind === :floor ? floor(q) : kind === :ceil ? ceil(q) : trunc(q))
    if literal != v
      v = p.evv[k] = literal
      (lo, hi) = _evInterval(kind, v)
    end
  end
  if !_noCrossings(z)
    _setCrossing!(z, k, Float64(q - hi - eps))
    _setCrossing!(z, k + 1, Float64(q - lo + eps))
  end
  return v
end

#= true (the default): the array path takes events (relations with OpenModelica's hysteresis,
   when, sample, initial(), event iteration in sweeps), asserts and initialization too. false:
   continuous models only (no events, asserts, initial equations or fixed starts on non-states);
   the others go to OMBackend's ModelingToolkit path. =#
const FULL = Base.Ref(true)

#= Sizes of the last generated model (classes, instances, batches = loops, ...), for diagnostics. =#
const LAST_STATS = Base.Ref{Any}(nothing)

"""
    ModelicaSubscriptError(name, index, size)

A subscript computed from variable values that is outside its dimension. The generated functions run under
`@inbounds`: such subscripts are checked (`_checkedSubscript`, `_checkedIndex`, `_checkedAssign!`). An error of the
model, not of a step (it is not one of `_RHS_STEP_ERRORS`).
"""
struct ModelicaSubscriptError <: Exception
  name::String
  index::Int
  size::Int
end

Base.showerror(io::IO, e::ModelicaSubscriptError) =
  print(io, "ModelicaSubscriptError: subscript ", e.index, " of ", e.name, " is outside 1:", e.size)

@noinline _subscriptError(i::Int, n::Int, name::String) = throw(ModelicaSubscriptError(name, i, n))

@noinline function _indexError(a::AbstractArray, i::Tuple)
  local k::Int = something(findfirst(d::Int -> !(1 <= i[d] <= size(a, d)), 1:length(i)), 1)
  throw(ModelicaSubscriptError(string("an array of size ", size(a)), Int(i[k]), size(a, k)))
end

"The subscript `i` of a dimension of size `n` of the variable `name`, checked."
@inline function _checkedSubscript(i::Integer, n::Int, name::String)::Int
  (1 <= i <= n) || _subscriptError(Int(i), n, name)
  return Int(i)
end

"`a[i...]` with subscripts computed from variable values, checked."
@inline function _checkedIndex(a::AbstractArray, i::Vararg{Integer, N}) where {N}
  checkbounds(Bool, a, i...) || _indexError(a, i)
  return @inbounds a[i...]
end

"`t[i]` of a literal tuple (an enumeration's literal names, `String(e)`) by a subscript computed from variable values, checked."
@inline function _checkedIndex(t::Tuple, i::Integer)
  (1 <= i <= length(t)) || _subscriptError(Int(i), length(t), "the literals of an enumeration")
  return @inbounds t[i]
end

"""
A subscript computed as a Real (`mod`, `div` and `integer()` are lowered by floor/trunc, a Float64; Buildings' CDL
CalendarTime and the occupancy predictors read `days[mod(i, n) + 1]`): its Int. A value that is no integer (NaN, a
fraction) is an error.
"""
@inline _intSubscript(x::Real)::Int = isinteger(x) ? Int(x) : _nonIntegerSubscript(x)
@noinline _nonIntegerSubscript(x::Real) = throw(ArgumentError("a subscript of value $(x), not an integer"))
@inline _checkedSubscript(i::Real, n::Int, name::String)::Int = _checkedSubscript(_intSubscript(i), n, name)
@inline _checkedIndex(a::AbstractArray, i::Vararg{Real, N}) where {N} = _checkedIndex(a, map(_intSubscript, i)...)
@inline _checkedIndex(t::Tuple, i::Real) = _checkedIndex(t, _intSubscript(i))
@inline _checkedAssign!(a::AbstractArray, v, i::Vararg{Real, N}) where {N} = _checkedAssign!(a, v, map(_intSubscript, i)...)

"`a[i...] = v` with subscripts computed from variable values, checked."
@inline function _checkedAssign!(a::AbstractArray, v, i::Vararg{Integer, N}) where {N}
  checkbounds(Bool, a, i...) || _indexError(a, i)
  @inbounds a[i...] = v
  return v
end

"""
String(...) of Modelica, as the MTK path formats it (resolved when called: that module
may load after this one)
"""
_modelicaString(args...) = _OMBACKEND.CodeGeneration.AlgorithmicCodeGeneration.modelica_String(args...)

"""
The first sample slot of when wi: the slots are numbered when by when, instance by instance.
"""
_whenSampleBase(g::Gen, wi::Int) = sum((g.whens[k].nsample * size(g.whens[k].domain, 2) for k in 1:(wi - 1)); init = 0)

"""
Expression nodes per function that the generated module's large functions are split into (`_splitStatements`).
"""
const CHUNK_NODES = Base.RefValue(10_000)

"""
The size of the parts of the functions not in the solver's steps (`ColdCode`: equations!, invariants!, assertRows!),
compiled at LLVM level 0, where inference is most of their compile.
"""
const COLD_CHUNK_NODES = Base.RefValue(5_000)

"The number of expression nodes of `x`."
_nodeCount(x)::Int = x isa Expr ? (x.head === :loopinfo ? 0 : 1 + sum(_nodeCount, x.args; init = 0)) : 1

"Every symbol in `x`, into `out`."
function _symbolsIn!(out::Set{Symbol}, @nospecialize(x::Any))::Set{Symbol}
  if x isa Symbol
    push!(out, x)
  elseif x isa Expr
    foreach(a -> _symbolsIn!(out, a), x.args)
  end
  return out
end

"The name a generated `local` declares (`local x = e`, `local x::T = e`)."
function _localName(l::Expr)::Symbol
  local x::Any = l.args[1]
  x isa Expr && x.head === :(=) && (x = x.args[1])
  x isa Expr && x.head === :(::) && (x = x.args[1])
  return x
end

"The declarations of `paramLocals` (the parameter views, `local x = p.<field>`) whose names `code` reads."
function _usedLocals(paramLocals::Vector{Any}, code::Union{Expr, Symbol})::Vector{Any}
  local used::Set{Symbol} = _symbolsIn!(Set{Symbol}(), code)
  return Any[l for l in paramLocals if _localName(l) in used]
end

"Whether `x` is the code of a class of one column (`_oneColumn`, `_loopCode`): a `let` without bindings."
_isOneColumn(@nospecialize(x::Any))::Bool =
  x isa Expr && x.head === :let && x.args[1] isa Expr && (x.args[1]::Expr).head === :block && isempty((x.args[1]::Expr).args)

"Whether `x` is the loop of a class over its columns (`_loopCode`): `for _k in ...` or `for _c in ...`."
function _isColumnLoop(@nospecialize(x::Any))::Bool
  x isa Expr && x.head === :for || return false
  local spec::Any = (x::Expr).args[1]
  return spec isa Expr && spec.head === :(=) && (spec.args[1] === :_k || spec.args[1] === :_c)
end

"Whether `_rollRuns` takes `x` into a run: a class of one column or a class's loop over its columns."
_isRollable(@nospecialize(x::Any))::Bool = _isOneColumn(x) || _isColumnLoop(x)

"The code of `x` a run repeats: a one-column class's body, a column loop whole."
_rollCode(x::Expr)::Expr = x.head === :let ? x.args[2] : x

"Whether `x` is the operator of a subscript's integer arithmetic."
_isIndexArithmetic(x::Expr)::Bool = x.head === :call && length(x.args) >= 2 && x.args[1] in (:+, :-, :*)

"""
Whether `x` is a call of a relation (`_rel`, `_timeRel`): its number (the call's fourth argument, the relation's slot in
p.rel and in the crossing functions) varies in a run as a subscript's.
"""
_isRelationCall(x::Expr)::Bool = x.head === :call && length(x.args) == 8 && (x.args[1] === _rel || x.args[1] === _timeRel)

"Whether `x` is a comparison of two operands (`i == 3`): an integer literal operand of it varies in a run as a subscript's."
_isComparison(x::Expr)::Bool =
  x.head === :call && length(x.args) == 3 && x.args[1] in (:(==), :(!=), :<, :<=, :>, :>=)

"""
    _indexShape!(ints, x, inIndex) -> shape

The shape of the code `x`: the integer literals of its subscripts (`a[2569]`, `P[1, 2]`, `a[13821 + (_col - 1)]`, the
operands of their `+`, `-`, `*`), the entries of a column loop's table of slot values (`M[k, _c]`, `_tableRead`;
the table's size stays in the shape), the integer literal operands of its comparisons (`i == 3`: the element an
assignment at a computed subscript selects) and of its relations' numbers (`_isRelationCall`) replaced by `:_INT` and pushed to `ints` in order, line numbers dropped.
Other literals (an exponent, a function's argument) stay in the shape: their values decide the code's types or methods.
"""
function _indexShape!(ints::Vector{Int}, @nospecialize(x::Any), inIndex::Bool)::Any
  inIndex && x isa Int && (push!(ints, x); return :_INT)
  x isa Expr || return x
  local n::Int = length(x.args)
  local args::Vector{Any} = Vector{Any}(undef, n)
  if x.head === :ref
    if x.args[1] isa Matrix{Int}
      #= a column loop's table of slot values (`_loopCode`): its entries as literals =#
      local table::Matrix{Int} = x.args[1]
      append!(ints, vec(table))
      args[1] = (:_TABLE, size(table))
    else
      args[1] = _indexShape!(ints, x.args[1], false)
    end
    for j::Int in 2:n; args[j] = _indexShape!(ints, x.args[j], true); end
  elseif inIndex && _isIndexArithmetic(x)
    args[1] = x.args[1]
    for j::Int in 2:n; args[j] = _indexShape!(ints, x.args[j], true); end
  elseif _isComparison(x)
    args[1] = x.args[1]
    for j::Int in 2:n; args[j] = _indexShape!(ints, x.args[j], x.args[j] isa Int); end
  elseif _isRelationCall(x)
    for j::Int in 1:n; args[j] = _indexShape!(ints, x.args[j], j == 5); end
  else
    local kept::Int = 0
    for y in x.args
      y isa LineNumberNode && continue
      kept += 1
      args[kept] = _indexShape!(ints, y, false)
    end
    resize!(args, kept)
  end
  return _exprOfArgs(x.head, args)
end

"""
    _withIndexInts(x, subs, at, inIndex)

`x` with its subscripts' integer literals (in `_indexShape!`'s order) replaced by `subs`; `at` counts them.
"""
function _withIndexInts(@nospecialize(x::Any), subs::Vector{Any}, at::Base.RefValue{Int}, inIndex::Bool)::Any
  inIndex && x isa Int && return subs[at[] += 1]
  x isa Expr || return x
  if x.head === :ref
    if x.args[1] isa Matrix{Int}
      local table::Matrix{Int} = x.args[1]
      local entries::Vector{Any} = subs[(at[] + 1):(at[] + length(table))]
      at[] += length(table)
      return _tableRead(table, entries, Any[_withIndexInts(y, subs, at, true) for y in @view x.args[2:end]])
    end
  end
  local n::Int = length(x.args)
  local args::Vector{Any} = Vector{Any}(undef, n)
  if x.head === :ref
    args[1] = _withIndexInts(x.args[1], subs, at, false)
    for j::Int in 2:n; args[j] = _withIndexInts(x.args[j], subs, at, true); end
  elseif inIndex && _isIndexArithmetic(x)
    args[1] = x.args[1]
    for j::Int in 2:n; args[j] = _withIndexInts(x.args[j], subs, at, true); end
  elseif _isComparison(x)
    args[1] = x.args[1]
    for j::Int in 2:n; args[j] = _withIndexInts(x.args[j], subs, at, x.args[j] isa Int); end
  else
    local relation::Bool = _isRelationCall(x)
    for j::Int in 1:n; args[j] = _withIndexInts(x.args[j], subs, at, relation && j == 5); end
  end
  return _exprOfArgs(x.head, args)
end

"""
    _tableRead(table, entries, subscripts) -> code

A column loop's table of slot values (`M[k, _c]`, `_loopCode`) in a run's loop (`_runLoop`), read at `subscripts`.
`entries`: the table's entries as the run gives them, column-major. All literals: the table. Each a literal or affine
in the run's counter (`a + b * counter`): `A[k, _c] + B[k, _c] * counter`. Otherwise (an entry read from a run's
table, `[...][counter + 1]`): one table per repetition, `T[k, _c, counter + 1]`. MSL EngineV6's torn block computes
each cylinder's cut torques in the order 2, 3, 1, with the tables `[4 4 4; 2 3 1; 11 12 10]`, then
`[3 3 3; 2 3 1; 8 9 7]`; before, each cylinder's loop had a shape of its own.
"""
function _tableRead(table::Matrix{Int}, entries::Vector{Any}, subscripts::Vector{Any})::Any
  all(e -> e isa Int, entries) && return Expr(:ref, reshape(Int[e for e in entries], size(table)), subscripts...)
  local base::Vector{Int} = zeros(Int, length(entries)); local step::Vector{Int} = zeros(Int, length(entries))
  local counter::Union{Nothing, Symbol} = nothing
  local reps::Int = 0
  local tables::Vector{Union{Nothing, Vector{Int}}} = Union{Nothing, Vector{Int}}[nothing for _ in entries]
  for (k, e) in enumerate(entries)
    if e isa Int
      base[k] = e
    elseif e isa Expr && e.head === :call && e.args[1] === :+ && e.args[2] isa Int && e.args[3] isa Expr &&
           (e.args[3]::Expr).args[1] === :* && (e.args[3]::Expr).args[2] isa Int
      base[k] = e.args[2]
      step[k] = (e.args[3]::Expr).args[2]
      counter = (e.args[3]::Expr).args[3]
    else
      #= `[v...][counter + 1]` =#
      local values::Vector{Int} = (e::Expr).args[1]
      tables[k] = values
      reps = length(values)
      counter = ((e::Expr).args[2]::Expr).args[2]
    end
  end
  if reps == 0
    return :($(Expr(:ref, reshape(base, size(table)), subscripts...)) +
             $(Expr(:ref, reshape(step, size(table)), subscripts...)) * $counter)
  end
  local all3::Array{Int, 3} = Array{Int, 3}(undef, size(table, 1), size(table, 2), reps)
  for r in 1:reps, k in eachindex(entries)
    local (i::Int, j::Int) = Tuple(CartesianIndices(table)[k])
    all3[i, j, r] = tables[k] === nothing ? base[k] + step[k] * (r - 1) : tables[k][r]
  end
  return Expr(:ref, all3, subscripts..., :($counter + 1))
end

"""
An integer index expression as `constant + sum(coefficient * symbol)` (`_affineForm`): the symbols in their order.
"""
struct AffineForm
  constant::Int
  terms::Vector{Pair{Symbol, Int}}
end

"`f` plus `k * g`."
function _addForm(f::AffineForm, g::AffineForm, k::Int)::AffineForm
  local n::Int = length(f.terms)
  local terms::Vector{Pair{Symbol, Int}} = Vector{Pair{Symbol, Int}}(undef, n + length(g.terms))
  copyto!(terms, f.terms)
  for (s::Symbol, c::Int) in g.terms
    local at::Int = 0
    for j::Int in 1:n
      first(terms[j]) === s && (at = j; break)
    end
    if at == 0
      n += 1
      terms[n] = s => k * c
    else
      terms[at] = s => last(terms[at]) + k * c
    end
  end
  return AffineForm(f.constant + k * g.constant, resize!(terms, n))
end

"""
    _affineForm(x) -> (affine, form)

Whether the index code `x` is integer literals and symbols under `+`, `-` and `*` (a product of at most one
non-constant factor), and if so its `AffineForm`.
"""
function _affineForm(@nospecialize(x::Any))::Tuple{Bool, AffineForm}
  x isa Int && return (true, AffineForm(x, Pair{Symbol, Int}[]))
  x isa Symbol && return (true, AffineForm(0, Pair{Symbol, Int}[x => 1]))
  local none::AffineForm = AffineForm(0, Pair{Symbol, Int}[])
  (x isa Expr && _isIndexArithmetic(x)) || return (false, none)
  local args::Vector{Any} = (x::Expr).args
  local op::Any = args[1]
  if op === :+ || (op === :- && length(args) <= 3)
    local form::AffineForm = none
    for j::Int in 2:length(args)
      local (ok::Bool, g::AffineForm) = _affineForm(args[j])
      ok || return (false, none)
      form = _addForm(form, g, op === :- && (j == 3 || length(args) == 2) ? -1 : 1)
    end
    return (true, form)
  elseif op === :*
    local scale::Int = 1
    local varying::AffineForm = none
    local seen::Bool = false
    for j::Int in 2:length(args)
      local (ok::Bool, g::AffineForm) = _affineForm(args[j])
      ok || return (false, none)
      if isempty(g.terms)
        scale *= g.constant
      elseif seen
        return (false, none)
      else
        (seen, varying) = (true, g)
      end
    end
    return (true, seen ? _addForm(none, varying, scale) : AffineForm(scale, Pair{Symbol, Int}[]))
  end
  return (false, none)
end

"The code of `f`: the constant first (left out when 0), then `symbol` or `k * symbol` per term (none for `k == 0`)."
function _formCode(f::AffineForm)::Any
  #= the arguments of the sum: `+`, the constant, a piece per term =#
  local args::Vector{Any} = Vector{Any}(undef, length(f.terms) + 2)
  args[1] = :+
  local n::Int = 1
  if f.constant != 0
    n += 1
    args[n] = f.constant
  end
  for (s::Symbol, k::Int) in f.terms
    k == 0 && continue
    n += 1
    args[n] = k == 1 ? s : :($k * $s)
  end
  n == 1 && return 0
  return n == 2 ? args[2] : _exprOfArgs(:call, resize!(args, n))
end

"""
    _foldIndices(x) -> x

`x` with each subscript that is affine in integer literals and symbols (`_affineForm`) written as its form (`_formCode`)
where that is smaller: `a[529 + (1 - 1) + (s1 - 1) * 3]` is `a[526 + 3 * s1]`. The same values (integer arithmetic).
"""
function _foldIndices(@nospecialize(x::Any))::Any
  x isa Expr || return x
  if x.head === :ref
    local args::Vector{Any} = Vector{Any}(undef, length(x.args))
    args[1] = _foldIndices(x.args[1])
    for j::Int in 2:length(x.args)
      local y::Any = x.args[j]
      local (ok::Bool, f::AffineForm) = _affineForm(y)
      local code::Any = ok ? _formCode(f) : _foldIndices(y)
      args[j] = ok && _nodeCount(code) >= _nodeCount(y) ? y : code
    end
    return _exprOfArgs(:ref, args)
  end
  return _exprOfArgs(x.head, Any[_foldIndices(y) for y in x.args])
end

"The most statements a group of `_rollRuns` has (the longest period of a run it finds)."
const ROLL_PERIOD = 8

"""
    _rollRuns(stmts; tables = true, regroup = true) -> stmts

Runs of classes of one column (`_isOneColumn`) and of classes' column loops (`_isColumnLoop`) as loops, in their order.
A run is a group of up to `ROLL_PERIOD` consecutive statements repeated at least twice, each repetition's code
differing from the first only in its subscripts' integer literals (`_indexShape!`). In the loop, a literal the same in
all repetitions stays; one that varies is affine in the loop's counter (`_run`; `_runCounter` for a run of loops over
`_run`) or read from a table of its values. Each
position takes the period that covers the most statements (`_bestRun`); a run whose loop would not be smaller stays as
it is.

Period 1: the rows of an array split into classes of one element each, or a class's loops over the instances of a
component (MSL EngineV6's cylinders) one per column of another index. Longer periods: a recurrence over a chain's
elements scheduled one column at a time (rodChain's torn block: three statements per mass, the literals advancing by
one).

The subscripts are folded first and in each loop (`_foldIndices`). The runs are taken in the statements' order and in
one with the statements of a shape next to each other where their dependencies allow (`_groupedOrder`), and the smaller
code kept: grouping can part a run of a longer period into runs too short to roll. `equations!`, `invariants!` and
`assertRows!` (`ColdCode`) roll with tables. The functions of the solver's steps (`RHS!`, the torn
blocks' `BLOCK_k!`) and the event search's `crossings!` take `tables = false`: only runs whose literals are all affine, as there a table's reads cost more
than the code saves; affine loops cost nothing there. `regroup = false`: in the statements' order only (a when-branch's
body, `_rollWhenBody`).
"""
function _rollRuns(given::Vector{Any}; tables::Bool = true, regroup::Bool = true)::Vector{Any}
  local stmts::Vector{Any} = Any[_foldIndices(s) for s in given]
  local n::Int = length(stmts)
  local ids::Vector{Int} = zeros(Int, n)
  local ints::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:n]
  local nodes::Vector{Int} = zeros(Int, n)
  local shapes::Dict{Any, Int} = Dict{Any, Int}()
  for i::Int in 1:n
    _isRollable(stmts[i]) || continue
    ids[i] = get!(shapes, _indexShape!(ints[i], _rollCode(stmts[i]::Expr), false), length(shapes) + 1)
    nodes[i] = _nodeCount(stmts[i])
  end
  local plain::Vector{Any} = _rolled(stmts, ids, ints, nodes, tables)
  regroup || return plain
  local order::Vector{Int} = _groupedOrder(stmts, ids)
  order == 1:n && return plain
  local grouped::Vector{Any} = _rolled(stmts[order], ids[order], ints[order], nodes[order], tables)
  return sum(_nodeCount, grouped; init = 0) < sum(_nodeCount, plain; init = 0) ? grouped : plain
end

"""
    _branchCallMemos(g, body, entries, b, wi) -> IdDict(call => local)

The calls of pure functions (`Op(:fcall)`, not in `g.impure`, no external object) that the assignments of branch `b` of
when-equation `wi` make more than once (equal by their key, `irKey`), each call object with the local that holds its
value from its first use on (`Op(:memo)`, `_withCallMemos`): where no entry of the branch assigns a variable the call
reads, its value is the same at each use. A tuple assignment in an algorithm's when is one assignment per target and
element (`Passes.tupleAssignElements`), each with the call: MSL RealFFT's `(info, abs, arg) := realFFT(buf, nf)`
called `realFFT` (7 ms) 803 times at the terminal event, 11.5 s of Rectifier6pulseFFT's 13 s. None in a branch with a
dynamic state set's switch (it writes the states). A call object's key is made once (a call shared by the elements'
assignments: one key of its 4000-element argument, not 803).
"""
function _branchCallMemos(g::Gen, body::Vector{Tuple{Symbol, Ref, IR}}, entries::Vector{Int}, b::Int,
                          wi::Int)::IdDict{Op, Symbol}
  local memos::IdDict{Op, Symbol} = IdDict{Op, Symbol}()
  local writes::Set{String} = Set{String}()
  local keyOf::IdDict{Op, String} = IdDict{Op, String}()
  local counts::Dict{String, Int} = Dict{String, Int}()
  local calls::Dict{String, Op} = Dict{String, Op}()
  for i::Int in entries
    local (kind::Symbol, target::Ref, value::IR) = body[i]
    kind === :switch && return memos
    kind === :call || push!(writes, target.name)
    (kind === :assign && !_callOfParameters(g, value)) || continue
    for c::Op in _pureCalls!(Op[], g, value)
      local k::String = get!(() -> SimCode.Domains.irKey(c), keyOf, c)
      counts[k] = get(counts, k, 0) + 1
      calls[k] = c
    end
  end
  local localOf::Dict{String, Symbol} = Dict{String, Symbol}()
  for k::String in sort!(collect(keys(counts)))
    counts[k] >= 2 || continue
    any(nm::String -> nm in writes, _irReadNames!(Set{String}(), calls[k])) && continue
    localOf[k] = Symbol("_call", wi, "_", b, "_", length(localOf) + 1)
  end
  for (c::Op, k::String) in keyOf
    haskey(localOf, k) && (memos[c] = localOf[k])
  end
  return memos
end

"""
    _branchOfEntries(starts, n) -> branches

For each of a when body's `n` entries, its branch: the last of `starts` (where each branch's body begins) at or before
it, as `findlast(st -> st <= i, starts)`, 0 for none. One sweep over the starts in their order of position.
"""
function _branchOfEntries(starts::Vector{Int}, n::Int)::Vector{Int}
  local out::Vector{Int} = zeros(Int, n)
  local order::Vector{Int} = sortperm(starts)
  local best::Int = 0
  local k::Int = 1
  for i::Int in 1:n
    while k <= length(order) && starts[order[k]] <= i
      best = max(best, order[k])
      k += 1
    end
    out[i] = best
  end
  return out
end

"The calls of pure functions in `x` (`_branchCallMemos`), through its operations' arguments, into `out`."
function _pureCalls!(out::Vector{Op}, g::Gen, x::IR)::Vector{Op}
  x isa Op || return out
  if x.op === :fcall && !(String((x.args[1]::Lit).v) in g.impure) && !_hasOp(x, :object)
    push!(out, x)
  end
  foreach(a::IR -> _pureCalls!(out, g, a), x.args)
  return out
end

"""
`x` with the calls of `memos` (`_branchCallMemos`, the call objects of `x`) as `Op(:memo)` of their local, through its
operations' arguments; an operation without one is `x` itself.
"""
function _withCallMemos(x::IR, memos::IdDict{Op, Symbol})::IR
  (isempty(memos) || !(x isa Op)) && return x
  if x.op === :fcall
    local m::Union{Nothing, Symbol} = get(memos, x, nothing)
    m === nothing || return Op(:memo, IR[Lit(m), x])
  end
  local args::Vector{IR} = IR[_withCallMemos(a, memos) for a in x.args]
  return all(k::Int -> args[k] === x.args[k], eachindex(args)) ? x : Op(x.op, args)
end

"The names of the variables `x` reads, into `out`: not through pre() (a body's assignment leaves a pre() value)."
function _irReadNames!(out::Set{String}, x::IR)::Set{String}
  if x isa Ref
    push!(out, x.name)
    foreach(s::IR -> _irReadNames!(out, s), x.subs)
  elseif x isa Pre
    foreach(s::IR -> _irReadNames!(out, s), x.ref.subs)
  elseif x isa Op
    foreach(a::IR -> _irReadNames!(out, a), x.args)
  elseif x isa Rel
    _irReadNames!(out, x.lhs)
    _irReadNames!(out, x.rhs)
  elseif x isa EvFn
    _irReadNames!(out, x.arg)
  end
  return out
end

"""
    _joinedRanges(deps, condRanges) -> ranges

The condition elements of the when classes `deps` (in increasing order; `condRanges[wj]`: class wj's first and last
element in p.wnew) as ranges `(lo, hi, name)`, a class's range joined with the next one's where they adjoin. `name`: the
class's number for one class (the hold's `_pend3`), the first and the last class's for several (`_pend3_9`).
"""
function _joinedRanges(deps::Vector{Int}, condRanges::Vector{Tuple{Int, Int}})::Vector{Tuple{Int, Int, String}}
  local out::Vector{Tuple{Int, Int, String}} = Tuple{Int, Int, String}[]
  local (first::Int, last::Int, lo::Int, hi::Int) = (0, 0, 0, 0)
  for wj::Int in deps
    local (l::Int, h::Int) = condRanges[wj]
    if first != 0 && l == hi + 1
      (last, hi) = (wj, h)
      continue
    end
    first != 0 && push!(out, (lo, hi, first == last ? string(first) : string(first, "_", last)))
    (first, last, lo, hi) = (wj, wj, l, h)
  end
  first != 0 && push!(out, (lo, hi, first == last ? string(first) : string(first, "_", last)))
  return out
end

"Kill switch of `_rollWhenBody`: false leaves a when-branch's body one statement per element."
const ROLL_WHEN_BODIES = Base.RefValue{Bool}(true)

"""
    _rollWhenBody(stmts) -> stmts

The statements of a when-branch's body with their runs as loops (`_rollRuns`), in their order (a body's statements
read what the ones before them assigned: not regrouped). An assignment to an element at a computed subscript
(`buf[iTick] := u`, MSL's RealFFT: one statement per element of `buf`, each with its element's number compared) and
an array a function returns assigned element by element are such runs.
"""
function _rollWhenBody(stmts::Vector{Any})::Vector{Any}
  (length(stmts) < 4 || !ROLL_WHEN_BODIES[]) && return stmts
  local rolled::Vector{Any} = _rollRuns(Any[Expr(:let, Expr(:block), s) for s in stmts]; regroup = false)
  return Any[_isOneColumn(s) ? (s::Expr).args[2] : s for s in rolled]
end

"The statements `stmts` with their runs as loops (`_bestRun`, `_runLoop`): `_rollRuns` in the statements' order."
function _rolled(stmts::Vector{Any}, ids::Vector{Int}, ints::Vector{Vector{Int}}, nodes::Vector{Int},
                 tables::Bool)::Vector{Any}
  local out::Vector{Any} = Vector{Any}(undef, length(stmts))
  local n::Int = 0
  local reps::Matrix{Int} = _runLengths(ids, ints, !tables)
  local i::Int = 1
  while i <= length(stmts)
    local (p::Int, r::Int) = _bestRun(nodes, ids, ints, reps, i)
    n += 1
    if p == 0
      out[n] = stmts[i]
      i += 1
    else
      out[n] = _foldIndices(_runLoop(stmts, ints, i, p, r))
      i += p * r
    end
  end
  return resize!(out, n)
end

"""
    _bestRun(nodes, ids, ints, reps, i) -> (period, repetitions)

The run `_rollRuns` takes at statement `i`: of the periods up to `ROLL_PERIOD`, the one whose run covers the most
statements (the shortest of equal ones), with at least two repetitions, a subscript literal, and a loop smaller than the
statements by at least 64 nodes. `nodes`: the statements' sizes; `ids`: their shapes (`0`: not rollable, `_isRollable`); `ints`:
their literals; `reps`: the repetitions of each period from each statement (`_runLengths`). `(0, 0)`: no run.
"""
function _bestRun(nodes::Vector{Int}, ids::Vector{Int}, ints::Vector{Vector{Int}}, reps::Matrix{Int}, i::Int)::Tuple{Int, Int}
  local best::Tuple{Int, Int} = (0, 0)
  ids[i] == 0 && return best
  for p::Int in 1:ROLL_PERIOD
    local r::Int = reps[p, i]
    (r >= 2 && p * r > best[1] * best[2]) || continue
    local size::Int = 0
    local literals::Int = 0
    for k::Int in 0:(p - 1)
      size += nodes[i + k]
      literals += length(ints[i + k])
    end
    (literals > 0 && (r - 1) * size >= 64) || continue
    best = (p, r)
  end
  return best
end

"""
    _runLengths(ids, ints, affine) -> reps

`reps[p, i]`: how often the `p` statements from `i` repeat in a row: the same shapes (`ids`, all one column), with
`affine` only as long as each of their literals stays affine in the repetition. In one pass from the end per period:
`c` repetitions after the first need each statement `j` of the first `c` periods to have its shape again at `j + p`
(`same`), and with `affine` each of the first `c - 1` periods' literals the same step to `j + p` as to `j + 2p`
(`step`): a run of `same` from `i` of length `s` gives `1 + s ÷ p` repetitions, one of `step` of length `a` at most
`2 + a ÷ p`.
"""
function _runLengths(ids::Vector{Int}, ints::Vector{Vector{Int}}, affine::Bool)::Matrix{Int}
  local n::Int = length(ids)
  local reps::Matrix{Int} = ones(Int, ROLL_PERIOD, n)
  local same::Vector{Int} = zeros(Int, n + 1)
  local step::Vector{Int} = zeros(Int, n + 1)
  for p::Int in 1:ROLL_PERIOD
    same[n + 1] = 0
    step[n + 1] = 0
    for j::Int in n:-1:1
      same[j] = (ids[j] != 0 && j + p <= n && ids[j + p] == ids[j]) ? same[j + 1] + 1 : 0
      affine || continue
      step[j] = (j + 2 * p <= n && _sameStep(ints[j], ints[j + p], ints[j + 2 * p])) ? step[j + 1] + 1 : 0
    end
    for i::Int in 1:n
      local r::Int = 1 + same[i] ÷ p
      reps[p, i] = affine ? min(r, 2 + step[i] ÷ p) : r
    end
  end
  return reps
end

"Whether the literals `c` continue `a` and `b` affinely: `c - b == b - a`, row by row."
function _sameStep(a::Vector{Int}, b::Vector{Int}, c::Vector{Int})::Bool
  length(a) == length(b) == length(c) || return false
  for row::Int in eachindex(a)
    c[row] - b[row] == b[row] - a[row] || return false
  end
  return true
end

"""
    _runLoop(stmts, ints, i, p, r) -> loop

The `r` repetitions of the `p` statements from `stmts[i]` as one loop over a counter (`_runCounter`; for `p > 1` each
statement in its own `let`, a column loop as it is): a literal that varies is `a + b * counter` if it is affine in the
repetition, else read from a table of its values.
"""
function _runLoop(stmts::Vector{Any}, ints::Vector{Vector{Int}}, i::Int, p::Int, r::Int)::Expr
  local counter::Symbol = _runCounter(stmts, i, p)
  local body::Vector{Any} = Vector{Any}(undef, p)
  for k::Int in 0:(p - 1)
    local first::Vector{Int} = ints[i + k]
    local subs::Vector{Any} = Vector{Any}(undef, length(first))
    for row::Int in eachindex(first)
      local a::Int = first[row]
      local b::Int = ints[i + k + p][row] - a
      local affine::Bool = true
      for c::Int in 2:(r - 1)
        if ints[i + k + c * p][row] != a + b * c
          affine = false
          break
        end
      end
      subs[row] = affine ? (b == 0 ? a : :($a + $b * $counter)) :
                  :($(Int[ints[i + k + c * p][row] for c::Int in 0:(r - 1)])[$counter + 1])
    end
    local code::Any = _withIndexInts(_rollCode(stmts[i + k]::Expr), subs, Base.RefValue{Int}(0), false)
    body[k + 1] = p == 1 || _isColumnLoop(code) ? code : Expr(:let, Expr(:block), code)
  end
  return Expr(:for, :($counter = 0:$(r - 1)), _exprOfArgs(:block, body))
end

"""
    _runCounter(stmts, i, p) -> Symbol

The counter of the loop `_runLoop` makes of the run of period `p` from `stmts[i]`: `_run`, or one level above the
deepest run counter the statements hold (`_run2`, `_run3`, ...). A run's statements can be runs' loops themselves: a
when-condition's elements rolled by `_rollWhenBody`, then the conditions of when-equations of one shape rolled in
`whens!` and `crossings!`. A loop over `_run` around one over `_run` read the outer run's literals at the inner
counter: past a table's end (MSL MultiBody Elementary.HeatLosses, three dynamic state sets of four candidates each:
element 4 of a table of 3), or other elements where they are affine.
"""
function _runCounter(stmts::Vector{Any}, i::Int, p::Int)::Symbol
  local level::Int = 0
  for k::Int in i:(i + p - 1)
    level = max(level, _runLevel(stmts[k]))
  end
  return level == 0 ? :_run : Symbol("_run", level + 1)
end

"The level of the deepest run counter in `x` (`_run`: 1, `_runN`: N), 0 for none."
function _runLevel(@nospecialize(x::Any))::Int
  if x isa Symbol
    x === :_run && return 1
    local s::String = String(x)
    (length(s) > 4 && startswith(s, "_run")) || return 0
    local n::Union{Nothing, Int} = tryparse(Int, SubString(s, 5))
    return n === nothing ? 0 : n
  end
  x isa Expr || return 0
  return maximum(_runLevel, x.args; init = 0)
end

"""
    _splitStatements(name, args, passed, paramLocals, stmts; fired, pure) -> (defs, stmts)

A generated function's statements (run under @inbounds) in functions of about `CHUNK_NODES` expression nodes each
(`name_chunk1`, ...), called in order, where they are at least twice that: Julia's compilation (mostly inference) of
one function grows faster than its size. `limit`: the size, `CHUNK_NODES` (10k) for the functions of the solver's
steps, `COLD_CHUNK_NODES` (5k) for the cold ones: smaller parts compile faster, and in the solver's steps cost
calls (MSL EngineV6: all at 5k, its solve 7 % slower). The statements write only to the arrays. Each part takes the function's arguments `args` and its locals `passed`, declares the parameter views
it reads (of `paramLocals`) and returns its `_fired` (an algorithm's when-statement fired), which the calls OR into
the caller's where it has one (`fired`). No definitions below the size. The calls of the pure functions `pure` each
part (or the whole) makes more than once with the same arguments made once (`_shareCalls`).
"""
function _splitStatements(name::Symbol, args::Vector{Symbol}, passed::Vector{Symbol}, paramLocals::Vector{Any},
                          stmts::Vector{Any}; fired::Bool, pure::Set{Symbol},
                          limit::Int = CHUNK_NODES[])::Tuple{Vector{Expr}, Vector{Any}}
  local counter::Base.RefValue{Int} = Base.RefValue{Int}(0)
  sum(_nodeCount, stmts; init = 0) < 2 * limit && return (Expr[], _shareCalls(stmts, pure, counter))
  local parts::Vector{Vector{Any}} = Vector{Any}[Any[]]
  local size::Int = 0
  for st in stmts
    push!(last(parts), st)
    size += _nodeCount(st)
    size >= limit || continue
    push!(parts, Any[])
    size = 0
  end
  isempty(last(parts)) && pop!(parts)
  local defs::Vector{Expr} = Expr[]
  local calls::Vector{Any} = Any[]
  for (k, whole) in enumerate(parts)
    local partName::Symbol = Symbol(name, "_chunk", k)
    local part::Vector{Any} = _shareCalls(whole, pure, counter)
    local views::Vector{Any} = _usedLocals(paramLocals, Expr(:block, part...))
    push!(defs, :(function $partName($(args...), $(passed...))
                    $(views...)
                    local _fired::Bool = false
                    @inbounds begin
                      $(part...)
                    end
                    return _fired
                  end))
    local call::Expr = :($partName($(args...), $(passed...)))
    push!(calls, fired ? :(_fired = $call || _fired) : call)
  end
  return (defs, calls)
end

"""
    ParameterPlaces

The array parameters' places in the flat parameter vector `p.values`, by symbol: the offset and the dimensions (column-major).
"""
const ParameterPlaces = Dict{Symbol, Tuple{Int, Vector{Int}}}

"""
    _flatParameters(x, places) -> x

The code `x` with the elements of array parameters at subscripts known in the generated code (`P_R[1, 2 + _k]`) read, or
assigned, in the flat vector (`p.values[1545 + 6 * _k]`). Through the parameter's local, `reshape(view(p.values, ...), 6, 3)`,
Julia inferred and inlined five methods per read, a quarter of a function's compilation (MSL EngineV6: RHS!_chunk1 267 ms
to 198 ms, as fast); and statements that differ in the parameter alone roll into one loop (`_rollRuns`). A parameter's
subscript that is no affine form of the counters stays a read of the local.
"""
function _flatParameters(@nospecialize(x::Any), places::ParameterPlaces)::Any
  x isa Expr || return x
  local args::Vector{Any} = Any[_flatParameters(y, places) for y in x.args]
  (x.head === :ref && args[1] isa Symbol && haskey(places, args[1])) || return _exprOfArgs(x.head, args)
  local (offset::Int, dims::Vector{Int}) = places[args[1]]
  length(args) == length(dims) + 1 || return _exprOfArgs(:ref, args)
  local place::AffineForm = AffineForm(offset + 1, Pair{Symbol, Int}[])
  local stride::Int = 1
  for (k::Int, n::Int) in enumerate(dims)
    local (affine::Bool, subscript::AffineForm) = _affineForm(args[k + 1])
    affine || return _exprOfArgs(:ref, args)
    place = _addForm(AffineForm(place.constant - stride, place.terms), subscript, stride)
    stride *= n
  end
  return Expr(:ref, :(p.values), _formCode(place))
end

"`_flatParameters` of each of `stmts`, in place."
_flatParameters!(stmts::Vector{Any}, places::ParameterPlaces)::Vector{Any} = map!(x -> _flatParameters(x, places), stmts, stmts)

"""
Whether `s` declares one of the parameter locals `names` (`local P_x = view(p.values, ...)`); not a declaration of
several (`local (x, y) = ...`).
"""
function _isParameterLocal(@nospecialize(s::Any), names::Set{Symbol})::Bool
  s isa Expr && s.head === :local || return false
  local x::Any = s.args[1]
  x isa Expr && x.head === :(=) && (x = x.args[1])
  x isa Expr && x.head === :(::) && (x = x.args[1])
  return x isa Symbol && x in names
end

"""
    _dropUnusedParameterLocals!(x, names) -> x

In each function `x` defines (at any depth), the declarations of the parameter locals `names` at the top of its body
that the rest of the function does not read. The generated functions declare them all (`paramLocals`), and Julia
infers each declaration (MSL EngineV6: 99 in each of 17 functions; a large loop's residual function had 2062 nodes,
most of them these).
"""
function _dropUnusedParameterLocals!(@nospecialize(x::Any), names::Set{Symbol})::Any
  x isa Expr || return x
  for a::Any in x.args
    _dropUnusedParameterLocals!(a, names)
  end
  if x.head === :function && length(x.args) == 2 && x.args[2] isa Expr && x.args[2].head === :block
    local body::Expr = x.args[2]
    local used::Set{Symbol} = Set{Symbol}()
    foreach(s::Any -> _isParameterLocal(s, names) || _symbolsIn!(used, s), body.args)
    filter!(s::Any -> !_isParameterLocal(s, names) || _localName(s) in used, body.args)
  end
  return x
end

"""
    _blocksFunction(n) -> Expr

The model's function `BLOCKS!(k, res, y, du, a, u, p, t, z, mode, fire)` over its `n` large algebraic loops: the
residual function of the `k`-th (`BLOCK_k!`), a branch per loop (`BlockResidual`). Nothing for a model without one.
"""
function _blocksFunction(n::Int)::Union{Nothing, Expr}
  n == 0 && return nothing
  local branches::Vector{Expr} = Expr[:(k == $j && return $(Symbol("BLOCK_", j, "!"))(res, y, du, a, u, p, t, z, mode, fire))
                                     for j in 1:n]
  return :(function BLOCKS!(k::Int, res, y, du, a, u, p, t, z, mode, fire)
             $(branches...)
             return nothing
           end)
end

"""
    _blockFunctions(k, code, unknowns, paramLocals, parameters, pure, realOutputs, sizes) -> defs

The residual function of the `k`-th large algebraic loop, `BLOCK_k!(res, y, du, a, u, p, t, z, mode, fire)`, of the
statements `code`, in parts where it is large (`_splitStatements`). What of it does not depend on the loop's unknowns, placed
at `unknowns`, is a function of its own, `BLOCK_k_fixed!(du, a, u, p, t)`, called by the first evaluation of a solve
(`_hoistFixed`; `_evaluatesFixed!`).
"""
function _blockFunctions(k::Int, code::Vector{Any}, unknowns::Vector{StateRead}, paramLocals::Vector{Any},
                         parameters::Dict{Symbol, Symbol}, pure::Set{Symbol},
                         realOutputs::Dict{Symbol, Vector{Bool}}, sizes::Dict{Symbol, Int})::Vector{Expr}
  local (fixed::Vector{Any}, rest::Vector{Any}, size::Int) =
    _hoistFixed(_rollRuns(code; tables = false), unknowns, parameters, pure, realOutputs, sizes)
  local name::Symbol = Symbol("BLOCK_", k, "!")
  local fixedName::Symbol = Symbol("BLOCK_", k, "_fixed!")
  local locals::Vector{Any} = isempty(fixed) ? paramLocals : Any[paramLocals; :(local $FIXED_PARTS = p.blocks[$k].fixed)]
  local (defs::Vector{Expr}, stmts::Vector{Any}) =
    _splitStatements(name, Symbol[:res, :y, :du, :a, :u, :p, :t, :z, :mode, :fire], Symbol[], locals, _shareSubexpressions(rest);
                     fired = false, pure)
  local first::Vector{Any} = Any[]
  if !isempty(fixed)
    local (fixedDefs::Vector{Expr}, fixedStmts::Vector{Any}) =
      _splitStatements(fixedName, Symbol[:du, :a, :u, :p, :t], Symbol[], locals, _shareSubexpressions(fixed); fired = false, pure)
    append!(defs, fixedDefs)
    push!(defs, :(function $fixedName(du, a, u, p, t)
                    $(_usedLocals(locals, Expr(:block, fixedStmts...))...)
                    @inbounds begin
                      $(fixedStmts...)
                    end
                    return nothing
                  end))
    push!(first, :(if $(_evaluatesFixed!)(p.blocks[$k], $size)
                     $fixedName(du, a, u, p, t)
                     p.blocks[$k].hasFixed = p.blocks[$k].solving
                   end))
  end
  push!(defs, :(function $name(res, y, du, a, u, p, t, z, mode, fire)
                  $(first...)
                  $(_usedLocals(locals, Expr(:block, stmts...))...)
                  @inbounds begin
                    $(stmts...)
                  end
                  return nothing
                end))
  return defs
end

"The name of a part `_splitStatements` defines (`function name(args...) ... end`)."
_definedName(def::Expr)::Symbol = def.args[1].args[1]::Symbol

"""
    keptInvariants!(a, p, ranges) -> Bool

The time-invariant algebraic values of the run (`keepInvariants!`) into `a`, at their places `ranges`; false before the
initialization is over (the parameters it computes can change them): they are computed then (`invariants!`). They read
parameters only, and equations! computed them at each saved point, event iteration and step check (MSL MultiBody's
frames, the media's constants of a Fluid model: more code than its right-hand side).
"""
function keptInvariants!(a::AbstractVector, p::ArrayModelParameters, ranges::Vector{UnitRange{Int}})::Bool
  local kept::Vector{Float64} = p.state.invariantValues
  isempty(kept) && return false
  for r::UnitRange{Int} in ranges
    copyto!(a, first(r), kept, first(r), length(r))
  end
  return true
end

"The sorted places `slots` as ranges."
function _slotRanges(slots::Vector{Int})::Vector{UnitRange{Int}}
  local out::Vector{UnitRange{Int}} = UnitRange{Int}[]
  for k::Int in slots
    (!isempty(out) && last(out[end]) == k - 1) ? (out[end] = first(out[end]):k) : push!(out, k:k)
  end
  return out
end

"The time-invariant values, computed by the model's `invariants!`, into the right-hand side's buffer and kept for the run."
function keepInvariants!(@nospecialize(invariants!::Function), p::ArrayModelParameters)::Nothing
  invariants!(p.abuf, p)
  p.state.invariantValues = copy(p.abuf)
  return nothing
end

"""
    importParentNames!(m, own)

Imports into the model module's submodule `m` (`ColdCode`, `StartCode`) the names its parent defines or imports so far (the
generated functions, the constants, the drivers' bindings), except `own`, the functions `m` defines. Called first in
`m`, so that what `m`'s functions call resolves as in the parent.
"""
function importParentNames!(m::Module, own::Vector{Symbol})::Nothing
  local parent::Module = parentmodule(m)
  for n::Symbol in names(parent; all = true, imported = true)
    (n in own || n === nameof(m) || n === nameof(parent) || n === :eval || n === :include ||
     startswith(String(n), "#")) && continue
    Core.eval(m, Expr(:import, Expr(:., :., :., n)))
  end
  return nothing
end

#= ---------------------------------------------------------------- delay() =#

"Whether events alone change the argument of the delay() call `site` (`held`: `_heldAlgebraics` with `discretes`)."
_heldArgument(g::Gen, site::DelaySite, held::Set{String})::Bool =
  _jcKind(g, site.value, held) == _JC_CONST && !_readsUnheldDiscrete(g, site.value, held)

"""
    _delayRecords(g, held) -> Tuple{Vector{Any}, Int}

The code that takes the present values of the delay() calls' arguments and delay times (`Gen.delays`), each call
over its class's domain, into the run's delay state (`_now`, `_times` at the call's base plus the column; `_held` for an
argument that events alone change, `_heldArgument`), and the number of histories. Run after the equations (`delayNow!`): the arguments are read where the equations left them.
"""
function _delayRecords(g::Gen, held::Set{String})::Tuple{Vector{Any}, Int}
  local body::Vector{Any} = Any[]
  local total::Int = 0
  for site::DelaySite in g.delays
    local n::Int = size(site.domain, 2)
    local record::Expr = quote
      _now[$(site.base) + _col] = Float64($(jl(g, site.value)))
      _times[$(site.base) + _col] = Float64($(jl(g, site.time)))
    end
    _heldArgument(g, site, held) && push!(record.args, :(_held[$(site.base) + _col] = true))
    push!(body, site.nslots == 0 ? _oneColumn(record) :
                                   _loopCode(site.nslots, site.domain, collect(1:n), record))
    total = site.base + n
  end
  return (body, total)
end

#= ---------------------------------------------------------------- initialization =#

"Whether `x = value` is `der(x) = 0` (the derivative of a state, or of another variable by its name, `\$DER.x`)."
_isSteady(x::IR, value::IR)::Bool =
  x isa Ref && (x.der || startswith(x.name, "\$DER.")) && value isa Lit && value.v isa Real && iszero(value.v)

"""
    _initialResiduals(g) -> Tuple{Vector{Any}, Int}

The residual code of the initial equations' instances (`res[k] = lhs - rhs`, by class in their order, then by column:
the rows of the causal level's `InitialMatching`) and their number.
"""
function _initialResiduals(g::Gen)::Tuple{Vector{Any}, Int}
  local body::Vector{Any} = Vector{Any}(undef, length(g.initClasses))
  local base::Int = 0
  for (k::Int, c::EqClass) in enumerate(g.initClasses)
    g.relBase = 0; g.relCount = 0
    local assign::Expr = :(res[$base + _col] = $(jl(g, c.lhs)) - $(jl(g, c.rhs)))
    body[k] = c.nslots == 0 ? _oneColumn(assign) : _loopCode(c.nslots, c.domain, collect(1:size(c.domain, 2)), assign)
    base += size(c.domain, 2)
  end
  return (body, base)
end

#= ---------------------------------------------------------------- loop families =#

"""
    _unknownLabel(g, id) -> String

The unknown `id` (a state's derivative up to `g.nStates`, an algebraic element after) by its variable and its element's
linear index (`der(x)[2]`, `y[5]`), for traces.
"""
function _unknownLabel(g::Gen, id::Int)::String
  local state::Bool = id <= g.nStates
  local k::Int = state ? id : id - g.nStates
  for (name::String, info::VarInfo) in g.vars
    (info.kind == (state ? :state : :alg) && info.offset < k <= info.offset + prod(info.dims; init = 1)) || continue
    local element::String = isempty(info.dims) ? "" : string("[", k - info.offset, "]")
    return state ? string("der(", name, ")", element) : string(name, element)
  end
  return string(state ? "state#" : "alg#", k)
end

"""
    AlgorithmTables(outs, dOuts, relBases, condBases)

The algorithms of an array model for their code (`_algorithmCode`): per algorithm and instance the algebraic
positions (`outs`) and the discrete buffer positions (`dOuts`) it assigns, per algorithm the offsets of its relations
and of its when-conditions.
"""
struct AlgorithmTables
  outs::Vector{Vector{Vector{Int}}}
  dOuts::Vector{Vector{Vector{Int}}}
  relBases::Vector{Int}
  condBases::Vector{Int}
end

"""
    _familyUnknownPositions(template) -> Vector{Int}

The positions of a loop family's template (`LoopBlocks.families`) whose unknowns its Newton solve iterates: its
equations'. An algorithm's outputs are computed from them (`_loopFamilyCode`).
"""
_familyUnknownPositions(template::Vector{Tuple{Int, Int}})::Vector{Int} =
  Int[j for (j, (ci, _)) in enumerate(template) if ci > 0]

"""
    _familyAlgorithmOrder(template, block, el) -> Vector{Int}

The algorithm positions of a loop family's template in the order they run (`_loopFamilyCode`): each after those whose
outputs it reads, by one of the family's blocks `block` (its members are alike). NotSupported for algorithms that read
each other's outputs.
"""
function _familyAlgorithmOrder(template::Vector{Tuple{Int, Int}}, block::Vector{Int}, el::InstanceTable)::Vector{Int}
  local positions::Vector{Int} = Int[j for (j, (ci, _)) in enumerate(template) if ci < 0]
  local owner::Dict{Int, Int} = Dict{Int, Int}()   #= an algorithm's output => its position =#
  for j::Int in positions, u::Int in el.outs[block[j]]
    owner[u] = j
  end
  local order::Vector{Int} = Int[]
  local placed::Set{Int} = Set{Int}()
  while length(order) < length(positions)
    local before::Int = length(order)
    for j::Int in positions
      j in placed && continue
      local r::Int = block[j]
      local ready::Bool = all(i::Int -> !haskey(owner, el.uid[i]) || owner[el.uid[i]] in placed, el.uptr[r]:(el.uptr[r + 1] - 1))
      ready || continue
      push!(order, j)
      push!(placed, j)
    end
    length(order) == before && ns("algorithms in an algebraic loop that read each other's outputs")
  end
  return order
end

"""
    _loopFamilyCode(g, f, template, blocks, el, matchRow, a0, aNominal, relBases, algTables, bases, erasedResiduals,
                    slotOf, a0Code) -> Tuple{Vector{Any}, Expr, Expr}

The solve of the loop family `f`: its tables (each member's instance columns and unknowns, the first guess per
unknown: the start values; a run keeps its last solutions as the next guesses in its parameters, `p.loops`; the
nominal value per unknown, `aNominal`'s of an algebraic variable, 1 of a state derivative; per member
its unknowns' offset in the initial system, -1 for none), the call of `loopFamilySolve!` that solves the members it is
called for (without them: the last argument, appended where it is called) and the body of its residuals (lhs - rhs, by
the template's classes at the member's columns; `_loopResidualFunction`). The unknowns are the equations'
(`_familyUnknownPositions`); the template's algorithms run first, from them (`_familyAlgorithmOrder`, `algTables`):
an array of MSL Spice3 DIODEs, each `(cc, m_dCap) = diodeNoBypassCode(..., {pin, n.v})` in the loop of its inner
node, is one solve for all, not a torn block per element. Not a discrete unknown.
"""
function _loopFamilyCode(g::Gen, f::Int, template::Vector{Tuple{Int, Int}}, blocks::Vector{Vector{Int}}, el::InstanceTable,
                         matchRow::Vector{Int}, a0::Vector{Float64}, aNominal::Vector{Float64}, relBases::Vector{Int},
                         algTables::AlgorithmTables, bases::Vector{Int}, erasedResiduals::Bool,
                         slotOf::Vector{Int}, a0Code::Vector{Float64})::Tuple{Vector{Any}, Expr, Expr}
  local unknownPositions::Vector{Int} = _familyUnknownPositions(template)
  local nPos::Int = length(template)
  local k::Int = length(unknownPositions); local M::Int = length(blocks)
  local nS::Int = g.nStates
  local cols::Matrix{Int} = Matrix{Int}(undef, nPos, M); local ids::Matrix{Int} = Matrix{Int}(undef, k, M)
  #= the unknowns in the internal numbering (the variables' `offset`): what the analysis reads them by; `ids` the
     code's (`_codeUnknown`) =#
  local unknowns::Matrix{Int} = Matrix{Int}(undef, k, M)
  local guess::Matrix{Float64} = Matrix{Float64}(undef, k, M)
  local nominal::Matrix{Float64} = Matrix{Float64}(undef, k, M)
  for (m, b) in enumerate(blocks)
    for j in 1:nPos
      cols[j, m] = el.col[b[j]]
    end
    for (i, j) in enumerate(unknownPositions)
      local u::Int = matchRow[b[j]]
      u <= nS + g.nAlg || ns("a discrete unknown in an algebraic loop: " * first(g.classes[template[j][1]].text, 120))
      unknowns[i, m] = u
      ids[i, m] = _codeUnknown(u, nS, slotOf)
      guess[i, m] = u <= nS ? 0.0 : a0[u - nS]
      nominal[i, m] = u <= nS ? 1.0 : aNominal[u - nS]
    end
  end
  local (C::Symbol, I::Symbol, G::Symbol) = (Symbol("LOOP_COLS_", f), Symbol("LOOP_IDS_", f), Symbol("LOOP_GUESS_", f))
  local (N::Symbol, B::Symbol) = (Symbol("LOOP_NOMINAL_", f), Symbol("LOOP_INITIAL_", f))
  local hasRelations::Bool = any(((ci, _),) -> (ci > 0 ? g.classes[ci].nrel : g.algs[-ci].nrel) > 0, template)
  #= the residuals once, in their own function (`LOOPRES_<f>!`, `_loopResidualFunction`), called where the solve
     evaluates them: inlined at each of those places they were compiled five times. The algorithms first, from the
     iterates =#
  local parts::Vector{Any} = Any[]
  for j in _familyAlgorithmOrder(template, blocks[1], el)
    local ai::Int = -template[j][1]
    local alg::AlgClass = g.algs[ai]
    push!(parts, _familyStatement(_algorithmCode(g, ai, algTables, a0Code), alg.nslots, alg.domain, view(cols, j, :), :($C[$j, _m])))
  end
  for (i, j) in enumerate(unknownPositions)
    local ci::Int = template[j][1]
    local c::EqClass = g.classes[ci]
    g.relBase = relBases[ci]; g.relCount = c.nrel
    push!(parts, _familyStatement(:(_rv[$i] = $(jl(g, c.lhs)) - $(jl(g, c.rhs))), c.nslots, c.domain, view(cols, j, :), :($C[$j, _m])))
  end
  local residualBody::Expr = Expr(:block, parts...)
  #= affine in its unknowns (`_affineIn`, by the unknowns' variables): solved by one Jacobian; not with an algorithm
     (a function's call) =#
  local reads::Set{Tuple{String, Bool}} = _unknownVariables(g, unknowns)
  local readsUnknown::Function = (r::Ref) -> (r.name, r.der) in reads
  local linear::Bool = all(((ci, _),) -> ci > 0 && _affineIn(g.classes[ci].lhs, readsUnknown)[1] &&
                                         _affineIn(g.classes[ci].rhs, readsUnknown)[1], template)
  _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE") &&
    println("[arraycode] loop family ", f, ": ", k, " unknowns, ", M, " members, ", linear ? "linear" : "nonlinear",
            " (", join(String[_unknownLabel(g, u) for u in view(unknowns, :, 1)], ", "), ")",
            join(String["\n[arraycode]   " * first(ci > 0 ? g.classes[ci].text : g.algs[-ci].text, 1200) for (ci, _) in template]))
  local hasAlgorithms::Bool = any(((ci, _),) -> ci < 0, template)
  #= a translate's module (its parameters `ErasedParameters`) on Float64 vectors passes the residuals with one type
     for every model (`LOOP_RESIDUAL`, an `ErasedLoopResidual`; `erasedResiduals`); an executable (`specializedCode`)
     and a solve on another number type (dual numbers) the model's own function. The types are known where the call
     is compiled: no test at run time. =#
  local residual = erasedResiduals ? :($(_erasedCall)(du, a, u, p, t) ? LOOP_RESIDUAL : LOOPRES!) : :LOOPRES!
  local call::Expr = :($(loopFamilySolve!)($residual, $f, $I, $G, $N, $B, $nS, $linear, $hasRelations, $hasAlgorithms, du, a,
                                           u, p, t, z, mode, fire))
  return (Any[:(const $C = $cols), :(const $I = $ids), :(const $G = $guess), :(const $N = $nominal), :(const $B = $bases)],
          call, residualBody)
end

"""
    _familyStatement(code, nslots, domain, cols, column) -> Expr

The statement `code` of a loop family's residuals, over the slots of its class (`domain`) at its column in the member
`_m` (`cols`: each member's; `column`: its read from the family's table): a slot with one value in all the members, and
a column, as that value (`_foldSlots`), the others read from their tables. A family of one member has literal
subscripts only, whose calls `_loopResidualFunction` shares: MSL BranchingDynamicPipes' 21 families of one cell each.
"""
function _familyStatement(code::Expr, nslots::Int, domain::Matrix{Int}, cols::AbstractVector{Int}, column::Expr)::Expr
  local fixed::Dict{Symbol, Int} = Dict{Symbol, Int}()
  allequal(cols) && (fixed[:_col] = first(cols))
  local sets::Vector{Any} = Any[]
  for q::Int in 1:nslots
    local slot::Symbol = Symbol("s", q)
    local values::Vector{Int} = domain[q, cols]
    allequal(values) ? (fixed[slot] = first(values)) : push!(sets, :($slot = $domain[$q, _col]))
  end
  haskey(fixed, :_col) || pushfirst!(sets, :(_col = $column))
  return Expr(:let, Expr(:block, sets...), _foldSlots(code, fixed))
end

"""
    _loopResidualFunction(f, body, paramLocals, pure) -> Expr

The residuals of the loop family `f` (`body`, from `_loopFamilyCode`: `_rv[j]` the j-th residual of the member `_m`)
as the function `LOOPRES_<f>!(_rv, du, a, u, p, t, z, mode, fire, _m)`, with the parameter views it reads (of
`paramLocals`): not inlined, so compiled once for the places of the family's solve that call it. The calls of the
pure functions `pure` that the residuals make more than once with the same arguments are made once in an evaluation
(`_shareCalls`: those at literal subscripts; MSL BatchPlant_StandardWater's `LOOPRES_6!` read an IF97 record's fields
by 6 to 12 calls in each of a solve's seven evaluations or more).
"""
function _loopResidualFunction(f::Int, body::Expr, paramLocals::Vector{Any}, pure::Set{Symbol})::Expr
  local stmts::Vector{Any} = _shareCalls(body.args, pure, Base.RefValue{Int}(0))
  return :(@noinline function $(Symbol("LOOPRES_", f, "!"))(_rv, du, a, u, p, t, z, mode, fire, _m)
             $(_usedLocals(paramLocals, Expr(:block, stmts...))...)
             @inbounds begin
               $(stmts...)
             end
             return nothing
           end)
end

"""
    _loopResidualsFunction(fs) -> Expr

The model's function `LOOPRES!(f, rv, du, a, u, p, t, z, mode, fire, m)` over its loop families `fs` solved by
Newton's method: the residuals of family `f`'s member `m` (`LOOPRES_f!`), a branch per family (`loopFamilySolve!`).
Nothing for a model without one.
"""
function _loopResidualsFunction(fs::Vector{Int})::Union{Nothing, Expr}
  isempty(fs) && return nothing
  local branches::Vector{Expr} = Expr[:(f == $j && return $(Symbol("LOOPRES_", j, "!"))(rv, du, a, u, p, t, z, mode, fire, m))
                                     for j in fs]
  return :(function LOOPRES!(f::Int, rv, du, a, u, p, t, z, mode, fire, m::Int)
             $(branches...)
             return nothing
           end)
end

#= ---------------------------------------------------------------- code =#

"The position of the element at the subscripts `idx` (code) of a variable in its buffer, stored row-major, as code."
function _linear(info::VarInfo, idx::Vector)::Union{Int, Expr}
  isempty(idx) && return info.codeOffset + 1
  local n::Int = length(idx)
  #= the sum's arguments: `+`, the first element's position, a term per subscript from the last =#
  local args::Vector{Any} = Vector{Any}(undef, n + 2)
  args[1] = :+
  args[2] = info.codeOffset + 1
  local stride::Int = 1
  for j::Int in 1:n
    local k::Int = n - j + 1
    args[j + 2] = stride == 1 ? :($(idx[k]) - 1) : :(($(idx[k]) - 1) * $stride)
    stride *= info.dims[k]
  end
  return _exprOfArgs(:call, args)
end

"""
    _algebraicCodeLayout!(g, batches, el, matchRow, invariant) -> Vector{Int}

The algebraic variables' places in the generated code's buffer `a` (`VarInfo.codeOffset`), and the permutation it is
of their numbering (`slotOf[k]`: the code's place of the `k`-th algebraic element). The variables in the order of the
statements that give them (`batches`), grouped by the form of those statements (`_irShape`: names and literals left
out): the statements `_rollRuns` rolls into one loop then assign, and mostly read, consecutive places, an affine
subscript instead of a table of places (MSL 4.1.0: 5099 such tables in 282 models; numbered in variable order none was
affine). Variables whose elements are all time-invariant (`invariant`, by row) come first, so that their values are
one range to copy (`keptInvariants!`); their names into `g.invariants`. An array variable keeps its elements together. Only the code reads
`codeOffset`; the causal structures keep the numbering of `offset` (the unknowns `nStates + k`), so matching and tearing are as before, and the code's
structures made from them map an unknown through `slotOf` (`_codeUnknown`).
"""
function _algebraicCodeLayout!(g::Gen, batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}, el::InstanceTable,
                               matchRow::Vector{Int}, invariant::BitVector)::Vector{Int}
  local nS::Int = g.nStates
  #= the algebraic variables by their elements' numbers =#
  local owner::Vector{String} = fill("", g.nAlg)
  for (name::String, info::VarInfo) in g.vars
    info.kind === :alg || continue
    for k::Int in (info.offset + 1):(info.offset + prod(info.dims; init = 1))
      owner[k] = name
    end
  end
  #= each variable's place in the order: its group (the first statement of that form), then the first time a statement
     gives it =#
  local groupOf::Dict{UInt64, Int} = Dict{UInt64, Int}()
  local classShape::Dict{Int, UInt64} = Dict{Int, UInt64}()
  local rank::Dict{String, Tuple{Int, Int}} = Dict{String, Tuple{Int, Int}}()
  local seq::Base.RefValue{Int} = Base.RefValue{Int}(0)
  for (_, rows::Vector{Int}) in batches, r::Int in rows
    local ci::Int = el.class[r]
    local shape::UInt64 = ci > 0 ?
      get!(() -> _irShape(g.classes[ci].rhs, _irShape(g.classes[ci].lhs, zero(UInt64))), classShape, ci) :
      hash((:algorithm, ci))
    if ci < 0
      for u::Int in el.outs[r]
        _rankUnknown!(rank, groupOf, seq, owner, shape, u - nS)
      end
    else
      _rankUnknown!(rank, groupOf, seq, owner, shape, matchRow[r] - nS)
    end
  end
  local names::Vector{String} = String[]
  for name::String in owner
    (isempty(name) || (!isempty(names) && last(names) == name)) && continue
    push!(names, name)
  end
  #= the variables with time-invariant elements only first: their values are copied as one range (`keptInvariants!`) =#
  local fixed::BitVector = falses(length(owner))
  for r::Int in findall(invariant)
    fixed[matchRow[r] - nS] = true
  end
  #= the variables no statement gives (a loop's, a start's) after the others, in their own order =#
  local keys::Vector{Tuple{Bool, Int, Int}} = Vector{Tuple{Bool, Int, Int}}(undef, length(names))
  for (j::Int, name::String) in enumerate(names)
    local info::VarInfo = g.vars[name]
    local invariantName::Bool = all(@view fixed[(info.offset + 1):(info.offset + prod(info.dims; init = 1))])
    invariantName && push!(g.invariants, name)
    keys[j] = (!invariantName, get(rank, name, (typemax(Int), info.offset))...)
  end
  names = names[sortperm(keys)]
  local slotOf::Vector{Int} = zeros(Int, g.nAlg)
  local next::Int = 0
  for nm::String in names
    local info::VarInfo = g.vars[nm]
    info.codeOffset = next
    for k::Int in 1:prod(info.dims; init = 1)
      slotOf[info.offset + k] = next + k
    end
    next += prod(info.dims; init = 1)
  end
  next == g.nAlg || error("the algebraic layout covers $(next) of $(g.nAlg) places")
  return slotOf
end

"The variable of the algebraic element `k` (`owner`) ranked, the first time: its group of `shape`, then the count `seq`."
function _rankUnknown!(rank::Dict{String, Tuple{Int, Int}}, groupOf::Dict{UInt64, Int}, seq::Base.RefValue{Int},
                       owner::Vector{String}, shape::UInt64, k::Int)::Nothing
  1 <= k <= length(owner) || return nothing
  local name::String = owner[k]
  (isempty(name) || haskey(rank, name)) && return nothing
  seq[] += 1
  rank[name] = (get!(groupOf, shape, length(groupOf) + 1), seq[])
  return nothing
end

"The unknown `u` (`nStates + k` for an algebraic element) as the generated code numbers it (`_algebraicCodeLayout!`)."
_codeUnknown(u::Int, nS::Int, slotOf::Vector{Int})::Int = (nS < u <= nS + length(slotOf)) ? nS + slotOf[u - nS] : u

"`v`, indexed by the algebraic elements' numbers, in the order of the code's places (`slotOf`)."
function _inCodeOrder(v::Vector{T}, slotOf::Vector{Int})::Vector{T} where {T}
  local out::Vector{T} = similar(v)
  for (k::Int, s::Int) in enumerate(slotOf)
    out[s] = v[k]
  end
  return out
end

"A hash of the form of `x` onto `h`: its operators and structure, names and literal values left out."
function _irShape(x::IR, h::UInt64)::UInt64
  if x isa Ref
    h = hash((:ref, x.der, length(x.subs)), h)
  elseif x isa Lit
    h = hash(:lit, h)
  elseif x isa Op
    h = hash(x.op, h)
    for a::IR in x.args
      h = _irShape(a, h)
    end
  else
    h = hash(typeof(x), h)
  end
  return h
end

function _discreteRead(info::VarInfo, loc)
  info.vtype === :bool && return :($loc != 0.0)
  info.vtype === :int && return :(round(Int, $loc))
  return loc
end

"""
The code of a reduction kept as one (Domains `_reduction`, `fold` of `body` over `lo:hi`): a loop over its slot, the
accumulator starting at the first term (its type the body's: a dual number under ForwardDiff too), one expression for
any number of terms (`QtotA = sum(QA)` of N - 1 elements: N - 1 terms before).
"""
function _reductionLoop(g::Gen, x::Op)::Expr
  local fold::Symbol = (x.args[1]::Lit).v
  local slot::Int = (x.args[2]::Lit).v
  local (lo::Int, hi::Int) = ((x.args[3]::Lit).v, (x.args[4]::Lit).v)
  local i::Symbol = jl(g, Slot(slot))
  local acc::Symbol = Symbol("red", -slot)
  local body::Any = jl(g, x.args[5])
  local step::Expr = fold === :+ ? :($acc = $acc + $body) : fold === :* ? :($acc = $acc * $body) :
    :($acc = $fold($acc, $body))
  return :(let $acc = (let $i = $lo; $(body isa Expr ? copy(body) : body); end)
             for $i in $(lo + 1):$hi
               $step
             end
             $acc
           end)
end

"Whether the subscript `x` is known without the variables' values: literals, loop slots, operations of those."
_staticSubscript(x::IR)::Bool = x isa Lit || x isa Slot || (x isa Op && all(_staticSubscript, x.args))

"""
The code of the subscripts `subs` of the variable `name`: one computed from variable values (a table row chosen by a
discrete variable) is checked against its dimension (`_checkedSubscript`), as the generated functions run under
`@inbounds`; a start outside the range read memory outside the buffer (MSL Digital BUF3S).
"""
function _subscriptCode(g::Gen, info::VarInfo, name::String, subs::Vector{IR})::Vector{Any}
  local idx::Vector{Any} = Vector{Any}(undef, length(subs))
  for (k::Int, s::IR) in enumerate(subs)
    local code::Any = jl(g, s)
    if _staticSubscript(s)
      idx[k] = code
    else
      k <= length(info.dims) || ns("a subscript of $(name) beyond its dimensions")
      idx[k] = Expr(:call, _checkedSubscript, code, info.dims[k], name)
    end
  end
  return idx
end

"""
An array value of the elements of one Real array variable, all of them in column-major order (`_wholeArrayIRx`, a
function's argument `f(x)`): the slice of its buffer (`u`, `du`, `a`, `p.d`; stored row-major), a copy as the array
literal of its elements was, one expression instead of one per element (MSL RealFFT's 4000-element buffer). `nothing`
for another array value.
"""
function _storageSlice(g::Gen, x::Op)::Union{Nothing, Expr}
  local dims::Tuple = (x.args[1]::Lit).v
  length(x.args) == 1 + prod(dims) >= 2 || return nothing
  local first::IR = x.args[2]
  first isa Ref || return nothing
  local info::Union{Nothing, VarInfo} = get(g.vars, first.name, nothing)
  (info !== nothing && info.kind in (:state, :alg, :discrete) && info.vtype === :real && Tuple(info.dims) == dims) ||
    return nothing
  (first.der && info.kind !== :state) && return nothing
  local k::Int = 1
  for t in Iterators.product((1:d for d in dims)...)   #= column-major: the first index fastest =#
    k += 1
    local r::IR = x.args[k]
    (r isa Ref && r.name == first.name && r.der == first.der && length(r.subs) == length(t) &&
     all(j::Int -> r.subs[j] isa Lit && (r.subs[j]::Lit).v == t[j], eachindex(t))) || return nothing
  end
  local buffer::Union{Symbol, Expr} = info.kind === :state ? (first.der ? :du : :u) : info.kind === :alg ? :a : :(p.d)
  local range::Expr = :($(info.codeOffset + 1):$(info.codeOffset + prod(dims)))
  length(dims) == 1 && return :($(buffer)[$(range)])
  return :(permutedims(reshape($(buffer)[$(range)], $(reverse(dims)...)), $(Tuple(length(dims):-1:1))))
end

"""
`-e` as code: `-(-y)` written `y`, a literal negated. LLVM folds a double negation, but each costs lowering and
compilation (MSL 4.1.0: 6400 in the code of 204 array-route models).
"""
_negated(@nospecialize(e::Any))::Any =
  _isNegation(e) ? e.args[2] : (e isa Real && !(e isa Bool)) ? -e : Expr(:call, :-, e)

"""
`b ^ e` as code: an integer exponent from -8 to 8 written as the integer literal (`b ^ 2.0` as `float(b) ^ 2`), which
Julia lowers to `Base.literal_pow` (`b * b`, `b * b * b`, `inv(b) ^ 2`, `pow_body(b, n)`). `b ^ 2.0` is a branch and
a call of `pow_body` with the same integer exponent (`^(::Float64, ::Float64)` takes `pow_body(x, yint)` for an
integer `y`): the same value to the bit (checked for each exponent on 10^6 values, zeros, infinities, NaN and
subnormals). MSL 4.1.0: 2589 `^ 2.0`, 627 `^ 3.0`, 180 `^ 4.0`, 139 `^ -2.0`. `float(b)` keeps the value Real where
`b` is an Integer (Modelica's `n ^ 2.0`); for a Float64 or a Dual it is the identity.
"""
_power(@nospecialize(b::Any), @nospecialize(e::Any))::Expr =
  _smallIntegerExponent(e) ? Expr(:call, :^, Expr(:call, :float, b), Int(e::Float64)) : Expr(:call, :^, b, e)

"Whether `e` is a Float64 literal with an integer value from -8 to 8 (`_power`)."
_smallIntegerExponent(@nospecialize(e::Any))::Bool = e isa Float64 && isinteger(e) && -8.0 <= e <= 8.0

"""
The sum `e` (`+`, binary `-`) as code with terms that cancel left out: a term `t` and `-t` (or `- t`) of the same
sum of `+` and `-` nodes, `t` arithmetic and Base's math only (`_ORDER_FUNCTIONS`: no call whose effect is needed,
such as a relation's). Solving an equation leaves them (`(x + e) + -e`, MSL 4.1.0: 1384 in 202 models); the
result is then `x` exactly. The other terms keep their nodes and order; `e` itself where nothing cancels.
"""
function _cancelled(e::Expr)::Any
  local terms::Vector{Tuple{Any, Bool}} = Tuple{Any, Bool}[]
  _sumTerms!(terms, e, true)
  #= no pair without a term of each sign (a sum's usual case: nothing hashed) =#
  (any(last, terms) && !all(last, terms)) || return e
  local removed::BitVector = falses(length(terms))
  local open::Dict{Tuple{UInt64, Bool}, Vector{Int}} = Dict{Tuple{UInt64, Bool}, Vector{Int}}()
  for (k::Int, (t::Any, positive::Bool)) in enumerate(terms)
    _pureCode(t) || continue
    local h::UInt64 = hash(t)
    local partners::Vector{Int} = get(open, (h, !positive), Int[])
    local j::Int = something(findfirst(i::Int -> !removed[i] && terms[i][1] == t, partners), 0)
    if j > 0
      removed[partners[j]] = true
      removed[k] = true
      deleteat!(partners, j)
    else
      push!(get!(() -> Int[], open, (h, positive)), k)
    end
  end
  any(removed) || return e
  local at::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local (kept::Any, sign::Bool) = _withoutTerms(e, removed, at)
  kept === nothing && return 0.0
  return sign ? kept : _negated(kept)
end

"The terms of the sum `x` with their signs (`positive`) into `terms`, in the order of its nodes."
function _sumTerms!(terms::Vector{Tuple{Any, Bool}}, @nospecialize(x::Any), positive::Bool)::Nothing
  if x isa Expr && x.head === :call && x.args[1] === :+
    for y in @view x.args[2:end]
      _sumTerms!(terms, y, positive)
    end
  elseif x isa Expr && x.head === :call && x.args[1] === :- && length(x.args) == 3
    _sumTerms!(terms, x.args[2], positive)
    _sumTerms!(terms, x.args[3], !positive)
  elseif _isNegation(x)
    _sumTerms!(terms, x.args[2], !positive)
  else
    push!(terms, (x, positive))
  end
  return nothing
end

"""
The sum `x` with the terms `removed` (numbered as `_sumTerms!` numbers them, `at` the last one seen) left out, its nodes
otherwise as they were: `(code, positive)`, `nothing` for no term left, `positive` false where the code is to be
negated (a `-` whose left side is gone).
"""
function _withoutTerms(@nospecialize(x::Any), removed::BitVector, at::Base.RefValue{Int})::Tuple{Any, Bool}
  if x isa Expr && x.head === :call && x.args[1] === :+
    local args::Vector{Any} = Vector{Any}(undef, length(x.args))
    args[1] = :+
    local n::Int = 1
    for y in @view x.args[2:end]
      local (c::Any, s::Bool) = _withoutTerms(y, removed, at)
      c === nothing && continue
      n += 1
      args[n] = s ? c : _negated(c)
    end
    n == 1 && return (nothing, true)
    n == 2 && return (args[2], true)
    return (_exprOfArgs(:call, resize!(args, n)), true)
  elseif x isa Expr && x.head === :call && x.args[1] === :- && length(x.args) == 3
    local (a::Any, sa::Bool) = _withoutTerms(x.args[2], removed, at)
    local (b::Any, sb::Bool) = _withoutTerms(x.args[3], removed, at)
    b === nothing && return (a, sa)
    a === nothing && return (b, !sb)
    local left::Any = sa ? a : _negated(a)
    return (sb ? Expr(:call, :-, left, b) : Expr(:call, :+, left, b), true)
  elseif _isNegation(x)
    local (c::Any, s::Bool) = _withoutTerms(x.args[2], removed, at)
    return (c, !s)
  end
  at[] += 1
  return removed[at[]] ? (nothing, true) : (x, true)
end

"Whether the code `x` is arithmetic and Base's math on values and literals only (`_ORDER_FUNCTIONS`): evaluated for its value."
function _pureCode(@nospecialize(x::Any))::Bool
  x isa Expr || return true
  if x.head === :ref
    return all(_pureCode, x.args)
  elseif x.head === :call
    local f::Any = x.args[1]
    (f isa Symbol && f in _ORDER_FUNCTIONS) || return false
    return all(_pureCode, @view x.args[2:end])
  elseif x.head === :.
    return true   #= a field read: `p.d` =#
  end
  return false
end

"Whether the code `e` is a unary minus, `-(y)`."
_isNegation(@nospecialize(e::Any))::Bool = e isa Expr && e.head === :call && length(e.args) == 2 && e.args[1] === :-

function jl(g::Gen, x::IR)
  if x isa Lit
    return x.v
  elseif x isa Slot
    return x.k > 0 ? Symbol("s", x.k) : Symbol("t", -x.k)
  elseif x isa TimeIR
    return :t
  elseif x isa Ref
    local info = g.vars[x.name]
    if info.kind === :param
      info.vtype === :other && ns("parameter $(x.name) of a type the array path does not pass")
      local v = _paramValue!(g, x.name)
      v isa AbstractArray || return g.paramSyms[x.name]
      #= a parameter array as a whole (a function's argument, `_valueIRx`): its value =#
      isempty(x.subs) && return g.paramSyms[x.name]
      local (psym, pidx) = (g.paramSyms[x.name], Any[jl(g, s) for s in x.subs])
      return _discreteRead(info, all(_staticSubscript, x.subs) ? _exprOfArgs(:ref, pushfirst!(pidx, psym)) :
                                                                 _exprOfArgs(:call, pushfirst!(pidx, _checkedIndex, psym)))
    end
    local idx = _subscriptCode(g, info, x.name, x.subs)
    if info.kind === :state
      return x.der ? :(du[$(_linear(info, idx))]) : :(u[$(_linear(info, idx))])
    elseif info.kind === :discrete
      return _discreteRead(info, :(p.d[$(_linear(info, idx))]))
    else
      return :(a[$(_linear(info, idx))])
    end
  elseif x isa Pre
    local info = g.vars[x.ref.name]
    info.kind === :param && return jl(g, x.ref)   #= pre of a parameter =#
    local idx = _subscriptCode(g, info, x.ref.name, x.ref.subs)
    info.kind === :state && return :(p.upre[$(_linear(info, idx))])
    info.kind === :discrete && return _discreteRead(info, :(p.dpre[$(_linear(info, idx))]))
    #= an algebraic variable's value before the event's sweep (`p.aleft`, kept by `eventIteration!`): at the first
       sweep its left limit, the value `sample(u, clock)` takes at a tick where u jumps (MLS 16.5.1) =#
    if info.kind === :alg
      g.usesLeft = true
      return :(p.aleft[$(_linear(info, idx))])
    end
    error("IR: pre() of $(x.ref.name)")
  elseif x isa Rel
    local k = :($(g.relBase) + (_col - 1) * $(g.relCount) + $(x.id))
    #= time and a parameter expression: a time event at its exact time =#
    return :($(_isTimeRelation(g, x) ? _timeRel : _rel)(z, p, mode, $k, $(jl(g, x.lhs)), $(jl(g, x.rhs)), $(x.op)))
  elseif x isa EvFn
    local k = :($(g.relBase) + (_col - 1) * $(g.relCount) + $(x.id))
    return :($(_evfn)(z, p, mode, $k, $(QuoteNode(x.kind)), $(jl(g, x.arg))))
  elseif x isa Op
    if x.op === :arrayval
      local slice::Union{Nothing, Expr} = _storageSlice(g, x)
      slice === nothing || return slice
    end
    x.op === :reduce && return _reductionLoop(g, x)
    local args = Any[jl(g, a) for a in x.args]
    x.op === :neg && return _negated(args[1])
    if x.op === :delay
      #= delay(value, time): the value `time` ago from the instance's history (`_numberDelays!`: its base and the
         class's column); the present value where the history has no point yet, or within a step longer than `time` =#
      x.args[1].v >= 0 ||
        ns("delay() where the array code keeps no history (an algorithm, an assert, an initial equation, a binding)")
      local history::Expr = :($(x.args[1].v) + _col)
      return :($(delayedValue)(p.state.delays, $history, Float64(t), Float64($(args[3])), Float64($(args[2]))))
    end
    #= a literal table: a subscript computed from variable values is checked (the code runs under @inbounds); an
       event function's value (`table[integer(delay(x, t))]`, MSL Digital's delays) is a number held as a Real =#
    if x.op === :index
      all(_staticSubscript, @view x.args[2:end]) && return _exprOfArgs(:ref, args)
      for k::Int in 2:length(args)
        x.args[k] isa EvFn && (args[k] = :(round(Int, $(args[k]))))
      end
      return _exprOfArgs(:call, pushfirst!(args, _checkedIndex))
    end
    x.op === :startRelation && return :($(_startRelation)($(args[2]), $(args[3]), $(getfield(Base, x.args[1].v))))
    x.op === :vect && return _exprOfArgs(:vect, args)
    x.op === :if && return _exprOfArgs(:if, args)
    x.op === :&& && return _exprOfArgs(:&&, args)
    x.op === :|| && return _exprOfArgs(:||, args)
    x.op === :sample && return :(p.sampleActive[$(g.sampleBase) + (_col - 1) * $(g.sampleCount) + $(x.args[3].v)])
    if x.op === :sampleof
      local wi = x.args[1].v
      return :(p.sampleActive[$(_whenSampleBase(g, wi)) + (_col - 1) * $(g.whens[wi].nsample) + $(x.args[2].v)])
    end
    x.op === :initial && return :(p.initPhase[1])
    x.op === :terminal && return :(p.state.terminal)
    x.op === :String && return Expr(:call, _modelicaString, args...)
    x.op === :fcall && return _exprOfArgs(:call, args)
    #= a call's outputs as arguments of an enclosing call (`_recordArrayCallIRx`) =#
    x.op === :splat && return Expr(:..., args[1])
    if x.op === :partial
      #= a function with inputs bound (`_partialApplicationIRx`): a closure of its free inputs =#
      local freeInputs::Vector{Symbol} = Symbol[]
      local callArgs::Vector{Any} = Any[]
      local boundAt::Int = 2
      for free::Bool in (x.args[2]::Lit).v
        free ? push!(freeInputs, Symbol("#pa#", length(freeInputs) + 1)) : (boundAt += 1)
        push!(callArgs, free ? freeInputs[end] : args[boundAt])
      end
      return Expr(:->, Expr(:tuple, freeInputs...), Expr(:call, args[1], callArgs...))
    end
    #= a relation with the probe of its abs() argument (`_withAbsProbe`): the probe's crossing kept, its value not =#
    x.op === :probed && return Expr(:block, args[2], args[1])
    #= a temporary's value (a tuple equation's call) =#
    x.op === :setlocal && return Expr(:(=), args...)
    #= a when-branch's call made once, at its first use (`_branchCallMemos`) =#
    x.op === :memo && return :($(args[1]) === nothing ? ($(args[1]) = $(args[2])) : $(args[1]))
    x.op === :assertcall && return :(($(args[1])) || $(_assertFailed)(p, $(args[3]), ($(args[3]), _col), t, $(args[2])))
    x.op === :terminate && return :(_terminate!(p, $(args[1])))
    #= OMJL's structural change k with its new value (`_structuralChange!`) =#
    x.op === :structural && return :($(_structuralChange!)(p, $(args[1]), $(args[2])))
    x.op === :stringparam && return :(p.state.strings[$(x.args[1].v)])
    #= an external object: the module's constant (`_objectDefinitions`), its value one made at each start =#
    if x.op === :object
      if length(x.args) == 2
        local object::Symbol = Symbol("OBJECT_", x.args[1].v)
        return g.objects[x.args[1].v].param in g.startObjects ? Expr(:ref, object) : object
      end
      #= an element of an array of them at subscripts of iterators (`_objectElementRead`) =#
      return Expr(:ref, Symbol("OBJECTS_", x.args[1].v), Any[jl(g, s) for s in x.args[4:end]]...)
    end
    x.op === :seq && return Expr(:block, args...)
    x.op === :noEvent && return args[1]
    #= homotopy(actual, simplified): actual at λ = 1, the blend in the continuation (`homotopyStart!`) =#
    x.op === :homotopy &&
      return :(let _λ = p.homotopy[1]; _λ >= 1 ? $(args[1]) : _λ * $(args[1]) + (1 - _λ) * $(args[2]) end)
    x.op === :arrayval && return length(args[1]) == 1 ? _exprOfArgs(:vect, args[2:end]) :
                                :(reshape($(_exprOfArgs(:vect, args[2:end])), $(args[1]...)))
    x.op === :Int && return :(round(Int, $(args[1])))
    x.op === :Bool && return :(($(args[1])) != 0)
    x.op === :^ && length(args) == 2 && return _power(args[1], args[2])
    local call::Expr = _exprOfArgs(:call, pushfirst!(args, x.op))
    return (x.op === :+ || (x.op === :- && length(call.args) == 3)) ? _cancelled(call) : call
  end
  error("IR")
end

"""
    _algorithmCode(g, ai, tables, a0) -> Expr

The code of the `ai`-th algorithm at its instance `_col`: the variables it assigns start from their start values
(`a0`) or pre values, then its statements (`_stmtCode`). Scheduled alone, or in an algebraic loop's residuals, run
from the loop's iterates (a torn block's, `_tearBlock`; a family's, `_loopFamilyCode`).
"""
function _algorithmCode(g::Gen, ai::Int, tables::AlgorithmTables, a0::Vector{Float64})::Expr
  local alg::AlgClass = g.algs[ai]
  g.relBase = tables.relBases[ai]; g.relCount = alg.nrel
  local stmts::Vector{Any} = Any[
    :(for _o in $(tables.outs[ai])[_col]; a[_o] = $(a0)[_o]; end),
    :(for _o in $(tables.dOuts[ai])[_col]; p.d[_o] = p.dpre[_o]; end)]
  append!(stmts, _stmtCode(g, alg.body, tables.condBases[ai], alg.nwhen))
  return _exprOfArgs(:block, stmts)
end

"The discrete variables `x` reads, not in pre() (the value before the instant)."
function _discreteReads!(out::Set{String}, g::Gen, @nospecialize(x::IR))::Set{String}
  if x isa Ref
    local info = get(g.vars, x.name, nothing)
    (info !== nothing && info.kind in (:discrete, :alg)) && push!(out, x.name)
    foreach(s -> _discreteReads!(out, g, s), x.subs)
  elseif x isa Op
    foreach(a -> _discreteReads!(out, g, a), x.args)
  elseif x isa Rel
    _discreteReads!(out, g, x.lhs); _discreteReads!(out, g, x.rhs)
  elseif x isa EvFn
    _discreteReads!(out, g, x.arg)
  end
  return out
end

"""
    _whenDependencies(g) -> Vector{Vector{Int}}

Per when class (not a lifted cluster), the when classes whose bodies write a discrete variable its condition reads,
directly or through the equations (discrete and algebraic) and the lifted clusters (pre() not followed); none where the
two read each other's. In a pass of the event iteration all conditions are evaluated before the bodies run: a when on such a variable
fired on its value from before the other body ran (CDL Proof's latch `when cheStaMea.y` on a value a TrueDelay's body
turns false in the same pass: yLocFal true for 0.5 s; OpenModelica evaluates them in their sorted order). It waits while
one of them has a body to run in the settle (`whens!`'s `_pend`), and after one ran (`_ran`) until a pass changes nothing
(`_settle!`'s `quiet`): what the body wrote reaches the condition through the equations and the lifted clusters, a pass
each (CDL TuningMonitor: a relation on `sub.y = mul.y - sam.y` after a TriggeredSampler's body).
"""
function _whenDependencies(g::Gen)::Vector{Vector{Int}}
  local edges = Dict{String, Set{String}}()
  local addEdges! = (lhs::String, reads::Set{String}) -> union!(get!(Set{String}, edges, lhs), reads)
  local isDiscrete = (x::IR) -> x isa Ref && (local i = get(g.vars, x.name, nothing); i !== nothing && i.kind in (:discrete, :alg))
  #= `d = e` computes d; an alias `a = b` either side (holTru.u = cheStaMea.y); algebraics too: a relation on
     `sub.y = mul.y - sam.y` reads what a sampler's body writes (TuningMonitor) =#
  for c::EqClass in g.classes
    isDiscrete(c.lhs) && addEdges!((c.lhs::Ref).name, _discreteReads!(Set{String}(), g, c.rhs))
    isDiscrete(c.rhs) && addEdges!((c.rhs::Ref).name, _discreteReads!(Set{String}(), g, c.lhs))
  end
  local writes = Vector{Set{String}}(undef, length(g.whens))
  for (wi, w) in enumerate(g.whens)
    writes[wi] = Set{String}(target.name for (kind, target, _) in w.body if kind === :assign)
    w.everyEvent || continue
    for (kind, target, value) in w.body
      kind === :assign && addEdges!(target.name, _discreteReads!(Set{String}(), g, value))
    end
  end
  local reach = (w::WhenClass) -> begin
    local seen = _discreteReads!(Set{String}(), g, w.cond)
    local todo = collect(seen)
    while !isempty(todo)
      for r in get(edges, pop!(todo), ())
        r in seen || (push!(seen, r); push!(todo, r))
      end
    end
    seen
  end
  local reached = Set{String}[w.everyEvent ? Set{String}() : reach(w) for w in g.whens]
  local deps = [Int[] for _ in g.whens]
  for (wi, w) in enumerate(g.whens), (wj, v) in enumerate(g.whens)
    (wi == wj || w.everyEvent || v.everyEvent) && continue
    (isdisjoint(writes[wj], reached[wi]) || !isdisjoint(writes[wi], reached[wj])) && continue
    push!(deps[wi], wj)
  end
  return deps
end

"""
Statement code of an algorithm; when-statements use wcond from `condBase` (nwhen per
instance) and run their bodies only when fire (event iteration).
"""
function _stmtCode(g::Gen, stmts::Vector{Stmt}, condBase::Int, nwhen::Int; inWhen::Bool = false)::Vector{Any}
  local out = Any[]
  for st in stmts
    if st isa SAssign
      local info = g.vars[st.target.name]
      if info.kind === :param
        #= a parameter with fixed = false, in an initial algorithm: its local (a view of
           p.values for an array; a scalar is written back after the algorithms) =#
        local sym = (_paramValue!(g, st.target.name); g.paramSyms[st.target.name])
        local pidx = Any[jl(g, s) for s in st.target.subs]
        push!(out, isempty(pidx) ? :($sym = $(jl(g, st.value))) :
                   all(_staticSubscript, st.target.subs) ? :($sym[$(pidx...)] = $(jl(g, st.value))) :
                   Expr(:call, _checkedAssign!, sym, jl(g, st.value), pidx...))
        continue
      end
      local idx = _subscriptCode(g, info, st.target.name, st.target.subs)
      push!(out, info.kind === :discrete ? :(p.d[$(_linear(info, idx))] = Float64($(jl(g, st.value)))) :
                                          :(a[$(_linear(info, idx))] = $(jl(g, st.value))))
    elseif st isa SPreStart
      local preInfo::VarInfo = g.vars[st.target.name]
      local preIdx = _subscriptCode(g, preInfo, st.target.name, st.target.subs)
      push!(out, :(p.dpre[$(_linear(preInfo, preIdx))] = Float64($(jl(g, st.value)))))
    elseif st isa SIf
      local ex = nothing
      for (c, body) in reverse(st.branches)
        local blk = _exprOfArgs(:block, _stmtCode(g, body, condBase, nwhen; inWhen))
        if ex === nothing && c isa Lit && c.v == true
          ex = blk
        else
          ex = ex === nothing ? Expr(:if, jl(g, c), blk) : Expr(:if, jl(g, c), blk, ex)
        end
      end
      ex === nothing || push!(out, ex)
    elseif st isa SFor
      local sym = jl(g, Slot(st.slot))
      local r = st.range
      local rng = length(r) > 1 && all(diff(r) .== 1) ? :($(r[1]):$(r[end])) : r
      push!(out, :(for $sym in $rng; $(_stmtCode(g, st.body, condBase, nwhen; inWhen)...); end))
    elseif st isa SWhile
      push!(out, :(while $(jl(g, st.cond)); $(_stmtCode(g, st.body, condBase, nwhen; inWhen)...); end))
    elseif st isa SWhen
      #= per branch, a value and a slot per condition element; a branch fires when one of its
         elements became true (against the value at the start of the sweep) =#
      local cs = [[gensym("wc") for _ in _condElements(c)] for (c, _) in st.branches]
      local ks = [[:($condBase + (_col - 1) * $nwhen + $id) for id in ids] for ids in st.ids]
      for (i, (c, _)) in enumerate(st.branches), (e, v) in zip(_condElements(c), cs[i])
        push!(out, :(local $v = $(jl(g, e))))
      end
      local ex = nothing
      for i in length(st.branches):-1:1
        local blk = Expr(:block, _stmtCode(g, st.branches[i][2], condBase, nwhen; inWhen = true)..., :(_fired = true))
        local cond = _orAll(Any[:($v && !p.wcond[$k]) for (v, k) in zip(cs[i], ks[i])])
        ex = ex === nothing ? Expr(:if, cond, blk) : Expr(:elseif, cond, blk, ex)
      end
      ex = Expr(:if, ex.args...)
      push!(out, :(fire && $ex))
      push!(out, :(mode && $(Expr(:block, [:(p.wnew[$k] = $v) for (kk, vv) in zip(ks, cs) for (k, v) in zip(kk, vv)]...))))
    elseif st isa SAssert
      #= checked with the other asserts after each step; in a when body, when the body runs =#
      local failed = :(!($(jl(g, st.cond))) && $(_assertFailed)(p, $(st.k), ($(st.k), _col), t, $(jl(g, st.msg))))
      push!(out, inWhen ? failed : :(p.checking[1] && $failed))
    elseif st isa SCall
      push!(out, jl(g, st.call))
    elseif st isa SBreak
      push!(out, :(break))
    end
  end
  return out
end

"""
    _foldSlots(x, vals)

`x` with the slots in `vals` (`s1`, ..., `_col`) replaced by their values and the integer arithmetic over literals
folded: `a[2569 + (s5 - 1)]` with `s5 = 1` becomes `a[2569]`. Returns new expressions; `x` is not changed (the
callers emit one body into several functions).
"""
function _foldSlots(x::Any, vals::Dict{Symbol, Int})::Any
  isempty(vals) && return x
  x isa Symbol && return get(vals, x, x)
  x isa Expr || return x
  local args::Vector{Any} = Any[_foldSlots(y, vals) for y in x.args]
  if x.head === :call && length(args) >= 2 && args[1] in (:+, :-, :*) &&
     all(y -> y isa Int, @view args[2:end])
    local value::Int = args[2]
    if args[1] === :-
      return length(args) == 2 ? -value : length(args) == 3 ? value - args[3]::Int : _exprOfArgs(x.head, args)
    end
    local plus::Bool = args[1] === :+
    for j::Int in 3:length(args)
      value = plus ? value + args[j]::Int : value * args[j]::Int
    end
    return value
  end
  return _exprOfArgs(x.head, args)
end

"A class of one column (no slots): `body` with `_col` = 1 folded in (`_foldSlots`), in a scope of its own."
_oneColumn(body::Expr)::Expr = Expr(:let, Expr(:block), _foldSlots(body, Dict{Symbol, Int}(:_col => 1)))

"""
A when-condition of more elements than this (a `when e then` on a vector `e`): its rise test is `any` over the
elements' range and its `whenFired` marks a loop, not one `||` and one statement per element. The nested `||` of N
elements is an expression N deep, whose lowering and compilation grew faster than N (ScalableTestSuite's
ManyEventsManyConditions: N = 4000, 4.7 s of compilation).
"""
const WIDE_WHEN_CONDITION = 16

"""
`x1 || x2 || ...` of the expressions `xs`; over `WIDE_WHEN_CONDITION` of them flat, `any((x1, x2, ...))`, for operands
without side effects (locals, reads of the buffers): the same value. The nested `||` is one level deeper per operand,
and its lowering grew faster than its size (ManyEventsManyConditions scalarized, a when waiting for N others: the
module's evaluation 7.4 s at N = 250).
"""
_orAll(xs::Vector)::Any = length(xs) > WIDE_WHEN_CONDITION ? :(any(($(xs...),))) : foldl((x, y) -> :($x || $y), xs)

"The discrete values the statements `stmts` of a when's body assign (`p.d[k] = ...`), each set to its pre() value."
_restored(stmts::Vector)::Vector{Any} =
  unique!(Any[:($(st.args[1]) = p.dpre[$(st.args[1].args[2])]) for st in stmts
              if st isa Expr && st.head === :(=) && st.args[1] isa Expr && st.args[1].head === :ref && st.args[1].args[1] == :(p.d)])

"Whether a when-condition element in `lo:hi` rose: true now (`p.wnew`), false at the sweep's start (`p.wcond`)."
_rose(p::ArrayModelParameters, lo::Int, hi::Int)::Bool = any(k -> p.wnew[k] && !p.wcond[k], lo:hi)

"Whether a when-condition element in `lo:hi` is about to fire: it rose and its body has not run in this settle."
_pending(p::ArrayModelParameters, lo::Int, hi::Int)::Bool = any(k -> p.wnew[k] && !p.wcond[k] && !p.state.whenFired[k], lo:hi)

"Whether the body of a when-condition element in `lo:hi` ran in the current settle."
_ranIn(p::ArrayModelParameters, lo::Int, hi::Int)::Bool = any(k -> p.state.whenFired[k], lo:hi)

"""
`_oneColumn` of a block of statements, with their runs as loops (`_rollWhenBody`, on the folded statements): a
when-condition's elements, one statement each.
"""
_rolledColumn(body::Expr)::Expr =
  Expr(:let, Expr(:block), Expr(:block, _rollWhenBody(Any[_foldSlots(s, Dict{Symbol, Int}(:_col => 1)) for s in body.args])...))

"""
    _inlineIndexSlots(x, codes, inIndex) -> x

`x` with the slots `codes` (symbol => its affine code over the loop's counter) replaced by their code where they are
subscripts or in a subscript's integer arithmetic, so that `_foldIndices` folds them: `a[7522 + 3 * s14]` with
`s14 = 2 + _k` is `a[7528 + 3 * _k]`. Elsewhere (a function's argument) a slot stays, and its `local` with it.
"""
function _inlineIndexSlots(@nospecialize(x::Any), codes::Dict{Symbol, Any}, inIndex::Bool)::Any
  inIndex && x isa Symbol && return get(codes, x, x)
  x isa Expr || return x
  if x.head === :ref
    local read::Vector{Any} = Vector{Any}(undef, length(x.args))
    read[1] = _inlineIndexSlots(x.args[1], codes, false)
    for j::Int in 2:length(x.args); read[j] = _inlineIndexSlots(x.args[j], codes, true); end
    return _exprOfArgs(:ref, read)
  elseif inIndex && _isIndexArithmetic(x)
    local operation::Vector{Any} = Vector{Any}(undef, length(x.args))
    operation[1] = x.args[1]
    for j::Int in 2:length(x.args); operation[j] = _inlineIndexSlots(x.args[j], codes, true); end
    return _exprOfArgs(x.head, operation)
  end
  return _exprOfArgs(x.head, Any[_inlineIndexSlots(y, codes, false) for y in x.args])
end

"`a + b * k` as code: `a + k` for `b == 1`, `k` for `a == 0` too."
function _affineIndex(a::Int, b::Int, k::Symbol)::Any
  local step::Any = b == 1 ? k : :($b * $k)
  return a == 0 ? step : :($a + $step)
end

"""
The loop metadata that keeps LLVM from unrolling a loop over a class's columns (`_loopCode`), the last statement of
its body. The loops of a torn block over a few columns each were unrolled in full, and their compilation grew with
the block (ScalableTestSuite DistributionSystemModelicaActiveLoads_N_160_M_10: five `BLOCK_1!` chunks of 142 loops of
8 columns, 27 s of the translation's 30 s; 1.75 s not unrolled). The operations and their order stay: the same results.
"""
_noUnroll()::Expr = Expr(:loopinfo, (Symbol("llvm.loop.unroll.disable"),))

"`_noUnroll` in Julia source (an exported model, `exportModel`): source has no syntax for the metadata itself."
macro noUnroll()
  return esc(_noUnroll())
end

"""
A loop over the domain columns `cols` of a class running `body` with the slots (and _col, the column) bound: an
affine range when the columns allow it in the slots `body` reads, else a table. Slots with one value over the columns
are folded into `body` (`_foldSlots`): a single column's code has no slot left. In an affine range a varying slot's
code is put into the subscripts that read it (`_inlineIndexSlots`, `_foldIndices`); a `local` only for a slot read
elsewhere. A table loop binds only the slots `body` reads. Neither is unrolled (`_noUnroll`).

`independent` (`_independentRows`): the columns may run in any order; sorted, where that makes them affine. A loop
class's columns and its boundary instances (`der(T[i])` for 2:N-1, then N and 1) were copied into `du` by a table
of 1000 columns, an indirect read and write each, not vectorized: the right-hand side 389 ns; as one range 191 ns.
"""
function _loopCode(nslots::Int, domain::Matrix{Int}, cols::Vector{Int}, body::Expr, independent::Bool = false)
  #= the slots' values in the columns `cols`, the columns' numbers in the last row =#
  local nrows::Int = size(domain, 1) + 1
  local given::Matrix{Int} = Matrix{Int}(undef, nrows, length(cols))
  for (j::Int, c::Int) in enumerate(cols)
    for k::Int in 1:(nrows - 1)
      given[k, j] = domain[k, c]
    end
    given[nrows, j] = c
  end
  local m = size(given, 2)
  local syms = [[Symbol("s", k) for k in 1:nslots]; :_col]
  local rows = nslots + 1
  if m == 1
    return Expr(:let, Expr(:block), _foldSlots(body, Dict{Symbol, Int}(syms[k] => given[k, 1] for k in 1:rows)))
  end
  local read::Set{Symbol} = _symbolsIn!(Set{Symbol}(), body)
  local readRows::Vector{Int} = Int[k for k in 1:rows if syms[k] in read]
  local M::Matrix{Int} = independent ? _affineOrder(given, readRows) : given
  if _affineRows(M, readRows)
    local a = @view M[:, 1]
    local b = @view(M[:, 2]) .- a
    local fixed::Dict{Symbol, Int} = Dict{Symbol, Int}(syms[k] => a[k] for k in readRows if b[k] == 0)
    local varying::Dict{Symbol, Any} = Dict{Symbol, Any}(syms[k] => _affineIndex(a[k], b[k], :_k)
                                                         for k in readRows if b[k] != 0)
    local folded::Any = _foldIndices(_inlineIndexSlots(_foldSlots(body, fixed), varying, false))
    local used::Set{Symbol} = _symbolsIn!(Set{Symbol}(), folded)
    local sets = [:(local $(syms[k]) = $(varying[syms[k]])) for k in readRows if b[k] != 0 && syms[k] in used]
    return _withNoUnroll(:(for _k in 0:$(m - 1); $(sets...); $folded; end))
  end
  local sets = [:(local $(syms[k]) = $M[$k, _c]) for k in readRows]
  return _withNoUnroll(:(for _c in 1:$m; $(sets...); $body; end))
end

"The columns of `M` in the order in which its rows `rowsOf` are affine (`_affineRows`); `M` where they are, or no order makes them so."
function _affineOrder(M::Matrix{Int}, rowsOf::Vector{Int})::Matrix{Int}
  _affineRows(M, rowsOf) && return M
  local sorted::Matrix{Int} = M[:, sortperm(collect(eachcol(M[rowsOf, :])))]
  return _affineRows(sorted, rowsOf) ? sorted : M
end

"Whether the rows `rowsOf` of `M` are affine in the column: `M[k, j] == M[k, 1] + (M[k, 2] - M[k, 1]) * (j - 1)`."
function _affineRows(M::Matrix{Int}, rowsOf::Vector{Int})::Bool
  for k::Int in rowsOf
    local (a::Int, b::Int) = (M[k, 1], M[k, 2] - M[k, 1])
    for j::Int in 3:size(M, 2)
      M[k, j] == a + b * (j - 1) || return false
    end
  end
  return true
end

"""
Whether no instance of `batch` reads an unknown another of its instances is solved for (`matchRow`): then they run in
any order (`_loopCode`). `_schedule` merges consecutive batches of one class, whose later instances may read the
earlier ones'.
"""
function _independentRows(el::InstanceTable, matchRow::Vector{Int}, batch::Vector{Int})::Bool
  local solved::Set{Int} = Set{Int}(matchRow[r] for r in batch)
  for r::Int in batch, k::Int in el.uptr[r]:(el.uptr[r + 1] - 1)
    local u::Int = el.uid[k]
    (u != matchRow[r] && u in solved) && return false
  end
  return true
end

"""
The loop `loop` with `_noUnroll` as its body's last statement: in the body's last code where that is a block (the
loop printed and its size, `_nodeCount`, as without it).
"""
function _withNoUnroll(loop::Expr)::Expr
  local body::Expr = loop.args[2]
  local k::Int = findlast(x -> !(x isa LineNumberNode), body.args)
  local last::Any = body.args[k]
  local args::Vector{Any} = copy(body.args)
  if last isa Expr && last.head === :block
    args[k] = _exprOfArgs(:block, push!(copy(last.args), _noUnroll()))
  else
    push!(args, _noUnroll())
  end
  return Expr(:for, loop.args[1], _exprOfArgs(:block, args))
end

"""
The parameters the equations read and, transitively, those their bindings read, in
dependency order, each with its binding as code over the others (nothing when the
binding is not expressible here: the value then cannot follow a changed dependency).
"""
function _parameterRules(g::Gen)
  local bindings::Vector{ParameterBinding} = parameterBindings(g, collect(keys(g.params)))
  local rules::Vector{Any} = Any[(g.paramSyms[b.name], Symbol[g.paramSyms[d] for d in b.deps], _bindingCode(g, b))
                                 for b in bindings]
  return (String[b.name for b in bindings], rules, Dict{String, Symbol}(b.name => b.kind for b in bindings))
end

"""
Whether generated code raises an error (a function's assert: Base.error). `generateStatement(::SC.ASSERT)` calls it by
a GlobalRef; a name and `Base.error` are the forms of other code.
"""
function _containsErrorCall(@nospecialize(x))::Bool
  x isa AbstractVector && return any(_containsErrorCall, x)
  x isa Expr || return false
  x.head === :call && _isErrorFunction(x.args[1]) && return true
  return any(_containsErrorCall, x.args)
end

"Whether `f`, a call's function, is Base.error: by its name, `Base.error` or a GlobalRef."
_isErrorFunction(@nospecialize(f))::Bool = f === :error || f == :(Base.error) || f === GlobalRef(Base, :error)

"""
The model's Modelica functions as Julia functions of the module (the MTK path's code
generation: AlgorithmicCodeGeneration.generateFunctions),
each a module constant named as the frontend's function list names it (dots as _), so the
equations and the functions' calls of each other find it. Returns (definitions, outputs).
"""
function _functionDefinitions(mfs::Vector{SimCode.ModelicaFunction})
  local defs = Any[]; local outs = Dict{String, Int}()
  isempty(mfs) && return (defs, outs)
  local (exprs, names) = try
    #= closures of the model module: its functions are its constants, not the wrappers a
       compiled body (compiledFunction) would call =#
    _OMBACKEND.CodeGeneration.AlgorithmicCodeGeneration.generateFunctions(mfs; compiled = false)
  catch err
    ns("the model's functions: " * first(sprint(showerror, err), 160))
  end
  for (mf, ex, nm) in zip(mfs, exprs, names)
    local impl = _functionImplOf(ex, nm)
    impl === nothing && ns("the code of function $(nm)")
    push!(defs, :(const $(Symbol(nm)) = $impl))
    outs[nm] = length(mf.outputs)
  end
  return (defs, outs)
end

"""
The implementation of the function `nm` in its generated code `x` (`_functionDefinitions`): the right side of the last
`MODELICA_FUNCTION_IMPLS[:nm] = impl`; `nothing` if there is none.
"""
function _functionImplOf(@nospecialize(x), nm::String)
  x isa Expr || return nothing
  #= MODELICA_FUNCTION_IMPLS[:name] = impl (FUNCTION_DERIVATIVE_RULES[:name] = (derivative,
     inputs) is one too: the rule became the function, "Tuple not callable") =#
  if x.head === :(=) && x.args[1] isa Expr && x.args[1].head === :ref && x.args[1].args[end] == QuoteNode(Symbol(nm)) &&
     endswith(string(x.args[1].args[1]), "MODELICA_FUNCTION_IMPLS")
    return x.args[2]
  end
  local impl = nothing
  for a in x.args
    local found = _functionImplOf(a, nm)
    found === nothing || (impl = found)
  end
  return impl
end

"The sample() calls of `x` into `samples`, by their number (the call's third argument)."
function _collectSamples!(samples::Dict{Int, Op}, x::IR)::Nothing
  if x isa Op
    x.op === :sample && (samples[x.args[3].v] = x)
    for a::IR in x.args
      _collectSamples!(samples, a)
    end
  elseif x isa Rel
    _collectSamples!(samples, x.lhs)
    _collectSamples!(samples, x.rhs)
  elseif x isa EvFn
    _collectSamples!(samples, x.arg)
  end
  return nothing
end

"""
The module of an array model from its variables and classes (`g`, the domain level of its simulation code:
`SimCode.Domains.domainSystem`), its Modelica functions' definitions, the initial values of the states, discrete
variables and algebraic variables (row-major), the algebraic variables' nominal values (the loop solves' scale), the
states' fixed attributes and the element names: its causal level (`SimCode.Domains.causalSchedule!`), the
initialization and the code. `keepsArrays`: whether the model keeps arrays an algebraic loop may go through (its own,
or rolled components of a reduced model).
"""
function _emitModule(g::Gen, modelName::String, functionDefs::Vector{Any}, u0::Vector{Float64}, d0::Vector{Float64},
                     a0::Vector{Float64}, uNominal::Vector{Float64}, aNominal::Vector{Float64}, fixedMask::Vector{Bool}, stateNamesOrdered::Vector{String},
                     algNamesOrdered::Vector{String}, discreteNamesOrdered::Vector{String}; keepsArrays::Bool = true,
                     startRules::Vector{Tuple{Symbol, Int, IR}} = Tuple{Symbol, Int, IR}[],
                     startFixed::Vector{String} = String[], placeholderStarts::Bool = false,
                     owner::String = modelName)::Expr
  #= the domain level's passes and the causal level (SimCode.Domains) =#
  local schedule::Schedule = causalSchedule!(g; keepsArrays, full = FULL[], fixedMask)
  #= a terminate() in a when body or an initial algorithm: the run's stop (`_terminate!`, emitted for such a model only) =#
  #= a when-branch with terminal() among its triggers: the terminal event after the solve (`_terminalEvent!`) =#
  local usesTerminal::Bool = any(w::WhenClass -> _hasOp(w.cond, :terminal), g.whens)
  local hasTerminate::Bool = any(w::WhenClass -> any(e -> _hasOp(e[3], :terminate), w.body), g.whens) ||
                             any(ia::AlgClass -> any(st::Stmt -> _stmtHasOp(st, :terminate), ia.body), g.initAlgs)
  #= the starts computed at each start: a placeholder of the translation's (`placeholderStarts`), or a rule that reads a
     parameter computed at the start =#
  local startsAtEachStart::Bool = placeholderStarts ||
    any(r::Tuple{Symbol, Int, IR} -> _readsParameterOf(r[3], g.startComputed), startRules)
  local (el::InstanceTable, matchRow::Vector{Int}) = (schedule.elements, schedule.matchRow)
  local (batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}, pos::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks) =
    (schedule.batches, schedule.pos, schedule.producer, schedule.loops)
  local large::BitVector = schedule.large
  local pattern::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}} = schedule.pattern
  local solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}} = schedule.solutions
  local (needed::BitVector, invariant::BitVector) = (schedule.needed, schedule.invariant)
  #= a model with when-equations: crossings! with the rows the when-conditions need and those conditions
     (`_conditionRows`), in ColdCode; the kill switch leaves the condition to equations! and whens! =#
  local whenCrossings::Bool = !isempty(g.whens) && _OMBACKEND.envSwitch("OMBACKEND_WHEN_CONDITION_ROWS")
  #= the loops' and blocks' residual functions with one type for every model (`ErasedLoopResidual`, `ErasedBlocks`) =#
  local erasedResiduals::Bool = _OMBACKEND.envSwitch("OMBACKEND_ERASED_RESIDUALS")
  local relNeeded::BitVector = whenCrossings ? _conditionRows(g, el, matchRow, producer, loops, schedule.relNeeded) :
                                               schedule.relNeeded
  local functionAsserts::Bool = _containsErrorCall(functionDefs)
  local assertNeeded::BitVector = _assertRows(g, el, matchRow, producer, loops, invariant, functionAsserts)
  local (initUnknowns::Vector{Int}, nInit::Int, freeCols::Vector{Tuple{String, Int}}) =
    (schedule.initial.matchRow, schedule.initial.nRows, schedule.initial.freeColumns)
  local initialSystem::InitialSystem = schedule.initialSystem
  #= the algebraic variables' places in the code (`_algebraicCodeLayout!`), before any code is made; what the code
     takes from the algebraic numbering (starts, names, the unknowns' ids of loops and blocks) in that order =#
  local slotOf::Vector{Int} = _algebraicCodeLayout!(g, batches, el, matchRow, invariant)
  local a0Code::Vector{Float64} = _inCodeOrder(a0, slotOf)
  local algNamesCode::Vector{String} = _inCodeOrder(algNamesOrdered, slotOf)
  local (initBody::Vector{Any}, _) = _initialResiduals(g)
  #= initial algorithms: code, and what they assign =#
  local initAlgOuts::Set{String} = _initAlgAssigned(g)
  #= the variables of lifted clusters of discrete equations that an initial algorithm gives their initialized values
     (the cluster's initial when-equation, `initial()` true): where the cluster runs at the start's iteration, pre()
     of them is that value, not the start (`initialAlgorithms!`) =#
  local clusterNames::Set{String} = Set{String}()
  for w::WhenClass in g.whens, (kind::Symbol, target::Ref, _) in w.body
    (w.everyEvent && kind === :assign) && push!(clusterNames, target.name)
  end
  local clusterPre::Vector{Int} = Int[]
  for nm::String in sort!(collect(intersect(clusterNames, initAlgOuts)))
    g.vars[nm].kind === :discrete || continue
    #= not an element equations compute (the cluster assigns another element of the array) =#
    append!(clusterPre, k for k in (g.vars[nm].offset + 1):(g.vars[nm].offset + prod(g.vars[nm].dims; init = 1))
                        if !haskey(g.discUnknown, k))
  end
  g.relBase = 0; g.relCount = 0
  #= the initial algorithms in their order: those that compute parameters from parameters before the initial system
     (`_parameterAlgorithms`, `parameterAlgorithms!`), the others after it; a refresh of the equations before an
     early one is the next late one's =#
  local early::BitVector = _parameterAlgorithms(g)
  local earlyAlgs::Vector{AlgClass} = g.initAlgs[early]
  local paramAlgOuts::Set{String} = _initAlgAssigned(g, early)
  local initAlgBody = Any[]
  local paramAlgBody = Any[]
  local (initAlgOrdered::Vector{AlgClass}, planRefresh::BitVector) = _initAlgPlan(g)
  local initAlgRefresh::BitVector = falses(0)
  local carried::Bool = false
  for (k::Int, ia::AlgClass) in enumerate(initAlgOrdered)
    local blk = Expr(:block, _stmtCode(g, ia.body, 0, 0)...)
    local code = ia.nslots == 0 ? _oneColumn(blk) :
      _loopCode(ia.nslots, ia.domain, collect(1:size(ia.domain, 2)), blk)
    if any(e::AlgClass -> e === ia, earlyAlgs)
      push!(paramAlgBody, code)
      carried |= planRefresh[k]
    else
      push!(initAlgBody, code)
      push!(initAlgRefresh, carried || planRefresh[k])
      carried = false
    end
  end
  #= Relation numbering: per class (then per when) a block of nrel x instances. =#
  local relBases::Vector{Int} = Vector{Int}(undef, length(g.classes)); local nRelTotal::Int = 0
  for (ci, c) in enumerate(g.classes)
    relBases[ci] = nRelTotal
    nRelTotal += c.nrel * size(c.domain, 2)
  end
  local whenRelBases::Vector{Int} = Vector{Int}(undef, length(g.whens))
  local whenCondBases::Vector{Int} = Vector{Int}(undef, length(g.whens)); local nWhenInst::Int = 0
  for (wi, w) in enumerate(g.whens)
    whenRelBases[wi] = nRelTotal
    nRelTotal += w.nrel * size(w.domain, 2)
    whenCondBases[wi] = nWhenInst
    nWhenInst += length(_condElements(w.cond)) * size(w.domain, 2)
  end
  local algRelBases::Vector{Int} = Vector{Int}(undef, length(g.algs))
  local algCondBases::Vector{Int} = Vector{Int}(undef, length(g.algs))
  for (ai, a) in enumerate(g.algs)
    algRelBases[ai] = nRelTotal
    nRelTotal += a.nrel * size(a.domain, 2)
    algCondBases[ai] = nWhenInst
    nWhenInst += a.nwhen * size(a.domain, 2)
  end
  #= the outputs of each algorithm instance: algebraic and discrete buffer positions =#
  local discOf = Dict(u => off for (off, u) in g.discUnknown)
  local algOuts = [[Int[] for _ in 1:size(a.domain, 2)] for a in g.algs]
  local algDOuts = [[Int[] for _ in 1:size(a.domain, 2)] for a in g.algs]
  for r in (el.nEq + 1):length(el.class)
    local ai = -el.class[r]
    for u in el.outs[r]
      u <= g.nStates + g.nAlg ? push!(algOuts[ai][el.col[r]], slotOf[u - g.nStates]) : push!(algDOuts[ai][el.col[r]], discOf[u])
    end
  end
  local algTables::AlgorithmTables = AlgorithmTables(algOuts, algDOuts, algRelBases, algCondBases)
  #= the sample() calls of the classes (sample-defined Booleans): their ticks' flags after the when-equations', per
     instance =#
  local classSampleBases::Vector{Int} = zeros(Int, length(g.classes))
  local nClassSamples::Int = sum((w.nsample * size(w.domain, 2) for w in g.whens); init = 0)
  for (ci, c) in enumerate(g.classes)
    classSampleBases[ci] = nClassSamples
    nClassSamples += c.nsample * size(c.domain, 2)
  end
  #= Code: one loop per batch (body: all rows but the time-invariant ones, which equations! takes from invariants!;
     rhsBody: the rows the state derivatives need, condBody: those the relations need, invariantBody: the
     time-invariant ones; Schedule): the invariant rows are compiled in invariants! only. =#
  local body = Any[]; local rhsBody = Any[]
  local invariantBody = Any[]; local condBody = Any[]
  #= the alias equations only the results read one side of (`_resultAliases`): computed at the end of equations!
     (`_aliasValues!`), the classes so taken =#
  local resultAliases::Dict{Int, Tuple{String, String, Bool}} =
    SimCode.Domains._resultAliases(g, IR[r[3] for r in startRules])
  local aliasClasses::Vector{Int} = Int[]
  #= the rows the asserts' checks during a solve compute (`assertRows!`, `_assertRows`) =#
  local assertRowBody = Any[]
  local emit! = function (nslots::Int, domain::Matrix{Int}, batch::Vector{Int}, code::Expr, independent::Bool)
    local checked::Vector{Int} = Int[el.col[r] for r in batch if assertNeeded[r]]
    isempty(checked) ||
      push!(assertRowBody, nslots == 0 ? _oneColumn(copy(code)) :
                                         _loopCode(nslots, domain, checked, copy(code), independent))
    local dynamic::Vector{Int} = Int[el.col[r] for r in batch if !invariant[r]]
    isempty(dynamic) ||
      push!(body, nslots == 0 ? _oneColumn(code) : _loopCode(nslots, domain, dynamic, code, independent))
    local fixed::Vector{Int} = Int[el.col[r] for r in batch if invariant[r]]
    isempty(fixed) ||
      push!(invariantBody, nslots == 0 ? _oneColumn(copy(code)) : _loopCode(nslots, domain, fixed, copy(code), independent))
    local crossing::Vector{Int} = Int[el.col[r] for r in batch if relNeeded[r] && !invariant[r]]
    isempty(crossing) ||
      push!(condBody, nslots == 0 ? _oneColumn(copy(code)) : _loopCode(nslots, domain, crossing, copy(code), independent))
    local need::Vector{Int} = Int[el.col[r] for r in batch if needed[r] && !invariant[r]]
    isempty(need) && return
    push!(rhsBody, nslots == 0 ? _oneColumn(copy(code)) : _loopCode(nslots, domain, need, copy(code), independent))
  end
  #= the loop families: the scheduled blocks' (LoopBlocks), then single instances an equation determines only
     implicitly (nonlinear in its unknown); their solves' code (_loopFamilyCode), the members of each call =#
  local familyBlocks::Vector{Vector{Vector{Int}}} = [Vector{Int}[] for _ in loops.families]
  local familyBases::Vector{Vector{Int}} = [Int[] for _ in loops.families]
  local blockMember::Vector{Int} = zeros(Int, length(loops.blocks))
  for (b, f) in enumerate(_blockFamilies(el, pos, loops))
    push!(familyBlocks[f], loops.blocks[b])
    push!(familyBases[f], initialSystem.blockBase[b])
    blockMember[b] = length(familyBlocks[f])
  end
  #= per unknown of the loops in the initial solve (`InitialSystem`) its guess: (family, position, member) of
     p.loops, (-k, position, 0) of the k-th large block's =#
  local initPlaces::Vector{Tuple{Int, Int, Int}} = fill((0, 0, 0), initialSystem.nLoop)
  local familyTemplates::Vector{Vector{Tuple{Int, Int}}} = copy(loops.families)
  local loopDefs::Vector{Any} = Any[]; local loopBodies::Vector{Any} = Any[]
  local loopResiduals::Dict{Int, Expr} = Dict{Int, Expr}()
  #= where each algebraic element is a loop's first guess (by its index among the algebraic variables): a start
     rule of an algebraic variable sets them (`:a`, a guess computed at the start) =#
  local guessTargets::Dict{Int, Vector{Any}} = Dict{Int, Vector{Any}}()
  local loopFamily!::Function = function (f::Int, template::Vector{Tuple{Int, Int}}, blocks::Vector{Vector{Int}},
                                          bases::Vector{Int})
    local unknownPositions::Vector{Int} = _familyUnknownPositions(template)
    for (m::Int, b::Vector{Int}) in enumerate(blocks), (i::Int, j::Int) in enumerate(unknownPositions)
      local unknown::Int = matchRow[b[j]]
      unknown > g.nStates && push!(get!(() -> Any[], guessTargets, unknown - g.nStates), :(p.loops[$f][$i, $m]))
      bases[m] >= 0 && (initPlaces[bases[m] + i] = (f, i, m))
    end
    local (defs::Vector{Any}, code::Expr, residualBody::Expr) =
      _loopFamilyCode(g, f, template, blocks, el, matchRow, a0, aNominal, relBases, algTables, bases, erasedResiduals,
                      slotOf, a0Code)
    append!(loopDefs, defs)
    push!(loopBodies, code)
    loopResiduals[f] = residualBody
  end
  #= a family's blocks are alike: all large (blockSolve!) or all Newton's =#
  local largeFamily::BitVector = falses(length(familyTemplates))
  for (b, f) in enumerate(_blockFamilies(el, pos, loops))
    largeFamily[f] = large[b]
  end
  foreach(f::Int -> largeFamily[f] ? push!(loopBodies, :(nothing)) :
                                      loopFamily!(f, familyTemplates[f], familyBlocks[f], familyBases[f]),
          eachindex(familyTemplates))
  #= a family's solve for some of its members: its call (`loopFamilySolve!`) with them =#
  local familyCall::Function = (f::Int, ms::Vector{Int}) -> Expr(:call, copy(loopBodies[f]::Expr).args..., ms)
  #= whether a loop is solved in the equations and not in the right-hand side (`ArrayModelCode.loopsOutsideRhs`) =#
  local loopsOutsideRhs::Base.RefValue{Bool} = Base.RefValue(false)
  local callFamily!::Function = function (f::Int, members::Vector{Int}, neededMembers::Vector{Int}, crossingMembers::Vector{Int},
                                          checkedMembers::Vector{Int})
    push!(body, familyCall(f, members))
    length(neededMembers) < length(members) && (loopsOutsideRhs[] = true)
    isempty(neededMembers) || push!(rhsBody, familyCall(f, neededMembers))
    isempty(crossingMembers) || push!(condBody, familyCall(f, crossingMembers))
    isempty(checkedMembers) || push!(assertRowBody, familyCall(f, checkedMembers))
  end
  #= the large blocks, in schedule order: each a residual function (its unknowns placed where the equations read them,
     then its instances' residuals, a loop per class over their columns) and its solver's call (blockSolve!) =#
  local blockBodies::Vector{Expr} = Expr[]
  local blockUnknowns::Vector{Vector{StateRead}} = Vector{StateRead}[]
  local blockPatterns::Vector{Tuple{Vector{Int}, Vector{Int}}} = Tuple{Vector{Int}, Vector{Int}}[]
  local blockGuesses::Vector{Vector{Float64}} = Vector{Float64}[]
  local blockNominals::Vector{Vector{Float64}} = Vector{Float64}[]
  local blockLinear::Vector{Bool} = Bool[]
  local largeBlock!::Function = function (b::Int)
    local rs::Vector{Int} = loops.blocks[b]
    local torn::TornBlock = schedule.torn[b]::TornBlock
    local ids::Vector{Int} = torn.tears
    push!(blockPatterns, torn.pattern)
    push!(blockUnknowns, StateRead[u <= g.nStates ? (:du, u) : (:a, slotOf[u - g.nStates]) for u in ids])
    push!(blockGuesses, Float64[u <= g.nStates ? 0.0 : a0[u - g.nStates] for u in ids])
    push!(blockNominals, Float64[u <= g.nStates ? 1.0 : aNominal[u - g.nStates] for u in ids])
    for (j::Int, u::Int) in enumerate(ids)
      u > g.nStates && push!(get!(() -> Any[], guessTargets, u - g.nStates), :(p.blocks[$(length(blockGuesses))].y[$j]))
    end
    #= affine in its unknowns (all of them: the iteration variables and the explicitly solved ones), by the unknowns'
       variables: the explicit solutions and the residuals each affine (`_affineIn`), so the residuals are affine in the
       iteration variables =#
    local reads::Set{Tuple{String, Bool}} = _unknownVariables(g, Int[matchRow[r] for r in rs])
    local readsUnknown::Function = (r::Ref) -> (r.name, r.der) in reads
    #= an algorithm (a function's call): not affine =#
    local linear::Bool = all(((key, _),) -> key[1] > 0 && _affineIn(last(solutions[key]::Tuple{Ref, IR}), readsUnknown)[1],
                             torn.batches) &&
                         all(i::Int -> _affineIn(g.classes[el.class[rs[i]]].lhs, readsUnknown)[1] &&
                                       _affineIn(g.classes[el.class[rs[i]]].rhs, readsUnknown)[1], torn.residuals)
    push!(blockLinear, linear)
    _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE") &&
      println("[arraycode] block of ", length(rs), " instances torn: ", length(ids), " iteration variables, ",
              length(torn.batches), " explicit batches, ", linear ? "linear" : "nonlinear", "\n[arraycode]   ",
              join(String[_unknownLabel(g, u) for u in ids], ", "), "\n[arraycode]   residuals: ",
              join(String[first(g.classes[el.class[rs[i]]].text, 100) for i in torn.residuals], "; "))
    local parts::Vector{Any} = Any[:(for _j in 1:$(length(ids))
      local _id::Int = $(Int[_codeUnknown(u, g.nStates, slotOf) for u in ids])[_j]
      if _id <= $(g.nStates)
        du[_id] = y[_j]
      else
        a[_id - $(g.nStates)] = y[_j]
      end
    end)]
    #= the explicitly solved instances and the algorithms given the iteration variables, then the residuals =#
    for ((ci, p), batch) in torn.batches
      if ci < 0
        local alg::AlgClass = g.algs[-ci]
        local code::Expr = _algorithmCode(g, -ci, algTables, a0Code)
        push!(parts, alg.nslots == 0 ? _oneColumn(code) : _loopCode(alg.nslots, alg.domain, Int[el.col[rs[i]] for i in batch], code))
        continue
      end
      local c::EqClass = g.classes[ci]
      local (target::Ref, value::IR) = solutions[(ci, p)]::Tuple{Ref, IR}
      g.relBase = relBases[ci]; g.relCount = c.nrel
      local assign::Expr = :($(jl(g, target)) = $(jl(g, value)))
      push!(parts, c.nslots == 0 ? _oneColumn(assign) : _loopCode(c.nslots, c.domain, Int[el.col[rs[i]] for i in batch], assign))
    end
    local byClass::Dict{Int, Vector{Int}} = Dict{Int, Vector{Int}}()
    for (t, i) in enumerate(torn.residuals)
      push!(get!(() -> Int[], byClass, el.class[rs[i]]), t)
    end
    for ci in sort!(collect(keys(byClass)))
      local c::EqClass = g.classes[ci]
      local rows::Vector{Int} = zeros(Int, size(c.domain, 2))
      foreach(t::Int -> (rows[el.col[rs[torn.residuals[t]]]] = t), byClass[ci])
      g.relBase = relBases[ci]; g.relCount = c.nrel
      local code::Expr = :(res[$(rows)[_col]] = $(jl(g, c.lhs)) - $(jl(g, c.rhs)))
      push!(parts, c.nslots == 0 ? _oneColumn(code) :
                   _loopCode(c.nslots, c.domain, Int[el.col[rs[torn.residuals[t]]] for t in byClass[ci]], code))
    end
    push!(blockBodies, Expr(:block, parts...))
    local kb::Int = length(blockBodies)
    #= as the loop families' residuals (`_loopFamilyCode`): `BLOCK_RESIDUALS` in a translate's module =#
    local residual::Expr = erasedResiduals ? :($(_erasedCall)(du, a, u, p, t) ? BLOCK_RESIDUALS[$kb] : $(BlockResidual)(BLOCKS!, $kb)) :
                                             :($(BlockResidual)(BLOCKS!, $kb))
    local call::Expr = :($(blockSolve!)(p.blocks[$kb], $residual, du, a, u, p, t, z, mode, fire))
    #= held by the initial solve: its unknowns from it, its residuals to it (`InitialPass`) =#
    local base::Int = initialSystem.blockBase[b]
    if base >= 0
      foreach(j::Int -> (initPlaces[base + j] = (-kb, j, 0)), eachindex(ids))
      call = :(p.pass.on ? $(_passBlock!)(p.blocks[$kb], $(copy(residual)), p.pass, $base, du, a, u, p, t, z, mode, fire) : $call)
    end
    push!(body, call)
    needed[rs[1]] || (loopsOutsideRhs[] = true)
    needed[rs[1]] && push!(rhsBody, copy(call))
    relNeeded[rs[1]] && push!(condBody, copy(call))
    assertNeeded[rs[1]] && push!(assertRowBody, copy(call))
  end
  for ((ci, p), batch) in batches
    if ci == 0 && large[batch[1]]
      foreach(largeBlock!, batch)
      continue
    end
    if ci == 0
      local members::Vector{Int} = Int[blockMember[b] for b in batch]
      callFamily!(p, members, Int[blockMember[b] for b in batch if needed[loops.blocks[b][1]]],
                  Int[blockMember[b] for b in batch if relNeeded[loops.blocks[b][1]]],
                  Int[blockMember[b] for b in batch if assertNeeded[loops.blocks[b][1]]])
      continue
    end
    if ci < 0
      #= an algorithm: assigned variables start from their start (continuous) or pre
         (discrete) values, then the statements =#
      local ai::Int = -ci
      local alg::AlgClass = g.algs[ai]
      emit!(alg.nslots, alg.domain, batch, _algorithmCode(g, ai, algTables, a0Code), false)
      continue
    end
    local c = g.classes[ci]
    g.sampleBase = classSampleBases[ci]; g.sampleCount = c.nsample
    local solution::Union{Nothing, Tuple{Ref, IR}} = any(r::Int -> (r, matchRow[r]) in el.aliased, batch) ? nothing : solutions[(ci, p)]
    if solution === nothing
      #= nonlinear in its unknown, or reading it through a reference that is it only at some instance: each instance
         solved by Newton on its residual, as a loop of one =#
      push!(familyTemplates, [(ci, p)])
      local f::Int = length(familyTemplates)
      loopFamily!(f, familyTemplates[f], [[r] for r in batch], Int[get(initialSystem.rowBase, r, -1) for r in batch])
      callFamily!(f, collect(1:length(batch)), Int[k for (k, r) in enumerate(batch) if needed[r]],
                  Int[k for (k, r) in enumerate(batch) if relNeeded[r]], Int[k for (k, r) in enumerate(batch) if assertNeeded[r]])
      continue
    end
    local (target::Ref, value::IR) = solution
    if haskey(resultAliases, ci) && target.name == resultAliases[ci][1] &&
       _aliasRootTaken!(g, resultAliases[ci][2], prod(g.vars[target.name].dims; init = 1))
      ci in aliasClasses || push!(aliasClasses, ci)
      continue
    end
    g.relBase = relBases[ci]; g.relCount = c.nrel
    local tinfo = g.vars[target.name]
    local assign = tinfo.kind === :discrete ?
      :(p.d[$(_linear(tinfo, _subscriptCode(g, tinfo, target.name, target.subs)))] = Float64($(jl(g, value)))) :
      :($(jl(g, target)) = $(jl(g, value)))
    emit!(c.nslots, c.domain, batch, assign, _independentRows(el, matchRow, batch))
  end
  #= When-equations: each instance fires when its condition becomes true. =#
  local whenBody = Any[]; local whenConds = Any[]
  #= per when class, the when classes whose bodies write what its condition reads through the equations
     (`_whenDependencies`): while one of them is about to run in a settle, or ran in it, it waits for a pass that
     changes nothing (`_settle!`): what the body wrote reaches the condition through the equations and the lifted
     clusters, a pass each =#
  local whenDeps::Vector{Vector{Int}} = _whenDependencies(g)
  local influencers::Vector{Int} = sort!(unique!(reduce(vcat, whenDeps; init = Int[])))
  #= per when class, its dependencies' condition elements (p.wnew's numbering) as ranges, those of consecutive classes
     joined (`_joinedRanges`): one test over each range, not one per class (ScalableTestSuite's scalarized
     ManyEventsManyConditions: the when on e[1..N] waits for the N whens of the e[i], 2N locals) =#
  local condRanges::Vector{Tuple{Int, Int}} =
    Tuple{Int, Int}[(whenCondBases[wj] + 1, whenCondBases[wj] + length(_condElements(w.cond)) * size(w.domain, 2))
                    for (wj, w) in enumerate(g.whens)]
  local holdRanges::Vector{Vector{Tuple{Int, Int, String}}} =
    Vector{Tuple{Int, Int, String}}[_joinedRanges(deps, condRanges) for deps in whenDeps]
  local pendCode = Any[]
  for (lo::Int, hi::Int, name::String) in sort!(unique!(reduce(vcat, holdRanges; init = Tuple{Int, Int, String}[])))
    push!(pendCode, :(local $(Symbol("_pend", name)) = $(_pending)(p, $lo, $hi)))
    push!(pendCode, :(local $(Symbol("_ran", name)) = $(_ranIn)(p, $lo, $hi)))
  end
  #= the when-bodies' calls that read an external object, one entry per branch that has any: its when-equation and the
     calls (`objectCall!`, `replayObjects!`) =#
  local objectCalls = Tuple{Int, Expr}[]
  #= sample(start, interval): per instance, code for its start and interval from the parameters,
     run after the initialization (a start may be a parameter with fixed = false that an initial
     algorithm computes: CDL Logical.Sources.Pulse) =#
  local sampleSchedule = Any[]
  for (wi, w) in enumerate(g.whens)
    g.relBase = whenRelBases[wi]; g.relCount = w.nrel
    g.sampleBase = length(sampleSchedule); g.sampleCount = w.nsample
    if w.nsample > 0
      local samples = Dict{Int, Op}()
      _collectSamples!(samples, w.cond)
      #= read in the body too (a lifted cluster's `y := sample(t0, period)`) =#
      foreach(b -> _collectSamples!(samples, b[3]), w.body)
      for j in 1:size(w.domain, 2), id in 1:w.nsample
        local sx = samples[id]
        (_parametersOnly(g, sx.args[1]) && _parametersOnly(g, sx.args[2])) ||
          ns("sample() with a start or interval that is not a parameter expression")
        local k = length(sampleSchedule) + 1
        local slots = [:($(jl(g, Slot(r))) = $(w.domain[r, j])) for r in 1:size(w.domain, 1)]
        push!(sampleSchedule, Expr(:let, Expr(:block, slots...),
                                   :(p.state.sampleStart[$k] = Float64($(jl(g, sx.args[1])));
                                     p.state.sampleInterval[$k] = Float64($(jl(g, sx.args[2]))))))
      end
    end
    local branchConds = (w.cond isa Op && w.cond.op === :elsewhen) ? w.cond.args : IR[w.cond]
    local stmtsOf = [Any[] for _ in branchConds]
    #= the branch of each entry of the body (`_branchOfEntries`), and the entries of each branch, once =#
    local branchOf::Vector{Int} = _branchOfEntries(w.starts, length(w.body))
    local entriesOf::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in branchConds]
    for (i::Int, b::Int) in enumerate(branchOf)
      b in eachindex(entriesOf) && push!(entriesOf[b], i)
    end
    #= per branch: the number of its object calls (0: none) and the calls =#
    local callIds::Vector{Int} = zeros(Int, length(branchConds))
    for b in eachindex(branchConds)
      local reads::Vector{Any} = Any[jl(g, w.body[i][3]) for i in entriesOf[b]
                                     if w.body[i][1] !== :reinit && w.body[i][1] !== :switch && _hasOp(w.body[i][3], :object)]
      isempty(reads) && continue
      push!(objectCalls, (wi, Expr(:block, reads...)))
      callIds[b] = length(objectCalls)
    end
    #= per branch: its pure calls made in more than one of its assignments, each once (`_branchCallMemos`) =#
    local memosOf::Vector{IdDict{Op, Symbol}} =
      IdDict{Op, Symbol}[_branchCallMemos(g, w.body, entriesOf[b], b, wi) for b in eachindex(branchConds)]
    for (i, (kind, target, value)) in enumerate(w.body)
      local b = branchOf[i] == 0 ? nothing : branchOf[i]
      if kind === :call
        #= a call statement (Modelica.Utilities.Streams.print), alone or under an if: once per sweep of the event
           iteration (p.state.whenMemo), as the body fires once in an instant; the passes rerun a fired body, and each
           pass printed again (ScalableTestSuite BreakerNetwork_3_Array: 9 lines for its 2 breakers that open). An
           assert checks every pass's values; a temporary (`setlocal`) is read by the statements after it =#
        local once::Bool = _hasOp(value, :fcall) &&
                           !any(op -> _hasOp(value, op), (:setlocal, :assertcall, :structural, :object))
        push!(stmtsOf[b], once ? :(get!(() -> ($(jl(g, value)); nothing), p.state.whenMemo, ($wi, $i, _col))) :
                                 jl(g, value))
        continue
      end
      local info = g.vars[target.name]
      local idx = _subscriptCode(g, info, target.name, target.subs)
      if kind === :reinit
        push!(stmtsOf[b], :(p.ureinit[$(_linear(info, idx))] = $(jl(g, value))))
      elseif kind === :switch
        #= a dynamic state set's switch: the state takes the newly selected candidate's value with the selection
           matrix the body assigns, not after the sweep. A pass with the new selection and the old state read
           the candidates wrong (the state another candidate's value): the switch fired back, and the event
           iteration did not settle (PendulumArray at t = 0.356) =#
        push!(stmtsOf[b], :(p.ureinit[$(_linear(info, idx))] = $(jl(g, value))))
        push!(stmtsOf[b], :(u[$(_linear(info, idx))] = p.ureinit[$(_linear(info, idx))]))
      elseif _callOfParameters(g, value)
        #= a call of parameters only: once per pass of the event iteration (p.state.whenMemo), as the body
           fires once in an instant; the passes rerun a fired body, and an impure function (MSL
           impureRandom(id)) gave a new value in each: the initial events of ImpureGenerator never
           settled. A pure one gives the same value. =#
        push!(stmtsOf[b], :(p.d[$(_linear(info, idx))] = Float64(get!(() -> $(jl(g, value)), p.state.whenMemo, ($wi, $i, _col)))))
      else
        push!(stmtsOf[b], :(p.d[$(_linear(info, idx))] = Float64($(jl(g, _withCallMemos(value, memosOf[b]))))))
      end
    end
    local elems = _condElements(w.cond)
    local ks = [:($(whenCondBases[wi]) + (_col - 1) * $(length(elems)) + $j) for j in eachindex(elems)]
    local cond = Expr(:block, [:(p.wnew[$k] = $(jl(g, e))) for (k, e) in zip(ks, elems)]...)
    #= when c1 then ... elsewhen c2 then ...: the first branch whose condition rose =#
    local inst = nothing
    local pos = 1
    local rises = Any[]
    for bc in branchConds
      local n = length(_condElements(bc))
      #= the first element that rose, in the elements' order (`any` stops there as `||` does) =#
      push!(rises, w.everyChange ? _orAll(Any[:(p.wnew[$k]) for k in ks[pos:(pos + n - 1)]]) :
                   n > WIDE_WHEN_CONDITION ? :($(_rose)(p, $(ks[pos]), $(ks[pos + n - 1]))) :
                   foldl((x, y) -> :($x || $y), [:(p.wnew[$k] && !p.wcond[$k]) for k in ks[pos:(pos + n - 1)]]))
      pos += n
    end
    for b in length(branchConds):-1:1
      local logged::Vector{Any} = callIds[b] == 0 ? Any[] :
        Any[:(push!(p.state.objectLog, (Float64(t), $(callIds[b]), _col))),
            :(p.state.objectAt = length(p.state.objectLog))]
      local memoLocals::Vector{Any} = Any[:(local $(m) = nothing) for m in sort!(unique(values(memosOf[b])))]
      local blk = Expr(:block, logged..., memoLocals..., _rollWhenBody(stmtsOf[b])..., :(_fired = true),
                       (!(wi in influencers || w.everyChange) ? Any[] : length(ks) > WIDE_WHEN_CONDITION ?
                          Any[:(for _wk in ($(ks[1])):($(ks[end])); p.state.whenFired[_wk] = true; end)] :
                          Any[:(p.state.whenFired[$k] = true) for k in ks])...)
      #= a lifted cluster of discrete equations (`everyEvent`): wherever the discrete equations run in event mode, at
         every pass of every event and of the start's iteration (pre() the initial values), its conditions the events'
         sources =#
      #= it waits while one of them is about to run, and after one ran until a pass changed nothing (`quiet`) =#
      local hold = isempty(whenDeps[wi]) ? nothing :
        :($(_orAll(Any[Symbol("_pend", r[3]) for r in holdRanges[wi]])) ||
          !p.state.quiet && $(_orAll(Any[Symbol("_ran", r[3]) for r in holdRanges[wi]])))
      local guard = w.everyEvent ? :(mode || p.state.forced) :
                    hold === nothing ? :(fire && ($(rises[b]))) :
                    :(fire && ($(rises[b])) && !($hold && (p.state.deferred = true)))
      #= an algorithm section's (`everyChange`) that ran in an earlier pass of the settle, its inputs back at their
         pre() now (one true in a pass only, before what it reads had settled): its targets back too =#
      (w.everyChange && inst === nothing) &&
        (inst = Expr(b == 1 ? :if : :elseif, :(fire && !$(_orAll(rises)) && $(_orAll(Any[:(p.state.whenFired[$k]) for k in ks]))),
                     Expr(:block, _restored(stmtsOf[b])..., Any[:(p.state.whenFired[$k] = false) for k in ks]...)))
      inst = inst === nothing ? Expr(:if, guard, blk) :
        Expr(b == 1 ? :if : :elseif, guard, blk, b == 1 && inst.head === :if ? Expr(:elseif, inst.args...) : inst)
    end
    push!(whenConds, w.nslots == 0 ? _rolledColumn(cond) : _loopCode(w.nslots, w.domain, collect(1:size(w.domain, 2)), cond))
    push!(whenBody, w.nslots == 0 ? _oneColumn(inst) : _loopCode(w.nslots, w.domain, collect(1:size(w.domain, 2)), inst))
  end
  #= the object calls of one logged firing: its entry `_id`, its instance `_which` =#
  local objectCases::Vector{Any} = Any[]
  for (id::Int, (wi::Int, calls::Expr)) in enumerate(objectCalls)
    local w::WhenClass = g.whens[wi]
    local one::Expr = :(if _col == _which; $calls; end)
    local instances::Expr = w.nslots == 0 ? _oneColumn(one) :
      _loopCode(w.nslots, w.domain, collect(1:size(w.domain, 2)), one)
    push!(objectCases, :(if _id == $id; $instances; end))
  end
  #= the classes' sample() calls (classSampleBases), after the when-equations' =#
  for (ci, c) in enumerate(g.classes)
    c.nsample > 0 || continue
    local samples::Dict{Int, Op} = Dict{Int, Op}()
    _collectSamples!(samples, c.lhs)
    _collectSamples!(samples, c.rhs)
    for j in 1:size(c.domain, 2), id in 1:c.nsample
      local sx::Op = samples[id]
      (_parametersOnly(g, sx.args[1]) && _parametersOnly(g, sx.args[2])) ||
        ns("sample() with a start or interval that is not a parameter expression")
      local k::Int = length(sampleSchedule) + 1
      k == classSampleBases[ci] + (j - 1) * c.nsample + id || error("array code: the samples' numbering")
      local slots::Vector{Expr} = Expr[:($(jl(g, Slot(r))) = $(c.domain[r, j])) for r in 1:size(c.domain, 1)]
      push!(sampleSchedule, Expr(:let, Expr(:block, slots...),
                                 :(p.state.sampleStart[$k] = Float64($(jl(g, sx.args[1])));
                                   p.state.sampleInterval[$k] = Float64($(jl(g, sx.args[2]))))))
    end
  end
  #= Asserts: each instance checked at the start and after every step. =#
  local assertBody = Any[]
  local assertTexts = copy(g.assertTexts)   #= the algorithms' asserts first (their numbers) =#
  local nAssertInst = 0
  for a in g.asserts
    push!(assertTexts, (a.condition, a.message, a.warning))
    local base = nAssertInst
    local k = length(assertTexts)
    local inst = :(($(jl(g, a.cond))) || $(_assertFailed)(p, $k, $base + _col, t, $(jl(g, a.msg))))
    push!(assertBody, a.nslots == 0 ? _oneColumn(inst) : _loopCode(a.nslots, a.domain, collect(1:size(a.domain, 2)), inst))
    nAssertInst += size(a.domain, 2)
  end
  #= the relations of the asserts' conditions on continuous values as crossings (assertCrossings!), each instance's:
     a violation that starts and ends within a step is found where it starts (the scalarized path's too) =#
  local crossBody = Any[]
  local nCross = 0
  for a in g.asserts
    local rels::Vector{Tuple{Union{Nothing, IR}, IR, IR}} = _assertRelations!(Tuple{Union{Nothing, IR}, IR, IR}[], g, a.cond, nothing)
    isempty(rels) && continue
    local (base, nc) = (nCross, length(rels))
    local crossing::Function = (reached::Union{Nothing, IR}, l::IR, r::IR) -> begin
      local zc = :(Float64($(jl(g, l))) - Float64($(jl(g, r))))
      reached === nothing ? zc : :($(jl(g, reached)) ? $zc : 1.0)
    end
    local inst = Expr(:block, Any[:(out[$base + (_col - 1) * $nc + $j] = $(crossing(rel...))) for (j, rel) in enumerate(rels)]...)
    push!(crossBody, a.nslots == 0 ? _oneColumn(inst) : _loopCode(a.nslots, a.domain, collect(1:size(a.domain, 2)), inst))
    nCross += nc * size(a.domain, 2)
  end
  local initAssertBody = Any[]
  for a in g.initAsserts
    push!(assertTexts, (a.condition, a.message, a.warning))
    local base = nAssertInst
    local k = length(assertTexts)
    local inst = :(($(jl(g, a.cond))) || $(_assertFailed)(p, $k, $base + _col, t, $(jl(g, a.msg))))
    push!(initAssertBody, a.nslots == 0 ? _oneColumn(inst) : _loopCode(a.nslots, a.domain, collect(1:size(a.domain, 2)), inst))
    nAssertInst += size(a.domain, 2)
  end
  LAST_STATS[] = (classes = length(g.classes), whens = length(g.whens), asserts = length(g.asserts), instances = length(el.class), batches = length(batches),
                  states = g.nStates, algebraics = g.nAlg, discretes = g.nDiscrete, relations = nRelTotal,
                  jacobianEntries = pattern === nothing ? -1 : length(pattern[1]))
  local nStates = g.nStates
  local nAlg = g.nAlg
  #= the starts that read a parameter, computed again from the parameter values (before the layout: their parameters
     are in it) =#
  local startStmts::Vector{Any} = Any[]
  #= a discrete variable's start that reads a parameter the initialization or the initial algorithms compute
     (fixed = false): again after them, but where an initial algorithm assigns the variable =#
  local freeStartStmts::Vector{Any} = Any[]
  local free::Set{String} = Set{String}(g.freeParams)
  local initAssigned::Set{String} = _initAlgAssigned(g)
  local discreteOwner::Dict{Int, String} = Dict{Int, String}()
  for (nm, info) in g.vars
    info.kind === :discrete || continue
    for j in 1:prod(info.dims; init = 1)
      discreteOwner[info.offset + j] = nm
    end
  end
  for (buffer, k, x) in startRules
    local v = jl(g, x)
    if buffer === :a
      #= an algebraic variable's start: the first guess of the loops that iterate on it =#
      foreach(target -> push!(startStmts, :($target = Float64($v))), get(guessTargets, k, Any[]))
      continue
    end
    push!(startStmts, buffer === :u ? :(u0[$k] = Float64($v)) : :(p.d[$k] = Float64($v); p.dpre[$k] = p.d[$k]))
    (buffer === :d && _readsParameterOf(x, free) && !(get(discreteOwner, k, "") in initAssigned)) &&
      push!(freeStartStmts, :(p.d[$k] = Float64($v); p.dpre[$k] = p.d[$k]))
  end
  #= the delays of continuous arguments or of a time that is not of parameters (`_stepKwargs`), and the shortest of their times the translated parameter values give (not
     of parameters the initialization or the start computes): the solver's largest step (`_stepKwargs`) =#
  local minDelay::Float64 = Inf
  local continuousDelays::Bool = false
  #= constant between events through algebraic variables too: MSL Digital's TransportDelay, `xr = Integer(pre(x))` and
     `delay(xr, delayTime)`; its FlipFlop took a step per delay time, 250000 of 0.001 s =#
  local held::Set{String} = isempty(g.delays) ? Set{String}() : _heldAlgebraics(g, el, matchRow; discretes = true)
  local (delayBody::Vector{Any}, nDelays::Int) = _delayRecords(g, held)
  for site::DelaySite in g.delays
    (_heldArgument(g, site, held) && _parametersOnly(g, site.time)) && continue
    continuousDelays = true
    any((r::Ref) -> r.name in g.freeParams || r.name in g.startComputed, SimCode.Domains.accesses!(Ref[], site.time)) &&
      continue
    for col::Int in 1:size(site.domain, 2)
      local delayTime::Any = try
        _evalStatic(g, site.time, site.domain, col; structural = false)
      catch
        nothing   #= no bound from it: a time that reads a variable, or does not evaluate =#
      end
      (delayTime isa Real && delayTime > 0) && (minDelay = min(minDelay, Float64(delayTime)))
    end
  end
  local usedParams = collect(keys(g.paramSyms))
  #= a model without continuous unknowns (its one state the `\$dummy` it is given to be integrated): its parameters
     are its result, as the scalar route keeps them (`eliminateDeadParameters`): every parameter with a value in the
     layout, those no equation reads too (MSL readRealParameterModel: J, phi_rel0, w_rel0 read from a file, which its
     reference compares); no locals of them =#
  if stateNamesOrdered == String["\$dummy"] && isempty(algNamesOrdered)
    for (nm::String, info::VarInfo) in g.vars
      (info.kind === :param && info.var.value !== nothing) && _paramValue!(g, nm)
    end
  end
  local (paramOrder, rules, bindingKinds) = _parameterRules(g)
  local objectDefs::Vector{Any} = _objectDefinitions(g, modelName, owner, Symbol[rule[1]::Symbol for rule in rules])
  #= Layout of the flat parameter vector: (symbol, offset, length, dims), Julia (column-major)
     order inside an array. =#
  local layout::Vector{Tuple{Symbol, Int, Int, Vector{Int}}} =
    Vector{Tuple{Symbol, Int, Int, Vector{Int}}}(undef, length(paramOrder))
  local layoutOf = Dict{String, Tuple{Int, Int}}()
  local poff = 0
  for (k, nm) in enumerate(paramOrder)
    local v = g.params[nm]
    local len = v isa AbstractArray ? length(v) : 1
    layout[k] = (g.paramSyms[nm], poff, len, v isa AbstractArray ? collect(size(v)) : Int[])
    layoutOf[nm] = (poff, len)
    poff += len
  end
  #= the result-only alias equations taken out of the classes' code (`aliasClasses`): at the end of equations!, one call
     with their table, after everything else there wrote the roots =#
  if !isempty(aliasClasses)
    local aliasTable::Vector{NTuple{5, Int}} =
      _aliasTable(g, Tuple{String, String, Bool}[resultAliases[ci] for ci in aliasClasses], layoutOf)
    push!(body, :($(_aliasValues!)(a, u, p.values, $(aliasTable))))
  end
  #= the translated values as the flat vector (FLAT_PARAMETERS, as flatParameters lays them out): a run without
     overrides takes a copy =#
  local flatValues::Vector{Float64} = zeros(poff)
  for nm in paramOrder
    local (off::Int, len::Int) = layoutOf[nm]
    local v::Any = g.params[nm]
    v isa AbstractArray ? (flatValues[(off + 1):(off + len)] .= Float64.(vec(v))) : (flatValues[off + 1] = Float64(v))
  end
  #= a parameter the translation has no value of is computed at each start (parameterValues) from its binding: it needs
     the binding as code (a call with a function argument, a comprehension over such an array have none) and sizes or
     subscripts nothing; one with a value that reads it keeps that value (the translation computed it without it) =#
  local computable::Set{Symbol} = Set{Symbol}(sym for (sym, _, code) in rules if code !== nothing)
  for nm in g.startComputed
    nm in g.structural && ns("parameter $(nm), computed at the start, used structurally")
    (haskey(g.paramSyms, nm) && !(g.paramSyms[nm] in computable)) &&
      ns("the value of parameter $(nm): computed at the start, and its binding has no array code")
  end
  for nm in g.freeParams
    nm in g.structural && ns("parameter $(nm) with fixed = false used structurally")
    haskey(layoutOf, nm) || continue
  end
  local freeSyms::Set{Symbol} = Set{Symbol}(g.paramSyms[f] for f in g.freeParams if haskey(g.paramSyms, f))
  for (_, deps, _) in rules
    any(d -> d in freeSyms, deps) && ns("a parameter binding depends on a parameter with fixed = false")
  end
  local initStates = Int[k for k in initUnknowns if 0 < k <= g.nStates]
  local initParams = Int[layoutOf[freeCols[k - g.nStates][1]][1] + freeCols[k - g.nStates][2] for k in initUnknowns if k > g.nStates]
  #= the initial equations' instances of the square system, and those beyond the free states (matched to none:
     checked at the solution, `checkRedundantInitial`), with their equations' texts =#
  local initRows::Vector{Int} = findall(!=(0), initUnknowns)
  local initRedundant::Vector{Int} = findall(==(0), initUnknowns)
  local initTexts::Vector{String} = String[c.text for c in g.initClasses for _ in 1:size(c.domain, 2)]
  local redundantTexts::Vector{String} = String[first(initTexts[r], 120) for r in initRedundant]
  local initSteady::Vector{Bool} = Bool[_isSteady(c.lhs, c.rhs) || _isSteady(c.rhs, c.lhs) for c in g.initClasses for _ in 1:size(c.domain, 2)]
  #= the scalar parameters the initial algorithms computed, from their locals to p.values =#
  local initAlgWriteBack = Any[:(p.values[$(layoutOf[nm][1] + 1)] = $(g.paramSyms[nm]))
                               for nm in sort!(collect(initAlgOuts))
                               if nm in g.freeParams && haskey(layoutOf, nm) && !(g.params[nm] isa AbstractArray)]
  local paramAlgWriteBack = Any[:(p.values[$(layoutOf[nm][1] + 1)] = $(g.paramSyms[nm]))
                                for nm in sort!(collect(paramAlgOuts))
                                if nm in g.freeParams && haskey(layoutOf, nm) && !(g.params[nm] isa AbstractArray)]
  #= the initial algorithms in their order; before one that reads what the equations compute from an earlier one's
     assignments (`_initAlgPlan`), the equations again, with the parameters assigned so far. The first pass notes an
     error there and goes on (what the algorithms assign is still at its start); the second pass rethrows it. =#
  local initAlgCode = Any[]
  for (k::Int, body::Any) in enumerate(initAlgBody)
    initAlgRefresh[k] &&
      push!(initAlgCode, Expr(:block, initAlgWriteBack..., quote
        try
          equations!(du, a, u, p, t, $(NO_CROSSINGS), true)
        catch err
          (guarded && err isa OMBackend.CodeGeneration._RHS_STEP_ERRORS) || rethrow()
          refreshFailed = true
        end
      end))
    push!(initAlgCode, body)
  end
  local paramLocals::Vector{Any} = Vector{Any}(undef, length(usedParams))
  local places::ParameterPlaces = ParameterPlaces()
  for (k, nm) in enumerate(usedParams)
    local info = g.vars[nm]
    local (off, len) = layoutOf[nm]
    local sym = g.paramSyms[nm]
    if g.params[nm] isa AbstractArray
      local dims = size(g.params[nm])
      places[sym] = (off, collect(Int, dims))
      paramLocals[k] = length(dims) == 1 ? :(local $sym = view(p.values, $(off + 1):$(off + len))) :
                                           :(local $sym = reshape(view(p.values, $(off + 1):$(off + len)), $(dims...)))
    else
      paramLocals[k] = :(local $sym = $(_discreteRead(info, :(p.values[$(off + 1)]))))
    end
  end
  #= the parameters' locals by what they are: an array's view, a Float64 read as it is, a discrete one (`_discreteRead`) =#
  local parameters::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}(
    _localName(l) => haskey(places, _localName(l)) ? :array : l.args[1].args[2].head === :ref ? :real : :other for l in paramLocals)
  for stmts::Vector{Any} in (body, rhsBody, condBody, invariantBody, assertRowBody, whenBody, whenConds, assertBody, crossBody)
    _flatParameters!(stmts, places)
  end
  map!(code::Expr -> _flatParameters(code, places)::Expr, blockBodies, blockBodies)
  map!(code::Expr -> _flatParameters(code, places)::Expr, values(loopResiduals))
  #= the translated values by symbol: a Dict, not a NamedTuple (one type per model: EngineV6's 202 fields, the code's
     `hash` and the overrides' path compiled for it) =#
  local paramValues::Dict{Symbol, Any} = Dict{Symbol, Any}(g.paramSyms[k] => g.params[k] for k in paramOrder)
  #= Element names of the parameters, for overrides of single elements. =#
  local paramElements = Dict{String, Tuple{Symbol, Tuple}}()
  local paramNames = Dict{String, Symbol}()
  #= the canonical names (dots as underscores) too, where they name one parameter or element only (`c.k` and `c_k`
     do not) =#
  local canonicalNames = Dict{String, Vector{Symbol}}()
  local canonicalElements = Dict{String, Vector{Tuple{Symbol, Any}}}()
  for nm in paramOrder
    local sym = g.paramSyms[nm]
    paramNames[nm] = sym
    push!(get!(Vector{Symbol}, canonicalNames, _OMBACKEND.canonicalName(nm)), sym)
    local info = g.vars[nm]
    isempty(info.dims) && continue
    local subs = vec([reverse(t) for t in Iterators.product(reverse([1:d for d in info.dims])...)])
    for (en, t) in zip(info.var.names, subs)
      paramElements[en] = (sym, t)
      push!(get!(Vector{Tuple{Symbol, Any}}, canonicalElements, _OMBACKEND.canonicalName(en)), (sym, t))
    end
  end
  for (cn, syms) in canonicalNames
    (length(syms) == 1 && !haskey(paramNames, cn) && !haskey(paramElements, cn)) && (paramNames[cn] = syms[1])
  end
  for (cn, els) in canonicalElements
    (length(els) == 1 && !haskey(paramElements, cn) && !haskey(paramNames, cn)) && (paramElements[cn] = els[1])
  end
  #= structural parameters, and the ones a start reads that the array code does not compute =#
  local fixedParams = Symbol[g.paramSyms[nm] for nm in paramOrder
                             if nm in g.structural || nm in startFixed]
  #= one structural or without a rule that reads, through bindings, a parameter the start time gives: its value could
     not follow it =#
  local fromStart::Set{Symbol} = Set{Symbol}(g.paramSyms[nm] for nm in keys(g.startBindings) if haskey(g.paramSyms, nm))
  for (sym, deps, code) in rules
    (sym in fromStart || !any(d -> d in fromStart, deps)) && continue
    push!(fromStart, sym)
    (code === nothing || sym in fixedParams) && ns("parameter $(sym) reads one the start time gives and cannot follow it")
  end
  #= the rules as three vectors (`_parameterRules`): the names and reads as values; a binding's code a named function,
     each its own top-level definition (closures in one statement lower in quadratic time: MSL FullRobot's 465) =#
  local ruleSymbols::Vector{Symbol} = Symbol[rule[1]::Symbol for rule in rules]
  local ruleDeps::Vector{Vector{Symbol}} = Vector{Symbol}[rule[2]::Vector{Symbol} for rule in rules]
  local ruleDefs::Vector{Expr} = Expr[]
  local ruleFunctions::Vector{Any} = Vector{Any}(undef, length(rules))
  for (k::Int, rule) in enumerate(rules)
    local code::Union{Nothing, Expr} = rule[3]
    if code === nothing
      ruleFunctions[k] = nothing
    else
      local ruleName::Symbol = Symbol("PARAMETER_RULE_", k)
      push!(ruleDefs, :(function $(ruleName)(vals) $(code.args[2]) end))
      ruleFunctions[k] = ruleName
    end
  end
  #= the Jacobian constant between events: kept by `ColoredJacobian` while the values it is fixed by stay =#
  local constantJacobian::Bool = pattern !== nothing && _constantJacobian(g, el, matchRow, needed)
  (constantJacobian && _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE")) && println("[arraycode] Jacobian constant between events")
  local paramsType::UnionAll = ArrayModelParameters
  #= the model's functions the common entry code calls, by the fields of `ArrayEntryFunctions` =#
  local entryFunctions::Dict{Symbol, Any} = Dict{Symbol, Any}(
    :parameterStarts! => :parameterStarts!, :parameterAlgorithms! => :parameterAlgorithms!,
    :initialAlgorithmsPass! => :initialAlgorithmsPass!,
    :freeParameterStarts! => (isempty(freeStartStmts) ? _noEntryFunction : :freeParameterStarts!),
    :sampleSchedule! => :sampleSchedule!, :checkInitialAsserts => :checkInitialAsserts, :invariants! => :invariants!,
    :assertCrossings! => (nCross == 0 ? _noEntryFunction : :assertCrossings!), :rhs! => :RHS!,
    :jacobianPattern => :jacobianPattern, :overriddenParameters => :PARAMETERS)
  #= the large functions' statements in functions of bounded size (_splitStatements), the calls of the functions not
     called as impure shared in each (`_shareCalls`) =#
  local pure::Set{Symbol} = union(Set{Symbol}(Symbol(nm) for nm::String in keys(g.functions) if !(nm in g.impure)),
                                  _PURE_MATH)
  local (eqDefs::Vector{Expr}, eqStmts::Vector{Any}) =
    _splitStatements(:equations!, Symbol[:du, :a, :u, :p, :t, :z, :mode, :fire], Symbol[], paramLocals,
                     _shareSubexpressions(_rollRuns(body)); fired = true, pure, limit = COLD_CHUNK_NODES[])
  local (rhsDefs::Vector{Expr}, rhsStmts::Vector{Any}) =
    _splitStatements(:RHS!, Symbol[:du, :u, :p, :t], Symbol[:a, :z, :mode, :fire], paramLocals,
                     _shareSubexpressions(_rollRuns(rhsBody; tables = false)); fired = true, pure)
  #= the event callback's condition: a cold function, in parts of the cold functions' size =#
  local (condDefs::Vector{Expr}, condStmts::Vector{Any}) =
    _splitStatements(:crossings!, Symbol[:du, :a, :u, :p, :t, :z, :mode], Symbol[:fire], paramLocals,
                     _shareSubexpressions(_rollRuns(condBody; tables = false)); fired = true, pure,
                     limit = COLD_CHUNK_NODES[])
  local (invDefs::Vector{Expr}, invStmts::Vector{Any}) =
    _splitStatements(:invariants!, Symbol[:a, :p], Symbol[], paramLocals, _shareSubexpressions(_rollRuns(invariantBody));
                     fired = false, pure, limit = COLD_CHUNK_NODES[])
  local (assertRowDefs::Vector{Expr}, assertRowStmts::Vector{Any}) =
    _splitStatements(:assertRows!, Symbol[:du, :a, :u, :p, :t], Symbol[:z, :mode, :fire], paramLocals,
                     _shareSubexpressions(_rollRuns(assertRowBody)); fired = true, pure, limit = COLD_CHUNK_NODES[])
  local realOutputs::Dict{Symbol, Vector{Bool}} = Dict{Symbol, Vector{Bool}}(Symbol(f) => v for (f, v) in g.realOutputs)
  local sizes::Dict{Symbol, Int} = Dict{Symbol, Int}(:a => g.nAlg, :u => g.nStates, :du => g.nStates)
  local splitDefs::Vector{Expr} =
    vcat(rhsDefs, Vector{Expr}[_blockFunctions(k, code.args, blockUnknowns[k], paramLocals, parameters, pure, realOutputs, sizes)
                               for (k, code) in enumerate(blockBodies)]...)
  #= The relations' crossing functions into z (and their values, in mode): only what the relations need, on p.abuf
     (the invariant values from invariants!). A model with when-equations (`whenCrossings`): what its when-conditions
     and discrete values need too, then the when-conditions (into p.wnew, their crossing functions into z), as whens!
     evaluates them; the event callback's condition at each of a step's points (`conditions!`), which evaluated all
     the equations there. =#
  local crossingsDef::Expr = :(function crossings!(du, a, u, p, t, z, mode::Bool)
                                 $(paramLocals...)
                                 local fire::Bool = false; local _fired::Bool = false
                                 @inbounds begin
                                   $(condStmts...)
                                   $((whenCrossings ? _rollRuns(Any[copy(c) for c in whenConds]; tables = false,
                                                                regroup = false) : Any[])...)
                                 end
                                 return nothing
                               end)
  #= equations! and invariants! with their parts: the model module's submodule ColdCode =#
  local coldDefs::Vector{Expr} = vcat(eqDefs, invDefs, assertRowDefs, condDefs)
  local coldNames::Vector{Symbol} = vcat(Symbol[:equations!, :invariants!, :assertRows!, :whens!, :crossings!, :checkAsserts, :assertCrossings!],
                                         Symbol[_definedName(d) for d in coldDefs])
  local code = quote
    using DifferentialEquations
    using OrdinaryDiffEq
    import Symbolics
    import NonlinearSolve
    import ADTypes
    import LinearAlgebra
    #= the MTK path's function code names it (algorithmic.jl: an output array's growth) =#
    const OMBackend = $(_OMBACKEND)

    $(functionDefs...)
    $(loopDefs...)
    $(splitDefs...)
    $([_loopResidualFunction(f, body, paramLocals, pure) for (f, body) in sort!(collect(loopResiduals); by = first)]...)
    $(_loopResidualsFunction(sort!(collect(keys(loopResiduals)))))
    $((erasedResiduals && !isempty(loopResiduals)) ? :(const LOOP_RESIDUAL = $(ErasedLoopResidual)(LOOPRES!)) : nothing)
    $(_blocksFunction(length(blockBodies)))
    #= the blocks' residuals of a translate's module: with one type for every model (`ErasedBlocks`) where the blocks
       are small; a large block's own (MSL EngineV6's 13 blocks, one of 4 parts: its first simulate compiled 0.38 s
       longer behind the function pointer) =#
    $((erasedResiduals && !isempty(blockBodies)) ?
      (sum(_nodeCount, blockBodies; init = 0) < CHUNK_NODES[] ?
         :(const BLOCK_RESIDUALS = $(BlockResidual){$(ErasedBlocks)}[
             $(BlockResidual)($(ErasedBlocks)(BLOCKS!), k) for k in 1:$(length(blockBodies))]) :
         :(const BLOCK_RESIDUALS = [$(BlockResidual)(BLOCKS!, k) for k in 1:$(length(blockBodies))])) : nothing)
    #= the time-invariant algebraic variables' places (`keptInvariants!`) =#
    const INVARIANT_SLOTS = $(_slotRanges(sort!(Int[slotOf[matchRow[r] - g.nStates] for r in findall(invariant)])))
    const STATE_NAMES = $(stateNamesOrdered)
    #= the states' nominal values, 1 where none is given: the scales of their absolute tolerances =#
    const STATE_NOMINALS = $(Float64[x == 0 ? 1.0 : abs(x) for x in uNominal])
    const ALGEBRAIC_NAMES = $(algNamesCode)
    const DISCRETE_NAMES = $(discreteNamesOrdered)
    const STATE_INDEX = $(_nameIndex(stateNamesOrdered))
    const ALGEBRAIC_INDEX = $(_nameIndex(algNamesCode))
    const DISCRETE_INDEX = $(_nameIndex(discreteNamesOrdered))
    #= the discrete variables the algorithms assign: computed in equations!, between the events too (a tuple call's
       Integer outputs, `(y, yIdx) = Modelica.Math.Vectors.sort(u)`); a point reads them from there (`pointValues`) =#
    const EQUATION_DISCRETES = $(BitSet(k for perAlg in algDOuts for perInst in perAlg for k in perInst))
    const PARAMETER_VALUES = $(paramValues)
    const FLAT_PARAMETERS = $(flatValues)
    $(objectDefs...)
    const PARAMETER_LAYOUT = $(layout)
    const PARAMETER_NAMES = $(paramNames)
    const PARAMETER_ELEMENTS = $(paramElements)
    const FIXED_PARAMETERS = $(fixedParams)
    #= the String parameters the code reads: their translated values (the run state's), names (Modelica's and with
       underscores) to their slots, those a binding or the structure reads (an override refused) =#
    const STRING_VALUES = $(String[s[2] for s in g.strings])
    const STRING_PARAMETERS = $(Dict{String, Int}(Iterators.flatten(((s[1] => k), (replace(s[1], "." => "_") => k)) for (k, s) in enumerate(g.strings))))
    const FIXED_STRINGS = $(Set{Int}(k for (k, s) in enumerate(g.strings) if s[1] in g.structural))
    #= (parameter, the parameters its binding reads, its binding as a function of them) in
       dependency order =#
    $(ruleDefs...)
    const PARAMETER_RULES = $(_parameterRules)($(ruleSymbols), $(ruleDeps), Any[$(ruleFunctions...)])
    #= parameters the translation has no value of: their rules run at each start =#
    const START_COMPUTED = Set{Symbol}($(Symbol[g.paramSyms[nm] for nm in g.startComputed if haskey(g.paramSyms, nm)]))
    #= the ones the translation knew nothing of (a scalar, or a whole call's result): a parameter with a value computed
       without them (an if-branch not taken) =#
    const START_OPAQUE = Set{Symbol}($(Symbol[g.paramSyms[nm] for nm in g.startComputed
                                              if haskey(g.paramSyms, nm) && !haskey(g.startBindings, nm) &&
                                                 get(bindingKinds, nm, :none) in (:scalar, :each, :value, :components)]))
    #= the ones the start time gives (`Gen.startBindings`): changed for their readers where they differ from the
       translated values =#
    const START_GIVEN = Set{Symbol}($(Symbol[g.paramSyms[nm] for nm in keys(g.startBindings) if haskey(g.paramSyms, nm)]))
    const U0 = $(u0)
    #= the large algebraic loops (blockSolve!), in schedule order: their residuals' sparsity in their unknowns, its
       column colors, the unknowns' start values =#
    const BLOCK_PATTERNS = Symbolics.SparseArrays.SparseMatrixCSC{Float64, Int}[$([:(Symbolics.SparseArrays.sparse($I, $J, ones($(length(I))), $(length(gs)), $(length(gs)), $(_keepFirst)))
                                                                                  for ((I, J), gs) in zip(blockPatterns, blockGuesses)]...)]
    const BLOCK_COLORS = Vector{Int}[$(columnColors)(S) for S in BLOCK_PATTERNS]
    const BLOCK_GUESSES = $(blockGuesses)
    #= the unknowns' nominal values (the scale of their differences and steps) =#
    const BLOCK_NOMINALS = $(blockNominals)
    #= whether each is affine in its unknowns (`_affineIn`: a direct solve) =#
    const BLOCK_LINEAR = $(blockLinear)
    #= the loop families' first guesses; none of a family of large blocks (BLOCK_GUESSES) =#
    const LOOP_GUESSES = Matrix{Float64}[$([get(largeFamily, f, false) ? :(zeros(0, 0)) : Symbol("LOOP_GUESS_", f)
                                            for f in eachindex(loopBodies)]...)]
    #= initialization: the states the initial equations determine (one per residual) =#
    const INIT_UNKNOWNS = $(initStates)
    const INIT_PARAMS = $(initParams)   #= fixed = false parameters: positions in p.values =#
    const N_INIT = $(nInit)
    #= the initial equations' instances the unknowns are solved from, and the ones beyond them =#
    const INIT_ROWS = $(initRows)
    const INIT_REDUNDANT = $(initRedundant)
    const INIT_REDUNDANT_TEXTS = $(redundantTexts)
    const INIT_REDUNDANT_STEADY = $(initSteady[initRedundant])
    #= the loops the initial solve holds (`InitialSystem`): their unknowns' number and guesses' places, and per row of
       the solve the unknowns it reads (`nothing`: from finite differences) =#
    const N_INIT_LOOPS = $(initialSystem.nLoop)
    const INIT_LOOP_PLACES = $(initPlaces)
    const INIT_READS = $(initialSystem.reads)
    const D0 = $(d0)
    const N_RELATIONS = $(nRelTotal)
    #= the relation numbering's relations (not event-generating functions' crossing functions) =#
    const RELATION_SLOT = $(_relationSlots(g, nRelTotal, relBases, whenRelBases, algRelBases))
    #= per slot the first slot of its equation instance: the relations of one if-expression (`_searchRelations!`) =#
    const RELATION_INSTANCE = $(_relationInstances(g, nRelTotal, relBases, whenRelBases, algRelBases))
    #= the slots of relations of time and what changes only at events (`_timeRel`): their crossings are time events =#
    const TIME_SLOT = $(_timeRelationSlots(g, nRelTotal, relBases, whenRelBases, algRelBases))
    const USES_INITIAL = $(g.usesInitial)
    const USES_LEFT = $(g.usesLeft)
    const USES_HOMOTOPY = $(g.usesHomotopy)
    #= the histories of the delay() calls' instances (`delayNow!`) =#
    const N_DELAYS = $(nDelays)
    #= the shortest delay time of a continuous argument, and whether one is (`_stepKwargs`) =#
    const MIN_DELAY_TIME = $(minDelay)
    const CONTINUOUS_DELAYS = $(continuousDelays)
    #= the sample() instances (their starts and intervals each problem's, set by sampleSchedule! after the initialization) =#
    const N_SAMPLES = $(length(sampleSchedule))
    const N_WHENS = $(nWhenInst)
    #= discrete variables equations compute (unknowns kept in the discrete buffer, set by the event iteration) =#
    const N_DISCRETE_UNKNOWNS = $(length(g.discUnknown))

    #= The parameters' names, values, layout and rules for the methods common to every model (`ParameterTable`: the values
       with overrides and at a start, the external objects made at each start) =#
    const PARAMETERS = $(ParameterTable)(PARAMETER_VALUES, PARAMETER_NAMES, PARAMETER_ELEMENTS, PARAMETER_LAYOUT, FIXED_PARAMETERS,
                                         PARAMETER_RULES, START_COMPUTED, START_OPAQUE, START_GIVEN, START_OBJECTS, START_OBJECT_INPUTS,
                                         startObject!)
    startObjects!(p) = $(startObjectsAgain!)(PARAMETERS, p.values)

    #= The when-bodies' calls that read an external object, made again for a read of the solution (`algebraics`) and
       for a second solve (`_restoreStart!`): an MSL table keeps the event interval of its last `getNextTimeEvent`
       call, after a solve the last one (a CombiTimeTable's outputs read the last segment's value at every time). Its
       C code moves the interval forward by one at a call (an event), and starts again at a call before the last =#
    const POSITIONS_OBJECTS = $(!isempty(objectCalls))
    function objectCall!(du, a, u, p, t, z, mode::Bool, fire::Bool, _id::Int, _which::Int)
      $(paramLocals...)
      @inbounds begin
        $(objectCases...)
      end
      return nothing
    end

    const ASSERTS = $(assertTexts)
    #= OMJL's structural changes of the when bodies, by their number (`_structuralChange!`, `simulateModes`): an explicit
       transition's switch (:transition, mode, :none), a recompilation (:recompilation, component, the type of its value) =#
    const STRUCTURAL_CHANGES = $(g.structuralChanges)
    #= A model function with an assert: the equations are evaluated after each step as for
       the model's asserts (a call only an algebraic variable reads was never made: OMJL's
       AssertTests.ConstantCall, positiveTwice(-1.0)). =#
    const FUNCTION_ASSERTS = $(functionAsserts)

    $(hasTerminate ? quote
        #= a terminate() reached (its message, p.state.terminated): the run ends after the event, at the start if the
           initialization reached it =#
        _terminate!(p, message) = (p.state.terminated === nothing && (p.state.terminated = string(message)); nothing)
      end : nothing)

    #= The present values of the delay() calls' arguments and delay times at (u, t), into the run's delay state. =#
    function delayNow!(u, p, t)
      #= the event code's buffers (`_eventBuffers`): two vectors per call were 84 KB at 10500 algebraic values =#
      local (du, a) = $(_eventBuffers)(u, p)
      equations!(du, a, u, p, t, $(NO_CROSSINGS), false)
      $(paramLocals...)
      local _now = p.state.delays.now; local _times = p.state.delays.times; local _held = p.state.delays.held
      @inbounds begin
        $(delayBody...)
      end
      return nothing
    end

    #= Residuals of the initial equations at (u, t), du and a from equations!. =#
    function initialResiduals!(res, du, a, u, p, t)
      $(paramLocals...)
      @inbounds begin
        $(initBody...)
      end
      return nothing
    end



    #= no when-equations: crossings! is all an evaluation in mode needs too (`relationsChanged`) =#
    const CROSSINGS_ONLY = $(isempty(g.whens))

    #= The right-hand side: only what the state derivatives need (relations keep their values; the invariant values
       in p.abuf from invariants!). =#
    function RHS!(du, u, p, t)
      $(paramLocals...)
      local a::AbstractVector = eltype(u) === Float64 ? p.abuf : similar(u, $nAlg)
      a === p.abuf || $(keptInvariants!)(a, p, INVARIANT_SLOTS) || invariants!(a, p)
      local z = $(NO_CROSSINGS); local mode::Bool = false; local fire::Bool = false; local _fired::Bool = false
      @inbounds begin
        $(rhsStmts...)
      end
      return nothing
    end

    #= The algebraic variables at a point (u, t) of a solution: the discrete, relation and
       event-function values of that time from the event log (after a solve p holds the final
       ones), on a copy of the discrete state; the loops started from the run's roots of that time (_rootsAt).
       The external objects the when-bodies call as the run left them at the log entry's time (`replayObjects!`).
       An event's two points read the delays at their jumps as the left and (`right`) the right limits, the event's
       values (delays.jl `DelayLimit`): MSL CompareLosslessLines' reflected wave at 12.5 ns read 0 at both, its next
       step's 5 V 0.36 ns later. =#
    algebraics(u, p, t, right::Bool = false) = pointValues(u, p, t, right)[1]

    #= the algebraic and the discrete values at a point: the discrete ones the equations compute (`EQUATION_DISCRETES`)
       from there, the others the log's =#
    function pointValues(u, p, t, right::Bool = false)
      local a = similar(u, $nAlg)
      local k = isempty(p.dlog) ? 0 : $(_dlogIndex)(p.dlog, t, p.tend[1], right)
      local entry = k == 0 ? vcat(p.d, Float64.(p.rel), p.evv) : p.dlog[k][2]
      local nD = length(p.d); local nR = length(p.rel)
      local d = entry[1:nD]
      local rel = Vector{Bool}(entry[(nD + 1):(nD + nR)] .!= 0)
      local evv = entry[(nD + nR + 1):end]
      local q = $(paramsType)(p.values, rel, d, copy(d), copy(p.wcond), copy(p.sampleActive),
                              [false], [false], copy(p.upre), copy(p.ureinit), copy(p.wnew), p.dlog, evv, copy(p.hyst), copy(p.tend),
                              copy(p.homotopy),
                              zeros($nAlg), copy(p.aleft), p.tgradAfter, p.tgradBefore, p.edu, p.ebuf, p.blocks, $(_rootsAt)(p, t, right), p.loopWork, p.pass, p.state,
                              p.model, p.code)
      $(isempty(g.startObjects) ? nothing : :(startObjects!(p) && (p.state.objectAt = 0)))
      POSITIONS_OBJECTS && k > 0 && q.code.replayObjects!(u, q, first(p.dlog[k]))
      local delays::$(DelayState) = p.state.delays
      local limit::$(DelayLimit) = delays.limit
      delays.limit = right ? $(DELAY_RIGHT) : $(DELAY_LEFT)
      try
        equations!(similar(u), a, u, q, t, $(NO_CROSSINGS), false)
      finally
        delays.limit = limit
      end
      return (a, q.d)
    end

    #= equations!, invariants! with their parts and whens! at LLVM level 0: called at the saved points, the events, the
       initialization, once per accepted step (the relations' check, `relationsChanged`; the asserts' rows) and, with
       the kill switch OMBACKEND_WHEN_CONDITION_ROWS off, in the event callback's condition; not in the solver's stages
       (RHS! and the blocks are; MSL FullRobot's whens! 0.8 s to compile at the default level), nor the asserts' checks. crossings! too, the event callback's
       condition: compiled in half the time, and evaluated some ten times a step (MSL EngineV6: 2.8 us instead of 2.3, 0.02 s in its
       run, 0.2 s less to compile). They are most of a large model's code. The module's
       names so far are imported first (`importParentNames!`). Defined here: after what they call, before CODE. =#
    module ColdCode
      Base.Experimental.@optlevel 0
      $(importParentNames!)(@__MODULE__, $(QuoteNode(coldNames)))
      $(coldDefs...)

      #= The continuous equations: state derivatives into du, algebraic variables into a;
         relation crossing functions into z (when given), relation values updated in mode. The time-invariant values
         first (invariants!: they read parameters and each other only). =#
      function equations!(du, a, u, p, t, z, mode::Bool, fire::Bool = false)
        $(paramLocals...)
        local _fired = false
        $(keptInvariants!)(a, p, INVARIANT_SLOTS) || invariants!(a, p)
        @inbounds begin
          $(eqStmts...)
        end
        return _fired
      end

      #= The time-invariant algebraic values (from parameters only) into a: once per solve, after the initialization. =#
      function invariants!(a, p)
        $(paramLocals...)
        @inbounds begin
          $(invStmts...)
        end
        return nothing
      end

      #= The rows the asserts' checks during a solve need (`_assertRows`) into a, which holds the time-invariant values
         (p.abuf, from invariants!): what the asserts read, the algorithms with asserts, the calls of functions with
         asserts. =#
      function assertRows!(du, a, u, p, t)
        $(paramLocals...)
        local z = $(NO_CROSSINGS); local mode::Bool = false; local fire::Bool = false; local _fired::Bool = false
        @inbounds begin
          $(assertRowStmts...)
        end
        return nothing
      end
      #= The when-equations: all conditions first (into p.wnew, crossing functions into z), then,
         when fire, the bodies of those whose condition is true and was false at the start of the
         sweep (p.wcond, pre() of the condition), in order (OpenModelica's order: a when on a
         variable another body sets fires in the next pass, after the equations); reinit() goes
         to p.ureinit (eventIteration! applies it after the sweep). Returns whether one fired. =#
      function whens!(du, a, u, p, t, z, mode::Bool, fire::Bool)
        $(paramLocals...)
        local _fired = false
        @inbounds begin
          $(_rollRuns(whenConds; regroup = false)...)
          $(pendCode...)
          $(_rollRuns(whenBody; regroup = false)...)
        end
        return _fired
      end

      $(crossingsDef)

      #= The asserts at (u, t) during a solve: the rows they need first (assertRows!, on p.abuf with its time-invariant
         values; the algorithms' asserts checked there). =#
      function checkAsserts(u, p, t)
        local du = $(_assertDerivatives)(u, p); local a = p.abuf
        p.checking[1] = true
        try
          assertRows!(du, a, u, p, t)
        finally
          p.checking[1] = false
        end
        $(paramLocals...)
        @inbounds begin
          $(assertBody...)
        end
        return false
      end

      $(nCross == 0 ? nothing : quote
          #= The asserts' relations as crossings (the rows they need at (u, t) first, assertRows!), checked at the step
             ends: a violation that starts and ends within a step is found where it starts. =#
          function assertCrossings!(out, u, t, integrator)
            local p = integrator.p
            local du = $(_assertDerivatives)(u, p); local a = p.abuf
            assertRows!(du, a, u, p, t)
            $(paramLocals...)
            @inbounds begin
              $(crossBody...)
            end
            return nothing
          end

        end)
    end
    using .ColdCode: equations!, invariants!, assertRows!, whens!
    using .ColdCode: crossings!, checkAsserts
    $(nCross == 0 ? nothing : :(using .ColdCode: assertCrossings!))

    #= Code run once per simulation at LLVM level 0, after the names it reads: not split in parts, and on long
       straight-line code LLVM's SLP vectorizer (default level) takes minutes (a parameterAlgorithms! of 40000
       expression nodes more than 20). The parent's `using .ColdCode` names are not among `names(parent)`. =#
    module StartCode
      Base.Experimental.@optlevel 0
      $(importParentNames!)(@__MODULE__, Symbol[:checkInitialAsserts, :parameterAlgorithms!,
                                                :initialAlgorithmsPass!, :parameterStarts!, :freeParameterStarts!,
                                                :sampleSchedule!, :equations!, :invariants!, :assertRows!, :whens!])
      using ..ColdCode: equations!, invariants!, assertRows!, whens!

      #= The asserts of the initial equations, once after the initialization. =#
      function checkInitialAsserts(u, p, t)
        local du = similar(u); local a = similar(u, $nAlg)
        equations!(du, a, u, p, t, $(NO_CROSSINGS), false)
        $(paramLocals...)
        @inbounds begin
          $(initAssertBody...)
        end
        return nothing
      end

      #= The initial algorithms that compute parameters from parameters (`_parameterAlgorithms`), once at the start,
         before the initial system that reads them. =#
      function parameterAlgorithms!(u, p, t)
        $(paramLocals...)
        local z = $(NO_CROSSINGS); local mode = true; local fire = false; local _fired = false
        p.checking[1] = true
        try
          @inbounds begin
            $(paramAlgBody...)
          end
          $(paramAlgWriteBack...)
        finally
          p.checking[1] = false
        end
        return nothing
      end

      #= One pass of the initial algorithms; whether an evaluation of the equations before one failed (`guarded`) =#
      function initialAlgorithmsPass!(u, p, t, guarded::Bool)::Bool
        $(paramLocals...)
        #= `a` zeros: the algebraic variables an evaluation of the equations that failed did not reach =#
        local du = similar(u); local a = zeros(eltype(u), $nAlg)
        local z = $(NO_CROSSINGS); local mode = true; local fire = false; local _fired = false
        local refreshFailed::Bool = false
        p.checking[1] = true
        try
          @inbounds begin
            $(initAlgCode...)
          end
          $(initAlgWriteBack...)
          #= a lifted cluster's variables: their initialized values are pre() of them from here on (a friction
             element's mode, Backward by `initial() and w_relfric < 0`; with pre() the start, Unknown, the start's
             iteration made a clutch at a relative speed of -10 Stuck: MSL Rotational.Examples.Friction) =#
          for _k in $clusterPre
            p.dpre[_k] = p.d[_k]
          end
        finally
          p.checking[1] = false
        end
        return refreshFailed
      end

      #= The starts of states and discrete variables that read a parameter, from the parameter values (an override
         reaches them); the loops' first guesses that are starts of algebraic variables computed at the start. =#
      function parameterStarts!(u0, p)
        $(paramLocals...)
        @inbounds begin
          $(startStmts...)
        end
        return nothing
      end

      $(isempty(freeStartStmts) ? nothing : quote
          #= The starts of discrete variables that read a parameter with fixed = false, from its value the
             initialization and the initial algorithms computed (after them). =#
          function freeParameterStarts!(p)
            $(paramLocals...)
            @inbounds begin
              $(freeStartStmts...)
            end
            return nothing
          end
        end)

      #= The sample() starts and intervals from the parameter values (after the initialization). =#
      function sampleSchedule!(p)
        $(paramLocals...)
        $(sampleSchedule...)
        return nothing
      end
    end
    using .StartCode: checkInitialAsserts, parameterAlgorithms!, initialAlgorithmsPass!,
                      parameterStarts!, sampleSchedule!
    $(isempty(freeStartStmts) ? nothing : :(using .StartCode: freeParameterStarts!))

    #= the initial algorithms' two passes and the external objects' replay are methods common to every model
       (arrayEntry.jl), over the model's `initialAlgorithmsPass!`, and its `startObjects!`, `equations!`, `objectCall!` =#
    const CODE = $(ErasedArrayModelCode)(equations!, whens!, crossings!, delayNow!, initialResiduals!,
                                         $(SharedInitialAlgorithms{Function})(initialAlgorithmsPass!),
                                         checkAsserts,
                                         $(SharedReplayObjects{Function, Function, Function})(
                                           $(isempty(g.startObjects) ? _noStartObjects : :startObjects!),
                                           equations!, objectCall!, $(nAlg), POSITIONS_OBJECTS),
                                         USES_LEFT, CROSSINGS_ONLY, $(whenCrossings), $(hasTerminate),
                                         $(!isempty(g.structuralChanges)), $(nCross > 0), $(loopsOutsideRhs[]), N_DELAYS,
                                         N_SAMPLES, RELATION_SLOT,
                                         TIME_SLOT, RELATION_INSTANCE, INIT_UNKNOWNS, INIT_PARAMS, N_INIT, INIT_ROWS,
                                         INIT_REDUNDANT, INIT_REDUNDANT_TEXTS, INIT_REDUNDANT_STEADY, INIT_LOOP_PLACES, INIT_READS, $(clusterPre),
                                         ASSERTS)

    #= The Jacobian's sparsity pattern (`nothing`: dense), a new one per problem. =#
    const jacobianPattern = $(pattern === nothing ? :($(SharedJacobianPattern)()) :
                                                    :($(SharedJacobianPattern)($(pattern[1]), $(pattern[2]), $nStates)))

    #= What the entry functions common to every model read of this one (arrayEntry.jl: the problem's parts, the problem,
       the solve; compiled once, in the package image, not in each model's module): its code, the constants its
       parameters are made of, what it has and uses, and its own functions as `Function`. =#
    const ENTRY = $(ArrayEntry)(
      CODE, $(Expr(:call, ErasedEntryFunctions, Any[entryFunctions[f] for f in fieldnames(ArrayEntryFunctions)]...));
      parameters = $(ArrayParameterData)(;
        model = @__MODULE__, flat = FLAT_PARAMETERS, stringValues = STRING_VALUES, stringParameters = STRING_PARAMETERS,
        fixedStrings = FIXED_STRINGS, startComputed = !isempty(START_COMPUTED), nRelations = N_RELATIONS, nWhens = N_WHENS,
        nSamples = N_SAMPLES, nDelays = N_DELAYS, nAlg = $(nAlg), nInitLoops = N_INIT_LOOPS, d0 = D0, u0 = U0,
        blockPatterns = BLOCK_PATTERNS, blockColors = BLOCK_COLORS, blockGuesses = BLOCK_GUESSES,
        blockLinear = BLOCK_LINEAR, blockNominals = BLOCK_NOMINALS, loopGuesses = LOOP_GUESSES,
        stateNominals = STATE_NOMINALS),
      startsAtEachStart = $(startsAtEachStart), usesHomotopy = USES_HOMOTOPY, usesInitial = USES_INITIAL,
      usesTerminal = $(usesTerminal), hasParameterAlgorithms = $(!isempty(paramAlgBody)),
      hasInitialAlgorithms = $(!isempty(initAlgBody)), hasFreeStarts = $(!isempty(freeStartStmts)),
      hasInitialAsserts = $(!isempty(initAssertBody)), hasAsserts = !isempty(ASSERTS) || FUNCTION_ASSERTS,
      nDiscreteUnknowns = N_DISCRETE_UNKNOWNS, nAssertCrossings = $(nCross), minDelayTime = Float64(MIN_DELAY_TIME),
      continuousDelays = CONTINUOUS_DELAYS, constantJacobian = $(constantJacobian))

    #= The problem and its event callbacks, as getMTKProblem returns them: one type for every model. `starts`: a mode's
       start values at a structural change (`entryProblemParts`). =#
    function $(Symbol(modelName, "Model"))(tspan = (0.0, 1.0); parameters::AbstractDict = Dict{String, Any}(),
                                           starts::Union{Nothing, AbstractDict{String, Float64}} = nothing)
      return $(entryProblem)(ENTRY, (tspan[1], tspan[2]), parameters, starts)
    end

    #= The problem and its event callbacks with each function's own type, an executable's (juliac's trimming resolves
       every call at compile time): the entry and its code specialized (`specialized`), the right-hand side too
       (`FullSpecialize`, not wrapped), the callbacks as they are; no symbolic system. =#
    function specializedProblem(tspan = (0.0, 1.0); parameters::AbstractDict = Dict{String, Any}())
      return $(entrySpecializedProblem)($(specialized)(ENTRY), (tspan[1], tspan[2]), parameters)
    end

    simulate(tspan = (0.0, 1.0), solver = OMBackend.defaultSolver(); kwargs...) = $(simulateEntry)(ENTRY, tspan, solver; kwargs...)
  end
  #= the element copies out of the solver's functions (`_withoutAliasCopies`); the model's functions not scanned =#
  local modelFunctions::Vector{Expr} = Expr[]
  foreach(d -> _functionsIn!(modelFunctions, d), functionDefs)
  code = _withoutAliasCopies(code, Set{Symbol}(Symbol[_functionName(d) for d in modelFunctions]))
  _dropUnusedParameterLocals!(code, Set{Symbol}(Symbol[_localName(l) for l in paramLocals]))
  #= calls of a model function that share their literal arguments: one function of the others (`_specializedCalls`) =#
  local definedFunctions::Set{Symbol} = _definedFunctionNames(functionDefs)
  code = _specializedCalls(code, definedFunctions)
  #= the arrays of literals passed to the model's functions: module constants; after `stripBeginBlocks`, which takes
     the literals out of their `begin #= line =# 1.0 end` =#
  code = _cheaperLiteralArithmetic!(_expandedVectorDots(_literalArrayConstants(stripBeginBlocks(code), definedFunctions)))
  return Expr(:module, true, Symbol(modelName), code)
end

"""
The relations of an assert's condition `x` (evaluated without events: an `Op` of the comparison) that compare
continuous values (`_continuous`), each `(reached, lhs, rhs)`: where the condition's short-circuit reaches it, `nothing`
for always (`x <= 0 or sqrt(x) < 2`: sqrt(x) of a negative threw), as the scalarized path's crossings. Through and, or,
not and if-expressions; not inside another expression (a call's argument).
"""
function _assertRelations!(rels::Vector{Tuple{Union{Nothing, IR}, IR, IR}}, g::Gen, x::IR,
                           reached::Union{Nothing, IR})::Vector{Tuple{Union{Nothing, IR}, IR, IR}}
  x isa Op || return rels
  local both::Function = (c::IR) -> reached === nothing ? c : Op(:&&, IR[reached, c])
  if x.op in (:&&, :||)
    _assertRelations!(rels, g, x.args[1], reached)
    _assertRelations!(rels, g, x.args[2], both(x.op === :&& ? x.args[1] : Op(:!, IR[x.args[1]])))
  elseif x.op === :!
    _assertRelations!(rels, g, x.args[1], reached)
  elseif x.op === :if && length(x.args) == 3
    _assertRelations!(rels, g, x.args[1], reached)
    _assertRelations!(rels, g, x.args[2], both(x.args[1]))
    _assertRelations!(rels, g, x.args[3], both(Op(:!, IR[x.args[1]])))
  elseif x.op in (:<, :<=, :>, :>=) && length(x.args) == 2 && any(a::IR -> _continuous(g, a), x.args)
    push!(rels, (reached, x.args[1], x.args[2]))
  end
  return rels
end

"""
`x` with the String parameters it reads (`Op(:stringparam)`) as their translated values, those parameters fixed
(`Gen.structural`: an override of one is refused).
"""
function _stringValues!(g::Gen, x::IR)::IR
  x isa Op || return x
  x.op === :stringparam && (push!(g.structural, x.args[3].v); return Lit(x.args[2].v))
  return Op(x.op, IR[_stringValues!(g, a) for a in x.args])
end

"""
    _overrideValue(name, translated, v)

The value `v` of an override of the parameter (or element) `name` as the type of its translated value `translated`, of
its size; an ArgumentError naming the parameter for a value of another kind (a String for a Real, a fraction for an
Integer, an array of another size).
"""
function _overrideValue(name::String, translated, v)
  local bad::Function = () -> throw(ArgumentError(string("array model: the override of parameter ", name, ", ", repr(v),
                                                        ", is not a value of its type ", typeof(translated),
                                                        translated isa AbstractArray ? string(" of size ", size(translated)) : "")))
  local x::typeof(translated) = try
    convert(typeof(translated), v)
  catch err
    err isa Union{MethodError, InexactError, ArgumentError} || rethrow()
    bad()
  end
  (translated isa AbstractArray && size(x) != size(translated)) && bad()
  return x
end

"Whether `x` reads one of the parameters `names`."
function _readsParameterOf(x::IR, names::Set{String})::Bool
  x isa Ref && return x.name in names || any(s::IR -> _readsParameterOf(s, names), x.subs)
  x isa Op && return any(a::IR -> _readsParameterOf(a, names), x.args)
  x isa Rel && return _readsParameterOf(x.lhs, names) || _readsParameterOf(x.rhs, names)
  x isa EvFn && return _readsParameterOf(x.arg, names)
  x isa Pre && return _readsParameterOf(x.ref, names)
  return false
end

"""
What a sweep's pass compares (`_settle!`, `_traceSettlePass`): the relations, discrete values, event-generating
functions' values, when-conditions and reinit values.
"""
const SettleValues = Tuple{Vector{Bool}, Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}}

"""
    _traceSettlePass(t, pass, before, after)

The changes of one of the last passes of an event iteration's sweep that does not settle (`_settle!`), with
OMBACKEND_ARRAY_TRACE: the slots of the relations, discrete values, event-generating functions' values,
when-conditions and reinit values that changed. `before` and `after` hold those five, in that order.
"""
function _traceSettlePass(t::Real, pass::Int, before::SettleValues, after::SettleValues)::Nothing
  _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE") || return nothing
  local parts::Vector{String} = String[]
  _traceChanges!(parts, "relations", before[1], after[1])
  _traceChanges!(parts, "discretes", before[2], after[2])
  _traceChanges!(parts, "event functions", before[3], after[3])
  _traceChanges!(parts, "when-conditions", before[4], after[4])
  _traceChanges!(parts, "reinit", before[5], after[5])
  _traceLine("[arraycode] sweep at t = ", t, ", pass ", pass, ": ", join(parts, "; "))
  return nothing
end

"""
A line of a run's trace (OMBACKEND_ARRAY_TRACE) on the process's standard output, `Core.stdout`: one stream type,
which an executable's trimming resolves (`stdout` is an `IO` a session may replace).
"""
function _traceLine(parts::Vararg{Any, N})::Nothing where {N}
  println(Core.stdout, parts...)
  return nothing
end

"The slots where `before` and `after` differ, with both values, into `parts` as `<label> [slots]: [before] -> [after]`."
function _traceChanges!(parts::Vector{String}, label::String, before::Vector{T}, after::Vector{T})::Nothing where {T}
  local changed::Vector{Int} = findall(before .!= after)
  isempty(changed) && return nothing
  push!(parts, string(label, " ", _vectorText(changed), ": ", _vectorText(before[changed]), " -> ",
                      _vectorText(after[changed])))
  return nothing
end

"`v` as `[x, y, ...]`, its entries printed by `string` (no `show` of an array)."
function _vectorText(v::Vector{T})::String where {T}
  return string("[", join(String[string(x) for x::T in v], ", "), "]")
end

"""
    _searchRelations!(du, a, u, p, t, fire, rel0, d0, flips, instance, relation) -> Bool

The solution of a mixed system whose relations cycle in the event iteration's sweeps (`flips`: the relations that
kept changing): the combinations of their values, fewest changes from the values before the sweeps (`rel0`, the
discrete values `d0`) first; each is put in place of the buffered relations, the equations and the lifted clusters
of discrete equations evaluated with them (`forced`: the relations as buffered, the discrete variables from them,
until those stay) and then once with the relations evaluated on that solution. The first combination that gives
itself back is left in place: true. OpenModelica solves a mixed system so (a friction element's `startForward` and
`locked` with the torque that decides them); the scalarized path's `_search!` (discreteClusters.jl). False, the values
before the sweeps restored, where none does or more than 12 relations changed.
Also searched: the relations within their hysteresis band (their literal value differs, `_literalChanges!`): two
relations of one threshold in different units are not both past their bands at an event (MSL OpenTank's port at the
level: `fluidLevel >= height` within its band, `s > 0` with `s = (p - ps) / p_default * (height - fluidLevel)` past
its own; the port's `inFlow` switched every pass, TanksWithOverflow stopped at 2025 s).
Where no combination of those does, again with the other relations of their equation instances (`instance`: per slot
the first slot of its instance; `relation`: the slots that are relations): an if-expression's other conditions, which
did not change in the sweeps. MSL IdealizedOpAmpLimited's `if V0*v_in > vps then vps elseif V0*v_in < vns then vns else
V0*v_in` in SignalGenerator's comparator loop: at the fold the lower limit and the linear branch each gave the other,
the upper limit (the jump to +15 V) is the solution.
"""
function _searchRelations!(du::AbstractVector, a::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real, fire::Bool, rel0::Vector{Bool}, d0::Vector{Float64},
                           flips::BitVector, instance::Vector{Int},
                           relation::BitVector)::Bool
  local slots::Vector{Int} =
    sort!(union(findall(flips), _literalChanges!(du, a, u, p, t, fire, rel0, d0)))
  _searchCombinations!(du, a, u, p, t, fire, rel0, d0, slots) && return true
  local instances::Set{Int} = Set{Int}(instance[s] for s in slots)
  local wider::Vector{Int} = filter(s::Int -> relation[s] && instance[s] in instances, eachindex(instance))
  length(wider) > length(slots) || return false
  return _searchCombinations!(du, a, u, p, t, fire, rel0, d0, wider)
end

"The most relations `_searchCombinations!` tries the combinations of (2^12 = 4096)."
const MAX_SEARCH_SLOTS = 12

"""
The combinations of n relations (`_searchCombinations!`) for n = 1 to `MAX_SEARCH_SLOTS`: the bit masks of 0 to
2^n - 1, fewest set bits first. Made once: the search at an event sorted up to 4096 masks.
"""
const SEARCH_MASKS = Vector{Int}[sort!(collect(0:((1 << n) - 1)); by = count_ones) for n in 1:MAX_SEARCH_SLOTS]

"""
    _searchCombinations!(du, a, u, p, t, fire, rel0, d0, slots) -> Bool

The combinations of the relations `slots` for `_searchRelations!`, fewest changes from `rel0` first; the first that
gives itself back left in place (true), else the relations and discrete values `rel0` and `d0` restored (false); none
tried for none or more than 12 slots.
"""
function _searchCombinations!(du::AbstractVector, a::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real, fire::Bool, rel0::Vector{Bool}, d0::Vector{Float64},
                              slots::Vector{Int})::Bool
  local trace::Bool = _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE")
  trace && _traceLine("[arraycode] relation search at t = ", t, ": relations ", _vectorText(slots))
  (isempty(slots) || length(slots) > MAX_SEARCH_SLOTS) && return false
  local candidate::Vector{Bool} = similar(p.rel)
  local dBefore::Vector{Float64} = similar(p.d)
  for mask::Int in SEARCH_MASKS[length(slots)]
    p.rel .= rel0
    p.d .= d0
    for (k::Int, slot::Int) in enumerate(slots)
      (mask >> (k - 1)) & 1 == 1 && (p.rel[slot] = !rel0[slot])
    end
    copyto!(candidate, p.rel)
    #= the discrete variables of these relations: a loop cut at one reads its last value, so until they stay =#
    local stable::Bool = false
    p.state.forced = true
    try
      for _ in 1:6
        copyto!(dBefore, p.d)
        p.code.equations!(du, a, u, p, t, NO_CROSSINGS, false, fire)
        p.code.whens!(du, a, u, p, t, NO_CROSSINGS, false, false)
        if dBefore == p.d
          stable = true
          break
        end
      end
    catch err
      #= a combination at which a loop's equations throw is no solution, as one that leaves it NaN =#
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      stable = false
    finally
      p.state.forced = false
    end
    (stable && all(isfinite, a) && all(isfinite, du)) || continue
    p.code.equations!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    p.code.whens!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    trace && _traceLine("[arraycode]   combination ", _vectorText(candidate[slots]), " gives ", _vectorText(p.rel[slots]),
                        "; others changed: ", _vectorText(setdiff(findall(p.rel .!= candidate), slots)))
    p.rel == candidate && return true
  end
  p.rel .= rel0
  p.d .= d0
  return false
end

"""
    _literalChanges!(du, a, u, p, t, fire, rel0, d0) -> Vector{Int}

The relations whose literal value (no hysteresis) at (u, t), with the relations `rel0` and the discrete values `d0`,
differs from theirs: those within their hysteresis band (`_relationAt`). The equations and the lifted clusters of
discrete equations (`whens!`: a Boolean `regular = x >= 6`) evaluated once; the relations, discrete values,
event-generating functions' values, when-conditions and reinit values are restored.
"""
function _literalChanges!(du::AbstractVector, a::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real, fire::Bool, rel0::Vector{Bool},
                          d0::Vector{Float64})::Vector{Int}
  local hyst::Float64 = p.hyst[1]
  local (evv::Vector{Float64}, wnew::Vector{Bool}, ureinit::Vector{Float64}) =
    (copy(p.evv), copy(p.wnew), copy(p.ureinit))
  p.rel .= rel0
  p.d .= d0
  p.hyst[1] = 0.0
  local changed::Vector{Int}
  try
    p.code.equations!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    p.code.whens!(du, a, u, p, t, NO_CROSSINGS, true, fire)
    changed = findall(p.rel .!= rel0)
  finally
    p.hyst[1] = hyst
    p.rel .= rel0
    p.d .= d0
    p.evv .= evv
    p.wnew .= wnew
    p.ureinit .= ureinit
  end
  return changed
end

"Whether `x` has an operation `op` (`Op`, in the operations' arguments)."
_hasOp(x::IR, op::Symbol)::Bool = x isa Op && (x.op == op || any(a::IR -> _hasOp(a, op), x.args))

"""
    _initAlgPlan(g) -> (order, refresh)

The initial algorithms in an order that runs each after those whose assignments reach what it reads (as written
otherwise; in a cycle the first whose direct assigners have run, else as written), as the initialization solves them: an initial section reading another arm's target ran
first and read its start (MSL OnDelay's `delaySignal := u` before `u := time >= 0`: false; the MTK code runs it late,
true). An assignment reaches a variable directly, or through the equations that compute it (a connection between two
blocks: MSL Digital's gate reads `x`, equal to the source's `y` by a connect equation; before the source it read the
start). `refresh[k]`: the equations are evaluated before the k-th of the order, as it reads what they compute and they
were not evaluated yet, or an algorithm run since their last evaluation assigned what a variable it reads is computed
from. Not before an algorithm that reads none of it: the equations may read what it assigns (a lifted cluster's
initial arm `b := if time < 0.5 then 3 else 4` before `y = table[b, a]`: index 0 with b's start).
"""
function _initAlgPlan(g::Gen)::Tuple{Vector{AlgClass}, BitVector}
  local algs::Vector{AlgClass} = g.initAlgs
  local n::Int = length(algs)
  n == 0 && return (algs, falses(0))
  local writes::Vector{Set{String}} = Set{String}[_stmtNames!(Set{String}(), a.body, false) for a in algs]
  local reads::Vector{Set{String}} = Set{String}[_stmtNames!(Set{String}(), a.body, true) for a in algs]
  local writeElements::Vector{ElementSets} = ElementSets[_stmtElements(a.body, false) for a in algs]
  local readElements::Vector{ElementSets} = ElementSets[_stmtElements(a.body, true) for a in algs]
  #= what the equations compute: the algebraic variables, the discrete ones that are unknowns of the equations =#
  local computed::Set{String} = Set{String}()
  for (nm::String, info::VarInfo) in g.vars
    if info.kind === :alg || (info.kind === :discrete &&
        any(k::Int -> haskey(g.discUnknown, info.offset + k), 1:(isempty(info.dims) ? 1 : prod(info.dims))))
      push!(computed, nm)
    end
  end
  #= the names of each equation and algorithm, and the equations of each name =#
  local members::Vector{Set{String}} =
    Set{String}[_readNames!(_readNames!(Set{String}(), c.lhs), c.rhs) for c in g.classes]
  for a::AlgClass in g.algs
    push!(members, _stmtNames!(_stmtNames!(Set{String}(), a.body, true), a.body, false))
  end
  local classesOf::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  for (ci::Int, names::Set{String}) in enumerate(members), nm::String in names
    push!(get!(() -> Int[], classesOf, nm), ci)
  end
  #= the computed variables each algorithm's assignments reach through the equations =#
  local downstream::Vector{Set{String}} = Set{String}[]
  for w::Set{String} in writes
    local seen::Set{String} = Set{String}()
    local visited::Set{Int} = Set{Int}()
    local queue::Vector{String} = collect(w)
    while !isempty(queue)
      local nm::String = pop!(queue)
      for ci::Int in get(classesOf, nm, Int[])
        ci in visited && continue
        push!(visited, ci)
        for other::String in members[ci]
          (other in computed && !(other in w) && !(other in seen)) || continue
          push!(seen, other); push!(queue, other)
        end
      end
    end
    push!(downstream, seen)
  end
  #= the algorithms each one waits for: those that assign what it reads, or reach it through the equations. An
     assignment by element where the subscripts are literals: the sections of the instances of a component array
     assign and read the same names, each its own elements, and do not wait for one another (MSL Digital's delay in
     two tristate buffers: as a cycle its `y := y_auxiliary` ran before the sections that assign y_auxiliary) =#
  local assigning::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  local reaching::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  for j::Int in 1:n
    foreach(nm::String -> push!(get!(() -> Int[], assigning, nm), j), writes[j])
    foreach(nm::String -> push!(get!(() -> Int[], reaching, nm), j), downstream[j])
  end
  local waitsFor::Vector{Set{Int}} = Set{Int}[Set{Int}() for _ in 1:n]
  #= those that assign what it reads, of `waitsFor` =#
  local assigners::Vector{Set{Int}} = Set{Int}[Set{Int}() for _ in 1:n]
  for i::Int in 1:n, nm::String in reads[i]
    for j::Int in get(assigning, nm, Int[])
      (j != i && _elementsMeet(readElements[i][nm], writeElements[j][nm])) && (push!(waitsFor[i], j); push!(assigners[i], j))
    end
    for j::Int in get(reaching, nm, Int[])
      j == i || push!(waitsFor[i], j)
    end
  end
  local done::BitVector = falses(n)
  local order::Vector{AlgClass} = AlgClass[]
  local refresh::BitVector = falses(n)
  #= before the first evaluation of the equations each computed variable holds its start =#
  local stale::Set{String} = copy(computed)
  #= Kahn's counters: the algorithms each one still waits for, and those it still waits for of its assigners; the
     ready ones in min-heaps, so the first ready one is the smallest index (a done one leaves them lazily) =#
  local left::Vector{Int} = Int[length(w) for w in waitsFor]
  local leftAssigners::Vector{Int} = Int[length(a) for a in assigners]
  local waiters::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:n]
  local assigned::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:n]
  for i::Int in 1:n
    foreach(j::Int -> push!(waiters[j], i), waitsFor[i])
    foreach(j::Int -> push!(assigned[j], i), assigners[i])
  end
  local readyHeap::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}(Int[i for i in 1:n if left[i] == 0])
  local assignedHeap::DataStructures.BinaryMinHeap{Int} =
    DataStructures.BinaryMinHeap{Int}(Int[i for i in 1:n if leftAssigners[i] == 0])
  local firstLeft::Int = 1
  while length(order) < n
    local k::Int = _firstReady!(readyHeap, done)
    #= a cycle: the first whose assigners have run. What an assignment reaches through the equations is every
       variable of an equation its target is in, also one that does not depend on it: `tNext = k * len` reached `m`
       of `y = m - tNext + len`, so `k = integer(m / len) + 1` waited for it and it for k; as written, tNext took
       k's start (Buildings' ConvertTime: the calendar time a period off) =#
    k == 0 && (k = _firstReady!(assignedHeap, done))
    while done[firstLeft]
      firstLeft += 1
    end
    k == 0 && (k = firstLeft)
    done[k] = true
    for i::Int in waiters[k]
      left[i] -= 1
      left[i] == 0 && push!(readyHeap, i)
    end
    for i::Int in assigned[k]
      leftAssigners[i] -= 1
      leftAssigners[i] == 0 && push!(assignedHeap, i)
    end
    push!(order, algs[k])
    if !isdisjoint(reads[k], stale)
      refresh[length(order)] = true
      empty!(stale)
    end
    union!(stale, downstream[k])
  end
  return (order, refresh)
end

"`f(ref)` for each reference the statements read outside pre() (`reads`) or assign."
function _eachStmtRef(f::F, stmts::Vector{Stmt}, reads::Bool)::Nothing where {F <: Function}
  local exp!::Function = (x::IR) -> (reads && _eachRead(f, x); nothing)
  for st in stmts
    if st isa SAssign
      reads ? (exp!(st.value); foreach(exp!, st.target.subs)) : f(st.target)
    elseif st isa SPreStart
      #= pre() of the target: what the equations compute from it follows, as from an assignment =#
      reads ? (exp!(st.value); foreach(exp!, st.target.subs)) : f(st.target)
    elseif st isa Union{SIf, SWhen}
      foreach(b::Tuple{IR, Vector{Stmt}} -> (exp!(b[1]); _eachStmtRef(f, b[2], reads)), st.branches)
    elseif st isa SFor
      _eachStmtRef(f, st.body, reads)
    elseif st isa SWhile
      exp!(st.cond)
      _eachStmtRef(f, st.body, reads)
    elseif st isa SCall
      exp!(st.call)
    elseif st isa SAssert
      exp!(st.cond); exp!(st.msg)
    end
  end
  return nothing
end

"`f(ref)` for each reference `x` reads outside pre() (a reference's subscripts too)."
function _eachRead(f::F, x::IR)::Nothing where {F <: Function}
  if x isa Ref
    f(x)
    foreach(s::IR -> _eachRead(f, s), x.subs)
  elseif x isa Rel
    _eachRead(f, x.lhs); _eachRead(f, x.rhs)
  elseif x isa Op
    foreach(a::IR -> _eachRead(f, a), x.args)
  elseif x isa EvFn
    _eachRead(f, x.arg)
  end
  return nothing
end

"The names the statements read outside pre() (`reads`) or assign, into `out`."
function _stmtNames!(out::Set{String}, stmts::Vector{Stmt}, reads::Bool)::Set{String}
  _eachStmtRef((r::Ref) -> push!(out, r.name), stmts, reads)
  return out
end

"The names `x` reads outside pre() (a reference's subscripts too), into `out`."
function _readNames!(out::Set{String}, x::IR)::Set{String}
  _eachRead((r::Ref) -> push!(out, r.name), x)
  return out
end

"The elements of one name: those of literal subscripts, or `nothing`, the whole array (another subscript, none)."
const Elements = Union{Nothing, Set{Vector{Int}}}
"The elements by name."
const ElementSets = Dict{String, Elements}

"The elements the statements read outside pre() (`reads`) or assign, by name."
function _stmtElements(stmts::Vector{Stmt}, reads::Bool)::ElementSets
  local out::ElementSets = ElementSets()
  _eachStmtRef(stmts, reads) do r::Ref
    if isempty(r.subs) || !all(s::IR -> s isa Lit && s.v isa Integer && !(s.v isa Bool), r.subs)
      out[r.name] = nothing
    else
      local known::Elements = get!(() -> Set{Vector{Int}}(), out, r.name)
      known === nothing || push!(known, Int[Int((s::Lit).v) for s in r.subs])
    end
  end
  return out
end

"Whether the elements `a` and `b` of one name have one in common."
_elementsMeet(a::Elements, b::Elements)::Bool = a === nothing || b === nothing || !isdisjoint(a, b)

"Whether the statement `st` has an operation `op` (`_hasOp`)."
function _stmtHasOp(st::Stmt, op::Symbol)::Bool
  st isa SCall && return _hasOp(st.call, op)
  st isa SIf && return any(b::Tuple{IR, Vector{Stmt}} -> _hasOp(b[1], op) || any(s::Stmt -> _stmtHasOp(s, op), b[2]), st.branches)
  st isa Union{SFor, SWhile} && return any(s::Stmt -> _stmtHasOp(s, op), st.body)
  return false
end

"""
    generateArrayPreserveDECode(sc::SimCode.SIM_CODE, modelName; owner = modelName)
      -> (modelName, moduleExpr) or (nothing, reason)

The array-preserving module `modelName` of the simulation code of a model with its arrays kept
(`SimCode.lowerArraySystem`), through its domain level (`SimCode.Domains.domainSystem`) and causal level
(`SimCode.Domains.causalSchedule!`); or `nothing` and the reason the model is outside the supported scope. `owner`: the
model whose build owns its external objects (a structural mode's module: the model of its modes, `arrayModes.jl`).
"""
function generateArrayPreserveDECode(sc::SimCode.SIM_CODE, modelName::String; owner::String = modelName)
  try
    local (functionDefs::Vector{Any}, _) = _functionDefinitions(sc.functions)
    local ds::DomainSystem = domainSystem(sc)
    return (modelName, _emitModule(ds.g, modelName, functionDefs, ds.u0, ds.d0, ds.a0, ds.uNominal, ds.aNominal, ds.fixedMask, ds.stateNames,
                                   ds.algebraicNames, ds.discreteNames; keepsArrays = ds.keepsArrays,
                                   startRules = ds.startRules, startFixed = ds.startFixed, placeholderStarts = ds.placeholderStarts,
                                   owner))
  catch err
    err isa Union{NotSupported, Passes.IndexReduction.NotHandled} || rethrow(err)
    return (nothing, err isa NotSupported ? err.msg : sprint(showerror, err))
  end
end

"""
The external objects the code reads (`Gen.objects`) as the module's constants `OBJECT_k`: each made once, when the
module is evaluated, by its constructor's call on the translated parameter values (`PARAMETER_VALUES`), and registered
under the model `owner` with its destructor (`CodeGeneration._externalObjectRef`); the objects of the model's build
before this one are freed first (by the module of the modes for a structural mode's module, `owner` not `modelName`:
`structuralModesModule`). The elements of an array of them also as the array `OBJECTS_k` (`k` its first element's), of
the array's dimensions. NotSupported for a constructor call without code.

One made at each start (`Gen.startObjects`: its constructor reads a parameter computed there) is held in a `RefValue`
(`OBJECT_k[]`), made first from the translated values and again by `parameterValues` when the values its constructor
reads differ from the last ones (`startObject!`), after the last of them in the rules' order (`ruleOrder`;
`START_OBJECTS`). The module holds one such object: a problem made at another start replaces it, and a solve or a read
of another problem's solution makes it again from that problem's values (`startObjects!` in `replayObjects!`).
"""
function _objectDefinitions(g::Gen, modelName::String, owner::String, ruleOrder::Vector{Symbol})::Vector{Any}
  local starts::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  local cases::Vector{Any} = Any[]
  local model::String = _OMBACKEND.canonicalName(owner)
  local defs::Vector{Any} = (owner == modelName && !isempty(g.objects)) ?
    Any[:($(_OMBACKEND.CodeGeneration.freeExternalObjects!)($model))] : Any[]
  local arrays::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  local order::Vector{String} = String[]   #= the arrays in the order of their first elements: the same code each time =#
  local position::Dict{Symbol, Int} = Dict{Symbol, Int}(s => j for (j, s) in enumerate(ruleOrder))
  local inputSyms::Set{Symbol} = Set{Symbol}()
  for (k::Int, o::ObjectSlot) in enumerate(g.objects)
    local deps::Vector{String} = _bindingDeps(g, g.vars[o.param].var)
    local rule::Any = _bindingCode(g, ParameterBinding(o.param, deps, :scalar, IR[o.value]))
    rule === nothing && ns("the constructor of the external object $(o.label)")
    local made::Expr = :($(_OMBACKEND.CodeGeneration._externalObjectRef)($(QuoteNode(Symbol(o.label))), ($rule)(PARAMETER_VALUES),
                                                                        $(QuoteNode(Symbol(o.destructor))), $model))
    if o.param in g.startObjects
      o.label == o.param || ns("an array of external objects made at each start: $(o.param)")
      local syms::Vector{Symbol} = Symbol[g.paramSyms[d] for d in deps]
      local last::Symbol = ruleOrder[maximum(s::Symbol -> position[s], syms)]
      union!(inputSyms, syms)
      push!(get!(Vector{Int}, starts, last), k)
      local (object::Symbol, inputs::Symbol, ruleName::Symbol) =
        (Symbol("OBJECT_", k), Symbol("OBJECT_INPUTS_", k), Symbol("OBJECT_RULE_", k))
      push!(defs, :(function $(ruleName)(vals) $(rule.args[2]) end))
      push!(defs, :(const $(object) = let o = $made; Base.RefValue{typeof(o)}(o) end))
      push!(defs, :(const $(inputs) = Base.RefValue{Any}(Any[PARAMETER_VALUES[s] for s in $(syms)])))
      push!(cases, :(k == $k && return $(_startObject!)($object, $inputs, $ruleName, $(syms), $(QuoteNode(Symbol(o.label))),
                                                          $(QuoteNode(Symbol(o.destructor))), $model, vals)))
      continue
    end
    push!(defs, :(const $(Symbol("OBJECT_", k)) = $made))
    o.label == o.param && continue
    haskey(arrays, o.param) || push!(order, o.param)
    push!(get!(Vector{Int}, arrays, o.param), k)
  end
  for nm::String in order
    local slots::Vector{Int} = arrays[nm]
    local dims::Vector{Int} = g.vars[nm].dims
    local vect::Expr = Expr(:vect, Any[Symbol("OBJECT_", k) for k in slots]...)   #= row-major =#
    push!(defs, :(const $(Symbol("OBJECTS_", slots[1])) =
                    $(length(dims) == 1 ? vect : :(permutedims(reshape($vect, $(reverse(dims)...)), $(length(dims)):-1:1)))))
  end
  push!(defs, :(const START_OBJECTS = $(starts)))
  #= the parameters their constructors read (`startObjects!`) =#
  push!(defs, :(const START_OBJECT_INPUTS = $(inputSyms)))
  push!(defs, isempty(cases) ? :(const startObject! = $(_noStartObject)) :
                               :(function startObject!(k::Int, vals::Dict{Symbol, Any})::Bool $(cases...); return false end))
  return defs
end

"In the place of `startObject!` of a model without external objects made at each start: none made again."
_noStartObject(::Int, ::Dict{Symbol, Any})::Bool = false

"""
The external object made at each start `object` (`_objectDefinitions`) made again by its constructor's `rule` from
`vals` where the values of the parameters it reads (`deps`) differ from those it was made of (`inputs`); the one
before freed. Whether it was made again.
"""
function _startObject!(object::Base.RefValue, inputs::Base.RefValue{Any}, rule::Function, deps::Vector{Symbol},
                       name::Symbol, destructor::Symbol, model::String, vals::Dict{Symbol, Any})::Bool
  local now::Vector{Any} = Any[vals[s] for s in deps]
  isequal(now, inputs[]) && return false
  object[] = _OMBACKEND.CodeGeneration._replacedExternalObject(object[], name, rule(vals), destructor, model)
  inputs[] = now
  return true
end

"""
A parameter's binding as code over the parameters it reads (`_bindingCode`, of the domain level's `ParameterBinding`):
a scalar's value; an array's its elements, shaped as the parameter's value, or one value for every element (`each`);
`nothing` where it has none.
"""
function _bindingCode(g::Gen, b::ParameterBinding)
  b.kind === :none && return nothing
  local dims::Vector{Int} = g.vars[b.name].dims
  #= a String parameter it reads is its translated value: an override of it does not reach the binding (refused) =#
  local ncomp::Int = b.kind === :components ? (b.values[2]::Lit).v : 0
  local perComponent::Vector{String} = b.kind === :components ? (b.values[3]::Lit).v : String[]
  b.kind === :components && (b = ParameterBinding(b.name, b.deps, b.kind, b.values[1:1]))
  b = ParameterBinding(b.name, b.deps, b.kind, IR[_stringValues!(g, x) for x in b.values])
  try
    #= a parameter read per component (`:components`) under its symbol with `_all`: the component's part its symbol =#
    #= `#` keeps it apart from another parameter's symbol (`c.a_all`) =#
    local whole = (d::String) -> d in perComponent ? Symbol(g.paramSyms[d], "#all") : g.paramSyms[d]
    local locals::Vector{Expr} = Expr[:(local $(whole(d))::$(typeof(_paramValue!(g, d))) = vals[$(QuoteNode(g.paramSyms[d]))])
                                      for d in b.deps]
    #= one the start gives (`Gen.startBindings`): the start time as `t` =#
    haskey(g.startBindings, b.name) && push!(locals, :(local t::Float64 = get(vals, $(QuoteNode(START_TIME_KEY)), 0.0)))
    local value::Any = if b.kind === :scalar
      jl(g, b.values[1])
    elseif b.kind === :value
      #= a copy: another parameter's array as a whole (`b = a`) is its own after an element override =#
      :(copy($(jl(g, b.values[1]))))
    elseif b.kind === :components
      local parts::Vector{Expr} = Expr[:($(g.paramSyms[d]) = OMBackend.CodeGeneration.ArrayPreserveDE._componentOf($(whole(d)), I))
                                       for d in perComponent]
      local rest::Vector{Any} = Any[:(:) for _ in (ncomp + 1):length(dims)]
      :(begin
          local out = zeros($(eltype(typeof(_paramValue!(g, b.name)))), $(dims...))
          for I in CartesianIndices(($(dims[1:ncomp]...),))
            $(Expr(:let, Expr(:block, parts...), :(out[Tuple(I)..., $(rest...)] = $(jl(g, b.values[1])))))
          end
          out
        end)
    elseif b.kind === :each
      :(fill($(jl(g, b.values[1])), $(dims...)))
    else
      local vect::Expr = Expr(:vect, Any[jl(g, x) for x in b.values]...)
      length(dims) == 1 ? vect : :(permutedims(reshape($vect, $(reverse(dims)...)), $(length(dims)):-1:1))
    end
    return :((vals) -> begin
      $(locals...)
      $value
    end)
  catch err
    err isa NotSupported || rethrow(err)
    return nothing
  end
end

"""
The part of a component array's parameter `x` of the component `I` (its first dimensions): an element where those are
all its dimensions, else the array of the rest (`:components` bindings).
"""
_componentOf(x::AbstractArray, I::CartesianIndex) =
  ndims(x) == length(I) ? x[I] : x[Tuple(I)..., ntuple(_ -> Colon(), ndims(x) - length(I))...]

include("arrayEvents.jl")
include("arrayAsserts.jl")
include("arrayInitialization.jl")
include("arrayEntry.jl")
include("arrayModes.jl")
include("arrayColdTape.jl")
include("mainGeneration.jl")

end #= module ArrayPreserveDE =#
