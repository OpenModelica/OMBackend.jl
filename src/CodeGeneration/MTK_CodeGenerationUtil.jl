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
  The lowering of SimCode expressions to the ModelingToolkit model (`expToJuliaExpMTK`, one
  method per expression), of conditions to zero-crossing functions and callback conditions, and
  the values the code generation needs at the start of the simulation (the t0 value map, the
  initial branches of if-equations).
=#
module MTK_CodeGenerationUtil

import DataStructures
using DataStructures: OrderedSet
import MacroTools
using ModelingToolkit
using LinearAlgebra

import ...SimCode
import ...OMBackend
import ..AlgorithmicCodeGeneration
using ..CodeGenerationUtil
import ..CodeGeneration: lowerKnownSymbolicFunctionCall, _exprOfArgs
import ..MTKDump: dumpPreStructuralSimplifyExpr

import ...@BACKEND_LOGGING

import Symbolics
import SymbolicUtils
import OMRuntimeExternalC

const SC = SimCode

#= Conditions =#

"""
    expToJuliaBoolMTK(cond, simCode; cachedChange = false)

A condition of a DiscreteCallback as a Julia Boolean: relations and `&&`, `||`, `!` as such
(`expToJuliaExpMTK` encodes them arithmetically, for Symbolics in the equations); `change(x)`
as `x != pre(x)` and `edge(b)` as `b and not pre(b)`, from the integrator's previous state (the
values the callback cached before its sweep with `cachedChange`); `initial()` and
`terminal()` false: the callback runs neither in the initialization (the initial algorithms
do) nor at the end.
"""
function expToJuliaBoolMTK(cond::SC.Exp, simCode::SC.SIM_CODE; cachedChange::Bool = false)
  if cond isa SC.RELATION
    local op = opKindToJuliaOperator(cond.op)
    return :($op($(expToJuliaExpMTK(cond.exp1, simCode)), $(expToJuliaExpMTK(cond.exp2, simCode))))
  elseif cond isa SC.LBINARY
    local a = _boolOperandMTK(cond.exp1, simCode, cachedChange)
    local b = _boolOperandMTK(cond.exp2, simCode, cachedChange)
    return cond.op === SC.OP_AND ? :($a && $b) : :($a || $b)
  elseif cond isa SC.LUNARY
    return :(!($(_boolOperandMTK(cond.exp, simCode, cachedChange))))
  elseif cond isa SC.CALL && cond.kind === SC.CALL_BUILTIN
    if length(cond.args) == 1 && cond.name in (:noEvent, :change, :edge)
      local arg = only(cond.args)
      cond.name === :noEvent && return expToJuliaBoolMTK(arg, simCode; cachedChange)
      local curr = expToJuliaBoolMTK(arg, simCode; cachedChange)
      #= An expression on time: its value at the step's start, the left limit of a time event (CDL TrueFalseHold's
         `edge(time >= pre(entryTimeTrue) + trueHoldDuration)`; as pre() of its references only, the expression
         itself, and the hold never ended). =#
      local prev = (!(arg isa SC.EXP_CREF) && "time" in SC.allCrefNames(arg)) ? :(let t = integrator.tprev; $(curr) end) :
                   _preValueLookup(arg, simCode; cachedChange)
      #= a Boolean discrete is a Float64 (0.0/1.0) in the state vector (`boolValue`) =#
      return cond.name === :change ? _changedExpr(arg, curr, prev) :
        :(OMBackend.CodeGeneration.boolValue($(curr)) && !OMBackend.CodeGeneration.boolValue($(prev)))
    end
    cond.name in (:initial, :terminal) && return false
  end
  return expToJuliaExpMTK(cond, simCode)
end

"""
An operand of not/and/or: a Boolean variable (or its pre()) is a Float64 (0.0/1.0) in the
state vector, and `!active` threw a MethodError (`when not active`, the StateGraph steps).
"""
function _boolOperandMTK(e::SC.Exp, simCode::SC.SIM_CODE, cachedChange::Bool)
  local x = expToJuliaBoolMTK(e, simCode; cachedChange)
  local isBool = e isa Union{SC.LogicalExp, SC.BCONST} ||
                 (e isa SC.CALL && e.kind === SC.CALL_BUILTIN && e.name in (:change, :edge, :initial, :terminal))
  return isBool ? x : :(OMBackend.CodeGeneration.boolValue($x))
end

"""
The value of a reference before the event, in a discrete callback: from the integrator's
previous state (`lookuptableStates` the callback's table of the states' indices), read
through the integrator (the affect binds the model's variables by name: one named `x`
replaced the state vector `x`, a BoundsError). A parameter's, a constant's: its value.
"""
function _preValueLookup(arg::SC.Exp, simCode::SC.SIM_CODE; cachedChange::Bool = false)
  arg isa SC.EXP_CREF || return expToJuliaExpMTK(arg, simCode)
  local entry = get(simCode.stringToSimVarHT, SC.crefName(arg.cref), nothing)
  (entry === nothing || SC.isScalarParameter(last(entry))) && return expToJuliaExpMTK(arg, simCode)
  local name = last(entry).name
  cachedChange && return :(get(_changePreValues, $(QuoteNode(Symbol(name))), integrator.u[lookuptableStates[$(QuoteNode(Symbol(name)))]]))
  return :(integrator.uprev[lookuptableStates[$(QuoteNode(Symbol(name)))]])
end

"""
    transformToMTKContinuousCondition(cond, simCode; atInitial = false, normalized = false)

The zero-crossing function of a condition: negative where the condition holds. A relation
`a < b` as `a - b`; `==`, `<>`, a Boolean variable or call `b` as `0.5 - b`; `or`, `and`, `not`
as `min`, `max`, `-`; `initial()` a constant, negative at the initialization (`atInitial`, the
condition's initial value) and positive after it (the event iteration's start re-evaluation
reads the runtime one: MSL FluxTubes' Tellinen hysteresis stayed in its `if initial()` branch).

`normalized`: each relation's difference divided by its own scale, `1 + max(|a|, |b|)`
(`_operandScaleExpr`), so that where min/max combine several relations a hysteresis is
relative to each one's operands (OpenModelica's per-relation hysteresis).
"""
function transformToMTKContinuousCondition(cond::SC.Exp, simCode::SC.SIM_CODE;
                                           atInitial::Bool = false, normalized::Bool = false)
  local difference = (@nospecialize(a::SC.Exp), @nospecialize(b::SC.Exp)) -> begin
    local ja = expToJuliaExpMTK(a, simCode); local jb = expToJuliaExpMTK(b, simCode)
    normalized ? :(($(ja) - $(jb)) / $(_operandScaleExpr(Any[ja, jb]))) : :($(ja) - $(jb))
  end
  local sub = c::SC.Exp -> transformToMTKContinuousCondition(c, simCode; atInitial, normalized)
  if cond isa SC.RELATION
    cond.op in (SC.OP_LESS, SC.OP_LESSEQ) && return difference(cond.exp1, cond.exp2)
    cond.op in (SC.OP_GREATER, SC.OP_GREATEREQ) && return difference(cond.exp2, cond.exp1)
    #= `==`, `<>`: true is 1, false 0; negative when true (`b - 0.5` inverted the polarity:
       `nperiod == 0` with nperiod = -1 read true inside a min). =#
    return :(0.5 - $(expToJuliaExpMTK(cond, simCode)))
  elseif cond isa SC.LBINARY
    return cond.op === SC.OP_OR ? :(min($(sub(cond.exp1)), $(sub(cond.exp2)))) :
                                  :(max($(sub(cond.exp1)), $(sub(cond.exp2))))
  elseif cond isa SC.LUNARY
    return :(-($(sub(cond.exp))))
  elseif SC.isBuiltin(cond, :noEvent)
    length(cond.args) == 1 || OMBackend.unsupported("noEvent with several arguments in a condition", cond)
    return sub(only(cond.args))
  elseif SC.isBuiltin(cond, :initial)
    return atInitial ? :(-1) : :(1)
  elseif cond isa Union{SC.EXP_CREF, SC.PRE, SC.CALL}
    return :(0.5 - $(expToJuliaExpMTK(cond, simCode)))
  end
  OMBackend.unsupported("condition expression", cond)
end

"The zero-crossing equation `zc ~ 0` of a condition (`transformToMTKContinuousCondition`)."
transformToMTKContinuousConditionEquation(@nospecialize(cond::SC.Exp),
                                          simCode::SC.SIM_CODE; atInitial::Bool = false)::Expr =
  :($(transformToMTKContinuousCondition(cond, simCode; atInitial)) ~ 0)

"""
True if the condition holds at its zero-crossing boundary (zc == 0): the normalized
crossing function cannot tell >= from > there, the relation's operator decides.
Conservative: false for anything but a (negated, noEvent-wrapped) relation.
"""
function condClosedAtBoundary(cond::SC.Exp)::Bool
  cond isa SC.RELATION && return cond.op in (SC.OP_LESSEQ, SC.OP_GREATEREQ, SC.OP_EQUAL)
  (cond isa SC.LUNARY && cond.exp isa SC.RELATION) && return cond.exp.op in (SC.OP_LESS, SC.OP_GREATER)
  (SC.isBuiltin(cond, :noEvent) && length(cond.args) == 1) && return condClosedAtBoundary(only(cond.args))
  return false
end

#= Relation semantics for events (MLS 8.5, OpenModelica's relationhysteresis): a relation
   keeps its value during integration and changes only at events; its crossing function has
   a hysteresis relative to that value, so it is never zero after the initialization or after
   an event (FMI 3.0 3.1.1). =#

"The relations of a condition that generate events (not inside noEvent)."
function _eventRelations(cond::SC.Exp)::Vector{SC.RELATION}
  return _eventRelations!(SC.RELATION[], cond)
end

"`_eventRelations` of `e` onto `out`: a relation's operands and noEvent() are not searched."
function _eventRelations!(out::Vector{SC.RELATION}, e::SC.Exp)::Vector{SC.RELATION}
  SC.isBuiltin(e, :noEvent) && return out
  e isa SC.RELATION && return push!(out, e)
  for c::SC.Exp in SC.children(e)
    _eventRelations!(out, c)
  end
  return out
end

"""
The scale of a condition's operands, `1 + max(|a|, |b|, ...)`, for the hysteresis width
`H * scale` (OpenModelica: max(|a|,|b|) + nominal).
"""
function _conditionScaleExpr(cond::SC.Exp, simCode::SC.SIM_CODE)
  local terms = Any[]
  for rel in _eventRelations(cond)
    push!(terms, expToJuliaExpMTK(rel.exp1, simCode), expToJuliaExpMTK(rel.exp2, simCode))
  end
  isempty(terms) && return 1.0
  return _operandScaleExpr(terms)
end

"""
`1 + max(|x|, ...)` of lowered operands. An infinite operand (the MSL Spice3 V_pulse's
default pulse width and period, inf, in `time >= T0 + Tfalling`) is left out: it made the
hysteresis infinite.
"""
function _operandScaleExpr(xs::Vector{Any})
  local terms = Any[:(ModelingToolkit.ifelse(abs($(x)) < 1.0e300, abs($(x)), 0.0)) for x in xs]
  return length(terms) == 1 ? :(1.0 + $(terms[1])) : :(1.0 + max($(terms...)))
end

"""
The literal value of a condition (as at the initialization), as a Julia Bool expression
over `observed.zcK`: each relation from its own crossing function, `<`/`>` strict and
`<=`/`>=` closed, and/or/not as such. `obsKws` collects the observed crossing functions.
Nothing for a condition of another shape.
"""
function _literalConditionExpr(cond::SC.Exp, simCode::SC.SIM_CODE, obsKws::Vector{Expr})
  local rec = e::SC.Exp -> _literalConditionExpr(e, simCode, obsKws)
  local observe = function (zc)
    local name = Symbol("zc", length(obsKws) + 1)
    push!(obsKws, Expr(:kw, name, zc))
    return :(observed.$(name))
  end
  if cond isa SC.RELATION
    local zc = observe(transformToMTKContinuousCondition(cond, simCode))
    #= == and <> cross as 0.5 - (a == b): negative exactly when it holds =#
    return cond.op in (SC.OP_LESSEQ, SC.OP_GREATEREQ) ? :($(zc) <= 0) : :($(zc) < 0)
  elseif cond isa SC.LBINARY
    local l = rec(cond.exp1); local r = rec(cond.exp2)
    (l === nothing || r === nothing) && return nothing
    return cond.op === SC.OP_AND ? :($(l) && $(r)) : :($(l) || $(r))
  elseif cond isa SC.LUNARY
    local inner = rec(cond.exp)
    return inner === nothing ? nothing : :(!$(inner))
  elseif SC.isBuiltin(cond, :noEvent)
    return length(cond.args) == 1 ? rec(only(cond.args)) : nothing
  elseif cond isa SC.EXP_CREF
    return :($(observe(expToJuliaExpMTK(cond, simCode))) > 0.5)
  elseif cond isa SC.BCONST
    return cond.value
  end
  return nothing
end

#= State of the lowering =#

#= The spatialDistribution() calls of the model being generated (spatialDistributions.jl), as (key, arguments): its
   arguments as scalar Julia expressions (in0, in1, x, positiveVelocity as 1.0 or 0.0, the initial points, the
   initial values). A call's position is the index of its distribution; its two outputs share it. Reset with
   DELAY_CALLS. =#
const SPATIAL_CALLS = Tuple{String, Vector{Any}}[]

#= The delay() calls of the model being generated (delays.jl), as (key, argument, delay time)
   with the argument and the delay time as Julia expressions; a call's position is the index
   of its history, and an equal call shares it. With DELAY_MODEL, the name the histories are
   kept under. Both reset at the start of each model's (or structural mode's) generation. =#
const DELAY_CALLS = Tuple{String, Any, Any}[]
const DELAY_MODEL = Ref{Symbol}(:none)
#= The position of each key in DELAY_CALLS and SPATIAL_CALLS: reset with them (`resetLoweringCalls!`) =#
const DELAY_INDEX = Dict{String, Int}()
const SPATIAL_INDEX = Dict{String, Int}()

"Empties DELAY_CALLS and SPATIAL_CALLS with their indices, at the start of a model's (or structural mode's) generation."
function resetLoweringCalls!()::Nothing
  empty!(DELAY_CALLS); empty!(DELAY_INDEX)
  empty!(SPATIAL_CALLS); empty!(SPATIAL_INDEX)
  return nothing
end

function _delayIndex!(key::String, x, delayTime)::Int
  return get!(DELAY_INDEX, key) do
    push!(DELAY_CALLS, (key, x, delayTime))
    length(DELAY_CALLS)
  end
end

#= The argument of a when body the event iteration runs (codeGen.jl: the relation whens of
   `_emitRelationWhen`, and the discrete-when and elsewhen-arm affects): the state before the
   current sweep, indexed by `lookuptableStates`. =#
const PRE_SNAPSHOT = :__prevals
#= The state index a when assignment writes through (`integrator.u[i]`): a reserved name, the
   body binds the model's variables by their own names (a discrete `idx` indexing a table,
   BuildingsRepro.ParameterArrayByDiscreteIndex). =#
const STATE_INDEX = :__stateIdx
#= The homotopy parameter λ (homotopy(actual, simplified), MLS 3.7.4.4): 1 in a simulation;
   the initialization of a model with homotopy() goes from 0 (the simplified expressions) to 1
   (`_homotopyContinuation`), as OpenModelica's default does. =#
const HOMOTOPY_LAMBDA = :_homotopyLambda
#= Whether homotopy() is lowered as the blend in λ: in the continuous equations and the
   initialization equations only (ODE_MODE_MTK_MODEL_GENERATION), where λ is a parameter and
   the continuation acts. Elsewhere (when bodies and conditions, relations, if-equation
   branches, bindings, observed equations) the actual expression: the blend read an undefined
   λ there (an UndefVarError at the first event), and λ is 1 after the initialization. =#
const HOMOTOPY_BLEND = Base.ScopedValues.ScopedValue(false)

#= Whether an if-expression a branch of which calls a model function is lowered as `_blendOrBranch` (each branch a
   thunk): in the initialization's constraints (generateInitialEquationsAsConstraints), where a branch's call with the
   build's values may fail where the branch is not taken. =#
const LAZY_CALL_BRANCHES = Base.ScopedValues.ScopedValue(false)

#= Whether a scalar if-expression a branch of which calls a model function is an `ifelse`, not the blend: in a
   parameter's binding (`_parameterBindingExpr`), whose value the build resolves with the parameters' values; the branch
   not taken calls the function with values it fails for (NaN), and the blend's `0 * NaN` was NaN (Buildings'
   FlowMachineInterface `powEu_internal = if curve == 1 then Euler.power(...) else ...`: "parameters that do not
   resolve to finite numbers"). =#
const IFELSE_CALL_BRANCHES = Base.ScopedValues.ScopedValue(false)
#= Both are `_blendOrBranch`: a parameter's binding the build evaluates with values (`w = if curve == 1 then
   curveSlope(V) else curveSlope(V2)`) calls only the branch taken where the other throws. =#

"""
    _blendOrBranch(c, a, b, useIfelse)

An if-expression of the condition `c` and the branches' thunks `a`, `b` at the build: the blend `c * a + (1 - c) * b`
where both branches evaluate (`ifelse` where `useIfelse`, as `expToJuliaExpMTK` of the if-expression); where one throws a Modelica error (`error`, an assertion of a function: Buildings'
FlowMachineInterface, `if curve == 1 then preDer1 = splineDerivatives(pCur1...) elseif ...`, the curves of the other
cases zeros, "x must be strictly increasing"), the branch `c` takes, or for a symbolic `c` an `ifelse` with NaN for
that branch (the branch not taken: a Modelica error in the taken one fails the simulation anyway).
"""
function _blendOrBranch(c, a::F, b::G, useIfelse::Bool) where {F <: Function, G <: Function}
  local va = _branchValue(a)
  local vb = _branchValue(b)
  if va !== nothing && vb !== nothing
    return useIfelse ? ifelse(_noEventCondition(c), va, vb) : c * va + (1 - c) * vb
  end
  #= a value, not a symbolic `Num` (a Number too); the branch taken evaluated already where it did =#
  if c isa Union{Bool, Integer, AbstractFloat}
    return _noEventCondition(c) ? (va === nothing ? a() : va) : (vb === nothing ? b() : vb)
  end
  (va === nothing && vb === nothing) && return a()
  local x = va === nothing ? _nanLike(vb) : va
  local y = vb === nothing ? _nanLike(va) : vb
  local cond = _noEventCondition(c)
  return x isa AbstractArray ? map((p, q) -> ifelse(cond, p, q), x, y) : ifelse(cond, x, y)
end

"The value of a branch's thunk; `nothing` where it throws a Modelica error (`_blendOrBranch`)."
function _branchValue(f::F) where {F <: Function}
  try
    return f()
  catch err
    err isa Union{ErrorException, OMBackend.CodeGeneration.ModelicaAssertionError} || rethrow()
    return nothing
  end
end

_nanLike(x::AbstractArray) = fill(NaN, size(x))
_nanLike(::Any) = NaN

#= Where `pre(v)` of a variable is read while a when body is lowered: false, from `v` itself;
   true (within `with(PRE_FROM_SNAPSHOT => true)`), from `PRE_SNAPSHOT`, so a body sees the
   pre() values even when an earlier body of the same sweep assigned the variable. =#
const PRE_FROM_SNAPSHOT = Base.ScopedValues.ScopedValue(false)

#= The calls a when body evaluates once (createWhenStatementsMTK's `_whenBodyCalls`), each by the
   local function that evaluates it on its first use and keeps its result; empty outside one. =#
const WHEN_BODY_CALLS = Base.ScopedValues.ScopedValue(Dict{SC.CALL, Symbol}())

"""
The local function by which the when body being lowered evaluates `call` once (WHEN_BODY_CALLS),
or nothing.
"""
_whenBodyCall(call::SC.Exp)::Union{Nothing, Symbol} = call isa SC.CALL ? get(WHEN_BODY_CALLS[], call, nothing) : nothing

#= Expressions =#

"""
    expToJuliaExpMTK(e, simCode)

The Julia expression of the SimCode expression `e` in the ModelingToolkit model: a reference
by its variable's symbol, `time` as `t`, `der(x)` as `D(x)`; the Boolean operators
arithmetically (`a and b` as `a * b`: neither `&&` nor `&` works on Symbolics' mix of Bool, Num
and BasicSymbolic); an if-expression of Real branches as `c * a + (1 - c) * b`; a call of the
model's functions with its records' fields as arguments, of a built-in by its implementation.
"""
function expToJuliaExpMTK end

expToJuliaExpMTK(e::SC.ValueLiteral, ::SC.SIM_CODE)::Expr = quote $(e.value) end
expToJuliaExpMTK(::SC.WILD, ::SC.SIM_CODE)::Expr = quote _ end
"An enumeration literal is its index."
expToJuliaExpMTK(e::SC.ENUM_LITERAL, ::SC.SIM_CODE)::Expr = quote $(e.index) end

function expToJuliaExpMTK(e::SC.EXP_CREF, simCode::SC.SIM_CODE)::Expr
  (e.cref.sym === :time && e.ty isa SC.TYPE_REAL) && return quote t end
  e.ty isa SC.TYPE_ARRAY && return _wholeArrayExpr(e, simCode)
  if !isempty(e.cref.subs)
    local element = _arrayElementExpr(e.cref, simCode)
    element === nothing || return element
  end
  return _variableExpr(e.cref, simCode)
end

"`der(x)`: `D(x)`."
expToJuliaExpMTK(e::SC.DER, ::SC.SIM_CODE)::Expr = quote D($(_crefSymbol(e.cref))) end

"""
`pre(x)`: in a when body lowered with PRE_FROM_SNAPSHOT, the value of `x` before the event
iteration's sweep; else `x` (a callback reads its arguments before the affect changes them).
"""
function expToJuliaExpMTK(e::SC.PRE, simCode::SC.SIM_CODE)::Expr
  local name = SC.crefName(e.cref)
  local entry = get(simCode.stringToSimVarHT, name, nothing)
  if PRE_FROM_SNAPSHOT[] && entry !== nothing && !SC.isScalarParameter(last(entry))
    return :($(PRE_SNAPSHOT)[lookuptableStates[$(QuoteNode(Symbol(name)))]])
  end
  return quote $(Symbol(name)) end
end

function expToJuliaExpMTK(e::SC.BINARY, simCode::SC.SIM_CODE)::Expr
  local op = binaryOperator(e)
  return :($op($(expToJuliaExpMTK(e.exp1, simCode)), $(expToJuliaExpMTK(e.exp2, simCode))))
end

"`-a`; `-(-a)` written `a` (Symbolics folds it as well, but only after the module's text is built and parsed)."
function expToJuliaExpMTK(e::SC.UNARY, simCode::SC.SIM_CODE)::Expr
  (e.op === SC.OP_UMINUS && e.exp isa SC.UNARY && e.exp.op === SC.OP_UMINUS) &&
    return expToJuliaExpMTK(e.exp.exp, simCode)
  return :($(opKindToJuliaOperator(e.op))($(expToJuliaExpMTK(e.exp, simCode))))
end

"`not a`: `1 - a`."
expToJuliaExpMTK(e::SC.LUNARY, simCode::SC.SIM_CODE)::Expr = :(1 - $(expToJuliaExpMTK(e.exp, simCode)))

"""
`a and b`: `a * b`; `a or b`: `a + b - a * b`, the operands bound once (spliced twice, a
left-nested chain of ors grew exponentially: Digital RAM and table when-conditions).
"""
function expToJuliaExpMTK(e::SC.LBINARY, simCode::SC.SIM_CODE)::Expr
  local a = expToJuliaExpMTK(e.exp1, simCode)
  local b = expToJuliaExpMTK(e.exp2, simCode)
  e.op === SC.OP_AND && return :($(a) * $(b))
  return :(let _a = $(a), _b = $(b); _a + _b - _a * _b end)
end

function expToJuliaExpMTK(e::SC.RELATION, simCode::SC.SIM_CODE)::Expr
  local op = opKindToJuliaOperator(e.op)
  return quote ($op($(expToJuliaExpMTK(e.exp1, simCode)), $(expToJuliaExpMTK(e.exp2, simCode)))) end
end

"""
`if c then a else b`: of a literal condition its branch; of Real branches `c * a + (1 - c) * b`
(ModelingToolkit.ifelse has dispatch problems with BasicSymbolic and Num); else
`ifelse(c, a, b)` (a String, a tuple: CombiTables' `if useFile then fileName else "NoName"`).
"""
function expToJuliaExpMTK(e::SC.IFEXP, simCode::SC.SIM_CODE)::Expr
  if e.cond isa SC.BCONST
    return quote
      $(LineNumberNode(@__LINE__, "evaluated if expr"))
      $(expToJuliaExpMTK(e.cond.value ? e.thenExp : e.elseExp, simCode))
    end
  end
  local c = expToJuliaExpMTK(e.cond, simCode)
  local a = _guardNonIntegerPowerBasesForEagerBranch(expToJuliaExpMTK(e.thenExp, simCode))
  local b = _guardNonIntegerPowerBasesForEagerBranch(expToJuliaExpMTK(e.elseExp, simCode))
  (_ifexpBranchIsNonReal(e.thenExp) || _ifexpBranchIsNonReal(e.elseExp)) && return :(ifelse(OMBackend.CodeGeneration.boolValue($(c)), $(a), $(b)))
  #= not of array branches: Symbolics' ifelse of a Num condition takes scalars =#
  local useIfelse::Bool = !(SC.typeOf(e.thenExp) isa SC.TYPE_ARRAY) && (_dividesByVariable(e.thenExp) || _dividesByVariable(e.elseExp))
  local callsFunction::Bool = (LAZY_CALL_BRANCHES[] || IFELSE_CALL_BRANCHES[]) &&
                              (_callsModelFunction(e.thenExp) || _callsModelFunction(e.elseExp))
  #= a parameter's binding: the branch not taken, a call of the build's values that fails, NaN in the blend
     (IFELSE_CALL_BRANCHES) =#
  useIfelse = useIfelse || (callsFunction && IFELSE_CALL_BRANCHES[] && !(SC.typeOf(e.thenExp) isa SC.TYPE_ARRAY))
  callsFunction &&
    return :(OMBackend.CodeGeneration.MTK_CodeGenerationUtil._blendOrBranch($(c), () -> $(a), () -> $(b), $(useIfelse)))
  useIfelse && return :(ifelse(OMBackend.CodeGeneration.MTK_CodeGenerationUtil._noEventCondition($(c)), $(a), $(b)))
  return :($(c) * $(a) + (1 - $(c)) * $(b))
end

"Whether `e` calls a model function (not a built-in)."
_callsModelFunction(e::SC.Exp)::Bool = SC.anyExp((x::SC.Exp) -> x isa SC.CALL && x.kind !== SC.CALL_BUILTIN, e)

"""
    _dividesByVariable(e) -> Bool

Whether `e` divides by an expression that is not a literal. The branch an if-expression does not take is evaluated as
well, and at a zero denominator its term in `c * a + (1 - c) * b` is `0 * Inf`, NaN: such an if-expression is an
`ifelse` (Buildings' inverseXRegularized, `if x > delta or x < -delta then 1 / x else ...` at `x = 0`, a volume's
`m_flowInv` at zero flow: DHC FlowDistributionPumpControl NaN at its start).
"""
_dividesByVariable(e::SC.Exp)::Bool =
  SC.anyExp((x::SC.Exp) -> x isa SC.BINARY && x.op === SC.OP_DIV && !_isLiteral(x.exp2), e)

"A literal or its negation (`-2.0`)."
_isLiteral(e::SC.Exp)::Bool = e isa SC.ValueLiteral || (e isa SC.UNARY && e.exp isa SC.ValueLiteral)

"""
    _ifexpBranchIsNonReal(e)

Whether a branch of an if-expression is clearly no Real number, so the arithmetic
`c * a + (1 - c) * b` does not apply: a String (literal, variable, call), a tuple (a guarded
call of several outputs of a sub-clocked partition: `if active then random(pre(state)) else
(pre(y), pre(state))`), an if-expression of such a branch.
"""
function _ifexpBranchIsNonReal(e::SC.Exp)::Bool
  e isa Union{SC.SCONST, SC.TUPLE} && return true
  e isa SC.EXP_CREF && return e.ty isa SC.TYPE_STRING
  e isa SC.CALL && return e.ty isa Union{SC.TYPE_STRING, SC.TYPE_TUPLE}
  e isa SC.IFEXP && return _ifexpBranchIsNonReal(e.thenExp) || _ifexpBranchIsNonReal(e.elseExp)
  return false
end

"""
The condition of a noEvent if-expression as ifelse takes it: a Bool, or a symbolic Bool. A
Boolean the backend holds as a Real (0 or 1: MSL ElastoGap's `contact`) is true above 1/2, and so
is the arithmetic of the logical operators (`a or b` is `a + b - a * b`, `expToJuliaExpMTK` of
`LBINARY`): SymbolicUtils types `Bool + Bool` as a Bool, but rebuilt by a substitution
(ModelingToolkit's `full_equations`) the term is an Int and ifelse refuses it ("Condition of
`ifelse` must be a `Bool`": Buildings' `noEvent(if u > 1e-6 or u < -1e-6 then ...)`, 15 models).
"""
_noEventCondition(c::Bool)::Bool = c
_noEventCondition(c::Number)::Bool = OMBackend.CodeGeneration.boolValue(c)
_noEventCondition(c::Symbolics.Num) = _isSymbolicBool(Symbolics.unwrap(c)) ? c : c > 0.5
_noEventCondition(c::SymbolicUtils.BasicSymbolic) = _isSymbolicBool(c) ? c : c > 0.5

"""
`change(x)` of the values `curr` and `prev`: of a Boolean by `boolValue` (a Float64 0/1 in the state
vector, off by rounding when solved), of another by its value.
"""
function _changedExpr(@nospecialize(x::SC.Exp), curr, prev)::Expr
  SC.typeOf(x) isa SC.TYPE_BOOL || return :(($(curr)) != ($(prev)))
  return :(OMBackend.CodeGeneration.boolValue($(curr)) != OMBackend.CodeGeneration.boolValue($(prev)))
end

"Whether `x` is a Bool that stays one when rebuilt: a variable or a comparison, a logical operation."
function _isSymbolicBool(x::SymbolicUtils.BasicSymbolic)::Bool
  SymbolicUtils.symtype(x) <: Bool || return false
  SymbolicUtils.iscall(x) || return true
  return SymbolicUtils.operation(x) in (<, >, <=, >=, ==, !=, !, &, |, xor)
end
_isSymbolicBool(::Any)::Bool = false

expToJuliaExpMTK(e::SC.CAST, simCode::SC.SIM_CODE)::Expr = quote $(generateCastExpressionMTK(e.ty, e.exp, simCode)) end

"""
    generateCastExpressionMTK(ty, exp, simCode)

A conversion to `ty`: to Real `float(x)`, to a Real array `float.(x)`, to an Integer array
`Int.(round.(x))`.
"""
function generateCastExpressionMTK(@nospecialize(ty::SC.SType), @nospecialize(exp::SC.Exp), simCode::SC.SIM_CODE)::Expr
  local x = expToJuliaExpMTK(exp, simCode)
  ty isa SC.TYPE_REAL && return quote float($(x)) end
  (ty isa SC.TYPE_ARRAY && ty.elementType isa SC.TYPE_REAL) && return quote float.($(x)) end
  (ty isa SC.TYPE_ARRAY && ty.elementType isa SC.TYPE_INTEGER) && return quote Int.(round.($(x))) end
  OMBackend.unsupported("cast to $(ty)", exp)
end

expToJuliaExpMTK(e::SC.TUPLE, simCode::SC.SIM_CODE)::Expr = Expr(:tuple, (expToJuliaExpMTK(x, simCode) for x in e.elements)...)

"""
Output `k` of a call: `tupleElementCall(f, k, args...)`, of an array output of known size
`tupleArrayElementCall(f, k, dims, args...)` (indexing the call, `Num(term)[1]`, is a no-op in
Symbolics); of another tuple the element.
"""
function expToJuliaExpMTK(e::SC.TSUB, simCode::SC.SIM_CODE)::Expr
  e.exp isa SC.CALL || return :($(expToJuliaExpMTK(e.exp, simCode))[$(e.index)])
  local call = e.exp
  call.name === :spatialDistribution && return _spatialDistributionExpr(call, e.index, simCode)
  local once::Union{Nothing, Symbol} = _whenBodyCall(call)
  once === nothing || return :($once()[$(e.index)])
  local fn = QuoteNode(call.name)
  local args = _modelicaFunctionCallArgs(call.args, simCode)
  if e.ty isa SC.TYPE_ARRAY && !isempty(e.ty.dims) && all(>=(0), e.ty.dims)
    return :(OMBackend.CodeGeneration.tupleArrayElementCall($fn, $(e.index), $(Tuple(e.ty.dims)), $(args...)))
  end
  return :(OMBackend.CodeGeneration.tupleElementCall($fn, $(e.index), $(args...)))
end

"""
A field of a record value: `re`, `im` by their projections (a Julia Complex, a record's
NamedTuple, a Symbolics Num of a Complex term: Magnetic.FundamentalWave's
`Complex.'*'.multiply(c1, c2).re`); another by name, or by position in a tuple of a function's
outputs.
"""
function expToJuliaExpMTK(e::SC.RSUB, simCode::SC.SIM_CODE)::Expr
  local ix = AlgorithmicCodeGeneration._positionalFieldIndex(e.exp, e.index)
  #= a field of a model function's record result by its position: as an output of the call (TSUB), whose symbolic
     arguments make a term of the field; the call with them was one term, no record (Buildings' Movers
     `Euler.getPeak(...).V_flow` of the pressure curve's parameters: FieldError on a Num) =#
  if ix >= 1 && e.exp isa SC.CALL && e.exp.kind !== SC.CALL_BUILTIN && !(e.fieldName in ("re", "im"))
    local fnName = String(e.exp.name)
    local i::Union{Nothing, Int} = get(modelFunctionIndex(simCode), fnName, nothing)
    #= one output, the record (its fields' names share the head): with more, TSUB's index would pick an output =#
    if i !== nothing && _oneOutput(simCode.functions[i])
      return expToJuliaExpMTK(SC.TSUB(e.exp, ix, e.ty), simCode)
    end
  end
  local inner = expToJuliaExpMTK(e.exp, simCode)
  e.fieldName == "re" && return :(OMBackend.CodeGeneration._recordFieldRe($inner))
  e.fieldName == "im" && return :(OMBackend.CodeGeneration._recordFieldIm($inner))
  return :(OMBackend.CodeGeneration._recordField($inner, $(QuoteNode(Symbol(e.fieldName))), $(ix)))
end

"""
Whether a function has one output: its outputs (a record output as its fields', `peak_V_flow`, `peak_dp`) of one
cref's head (`peak.V_flow`, `peak.dp`).
"""
function _oneOutput(f::SC.ModelicaFunction)::Bool
  isempty(f.outputs) && return false
  local head = _crefHead(f.outputs[1])
  return all(o -> _crefHead(o) == head, f.outputs)
end

_crefHead(v::SC.FunctionVariable)::SubString{String} = first(split(String(v.cref.name), '.'))

"""
A record value: Modelica's `Complex(re, im)` as Julia's; another as a NamedTuple of its
fields, each wrapped as a Num (a bare BasicSymbolic field broke the arithmetic on a parameter
record passed to a function: Spice3's Mosfet, the ideal gases' DataRecord).
"""
function expToJuliaExpMTK(e::SC.RECORD, simCode::SC.SIM_CODE)::Expr
  if e.name === :Complex && length(e.exps) == 2
    return quote Complex($(expToJuliaExpMTK(e.exps[1], simCode)), $(expToJuliaExpMTK(e.exps[2], simCode))) end
  end
  local fields = Expr[:(Symbolics.wrap($(expToJuliaExpMTK(x, simCode)))) for x in e.exps]
  length(e.fieldNames) == length(fields) || return Expr(:tuple, fields...)
  return Expr(:tuple, Expr(:parameters, (Expr(:(=), Symbol(n), f) for (n, f) in zip(e.fieldNames, fields))...))
end

expToJuliaExpMTK(e::SC.ARRAY_EXP, simCode::SC.SIM_CODE)::Expr = handleArrayExp(e, simCode)

"""
A function argument with bound arguments: a closure calling the function's wrapper (symbolic
arguments make a term, numeric ones a value).
"""
function expToJuliaExpMTK(e::SC.PARTEVALFUNCTION, simCode::SC.SIM_CODE)::Expr
  local callee = Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)), QuoteNode(e.name))
  return AlgorithmicCodeGeneration._partialApplicationExpr(callee, Any[expToJuliaExpMTK(x, simCode) for x in e.args], e)
end

"""
A reduction: `sum`, `product`, `min`, `max` of a generator; an array constructor
`{e for i in u, j in v}` as a comprehension, its last iterator the first dimension
(MLS 10.4.1.2; a Julia comprehension's first iterator is).
"""
function expToJuliaExpMTK(e::SC.REDUCTION, simCode::SC.SIM_CODE)::Expr
  local unrolled = _unrolledReduction(e, simCode)
  unrolled === nothing || return unrolled
  local body = expToJuliaExpMTK(e.body, simCode)
  local iterators = Expr[Expr(:(=), it.name, expToJuliaExpMTK(it.range, simCode)) for it in e.iterators]
  e.reducer === :array && return Expr(:comprehension, body, reverse(iterators)...)
  local f = get(REDUCERS_MTK, e.reducer, nothing)
  f === nothing && OMBackend.unsupported("the reduction $(e.reducer)", e)
  return _reductionCall(f, e.reducer, Expr(:generator, body, iterators...))
end

const REDUCERS_MTK = Dict{Symbol, Symbol}(:sum => :sum, :product => :prod, :min => :minimum, :max => :maximum)

"""
The value of a Modelica reduction over an empty range (MLS 10.3.4.1): `sum` 0, `product` 1, `min` the largest and
`max` the smallest value.
"""
const REDUCTION_EMPTY = Dict{Symbol, Any}(:sum => 0, :product => 1, :min => Inf, :max => -Inf)

"""
    reduceOrEmpty(f, empty, items)

The reduction `f` of `items`, of none `empty`: Julia's `sum`, `prod`, `minimum` and `maximum` of an empty generator
whose element type is not known throw ("reducing over an empty collection"; ModelicaTest Math.TestMatrices2:
`sum(A[i, i] for i in 1:n)` in a function, n = 0).
"""
reduceOrEmpty(f::F, empty, items) where {F} = isempty(items) ? empty : f(items)

"The call of a reduction's Julia function `f` on the generator `items`, an empty range giving the reducer's value for it."
_reductionCall(f::Symbol, reducer::Symbol, items::Expr)::Expr =
  :(OMBackend.CodeGeneration.reduceOrEmpty($f, $(REDUCTION_EMPTY[reducer]), $items))

"The most terms `_unrolledReduction` writes out."
const MAX_UNROLLED_TERMS = 256

"""
The value of an Integer expression of literals (`2 - 1`, a for-equation's bound with its iterator's value in: Buildings'
SingleLayer `sum(RNod[k] for k in 1:i - 1)`); else nothing.
"""
function _constantInteger(@nospecialize(e::SC.Exp), simCode::Union{Nothing, SC.SIM_CODE} = nothing,
                          depth::Int = 0)::Union{Nothing, Int}
  e isa SC.ICONST && return e.value
  if e isa SC.UNARY && e.op === SC.OP_UMINUS
    local a = _constantInteger(e.exp, simCode, depth)
    return a === nothing ? nothing : -a
  elseif e isa SC.BINARY && e.op in (SC.OP_ADD, SC.OP_SUB, SC.OP_MUL)
    local (a, b) = (_constantInteger(e.exp1, simCode, depth), _constantInteger(e.exp2, simCode, depth))
    (a === nothing || b === nothing) && return nothing
    return e.op === SC.OP_ADD ? a + b : e.op === SC.OP_SUB ? a - b : a * b
  elseif e isa SC.EXP_CREF && simCode !== nothing && depth < 8
    #= an Integer parameter of a constant value or binding (a size: `nLay`) =#
    local name::String = SC.crefName(e.cref)
    #= a tunable one keeps its parameter: a new value changes the unrolled sum =#
    OMBackend.isTunableParameter(name) && return nothing
    local entry = get(simCode.stringToSimVarHT, name, nothing)
    entry === nothing && return nothing
    local v::SC.SIMVAR = last(entry)
    (v.varKind isa SC.PARAMETER && v.elementType isa SC.TYPE_INTEGER && isempty(v.dims)) || return nothing
    for x in (v.varKind.value, v.varKind.bindExp)
      x === nothing && continue
      local c = _constantInteger(x, simCode, depth + 1)
      c === nothing || return c
    end
  end
  return nothing
end

"""
`sum`, `product`, `min` or `max` over one iterator of a constant range (_constantInteger) whose body subscripts an
array by the iterator, written out term by term: each `r[k]` then the element `r[2]` the table names. The generator
read the array whole, which the scalar code does not define (Buildings' Conduction.SingleLayer start values and
initial for-equation `sum(RNod[k] for k in 1:i - 1)`: UndefVarError `con_RNod`). Nothing otherwise, or past
MAX_UNROLLED_TERMS terms.
"""
function _unrolledReduction(e::SC.REDUCTION, simCode::SC.SIM_CODE)::Union{Nothing, Expr}
  (e.reducer in (:sum, :product, :min, :max) && length(e.iterators) == 1) || return nothing
  local it::SC.Iterator = only(e.iterators)
  local r = it.range
  r isa SC.RANGE || return nothing
  local (start, stop) = (_constantInteger(r.start, simCode), _constantInteger(r.stop, simCode))
  local step = r.step === nothing ? 1 : _constantInteger(r.step, simCode)
  (start === nothing || stop === nothing || step === nothing || step == 0) && return nothing
  local values = start:step:stop
  length(values) <= MAX_UNROLLED_TERMS || return nothing
  local name::Symbol = it.name
  SC.anyExp(x -> x isa SC.ASUB && any(s -> SC.anyExp(y -> _isIteratorReference(y, name), s), x.subs), e.body) ||
    return nothing
  local terms = Expr[_reductionTerm(e.body, name, v, simCode) for v in values]
  if isempty(terms)
    #= an Expr (a bare literal is not one); Integer for an Integer reduction; an array body's zero has its shape =#
    (e.reducer in (:sum, :product) && !(e.ty isa SC.TYPE_ARRAY)) || return nothing
    local unit = e.reducer === :sum ? 0 : 1
    return Expr(:block, e.ty isa SC.TYPE_INTEGER ? unit : Float64(unit))
  end
  length(terms) == 1 && return only(terms)
  local op = e.reducer === :sum ? :+ : e.reducer === :product ? :* : e.reducer
  return Expr(:call, op, terms...)
end

"The term of a reduction's `body` for its iterator `name` at `v`; a nested reduction's iterator of that name is its own."
function _reductionTerm(body::SC.Exp, name::Symbol, v::Int, simCode::SC.SIM_CODE)::Expr
  local valued = first(SC.traverseExpTopDown(body, (x::SC.Exp, acc::Nothing) ->
    _isIteratorReference(x, name) ? (SC.ICONST(v), false, acc) :
    (x isa SC.REDUCTION && any(i::SC.Iterator -> i.name === name, x.iterators)) ? (x, false, acc) : (x, true, acc),
    nothing))
  return expToJuliaExpMTK(valued, simCode)
end

"Whether `x` is the reference of the iterator `name`."
_isIteratorReference(@nospecialize(x::SC.Exp), name::Symbol)::Bool =
  x isa SC.EXP_CREF && x.cref.sym === name && isempty(x.cref.subs)

function expToJuliaExpMTK(e::SC.RANGE, simCode::SC.SIM_CODE)::Expr
  local start = expToJuliaExpMTK(e.start, simCode)
  local stop = expToJuliaExpMTK(e.stop, simCode)
  e.step === nothing && return :($start:$stop)
  return :($start:$(expToJuliaExpMTK(e.step, simCode)):$stop)
end

function expToJuliaExpMTK(e::SC.CALL, simCode::SC.SIM_CODE)::Expr
  e.kind === SC.CALL_BUILTIN && return _builtinCallMTK(e, simCode)
  return _modelicaFunctionCallExpr(e, simCode)
end

expToJuliaExpMTK(e::SC.Exp, ::SC.SIM_CODE)::Expr = OMBackend.unsupported("expression", e)

#= References =#

"""
    _variableExpr(c, simCode)

The variable the reference `c` reads: its symbol in the table; an eliminated alias's
representative (the substitution missed the reference); an element by a variable subscript from
its array's table (`_dynamicSubscriptLookup` of its IR reference); else its name itself.
"""
function _variableExpr(c::SC.SimCref, simCode::SC.SIM_CODE)::Expr
  local name::String = SC.crefName(c)
  local entry = get(simCode.stringToSimVarHT, name, nothing)
  entry === nothing || return quote $(Symbol(last(entry).name)) end
  local (aliasResolved, aliasExpr) = resolveAliasedCref(name, simCode)
  if aliasResolved
    @warn "expToJuliaExpMTK: resolved alias-eliminated cref via fallback" name
    return aliasExpr
  end
  local dynamic::Union{Nothing, Expr} = c.ref === nothing ? nothing : _dynamicSubscriptLookup(c.ref, simCode)
  dynamic === nothing || return dynamic
  return quote $(Symbol(name)) end
end

"""
    _wholeArrayExpr(e, simCode)

A whole array by its name, `x`, when its elements are variables (its last element is); a zero
size one as an empty array of its shape (MSL Fluid's Xi_outflow[Medium.nXi], nXi = 0 for a
single substance); else the array of its elements (MSL Engine1b_analytic's frame_im.R.T passed
to selectBranch in an initial equation).
"""
function _wholeArrayExpr(e::SC.EXP_CREF, simCode::SC.SIM_CODE)::Expr
  local ty = e.ty::SC.TYPE_ARRAY
  any(==(0), ty.dims) && return _emptyArrayExpr(ty)
  any(<(0), ty.dims) && OMBackend.unsupported("array dimension", e)
  local name::String = SC.crefName(e.cref)
  local lastElement::String = SC.crefName(e.cref, ty.dims)
  haskey(simCode.stringToSimVarHT, lastElement) && return quote $(Symbol(name)) end
  local (aliasResolved, aliasExpr) = resolveAliasedCref(lastElement, simCode)
  if aliasResolved
    @warn "expToJuliaExpMTK: resolved alias-eliminated array variable via fallback" lastElement
    return aliasExpr
  end
  length(ty.dims) <= 2 || OMBackend.unsupported("an array of more than two dimensions without variables", name)
  length(ty.dims) == 1 && return Expr(:vect, (_wholeArrayElement(e, name, [i], simCode) for i in 1:ty.dims[1])...)
  return Expr(:vcat, (Expr(:row, (_wholeArrayElement(e, name, [i, j], simCode) for j in 1:ty.dims[2])...) for i in 1:ty.dims[1])...)
end

"The element `idx` of the whole array `e` (named `name`: its identifier and subscripts), its reference the array's element's."
_wholeArrayElement(e::SC.EXP_CREF, name::String, idx::Vector{Int}, simCode::SC.SIM_CODE)::Expr =
  expToJuliaExpMTK(SC.EXP_CREF(SC.SimCref(Symbol(name), idx, e.cref.ref === nothing ? nothing : SC.IR.elementCref(e.cref.ref, idx)),
                               (e.ty::SC.TYPE_ARRAY).elementType), simCode)

function _emptyArrayExpr(ty::SC.TYPE_ARRAY)::Expr
  local elementType = ty.elementType isa SC.TYPE_INTEGER ? :Int : ty.elementType isa SC.TYPE_BOOL ? :Bool : :Float64
  return :(zeros($elementType, $((max(d, 0) for d in ty.dims)...)))
end

"""
    _arrayElementExpr(c, simCode)

The element `c` (its literal subscripts `c.subs`) of an array variable kept as an array (`c.sym`): the element of its
binding (an array literal), else its scalar variable (`crefName(c)`: `R_T[1][2]`; a record's field array has both, the
parent's binding is empty where equations give the values), else `base[subs...]`. `nothing` for an array that is no
array variable.
"""
function _arrayElementExpr(c::SC.SimCref, simCode::SC.SIM_CODE)::Union{Nothing, Expr}
  local ht::SC.HT = simCode.stringToSimVarHT
  local base::String = String(c.sym)
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, base, nothing)
  (entry !== nothing && (SC.isArrayParameter(last(entry)) || SC.isArrayAlgebraic(last(entry)))) || return nothing
  local binding::Union{Nothing, SC.Exp} = SC.bindingOf(last(entry).varKind)
  if binding isa SC.ARRAY_EXP
    local element::SC.Exp = binding
    for i in c.subs
      element isa SC.ARRAY_EXP || OMBackend.unsupported("a binding row that is not an array literal", element)
      element = element.elements[i]
    end
    return expToJuliaExpMTK(element, simCode)
  end
  local scalar::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, SC.crefName(c), nothing)
  scalar === nothing || return quote $(Symbol(last(scalar).name)) end
  return quote
    $(LineNumberNode(@__LINE__, "Array subscript: $base"))
    $(Symbol(base))[$(c.subs...)]
  end
end

"A subscript: a literal as its value, `:` as `:`, another lowered."
function _subscriptExpr(s::SC.Exp, simCode::SC.SIM_CODE)
  s isa SC.ICONST && return s.value
  s isa SC.WHOLE_DIMENSION && return :(:)
  return expToJuliaExpMTK(s, simCode)
end

"""
`exp[subs...]`. With literal subscripts: an element of an array output of a call
(`tupleArrayElementAt`), the scalar variable of an array's element (a record's field array,
`frame_b.R.T[1, 1]`), an output of a function's call (`tupleElementCall`); else the indexing.
With a subscript that is not a literal: an element of an array known at the build
(`_dynamicSubscriptLookup`), of variables (`_variableSelectionExpr`), of a constant table
(`constTableLookup`, symbolic indices: Digital's `Buf3sTable[strength, UX01Conv[enable], ...]`);
else the indexing.
"""
function expToJuliaExpMTK(e::SC.ASUB, simCode::SC.SIM_CODE)::Expr
  local subs = Any[_subscriptExpr(s, simCode) for s in e.subs]
  all(s -> s isa Integer, subs) && return _literalSubscriptExpr(e, Int[s for s in subs], simCode)
  local inner = e.exp
  if inner isa SC.EXP_CREF && inner.cref.ref !== nothing
    local table::Union{Nothing, Expr} = _dynamicSubscriptLookup(inner.cref.ref, e.subs, simCode)
    table === nothing || return table
  end
  if inner isa SC.ARRAY_EXP && length(subs) == 1
    local selection = _variableSelectionExpr(inner.elements, only(subs), simCode)
    selection === nothing || return selection
  end
  local innerCode = expToJuliaExpMTK(inner, simCode)
  local entry = inner isa SC.EXP_CREF ? get(simCode.stringToSimVarHT, SC.crefName(inner.cref), nothing) : nothing
  if inner isa SC.ARRAY_EXP || (entry !== nothing && last(entry).varKind isa SC.DATA_STRUCTURE)
    return quote OMBackend.CodeGeneration.constTableLookup($(innerCode), $(subs...)) end
  end
  return quote $(innerCode)[$(subs...)] end
end

function _literalSubscriptExpr(e::SC.ASUB, subs::Vector{Int}, simCode::SC.SIM_CODE)::Expr
  local inner = e.exp
  local output = _functionOutputOf(inner, simCode)
  if output !== nothing
    local (call, k) = output
    local once::Union{Nothing, Symbol} = _whenBodyCall(call)
    once === nothing || return :(OMBackend.CodeGeneration.tupleArrayElementOf($once()[$k], $(Tuple(subs))))
    return :(OMBackend.CodeGeneration.tupleArrayElementAt($(QuoteNode(call.name)), $k, $(Tuple(subs)),
                                                         $(_modelicaFunctionCallArgs(call.args, simCode)...)))
  end
  if inner isa SC.EXP_CREF && isempty(inner.cref.subs)
    local entry = get(simCode.stringToSimVarHT, SC.crefName(inner.cref, subs), nothing)
    entry === nothing || return quote $(Symbol(last(entry).name)) end
  end
  #= An element of a function's result (an output of several, an element of an array output:
     Xorshift128plus.initialState, Integer[4]): a term of its own for symbolic arguments (a
     parameter binding: MSL PlanarLoops_analytic's normalizeWithAssert(n)[2]: an array whose
     size follows the arguments is one opaque term). With literal arguments the indexing stays:
     the result is numbers, evaluated once for all its elements (_parameterBindingExpr). A matrix's element by its
     two subscripts (Buildings' borehole coordinates `computeCoordinates(nBor, dxy)[i, 1]`). =#
  if length(subs) in (1, 2) && _isModelFunctionCall(inner, simCode) &&
     !(inner.ty isa SC.TYPE_ARRAY && all(_isLiteralExp, inner.args))
    local index = length(subs) == 1 ? only(subs) : Tuple(subs)
    local callOnce::Union{Nothing, Symbol} = _whenBodyCall(inner)
    callOnce === nothing || return :(OMBackend.CodeGeneration.tupleArrayElementOf($callOnce(), $(Tuple(subs))))
    return :(OMBackend.CodeGeneration.tupleElementCall($(QuoteNode(inner.name)), $index,
                                                      $(_modelicaFunctionCallArgs(inner.args, simCode)...)))
  end
  return quote $(expToJuliaExpMTK(inner, simCode))[$(subs...)] end
end

"Whether `e` calls one of the model's functions (SIM_CODE.functions)."
_isModelFunctionCall(e::SC.Exp, simCode::SC.SIM_CODE)::Bool =
  e isa SC.CALL && e.kind !== SC.CALL_BUILTIN && _isSimCodeFunctionName(String(e.name), simCode)

"""
Output `k` of a call of one of the model's functions, as `f(...)[k]` or `TSUB(f(...), k)`:
`(call, k)`, else nothing. Its elements are indexed through tupleArrayElementAt (plain
indexing of tupleElementCall's scalar Num fails).
"""
function _functionOutputOf(e::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Tuple{SC.CALL, Int}}
  if e isa SC.ASUB && _isModelFunctionCall(e.exp, simCode) && length(e.subs) == 1 && only(e.subs) isa SC.ICONST
    return (e.exp, only(e.subs).value)
  elseif e isa SC.TSUB && _isModelFunctionCall(e.exp, simCode)
    return (e.exp, e.index)
  end
  return nothing
end

"""
    _variableSelectionExpr(elements, index, simCode)

`{x1, x2, ...}[i]` of variables by a subscript `i` that is not a literal (SimCode's reference
by a variable subscript of a part before the last: Buildings' DX coils' `sta[i].nomVal`): the
lookup of the table of their values when all are known at the build; else the variable `i`
selects, `ifelse(i == 1, x1, ifelse(i == 2, x2, ...))`. Nothing for other elements.
"""
function _variableSelectionExpr(elements::Vector{SC.Exp}, index, simCode::SC.SIM_CODE)::Union{Nothing, Expr}
  isempty(elements) && return nothing
  all(x -> x isa SC.EXP_CREF && !(x.ty isa SC.TYPE_ARRAY), elements) || return nothing
  local names = String[SC.crefName(x.cref) for x in elements]
  local table = _knownValues(names, simCode)
  table === nothing || return :(OMBackend.CodeGeneration.constTableLookup($(table), $(index)))
  local ht = simCode.stringToSimVarHT
  all(n -> haskey(ht, n), names) || return nothing
  return quote $(_selectionChain(Symbol[Symbol(last(ht[n]).name) for n in names], index)) end
end

"`ifelse(i == 1, x1, ifelse(i == 2, x2, ... xn))`."
function _selectionChain(symbols::Vector{Symbol}, index)
  local chain = symbols[end]
  for k in (length(symbols) - 1):-1:1
    chain = :(ifelse($(index) == $(k), $(symbols[k]), $(chain)))
  end
  return chain
end

"""
    _dynamicSubscriptLookup(ref, simCode)

The reference `ref` with a subscript that reads a variable, `base[idx, 2]` (the array references the backend
flattened: CDL's Integer TimeTable `y[:] = val[idx, :]`, idx a discrete; its elements kept): its first subscripted
part's subscripts (literal Integers and variables, one at least a variable), literal subscripts only in the parts
after it (a record array's field, Buildings' DX coils' `uacp[stage].UAcp`): `_dynamicElementLookup`; nothing
otherwise.
"""
function _dynamicSubscriptLookup(ref::SC.IR.ComponentRef, simCode::SC.SIM_CODE)::Union{Expr, Nothing}
  local k::Union{Nothing, Int} = findfirst(p::SC.IR.CrefPart -> !isempty(p.subscripts), ref.parts)
  k === nothing && return nothing
  for p::SC.IR.CrefPart in ref.parts[k + 1:end]
    SC.IR.literalIndices(p.subscripts) === nothing && return nothing
  end
  local index::Vector{DynamicIndex} = DynamicIndex[]
  for s::SC.IR.Subscript in ref.parts[k].subscripts
    local i::Union{Nothing, Int, Symbol} = _dynamicIndex(s, simCode)
    i === nothing && return nothing
    push!(index, i)
  end
  return _dynamicElementLookup(SC.IR.upToFirstSubscripted(ref), index, ref.parts[k + 1:end], simCode)
end

"""
    _dynamicSubscriptLookup(ref, subs, simCode)

The array reference `ref` subscripted by the expressions `subs` (an `ASUB`'s: literal Integers, variables, other
Integer expressions as their code: Buildings GFunction_1borehole_5meters' `dspline[pre(k) + 1]`, dspline computed by
the initialization), after the literal subscripts of its last part (no other part subscripted):
`_dynamicElementLookup`; nothing otherwise.
"""
function _dynamicSubscriptLookup(ref::SC.IR.ComponentRef, subs::Vector{SC.Exp}, simCode::SC.SIM_CODE)::Union{Expr, Nothing}
  local array::SC.IR.ComponentRef = SC.IR.upToFirstSubscripted(ref)
  length(array.parts) == length(ref.parts) || return nothing
  local own::Union{Nothing, Vector{Int}} = SC.IR.literalIndices(SC.IR.subscripts(ref))
  own === nothing && return nothing
  local index::Vector{DynamicIndex} = DynamicIndex[own...]
  for s::SC.Exp in subs
    if s isa SC.ICONST
      push!(index, s.value)
    elseif s isa SC.EXP_CREF
      local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(simCode.stringToSimVarHT, SC.crefName(s.cref), nothing)
      entry === nothing && return nothing
      push!(index, Symbol(last(entry).name))
    elseif !(s isa Union{SC.RANGE, SC.ARRAY_EXP}) && SC.typeOf(s) isa Union{SC.TYPE_INTEGER, SC.TYPE_REAL}
      #= Real too: the relay of an Integer an algorithm sets is (Buildings' CubicHermite `d[i + 1]` as
         `d[ifEq_tmp0 + 1]`); the lookup rounds it =#
      push!(index, expToJuliaExpMTK(s, simCode))
    else
      #= a range, an array of indices, a whole dimension: not one element =#
      return nothing
    end
  end
  return _dynamicElementLookup(array, index, SC.IR.CrefPart[], simCode)
end

"An index of `_dynamicElementLookup`: a literal, a variable's symbol, the code of an Integer expression."
const DynamicIndex = Union{Int, Symbol, Expr}

"The identifier of the element `index` of the array reference `array` followed by the parts `fields` (`identifierOf`)."
_elementIdentifier(simCode::SC.SIM_CODE, array::SC.IR.ComponentRef, index::Vector{Int}, fields::Vector{SC.IR.CrefPart})::String =
  SC.identifierOf(simCode, SC.IR.ComponentRef(SC.IR.CrefPart[SC.IR.elementCref(array, index).parts; fields]))

"A subscript as `_dynamicElementLookup`'s index: a literal Integer's value, a variable's symbol; nothing for another."
function _dynamicIndex(s::SC.IR.Subscript, simCode::SC.SIM_CODE)::Union{Nothing, Int, Symbol}
  local i::Union{Nothing, Int} = SC.IR.literalIndex(s)
  i === nothing || return i
  (s isa SC.IR.INDEX && s.exp isa SC.IR.CREF) || return nothing
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(simCode.stringToSimVarHT, SC.identifierOf(simCode, s.exp.cref), nothing)
  return entry === nothing ? nothing : Symbol(last(entry).name)
end

"""
    _dynamicElementLookup(array, index, fields, simCode)

The element `index` (literal Integers and variables' symbols, one at least a variable) of the array reference
`array`, followed by the parts `fields`: the lookup of the table of the array's elements, all known at the build (the
extent of each dimension from the element variables), indexed at run time; for elements not known at the build
(`fixed = false` parameters the initialization computes, variables), one subscript a variable, the element the index
selects among their variables; nothing otherwise. The elements by their references' identifiers (`identifierOf`).
"""
function _dynamicElementLookup(array::SC.IR.ComponentRef, index::Vector{DynamicIndex}, fields::Vector{SC.IR.CrefPart},
                               simCode::SC.SIM_CODE)::Union{Expr, Nothing}
  all(i -> i isa Int, index) && return nothing
  local ht::SC.HT = simCode.stringToSimVarHT
  #= the extent of each dimension: the elements along it from 1 =#
  local dims::Vector{Int} = Vector{Int}(undef, length(index))
  #= the element probed: 1 in every dimension but the one measured =#
  local probe::Vector{Int} = ones(Int, length(index))
  for d in eachindex(index)
    while haskey(ht, _elementIdentifier(simCode, array, probe, fields))
      probe[d] += 1
    end
    dims[d] = probe[d] - 1
    dims[d] == 0 && return nothing
    probe[d] = 1
  end
  local names::Array{String} = map(I::CartesianIndex -> _elementIdentifier(simCode, array, collect(Int, Tuple(I)), fields), CartesianIndices(Tuple(dims)))
  local table::Union{Nothing, Array{Float64}} = _knownValues(names, simCode)
  table === nothing || return :(OMBackend.CodeGeneration.constTableLookup($(table), $(index...)))
  local dynamic::Vector{Int} = findall(i -> !(i isa Int), index)
  length(dynamic) == 1 || return nothing
  local d::Int = only(dynamic)
  local symbols::Vector{Symbol} = Vector{Symbol}(undef, dims[d])
  local element::Vector{Int} = Int[i isa Int ? i : 0 for i in index]
  for k in eachindex(symbols)
    element[d] = k
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} =
      get(ht, _elementIdentifier(simCode, array, element, fields), nothing)
    entry === nothing && return nothing
    symbols[k] = Symbol(last(entry).name)
  end
  return quote $(_selectionChain(symbols, index[d])) end
end

"""
The values of the array of parameters `e` (one or two dimensions), all known at the build, or nothing.
"""
function _knownArray(e::SC.EXP_CREF, simCode::SC.SIM_CODE)::Union{Nothing, Array{Float64}}
  e.ty isa SC.TYPE_ARRAY || return nothing
  local dims::Vector{Int} = (e.ty::SC.TYPE_ARRAY).dims
  (1 <= length(dims) <= 2 && all(>(0), dims)) || return nothing
  local names = map(I::CartesianIndex -> SC.crefName(e.cref, collect(Int, Tuple(I))), CartesianIndices(Tuple(dims)))
  return _knownValues(names, simCode)
end

"""
The values of the parameters `names` (an array of them), all known at the build, or nothing.
"""
function _knownValues(names::AbstractArray{String}, simCode::SC.SIM_CODE)::Union{Array{Float64}, Nothing}
  local ht = simCode.stringToSimVarHT
  local table = Array{Float64}(undef, size(names)...)
  for I in eachindex(names)
    local entry = get(ht, names[I], nothing)
    entry === nothing && return nothing
    local kind = last(entry).varKind
    SC.hasBindingExp(last(entry)) || return nothing
    local b = kind.bindExp
    local v = SC.tryEvalNumeric(b, simCode)
    #= `integer(table[...][i, j])`: evaluated as the initial values are =#
    v === nothing && (v = _t0Number(() -> evalConstant(b, simCode)))
    v === nothing && return nothing
    table[I] = v
  end
  return table
end

#= Arrays =#

"""
An expression of literals only (no variable, no call).
"""
function _isConstantExp(e::SC.Exp)::Bool
  e isa SC.ScalarLiteral && return true
  e isa SC.UNARY && return _isConstantExp(e.exp)
  e isa SC.BINARY && return _isConstantExp(e.exp1) && _isConstantExp(e.exp2)
  e isa SC.ARRAY_EXP && return all(_isConstantExp, e.elements)
  return false
end

"""
    handleArrayExp(e, simCode)

An array literal: of constants, the array evaluated at the build (rows stacked along the first
dimension: a three-dimensional literal's rows are matrices, Buildings' Borefields
TemporalSuperposition); with variables, a vector, a matrix by `hvcat` of its rows' elements, more dimensions its rows
stacked along the first (by `hvcat` a three-dimensional argument was packed into a matrix: Borefields' `transpose`).
"""
function handleArrayExp(e::SC.ARRAY_EXP, simCode::SC.SIM_CODE)::Expr
  local dims = e.ty isa SC.TYPE_ARRAY ? e.ty.dims : Int[length(e.elements)]
  local steps = first(dims)
  steps >= 0 || OMBackend.unsupported("an array literal of a size not known", e)
  local constant::Bool = all(_isConstantExp, e.elements)
  #= A matrix of rows with variables or calls: `hvcat` of the rows' elements, each lowered once (lowering the rows
     as well doubled the work at each level of a nested literal). =#
  local hvcatCols::Int = _hvcatColumns(e.elements, dims, steps)
  (!constant && hvcatCols > 0) && return _hvcatExpr(e.elements, steps, hvcatCols, simCode)
  local elemExprs = Expr[expToJuliaExpMTK(e.elements[i], simCode) for i in 1:steps]
  local values = nothing
  if constant
    values = try
      Any[_constantValue(x) for x in elemExprs]
    catch err
      OMBackend._fallback(err, :constantArrayElements; expect = Union{UndefVarError, MethodError})
      nothing
    end
  end
  if values !== nothing
    length(dims) >= 2 || return quote $[values...] end
    #= no rows (`fill(0.0, 0, 2)`: a table argument without rows, in the data of Buildings' weather reader and file
       readers): the empty array of its dimensions; `first` of no rows was a BoundsError, and the model did not
       translate =#
    if isempty(values)
      local element::Type = !(e.ty isa SC.TYPE_ARRAY) ? Float64 : e.ty.elementType isa SC.TYPE_INTEGER ? Int :
                            e.ty.elementType isa SC.TYPE_BOOL ? Bool : Float64
      return quote $(zeros(element, Int[max(d, 0) for d in dims]...)) end
    end
    local arr = ndims(first(values)) >= 2 ? stack(values; dims = 1) : Matrix(transpose(stack(values)))
    return quote $(arr) end
  end
  length(dims) >= 2 || return quote [$(elemExprs...)] end
  hvcatCols > 0 && return _hvcatExpr(e.elements, steps, hvcatCols, simCode)
  return :(OMBackend.CodeGeneration.MTK_CodeGenerationUtil.stackRows([$(elemExprs...)]))
end

"`hvcat` of the elements of the first `steps` row literals in `rows`, `cols` each (`handleArrayExp`)."
function _hvcatExpr(rows::Vector{SC.Exp}, steps::Int, cols::Int, simCode::SC.SIM_CODE)::Expr
  local scalars = Expr[expToJuliaExpMTK(x, simCode) for r in @view(rows[1:steps]) for x in (r::SC.ARRAY_EXP).elements]
  return quote hvcat($(ntuple(_ -> cols, steps)), $(scalars...)) end
end

"""
The value of a lowered constant: a number or array written as a literal (`quote 0.834 end`) as it is, else evaluated.
"""
function _constantValue(@nospecialize(x::Any))::Any
  local value = _singleBlockPayload(x)
  return value isa Union{Number, AbstractArray} ? value : _evalInCodeGeneration(x)
end

"The columns of a matrix literal built by `hvcat` (`handleArrayExp`): its rows' length; 0 if it is not a matrix of row literals."
function _hvcatColumns(elements::Vector{SC.Exp}, dims::Vector{Int}, steps::Int)::Int
  (length(dims) == 2 && steps > 0) || return 0
  all(i -> elements[i] isa SC.ARRAY_EXP, 1:steps) || return 0
  return length((elements[1]::SC.ARRAY_EXP).elements)
end

"""
    stackRows(rows)

The rows of an array literal (`handleArrayExp`) stacked along the first dimension; vectors as the rows of a matrix. A
call, not a `let` in the generated code: a scope per literal made the lowering of a large model function slow.
"""
stackRows(rows::AbstractVector) = ndims(first(rows)) >= 2 ? stack(rows; dims = 1) : Matrix(transpose(stack(rows)))

#= Calls =#

"""
    _builtinCallMTK(e, simCode)

A call of a built-in: `der` and `pre` of an expression, `noEvent` of a Real if-expression as
`ifelse` (only the branch the condition chooses: the arithmetic if-expression turned a NaN of
the other branch into the result, MSL ContinuousMean's `noEvent(if time >= t_0 + t_eps then
(u - mu)/(time - t_0) else 0)`), `delay` from the model's history (delays.jl), `initial()` 0
in the equations (the initialization has its own), `homotopy` as the blend in λ where the
continuation acts (`HOMOTOPY_BLEND`), `Integer` of an enumeration the identity (it is its
index already), `sample` in a when body whether the instant is a tick (`if sampleTrigger` at
`when {occ, sampleTrigger}`), `edge(v)` and `change(v)` there against pre(v) (CDL TrueFalseHold's
`entryTimeTrue = if edge(y) then time else pre(entryTimeTrue)`: the stub outside a body, false, kept
it at the start); another by its implementation (MODELICA_BUILTIN_FUNCTIONS) or its name.
"""
function _builtinCallMTK(e::SC.CALL, simCode::SC.SIM_CODE)::Expr
  local lower = (@nospecialize(x::SC.Exp)) -> expToJuliaExpMTK(x, simCode)
  local name = e.name
  if name === :der
    return _derivativeExpr(first(e.args), simCode)
  elseif name === :pre
    return _preExpr(first(e.args), simCode)
  elseif name === :noEvent && length(e.args) == 1 && _isRealIfExp(only(e.args))
    local ie = only(e.args)::SC.IFEXP
    return :(ifelse(OMBackend.CodeGeneration.MTK_CodeGenerationUtil._noEventCondition($(lower(ie.cond))), $(lower(ie.thenExp)), $(lower(ie.elseExp))))
  elseif name === :delay
    return _delayExpr(e.args, simCode)
  elseif name === :initial
    return quote 0 end
  elseif name === :homotopy
    local actual = lower(e.args[1])
    HOMOTOPY_BLEND[] || return actual
    return :(OMBackend.CodeGeneration.AlgorithmicCodeGeneration.modelica_homotopy($(actual), $(lower(e.args[2])), $(HOMOTOPY_LAMBDA)))
  elseif name === :Integer
    return lower(e.args[1])
  elseif name === :sample && PRE_FROM_SNAPSHOT[]
    return :(OMBackend.CodeGeneration._isSampleInstant(integrator.t, $(lower(e.args[1])), $(lower(e.args[2]))))
  elseif name in (:edge, :change) && PRE_FROM_SNAPSHOT[] && length(e.args) == 1
    local now = lower(e.args[1])
    local before::Expr = _preExpr(e.args[1], simCode)
    return name === :edge ? :(OMBackend.CodeGeneration.boolValue($now) && !OMBackend.CodeGeneration.boolValue($before)) :
      _changedExpr(e.args[1], now, before)
  elseif name === :String
    #= a String parameter's binding (createStringParameterAssignments): the argument types
       from the expressions, not from the values =#
    return AlgorithmicCodeGeneration.modelicaStringCall(e.args, lower)
  end
  local args = map(lower, e.args)
  local builtin = get(AlgorithmicCodeGeneration.MODELICA_BUILTIN_FUNCTIONS, String(name), nothing)
  builtin === nothing && return quote $(name)($(args...)) end
  local callee = Expr(:., Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)), QuoteNode(:AlgorithmicCodeGeneration)), QuoteNode(builtin))
  return quote $(callee)($(args...)) end
end

_isRealIfExp(e::SC.Exp)::Bool =
  e isa SC.IFEXP && !(e.cond isa SC.BCONST) && !_ifexpBranchIsNonReal(e.thenExp) && !_ifexpBranchIsNonReal(e.elseExp)

"""
    _derivativeExpr(arg, simCode)

`der` of an expression the passes left (an initial equation `der(w) = 0` whose `w` was replaced
by its definition, differentiated later): of an array its elements' (MultiBody's `der({c1,
c2})`), of a literal 0 (a parameter replaced by its value), of `-x` `-der(x)`, of a variable
`D(x)`, else `D(e)`.
"""
function _derivativeExpr(arg::SC.Exp, simCode::SC.SIM_CODE)::Expr
  arg isa SC.ARRAY_EXP && return Expr(:vect, (_derivativeExpr(x, simCode) for x in arg.elements)...)
  arg isa SC.RCONST && return quote 0.0 end
  arg isa SC.ICONST && return quote 0 end
  arg isa SC.BCONST && return quote false end
  (arg isa SC.UNARY && arg.op === SC.OP_UMINUS) && return :(-($(_derivativeExpr(arg.exp, simCode))))
  arg isa SC.EXP_CREF && return expToJuliaExpMTK(SC.DER(arg.cref), simCode)
  return quote D($(expToJuliaExpMTK(arg, simCode))) end
end

"""
Output `k` of `spatialDistribution(in0, in1, x, positiveVelocity, initialPoints, initialValues)`, from the model's
distribution of the call (spatialDistributions.jl).
"""
function _spatialDistributionExpr(call::SC.CALL, k::Int, simCode::SC.SIM_CODE)::Expr
  local lower = (@nospecialize(x::SC.Exp)) -> expToJuliaExpMTK(x, simCode)
  local a::Vector{SC.Exp} = call.args
  local points = _vectorElements(a[5])
  local values = _vectorElements(a[6])
  (length(a) == 6 && points !== nothing && values !== nothing && length(points) == length(values) >= 1) ||
    OMBackend.unsupported("spatialDistribution of initial points of unknown size", call)
  local args = Any[lower(a[1]), lower(a[2]), lower(a[3]), :(ifelse($(lower(a[4])), 1.0, 0.0)),
                   map(lower, points)..., map(lower, values)...]
  local key = string(call)
  local i::Int = get!(SPATIAL_INDEX, key) do
    push!(SPATIAL_CALLS, (key, args))
    length(SPATIAL_CALLS)
  end
  return :(OMBackend.CodeGeneration.spatialLookup($(QuoteNode(DELAY_MODEL[])), $i, $k, t, $(args...)))
end

"The elements of a vector: an array literal's, of a vector of known size its subscripts; `nothing` otherwise."
function _vectorElements(e::SC.Exp)::Union{Nothing, Vector{SC.Exp}}
  e isa SC.ARRAY_EXP && return e.elements
  if e isa SC.EXP_CREF && e.ty isa SC.TYPE_ARRAY && length(e.ty.dims) == 1 && e.ty.dims[1] >= 0
    return SC.Exp[SC.ASUB(e, SC.Exp[SC.ICONST(i)]) for i in 1:e.ty.dims[1]]
  end
  return nothing
end

"""
    _preExpr(arg, simCode)

`pre` of an expression the passes left (a variable replaced by its definition): of an array its
elements', of a literal the literal, else the expression of the references' pre values.
"""
function _preExpr(arg::SC.Exp, simCode::SC.SIM_CODE)::Expr
  arg isa SC.ARRAY_EXP && return Expr(:vect, (_preExpr(x, simCode) for x in arg.elements)...)
  arg isa SC.NumberLiteral && return quote $(arg.value) end
  local pre = SC.mapExp(x -> (x isa SC.EXP_CREF && x.cref.sym !== :time) ? SC.PRE(x.cref, x.ty) : x, arg)
  return expToJuliaExpMTK(pre, simCode)
end

"`delay(x, T[, Tmax])`: x's value T ago, from the model's history of x (delays.jl)."
function _delayExpr(args::Vector{SC.Exp}, simCode::SC.SIM_CODE)::Expr
  local x = expToJuliaExpMTK(args[1], simCode)
  local T = expToJuliaExpMTK(args[2], simCode)
  local k = _delayIndex!(string(args[1]) * "|" * string(args[2]), x, T)
  return :(OMBackend.CodeGeneration.delayLookup($(QuoteNode(DELAY_MODEL[])), $k, t, $T, $x))
end

"""
    _modelicaFunctionCallExpr(e, simCode)

A call of a function: OMFrontend's delay functions (`OpenModelica.Internal.delay2/3`, as
OpenModelica: functions whose body was the identity) from the model's history; a Boolean
reduction with a symbolic form (lowerKnownSymbolicFunctionCall); a Julia mirror of a Modelica
function (MODELICA_BUILTIN_FUNCTIONS: Modelica.Math.Vectors.length); Modelica.Utilities by
OMRuntimeExternalC; another by its name, its record arguments by their fields.
"""
function _modelicaFunctionCallExpr(e::SC.CALL, simCode::SC.SIM_CODE)::Expr
  local name = String(e.name)
  name in ("OpenModelica_Internal_delay2", "OpenModelica_Internal_delay3") && return _delayExpr(e.args, simCode)
  local lowered = lowerKnownSymbolicFunctionCall(name, e.args, simCode)
  lowered === nothing || return lowered
  local args = _modelicaFunctionCallArgs(e.args, simCode)
  local builtinSym = get(AlgorithmicCodeGeneration.MODELICA_BUILTIN_FUNCTIONS, name, nothing)
  if builtinSym !== nothing
    local builtinCallee = Expr(:., Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)),
                                        QuoteNode(:AlgorithmicCodeGeneration)), QuoteNode(builtinSym))
    return Expr(:call, builtinCallee, args...)
  end
  local runtimeName = get(AlgorithmicCodeGeneration.MODELICA_UTILITIES_TO_RUNTIME_C, name, nothing)
  local callee = runtimeName === nothing ? e.name :
    :(OMBackend.CodeGeneration.AlgorithmicCodeGeneration.RuntimeCCall($(Expr(:., :OMRuntimeExternalC, QuoteNode(runtimeName)))))
  return Expr(:call, callee, args...)
end

"""
    _modelicaFunctionCallArgs(args, simCode)

The arguments of a call of a function: a record by its fields (`flattenRecordCallArg`), an
element of an array of records by its fields' elements, a Complex-returning call by its
outputs (`_expandComplexReturnArg`), another lowered.
"""
function _modelicaFunctionCallArgs(args::Vector{SC.Exp}, simCode::SC.SIM_CODE)::Vector{Any}
  local out = Any[]
  sizehint!(out, length(args))
  for arg in args
    local fields = flattenRecordCallArg(arg, simCode)
    isempty(fields) || (append!(out, fields); continue)
    local elementFields = _recordArrayElementCallArgs(arg, simCode)
    isempty(elementFields) || (append!(out, elementFields); continue)
    local extracts = _expandComplexReturnArg(arg, simCode)
    extracts === nothing || (append!(out, extracts); continue)
    push!(out, expToJuliaExpMTK(arg, simCode))
  end
  return out
end

"""
An element of a named array of records by subscripts that are not literals (`data[i]` in a
reduction: the ideal gases' `h_T(data[i], T, ...)`, MSL Media mixtures): that element of
each field array, `data_MM[i]` (the module-level arrays of _recordArrayFieldArrays). Empty
otherwise.
"""
function _recordArrayElementCallArgs(@nospecialize(arg::SC.Exp), simCode::SC.SIM_CODE)::Vector{Any}
  (arg isa SC.ASUB && arg.exp isa SC.EXP_CREF) || return Any[]
  local elemTy = arg.exp.ty
  local nDims = 0
  while elemTy isa SC.TYPE_ARRAY
    nDims += length(elemTy.dims)
    elemTy = elemTy.elementType
  end
  (elemTy isa SC.TYPE_COMPLEX && elemTy.isRecord) || return Any[]
  (nDims == 0 || length(arg.subs) == nDims) || return Any[]
  local array::Union{Nothing, SC.IR.ComponentRef} = arg.exp.cref.ref
  (array === nothing || !isempty(arg.exp.cref.subs) || SC.IR.upToFirstSubscripted(array) !== array) && return Any[]
  any(s -> s isa Union{SC.RANGE, SC.ARRAY_EXP, SC.WHOLE_DIMENSION}, arg.subs) && return Any[]
  local idx = Any[expToJuliaExpMTK(s, simCode) for s in arg.subs]
  return Any[Expr(:ref, Symbol(SC.identifierOf(simCode, SC.fieldCref(array, f))), idx...) for f in elemTy.fieldNames]
end

"""
A Complex-returning argument (a call of a record output, a record constructor) as its
fields' values for an enclosing call: `tupleElementCall(:f, k, args...)` for k = 1..nFields
of a call, the field expressions of a record literal; nothing for another argument (or a
record of fewer than two fields).
"""
function _expandComplexReturnArg(arg::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Vector{Any}}
  if arg isa SC.CALL && arg.ty isa SC.TYPE_COMPLEX
    local nFields = length(arg.ty.fieldNames)
    nFields >= 2 || return nothing
    local innerArgs = Any[]
    for inner in arg.args
      local flat = flattenRecordCallArg(inner, simCode)
      isempty(flat) || (append!(innerArgs, flat); continue)
      local nested = _expandComplexReturnArg(inner, simCode)
      nested === nothing || (append!(innerArgs, nested); continue)
      push!(innerArgs, expToJuliaExpMTK(inner, simCode))
    end
    return Any[:(OMBackend.CodeGeneration.tupleElementCall($(QuoteNode(arg.name)), $k, $(innerArgs...))) for k in 1:nFields]
  elseif arg isa SC.RECORD && arg.ty isa SC.TYPE_COMPLEX
    length(arg.exps) >= 2 || return nothing
    return Any[expToJuliaExpMTK(x, simCode) for x in arg.exps]
  end
  return nothing
end

# TODO: unify cref resolution into one function consulting both the SimCode (state /
# numeric-param lookup tables) and the module-level bindings (String parameters, data
# structures), so callers need not special-case the latter.

"""
In a callback's condition or affect: a state from `x`, a parameter from the integrator's
parameters. A `p` in scope was the callback set's, the event parameters as symbols (the
condition a Num: Buildings' weather data readers, `canRepeatWeatherFile - (modTimAux >
tNext)`), where the condition did not bind its own.
"""
function getIdxForLookupMTK(crefAsStr::String, simCode::SC.SIM_CODE)
  crefAsStr == "time" && return :t
  local simVar = last(simCode.stringToSimVarHT[crefAsStr])
  if !SC.isScalarParameter(simVar)
    return Expr(:call, getindex, :x, Expr(:call, :getindex, :lookuptableStates, QuoteNode(Symbol(crefAsStr))))
  end
  return Expr(:call, getindex, :(integrator.p), Expr(:call, :getindex, :lookuptableParams, QuoteNode(Symbol(crefAsStr))))
end

#= Values at the build =#

"""
    _evalInCodeGeneration(ex)

The lowered expression `ex` evaluated in CodeGeneration, where the model's function wrappers
are bound (createModelicaFunctionWrapper). Evaluated in this module, a call of one of the
model's functions was an UndefVarError: MSL Fluid HeatExchangerSimulation's `dp_nominal`
from `sum(WallFriction.pressureLoss_m_flow(...))` kept its start value.
"""
_evalInCodeGeneration(@nospecialize(ex::Any))::Any = Core.eval(parentmodule(@__MODULE__), ex)

"""
    evalExpression(e, simCode; keepTunable = false)

`e` evaluated at the build: its parameters replaced by their bindings, recursively (a
parameter alias `actualGlobalSeed = globalSeed_seed` left the bare name otherwise), lowered
and evaluated; the lowered expression where it reads a variable or a parameter without a
binding. With `keepTunable`, tunable parameters stay references (_substituteBoundParameters).
"""
function evalExpression(e::SC.Exp, simCode::SC.SIM_CODE; keepTunable::Bool = false)::Expr
  local shouldEval = Ref(true)
  local substituted = _substituteBoundParameters(e, simCode; shouldEval, keepTunable)
  local jl = expToJuliaExpMTK(substituted, simCode)
  shouldEval[] || return quote $(jl) end
  local value = try
    _evalInCodeGeneration(jl)
  catch err
    #= left unevaluated: it reads a name that is not a constant here =#
    OMBackend._fallback(err, :evalExpression; expect = Union{UndefVarError, MethodError})
    jl
  end
  return quote $(value) end
end

"""
Whether `e` reads a tunable parameter (withTunableParameters), directly or through the
bindings of the parameters it reads.
"""
function _readsTunableParameter(e::SC.Exp, simCode::SC.SIM_CODE)::Bool
  isempty(OMBackend.TUNABLE_PARAMETERS[]) && return false
  local resolved = _substituteBoundParameters(e, simCode; keepTunable = true)
  return any(OMBackend.isTunableParameter, SC.identifierNames!(OrderedSet{String}(), resolved))
end

"""
    _evalNumeric(e, valMap)

A scalar expression evaluated numerically at t0 from `valMap` (the parameters' values and the
variables' values so far): the arithmetic, relations, Boolean operators, `integer`, `floor`,
`ceil`, `abs`, `sqrt`, `min`, `max`, `smooth`, `noEvent`; nothing for anything else.
"""
function _evalNumeric(e::SC.Exp, valMap::Dict{Symbol, Float64})::Union{Float64, Nothing}
  e isa Union{SC.RCONST, SC.ICONST} && return Float64(e.value)
  e isa SC.BCONST && return e.value ? 1.0 : 0.0
  (e isa SC.EXP_CREF && isempty(e.cref.subs)) && return e.cref.sym === :time ? 0.0 : get(valMap, e.cref.sym, nothing)
  if e isa Union{SC.EXP_CREF, SC.ASUB}
    local name = SC.scalarReferenceName(e)
    name === nothing && return nothing
    return name == "time" ? 0.0 : get(valMap, Symbol(name), nothing)
  end
  e isa SC.CAST && return _evalNumeric(e.exp, valMap)
  if e isa SC.UNARY
    local a = _evalNumeric(e.exp, valMap)
    return a === nothing ? nothing : -a
  elseif e isa SC.LUNARY
    local a = _evalNumeric(e.exp, valMap)
    return a === nothing ? nothing : (a == 0.0 ? 1.0 : 0.0)
  elseif e isa SC.IFEXP
    local c = _evalNumeric(e.cond, valMap)
    return c === nothing ? nothing : _evalNumeric(c != 0.0 ? e.thenExp : e.elseExp, valMap)
  elseif e isa Union{SC.BINARY, SC.RELATION, SC.LBINARY}
    local a = _evalNumeric(e.exp1, valMap); a === nothing && return nothing
    local b = _evalNumeric(e.exp2, valMap); b === nothing && return nothing
    if e isa SC.RELATION
      local holds = SC.compareValues(a, e.op, b)
      return holds === nothing ? nothing : holds ? 1.0 : 0.0
    end
    e isa SC.LBINARY && return (e.op === SC.OP_AND ? (a != 0.0 && b != 0.0) : (a != 0.0 || b != 0.0)) ? 1.0 : 0.0
    e.op === SC.OP_ADD && return a + b
    e.op === SC.OP_SUB && return a - b
    e.op === SC.OP_MUL && return a * b
    e.op === SC.OP_DIV && return b == 0.0 ? nothing : a / b
    e.op === SC.OP_POW && return (a < 0.0 && !isinteger(b)) ? nothing : a ^ b
    return nothing
  elseif e isa SC.CALL && e.kind === SC.CALL_BUILTIN && !isempty(e.args)
    e.name === :smooth && return length(e.args) == 2 ? _evalNumeric(e.args[2], valMap) : nothing
    local a = _evalNumeric(e.args[1], valMap); a === nothing && return nothing
    if e.name in (:min, :max) && length(e.args) == 2
      local b = _evalNumeric(e.args[2], valMap); b === nothing && return nothing
      return e.name === :min ? min(a, b) : max(a, b)
    end
    e.name === :integer && return isfinite(a) ? floor(a) : nothing
    e.name === :floor && return floor(a)
    e.name === :ceil && return ceil(a)
    e.name === :abs && return abs(a)
    e.name === :sqrt && return a < 0.0 ? nothing : sqrt(a)
    e.name in (:noEvent, :float, :Real, :Integer) && return a
  end
  return nothing
end

"""
A statement with the loop iterator `name` replaced by `value` (an inner loop of the same
iterator keeps its own).
"""
function _withIteratorValue(s::SC.Statement, name::Symbol, value::Int)::SC.Statement
  local sub = e::SC.Exp -> SC.mapExp(x -> (x isa SC.EXP_CREF && x.cref.sym === name && isempty(x.cref.subs)) ? SC.ICONST(value) : x, e)
  local body = b::Vector{SC.Statement} -> SC.Statement[_withIteratorValue(x, name, value) for x in b]
  if s isa SC.FOR
    s.iterator.name === name && return s
    return SC.FOR(SC.Iterator(s.iterator.name, sub(s.iterator.range)), body(s.body), s.source)
  elseif s isa SC.IF
    return SC.IF(SC.Branch[SC.Branch(sub(b.condition), body(b.body)) for b in s.branches], body(s.elseBody), s.source)
  elseif s isa SC.ASSIGN
    return SC.ASSIGN(sub(s.left), sub(s.right), s.source)
  end
  return s
end

"""
    _execInitAlgStmts!(valMap, statements, written)

The statements of an initial algorithm interpreted at t0 into `valMap`: assignments of a
variable, if/elseif/else, for-loops over constant integer ranges; another statement, an
expression `_evalNumeric` does not evaluate, is skipped (its names keep their values).
`written` (when given) collects the names an assignment wrote.
"""
function _execInitAlgStmts!(valMap::Dict{Symbol, Float64}, statements::Vector{SC.Statement},
                            written::Union{Nothing, Set{Symbol}})::Nothing
  foreach(s -> _execInitAlgStmt!(valMap, s, written), statements)
  return nothing
end

function _execInitAlgStmt!(valMap::Dict{Symbol, Float64}, s::SC.ASSIGN, written::Union{Nothing, Set{Symbol}})::Nothing
  local name = SC.scalarReferenceName(s.left)
  name === nothing && return nothing
  local v = _evalNumeric(s.right, valMap)
  v === nothing && return nothing
  valMap[Symbol(name)] = v
  written === nothing || push!(written, Symbol(name))
  return nothing
end

function _execInitAlgStmt!(valMap::Dict{Symbol, Float64}, s::SC.IF, written::Union{Nothing, Set{Symbol}})::Nothing
  for b in s.branches
    local c = _evalNumeric(b.condition, valMap)
    c === nothing && return nothing
    c != 0.0 && return _execInitAlgStmts!(valMap, b.body, written)
  end
  return _execInitAlgStmts!(valMap, s.elseBody, written)
end

function _execInitAlgStmt!(valMap::Dict{Symbol, Float64}, s::SC.FOR, written::Union{Nothing, Set{Symbol}})::Nothing
  local range = s.iterator.range
  range isa SC.RANGE || return nothing
  local startV = _evalNumeric(range.start, valMap)
  local stopV = _evalNumeric(range.stop, valMap)
  local stepV = range.step === nothing ? 1.0 : something(_evalNumeric(range.step, valMap), NaN)
  #= Int() of a bound beyond Int64 throws an InexactError =#
  (startV !== nothing && stopV !== nothing && isfinite(stepV) && stepV != 0.0 &&
   isinteger(startV) && isinteger(stopV) && isinteger(stepV) &&
   max(abs(startV), abs(stopV), abs(stepV)) < 2.0^62) || return nothing
  for iv in Int(startV):Int(stepV):Int(stopV), b in s.body
    _execInitAlgStmt!(valMap, _withIteratorValue(b, s.iterator.name, iv), written)
  end
  return nothing
end

_execInitAlgStmt!(::Dict{Symbol, Float64}, ::SC.Statement, ::Union{Nothing, Set{Symbol}})::Nothing = nothing

"""
    _seedInitialAlgValues!(valMap, simCode, written = nothing)

`valMap` with the values the initial algorithm sections (`section`: an `initial algorithm`, an
algorithm's `when initial()`) assign at t0 (trapezoid `count`, `T_start`), in statement order.
Without them a discrete set imperatively in an `initial algorithm` (no `start` attribute) was
0.0 where the initial branches of if-equations are chosen: the wrong branch. Not the `initial()`
arms of when-equations and discrete clusters: the DAE initialization starts their discretes at
their start values and the clusters settle them after it, so the branches must read those (as
the old pipeline did: only its sections had statements); seeded, MSL 4.1.0 IMC_YD's main
switches started open in the branches and closed in the initialization, which then failed and
moved the logical delays' tSwitch.
"""
function _seedInitialAlgValues!(valMap::Dict{Symbol, Float64}, simCode::SC.SIM_CODE,
                                written::Union{Nothing, Set{Symbol}} = nothing)::Dict{Symbol, Float64}
  for ia in simCode.initialAlgorithms
    ia.section && _execInitAlgStmts!(valMap, ia.statements, written)
  end
  return valMap
end

#= The t0 value map =#

#= One-entry memo: the map is requested once per if-equation branch but only depends on the
   simCode object, and the forward-evaluation sweep is not free. Fields: (the simCode, valMap,
   explicit, trusted-derived pairs). The simCode is kept and compared by identity: an
   `objectid` comes from its fields' addresses, which the GC gives a later model's. =#
const _T0_MAP_CACHE = Ref{Union{Nothing, Tuple{SC.SIM_CODE, Dict{Symbol, Float64}, Set{Symbol}, Vector{Pair{Symbol, Float64}}}}}(nothing)

"Whether the t0 map memo is that of `simCode`."
_t0MapCachedFor(simCode::SC.SIM_CODE)::Bool = (local c = _T0_MAP_CACHE[]; c !== nothing && c[1] === simCode)

"""
The number `f()` (evalConstant, evalSimCodeParameter) gives, or nothing when it is not a
constant. A BINARY/LBINARY comes back as evalExpression's `:block` around its value (around
the Expr itself when it reads a variable).
"""
function _t0Number(f::F)::Union{Float64, Nothing} where {F}
  local raw = try
    f()
  catch err
    OMBackend._fallback(err, :t0Number; only = OMBackend.UnsupportedLowering)
    return nothing
  end
  local value = _singleBlockPayload(raw)
  return value isa Real ? Float64(value) : nothing
end

"""
The forms evalConstant evaluates: a literal, or a BINARY/LBINARY through evalExpression.
The t0 map asks only for those (anything else is not a constant, which is the rule, not a
failure).
"""
_isEvaluableConstant(e::Union{Nothing, SC.Exp})::Bool =
  e isa Union{SC.BCONST, SC.ICONST, SC.RCONST, SC.SCONST, SC.BINARY, SC.LBINARY}

"""
`sv`'s start value as a number, or nothing.
"""
function _startNumber(sv::SC.SIMVAR, simCode::SC.SIM_CODE)::Union{Float64, Nothing}
  local start = sv.attributes.start
  return _isEvaluableConstant(start) ? _t0Number(() -> evalConstant(start, simCode)) : nothing
end

_isFixedStart(sv::SC.SIMVAR)::Bool = sv.attributes.fixed == SC.BCONST(true)

"""
    _buildT0ValueMapAndExplicit(simCode)

The values at t0 by symbol: the parameters' (binding, else start), the states' and algebraic
variables' starts (0.0 without one), the initial algorithms' results, extended through the
explicit residuals (`_forwardEvalT0!`); and the symbols whose value has an actual source
(`explicit`, not the 0.0 default). The consequences of the values safe for hard decisions
(parameters, fixed starts, the initial algorithms' results) override guess-grade starts first,
so a branch never reads a value the fixed initial configuration contradicts.
"""
function _buildT0ValueMapAndExplicit(simCode::SC.SIM_CODE)::Tuple{Dict{Symbol, Float64}, Set{Symbol}}
  if _t0MapCachedFor(simCode)
    local cached = _T0_MAP_CACHE[]
    return (copy(cached[2]), copy(cached[3]))
  end
  local valMap = Dict{Symbol, Float64}()
  local explicit = Set{Symbol}()
  local trusted = Set{Symbol}()
  for (key, (_, sv)) in simCode.stringToSimVarHT
    local sym = Symbol(key)
    if SC.isScalarParameter(sv)
      local bind = sv.varKind.bindExp
      local pval = _isEvaluableConstant(bind) ? _t0Number(() -> evalConstant(bind, simCode)) : nothing
      pval === nothing && (pval = _startNumber(sv, simCode))
      if pval !== nothing
        valMap[sym] = pval
        push!(explicit, sym)
        push!(trusted, sym)
      end
    elseif SC.isStateOrAlgebraic(sv)
      local sval = _startNumber(sv, simCode)
      if sval !== nothing
        push!(explicit, sym)
        _isFixedStart(sv) && push!(trusted, sym)
      end
      valMap[sym] = something(sval, 0.0)
    end
  end
  #= the names the initial algorithms assign (an assignment equal to the start value is an
     initial algorithm's result too) =#
  local written = Set{Symbol}()
  _seedInitialAlgValues!(valMap, simCode, written)
  union!(explicit, written)
  union!(trusted, written)
  local trustedBase = copy(trusted)
  local trustedMap = Dict{Symbol, Float64}(k => valMap[k] for k in trusted if haskey(valMap, k))
  _forwardEvalT0!(trustedMap, trusted, simCode)
  local trustedDerived = Pair{Symbol, Float64}[k => trustedMap[k] for k in trusted
                                               if !(k in trustedBase) && haskey(trustedMap, k)]
  for (k, v) in trustedMap
    valMap[k] = v
    push!(explicit, k)
  end
  _forwardEvalT0!(valMap, explicit, simCode)
  _T0_MAP_CACHE[] = (simCode, copy(valMap), copy(explicit), trustedDerived)
  return (valMap, explicit)
end

"""
The values derived from the trusted ones (deterministic consequences of parameters and
fixed starts), for overriding guess-grade initial values at the build.
"""
function buildT0TrustedDerivedPairs(simCode::SC.SIM_CODE)::Vector{Pair{Symbol, Float64}}
  _t0MapCachedFor(simCode) || _buildT0ValueMapAndExplicit(simCode)
  return copy(_T0_MAP_CACHE[][4])
end

_buildT0ValueMap(simCode::SC.SIM_CODE)::Dict{Symbol, Float64} = first(_buildT0ValueMapAndExplicit(simCode))

"The t0 map of `simCode` as cached (`_T0_MAP_CACHE`), shared: read only, not to be changed."
function _t0ValueMapShared(simCode::SC.SIM_CODE)::Dict{Symbol, Float64}
  _t0MapCachedFor(simCode) || _buildT0ValueMapAndExplicit(simCode)
  return _T0_MAP_CACHE[][2]
end

"The names of `simCode`'s t0 map with an explicit value as cached (`_T0_MAP_CACHE`), shared: read only."
function _t0ExplicitShared(simCode::SC.SIM_CODE)::Set{Symbol}
  _t0MapCachedFor(simCode) || _buildT0ValueMapAndExplicit(simCode)
  return _T0_MAP_CACHE[][3]
end

"""
True when every variable-position Symbol of the expression is explicit. Call heads and
qualified references are code, not variables.
"""
function _exprSymbolsExplicit(@nospecialize(e), explicit::Union{Set{Symbol}, T0ExplicitOverlay})::Bool
  e isa Symbol && return e in explicit
  e isa Expr || return true
  e.head === :. && return true
  for k in (e.head === :call ? 2 : 1):length(e.args)
    local a = e.args[k]
    a isa LineNumberNode && continue
    _exprSymbolsExplicit(a, explicit) || return false
  end
  return true
end

"""
Whole Float64 literals in index position fault plain numeric evaluation (the lowering
emits `x[3.0]`; `_substituteExprValues` makes every number a Float64): Int literals. Index
positions: a reference's subscripts, the output index of `tupleElementCall` and
`tupleArrayElementAt` (MultiBody Fourbar_analytic: 96 MethodErrors of
`tupleArrayElementAt(:planarRotation, 1.0, ...)` at t0).
"""
_intifyFloatIndices(@nospecialize(x)) = x
function _intifyFloatIndices(x::Expr)::Expr
  local n::Int = length(x.args)
  local args::Vector{Any} = Vector{Any}(undef, n)
  if x.head === :ref && n >= 2
    args[1] = _intifyFloatIndices(x.args[1])
    for k in 2:n
      args[k] = _intIndex(x.args[k])
    end
  elseif x.head === :call && n >= 3 && _takesOutputIndex(x.args[1])
    args[1] = x.args[1]
    args[2] = x.args[2]
    args[3] = _intIndex(x.args[3])
    for k in 4:n
      args[k] = _intifyFloatIndices(x.args[k])
    end
  else
    for k in 1:n
      args[k] = _intifyFloatIndices(x.args[k])
    end
  end
  return _exprOfArgs(x.head, args)
end

_intIndex(@nospecialize(i)) = i isa Float64 && isinteger(i) ? Int(i) : _intifyFloatIndices(i)

"Whether the callee `f` is a function whose second argument is an output index (`OMBackend.CodeGeneration.f`)."
_takesOutputIndex(@nospecialize(f))::Bool =
  f isa Expr && f.head === :. && length(f.args) == 2 && f.args[2] isa QuoteNode &&
  f.args[2].value in (:tupleElementCall, :tupleArrayElementAt)

"""
    evalCausalRHSAtT0(rhsExpr, valMap, explicit = Set{Symbol}())

A causalized right-hand side evaluated at the t0 value map; nothing where it is not
statically evaluable or reads a variable without an explicit value (a seed contaminated by
0.0 defaults can pull the consistent-initial-conditions solve to a wrong root).
"""
function evalCausalRHSAtT0(@nospecialize(rhsExpr), valMap::Union{Dict{Symbol, Float64}, T0Overlay},
                           explicit::Union{Set{Symbol}, T0ExplicitOverlay} = Set{Symbol}())::Union{Float64, Nothing}
  OMBackend.evaluationRejected(parentmodule(@__MODULE__)) && return nothing
  _exprSymbolsExplicit(rhsExpr, explicit) || return nothing
  local numExpr = _intifyFloatIndices(_substituteExprValues(rhsExpr, valMap))
  try
    local result = _evalInCodeGeneration(numExpr)
    local value = result isa Number ? Float64(result) : Base.invokelatest(SymbolicUtils.unwrap, result)
    value isa Number || return nothing
    return isfinite(value) ? Float64(value) : nothing
  catch err
    #= a name not resolved yet, a Modelica function outside its domain =#
    OMBackend._fallback(err, :evalCausalRHSAtT0; expect = Union{UndefVarError, MethodError})
    return nothing
  end
end

_t0ContainsDer(@nospecialize(_x)) = false
_t0ContainsDer(x::Expr)::Bool =
  (x.head === :call && !isempty(x.args) && (x.args[1] === :der || x.args[1] === :D)) || any(_t0ContainsDer, x.args)

"""
The explicit residuals `0 = x - rhs` evaluated forward at t0, extending the value map
through chains the start attributes do not cover (frame positions, guarded line-force
lengths); with the residuals of the if-equations' initial branches, chosen again as the map
grows. Operands must be explicit already, so defaulted values never contaminate a
filled-in entry.
"""
function _forwardEvalT0!(valMap::Dict{Symbol, Float64}, explicit::Set{Symbol}, simCode::SC.SIM_CODE)::Nothing
  OMBackend.evaluationRejected(parentmodule(@__MODULE__)) && return nothing
  local lowered = Dict{SC.Exp, Union{Nothing, Expr}}()
  #= the values by name, for the if-equations' initial branches only: extended with `valMap` =#
  local hasIfEquations::Bool = !isempty(simCode.ifEquations)
  local env = Dict{String, Float64}()
  if hasIfEquations
    for k in explicit
      haskey(valMap, k) && (env[String(k)] = valMap[k])
    end
  end
  #= The right-hand sides without a value though all they read is explicit: an explicit value does not change, so
     they are not evaluated again (an exception each time in most cases). =#
  local failed = Base.IdSet{Expr}()
  for _ in 1:3
    local pairs = Tuple{Symbol, Expr}[]
    for eq in simCode.residualEquations
      local p = _explicitResidual!(lowered, eq.exp, explicit, simCode)
      p === nothing || push!(pairs, p)
    end
    for ifEq in simCode.ifEquations
      local branch = SC.activeInitialBranch(ifEq, env)
      branch === nothing && continue
      for r in branch.residualEquations
        local p = _explicitResidual!(lowered, r.exp, explicit, simCode)
        p === nothing || push!(pairs, p)
      end
    end
    local progressed = false
    for _ in 1:20
      local round = false
      for (target, rhs) in pairs
        (target in explicit || rhs in failed || !_exprSymbolsExplicit(rhs, explicit)) && continue
        local v = evalCausalRHSAtT0(rhs, valMap, explicit)
        if v === nothing
          push!(failed, rhs)
          continue
        end
        valMap[target] = v
        push!(explicit, target)
        hasIfEquations && (env[String(target)] = v)
        round = true
      end
      round || break
      progressed = true
    end
    progressed || break
  end
  return nothing
end

"""
The target and the lowered right-hand side of the explicit residual `x - rhs` (`_forwardEvalT0!`), its lowering kept in
`lowered`; nothing for another residual, an `x` that has a value already, or an `rhs` with a derivative.
"""
function _explicitResidual!(lowered::Dict{SC.Exp, Union{Nothing, Expr}}, @nospecialize(e::SC.Exp), explicit::Set{Symbol},
                            simCode::SC.SIM_CODE)::Union{Nothing, Tuple{Symbol, Expr}}
  (e isa SC.BINARY && e.op === SC.OP_SUB && e.exp1 isa SC.EXP_CREF) || return nothing
  local target::Symbol = _crefSymbol((e.exp1::SC.EXP_CREF).cref)
  target in explicit && return nothing
  local rhsExp::SC.Exp = e.exp2
  local rhs::Union{Nothing, Expr} = get!(() -> _loweredWithoutDer(rhsExp, simCode), lowered, rhsExp)
  return rhs === nothing ? nothing : (target, rhs)
end

"`e` lowered; nothing where that is not supported or the result has a derivative (`_explicitResidual!`)."
function _loweredWithoutDer(@nospecialize(e::SC.Exp), simCode::SC.SIM_CODE)::Union{Nothing, Expr}
  local code::Expr = try
    expToJuliaExpMTK(e, simCode)
  catch err
    OMBackend._fallback(err, :forwardEvalT0Lowering; only = OMBackend.UnsupportedLowering)
    return nothing
  end
  return _t0ContainsDer(code) ? nothing : code
end

"""
    evalInitialCondition(mtkCond, simCode; closedBoundary = false, extraVals = nothing)

Whether a condition is false at t0: its zero-crossing function (`zc ~ 0`) evaluated with the
t0 value map (and `extraVals`, the relays' t0 values: an operand that is an if-equation's
target defaulted to 0 and chose the wrong initial branch) is positive, at zero `closedBoundary`
decides. The caller inverts: `ifCond = !evalInitialCondition(...)`. True where it cannot be
evaluated.
"""
function evalInitialCondition(mtkCond::Expr, simCode::SC.SIM_CODE; closedBoundary::Bool = false,
                              extraVals::Union{Nothing, AbstractDict{Symbol, Float64}} = nothing)::Bool
  #= under another package's precompile, eval would mutate this closed module's bindings =#
  OMBackend.evaluationRejected(parentmodule(@__MODULE__)) && return true
  #= the cached map read, not copied (one copy per condition per round was O(variables) each); `extraVals` over it =#
  local base::Dict{Symbol, Float64} = _t0ValueMapShared(simCode)
  local valMap::Union{Dict{Symbol, Float64}, T0Overlay} = extraVals === nothing ? base : T0Overlay(extraVals, base)
  local numExpr = _substituteExprValues(_extractZeroCrossingLHS(mtkCond), valMap)
  local value = try
    _numberOf(_evalInCodeGeneration(numExpr))
  catch err
    #= a name without a t0 value, a Modelica function outside its domain =#
    OMBackend._fallback(err, :evalInitialCondition; expect = Union{UndefVarError, MethodError}, impact = :result)
    @warn "evalInitialCondition: failed to evaluate, defaulting to true" exception=(err, catch_backtrace())
    return true
  end
  return closedBoundary ? value > 0.0 : value >= 0.0
end

"""
An evaluated condition value as a Float64 (a symbolic constant unwrapped; 0.0 otherwise).
"""
function _numberOf(@nospecialize(result))::Float64
  result isa Number && return Float64(result)
  local unwrapped = Base.invokelatest(SymbolicUtils.unwrap, result)
  unwrapped isa Number && return Float64(unwrapped)
  local valued = Base.invokelatest(Symbolics.value, result)
  return Float64(valued isa Number ? valued : 0.0)
end

"The left side of a zero-crossing equation `lhs ~ 0`; another expression itself."
function _extractZeroCrossingLHS(expr::Expr)
  (expr.head === :call && length(expr.args) == 3 && expr.args[1] === :~) && return expr.args[2]
  return expr
end

#= Tuple equations =#

"""
    _tupleEquationTargets(lhs, rhs)

The targets of a tuple equation `(t1, t2, ...) = f(...)` of a pure call: per variable of the
left side, (its reference, the call's output or output element it equals, that one's type). A
wildcard has none; an array of references takes the output's elements (MSL
Blocks.Continuous.Filter: `({r[1], r[2]}, _, _, _) = roots.lowPass(cr, ...)`). `nothing` for
another left side.
"""
function _tupleEquationTargets(lhs::SC.Exp, rhs::SC.Exp)::Union{Nothing, Vector{Tuple{SC.EXP_CREF, SC.Exp, SC.SType}}}
  (lhs isa SC.TUPLE && rhs isa SC.CALL && rhs.kind !== SC.CALL_IMPURE_FUNCTION && rhs.ty isa SC.TYPE_TUPLE) || return nothing
  local types = rhs.ty.types
  length(types) >= length(lhs.elements) || return nothing
  local out = Tuple{SC.EXP_CREF, SC.Exp, SC.SType}[]
  for (k, t) in enumerate(lhs.elements)
    if t isa SC.WILD
      continue
    elseif t isa SC.EXP_CREF
      push!(out, (t, SC.TSUB(rhs, k, types[k]), types[k]))
    elseif t isa SC.ARRAY_EXP && types[k] isa SC.TYPE_ARRAY && all(e -> e isa SC.EXP_CREF, t.elements)
      for (j, e) in enumerate(t.elements)
        push!(out, (e, SC.ASUB(SC.TSUB(rhs, k, types[k]), SC.Exp[SC.ICONST(j)]), types[k].elementType))
      end
    else
      return nothing
    end
  end
  return out
end

"""
`e` with `time` read as the start time of the build, `SC.BUILD_START_TIME[]`.
"""
function _timeAtBuildStart(e::SC.Exp)::SC.Exp
  local t0::Float64 = SC.BUILD_START_TIME[]
  return SC.mapExp((@nospecialize(x::SC.Exp)) ->
                     (x isa SC.EXP_CREF && x.cref.sym === :time && isempty(x.cref.subs)) ? SC.RCONST(t0) : x, e)
end

"""
`(p1, p2, ...) = f(...)`, every free parameter of the equation alone on the left and none in
the call (Buildings' borehole resistances: `(x, Rgb, Rgg, RCondGro) =
internalResistancesOneUTube(...)`, in HexInternalElement with states, in its validations
without): each p_k bound to the call's k-th output (or output element:
_tupleEquationTargets), its value at the build where the call interprets with the
parameters' values, else the output's expression (its symbolic term did not fold with a
String argument, the instance name). Not an impure f (one call for each output).
"""
function _bindTupleOfFreeParameters!(lhs::SC.Exp, rhs::SC.Exp, freeParams::Vector{String}, simCode::SC.SIM_CODE)::Bool
  (lhs isa SC.TUPLE && rhs isa SC.CALL) || return false
  _bindTupleByEvaluation!(lhs, rhs, freeParams, simCode) && return true
  rhs.kind === SC.CALL_IMPURE_FUNCTION && return false
  local targets = _tupleEquationTargets(lhs, rhs)
  targets === nothing && return false
  local binds = Tuple{String, SC.Exp, SC.SType}[(SC.crefName(t.cref), e, ty) for (t, e, ty) in targets]
  local names = String[first(b) for b in binds]
  (!isempty(names) && allunique(names) && issetequal(names, freeParams)) || return false
  any(c -> c in names, SC.allCrefNames(rhs)) && return false
  local ht = simCode.stringToSimVarHT
  for (name, element, ty) in binds
    local (idx, sv) = ht[name]
    local value = ty isa SC.TYPE_REAL ? SC.valueAtBuildStart(element, simCode) : nothing
    ht[name] = (idx, SC.withKind(sv, SC.PARAMETER(value === nothing ? element : SC.RCONST(value))))
  end
  return true
end

"""
`(p1, {p2[1], p2[2]}, _) = f(...)`, its free parameters alone on the left and none in the call: the call evaluated
once at the build, its arguments' parameters by their bindings, each p bound to its output's (element's) number. An
impure f is called once (Buildings' `(labels, cluSiz) = clusterBoreholes(...)`, a k-means with a random start); a
pure one once for all its outputs (Buildings' `(tGFun, gFun) = gFunction(...)`, 152 parameters: bound each to its
element of the call, the parameters reading them expanded to a call per element, and the build did not end in 9 min).
False where an argument is not known at the build, the call fails or an output is not a number.
"""
function _bindTupleByEvaluation!(lhs::SC.TUPLE, rhs::SC.CALL, freeParams::Vector{String}, simCode::SC.SIM_CODE)::Bool
  rhs.ty isa SC.TYPE_TUPLE && length(rhs.ty.types) >= length(lhs.elements) || return false
  local types::Vector{SC.SType} = rhs.ty.types
  #= (name, output k, its element j; 0 for the output itself, its declared type Integer) =#
  local binds = Tuple{String, Int, Int, Bool}[]
  for (k, t) in enumerate(lhs.elements)
    if t isa SC.WILD
      continue
    elseif t isa SC.EXP_CREF && !(types[k] isa SC.TYPE_ARRAY)
      push!(binds, (SC.crefName(t.cref), k, 0, types[k] isa SC.TYPE_INTEGER))
    elseif t isa SC.ARRAY_EXP && types[k] isa SC.TYPE_ARRAY && length(types[k].dims) == 1 &&
           all(e -> e isa SC.EXP_CREF, t.elements)
      for (j, e) in enumerate(t.elements)
        push!(binds, (SC.crefName((e::SC.EXP_CREF).cref), k, j, types[k].elementType isa SC.TYPE_INTEGER))
      end
    else
      return false
    end
  end
  local names = String[first(b) for b in binds]
  (!isempty(names) && allunique(names) && issetequal(names, freeParams)) || return false
  any(c -> c in names, SC.allCrefNames(rhs)) && return false
  #= a tunable parameter's value at the build would be frozen in the bindings =#
  _readsTunableParameter(rhs, simCode) && return false
  local shouldEval = Ref(true)
  local substituted = _substituteBoundParameters(rhs, simCode; shouldEval)
  shouldEval[] || return false
  local value = try
    _evalInCodeGeneration(expToJuliaExpMTK(substituted, simCode))
  catch err
    OMBackend._fallback(err, :tupleAtBuild; expect = Union{UndefVarError, MethodError, ErrorException})
    return false
  end
  (value isa Tuple && length(value) >= length(lhs.elements)) || return false
  #= an array output as long as its targets (a matrix, a shorter vector: not bound) =#
  for (k, t) in enumerate(lhs.elements)
    t isa SC.ARRAY_EXP && !(value[k] isa AbstractVector && length(value[k]) == length(t.elements)) && return false
  end
  local numbers = Any[j == 0 ? value[k] : value[k][j] for (_, k, j, _) in binds]
  all(x -> x isa Real && !(x isa Bool) && isfinite(x), numbers) || return false
  local ht = simCode.stringToSimVarHT
  for ((name, _, _, asInteger), x) in zip(binds, numbers)
    local (idx, sv) = ht[name]
    #= the declared type, not the number's: a Real output computed as 0 is Real =#
    ht[name] = (idx, SC.withKind(sv, SC.PARAMETER(asInteger ? SC.ICONST(round(Int, x)) : SC.RCONST(Float64(x)))))
  end
  return true
end

"""
The names of the references of `e` (not der() or pre()), in bottom-up order.
"""
function _referenceNames(e::SC.Exp)::Vector{String}
  local out = String[]
  SC.mapExp((@nospecialize(x::SC.Exp)) -> (x isa SC.EXP_CREF && push!(out, SC.crefName(x.cref)); x), e)
  return out
end

"""
The free parameters (scalar, no binding) `e` reads, directly or through the bindings of the parameters it reads, added
to `names`: those `_substituteBoundParameters` leaves, without building the substituted expression. `memo` keeps a
bound parameter's free parameters across calls; one whose bindings met a cycle only for this call (`partial`).
Whether no cycle was met.
"""
function _freeParametersRead!(names::OrderedSet{String}, @nospecialize(e::SC.Exp), simCode::SC.SIM_CODE,
                              memo::Dict{String, OrderedSet{String}},
                              active::OrderedSet{String} = OrderedSet{String}(),
                              partial::Dict{String, OrderedSet{String}} = Dict{String, OrderedSet{String}}())::Bool
  local ht = simCode.stringToSimVarHT
  local complete = true
  for key in _referenceNames(e)
    local entry = get(ht, key, nothing)
    (entry === nothing || SC.isStateOrAlgebraic(last(entry))) && continue
    local sv = last(entry)
    local bindExp = sv.varKind isa SC.PARAMETER ? sv.varKind.bindExp : nothing
    if bindExp === nothing
      SC.isScalarParameter(sv) && !SC.hasBindingExp(sv) && push!(names, key)
      continue
    end
    if key in active
      complete = false
      continue
    end
    local found = get(memo, key, nothing)
    if found === nothing && haskey(partial, key)
      found = partial[key]
      complete = false
    end
    if found === nothing
      found = OrderedSet{String}()
      push!(active, key)
      local ok = _freeParametersRead!(found, bindExp, simCode, memo, active, partial)
      delete!(active, key)
      ok ? (memo[key] = found) : (complete = false; partial[key] = found)
    end
    union!(names, found)
  end
  return complete
end

"""
Whether `e` reads the variable `name` (of Integer type, with `integer`).
"""
function _readsName(@nospecialize(e::SC.Exp), name::String; integer::Bool = false)::Bool
  local sym::Symbol = Symbol(name)
  return SC.anyExp(x -> x isa SC.EXP_CREF && _isNamed(x.cref, name, sym) && (!integer || x.ty isa SC.TYPE_INTEGER), e)
end

"Whether `crefName(c)` is `name` (`sym` its Symbol): without building the string where `c` has no subscripts."
_isNamed(c::SC.SimCref, name::String, sym::Symbol)::Bool = isempty(c.subs) ? c.sym === sym : SC.crefName(c) == name

"`crefName(c)` as a Symbol: the reference's own where it has no subscripts."
_crefSymbol(c::SC.SimCref)::Symbol = isempty(c.subs) ? c.sym : Symbol(SC.crefName(c))

"""
The other side of an equation `lhs = rhs` where the reference `name` is alone on one side and the other does not read
it; else nothing.
"""
function _aloneOnASide(lhs::SC.Exp, rhs::SC.Exp, name::String)::Union{Nothing, SC.Exp}
  local other::Union{Nothing, SC.Exp} = _isReferenceTo(lhs, name) ? rhs : _isReferenceTo(rhs, name) ? lhs : nothing
  (other === nothing || _readsName(other, name)) && return nothing
  return other
end

"Whether `e` is the reference `name`."
_isReferenceTo(e::SC.Exp, name::String)::Bool = e isa SC.EXP_CREF && SC.crefName(e.cref) == name

"""
Whether every reference `subst` (an expression after `_substituteBoundParameters`) still reads is a String or data
structure parameter: what the build cannot evaluate but the parameter assignments compute. Not a variable, a free
parameter (scalar or array element), a name the table lacks or a cyclic binding. Not an external object: it exists
only when the model runs, so the initialization computes a call on it.
"""
function _onlyStringsUnresolved(@nospecialize(subst::SC.Exp), simCode::SC.SIM_CODE)::Bool
  local ht = simCode.stringToSimVarHT
  return all(SC.allCrefNames(subst)) do n
    local entry = get(ht, n, nothing)
    entry === nothing && return false
    local sv = last(entry)
    sv.varKind isa SC.STRING || (sv.varKind isa SC.DATA_STRUCTURE && !_isExternalObject(sv))
  end
end

"""Whether `sv` is an external object (a class that is not a record): it exists only when the model runs."""
_isExternalObject(sv::SC.SIMVAR)::Bool = sv.elementType isa SC.TYPE_COMPLEX && !sv.elementType.isRecord

"""Whether `e`, its bound parameters replaced, reads an external object."""
function _readsExternalObject(@nospecialize(e::SC.Exp), simCode::SC.SIM_CODE)::Bool
  local ht = simCode.stringToSimVarHT
  local resolved = _substituteBoundParameters(e, simCode; keepTunable = true)
  return any(SC.allCrefNames(resolved)) do n
    local entry = get(ht, n, nothing)
    entry !== nothing && _isExternalObject(last(entry))
  end
end

"""
`name` bound to `binding` in the table (a free parameter the build solved).
"""
function _bindParameter!(simCode::SC.SIM_CODE, name::String, binding::SC.Exp)::Nothing
  local (idx, sv) = simCode.stringToSimVarHT[name]
  simCode.stringToSimVarHT[name] = (idx, SC.withKind(sv, SC.PARAMETER(binding)))
  return nothing
end

"""
    solveParametricInitialEquations!(simCode)

The initial equations that only involve parameters (no states or algebraic variables) solved
numerically for their free parameters (`fixed = false`, no binding): the table bound to the
solved values, to a fixed point (each pass may bind a free parameter another equation reads;
at most one pass per equation finishes a chain in the worst order), then the coupled ones
(`_solveCoupledParametricInitialEquations!`). `time` is the build's start time,
`SC.BUILD_START_TIME[]` (`t0 = time`, MSL Blocks.Math.Mean; the model refuses another start
time, _startTimeGuard).
"""
function solveParametricInitialEquations!(simCode::SC.SIM_CODE)::Nothing
  local ht = simCode.stringToSimVarHT
  local solvedValueExp = (x::Float64, asInteger::Bool) -> asInteger && isfinite(x) ? SC.ICONST(Int(round(x))) : SC.RCONST(x)
  local nEq = length(simCode.initialEquations)
  local solvedThisPass = true
  local pass = 0
  while solvedThisPass && pass <= nEq
    solvedThisPass = false
    pass += 1
    local solvedNames = String[]
    for ieq in simCode.initialEquations
      isParametricOnlyEquation(ieq, simCode) || continue
      local (ieqLhs, ieqRhs) = map(_timeAtBuildStart, equationSides(ieq))
      local freeParams = unique(String[n for side in (ieqLhs, ieqRhs) for n in _referenceNames(side)
                                       if (local entry = get(ht, n, nothing); entry !== nothing &&
                                           SC.isScalarParameter(last(entry)) && !SC.hasBindingExp(last(entry)))])
      if _bindTupleOfFreeParameters!(ieqLhs, ieqRhs, freeParams, simCode)
        append!(solvedNames, freeParams)
        solvedThisPass = true
        continue
      end
      length(freeParams) == 1 || continue
      local freeName = only(freeParams)
      #= A tunable parameter is set at run time: solved here, the free one kept its compiled
         value in every run (`q = 2 * p`). Alone on a side it is bound to the other side (`p =
         q`, `2 * p = q`), and follows p as a bound parameter does; otherwise it stays unbound
         and the initialization computes it for the run's values (`q * q = p`). As an unbound
         parameter alone on the right it was assigned nowhere: q = 0. =#
      if any(side -> _readsTunableParameter(side, simCode), (ieqLhs, ieqRhs))
        local other = _aloneOnASide(ieqLhs, ieqRhs, freeName)
        if other !== nothing && !_readsExternalObject(other, simCode)
          _bindParameter!(simCode, freeName, other)
          push!(solvedNames, freeName)
          solvedThisPass = true
        end
        continue
      end
      local guess = something(_startNumber(last(ht[freeName]), simCode), 0.1)
      #= The residual LHS - RHS = 0, the bound parameters replaced recursively (an alias chain
         actualGlobalSeed = globalSeed_seed, globalSeed_seed solved by an earlier initial
         equation of the fixed point), the free parameter the scalar Newton variable. =#
      local skipFree = OrderedSet{String}([freeName])
      local lhsEvalOk = Ref(true)
      local rhsEvalOk = Ref(true)
      local lhsSubst = _substituteBoundParameters(ieqLhs, simCode; skipNames = skipFree, shouldEval = lhsEvalOk)
      local rhsSubst = _substituteBoundParameters(ieqRhs, simCode; skipNames = skipFree, shouldEval = rhsEvalOk)
      #= The free parameter on the left (`globalSeed_seed = automaticGlobalSeed(0.0)`): the
         sides swapped, so the left is the constants' side (evaluating the bare free name was an
         UndefVarError). =#
      if _readsName(lhsSubst, freeName) && !_readsName(rhsSubst, freeName)
        (lhsSubst, rhsSubst) = (rhsSubst, lhsSubst)
        (lhsEvalOk, rhsEvalOk) = (rhsEvalOk, lhsEvalOk)
      end
      local freeIsInteger = _readsName(ieqLhs, freeName; integer = true) || _readsName(ieqRhs, freeName; integer = true)
      #= A reference substitution left unresolved: the fixed point tries again. One that does not resolve here (a String
         parameter's SHA, an external C function: Buildings' borefield `timSer = temperatureResponseMatrix(..., SHAgfun,
         ...)`) with the free parameter alone on a side: bound to the other side, computed with the parameters (it was
         left to the initialization, whose first residuals read it as 0: `kappa = aggregationWeightingFactors(timSer)`
         asserted "x must be strictly increasing"). Only then: another unresolved reference (a free parameter, a
         variable, a cyclic binding) stays with the initialization. `lhsSubst` is the other side after the swap. =#
      if !lhsEvalOk[]
        local other = _aloneOnASide(ieqLhs, ieqRhs, freeName)
        if other !== nothing && _onlyStringsUnresolved(lhsSubst, simCode)
          _bindParameter!(simCode, freeName, other)
          push!(solvedNames, freeName)
          solvedThisPass = true
        end
        continue
      end
      #= Interpreted first: it calls the model's functions, which the generated code does not
         have yet (CDL's TimeTable: t0 = round(integer(time/timeRange)*timeRange, 6), read by
         its table's startTime at module level). =#
      local lhsVal = SC.valueAtBuildStart(lhsSubst, simCode)
      if lhsVal === nothing
        lhsVal = try
          local raw = _evalInCodeGeneration(expToJuliaExpMTK(lhsSubst, simCode))
          raw isa Symbolics.Num ? Float64(Symbolics.unwrap(raw)) : Float64(raw)
        catch err
          OMBackend._fallback(err, :parametricInitLhs; expect = Union{UndefVarError, MethodError}, impact = :result)
          @warn "[SIMCODE: solveParametricInitialEquations] could not evaluate LHS" freeName err
          continue
        end
      end
      #= A free parameter that aliases a bound parameter or a literal (`globalSeed_seed =
         globalSeed_fixedSeed`): no Newton (it may keep the start guess where the generated
         residual does not depend on its argument: world age, module bindings). =#
      if rhsSubst isa SC.EXP_CREF && _readsName(rhsSubst, freeName)
        _bindParameter!(simCode, freeName, solvedValueExp(lhsVal, freeIsInteger))
        push!(solvedNames, freeName)
        solvedThisPass = true
        continue
      end
      rhsEvalOk[] || continue
      local freeSymbol = Symbol(freeName)
      local rhsJl = expToJuliaExpMTK(rhsSubst, simCode)
      #= f(x) = lhsVal - rhs(x) =#
      local residualFn = try
        _evalInCodeGeneration(Expr(:->, freeSymbol, Expr(:call, :-, lhsVal, rhsJl)))
      catch e
        OMBackend._fallback(e, :parametricInitResidual; expect = Union{UndefVarError, MethodError}, impact = :result)
        @warn "[SIMCODE: solveParametricInitialEquations] could not build residual" freeName e
        continue
      end
      #= Newton-Raphson (invokelatest: world age). A call of the residual can throw where the
         right side reads a parameter whose binding the frontend could not fold (neither a value
         nor the free one: an UndefVarError); without the catch the translation was aborted. =#
      local x = guess
      local newtonOk = true
      local lastStep = Inf
      try
        for _ in 1:100
          local fx = Base.invokelatest(residualFn, x)
          abs(fx) < 1e-10 && break
          local h = max(abs(x) * 1e-8, 1e-12)
          local dfx = (Base.invokelatest(residualFn, x + h) - Base.invokelatest(residualFn, x - h)) / (2h)
          abs(dfx) < 1e-15 && break
          lastStep = fx / dfx
          x -= lastStep
        end
      catch err
        OMBackend._fallback(err, :parametricInitNewton; expect = Union{UndefVarError, MethodError}, impact = :result)
        @warn "[SIMCODE: solveParametricInitialEquations] residual call threw, skipping" freeName err
        newtonOk = false
      end
      #= Converged: a small residual, or a small last step (the rounding of `0 = 1e9*G - 2e9` is
         about 4e-7). Otherwise the parameter stays unbound, for the initialization
         (generateInitialEquationsAsConstraints takes an equation reading one). =#
      newtonOk = newtonOk && let fx = try Base.invokelatest(residualFn, x) catch; NaN end
        isfinite(x) && isfinite(fx) &&
          (abs(fx) <= 1e-8 * max(1.0, abs(lhsVal)) || abs(lastStep) <= 1e-10 * max(1.0, abs(x)))
      end
      newtonOk || continue
      @debug "[SIMCODE: solveParametricInitialEquations] solved $freeName = $x (from initial equation)"
      _bindParameter!(simCode, freeName, solvedValueExp(x, freeIsInteger))
      push!(solvedNames, freeName)
      solvedThisPass = true
    end
    isempty(solvedNames) ||
      @debug "[SIMCODE: solveParametricInitialEquations] pass $pass solved $(length(solvedNames)) parameter(s)" solvedNames
  end
  _solveCoupledParametricInitialEquations!(simCode)
  return nothing
end

"""
The parametric initial equations left, of several free parameters each, solved together
where they are as many as their free parameters (MSL 4 SMPM_ResistiveBraking: the
steady-state currents idq_sr from two coupled equations; one at a time they were not
solved, and the free parameters kept their start values, 0). Not where one reads a tunable
parameter (its run's value is not known here) or the solve does not converge: those stay
unbound, as before.
"""
function _solveCoupledParametricInitialEquations!(simCode::SC.SIM_CODE)::Nothing
  local equations = Tuple{SC.Exp, SC.Exp, OrderedSet{String}}[]
  local memo = Dict{String, OrderedSet{String}}()
  for ieq in simCode.initialEquations
    isParametricOnlyEquation(ieq, simCode) || continue
    local (lhs, rhs) = map(_timeAtBuildStart, equationSides(ieq))
    #= the free parameters read through bound ones too =#
    local names = OrderedSet{String}()
    for side in (lhs, rhs)
      _freeParametersRead!(names, side, simCode, memo)
    end
    isempty(names) || push!(equations, (lhs, rhs, names))
  end
  for group in _parameterEquationGroups(equations)
    local free = OrderedSet{String}(n for k in group for n in equations[k][3])
    if length(group) != length(free)
      @debug "[SIMCODE: solveParametricInitialEquations] coupled group left: $(length(group)) equations, $(length(free)) free parameters" free
      continue
    end
    any(k -> any(side -> _readsTunableParameter(side, simCode), equations[k][1:2]), group) && continue
    _solveParameterGroup!(simCode, Tuple{SC.Exp, SC.Exp}[equations[k][1:2] for k in group], collect(free))
  end
  return nothing
end

"""
The equations of `equations` (each with the free parameters it reads) grouped by shared free parameters: each group
can be solved on its own.
"""
function _parameterEquationGroups(equations::Vector{Tuple{SC.Exp, SC.Exp, OrderedSet{String}}})::Vector{Vector{Int}}
  local root = collect(1:length(equations))
  local firstReader = Dict{String, Int}()
  for (k, eq) in enumerate(equations), n in eq[3]
    local j = get!(firstReader, n, k)
    root[_groupRoot!(root, k)] = _groupRoot!(root, j)
  end
  local groups = Vector{Int}[]
  local groupOf = Dict{Int, Int}()
  for k in eachindex(equations)
    local g = get!(groupOf, _groupRoot!(root, k)) do
      push!(groups, Int[])
      length(groups)
    end
    push!(groups[g], k)
  end
  return groups
end

"The root of `k` in the forest `root` (`_parameterEquationGroups`), the path to it shortened."
function _groupRoot!(root::Vector{Int}, k::Int)::Int
  while root[k] != k
    root[k] = root[root[k]]
    k = root[k]
  end
  return k
end

"""
The equations `sides` solved by Newton's method for the free parameters `names`, as many as the equations; the
parameters bound to the solution where it converges to a regular root within their min and max (an Integer one to an
integer), left unbound otherwise.
"""
function _solveParameterGroup!(simCode::SC.SIM_CODE, sides::Vector{Tuple{SC.Exp, SC.Exp}}, names::Vector{String})::Nothing
  local ht = simCode.stringToSimVarHT
  local free = OrderedSet{String}(names)
  local lefts = Any[]
  local rights = Any[]
  for (lhs, rhs) in sides
    local ok = Ref(true)
    local l = _substituteBoundParameters(lhs, simCode; skipNames = free, shouldEval = ok)
    local r = _substituteBoundParameters(rhs, simCode; skipNames = free, shouldEval = ok)
    ok[] || return nothing
    push!(lefts, expToJuliaExpMTK(l, simCode)); push!(rights, expToJuliaExpMTK(r, simCode))
  end
  local sidesFn = try
    _evalInCodeGeneration(Expr(:->, Expr(:tuple, Symbol.(names)...),
                               Expr(:tuple, Expr(:vect, lefts...), Expr(:vect, rights...))))
  catch err
    OMBackend._fallback(err, :coupledParametricInitResidual; expect = Union{UndefVarError, MethodError}, impact = :result)
    return nothing
  end
  local sidesAt = x -> ((l, r) = Base.invokelatest(sidesFn, x...); (Float64.(l), Float64.(r)))
  local f = x -> ((l, r) = sidesAt(x); l .- r)
  local x = Float64[something(_startNumber(last(ht[n]), simCode), 0.0) for n in names]
  local n = length(x)
  local jacobian = x -> begin
    local J = Matrix{Float64}(undef, n, n)
    for k in 1:n
      local h = max(abs(x[k]) * 1e-7, 1e-9)
      local xp = copy(x); xp[k] += h
      local xm = copy(x); xm[k] -= h
      J[:, k] = (f(xp) .- f(xm)) ./ (2h)
    end
    J
  end
  local converged = false
  try
    for _ in 1:50
      local (l, r) = sidesAt(x)
      local fx = l .- r
      all(isfinite, fx) || break
      #= each equation to its own sides' scale =#
      if all(abs.(fx) .<= 1e-10 .* max.(1.0, abs.(l) .+ abs.(r)))
        converged = true
        break
      end
      local J = jacobian(x)
      #= singular at the start values: the least-squares step =#
      local step = try
        J \ fx
      catch err
        err isa LinearAlgebra.SingularException || rethrow()
        LinearAlgebra.pinv(J) * fx
      end
      all(isfinite, step) || break
      x .-= step
    end
    #= a parameter no equation determines kept its start: not a solution =#
    converged && (converged = LinearAlgebra.rank(jacobian(x)) == n)
  catch err
    OMBackend._fallback(err, :coupledParametricInitNewton; expect = Union{UndefVarError, MethodError, LinearAlgebra.SingularException}, impact = :result)
    return nothing
  end
  converged || return nothing
  local values = SC.Exp[]
  for (k, name) in enumerate(names)
    local sv = last(ht[name])
    local lo = _attributeNumber(sv.attributes.min, simCode)
    local hi = _attributeNumber(sv.attributes.max, simCode)
    if (lo !== nothing && x[k] < lo) || (hi !== nothing && x[k] > hi)
      return nothing
    end
    if sv.elementType isa SC.TYPE_INTEGER
      isapprox(x[k], round(x[k]); atol = 1e-8) || return nothing
      push!(values, SC.ICONST(Int(round(x[k]))))
    else
      push!(values, SC.RCONST(x[k]))
    end
  end
  foreach(((k, name),) -> _bindParameter!(simCode, name, values[k]), enumerate(names))
  @debug "[SIMCODE: solveParametricInitialEquations] solved $(n) coupled free parameters" names x
  return nothing
end

"""An attribute's value (min, max) as a number, or nothing where it is absent or not a constant."""
_attributeNumber(e::Union{Nothing, SC.Exp}, simCode::SC.SIM_CODE)::Union{Float64, Nothing} =
  _isEvaluableConstant(e) ? _t0Number(() -> evalConstant(e, simCode)) : nothing

#= If-equations =#

"""
True when every variable reference in `condition` is a DISCRETE simvar or a PARAMETER (no
STATE / ALG_VARIABLE / `time`): the if-expression gates directly on the held value, the
discrete's own update event localises the switch, so no ifCond relay is needed. A condition
with initial() is a relation (its crossing function a constant of either sign), not a gate
on the runtime value, where initial() is false (MSL LimIntegrator's `initial() and not
limitsAtInit` never held).
"""
function _ifConditionAllDiscreteOrParameter(@nospecialize(condition::SC.Exp), simCode::SC.SIM_CODE)::Bool
  _hasInitialCall(condition) && return false
  local refs = SC.identifierNames!(OrderedSet{String}(), condition)
  isempty(refs) && return false
  local ht = simCode.stringToSimVarHT
  for name in refs
    name == "time" && return false
    _isDiscreteOrParameter(ht, name) || return false
  end
  return true
end

"Whether `name` is a discrete or a scalar parameter of the table."
function _isDiscreteOrParameter(ht::SC.HT, name::String)::Bool
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
  entry === nothing && return false
  local sv::SC.SIMVAR = last(entry)
  return sv.varKind isa SC.DISCRETE || SC.isScalarParameter(sv)
end

_hasInitialCall(condition::SC.Exp)::Bool = SC.anyExp(x -> SC.isBuiltin(x, :initial), condition)

"""
    _ifConditionLiteral(condition, simCode)

True when an if-equation's branch condition is evaluated as written in the residuals: its
relations are all inside noEvent() (MLS 3.7.4: no events), the references outside them
discretes or parameters (their own events localise a change), and it has no initial(), pre()
or other event operator. An ifCond relay with hysteresis kept MSL FluidHeatFlow IdealPump's
`noEvent(abs(w) < small)` false after the speed returned to zero: `abs(w) - small` never falls
below the hysteresis, and the else branch divided by the zero speed.
"""
function _ifConditionLiteral(condition::SC.Exp, simCode::SC.SIM_CODE)::Bool
  SC.anyExp(x -> SC.isBuiltin(x, :noEvent), condition) || return false
  isempty(_eventRelations(condition)) || return false
  local eventOperator = SC.anyExp(condition) do x
    x isa SC.PRE || (x isa SC.CALL && x.kind === SC.CALL_BUILTIN && x.name in (:initial, :terminal, :sample, :edge, :change, :delay))
  end
  eventOperator && return false
  local outside::OrderedSet{String} = _crefNamesOutsideNoEvent!(OrderedSet{String}(), condition)
  local ht = simCode.stringToSimVarHT
  return all(n -> _isDiscreteOrParameter(ht, n), outside)
end

"The names `e` reads outside noEvent() onto `out` (`_ifConditionLiteral`)."
function _crefNamesOutsideNoEvent!(out::OrderedSet{String}, e::SC.Exp)::OrderedSet{String}
  SC.isBuiltin(e, :noEvent) && return out
  e isa SC.EXP_CREF && push!(out, SC.crefName(e.cref))
  for c::SC.Exp in SC.children(e)
    _crefNamesOutsideNoEvent!(out, c)
  end
  return out
end

"""
Residuals pair across branches by the variable their causalized form defines, with the
positional index only as a fallback: source-order differences between sibling branches
(hoisted nested ifs, lifted if-expressions) made pure positional pairing relay the wrong
variable.
"""
function _causalLhsKey(@nospecialize(lhsExpr))::String
  local e = _singleBlockPayload(lhsExpr)
  return string(e isa Expr ? Base.remove_linenums!(copy(e)) : e)
end

function _branchResidualForLhs(branch::SC.BRANCH, lhsKey::String, fallbackIdx::Int, simCode::SC.SIM_CODE)::SC.RESIDUAL_EQUATION
  for r in branch.residualEquations
    _causalLhsKey(_causalLhs(r, simCode)) == lhsKey && return r
  end
  return branch.residualEquations[min(fallbackIdx, length(branch.residualEquations))]
end

"""
    generateIfExpressions(branches, target, resEqIdx, identifier, simCode; subIdentifier = 1,
                          lhsKey = nothing, residualForm = false)

The value of an if-equation's residual `resEqIdx` as nested `ifelse` over its branches from
`target`: per branch its right-hand side (causal form; its residual with `residualForm`, where
the branches define different variables), gated by the branch's condition where every
condition is discrete or a parameter (its own update event localises the step: no relay, and
no start value of a relay that picks the wrong branch), as written where its relations are all
inside noEvent() (`_ifConditionLiteral`), else by its `ifCond` relay parameter
(`ifCond<identifier><subIdentifier> == 1`: a discrete parameter the solver never perturbs).
For

```modelica
if uMax < time then der(y) = uMax; elseif uMin < time then der(y) = uMin; else der(y) = u; end if;
```

`D(y) ~ ifelse(ifCond11 == 1, uMax, ifelse(ifCond12 == 1, uMin, u))`.
"""
function generateIfExpressions(branches::AbstractVector{<:SC.BRANCH}, target::Int, resEqIdx::Int, identifier::Int,
                               simCode::SC.SIM_CODE; subIdentifier::Int = 1,
                               lhsKey::Union{String, Nothing} = nothing, residualForm::Bool = false)
  local branch = branches[target]
  local selEq = (lhsKey === nothing || residualForm) ?
                branch.residualEquations[min(resEqIdx, length(branch.residualEquations))] :
                _branchResidualForLhs(branch, lhsKey, resEqIdx, simCode)
  local value = _guardNonIntegerPowerBasesForEagerBranch(
    residualForm ? expToJuliaExpMTK(selEq.exp, simCode) : _causalRhs(selEq, simCode))
  branch.targets == -1 && return :($(value))
  local cond = _ifConditionAllDiscreteOrParameter(branch.condition, simCode) ?
    :($(expToJuliaExpMTK(branch.condition, simCode)) > 0.5) :
    _ifConditionLiteral(branch.condition, simCode) ?
    :(OMBackend.CodeGeneration.MTK_CodeGenerationUtil._noEventCondition($(expToJuliaExpMTK(branch.condition, simCode)))) :
    :($(Symbol(string("ifCond", identifier, subIdentifier))) == 1)
  quote
    ModelingToolkit.ifelse($(cond),
                           $(value),
                           $(generateIfExpressions(branches, branch.targets, resEqIdx, identifier, simCode;
                                                   subIdentifier = subIdentifier + 1, lhsKey, residualForm)))
  end
end

"""
    deCausalize(eq, simCode)

The sides of a residual `a - b` (or `a + b`, ...) as `(b, a)`: the value and the variable of
the causal form the code generation gave the residuals of if-equations' branches. TODO: this
assumes residuals in that form.
"""
deCausalize(eq::SC.RESIDUAL_EQUATION, simCode::SC.SIM_CODE)::Tuple{Expr, Expr} =
  (_causalRhs(eq, simCode), _causalLhs(eq, simCode))

"The value of `deCausalize`, alone."
function _causalRhs(eq::SC.RESIDUAL_EQUATION, simCode::SC.SIM_CODE)::Expr
  local e = eq.exp
  e isa SC.BINARY || OMBackend.unsupported("equation", eq)
  return expToJuliaExpMTK(e.exp2, simCode)
end

"The variable of `deCausalize`, alone."
function _causalLhs(eq::SC.RESIDUAL_EQUATION, simCode::SC.SIM_CODE)::Expr
  local e = eq.exp
  e isa SC.BINARY || OMBackend.unsupported("equation", eq)
  return expToJuliaExpMTK(e.exp1, simCode)
end

#= Eager branches =#

"`e` without the blocks around it: the one statement inside them (and line numbers); a block of several, or of none, as it is."
function _singleBlockPayload(@nospecialize(e))
  while e isa Expr && e.head === :block
    local payload::Int = 0
    for k in eachindex(e.args)
      e.args[k] isa LineNumberNode && continue
      payload == 0 || return e
      payload = k
    end
    payload == 0 && return e
    e = e.args[payload]
  end
  return e
end

function _isNonIntegerJuliaConstant(@nospecialize(e))::Bool
  local v = _singleBlockPayload(e)
  v isa Integer && return false
  return v isa Real && !isinteger(v)
end

"""
ModelingToolkit.ifelse and the arithmetic if-expression evaluate both branches. Guard only
those eager branch payloads against one-sided event-localization noise around a relation
boundary; ordinary powers keep their native domain semantics.
"""
function _guardNonIntegerPowerBasesForEagerBranch(@nospecialize(e))
  e isa Expr || return e
  local args = Any[_guardNonIntegerPowerBasesForEagerBranch(a) for a in e.args]
  if e.head === :call && length(args) == 3 && args[1] === :^ && _isNonIntegerJuliaConstant(args[3])
    return :(max($(args[2]), 0.0) ^ $(args[3]))
  end
  return _exprOfArgs(e.head, args)
end

#= The system =#

"""
    performStructuralSimplify(; observedFilter = nothing, split = !DIRECT_RHS_GENERATION[], indexReduced = false,
                              lateReads = Symbol[], lateReadNames = String[])

The structural simplification of `firstOrderSystem` into `reducedSystem` (tearing only for a
system OMBackend reduced, `indexReduced`); with an observed
filter, the observed equations kept those whose variable a pattern matches, with the observed
variables they read and the system's, the initialization equations' and the events' read, and what is
read from the problem once it is built: `lateReads` names the build function's locals that hold the
symbolic expressions read then (`lateReadVariables`: the discrete clusters, the if-equation relations,
the delay() arguments), `lateReadNames` the variables looked up by name then (`eventSideReadNames`).
With ENABLE_BACKEND_LOGGING, the system before is dumped to `backend/codeGen/preStructuralSimplify.log`
(the path taken at codegen time, in the model's run directory).
"""
function performStructuralSimplify(; observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                                   split::Bool = !OMBackend.DIRECT_RHS_GENERATION[], indexReduced::Bool = false,
                                   lateReads::Vector{Symbol} = Symbol[], lateReadNames::Vector{String} = String[])::Expr
  local dumpExpr = :(nothing)
  @BACKEND_LOGGING dumpExpr = dumpPreStructuralSimplifyExpr(
      OMBackend.logPath("backend/codeGen", "preStructuralSimplify.log"))
  #= a system OMBackend reduced (SIM_CODE.indexReduced) is of index 1 with its states chosen: MTK only tears =#
  local simplifyExpr = indexReduced ?
    quote
      $dumpExpr
      reducedSystem = OMBackend.CodeGeneration.structural_simplify(firstOrderSystem; simplify = true, allow_parameter=true, split = $(split), fully_determined = false)
    end :
    quote
      $dumpExpr
      reducedSystem = OMBackend.CodeGeneration.structural_simplify(firstOrderSystem; simplify = true, allow_parameter=true, split = $(split))
    end
  (observedFilter === nothing || isempty(observedFilter)) && return simplifyExpr
  local patternStrings = observedFilter isa Vector{Regex} ? [p.pattern for p in observedFilter] : observedFilter
  return quote
    $simplifyExpr
    local _obsPatterns::Vector{Regex} = Regex[Regex(p) for p in $(patternStrings)]
    local _allObs::AbstractVector{Symbolics.Equation} = ModelingToolkit.observed(reducedSystem)
    local _nBefore::Int = length(_allObs)
    #= Keep matched observed equations AND the transitive closure of observed
       variables their RHS references; dropping a dependency leaves it
       referenced-but-undefined in the residual/init build_function. By the
       left-hand side's symbol; a pattern matches the variable's name. =#
    local _obsByLhs::Dict{Any, Any} = Dict{Any, Any}(eq.lhs => eq for eq in _allObs)
    local _keep::OrderedSet{Any} = OrderedSet{Any}()
    local _stack::Vector{Any} = Any[eq.lhs for eq in _allObs
                       if any(p -> occursin(p, something(OMBackend.CodeGeneration.variableName(eq.lhs), "")), _obsPatterns)]
    #= Also seed from observed vars referenced by the system equations and the
       initialization equations: the residual / init build_function references them
       (the initialization rows are inlined to the states through the observed
       equations: MSL IMC_YD's rotorCage.electroMagneticConverter.V_m = Complex(0, 0)),
       so their defs must survive. =#
    for _seq in Iterators.flatten((ModelingToolkit.equations(reducedSystem),
                                   ModelingToolkit.initialization_equations(reducedSystem)))
      for _side in (_seq.lhs, _seq.rhs)
        for _v in Symbolics.get_variables(_side)
          haskey(_obsByLhs, _v) && push!(_stack, _v)
        end
      end
    end
    #= And from the observations injected after this (the alias and eliminated variables', the filter's already): an
       alias reads a variable MTK made observed, which no pattern matches (MSL IMC_DCBraking's `imc.is[1] =
       imc_spacePhasorS_i[1]`: dropped, the alias read an undefined name). =#
    if @isdefined(observedEqs)
      for _oeq in observedEqs, _v in Symbolics.get_variables(_oeq.rhs)
        haskey(_obsByLhs, _v) && push!(_stack, _v)
      end
    end
    #= And from the events: process_events builds their conditions and affects from the observed equations (MSL
       FullRobot's path planning relations read `pathPlanning_path_sd_max_inv`: dropped, its build failed). =#
    for _v in OMBackend.CodeGeneration.MTK_CodeGenerationUtil.eventReadVariables(reducedSystem)
      haskey(_obsByLhs, _v) && push!(_stack, _v)
    end
    #= And from what is read from the problem once it is built: the discrete clusters, the relation refresh and the
       delay records (symbolic), the asserts, the whens' bodies and the initial algorithms (by name). An observed
       variable only they read was dropped, and the reader could not be bound (Models/ObservedFilter.mo). =#
    for _v in OMBackend.CodeGeneration.MTK_CodeGenerationUtil.lateReadVariables($(lateReads...))
      haskey(_obsByLhs, _v) && push!(_stack, _v)
    end
    local _lateReadNames::Set{String} = Set{String}($(lateReadNames))
    for _eq in _allObs
      something(OMBackend.CodeGeneration.variableName(_eq.lhs), "") in _lateReadNames && push!(_stack, _eq.lhs)
    end
    while !isempty(_stack)
      local _lhs::Any = pop!(_stack)
      (_lhs in _keep) && continue
      push!(_keep, _lhs)
      local _eq::Union{Nothing, Symbolics.Equation} = get(_obsByLhs, _lhs, nothing)
      _eq === nothing && continue
      for _v in Symbolics.get_variables(_eq.rhs)
        (haskey(_obsByLhs, _v) && !(_v in _keep)) && push!(_stack, _v)
      end
    end
    local _filteredObs::AbstractVector{Symbolics.Equation} = filter(eq -> eq.lhs in _keep, _allObs)
    if length(_filteredObs) < _nBefore
      @debug "[MTK GEN: observed] observedFilter: kept $(length(_filteredObs)) of $(_nBefore) MTK observed equations"
      reducedSystem = Setfield.set(reducedSystem, Setfield.PropertyLens{:observed}(), _filteredObs)
    end
  end
end

"""
    lateReadVariables(lists...) -> Vector{Any}

The variables the symbolic expressions in `lists` read (`_symbolicReads!`: nested vectors and tuples, a discrete
cluster's reads): what the callbacks built after the problem read from its system, which performStructuralSimplify's
observed filter therefore keeps.
"""
function lateReadVariables(lists::Vector{Any}...)::Vector{Any}
  local out::Vector{Any} = Any[]
  foreach(list::Vector{Any} -> _symbolicReads!(out, list), lists)
  return out
end

"""
    eventSideReadNames(simCode) -> Vector{String}

The identifiers of the variables `simCode`'s when-equations (conditions, statements, elsewhen arms), asserts
(condition, message, level) and initial algorithms read, in order: their generated code looks its variables up in
the built problem by name (the whens' affects, the assert callback, the runtime initial algorithm), so
performStructuralSimplify's observed filter keeps the observed ones.
"""
function eventSideReadNames(simCode::SC.SIM_CODE)::Vector{String}
  local names::OrderedSet{String} = OrderedSet{String}()
  local visit::Function = (@nospecialize(e::SC.Exp)) -> (SC.identifierNames!(names, e); nothing)
  for w::SC.WHEN_EQUATION in simCode.whenEquations
    local stmts::Union{Nothing, SC.WHEN_STMTS} = w.whenEquation
    while stmts !== nothing
      visit(stmts.condition)
      SC.foreachStatementExp(visit, stmts.body)
      stmts = stmts.elsewhenPart
    end
  end
  for a::SC.ASSERT_EQUATION in simCode.asserts
    foreach(visit, (a.condition, a.message, a.level))
  end
  for ia::SC.INITIAL_ALGORITHM in simCode.initialAlgorithms
    SC.foreachStatementExp(visit, ia.statements)
  end
  return collect(names)
end

"""
    eventReadVariables(sys) -> Vector{Any}

The variables the continuous and discrete events of `sys` read: their conditions and their imperative affects'
observed and modified expressions (performStructuralSimplify's observed filter keeps their observed equations).
"""
function eventReadVariables(sys::ModelingToolkit.AbstractSystem)::Vector{Any}
  local out::Vector{Any} = Any[]
  for cb in Iterators.flatten((ModelingToolkit.continuous_events(sys), ModelingToolkit.discrete_events(sys)))
    _symbolicReads!(out, cb.conditions)
    for f in (:affect, :affect_neg, :initialize, :finalize)
      hasfield(typeof(cb), f) && _symbolicReads!(out, getfield(cb, f))
    end
  end
  return out
end

"""
The variables an event's part reads, added to `out`: an equation's, an expression's, an imperative affect's observed
and modified expressions; nothing for another part (no affect, a periodic discrete event's time).
"""
_symbolicReads!(::Vector{Any}, @nospecialize(_x))::Nothing = nothing
_symbolicReads!(out::Vector{Any}, eq::Symbolics.Equation)::Nothing = (_symbolicReads!(out, eq.lhs); _symbolicReads!(out, eq.rhs))
_symbolicReads!(out::Vector{Any}, x::Union{Symbolics.Num, SymbolicUtils.BasicSymbolic})::Nothing =
  (append!(out, Symbolics.get_variables(x)); nothing)
function _symbolicReads!(out::Vector{Any}, xs::Union{AbstractVector, Tuple, NamedTuple})::Nothing
  foreach(x -> _symbolicReads!(out, x), xs)
  return nothing
end
_symbolicReads!(out::Vector{Any}, a::ModelingToolkit.ImperativeAffect)::Nothing =
  (_symbolicReads!(out, a.obs); _symbolicReads!(out, a.modified))
"An equation affect: its equations and observed equations, and the unknowns of the system it reads or writes."
function _symbolicReads!(out::Vector{Any}, a::ModelingToolkit.AffectSystem)::Nothing
  _symbolicReads!(out, ModelingToolkit.equations(a.system))
  _symbolicReads!(out, ModelingToolkit.observed(a.system))
  append!(out, a.unknowns)
  return nothing
end

"""
    odeSystemWithEvents(hasEvents, modelName; hasObserved = false)

The ODESystem's constructor: with the if-equations' events (SymbolicContinuousCallback with
discrete parameters: the ifCond relays live in the parameter vector) but then no observed
equations (MTK's complete(sys) injects them into every callback's AffectSystem, which fails
tearing where they introduce variables the callback cannot solve: they are added to the
reduced system after structural_simplify, mtkCodeGeneration.jl); the initial equations as
`initialization_eqs` (constraints that hold at t = 0: `PID.gainPID.y = 0`, not only guesses).
"""
function odeSystemWithEvents(hasEvents::Bool, modelName::String; hasObserved::Bool = false)::Expr
  if hasEvents
    return :(System(eqs, t, vars, parameters;
                       name=:($(Symbol($modelName))),
                       continuous_events = events, guesses = initialValues,
                       initialization_eqs = initialConstraintEqs))
  elseif hasObserved
    return :(System(eqs, t, vars, parameters;
                       name=:($(Symbol($modelName))), guesses = initialValues,
                       observed = observedEqs,
                       initialization_eqs = initialConstraintEqs))
  end
  return :(System(eqs, t, vars, parameters;
                     name=:($(Symbol($modelName))), guesses = initialValues,
                     initialization_eqs = initialConstraintEqs))
end

using ExportAll
@exportAll()

end #= module MTK_CodeGenerationUtil =#
