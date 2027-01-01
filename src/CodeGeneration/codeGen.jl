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


#=
  The when-callback emitter the MTK path uses, and expToJuliaExp (SimCode expressions over the
  solver's arrays) for the structural callbacks and the sample() intervals.

  Author: John Tinnerholm
=#

"""
An elsewhen arm as a when-equation of its own, `nothing` for none.
"""
_elsewhenInner(::Nothing) = nothing
_elsewhenInner(p::SC.WHEN_STMTS)::SC.WHEN_EQUATION = SC.WHEN_EQUATION(p, SC.NO_SOURCE, SC.EQ_ATTR_DEFAULT)

_elsewhenCondition(arm::SC.WHEN_EQUATION)::SC.Exp = arm.whenEquation.condition
_elsewhenStmtLst(arm::SC.WHEN_EQUATION)::Vector{SC.Statement} = arm.whenEquation.body

"""
The names a when body reads (getRHSVariables of each statement).
"""
function _bodyReads(body::Vector{SC.Statement})::Vector{String}
  local out::Vector{String} = String[]
  for s in body
    append!(out, getRHSVariables(s))
  end
  return unique!(out)
end

"""
The names a when body assigns.
"""
function _bodyWrites(body::Vector{SC.Statement})::OrderedSet{String}
  local written = OrderedSet{String}()
  for s in body
    s isa SC.ASSIGN && union!(written, SC.allCrefNames(s.left))
  end
  return written
end

"""
The names a when reads at their current values, which place it in the event iteration's sweep (relationRefresh.jl
`_sweepOrder`): those of its conditions and of its body's right-hand sides and if-conditions, not under pre() (the
value before the iteration, MLS 3.7.5).
"""
function _whenReads(conditions::Vector{SC.Exp}, body::Vector{SC.Statement})::Vector{String}
  local out::Vector{String} = String[]
  for c in conditions
    _currentReads!(out, c)
  end
  for s in body
    _statementReads!(out, s)
  end
  return unique!(filter!(!=("time"), out))
end

function _currentReads!(out::Vector{String}, @nospecialize(e::SC.Exp))::Nothing
  e isa SC.PRE && return nothing
  (e isa SC.CALL && e.name === :pre) && return nothing
  e isa Union{SC.EXP_CREF, SC.DER} && push!(out, SC.crefName(e.cref))
  for x in SC.children(e)
    _currentReads!(out, x)
  end
  return nothing
end

_statementReads!(out::Vector{String}, s::SC.ASSIGN)::Nothing = _currentReads!(out, s.right)
function _statementReads!(out::Vector{String}, s::SC.IF)::Nothing
  for b in s.branches
    _currentReads!(out, b.condition)
  end
  for b in s.branches, x in b.body
    _statementReads!(out, x)
  end
  for x in s.elseBody
    _statementReads!(out, x)
  end
  return nothing
end
function _statementReads!(out::Vector{String}, s::SC.Statement)::Nothing
  for e in SC.whenStatementExps(s)
    _currentReads!(out, e)
  end
  return nothing
end

"""
The names a when body assigns, in its if-statements too, and the states it reinitializes (`_sweepOrder`).
"""
function _whenWrites(body::Vector{SC.Statement})::Vector{String}
  local out::Vector{String} = String[]
  for s in body
    _statementWrites!(out, s)
  end
  return unique!(out)
end

_statementWrites!(out::Vector{String}, s::SC.ASSIGN)::Nothing = (append!(out, SC.allCrefNames(s.left)); nothing)
_statementWrites!(out::Vector{String}, s::SC.REINIT)::Nothing = (push!(out, SC.crefName(s.stateVar)); nothing)
function _statementWrites!(out::Vector{String}, s::SC.IF)::Nothing
  for b in s.branches, x in b.body
    _statementWrites!(out, x)
  end
  for x in s.elseBody
    _statementWrites!(out, x)
  end
  return nothing
end
_statementWrites!(::Vector{String}, ::SC.Statement)::Nothing = nothing

"""
The names a condition reads OUTSIDE any `change(...)` or `pre(...)`: the level-valued
Booleans of the condition (`when boolVar then`), for which the discrete callback keeps an
edge latch.
"""
function _collectBareCrefStrings(@nospecialize(cond::SC.Exp))::OrderedSet{String}
  return _bareCrefStrings!(OrderedSet{String}(), cond, false)
end

"`_collectBareCrefStrings` of `e` onto `out`; `insideObs`: inside change() or pre(), whose references are left out."
function _bareCrefStrings!(out::OrderedSet{String}, @nospecialize(e::SC.Exp), insideObs::Bool)::OrderedSet{String}
  if e isa Union{SC.EXP_CREF, SC.DER}
    insideObs || push!(out, SC.crefName(e.cref))
  elseif e isa SC.CALL
    local nested::Bool = insideObs || e.name in (:change, :pre)
    for a in e.args
      _bareCrefStrings!(out, a, nested)
    end
  elseif e isa Union{SC.BINARY, SC.LBINARY, SC.RELATION, SC.UNARY, SC.LUNARY, SC.IFEXP}
    for c in SC.children(e)
      _bareCrefStrings!(out, c, insideObs)
    end
  end
  return out
end

"The number of callbacks generated so far for the model: their names are `cb1`, `cb2`, ..."
const _CALLBACK_COUNT = Base.RefValue{Int}(0)

ADD_CALLBACK()::Int = _CALLBACK_COUNT[] += 1
RESET_CALLBACKS()::Int = _CALLBACK_COUNT[] = 0
COUNT_CALLBACKS()::Int = _CALLBACK_COUNT[]

"""
    createCallbackCode(modelName, simCode; generateSaveFunction = true)

The model's callback set of its when-equations (those that are no discrete clusters or
self-scheduling time events, emitted elsewhere), with a saving callback unless
`generateSaveFunction` is false.
"""
function createCallbackCode(modelName::String, simCode::SC.SIM_CODE; generateSaveFunction::Bool = true)
  #= Synthesised discrete-Boolean whens (`change(rel)` conditions) are discrete clusters of the
     event iteration (emitDiscreteClusters) or, with OMBACKEND_DISCRETE_PRE_MEMORY=false, MTK
     SymbolicContinuousCallbacks (createDiscreteBoolWhenEvents); not also in this CallbackSet
     (which cannot read MTK observed variables). =#
  local legacyWhens = filter(w -> _extractChangeRelations(w.whenEquation.condition, simCode) === nothing &&
                                  isempty(_selfSchedulingTimeRels(w)),
                             simCode.whenEquations)
  local (WHEN_FUNCTIONS, WHEN_EQUATIONS) = createEquations(legacyWhens, simCode, modelName)
  local SAVE_FUNCTION = generateSaveFunction ? createSaveFunction(modelName) : nothing
  #= saved_values_<model> = SavedValues(...) only with the save function: SavedValues lives in
     DiffEqCallbacks, a transitive dependency; its unconditional emission was an UndefVarError
     at simulate time in MTK mode. =#
  local SAVED_VALUES_DECL = generateSaveFunction ?
    :($(Symbol("saved_values_$(modelName)")) = SavedValues(Float64, Tuple{Float64,Array})) : nothing
  quote
    $(SAVED_VALUES_DECL)
    $(WHEN_FUNCTIONS...)
    function $(Symbol("$(modelName)CallbackSet"))(aux)
      #= These are the locations of the parameters and auxiliary real variables respectively =#
      local p = aux[1]
      local reals = aux[2]
      local reducedSystem = aux[3]
      $(LineNumberNode((@__LINE__), "WHEN EQUATIONS"))
      $(WHEN_EQUATIONS...)
      $(LineNumberNode((@__LINE__), "IF EQUATIONS"))
      $(SAVE_FUNCTION)
      return $(Expr(:call, :(OMBackend.CodeGeneration._joinCallbacks), returnCallbackSet()...))
    end
  end
end

"""
  Creates the save-callback.
  saved_values_\$(modelName) is provided
  as a shared global for the specific model under compilation.
"""
function createSaveFunction(modelName::String)::Expr
  ADD_CALLBACK()
  local callbacks = COUNT_CALLBACKS()
  local cbSym = Symbol("cb$(callbacks)")
  return quote
    savingFunction(u, t, integrator) = let
      (t, deepcopy(integrator.p))
    end
    $cbSym = SavingCallback(savingFunction, $(Symbol("saved_values_$(modelName)")))
  end
end

"""
  Returns the argument array for the callback set.
"""
returnCallbackSet()::Vector{Symbol} = Symbol[Symbol("cb", t) for t in 1:COUNT_CALLBACKS()]

"""
    createEquations(equations, simCode, modelName) -> (functions, calls)

The callbacks of the when-equations: per equation a function of the model's module,
`_<modelName>_whenCallbacks<i>(p, reals, reducedSystem)` (the structural modes of a model share its module),
that builds the callbacks it numbers (`cb<k>`,
ADD_CALLBACK) and returns them, and its call in the callback set's function. Julia's lowering
of a function is quadratic in its closures: all the whens' conditions and affects in the
callback set's function took 2 s to evaluate for MSL BatchPlant's 55 whens (as the asserts,
emitAssertsFunction).
"""
function createEquations(equations::Vector{SC.WHEN_EQUATION}, simCode::SC.SIM_CODE,
                         modelName::String)::Tuple{Vector{Expr}, Vector{Expr}}
  local functions::Vector{Expr} = Vector{Expr}(undef, length(equations))
  local calls::Vector{Expr} = Vector{Expr}(undef, length(equations))
  for (i, eq) in enumerate(equations)
    local firstIndex::Int = COUNT_CALLBACKS() + 1
    local code::Expr = eqToJulia(eq, simCode)
    local cbs::Vector{Symbol} = Symbol[Symbol("cb", k) for k in firstIndex:COUNT_CALLBACKS()]
    local name::Symbol = Symbol("_", modelName, "_whenCallbacks", i)
    functions[i] = :(function $(name)(p, reals, reducedSystem)
                       $(code)
                       return ($(cbs...),)
                     end)
    calls[i] = isempty(cbs) ? :($(name)(p, reals, reducedSystem)) :
                              :(($(cbs...),) = $(name)(p, reals, reducedSystem))
  end
  return (functions, calls)
end

"""
The variables name[1], name[2], ... (none when name[1] is not a variable).
"""
function _scalarizedElementKeys(name::String, simCode::SC.SIM_CODE)::Vector{String}
  local keys = String[]
  local key = string(name, "[1]")
  while haskey(simCode.stringToSimVarHT, key)
    push!(keys, key)
    key = string(name, "[", length(keys) + 1, "]")
  end
  return keys
end

#= The names the when callbacks bind themselves: a variable binding of the same name would
   replace them. =#
const _WHEN_CALLBACK_LOCALS = ("x", "p", "t", "integrator", "lookuptableStates", "lookuptableParams")

#= The state vector as the when callbacks' lookups read it: the callback's `x`, taken once per
   callback body, so a model variable named `x` (bound to its value by a lookup) does not hide
   it from the lookups after it (a Cartesian pendulum's x, y: a BoundsError on a Float64). =#
const _WHEN_STATE_VECTOR = Symbol("#u")

"The state vector of a when's condition (its argument `x`) as the change() memory reads it, after the lookups."
const _WHEN_CONDITION_STATES = Symbol("#x")

"""
`name = <state/param lookup>` bindings for the names a when callback reads, one per name, the
states read from the callback's state vector as it was before any binding
(`_WHEN_STATE_VECTOR`). A
name the table does not have is an inlined constant (a logic ResetMap[i] element) the
lowering emits as a literal, and gets none (a state/param index for it would KeyError),
unless it is a whole array of variables: then the vector of their values (MSL
GenerateRandomNumbers' when reads pre(state64), a discrete Integer[2]). A String or a data
structure (an external object: Buildings' borehole ExtendableArray) is a module-level
binding (createDataStructureAssignments), never a state or parameter slot.
"""
function _whenLookupBindings(names::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local u = _WHEN_STATE_VECTOR
  #= whether a lookup reads a state (`_whenLookup`) =#
  local readsStates::Base.RefValue{Bool} = Base.RefValue{Bool}(false)
  local distinct::Vector{String} = unique(names)
  local out::Vector{Expr} = Vector{Expr}(undef, length(distinct))
  local n::Int = 0
  for name in distinct
    local entry = get(simCode.stringToSimVarHT, name, nothing)
    if entry === nothing
      local keys = _scalarizedElementKeys(name, simCode)
      isempty(keys) && continue
      name in _WHEN_CALLBACK_LOCALS &&
        OMBackend.unsupported("a when reading the whole array $(name) (a name the event callback uses itself)", name)
      n += 1
      out[n] = Expr(:(=), Symbol(name), Expr(:vect, Any[_whenLookup(key, simCode, readsStates) for key in keys]...))
      continue
    end
    last(entry).varKind isa SC.STRING && OMBackend.envSwitch("OMBACKEND_WHEN_STRING_SKIP") && continue
    last(entry).varKind isa SC.DATA_STRUCTURE && continue
    n += 1
    out[n] = Expr(:(=), Symbol(name), _whenLookup(name, simCode, readsStates))
  end
  resize!(out, n)
  #= taken where a lookup reads it (a callback that reads no state may have no `x`) =#
  readsStates[] && pushfirst!(out, :($(u) = @isdefined($(u)) ? $(u) : x))
  return out
end

"""
The lookup of `key` in a when callback (`getIdxForLookupMTK`), a state's `getindex(x, i)` read from
`_WHEN_STATE_VECTOR` instead: `readsStates` is then set.
"""
function _whenLookup(key::String, simCode::SC.SIM_CODE, readsStates::Base.RefValue{Bool})::Union{Symbol, Expr}
  local e::Union{Symbol, Expr} = getIdxForLookupMTK(key, simCode)
  (e isa Expr && e.head === :call && e.args[1] === getindex && e.args[2] === :x) || return e
  readsStates[] = true
  return Expr(:call, getindex, _WHEN_STATE_VECTOR, e.args[3])
end

_isTimeCref(e::SC.Exp)::Bool = e isa SC.EXP_CREF && e.cref.sym === :time && isempty(e.cref.subs)

"""
The constant threshold of a `time <relop> c` relation, or nothing.
"""
function _timeThreshold(rel::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Vector{Float64}}
  (rel isa SC.RELATION && rel.op in (SC.OP_LESS, SC.OP_LESSEQ, SC.OP_GREATER, SC.OP_GREATEREQ)) || return nothing
  local thr = _isTimeCref(rel.exp1) ? rel.exp2 : _isTimeCref(rel.exp2) ? rel.exp1 : nothing
  thr === nothing && return nothing
  local v = SC.tryEvalNumeric(thr, simCode)
  return v === nothing ? nothing : Float64[v]
end

"""
The threshold of a `time >= thr` (or mirrored `thr <= time`) relation that reads a runtime
discrete variable, or nothing: a runtime-scheduled time event (the threshold is known once
the assigning when fires): no PresetTimeCallback, and a ContinuousCallback is unsafe
(simultaneous crossings of several such callbacks are tie-broken to a single applied
affect).
"""
function _discreteTimeEventThreshold(@nospecialize(cond::SC.Exp), simCode::SC.SIM_CODE)::Union{Nothing, SC.Exp}
  cond isa SC.RELATION || return nothing
  local thr = (_isTimeCref(cond.exp1) && cond.op in (SC.OP_GREATEREQ, SC.OP_GREATER)) ? cond.exp2 :
              (_isTimeCref(cond.exp2) && cond.op in (SC.OP_LESSEQ, SC.OP_LESS)) ? cond.exp1 : nothing
  thr === nothing && return nothing
  local hasDiscrete = false
  for k in SC.allCrefNames(thr)
    k == "time" && return nothing
    local entry = get(simCode.stringToSimVarHT, k, nothing)
    entry === nothing && return nothing
    if SC.isDiscrete(last(entry))
      hasDiscrete = true
    elseif !SC.isScalarParameter(last(entry))
      return nothing
    end
  end
  return hasDiscrete ? thr : nothing
end

"""
The threshold and the guard of an elsewhen condition `time >= thr` (`_discreteTimeEventThreshold`) or `g and time >=
thr` (either order), g discrete and without pre(), edge(), change(), sample(), initial() or terminal(): `(thr,
nothing)`, `(thr, g)`, or nothing.
"""
function _guardedTimeEventThreshold(@nospecialize(cond::SC.Exp), simCode::SC.SIM_CODE)::Union{Nothing, Tuple{SC.Exp, Union{Nothing, SC.Exp}}}
  local thr::Union{Nothing, SC.Exp} = _discreteTimeEventThreshold(cond, simCode)
  thr === nothing || return (thr, nothing)
  (cond isa SC.LBINARY && cond.op == SC.OP_AND) || return nothing
  for (rel, guard) in ((cond.exp2, cond.exp1), (cond.exp1, cond.exp2))
    local t::Union{Nothing, SC.Exp} = _discreteTimeEventThreshold(rel, simCode)
    t === nothing && continue
    isContinuousCondition(guard, simCode) && continue
    SC.anyExp(x -> x isa SC.PRE || any(f -> SC.isBuiltin(x, f), (:pre, :edge, :change, :sample, :initial, :terminal)),
              guard) && continue
    return (t, guard)
  end
  return nothing
end

"""
The thresholds of the relations `time >= thr` (`_discreteTimeEventThreshold`) in a when's condition: in its elements,
the operands of its and/or, and the arguments of its edge()/change(), into `out`.
"""
function _conditionTimeThresholds!(out::Vector{SC.Exp}, @nospecialize(cond::SC.Exp), simCode::SC.SIM_CODE)::Vector{SC.Exp}
  if cond isa SC.ARRAY_EXP
    for e in cond.elements
      _conditionTimeThresholds!(out, e, simCode)
    end
  elseif cond isa SC.LBINARY
    _conditionTimeThresholds!(out, cond.exp1, simCode)
    _conditionTimeThresholds!(out, cond.exp2, simCode)
  elseif (SC.isBuiltin(cond, :edge) || SC.isBuiltin(cond, :change)) && length(cond.args) == 1
    _conditionTimeThresholds!(out, cond.args[1], simCode)
  else
    local thr::Union{Nothing, SC.Exp} = _discreteTimeEventThreshold(cond, simCode)
    thr === nothing || push!(out, thr)
  end
  return out
end

"""
A time event at each threshold of a when's condition (`_conditionTimeThresholds!`) after now, with the values now:
pre() at the next event. CDL TrueFalseHold's `time >= pre(entryTimeTrue) + trueHoldDuration` held until the next step
past it, and none came where nothing else moved. `tables`: the lookup tables built here (the initialization's).
"""
function _conditionThresholdSchedule(thresholds::Vector{SC.Exp}, simCode::SC.SIM_CODE; tables::Bool = false)::Expr
  isempty(thresholds) && return :()
  local now::Vector{SC.Exp} = SC.Exp[SC.mapExp(x -> x isa SC.PRE ? SC.EXP_CREF(x.cref, x.ty) :
                                                    (SC.isBuiltin(x, :pre) && length(x.args) == 1) ? x.args[1] : x, thr)
                                     for thr in thresholds]
  local crefs::Vector{String} = unique!(String[c for thr in now for c in SC.allCrefNames(thr)])
  quote
    $(tables ? _lookupTables(:_affCache) : :())
    $(_whenLookupBindings(crefs, simCode)...)
    $([:(let _thr = Float64($(expToJuliaExpMTK(thr, simCode)))
           isfinite(_thr) && _thr > integrator.t && add_tstop!(integrator, _thr)
         end) for thr in now]...)
  end
end

"""
`change(p)` of a parameter or a literal never fires: no event, and it does not disqualify a
pure time-threshold chain.
"""
function _isConstChangeArg(a::SC.Exp, simCode::SC.SIM_CODE)::Bool
  a isa SC.NumberLiteral && return true
  a isa SC.EXP_CREF || return false
  local entry = get(simCode.stringToSimVarHT, SC.crefName(a.cref), nothing)
  return entry !== nothing && SC.isScalarParameter(last(entry))
end

"""
A synthesized table/time when-condition: an or-chain whose every leaf is `change(time
<relop> const)` (a time threshold) or `change(param)` (never fires). The threshold times (may
be none), or nothing for a condition with another trigger. Such whens fire AT the thresholds
(a PresetTimeCallback): a ContinuousCallback rootfinding on the spiky change() value never
detects the crossings (Digital.Sources.Table, time-driven sources).
"""
function _collectTimeThresholds(cond::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Vector{Float64}}
  if cond isa SC.LBINARY && cond.op === SC.OP_OR
    local l = _collectTimeThresholds(cond.exp1, simCode)
    local r = _collectTimeThresholds(cond.exp2, simCode)
    return (l === nothing || r === nothing) ? nothing : vcat(l, r)
  elseif SC.isBuiltin(cond, :change) && length(cond.args) == 1
    local thr = _timeThreshold(only(cond.args), simCode)
    thr === nothing || return thr
    return _isConstChangeArg(only(cond.args), simCode) ? Float64[] : nothing
  end
  return nothing
end

"""
The lookup tables of a callback, taken at its first call (`cache` a Ref of them): the system's, shared by its callbacks
(`sharedLookupTables`).
"""
function _lookupTables(cache::Symbol)::Expr
  quote
    local lookuptableStates
    local lookuptableParams
    if $(cache)[] === nothing
      (lookuptableStates, lookuptableParams) = OMBackend.CodeGeneration.sharedLookupTables(integrator.f)
      $(cache)[] = (lookuptableStates, lookuptableParams)
    else
      local cached = $(cache)[]
      lookuptableStates = cached[1]
      lookuptableParams = cached[2]
    end
  end
end

"""
An `elsewhen time >= thr` arm (thr reading a runtime discrete) as an edge-guarded
DiscreteCallback: ContinuousCallbacks are unsafe here, when several such arms cross zero at
the same instant the integrator applies only one and the rest never re-fire. `ewRefSym`
names a Ref shared with the parent when-branch holding the last consumed threshold: the
parent consumes the threshold when it fires at or past it (elsewhen exclusivity), and this
callback consumes it on firing so a level-true condition stays edge-only. `guard`: the discrete `g` of `g and
time >= thr`, read with the threshold; false, it releases a consumed threshold, so that its next rising edge past
the threshold fires.
"""
function _emitElsewhenThresholdTimeWhen(elseArm::SC.WHEN_EQUATION, simCode::SC.SIM_CODE, ewRefSym::Symbol,
                                        @nospecialize(thr::SC.Exp), @nospecialize(guard::Union{Nothing, SC.Exp} = nothing))::Expr
  ADD_CALLBACK()
  local callbacks = COUNT_CALLBACKS()
  local whenStmts = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(_elsewhenStmtLst(elseArm), simCode)
  end
  local thrCrefs = SC.allCrefNames(thr)
  local condCrefs = guard === nothing ? thrCrefs : unique!(vcat(thrCrefs, SC.allCrefNames(guard)))
  local affBindCrefs = vcat(_bodyReads(_elsewhenStmtLst(elseArm)), thrCrefs)
  local guardValue = guard === nothing ? true :
    :(OMBackend.CodeGeneration.boolValue($(expToJuliaBoolMTK(guard, simCode))))
  quote
    let _condCache = Ref{Any}(nothing), _affCache = Ref{Any}(nothing)
      global $(Symbol("condition$(callbacks)"))
      #= `_follow` as a discrete when's (no change()/edge() memory here). =#
      $(Symbol("condition$(callbacks)")) = (x, t, integrator, _follow::Bool = true) -> begin
        $(_lookupTables(:_condCache))
        $(_whenLookupBindings(condCrefs, simCode)...)
        local _thr = Float64($(expToJuliaExpMTK(thr, simCode)))
        local _g::Bool = $(guardValue)
        $(guard === nothing ? nothing : :(_g || ($(ewRefSym)[] = NaN)))
        t >= _thr && _thr != $(ewRefSym)[] && _g
      end
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator, $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)) -> begin
        local t = integrator.t
        local x = integrator.u
        OMBackend.CodeGeneration.whenTrace($("[CB-EW$(callbacks) affect] firing"), integrator.t, nothing)
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(affBindCrefs, simCode)...)
        $(ewRefSym)[] = Float64($(expToJuliaExpMTK(thr, simCode)))
        $(whenStmts...)
        OMBackend.CodeGeneration._autoDtReset!(integrator)
        add_tstop!(integrator, integrator.t + 1E-12)
      end
      #= The threshold the initialization gave (a `when initial()` arm, an initial algorithm) is scheduled at the
         start of a solve: the parent schedules only the thresholds its affect assigns. CDL TrueDelay with
         delayOnInit (`t_next = time + delayTime` at initial(), `elsewhen time >= pre(t_next)`) switched at the
         first step past it instead (G36 TrimAndRespond: at the sample tick 480 for 420). =#
      global $(Symbol("initialize$(callbacks)!"))
      $(Symbol("initialize$(callbacks)!")) = (x, t, integrator) -> begin
        $(_lookupTables(:_condCache))
        $(_whenLookupBindings(thrCrefs, simCode)...)
        local _thr = Float64($(expToJuliaExpMTK(thr, simCode)))
        _thr > t && add_tstop!(integrator, _thr)
        nothing
      end
    end
    #= A discrete when, run after its parent's (in the event iteration where the model has
       buffered relations). =#
    $(Symbol("cb$(callbacks)")) = OMBackend.CodeGeneration.discreteWhenCallback($(Symbol("condition$(callbacks)")),
                                                                              $(Symbol("affect$(callbacks)!")),
                                                                              $(Symbol("initialize$(callbacks)!"));
                                                                              reads = String[$(_whenReads(guard === nothing ? SC.Exp[thr] : SC.Exp[thr, guard], _elsewhenStmtLst(elseArm))...)],
                                                                              writes = String[$(_whenWrites(_elsewhenStmtLst(elseArm))...)])
    #= the arms after it, each a callback of its own =#
    $(elseArm.whenEquation.elsewhenPart === nothing ? nothing : eqToJulia(_elsewhenInner(elseArm.whenEquation.elsewhenPart), simCode))
  end
end

"""
A PresetTimeCallback for a table/time when: the (time-dependent) body at each threshold, so
a stepped output (a Digital Table) lands on its sample times.
"""
function _emitPresetTimeWhen(eq::SC.WHEN_EQUATION, simCode::SC.SIM_CODE, callbacks::Int, thresholds::Vector{Float64})::Expr
  local body = eq.whenEquation.body
  #= pre(v) from the state before the instant (instantPre): an earlier statement's new value is not pre(v). =#
  local whenStmts = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(body, simCode)
  end
  local times = sort(unique(filter(>(0.0), thresholds)))
  quote
    let _affCache = Ref{Any}(nothing)
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator) -> begin
        local $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)
        local t = integrator.t
        local x = integrator.u
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(_bodyReads(body), simCode)...)
        $(whenStmts...)
      end
    end
    $(Symbol("cb$(callbacks)")) = PresetTimeCallback($(times), $(Symbol("affect$(callbacks)!")))
  end
end

_isPreCref(e::SC.Exp)::Bool = e isa SC.PRE || SC.isBuiltin(e, :pre)

"""
`(time - S)/P` (or `time/P`): (S, P) as numbers, or nothing.
"""
function _timeOffsetOverPeriod(e::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Tuple{Float64, Float64}}
  (e isa SC.BINARY && e.op === SC.OP_DIV) || return nothing
  local p = SC.tryEvalNumeric(e.exp2, simCode)
  p === nothing && return nothing
  local num = e.exp1
  local s = if num isa SC.BINARY && num.op === SC.OP_SUB
    _isTimeCref(num.exp1) ? SC.tryEvalNumeric(num.exp2, simCode) : nothing
  else
    _isTimeCref(num) ? 0.0 : nothing
  end
  s === nothing && return nothing
  return (Float64(s), Float64(p))
end

"""
MSL 4.1's Pulse: `time >= (pre(count) + 1)*period + startTime`, a time event (4.0 had
`integer((time - startTime)/period) > pre(count)`). The threshold, affine in pre(count), at
counts 0, 1 and 2 gives (startTime, period), or nothing; the when must count it up by one
(`count = pre(count) + 1`: `t = pre(t) + dt` under `time >= pre(t)` is no such clock). As a
generic when the pulse lost the end of most periods: the relation `time < T_start +
T_width` jumped with T_start (the 4.0 path refreshes it, _collectIfCondRefresh).
"""
function _affinePreThreshold(thr::SC.Exp, simCode::SC.SIM_CODE, stmts::Vector{SC.Statement})::Union{Nothing, Tuple{Float64, Float64}}
  local name = Ref("")
  local f = Float64[]
  for k in 0:2
    local s = _substitutePre(thr, Float64(k), name)
    s === nothing && return nothing
    local v = SC.tryEvalNumeric(s, simCode)
    v === nothing && return nothing
    push!(f, v)
  end
  (isempty(name[]) || !_countsUpByOne(stmts, name[], simCode)) && return nothing
  local period = f[2] - f[1]
  (period > 0 && isapprox(f[3] - f[2], period; rtol = 1e-12)) || return nothing
  return (f[1] - period, period)
end

"""
Whether the statements assign `name = pre(name) + 1`.
"""
function _countsUpByOne(stmts::Vector{SC.Statement}, name::String, simCode::SC.SIM_CODE)::Bool
  for st in stmts
    (st isa SC.ASSIGN && SC.crefNameOf(st.left) == name) || continue
    local values = Float64[]
    for k in (0.0, 5.0)
      local own = Ref("")
      local s = _substitutePre(st.right, k, own)
      (s === nothing || own[] != name) && return false
      local v = SC.tryEvalNumeric(s, simCode)
      v === nothing && return false
      push!(values, v)
    end
    return values == [1.0, 6.0]
  end
  return false
end

"""
`e` with its pre(v), all of one v (its name into `name`), replaced by the literal k; nothing
for an expression other than arithmetic of references and literals.
"""
function _substitutePre(e::SC.Exp, k::Float64, name::Base.RefValue{String})::Union{Nothing, SC.Exp}
  if e isa SC.PRE
    local nm = SC.crefName(e.cref)
    (isempty(name[]) || name[] == nm) || return nothing
    name[] = nm
    return SC.RCONST(k)
  elseif e isa SC.BINARY
    local a = _substitutePre(e.exp1, k, name)
    local b = a === nothing ? nothing : _substitutePre(e.exp2, k, name)
    return b === nothing ? nothing : SC.BINARY(a, e.op, b)
  elseif e isa SC.UNARY
    local a = _substitutePre(e.exp, k, name)
    return a === nothing ? nothing : SC.UNARY(e.op, a)
  elseif e isa SC.CAST
    local a = _substitutePre(e.exp, k, name)
    return a === nothing ? nothing : SC.CAST(e.ty, a)
  end
  return e isa Union{SC.EXP_CREF, SC.RCONST, SC.ICONST} ? e : nothing
end

"""
The Modelica Source.Pulse / SignalSource periodic when-condition
`integer((time - startTime)/period) <relop> pre(counter)` (or MSL 4.1's
`_affinePreThreshold`): (startTime, period), or nothing. A periodic clock: it fires AT
t = startTime + n*period (a PeriodicCallback). A ContinuousCallback rootfinding on the
staircase `integer(...) > pre(count)`, a piecewise-constant 0/1, cannot reliably catch it:
the pulse counter and T_start froze (Blocks.Sources.Pulse, the machines driven by it).
"""
function _pulsePeriodicSpec(cond::SC.Exp, simCode::SC.SIM_CODE, stmts::Vector{SC.Statement})::Union{Nothing, Tuple{Float64, Float64}}
  (cond isa SC.RELATION && cond.op in (SC.OP_GREATER, SC.OP_GREATEREQ)) || return nothing
  _isTimeCref(cond.exp1) && return _affinePreThreshold(cond.exp2, simCode, stmts)
  _isPreCref(cond.exp2) || return nothing
  (SC.isBuiltin(cond.exp1, :integer) && length(cond.exp1.args) == 1) || return nothing
  return _timeOffsetOverPeriod(only(cond.exp1.args), simCode)
end

"""
An if-condition that reads a discrete a periodic when updates (the Pulse `time < T_start +
T_width`, T_start set at each period boundary) cannot be refreshed by its own MTK continuous
callback: when T_start jumps the zero-crossing expression jumps across 0 with no smooth
crossing for the rootfinder to catch. For each if-condition that reads a variable the when
body writes, the assignment that re-derives its `ifCondNI` discrete parameter from the
(now-current) condition value (the naming of createIfEquations: `ifCond<sortIndex><branch>`).
"""
function _collectIfCondRefresh(writtenLHS::OrderedSet{String}, simCode::SC.SIM_CODE)::Tuple{Vector{String}, Vector{Expr}}
  local refreshCrefs = String[]
  local assigns = Expr[]
  isempty(simCode.ifEquations) && return (refreshCrefs, assigns)
  for (identifier, ifEq) in enumerate(_sortedIfEquations(simCode))
    for (i, branch) in enumerate(ifEq.branches)
      branch.identifier == -1 && continue
      local cCrefs = SC.allCrefNames(branch.condition)
      any(in(writtenLHS), cCrefs) || continue
      append!(refreshCrefs, cCrefs)
      local nameSym = Symbol("ifCond$(identifier)$(i)")
      push!(assigns, quote
        let _pidx = get(lookuptableParams, $(QuoteNode(nameSym)), nothing)
          if _pidx !== nothing
            integrator.p[_pidx] = (OMBackend.CodeGeneration.boolValue($(expToJuliaBoolMTK(branch.condition, simCode))) ? 1.0 : 0.0)
          end
        end
      end)
    end
  end
  return (refreshCrefs, assigns)
end

"""
Companion to _collectIfCondRefresh for discrete-Boolean whens: one whose condition reads a
discrete the periodic body writes (BooleanPulse `y = time >= pulseStart and time <
pulseStart + Twidth`, pulseStart re-sampled each period) is lowered to MTK continuous
callbacks that cannot catch the discontinuous threshold jump. Its body runs again in the
periodic callback, from the now-current threshold. A discrete cluster needs none: the event
iteration after the step sees its relation on the written discrete flip (exact, no
hysteresis) and solves the cluster again with the algebraic unknowns. The refresh names
(bound again from the updated state) and the body statements.
"""
function _collectDiscreteBoolWhenRefresh(writtenLHS::OrderedSet{String}, simCode::SC.SIM_CODE)::Tuple{Vector{String}, Vector{Expr}}
  local refreshCrefs = String[]
  local refreshStmts = Expr[]
  local clusters = _usesDiscreteClusters(simCode)
  for weq in simCode.whenEquations
    _extractChangeRelations(weq.whenEquation.condition, simCode) === nothing && continue
    clusters && _gatherClusterAssigns(weq, simCode) !== nothing && continue
    local condCrefs = SC.allCrefNames(weq.whenEquation.condition)
    any(in(writtenLHS), condCrefs) || continue
    #= pre(v) from the periodic affect's snapshot (the values before the tick). =#
    append!(refreshStmts, Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
      createWhenStatementsMTK(weq.whenEquation.body, simCode)
    end)
    append!(refreshCrefs, condCrefs)
    for st in weq.whenEquation.body
      st isa SC.ASSIGN && append!(refreshCrefs, SC.allCrefNames(st.right))
    end
  end
  return (refreshCrefs, refreshStmts)
end

"""
A PeriodicCallback for a Pulse-style periodic when: the body at the
`integer((time-startTime)/period)` increments, t = startTime + n*period for the n in
(tspan[1], stopTime]. `_firstEdge` is the first such instant after the generation's start
`SC.BUILD_START_TIME[]` (Modelica's `integer` is floor), less that start: in (0, period], a
valid non-negative phase (PeriodicCallback counts it from the solve's start; _startTimeGuard
refuses another start). A bare `phase =
mod(startTime, period)` with `initial_affect = false` dropped the first edge whenever
startTime < 0 (-0.035), shifting the whole pulse train by one period.
"""
function _emitPulsePeriodicWhen(eq::SC.WHEN_EQUATION, simCode::SC.SIM_CODE, callbacks::Int, startTime::Float64, period::Float64)::Expr
  local body = eq.whenEquation.body
  local t0::Float64 = SC.BUILD_START_TIME[]
  local _firstEdge::Float64 = startTime + (floor((t0 - startTime) / period) + 1.0) * period - t0
  #= pre(v) from the state before the instant (instantPre), as the periodic sample() path. =#
  local whenStmts = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(body, simCode)
  end
  local (refreshCrefs, refreshAssigns) = _collectIfCondRefresh(_bodyWrites(body), simCode)
  quote
    let _affCache = Ref{Any}(nothing)
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator) -> begin
        OMBackend.CodeGeneration._isPeriodicTick(integrator, $(_firstEdge), $(period)) || return nothing
        local $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)
        local t = integrator.t
        local x = integrator.u
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(_bodyReads(body), simCode)...)
        $(whenStmts...)
        #= Re-derive if-conditions that read the discretes just written. =#
        $(_whenLookupBindings(refreshCrefs, simCode)...)
        $(refreshAssigns...)
      end
    end
    #= Fire AT the first edge (phase in (0, period], non-negative) then every period. t0 is never
       an edge: the when fires only when the integer ratio increases, and an initial_affect body
       run would overwrite the init-algorithm phase (T_start := 0) of negative-startTime sources. =#
    $(Symbol("cb$(callbacks)")) = PeriodicCallback($(Symbol("affect$(callbacks)!")), $(period);
                                                   phase = $(_firstEdge), initial_affect = false,
                                                   final_affect = true)
  end
end

const _RELATION_WHEN_EXCLUDED_CALLS = (:edge, :change, :sample, :initial, :terminal, :der, :pre,
                                       :delay, :noEvent, :smooth, :reinit)

"""
Whether `e` is one of the operators above, a delay, pre() or der(): an operand of a when on a relation calls none of
them, nor does a continuous when's compiled condition (`_compiledConditionNames`).
"""
_excludedFromRelationWhen(e::SC.Exp)::Bool = e isa Union{SC.PRE, SC.DER} || _isDelayCall(e) ||
  (e isa SC.CALL && e.kind === SC.CALL_BUILTIN && e.name in _RELATION_WHEN_EXCLUDED_CALLS)

"""
A when condition that is one relation `a op b` (op one of < <= > >=) whose operands call
none of the operators above (nor a delay, pre(), der()): (a, b, isLess, strict), or
nothing.
"""
function _singleRelationWhen(cond::SC.Exp)::Union{Nothing, Tuple{SC.Exp, SC.Exp, Bool, Bool}}
  (cond isa SC.RELATION && cond.op in (SC.OP_LESS, SC.OP_LESSEQ, SC.OP_GREATER, SC.OP_GREATEREQ)) || return nothing
  (SC.anyExp(_excludedFromRelationWhen, cond.exp1) || SC.anyExp(_excludedFromRelationWhen, cond.exp2)) && return nothing
  return (cond.exp1, cond.exp2, cond.op in (SC.OP_LESS, SC.OP_LESSEQ), cond.op in (SC.OP_LESS, SC.OP_GREATER))
end

"""
A when-equation on one relation (relationRefresh.jl relationWhenCallback): the relation is
buffered, set literally at the start, with a hysteresis, and the body runs only when it
becomes true. `zc` is `a - b` for < and <=, `b - a` for > and >=, so the relation is true
when zc < 0 (or <= 0).
"""
function _emitRelationWhen(eq::SC.WHEN_EQUATION, simCode::SC.SIM_CODE, callbacks::Int, rel::Tuple{SC.Exp, SC.Exp, Bool, Bool})::Expr
  local body = eq.whenEquation.body
  local (e1, e2, isLess, strict) = rel
  local zc = isLess ? SC.BINARY(e1, SC.OP_SUB, e2) : SC.BINARY(e2, SC.OP_SUB, e1)
  local reads::Vector{String} = SC.allCrefNames(SC.BINARY(e1, SC.OP_SUB, e2))     # each name once
  local names::Vector{String} = Vector{String}(undef, length(reads))
  local k::Int = 0
  for n in reads
    n == "time" && continue
    local entry = get(simCode.stringToSimVarHT, n, nothing)
    (entry === nothing || last(entry).varKind isa SC.STRING) && continue
    k += 1
    names[k] = n
  end
  resize!(names, k)
  local args = Symbol[Symbol(n) for n in names]
  #= The body runs in the event iteration: pre(v) from the sweep's snapshot. =#
  local whenStmts = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(body, simCode)
  end
  quote
    $(Symbol("cb$(callbacks)")) = let _affCache = Ref{Any}(nothing)
      local _eval = OMBackend.CodeGeneration.eventFunction(
        $(QuoteNode(:((t, $(args...)) -> (Float64($(expToJuliaExpMTK(zc, simCode))),
                                          1.0 + max(abs(Float64($(expToJuliaExpMTK(e1, simCode)))),
                                                    abs(Float64($(expToJuliaExpMTK(e2, simCode))))))))),
        @__MODULE__)
      local _body! = (integrator, $(MTK_CodeGenerationUtil.PRE_SNAPSHOT)) -> begin
        local t = integrator.t
        local x = integrator.u
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(_bodyReads(body), simCode)...)
        $(whenStmts...)
        nothing
      end
      OMBackend.CodeGeneration.relationWhenCallback($(names), _eval, $(strict), _body!)
    end
  end
end

"""
Whether the time is a tick of a PeriodicCallback, t0 + phase + k*period. With final_affect
the callback also runs when the integration ends: a tick there runs (omc samples at the stop
time too: n(1) = 6 for ticks at 0.5, ..., 1.0; the callback left out the final time), any
other end not.
"""
function _isPeriodicTick(integrator, phase::Real, period::Real)::Bool
  local n = (integrator.t - first(integrator.sol.prob.tspan) - phase) / period
  return n >= -1e-9 && abs(n - round(n)) <= 1e-9 * max(1.0, abs(n))
end

"""
Whether `t` is a tick of sample(start, interval): start + k*interval, k = 0, 1, ...
"""
function _isSampleInstant(t::Real, start::Real, interval::Real)::Bool
  local n = (t - start) / interval
  return n >= -1e-9 && abs(n - round(n)) <= 1e-9 * max(1.0, abs(n))
end

"""
The conjuncts of `e` (`a and b and c`: a, b, c).
"""
function _conjuncts!(out::Vector{SC.Exp}, @nospecialize(e::SC.Exp))::Vector{SC.Exp}
  (e isa SC.LBINARY && e.op === SC.OP_AND) || return push!(out, e)
  _conjuncts!(out, e.exp1)
  return _conjuncts!(out, e.exp2)
end

"""
`(sample call, guard)` of a when condition that is `sample(...)` or a conjunction with
exactly one sample() conjunct (the guard: the other conjuncts, or nothing); `(nothing,
nothing)` otherwise.
"""
function _splitSampleCondition(@nospecialize(cond::SC.Exp))::Tuple{Union{Nothing, SC.CALL}, Union{Nothing, SC.Exp}}
  local conjuncts = _conjuncts!(SC.Exp[], cond)
  local isSample = e::SC.Exp -> SC.isBuiltin(e, :sample)
  local samples = filter(isSample, conjuncts)
  length(samples) == 1 || return (nothing, nothing)
  local rest = filter(!isSample, conjuncts)
  any(_containsSampleCall, rest) && return (nothing, nothing)
  isempty(rest) && return (only(samples), nothing)
  return (only(samples), foldl((a, b) -> SC.LBINARY(a, SC.OP_AND, b), rest))
end

"""
The sample() calls of a condition that is only sample()s or-ed (more than one), or nothing.
"""
function _sampleDisjuncts(@nospecialize(cond::SC.Exp))::Union{Vector{SC.CALL}, Nothing}
  local out::Vector{SC.CALL} = SC.CALL[]
  return (_sampleDisjuncts!(out, cond) && length(out) > 1) ? out : nothing
end

"The sample() calls of the disjunction `e` onto `out`: false at the first operand that is no sample() call."
function _sampleDisjuncts!(out::Vector{SC.CALL}, @nospecialize(e::SC.Exp))::Bool
  (e isa SC.LBINARY && e.op === SC.OP_OR) && return _sampleDisjuncts!(out, e.exp1) && _sampleDisjuncts!(out, e.exp2)
  SC.isBuiltin(e, :sample) || return false
  push!(out, e)
  return true
end

"""
`(sample calls, the other disjuncts or-ed)` of a condition that or-s sample()s with other
triggers, none of them under a sample() (Buildings' occupant lighting: `when {occ,
sampleTrigger}`, edge(occ) or sample(t0, samplePeriod)), or nothing.
"""
function _sampleOrOthers(@nospecialize(cond::SC.Exp))::Union{Tuple{Vector{SC.CALL}, SC.Exp}, Nothing}
  local samples::Vector{SC.CALL} = SC.CALL[]
  local others::Vector{SC.Exp} = SC.Exp[]
  _sampleOrOthers!(samples, others, cond)
  (isempty(samples) || isempty(others) || any(_containsSampleCall, others)) && return nothing
  return (samples, foldl((a, b) -> SC.LBINARY(a, SC.OP_OR, b), others))
end

"The operands of the disjunction `e`: its sample() calls onto `samples`, the others onto `others`."
function _sampleOrOthers!(samples::Vector{SC.CALL}, others::Vector{SC.Exp}, @nospecialize(e::SC.Exp))::Nothing
  if e isa SC.LBINARY && e.op === SC.OP_OR
    _sampleOrOthers!(samples, others, e.exp1)
    _sampleOrOthers!(samples, others, e.exp2)
  elseif SC.isBuiltin(e, :sample)
    push!(samples, e)
  else
    push!(others, e)
  end
  return nothing
end

"""
The ticks of the sample()s of a when that or-s them with other triggers (`clocks`:
(interval, phase, a tick at the initial time) each). A tick marks its instant in `tickAt`:
the event iteration, which runs after the instant's other ticks, then runs the when once
(`affect!` takes the tick). At the start of a solve no iteration follows: there the tick runs
`affect!` itself. The end of a solve is a tick only where a clock ticks.
"""
function _sampleTickCallback(tickAt::Base.RefValue{Float64}, affect!::Function, clocks::Vector)
  local ticks = map(clocks) do (dt, phase, initialTick)
    local tick! = integrator -> begin
      _isPeriodicTick(integrator, phase, dt) || return nothing
      tickAt[] = integrator.t
      integrator.t == first(integrator.sol.prob.tspan) && affect!(integrator)
      return nothing
    end
    DiffEqCallbacks.PeriodicCallback(tick!, dt; phase = phase, initial_affect = initialTick, final_affect = true,
                                     save_positions = (false, false))
  end
  return _joinCallbacks(ticks...)
end

"""
(interval, phase, a tick at the initial time) of `sample(start, interval)`. The ticks are
start + i*interval, i = 0, 1, ...: the phase is the first one from the initial time, the
generation's start `SC.BUILD_START_TIME[]` (PeriodicCallback counts it from the solve's start;
_startTimeGuard refuses another start). A start not known here is refused (generated code
cannot read the parameters at module level); an earlier one ticks from its first tick after the
initial time (from 0, sample(-0.15, 0.25) at 0.1, not 0.25). A tick at the initial time is
taken too, after the initialization (omc, Dymola: MSL RealFFT1's `when sample(0, Ts)` samples
y(0) into its FFT buffer).
"""
function _sampleClock(sampleCall::SC.CALL, simCode::SC.SIM_CODE)::Tuple{Any, Float64, Bool}
  local (start, interval) = (sampleCall.args[1], sampleCall.args[2])
  local intervalValue = SC.tryEvalNumeric(interval, simCode)
  local dtExpr = intervalValue === nothing ? expToJuliaExp(interval, simCode) : intervalValue
  local startValue = SC.tryEvalNumeric(start, simCode)
  #= one an initial algorithm assigns (CDL's samplers and pulses: t0) =#
  startValue === nothing && (startValue = SC.valueAtBuildStart(start, simCode))
  startValue === nothing && unsupported("a sample() start not known at the build", start)
  local firstTick::Float64 = startValue - SC.BUILD_START_TIME[]
  if firstTick < 0
    intervalValue === nothing && unsupported("a negative sample() start with an interval not known at the build", sampleCall)
    firstTick += ceil(-firstTick / intervalValue) * intervalValue
    #= Rounding: sample(-0.9, 0.3) gave -1.1e-16, a negative phase (an ArgumentError) and no tick at 0. =#
    abs(firstTick) <= 8 * eps(max(1.0, abs(intervalValue))) && (firstTick = 0.0)
    firstTick = max(0.0, firstTick)
  end
  return (dtExpr, firstTick, iszero(firstTick))
end

_containsSampleCall(@nospecialize(e::SC.Exp))::Bool = _containsCallTo(e, :sample)
_containsCallTo(@nospecialize(e::SC.Exp), name::Symbol)::Bool = SC.anyExp(x -> SC.isBuiltin(x, name), e)

"""
    eqToJulia(eq, simCode)

The callback of a when-equation: by its condition, a PresetTimeCallback (a table/time when), a
PeriodicCallback (a sample() clock, alone or and-ed with a guard, or-ed with others; a Pulse's
`integer((time - startTime)/period) > pre(count)`), a buffered relation (one relation, MLS
8.5), a ContinuousCallback (a continuous condition), else a discrete callback of the event
iteration; an elsewhen arm a callback of its own.
"""
function eqToJulia(eq::SC.WHEN_EQUATION, simCode::SC.SIM_CODE)::Expr
  local wEq = eq.whenEquation
  local condition = wEq.condition
  local cond = transformToZeroCrossingCondition(condition)
  ADD_CALLBACK()
  local callbacks = COUNT_CALLBACKS()
  #= sample(start, interval), alone or and-ed with a guard (MSL PartialNoise: `when
     generateNoise and sample(startTime, samplePeriod)`): periodic, the guard read at each tick. =#
  local (sampleCall, sampleGuard) = _splitSampleCondition(condition)
  #= or-ed sample()s alone (CDL's Boolean and Integer TimeTable: `when {sample(t0 + timeStamps[1],
     period), sample(t0 + timeStamps[2], period), ...}`): a clock each, one body. =#
  local sampleCalls = sampleCall !== nothing ? SC.CALL[sampleCall] : _sampleDisjuncts(condition)
  #= sample()s or-ed with other triggers (Buildings' occupant lighting: `when {occ,
     sampleTrigger}`): a when on the others or a tick of theirs (_sampleTickCallback), on a
     discrete condition. =#
  local tickCalls = nothing
  if sampleCalls === nothing
    local mixed = _sampleOrOthers(condition)
    if mixed !== nothing
      (tickCalls, condition) = mixed
      cond = transformToZeroCrossingCondition(condition)
    end
  end
  #= Lowered elsewhere: a sample() alone or and-ed with a guard, terminal() alone (after the
     solve). Not in MSL 3.2.3; sample() read false, terminal() undefined: never fired. =#
  sampleCalls === nothing && _containsSampleCall(condition) &&
    unsupported("sample() under not, and-ed with another sample(), or and-ed within an or, in a when-condition", condition)
  _containsCallTo(condition, :terminal) && !SC.isBuiltin(condition, :terminal) &&
    unsupported("terminal() with another trigger in a when-condition", condition)
  local isPeriodic = sampleCalls !== nothing
  local isContinuousCond = isContinuousCondition(condition, simCode)
  tickCalls !== nothing && isContinuousCond &&
    unsupported("sample() or-ed with a continuous-time condition in a when-condition", condition)
  #= Table / time-driven sources: a when whose condition is purely change(time>=c) thresholds
     fires AT those times (PresetTimeCallback). =#
  if !isPeriodic && tickCalls === nothing
    local thresholds = _collectTimeThresholds(condition, simCode)
    (thresholds !== nothing && !isempty(thresholds)) && return _emitPresetTimeWhen(eq, simCode, callbacks, thresholds)
    #= Source.Pulse periodic clock `integer((time-startTime)/period) > pre(count)`: fire AT the
       period boundaries (PeriodicCallback). =#
    local pulse = _pulsePeriodicSpec(condition, simCode, wEq.body)
    (pulse !== nothing && pulse[2] > 0.0) && return _emitPulsePeriodicWhen(eq, simCode, callbacks, pulse[1], pulse[2])
  end
  #= A when on one relation: buffered relation with a hysteresis (MLS 8.5). =#
  if isContinuousCond && !isPeriodic && wEq.elsewhenPart === nothing
    local rel = _singleRelationWhen(condition)
    rel === nothing || return _emitRelationWhen(eq, simCode, callbacks, rel)
  end
  #= A `sample(start, period)` is a periodic clock even when its interval is a parameter,
     which isContinuousCondition flags as continuous: all samples on the periodic branch. =#
  if isContinuousCond && !isPeriodic
    local elsePart = _elsewhenInner(wEq.elsewhenPart)
    local isElseIf = elsePart !== nothing && cond == transformToZeroCrossingCondition(_elsewhenCondition(elsePart))
    if isElseIf
      return _continuousWhenElseWhen(eq, elsePart, cond, simCode, callbacks)
    end
    return _continuousWhen(eq, cond, simCode, callbacks)
  elseif isPeriodic
    return _periodicWhen(eq, sampleCalls, sampleGuard, simCode, callbacks)
  end
  return _discreteWhen(eq, condition, cond, tickCalls, simCode, callbacks)
end

"""
The names a continuous when's crossing function `cond` reads (not time), for its compiled condition (WhenCondition):
each a variable or a parameter of the model, none a String or a data structure, and `cond` calls none of the
operators a when on a relation excludes (`_excludedFromRelationWhen`). A name the model does not have is an inlined
constant the lowering emits as a literal (`_whenLookupBindings`). Nothing otherwise (a whole array of variables): the
condition is a closure of the model's module.
"""
function _compiledConditionNames(cond::SC.Exp, simCode::SC.SIM_CODE)::Union{Nothing, Vector{String}}
  SC.anyExp(_excludedFromRelationWhen, cond) && return nothing
  local reads::Vector{String} = SC.allCrefNames(cond)     # each name once
  local names::Vector{String} = Vector{String}(undef, length(reads))
  local k::Int = 0
  for n in reads
    n == "time" && continue
    local entry = get(simCode.stringToSimVarHT, n, nothing)
    if entry === nothing
      isempty(_scalarizedElementKeys(n, simCode)) || return nothing
      continue
    end
    last(entry).varKind isa Union{SC.STRING, SC.DATA_STRUCTURE} && return nothing
    k += 1
    names[k] = n
  end
  return resize!(names, k)
end

"""
The condition function of a continuous when's ContinuousCallback, its zero crossing `cond`
lowered with the variables looked up (MTK may reorder the unknowns: an index of the
variables' order is wrong after structural_simplify). Where none of the names is a state or
a parameter `noTrigger` (the condition cannot be evaluated). With `withParameters`, a
condition `_compiledConditionNames` accepts is compiled (WhenCondition, its values read by
the system's value functions).
"""
function _continuousWhenCondition(cond::SC.Exp, simCode::SC.SIM_CODE, callbacks::Int; withParameters::Bool)::Expr
  local compiledNames = withParameters ? _compiledConditionNames(cond, simCode) : nothing
  if compiledNames !== nothing
    local args = Symbol[Symbol(n) for n in compiledNames]
    return quote
      global $(Symbol("condition$(callbacks)"))
      $(Symbol("condition$(callbacks)")) = OMBackend.CodeGeneration.WhenCondition($(compiledNames),
        OMBackend.CodeGeneration.eventFunction($(QuoteNode(:((t, $(args...)) -> $(expToJuliaExpMTK(cond, simCode))))),
                                               @__MODULE__))
    end
  end
  local names = filter!(!=("time"), SC.allCrefNames(cond))
  local xs = Symbol[Symbol(n) for n in names]
  local unresolved = withParameters ?
    :(!isempty(xs) && all(isnothing, indices) && all(isnothing, indexin(xs, params))) :
    :(!isempty(xs) && all(isnothing, indices))
  quote
    let _condCache = Ref{Any}(nothing), _condUnmapped = Ref{Bool}(false)
      global $(Symbol("condition$(callbacks)"))
      $(Symbol("condition$(callbacks)")) = (x, t, integrator) -> begin
        local lookuptableStates
        local lookuptableParams
        #= no state or parameter mapping, found at the first evaluation (it does not change in a run) =#
        _condUnmapped[] && return 1.0
        if _condCache[] === nothing
          local xs = $(xs)
          local indices = indexin(xs, OMBackend.CodeGeneration.getStatesAsSymbols(integrator.f))
          local params = OMBackend.CodeGeneration.getParametersAsSymbols(integrator.f)
          if $(unresolved)
            OMBackend.CodeGeneration.whenTrace($("[CB-CC$(callbacks) cond] no trigger (no state/param mapping)"), t, xs)
            _condUnmapped[] = true
            return 1.0
          end
          lookuptableStates = isempty(xs) ? Dict{Symbol, Union{Nothing, Int}}() : Dict(xs .=> indices)
          lookuptableParams = OMBackend.CodeGeneration.sharedLookupTables(integrator.f)[2]
          _condCache[] = (lookuptableStates, lookuptableParams)
        else
          local cached = _condCache[]
          lookuptableStates = cached[1]
          lookuptableParams = cached[2]
        end
        $(_whenLookupBindings(SC.allCrefNames(cond), simCode)...)
        local _result = $(expToJuliaExpMTK(cond, simCode))
        OMBackend.CodeGeneration.whenTrace($("[CB-CC$(callbacks) cond] eval"), t, _result)
        _result
      end
    end
  end
end

"""
A continuous when and its elsewhen of the same zero crossing: one ContinuousCallback whose
affect runs the arm the condition selects. pre(v) from the state before the instant
(instantPre): an earlier statement's new value is not pre(v).
"""
function _continuousWhenElseWhen(eq::SC.WHEN_EQUATION, elsePart::SC.WHEN_EQUATION, cond::SC.Exp, simCode::SC.SIM_CODE, callbacks::Int)::Expr
  local wEq = eq.whenEquation
  local (thenStatements, elseStatements) = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    (createWhenStatementsMTK(wEq.body, simCode), createWhenStatementsMTK(_elsewhenStmtLst(elsePart), simCode))
  end
  local reads = vcat(SC.allCrefNames(wEq.condition), _bodyReads(wEq.body), _bodyReads(_elsewhenStmtLst(elsePart)))
  quote
    $(_continuousWhenCondition(cond, simCode, callbacks; withParameters = false))
    let _affCache = Ref{Any}(nothing)
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator) -> begin
        local $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)
        local t = integrator.t + integrator.dt
        local x = integrator.u
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(reads, simCode)...)
        if integrator.dt == 0.0
          @error "integrator.dt was zero. Aborting."
          fail()
        end
        if OMBackend.CodeGeneration.boolValue($(expToJuliaBoolMTK(wEq.condition, simCode)))
          $(thenStatements...)
          add_tstop!(integrator, integrator.t + 1E-12) #=TODO: Some small number for now=#
        else
          $(elseStatements...)
          add_tstop!(integrator, integrator.t + 1E-12) #=TODO: Some small number for now=#
        end
      end
    end
    $(Symbol("cb$(callbacks)")) = ContinuousCallback($(Symbol("condition$(callbacks)")),
                                                     $(Symbol("affect$(callbacks)!")),
                                                     rootfind = ModelingToolkit.SciMLBase.RightRootFind,
                                                     save_positions=(true, true),
                                                     affect_neg! = $(Symbol("affect$(callbacks)!")))
  end
end

"""
A continuous when: a ContinuousCallback on its zero crossing. pre(v) from the state before
the instant (instantPre): `b = not pre(c); k = if pre(c) ...` with c = b read b's new value
(k = 20, OpenModelica 10). RightRootFind: the event lands just past the root, where the
condition has changed sign; from the left of it the next step finds the same crossing
again (DiffEqBase 7 no longer suppresses that repeat: ElseWhenBasic looped at x = 0.3 until
MaxIters). No `affect_neg!`: transformToZeroCrossingCondition encodes the direction
(positive to negative triggers); `affect_neg! = affect!` double-fired on each oscillation
(the bouncing ball's reinit at the down- and the up-crossing: Zeno, maxiters).
"""
function _continuousWhen(eq::SC.WHEN_EQUATION, cond::SC.Exp, simCode::SC.SIM_CODE, callbacks::Int)::Expr
  local wEq = eq.whenEquation
  local whenStatements = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(wEq.body, simCode)
  end
  if wEq.elsewhenPart !== nothing
    #= AUDIT (ombackend-bug-audit-2026-06-05 #11): a continuous when/elsewhen whose arm
       conditions differ is lowered to independent ContinuousCallbacks (the recursion below), no
       shared per-instant exclusivity guard: elsewhen ordering holds for non-simultaneous events
       but NOT when both arm conditions cross zero at the same instant (both bodies execute,
       last-writer-wins on a shared discrete). A shared fired-at-instant guard threaded
       through the recursion is the proper fix. =#
    @warn "[CodeGen: continuous when/elsewhen] $(simCode.name): continuous `when`/`elsewhen` with distinct arm conditions is lowered to independent ContinuousCallbacks; elsewhen mutual-exclusion is NOT enforced when both arm conditions cross zero at the same instant (simultaneous-event edge case). See ombackend-bug-audit-2026-06-05 #11."
  end
  quote
    $(_continuousWhenCondition(cond, simCode, callbacks; withParameters = true))
    let _affCache = Ref{Any}(nothing)
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator) -> begin
        local $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)
        local t = integrator.t + integrator.dt
        local x = integrator.u
        OMBackend.CodeGeneration.whenTrace($("[CB-CC$(callbacks) affect] firing"), integrator.t, nothing)
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(_bodyReads(wEq.body), simCode)...)
        if integrator.dt == 0.0
          @error "integrator.dt was zero. Aborting."
          fail()
        end
        $(whenStatements...)
        OMBackend.CodeGeneration.whenTrace($("[CB-CC$(callbacks) affect] done"), integrator.t, integrator.u)
      end
    end
    $(Symbol("cb$(callbacks)")) = ContinuousCallback($(Symbol("condition$(callbacks)")),
                                                     $(Symbol("affect$(callbacks)!")),
                                                     rootfind = ModelingToolkit.SciMLBase.RightRootFind, save_positions=(true, true))
    $(wEq.elsewhenPart === nothing ? nothing : eqToJulia(_elsewhenInner(wEq.elsewhenPart), simCode))
  end
end

"""
Whether a sample when's body can run again at its instant (relationRefresh.jl `_tickRan!`): assignments only (to a
variable, or a call's outputs to variables: Buildings GroundTemperatureResponse's `(curCel, QAggShi_flow) =
shiftAggregationCells(..., QAgg_flow, ...)` read the QAgg_flow of the tick before), none reading what the body
assigns outside pre() before the body assigns it (an algorithm's `n := n + 1` would count twice; its
`derDelTBor0 := (delTBor0 - delTBor) / tLoaAgg` after `delTBor0 := ...` reads the new value again), no impure
call (a new value at each run), and no other when-equation assigns its variables. Names are compared by overlap
(`_namesOverlap`): a whole array `buf` read and its elements `buf[1]`, ... written are the same variable.
"""
function _rerunnableTick(body::Vector{SC.Statement}, simCode::SC.SIM_CODE)::Bool
  all(_rerunnableAssign, body) || return false
  any(s -> SC.anyExp(_isImpureCall, (s::SC.ASSIGN).right), body) && return false
  local writes::OrderedSet{String} = _bodyWrites(body)
  isempty(writes) && return false
  local assigned = Set{String}()
  for s::SC.Statement in body
    for r::String in _whenReads(SC.Exp[], SC.Statement[s])
      #= a read of what the body writes, not all of it assigned before it =#
      any(w -> _namesOverlap(r, w), writes) && !any(a -> r == a || _isPartOf(r, a), assigned) && return false
    end
    union!(assigned, SC.allCrefNames((s::SC.ASSIGN).left))
  end
  local others::Vector{OrderedSet{String}} =
    OrderedSet{String}[_whenAssigns!(OrderedSet{String}(), w.whenEquation) for w::SC.WHEN_EQUATION in simCode.whenEquations]
  return all(w -> count(ns -> any(n -> _namesOverlap(n, w), ns), others) <= 1, writes)
end

"An assignment to a variable, or of a call's outputs to variables (not records: their fields are written), arrays of them or `_`."
_rerunnableAssign(s::SC.Statement)::Bool =
  s isa SC.ASSIGN && (s.left isa SC.EXP_CREF || (s.left isa SC.TUPLE && all(_tupleTarget, s.left.elements)))
_tupleTarget(@nospecialize(e::SC.Exp))::Bool =
  e isa SC.WILD || _plainCref(e) || (e isa SC.ARRAY_EXP && all(_plainCref, e.elements))
_plainCref(@nospecialize(e::SC.Exp))::Bool = e isa SC.EXP_CREF && !(SC.scalarType(e.ty) isa SC.TYPE_COMPLEX)

_isImpureCall(@nospecialize(e::SC.Exp))::Bool = e isa SC.CALL && e.kind === SC.CALL_IMPURE_FUNCTION

"Whether `a` and `b` name the same variable or one a part of the other (an element `[`, a field `.`)."
_namesOverlap(a::String, b::String)::Bool = a == b || _isPartOf(a, b) || _isPartOf(b, a)
_isPartOf(part::String, whole::String)::Bool =
  ncodeunits(part) > ncodeunits(whole) && startswith(part, whole) && codeunit(part, ncodeunits(whole) + 1) in (UInt8('['), UInt8('.'))

"The variables a when assigns (`SC.whenTargets!`) and those of its tuple assignments."
function _whenAssigns!(names::OrderedSet{String}, w::SC.WHEN_STMTS)::OrderedSet{String}
  SC.whenTargets!(names, w)
  for s in w.body
    s isa SC.ASSIGN && s.left isa SC.TUPLE && union!(names, SC.allCrefNames(s.left))
  end
  w.elsewhenPart === nothing || _whenAssigns!(names, w.elsewhenPart)
  return names
end

"""
A when on sample() clocks: a PeriodicCallback per clock (the body once at an instant two
clocks share), the guard read at each tick. The variables are looked up (MTK reorders the
unknowns). pre(v) from the state before the instant (instantPre): a body reading pre(c)
after setting its alias b (`b = not pre(c); k = if pre(c) ...`) read the new value. The
discrete-Boolean whens whose condition reads a discrete the body writes (BooleanPulse `y`
reads the re-sampled `pulseStart`) are refreshed in the affect: their own continuous
callbacks cannot catch the threshold jump. A body `_rerunnableTick` allows is registered
at its instant: the event iteration runs it again on the state the other callbacks of the
instant left (relationRefresh.jl `_rerunTicks!`).
"""
function _periodicWhen(eq::SC.WHEN_EQUATION, sampleCalls::Vector{SC.CALL}, sampleGuard::Union{Nothing, SC.Exp},
                       simCode::SC.SIM_CODE, callbacks::Int)::Expr
  local wEq = eq.whenEquation
  local whenStatements = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(wEq.body, simCode)
  end
  local (refreshCrefs, refreshStmts) = _collectDiscreteBoolWhenRefresh(_bodyWrites(wEq.body), simCode)
  #= (interval, phase, a tick at the initial time) of each clock =#
  local clocks = [_sampleClock(c, simCode) for c in sampleCalls]
  local rerun::Bool = length(clocks) == 1 && _rerunnableTick(wEq.body, simCode)
  local guardCrefs = sampleGuard === nothing ? String[] : SC.allCrefNames(sampleGuard)
  local guardExpr = sampleGuard === nothing ? true : expToJuliaExpMTK(sampleGuard, simCode)
  quote
    let _affCache = Ref{Any}(nothing), _lastTick = Ref(NaN)
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator) -> begin
        $(length(clocks) == 1 ?
          :(OMBackend.CodeGeneration._isPeriodicTick(integrator, $(Symbol("samplePhase$(callbacks)")),
                                                     $(Symbol("sampleDt$(callbacks)"))) || return nothing) :
          quote
            any(c -> OMBackend.CodeGeneration._isPeriodicTick(integrator, c[2], c[1]), $(Symbol("sampleClocks$(callbacks)"))) ||
              return nothing
            #= two clocks on one instant: the body once =#
            _lastTick[] == integrator.t && return nothing
            _lastTick[] = integrator.t
          end)
        local $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)
        local t = integrator.t
        local x = integrator.u
        local p = integrator.p
        $(_lookupTables(:_affCache))
        $(_whenLookupBindings(guardCrefs, simCode)...)
        $(guardExpr) == true || return nothing
        $(_whenLookupBindings(_bodyReads(wEq.body), simCode)...)
        $(whenStatements...)
        #= Re-derive dependent discrete-bool whens from the just-written threshold. =#
        $(_whenLookupBindings(refreshCrefs, simCode)...)
        $(refreshStmts...)
        $(rerun ? :(OMBackend.CodeGeneration._tickRan!(integrator, $(Symbol("affect$(callbacks)!")))) : nothing)
      end
    end
    $(Symbol("sampleDt$(callbacks)")) = $(clocks[1][1])
    $(Symbol("samplePhase$(callbacks)")) = $(clocks[1][2])
    $(Symbol("sampleClocks$(callbacks)")) = Any[$([:(($(c[1]), $(c[2]))) for c in clocks]...)]
    #= Ticks at start + i*interval, the initial and the final time included (_isPeriodicTick). =#
    $(Symbol("cb$(callbacks)")) = $(length(clocks) == 1 ?
      :(PeriodicCallback($(Symbol("affect$(callbacks)!")), $(Symbol("sampleDt$(callbacks)"));
                         phase = $(Symbol("samplePhase$(callbacks)")),
                         initial_affect = $(clocks[1][3]), final_affect = true,
                         save_positions = (true, true))) :
      Expr(:call, :CallbackSet, [:(PeriodicCallback($(Symbol("affect$(callbacks)!")), $(c[1]);
                                                      phase = $(c[2]), initial_affect = $(c[3]), final_affect = true,
                                                      save_positions = (true, true))) for c in clocks]...))
    $(wEq.elsewhenPart === nothing ? nothing : eqToJulia(_elsewhenInner(wEq.elsewhenPart), simCode))
  end
end

"""
`_changePreValues[x] = <state vector>[i]` for the non-parameter names of a condition: the
change()/edge() memory.
"""
function _changeMemoryUpdates(names::Vector{String}, simCode::SC.SIM_CODE, stateVector::Union{Symbol, Expr})::Vector{Expr}
  local out::Vector{Expr} = Vector{Expr}(undef, length(names))
  local k::Int = 0
  for n in names
    local entry = get(simCode.stringToSimVarHT, n, nothing)
    (entry === nothing || SC.isScalarParameter(last(entry))) && continue
    local sym = QuoteNode(Symbol(last(entry).name))
    k += 1
    out[k] = quote
      let _idx = get(lookuptableStates, $(sym), nothing)
        if _idx !== nothing
          _changePreValues[$(sym)] = $(stateVector)[_idx]
        end
      end
    end
  end
  return resize!(out, k)
end

"""
Whether `ex` defines a function (a closure, a generator, a comprehension, a do-block) or calls a macro other than
`@debug` and `@isdefined`: a RuntimeGeneratedFunction's code makes its closures opaque closures, and one that
destructures its argument (`(i, s) in enumerate(xs)`) was a MethodError at its call.
"""
function _definesFunction(ex::Expr)::Bool
  local worklist = Any[ex]
  while !isempty(worklist)
    local e = pop!(worklist)
    e isa Expr || continue
    e.head in (:->, :function, :generator, :comprehension, :typed_comprehension, :do) && return true
    e.head === :macrocall && !(e.args[1] in (Symbol("@debug"), Symbol("@isdefined"))) && return true
    append!(worklist, e.args)
  end
  return false
end

"""
The definition of a discrete when's condition `name`, `(x, t, integrator, _follow::Bool = true) -> body`, in the
`let` of the names `shared` (its caches, edge latch and change() memory, which its affect and initialization share):
where `body` defines no function (`_definesFunction`), a TieredCondition of that closure and the same code compiled
(eventFunction), the shared names its arguments; else the closure.
"""
function _tieredCondition(name::Symbol, body::Expr, shared::Vector{Symbol})::Expr
  local closure = :((x, t, integrator, _follow::Bool = true) -> $(body))
  _definesFunction(body) && return :(global $(name); $(name) = $(closure))
  local code = :((x, t, integrator, _follow, $(shared...)) -> $(deepcopy(body)))
  return quote
    global $(name)
    $(name) = OMBackend.CodeGeneration.TieredCondition($(closure),
                OMBackend.CodeGeneration.eventFunction($(QuoteNode(code)), @__MODULE__),
                ($(shared...),), $(_exprNodes(body)))
  end
end

"""
A discrete cluster's body `lambda`, `(integrator, _o, _pre, _rel, _relPre, _init) -> ...` (mtkDiscreteEvents.jl
`_discreteClusterSpec`): where it defines no function (`_definesFunction`), a TieredBody of the closure and the same
code compiled (eventFunction); else the closure.
"""
function _tieredBody(lambda::Expr)::Expr
  _definesFunction(lambda.args[2]) && return lambda
  return :(OMBackend.CodeGeneration.TieredBody($(lambda),
             OMBackend.CodeGeneration.eventFunction($(QuoteNode(deepcopy(lambda))), @__MODULE__),
             $(_exprNodes(lambda.args[2]))))
end

"""
A when on a discrete condition: a callback of the event iteration (discreteWhenCallback).
The variables are looked up (MTK reorders the unknowns). pre(v) from a snapshot: the event
iteration passes the state before its sweep (the algebraic unknowns are solved again before
the discrete whens run, and `iAtOpen = pre(i)` read the current i). An elsewhen arm `time >=
thr` with a runtime-discrete threshold is a scheduled time event: the parent affect (which
assigns the threshold) adds a tstop at it, the arm an edge-guarded DiscreteCallback ordered
after the parent (_emitElsewhenThresholdTimeWhen).
"""
function _discreteWhen(eq::SC.WHEN_EQUATION, @nospecialize(condition::SC.Exp), @nospecialize(cond::SC.Exp),
                       tickCalls::Union{Nothing, Vector{SC.CALL}},
                       simCode::SC.SIM_CODE, callbacks::Int)::Expr
  local wEq = eq.whenEquation
  local whenStatements = Base.ScopedValues.with(MTK_CodeGenerationUtil.PRE_FROM_SNAPSHOT => true) do
    createWhenStatementsMTK(wEq.body, simCode)
  end
  local ewArm = _elsewhenInner(wEq.elsewhenPart)
  #= `g and time >= thr` too (a timer's `elsewhen u and time >= t + pre(entryTime)`): as continuous callbacks, the
     timers of a component array reaching their thresholds at one instant switched only one of them. =#
  local ewGuarded = ewArm === nothing ? nothing : _guardedTimeEventThreshold(_elsewhenCondition(ewArm), simCode)
  local ewThr = ewGuarded === nothing ? nothing : ewGuarded[1]
  local ewGuard = ewGuarded === nothing ? nothing : ewGuarded[2]
  local ewRefSym = Symbol("ewLastThr$(callbacks)")
  #= The thresholds of the arms after the next (`time >= pre(t_next)` behind another elsewhen): a tstop at each once
     this arm's body ran. CDL TrueDelay's `elsewhen u then t_next = time + delayTime; ... elsewhen not u ... elsewhen
     time >= pre(t_next)`: only the next arm's was scheduled, and the delay ended at the next step's end (G36 Alarms:
     60 s late). =#
  local laterThresholds = SC.Exp[]
  local later = wEq.elsewhenPart === nothing ? nothing : wEq.elsewhenPart.elsewhenPart
  while later !== nothing
    _conditionTimeThresholds!(laterThresholds, later.condition, simCode)
    later = later.elsewhenPart
  end
  local ewDecl = ewThr === nothing ? :() : :(local $(ewRefSym) = Ref(NaN))
  local ewSchedule = ewThr === nothing ? :() : quote
    $(_whenLookupBindings(SC.allCrefNames(ewThr), simCode)...)
    local _ewThr = Float64($(expToJuliaExpMTK(ewThr, simCode)))
    if _ewThr > integrator.t
      add_tstop!(integrator, _ewThr)
    else
      $(ewRefSym)[] = _ewThr
    end
  end
  local condCrefs = filter!(!=("time"), SC.allCrefNames(cond))
  #= The ticks of or-ed sample()s (_sampleTickCallback): the when fires at a tick it has not
     taken, once at an instant. =#
  local tickCb = tickCalls === nothing ? 0 : ADD_CALLBACK()
  local tickNow = :(_tickAt[] == integrator.t && _tickTaken[] != integrator.t)
  local tickClocks = tickCalls === nothing ? Expr[] :
    [:(($(c[1]), $(c[2]), $(c[3]))) for c in (_sampleClock(s, simCode) for s in tickCalls)]
  #= From the condition as written: the zero-crossing form unwraps a top-level `change(k)` to `k`. =#
  local bareCrefs = _collectBareCrefStrings(condition)
  #= Its time thresholds, scheduled after its affect and at the start (`_conditionThresholdSchedule`). =#
  local ownThresholds::Vector{SC.Exp} = _conditionTimeThresholds!(SC.Exp[], condition, simCode)
  #= A condition on a Boolean (`when u`) is true for as long as u is, but the when fires once,
     when it becomes true: an edge latch. The condition fires only while the latch is clear and
     clears it when it reads false; the affect sets it to the condition's value after the
     event (change() terms are false again then), and the start of a solve to its value on the
     initialized state (a Boolean true from the start is no edge). The condition only clears
     it: the event iteration evaluates a condition several times before running the affect.
     Setting u itself to false instead corrupted it where it is read elsewhere (the MSL Timer's
     input, a threshold block's output, read by `y = if u then time - entryTime ...`). =#
  local useLatch = any(condCrefs) do c
    local entry = get(simCode.stringToSimVarHT, c, nothing)
    c in bareCrefs && entry !== nothing && !SC.isScalarParameter(last(entry))
  end
  #= A DiscreteCallback condition returns a Bool (SciMLBase): a Boolean discrete is a Float64 in
     `integrator.u` (0.0/1.0), a bare reference a Float64 ("non-boolean (Float64) used in
     boolean context": the PowerConverters Thyristor models). =#
  local condValue = quote
    $(_whenLookupBindings(SC.allCrefNames(cond), simCode)...)
    local _r = $(expToJuliaBoolMTK(condition, simCode; cachedChange = true))
    OMBackend.CodeGeneration.boolValue(_r)
  end
  local changeSeedPairs::Vector{Expr} = Vector{Expr}(undef, length(condCrefs))
  local nSeeds::Int = 0
  for c in condCrefs
    local entry = get(simCode.stringToSimVarHT, c, nothing)
    (entry === nothing || SC.isScalarParameter(last(entry))) && continue
    nSeeds += 1
    changeSeedPairs[nSeeds] = :($(QuoteNode(Symbol(last(entry).name))) => $(_readStartAttributeAsLiteral(last(entry))))
  end
  resize!(changeSeedPairs, nSeeds)
  #= Whether the when fires. `_follow`: whether change()/edge() may take the values now,
     where it does not fire (false within an event iteration's sweep; see below). =#
  local condBody = quote
    #= the state vector before the condition's lookups bind the model's variables by name: a variable `x` replaced
       the argument `x`, and the change() memory below read the variable (MSL InertialDelaySensitive's input x: a
       BoundsError on a Float64) =#
    local $(_WHEN_CONDITION_STATES) = x
    local lookuptableStates
    local lookuptableParams
    _condUnmapped[] && return false
    if _condCache[] === nothing
      local xs = $(Symbol[Symbol(c) for c in condCrefs])
      local indices = indexin(xs, OMBackend.CodeGeneration.getStatesAsSymbols(integrator.f))
      if !isempty(xs) && all(isnothing, indices)
        OMBackend.CodeGeneration.whenTrace($("[CB-DC$(callbacks) cond] false (no state mapping)"), t, xs)
        _condUnmapped[] = true
        return false
      end
      lookuptableStates = Dict{Symbol, Union{Nothing, Int}}((xs) .=> indices)
      lookuptableParams = OMBackend.CodeGeneration.sharedLookupTables(integrator.f)[2]
      _condCache[] = (lookuptableStates, lookuptableParams)
    else
      local cached = _condCache[]
      lookuptableStates = cached[1]
      lookuptableParams = cached[2]
    end
    local _changePreValues
    if _changeCache[] === nothing
      _changePreValues = copy(_changeSeedValues)
      _changeCache[] = _changePreValues
    else
      _changePreValues = _changeCache[]
    end
    local _result = $(condValue)
    OMBackend.CodeGeneration.whenTrace($("[CB-DC$(callbacks) cond] eval"), t, _result)
    $(useLatch ? :(_result || (_latch[] = false)) : :())
    local _fires = $(let f = useLatch ? :(_result && !_latch[]) : :_result
                       tickCalls === nothing ? f : :($f || $tickNow)
                     end)
    #= change()/edge() compare with the values at the previous event (pre()): where the when
       does not fire, the memory follows the values now (off turned false at 1/12 without
       firing a `when edge(off)`, which then missed off's edge at 5/12); where it fires, its
       affect does. Not within a sweep of the event iteration: an algebraic value the next
       sweep solves again is stale there, and `edge(b) and c` would lose b's edge. =#
    $(isempty(changeSeedPairs) ? :() :
      :(_follow && !_fires && begin $(_changeMemoryUpdates(condCrefs, simCode, _WHEN_CONDITION_STATES)...) end))
    _fires
  end
  #= The names of the `let` below, which the condition, its affect and its initialization share. =#
  local shared = Symbol[:_condCache, :_condUnmapped, :_affCache, :_changeCache, :_latch, :_changeSeedValues]
  tickCalls === nothing || append!(shared, (:_tickAt, :_tickTaken))
  quote
    $(ewDecl)
    #= Typed caches: the condition runs after every step. =#
    let _condCache = Ref{Union{Nothing, Tuple{Dict{Symbol, Union{Nothing, Int}}, Dict{Symbol, Int}}}}(nothing),
        _condUnmapped = Ref{Bool}(false),     # no state mapping, found at the first evaluation (fixed in a run)
        _affCache = Ref{Union{Nothing, Tuple{Dict{Symbol, Int}, Dict{Symbol, Int}}}}(nothing),
        _changeCache = Ref{Union{Nothing, Dict{Symbol, Float64}}}(nothing),
        _latch = Ref{Bool}(false),     # the edge latch
        $((tickCalls === nothing ? () : (:(_tickAt = Ref(NaN)), :(_tickTaken = Ref(NaN))))...)
        _changeSeedValues = Dict{Symbol, Float64}($(changeSeedPairs...))
      $(_tieredCondition(Symbol("condition$(callbacks)"), condBody, shared))
      global $(Symbol("affect$(callbacks)!"))
      $(Symbol("affect$(callbacks)!")) = (integrator, $(MTK_CodeGenerationUtil.PRE_SNAPSHOT) = OMBackend.CodeGeneration.instantPre(integrator)) -> begin
        local t = integrator.t
        local x = integrator.u
        OMBackend.CodeGeneration.whenTrace($("[CB-DC$(callbacks) affect] firing"), integrator.t, nothing)
        $(tickCalls === nothing ? :() : :(_tickAt[] == integrator.t && (_tickTaken[] = integrator.t)))
        local lookuptableStates
        local lookuptableParams
        if _affCache[] === nothing
          (lookuptableStates, lookuptableParams) = OMBackend.CodeGeneration.sharedLookupTables(integrator.f)
          _affCache[] = (lookuptableStates, lookuptableParams)
        else
          local cached = _affCache[]
          lookuptableStates = cached[1]
          lookuptableParams = cached[2]
        end
        $(_whenLookupBindings(_bodyReads(wEq.body), simCode)...)
        $(whenStatements...)
        $(ewSchedule)
        $(_conditionThresholdSchedule(ownThresholds, simCode))
        $(_conditionThresholdSchedule(laterThresholds, simCode))
        OMBackend.CodeGeneration._autoDtReset!(integrator)
        add_tstop!(integrator, integrator.t + 1E-12)
        local _changePreValues = _changeCache[] === nothing ? Dict{Symbol, Float64}() : _changeCache[]
        _changeCache[] = _changePreValues
        $(_changeMemoryUpdates(condCrefs, simCode, :(integrator.u))...)
        #= On the state vector: the body bound the model's variables by name (a variable `x`
           replaced the state vector `x`: a BoundsError). =#
        $(useLatch ? :(_latch[] = let x = integrator.u; $(condValue) end) : :())
        OMBackend.CodeGeneration.whenTrace($("[CB-DC$(callbacks) affect] done"), integrator.t, integrator.u)
      end
      #= At the start of a solve: change()/edge() compare with the initialized values (pre() at
         the first event), not the start attributes: `when edge(off)` with off(start = true)
         initialized false never fired (the MSL switch with arc: its arc voltage never started
         ramping). And the edge latch from the initialized state. The latch implies a seed: it
         is used for a non-parameter reference of the condition. =#
      global $(Symbol("initialize$(callbacks)!"))
      $(Symbol("initialize$(callbacks)!")) = $(isempty(changeSeedPairs) ?
        :(OMBackend.CodeGeneration._NO_WHEN_INITIALIZE) :
        :((x, t, integrator) -> begin
            local _states = OMBackend.CodeGeneration.getStatesAsSymbols(integrator.f)
            local _pre = copy(_changeSeedValues)
            for _sym in keys(_changeSeedValues)
              local _i = findfirst(==(_sym), _states)
              _i === nothing || (_pre[_sym] = x[_i])
            end
            _changeCache[] = _pre
            $(useLatch ? :(_latch[] = false; _latch[] = $(Symbol("condition$(callbacks)"))(x, t, integrator)) : :())
            nothing
          end))
      $(isempty(ownThresholds) ? :() : quote
          local _initialize = $(Symbol("initialize$(callbacks)!"))
          $(Symbol("initialize$(callbacks)!")) = (x, t, integrator) -> begin
            _initialize(x, t, integrator)
            $(_conditionThresholdSchedule(ownThresholds, simCode; tables = true))
            nothing
          end
        end)
      $(tickCalls === nothing ? :() : quote
          global $(Symbol("cb$(tickCb)"))
          $(Symbol("cb$(tickCb)")) = OMBackend.CodeGeneration._sampleTickCallback(_tickAt, $(Symbol("affect$(callbacks)!")),
                                                                                 Any[$(tickClocks...)])
        end)
    end
    #= Part of the event iteration where the model has buffered relations. =#
    $(Symbol("cb$(callbacks)")) = OMBackend.CodeGeneration.discreteWhenCallback($(Symbol("condition$(callbacks)")),
                                                                              $(Symbol("affect$(callbacks)!")),
                                                                              $(Symbol("initialize$(callbacks)!"));
                                                                              reads = String[$(_whenReads(SC.Exp[condition, cond], wEq.body)...)],
                                                                              writes = String[$(_whenWrites(wEq.body)...)])
    $(if ewThr !== nothing
        _emitElsewhenThresholdTimeWhen(ewArm, simCode, ewRefSym, ewThr, ewGuard)
      elseif wEq.elsewhenPart !== nothing
        eqToJulia(ewArm, simCode)
      end)
  end
end

#= Expressions over the solver's arrays =#

"""
    expToJuliaExp(e, simCode; varPrefix = "x", varSuffix = "")

The Julia expression of `e` over the solver's arrays (the structural callbacks of models with
structural modes, a sample() interval read from the parameters): a state, an algebraic or a
discrete variable as `x[i]` (`varPrefix`: `integrator.u`), a parameter `p[i]`, a state
derivative `dx[i]`, a data structure or a String by its module-level name, `time` as `t`.
"""
function expToJuliaExp end

expToJuliaExp(e::SC.ValueLiteral, ::SC.SIM_CODE;
              varPrefix::String = "x", varSuffix::String = "")::Expr = quote $(e.value) end

function expToJuliaExp(e::SC.EXP_CREF, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local name = SC.crefName(e.cref)
  name == "time" && return quote t end
  local (index, v) = simCode.stringToSimVarHT[name]
  local k = v.varKind
  SC.isScalarParameter(v) && return quote p[$index] end
  if k isa Union{SC.STATE, SC.ALG_VARIABLE, SC.DISCRETE} && !SC.isArrayAlgebraic(v)
    local solution = varPrefix == "x" ? :x : Meta.parse(varPrefix)
    return quote $(solution)[$index] end
  end
  k isa SC.STATE_DERIVATIVE && return quote $(Symbol("dx", varSuffix))[$index] end
  k isa Union{SC.DATA_STRUCTURE, SC.STRING} && return quote $(Symbol(v.name)) end
  unsupported("a reference to a $(nameof(typeof(k))) over the solver's arrays", name)
end

function expToJuliaExp(e::Union{SC.UNARY, SC.LUNARY}, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local o = opKindToJuliaOperator(e.op)
  return quote $(o)($(expToJuliaExp(e.exp, simCode; varPrefix, varSuffix))) end
end

function expToJuliaExp(e::Union{SC.BINARY, SC.RELATION}, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local o = binaryOperator(e)
  return quote $(o)($(expToJuliaExp(e.exp1, simCode; varPrefix, varSuffix)), $(expToJuliaExp(e.exp2, simCode; varPrefix, varSuffix))) end
end

function expToJuliaExp(e::SC.LBINARY, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local a = expToJuliaExp(e.exp1, simCode; varPrefix, varSuffix)
  local b = expToJuliaExp(e.exp2, simCode; varPrefix, varSuffix)
  return quote $(Expr(e.op === SC.OP_AND ? :&& : :||, a, b)) end
end

function expToJuliaExp(e::SC.IFEXP, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local lower = x::SC.Exp -> expToJuliaExp(x, simCode; varPrefix, varSuffix)
  return :(ifelse($(lower(e.cond)), $(lower(e.thenExp)), $(lower(e.elseExp))))
end

function expToJuliaExp(e::SC.CALL, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  local lower = x::SC.Exp -> expToJuliaExp(x, simCode; varPrefix, varSuffix)
  e.kind === SC.CALL_BUILTIN && return builtinCallToJulia(e, lower)
  return Expr(:call, e.name, map(lower, e.args)...)
end

function expToJuliaExp(e::SC.CAST, simCode::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr
  e.ty isa SC.TYPE_REAL || unsupported("cast to $(e.ty) over the solver's arrays", e)
  return quote float($(expToJuliaExp(e.exp, simCode; varPrefix, varSuffix))) end
end

expToJuliaExp(e::SC.Exp, ::SC.SIM_CODE; varPrefix::String = "x", varSuffix::String = "")::Expr =
  unsupported("expression over the solver's arrays", e)
