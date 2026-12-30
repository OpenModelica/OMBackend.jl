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

#= MTK code generation: if-equations, their branch conditions and events, the time-event refresh. =#

#= Build one SymbolicContinuousCallback per deferred pure-time event. Callback K
   fires at event K's threshold, so its affect sets ITS OWN ifCond by the
   crossing's direction (rising zc: the condition becomes FALSE, falling: TRUE;
   a periodic condition such as sin(time) > 0.5 crosses both ways) and
   re-derives every OTHER pure-time ifCond from its zero-crossing sign
   (`zc < 0` <=> condition TRUE). The events are located on the left of their
   roots, so an event that coincides with K (the same threshold, e.g. the
   BooleanSteps of the phases of a switch sharing startTime) still shows its
   pre-crossing sign at t: read at t, each coincident affect reset the others
   and only the last one stayed switched. The other conditions are therefore
   read just after t (`_TIME_EVENT_AHEAD`): a coincident crossing is taken as
   happened, a condition away from its crossing keeps its sign, and one that
   only touches zero there keeps its value. A pure-time zc depends on t and
   parameters only, so shifting t needs no derivative (mod/floor included). =#
#= How far after an event, relative to 1 + |t|, the other pure-time conditions are read:
   crossings closer than this coincide with the event (1e-10 s near t = 1, 1e-5 s at
   t = 1e5). Each callback substitutes every other condition, n(n - 1) in all. =#
const _TIME_EVENT_AHEAD = 1.0e-10

function _buildTimeEventRefreshCallbacks(allPT::Vector{Tuple{Symbol, Any, Any, Float64}})::Vector{Expr}
  local n::Int = length(allPT)
  #= per event, for all callbacks: its ifCond, its crossing function read just after t, its ifCond by that one's sign =#
  local modKws::Vector{Expr} = Vector{Expr}(undef, n)
  local observedKws::Vector{Expr} = Vector{Expr}(undef, n)
  local refreshKws::Vector{Expr} = Vector{Expr}(undef, n)
  for j in 1:n
    local symJ::Symbol = allPT[j][1]
    local zcName::Symbol = Symbol("_zc", j)
    local ahead::Expr = :(t + $(_TIME_EVENT_AHEAD) * (1 + abs(t)))
    modKws[j] = Expr(:kw, symJ, symJ)
    observedKws[j] = Expr(:kw, zcName, :(Symbolics.substitute($(allPT[j][2]), Dict(t => $(ahead)))))
    refreshKws[j] = Expr(:kw, symJ, :((observed.$(zcName) < 0) ? 1.0 : 0.0))
  end
  local cbs::Vector{Expr} = Vector{Expr}(undef, n)
  for k in 1:n
    local mtkCondK = allPT[k][3]
    local obsKws::Vector{Expr} = deleteat!(copy(observedKws), k)
    #= its own value after a rising / falling crossing =#
    local risingKws::Vector{Expr} = copy(refreshKws)
    risingKws[k] = Expr(:kw, allPT[k][1], 0.0)
    local fallingKws::Vector{Expr} = copy(refreshKws)
    fallingKws[k] = Expr(:kw, allPT[k][1], 1.0)
    cbs[k] = :(ModelingToolkit.SymbolicContinuousCallback(
      ($(mtkCondK)) => $(_refreshAffect(modKws, obsKws, risingKws));
      affect_neg = $(_refreshAffect(modKws, obsKws, fallingKws)),
      reinitializealg = SciMLBase.NoInit()
    ))
  end
  return cbs
end

"A time event's affect (`_buildTimeEventRefreshCallbacks`): the ifConds `modKws` set to `retKws`, which read `obsKws`."
function _refreshAffect(modKws::Vector{Expr}, obsKws::Vector{Expr}, retKws::Vector{Expr})::Expr
  local modNT::Expr = Expr(:tuple, Expr(:parameters, modKws...))
  local retNT::Expr = Expr(:tuple, Expr(:parameters, retKws...))
  local fExpr::Expr = :((modified, observed, ctx, integrator) -> $(retNT))
  if isempty(obsKws)
    return :(ModelingToolkit.ImperativeAffect($(fExpr), $(modNT); skip_checks = true))
  end
  local obsNT::Expr = Expr(:tuple, Expr(:parameters, obsKws...))
  return :(ModelingToolkit.ImperativeAffect($(fExpr), $(modNT);
                                            observed = $(obsNT), skip_checks = true))
end

"""
  Creates the components of the If-Equations.
Each if equation is marked by the identifier.
So the first will have 1 and so on.
"""
function createIfEquations(stateVariables::Vector, algebraicVariables::Vector, simCode::SC.SIM_CODE)
  local sortedIfEquations = _sortedIfEquations(simCode)
  #= Shared relay-t0 map: targets computed by earlier if-equations feed the
     condition initial values of later ones. =#
  local relayT0 = OrderedDict{Symbol, Float64}()
  #= The identifier is increased by 1 in each iteration. =#
  local ifEquations::Vector{IfEquationComponent} = Vector{IfEquationComponent}(undef, length(sortedIfEquations))
  for (identifier, ifEq) in enumerate(sortedIfEquations)
    ifEquations[identifier] = createIfEquation(stateVariables, algebraicVariables, ifEq, identifier, simCode, relayT0)
  end
  #= Pure-time-event branches deferred their callbacks (see createIfEquation);
     build the model-level refresh callbacks now that every if-equation's
     pure-time conditions are known. =#
  local allPT::Vector{Tuple{Symbol, Any, Any, Float64}} =
    Tuple{Symbol, Any, Any, Float64}[event for c in ifEquations for event in c.pureTimeEvents]
  if !isempty(allPT)
    local refreshCbs = _buildTimeEventRefreshCallbacks(allPT)
    push!(ifEquations, IfEquationComponent(refreshCbs, Expr[], Symbol[],
                                           Tuple{String, Bool}[], Tuple{Symbol, Any, Any, Float64}[],
                                           Expr[]))
  end
  return ifEquations
end

"""
The if-equations in the order of their sort keys, each key computed once
(`sort(by = ...)` computed it, lowering residuals, at every comparison).
"""
function _sortedIfEquations(simCode::SC.SIM_CODE)::Vector{SC.IF_EQUATION}
  local ifEqs::Vector{SC.IF_EQUATION} = simCode.ifEquations
  return ifEqs[sortperm(String[_ifEquationSortKey(e, simCode) for e in ifEqs])]
end

function _ifEquationSortKey(ifEq::SC.IF_EQUATION, simCode::SC.SIM_CODE)::String
  for branch in ifEq.branches
    isempty(branch.residualEquations) && continue
    return join(sort!(String[string(last(deCausalize(r, simCode))) for r in branch.residualEquations]), "|")
  end
  return join(sort!(String[string(branch.condition) for branch in ifEq.branches]), "|")
end

"Whether `condition` reads `time`."
_ifConditionDependsOnTime(condition::SC.Exp)::Bool =
  SC.anyExp(x -> x isa SC.CrefExp && x.cref.sym === :time && isempty(x.cref.subs), condition)

"""
    _ifConditionIsPureTimeEvent(condition, simCode) -> Bool

Return true when `condition` is a deterministic time event: it references
`time` and every other reference is a PARAMETER (no STATE / ALG / DISCRETE).
The transition instant is then fixed a priori, so coincident time events
(two sources transitioning at the same instant) must all be applied at once.
Conservative: any non-parameter reference returns false, keeping the default
per-branch continuous callback.
"""
function _ifConditionIsPureTimeEvent(condition::SC.Exp, simCode::SC.SIM_CODE)::Bool
  _ifConditionDependsOnTime(condition) || return false
  local refs::OrderedSet{String} = OrderedSet{String}()
  SC.identifierNames!(refs, condition)
  local ht = simCode.stringToSimVarHT
  for name in refs
    name == "time" && continue
    local entry = get(ht, name, nothing)
    entry === nothing && return false
    SC.isScalarParameter(entry[2]) || return false
  end
  return true
end

"""
True when a branch condition references a variable that is itself an
if-equation relay target (key of the shared relay-t0 map): exactly the
chained staged-trajectory case where a boundary crossing must re-evaluate
sibling conditions live instead of applying static toggles.
"""
function _conditionReferencesRelayTarget(@nospecialize(condition::SC.Exp), rT0::AbstractDict{Symbol, Float64})::Bool
  isempty(rT0) && return false
  local refs::OrderedSet{String} = OrderedSet{String}()
  SC.identifierNames!(refs, condition)
  for name in refs
    haskey(rT0, Symbol(name)) && return true
  end
  return false
end

"""
Initial branch-condition values consistent with the t0 values of the
targets this if-equation defines. Round: evaluate every condition with the
current relay-t0 map, select the branch, evaluate the selected branch's
target RHS values at t0 and feed them back; stop when the condition vector
is stable. Mutates `rT0` so later if-equations see earlier targets.
"""
function _fixedPointInitialConditions(ifEq::SC.IF_EQUATION, simCode::SC.SIM_CODE, rT0::AbstractDict{Symbol, Float64})::Vector{Bool}
  OMBackend.envSwitch("OMBACKEND_RELAY_T0_FIXEDPOINT") || return Bool[]
  local condBranches = [b for b in ifEq.branches if b.identifier != -1]
  local elseBranch = nothing
  for b in ifEq.branches
    b.identifier == -1 && (elseBranch = b)
  end
  local conds::Vector{Expr} = Expr[transformToMTKContinuousConditionEquation(b.condition, simCode; atInitial = true)
                                   for b in condBranches]
  local closed::Vector{Bool} = Bool[MTK_CodeGenerationUtil.condClosedAtBoundary(b.condition) for b in condBranches]
  #= the cached t0 map and its explicit names, read only: each round reads them with rT0 over them (`T0Overlay`), not
     copies of them =#
  local valMap::Dict{Symbol, Float64} = MTK_CodeGenerationUtil._t0ValueMapShared(simCode)
  local explicit::Set{Symbol} = MTK_CodeGenerationUtil._t0ExplicitShared(simCode)
  local ivs = Bool[true for _ in condBranches]
  for _round in 1:8
    local newIvs = Bool[evalInitialCondition(conds[k], simCode; closedBoundary = closed[k], extraVals = rT0)
                        for k in 1:length(condBranches)]
    local sel = elseBranch
    for (k, b) in enumerate(condBranches)
      if !newIvs[k]
        sel = b
        break
      end
    end
    local rT0Changed = false
    if sel !== nothing
      #= rT0 over the map: a target set below is read by the later ones of the round (rT0 holds it) =#
      local mergedMap = T0Overlay(rT0, valMap)
      local mergedExplicit = T0ExplicitOverlay(rT0, explicit)
      for r in sel.residualEquations
        local gv = try
          local (rhsE, lhsE) = deCausalize(r, simCode)
          local key = Symbol(MTK_CodeGenerationUtil._causalLhsKey(lhsE))
          local val = MTK_CodeGenerationUtil.evalCausalRHSAtT0(rhsE, mergedMap, mergedExplicit)
          val === nothing ? nothing : (key => Float64(val))
        catch _e
          OMBackend._fallback(_e, :fixedPointT0Eval; only = UnsupportedLowering)
          nothing
        end
        if gv !== nothing && get(rT0, gv.first, nothing) != gv.second
          rT0[gv.first] = gv.second
          rT0Changed = true
        end
      end
    end
    if OMBackend.envSwitch("OMBACKEND_RELAY_T0_TRACE")
      @info "[relayT0] round" _round newIvs rT0Changed nT0=length(rT0) rT0=collect(rT0)
    end
    if newIvs == ivs && !rT0Changed
      break
    end
    ivs = newIvs
  end
  return ivs
end

"""
    IfCondToggle(name, value)

An if-equation branch's crossing affect (an ImperativeAffect's function, `createIfEquation`): the modified ifConds
unchanged but `name`, set to `value` (0.0 on the up-crossing, the condition turns false; 1.0 on the down-crossing).
One type for all branches: as a closure each was a type of its own, and Julia's lowering of a function is quadratic
in its closures (MSL BatchPlant: 43 branch callbacks, 129 closures in one function, 0.57 s).
"""
struct IfCondToggle <: Function
  name::Symbol
  value::Float64
end

function (a::IfCondToggle)(modified::NamedTuple{N}, _, _, _) where {N}
  return NamedTuple{N}(ntuple(j -> N[j] === a.name ? a.value : Float64(modified[j]), Val(length(N))))
end

"""
This function creates symbolic if equations for use in MTK.
The function returns a tuple, where the first part of the tuple represent the conditions and the affect of the if-equation on the form:
  continuous_events = [
    <Condition> => <affect>
    <Condition> => <affect>
    ....
  ]
Each condition generates one variable with zero dynamics the variable being true or not depending on the branch.
  Example:
  if <condition> then
    <equations>
  elseif <condition> then
    <equations>
  else
    <equations>
  end if;
Would result in:
continuous_events = [
    <condition> => [ifCond1 ~ true, ifCond2 ~ false]
    <condition> => [ifCond1 ~ false, ifCond2 ~ true]
]
An if equation with a single condition would only generate one condition:
continuous_events = [
    <condition> => [ifCond1 ~ true]
]

The second value in the return tuple represent the if-equations itself:
<lhs> = IfElse.ifelse(<condition>, <value>, IfElse.ifelse(<condition>, <value>, <value>))
  lhs can be one or several variables. (TODO, fix the case for several variables in this kind of branch)

The third part of the tuple contains a set of zero dynamic equations (One for each if equation condition variable)
See the following issue: https://github.com/SciML/ModelingToolkit.jl/issues/1523

The forth part of the tuple contains a vector of symbolic variables.
One for each conditional variable created.
"""
function createIfEquation(::Vector,
                          ::Vector,
                          ifEq::SC.IF_EQUATION,
                          identifier::Int,
                          simCode::SC.SIM_CODE,
                          relayT0::Union{Nothing, AbstractDict{Symbol, Float64}} = nothing)::IfEquationComponent
  local i::Int = 0
  local nBranches::Int = length(ifEq.branches)
  local branchesWithConds::Int = nBranches - 1
  #= Fixed point between branch-condition initial values and the targets the
     selected branch defines: conditions may reference targets of this very
     if-equation (a hoisted staged trajectory), so a single static evaluation
     with those operands defaulted to 0 picks the wrong initial branch. =#
  local _rT0 = relayT0 === nothing ? OrderedDict{Symbol, Float64}() : relayT0
  local ivPre = _fixedPointInitialConditions(ifEq, simCode, _rT0)
  #= Zero crossings of every conditional branch, for the live sibling
     re-evaluation affect of multi-branch chains. =#
  local conditional::Vector{SC.BRANCH} = SC.BRANCH[b for b in ifEq.branches if b.identifier != -1]
  local allConds::Vector{Expr} = Expr[transformToMTKContinuousConditionEquation(b.condition, simCode) for b in conditional]
  local allZcs::Vector{Any} = Any[_extractZeroCrossingLHS(c) for c in allConds]
  local allClosed::Vector{Bool} = Bool[MTK_CodeGenerationUtil.condClosedAtBoundary(b.condition) for b in conditional]
  #= Collect all ifCond symbols for this if-equation.
     These are parameters modified by imperative affects. =#
  local allIfCondSyms = [Symbol(string("ifCond", identifier, j)) for j in 1:branchesWithConds]
  local conditions = Expr[]
  local ivConditions = Bool[]
  local pureTimeEvents = Tuple{Symbol, Any, Any, Float64}[]
  #= ivPre is indexed over CONDITIONAL branches only; the loop counter `i`
     also advances over the else branch, so it must not index ivPre. =#
  local condIdx::Int = 0
  #= One callback per UNIQUE zero crossing for live-affect equations: staged
     chains repeat a boundary (two branches share t = Tvs), and two callbacks
     firing in succession leave a half-flipped relay between them - a torque
     slam. The live affect rewrites every sibling ifCond, so one suffices. =#
  local liveZcSeen = OrderedSet{String}()
  #= Live-affect qualification is per EQUATION, not per branch: in a staged
     chain some boundaries are plain parameters while others are relay
     targets. Mixing live and static toggles leaves the relay half-flipped
     at the static boundaries. =#
  local anyRelayCondBranch::Bool =
    any(b -> b.identifier != -1 && _conditionReferencesRelayTarget(b.condition, _rT0),
        ifEq.branches)
  local relations = Tuple{Symbol, Any, Any, Bool}[]
  local initLiterals = Expr[]
  for branch in ifEq.branches
    i += 1
    branch.identifier == -1 && continue
    condIdx += 1
    local mtkCond::Expr = allConds[condIdx]
    #= Evaluate the initial value condition; the original operator decides
       the zc == 0 boundary. Precomputed via the relay-aware fixed point. =#
    local _closedB::Bool = allClosed[condIdx]
    local ivCond = condIdx <= length(ivPre) ? ivPre[condIdx] :
                   evalInitialCondition(transformToMTKContinuousConditionEquation(branch.condition, simCode;
                                                                                  atInitial = true),
                                        simCode; closedBoundary = _closedB, extraVals = _rT0)
    local numVal = ivCond ? 1.0 : 0.0
    #= Build ImperativeAffect: function returns a NamedTuple of new values.
       modified NamedTuple maps aliases to the symbolic parameter variables.
       Callback fires for every branch condition; ifCondN is the load-bearing
       branch switch the residual ifelse reads.

       Direction-aware toggle: the MTK convention here is `zcLhs < 0` <=>
       condition TRUE. The positive edge (`affect`, prev_sign < 0) is a
       true->false transition, the negative edge (`affect_neg`, prev_sign > 0)
       is false->true. So the firing branch's own ifCond is set false on the
       positive edge and true on the negative edge. A single constant value
       cannot toggle a condition that crosses repeatedly (e.g. a Pulse/periodic
       source waveform). Other branches' ifConds keep their current value:
       the branch conditions nest first-true-wins (generateIfExpressions), so
       each ifCond stands for its own condition only. =#
    local modifiedKws::Vector{Expr} = Expr[Expr(:kw, sym, sym) for sym in allIfCondSyms]
    local modifiedNT::Expr = Expr(:tuple, Expr(:parameters, modifiedKws...))
    local own::QuoteNode = QuoteNode(allIfCondSyms[i])
    local affectTuple::Expr    = :((OMBackend.CodeGeneration.IfCondToggle($(own), 0.0), $(modifiedNT)))
    local affectNegTuple::Expr = :((OMBackend.CodeGeneration.IfCondToggle($(own), 1.0), $(modifiedNT)))
    #= Multi-branch chains whose conditions reference solved unknowns: a
       static toggle scrambles the selection when one boundary crossing
       hands over to a SIBLING branch (staged trajectories with computed
       phase times). Re-evaluate every sibling condition live from its own
       zero crossing on either edge; first-true-wins nesting keeps the
       relay consistent. Purely time/parameter-staged chains keep the
       static toggles: their transition instants are exact and the
       deferred pure-time refresh machinery owns them. =#
    local liveAffect = nothing
    if branchesWithConds > 1 && length(allZcs) == branchesWithConds &&
       anyRelayCondBranch &&
       OMBackend.envSwitch("OMBACKEND_LIVE_IFCOND_AFFECT")
      local liveKws = Expr[]
      local liveObsKws = Expr[]
      for (j, sym) in enumerate(allIfCondSyms)
        local zcName = Symbol("zc", j)
        local test = allClosed[j] ? :(observed.$(zcName) <= 0) : :(observed.$(zcName) < 0)
        push!(liveKws, Expr(:kw, sym, :($(test) ? 1.0 : 0.0)))
        push!(liveObsKws, Expr(:kw, zcName, allZcs[j]))
      end
      local liveFn = :((modified, observed, ctx, integrator) -> $(Expr(:tuple, Expr(:parameters, liveKws...))))
      local liveObsNT = Expr(:tuple, Expr(:parameters, liveObsKws...))
      liveAffect = :(ModelingToolkit.ImperativeAffect($(liveFn), $(modifiedNT);
                                                      observed = $(liveObsNT), skip_checks = true))
    end
    #= When the branch condition depends on a non-lifted algebraic variable
       (an operating-point value `evalInitialCondition` defaulted to 0, e.g.
       an op-amp input voltage), the static initial ifCond can be wrong with
       no zero-crossing to fire the affect. Add an `initialize` affect that
       re-evaluates the condition from the solved state (mirrors
       evalInitialCondition: zc < 0 means the condition is TRUE). Restricted
       to non-lifted algebraic zc so it does not observe other lifted ifEq_tmp
       values (which would form a circular init dependency). =#
    local zcLhs = _extractZeroCrossingLHS(mtkCond)
    local thisSym::Symbol = allIfCondSyms[i]
    if MTK_CodeGenerationUtil._ifConditionAllDiscreteOrParameter(branch.condition, simCode) ||
       MTK_CodeGenerationUtil._ifConditionLiteral(branch.condition, simCode)
      #= A discrete or parameter condition: the residuals gate directly on it
         (generateIfExpressions), whose own update event localises the step; a
         noEvent condition: the residuals gate on it as written (MLS 3.7.4).
         No crossing function, no callback. =#
      push!(ivConditions, ivCond)
    #= A condition with initial() is a relation (a constant crossing function
       of either sign), not a pure-time event: `initial() or time > T` held
       until T. =#
    elseif !MTK_CodeGenerationUtil._hasInitialCall(branch.condition) &&
           _ifConditionIsPureTimeEvent(branch.condition, simCode)
      #= Deterministic time event: defer to model-level refresh callbacks built
         in createIfEquations, so two sources whose transitions coincide cannot
         drop one another's affect. `numVal` is the post-crossing ifCond value
         (same value the per-branch toggle would set). The ifCond parameter is
         still declared and initialised below via ivConditions. =#
      push!(pureTimeEvents, (thisSym, zcLhs, mtkCond, numVal))
      push!(ivConditions, ivCond)
    else
      #= The crossing function with a hysteresis relative to the branch's
         buffered value (MLS 8.5; OpenModelica LessZC): a TRUE relation turns
         FALSE when zc > eps, a FALSE one TRUE when zc < -eps, eps = H*scale.
         g is never zero after initialization or an event, so a function
         starting at its threshold (a dead centre) or two coinciding roots
         cannot be missed or chatter. =#
      #= Several relations: each crossing on its own scale (normalized), as each has its
         own hysteresis in OpenModelica. One scale for all made it relative to the largest
         operand: MSL Spice3 V_pulse's `(time < TD or counter2 == 0) or time >= T0 +
         Tfalling` with Tfalling = 1e60 kept `time < TD` true after TD. =#
      local zcHyst = zcLhs
      local scaleExpr = MTK_CodeGenerationUtil._conditionScaleExpr(branch.condition, simCode)
      if length(MTK_CodeGenerationUtil._eventRelations(branch.condition)) > 1
        zcHyst = MTK_CodeGenerationUtil.transformToMTKContinuousCondition(branch.condition, simCode; normalized = true)
        scaleExpr = 1.0
      end
      local hystCond = :((($(zcHyst)) + $(ZC_HYSTERESIS) * ($(scaleExpr)) * (1 - 2 * $(thisSym))) ~ 0)
      push!(relations, (thisSym, zcHyst, scaleExpr, _ifConditionDependsOnTime(branch.condition)))
      #= The literal value at initialization, from the solved initial state
         (the static value comes from start attributes). Not for conditions
         on other lifted if-expressions: their values are not ready then. =#
      local initAffect = nothing
      local litInit = nothing
      local litObsInit = Expr[]
      if !_exprMentionsPrefix(zcLhs, "ifEq_tmp")
        local litObs = Expr[]
        local lit = MTK_CodeGenerationUtil._literalConditionExpr(branch.condition, simCode, litObs)
        litInit = lit
        litObsInit = litObs
        if lit !== nothing
          local litObsNT = Expr(:tuple, Expr(:parameters, litObs...))
          local litModNT = Expr(:tuple, Expr(:parameters, Expr(:kw, thisSym, thisSym)))
          local litRetNT = Expr(:tuple, Expr(:parameters, Expr(:kw, thisSym, :(($(lit)) ? 1.0 : 0.0))))
          initAffect = :(ModelingToolkit.ImperativeAffect(((modified, observed, ctx, integrator) -> $(litRetNT)),
                                                          $(litModNT); observed = $(litObsNT), skip_checks = true))
        end
      end
      local cond::Expr
      local _dupLiveZc::Bool = false
      if liveAffect !== nothing
        local _zcKey = string(mtkCond)
        #= A sibling may already have registered this exact crossing; its
           live affect rewrites this branch's ifCond too. =#
        _dupLiveZc = _zcKey in liveZcSeen
        push!(liveZcSeen, _zcKey)
      end
      if _dupLiveZc
        cond = :(nothing)
      elseif liveAffect !== nothing
        #= Positional affect form: the pair form does not commit an
           ImperativeAffect's writes. =#
        cond = :(ModelingToolkit.SymbolicContinuousCallback(
          ($(hystCond)),
          $(liveAffect);
          affect_neg = $(liveAffect),
          initialize = $(liveAffect),
          rootfind = SciMLBase.RightRootFind,
          reinitializealg = SciMLBase.NoInit()
        ))
      elseif initAffect !== nothing
        #= Settled by the initialization too (MLS 8.6: a relation takes its
           literal value at the initial solution), unless it reads pre(),
           an event operator or time (the init solve is at t = 0). =#
        if !_conditionHasCall(branch.condition, (:pre, :initial, :terminal, :sample, :edge, :change, :delay)) &&
           !_ifConditionDependsOnTime(branch.condition)
          local obsNames = Symbol[kw.args[1] for kw in litObsInit]
          push!(initLiterals, :(($(QuoteNode(thisSym)), $(QuoteNode(obsNames)), Any[$([kw.args[2] for kw in litObsInit]...)],
                                 (observed -> $(litInit)))))
        end
        cond = :(ModelingToolkit.SymbolicContinuousCallback(
          ($(hystCond)) => $(affectTuple);
          affect_neg = $(affectNegTuple),
          initialize = $(initAffect),
          reinitializealg = $(_BRANCH_EVENT_REINIT)
        ))
      else
        cond = :(ModelingToolkit.SymbolicContinuousCallback(
          ($(hystCond)) => $(affectTuple);
          affect_neg = $(affectNegTuple),
          reinitializealg = $(_BRANCH_EVENT_REINIT)
        ))
      end
      _dupLiveZc || push!(conditions, cond)
      push!(ivConditions, ivCond)
    end
  end
  #= Create the equations themselves =#
  ifEq = SC.IF_EQUATION(SC.BRANCH[_branchDefinitionsInCalls(b) for b in ifEq.branches])
  local target = 1
  local resEqs = ifEq.branches[target].residualEquations
  #= The number of residuals is the same for both branches. =#
  local nResEqsInTarget::Int = length(resEqs)
  local ifExpressions::Vector{Expr} = Vector{Expr}(undef, nResEqsInTarget)
  #= t0-selected branch: first conditional branch whose condition is TRUE at
     t0 (ivCond stores the negation), else the else branch. Its causalized RHS
     evaluated at the t0 value map seeds soft guesses for the targets; zero
     default guesses put guarded denominators at 0/0 before the init solve. =#
  local condBranches = SC.BRANCH[]
  local elseBranch = nothing
  for branch in ifEq.branches
    if branch.identifier == -1
      elseBranch = branch
    else
      push!(condBranches, branch)
    end
  end
  local selBranch = elseBranch
  for (k, branch) in enumerate(condBranches)
    if k <= length(ivConditions) && !(ivConditions[k])
      selBranch = branch
      break
    end
  end
  local relayGuesses = Expr[]
  #= the cached t0 map and its explicit names, read only (`evalCausalRHSAtT0`): not a copy of them per if-equation =#
  local _t0ValMap::Union{Nothing, Dict{Symbol, Float64}} = nothing
  local _t0Explicit::Set{Symbol} = Set{Symbol}()
  if selBranch !== nothing
    _t0ValMap = MTK_CodeGenerationUtil._t0ValueMapShared(simCode)
    _t0Explicit = MTK_CodeGenerationUtil._t0ExplicitShared(simCode)
  end
  #= Branches that define different variables (a switch with an arc:
     i = Goff*v once the arc is out, v = Ron*i when closed) take the residual form,
     the whole if-equation (pairing by variable and by position must not
     mix); the causal one put each branch's right-hand side on the first
     branch's variable (i = Ron*i). =#
  local branchKeys = [Set{String}(MTK_CodeGenerationUtil._causalLhsKey(last(deCausalize(r, simCode)))
                                  for r in b.residualEquations) for b in ifEq.branches]
  #= every variable of the target branch defined by each branch =#
  local causal::Bool = all(Base.Fix1(issubset, branchKeys[target]), branchKeys)
  for resEqIdx in 1:nResEqsInTarget
    local resEq = resEqs[resEqIdx]
    local lhsExpr = last(deCausalize(resEq, simCode))
    local lhsKey = MTK_CodeGenerationUtil._causalLhsKey(lhsExpr)
    ifExpressions[resEqIdx] =
          :($(causal ? lhsExpr : 0) ~ $(generateIfExpressions(ifEq.branches,
                                                              target,
                                                              resEqIdx,
                                                              identifier,
                                                              simCode;
                                                              subIdentifier = 1,
                                                              lhsKey = lhsKey,
                                                              residualForm = !causal)))
    if causal && _t0ValMap !== nothing && !isempty(selBranch.residualEquations)
      local gv = try
        local selEq = MTK_CodeGenerationUtil._branchResidualForLhs(selBranch, lhsKey, resEqIdx, simCode)
        MTK_CodeGenerationUtil.evalCausalRHSAtT0(
          first(deCausalize(selEq, simCode)), _t0ValMap, _t0Explicit)
      catch _e
        OMBackend._fallback(_e, :ifEquationT0Eval; only = UnsupportedLowering)
        nothing
      end
      gv === nothing || push!(relayGuesses, :($(string(_unwrapBlockExpr(lhsExpr))) => $(gv)))
    end
  end
  #= ifCond variables are discrete parameters (not ODE unknowns), so they do
     not need der() ~ 0 equations. Collect their names and initial values for
     parameter declaration. =#
  local conditionVariableNames::Vector{Tuple{String, Bool}} =
    Tuple{String, Bool}[(string("ifCond", identifier, k), !holds) for (k, holds) in enumerate(ivConditions)]
  local conditionVariables::Vector{Symbol} = Symbol[Symbol(first(c)) for c in conditionVariableNames]
  return IfEquationComponent(conditions, ifExpressions,
                             conditionVariables, conditionVariableNames, pureTimeEvents,
                             relayGuesses, relations, initLiterals)
end

"""
`branch` with its own definitions (`x = e` of its equations) put into its right-hand sides that call a Modelica
function, recursively: the call reads the branch's values, as when the branch's equations are solved in order, not
the iterates of the unknowns it defines (the initialization's guesses, the values before an event's re-solve), where
the call can fail (MSL `Vectors.interpolate` of a zero abscissa vector).
"""
function _branchDefinitionsInCalls(branch::SC.BRANCH)::SC.BRANCH
  any(r -> _callsFunction(r.exp), branch.residualEquations) || return branch
  local defs = Dict{String, SC.Exp}()
  for r in branch.residualEquations
    local e = r.exp
    (e isa SC.BINARY && e.op == SC.OP_SUB && e.exp1 isa SC.EXP_CREF && !_notCopied(e.exp2)) &&
      (defs[SC.crefName(e.exp1.cref)] = e.exp2)
  end
  isempty(defs) && return branch
  local changed::Bool = false
  local eqs::Vector{SC.RESIDUAL_EQUATION} = branch.residualEquations
  for (k, r) in enumerate(branch.residualEquations)
    local e = r.exp
    if e isa SC.BINARY && e.op == SC.OP_SUB && e.exp1 isa SC.EXP_CREF && _callsFunction(e.exp2)
      local budget = Ref(_SUBSTITUTION_BUDGET)
      local rhs = _substituteDefinitions(e.exp2, defs, Set{String}([SC.crefName(e.exp1.cref)]), budget)
      if rhs !== e.exp2 && budget[] >= 0
        changed || (eqs = copy(eqs))
        eqs[k] = SC.RESIDUAL_EQUATION(SC.BINARY(e.exp1, e.op, rhs), r.source, r.attr)
        changed = true
      end
    end
  end
  return changed ? SC.BRANCH(branch.condition, eqs, branch.identifier, branch.targets) : branch
end

"Whether `e` calls a Modelica function."
_callsFunction(@nospecialize(e::SC.Exp))::Bool =
  SC.anyExp(x -> x isa SC.CALL && x.kind in (SC.CALL_FUNCTION, SC.CALL_IMPURE_FUNCTION), e)

"How many definitions one right-hand side takes in; past it the right-hand side is kept as it is."
const _SUBSTITUTION_BUDGET = 64

"""
Whether a definition is not copied into another right-hand side: an impure call (called once per copy), or a built-in
that changes only at events (`integer`, `floor`, ...: a copy is evaluated without the event's value).
"""
_notCopied(@nospecialize(e::SC.Exp))::Bool =
  SC.anyExp(x -> x isa SC.CALL && (x.kind === SC.CALL_IMPURE_FUNCTION ||
                                   x.kind === SC.CALL_BUILTIN && Symbol(x.name) in _EVENT_BUILTINS), e)

const _EVENT_BUILTINS = (:integer, :floor, :ceil, :div, :mod, :rem, :sign, :sample, :edge, :change, :initial,
                         :terminal, :previous, :hold)

"""
`e` with the references to `defs` replaced by their definitions, themselves so replaced; not those in `seen` (a cycle).
Each replacement takes one from `budget`; below zero the caller keeps `e`.
"""
function _substituteDefinitions(@nospecialize(e::SC.Exp), defs::Dict{String, SC.Exp}, seen::Set{String},
                                budget::Base.RefValue{Int})::SC.Exp
  local found = Ref(false)
  local out = SC.mapExp(e) do x
    (x isa SC.EXP_CREF && budget[] >= 0) || return x
    local k = SC.crefName(x.cref)
    local d = get(defs, k, nothing)
    (d === nothing || k in seen) && return x
    found[] = true
    budget[] -= 1
    return _substituteDefinitions(d, defs, union(seen, (k,)), budget)
  end
  return found[] ? out : e
end

"""
Whether a condition calls one of the built-ins `names` (`pre` of a reference is a PRE).
"""
function _conditionHasCall(cond::SC.Exp, names::Tuple{Vararg{Symbol}})::Bool
  return SC.anyExp(cond) do x
    (x isa SC.PRE && :pre in names) || (x isa SC.CALL && x.kind === SC.CALL_BUILTIN && x.name in names)
  end
end
