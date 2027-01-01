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


#= MTK code generation: start conditions, initial equations and algorithms, initial derivatives. =#

"""
  Generates the initial value for the equations.
  Algebraics without an explicit `start =` and without `fixed = true` are
  always skipped — MTK's init solver supplies defaults.
  States and OCC vars emit `0.0` defaults so MTK ODEProblem has a value for
  every unknown, unless `skipDefaultStateStarts` is true (used in the
  final-guess pass when an explicit user start is already pinned elsewhere).
  The initial equations are placed last.
"""
function createStartConditionsEquationsMTK(states::Vector{String}, algebraics::Vector{String}, simCode::SC.SIM_CODE;
                                           skipDefaultStateStarts::Bool = false)::Vector{Expr}
  local algInit = getStartConditionsMTK(algebraics, simCode; skipDefaultStarts = true)
  local stateInit = getStartConditionsMTK(states, simCode; skipDefaultStarts = skipDefaultStateStarts)
  local ieqInit = generateInitialEquations(simCode.initialEquations, simCode)
  return vcat(algInit, stateInit, ieqInit)
end

"""
An initial equation `lhs = rhs`; another kind (an if-equation the lowering left: its
branches do not line up) is refused.
"""
function _initialEquation(ieq::SC.Equation)::SC.EQUATION
  ieq isa SC.EQUATION || unsupported("this initial equation (an if-equation whose branches differ)", ieq)
  return ieq
end

"The variable `v` of `pre(v)`, else nothing."
function _preTargetName(@nospecialize(e::SC.Exp))::Union{Nothing, String}
  e isa SC.PRE && return SC.crefName(e.cref)
  (SC.isBuiltin(e, :pre) && length(e.args) == 1 && e.args[1] isa SC.EXP_CREF) && return SC.crefName(e.args[1].cref)
  return nothing
end

"Whether `e` calls `initial()`."
function _callsInitial(@nospecialize(e::SC.Exp))::Bool
  return SC.anyExp((@nospecialize(x::SC.Exp)) -> SC.isBuiltin(x, :initial), e)
end

"""
The variables whose `pre()` an initial equation `pre(v) = e` gives without giving v (MLS 8.6: v and pre(v) are
unknowns of the initialization): v is assigned by a when-equation's `initial()` branch, which gives v there, or no
when-equation assigns v and no equation reads pre(v): its own equation gives v, which pre(v) does not enter. As
`v = e` beside them, CDL TrueDelay's `pre(u) = false` and `pre(t_next) = time - 1000` contradicted `u = true` and the
`when initial()` branch's `t_next = time + delayTime`; the initialization's least squares moved a unit delay on the
same loop off its fixed start (G36 TrimAndRespond: uniDel.y = 60 for 120). Nothing to compute without an initial
equation on pre().
"""
function _preOnlyTargets(simCode::SC.SIM_CODE)::Set{String}
  local out::Set{String} = Set{String}()
  local candidates::Set{String} = Set{String}()
  for ieq in simCode.initialEquations
    ieq isa SC.EQUATION || continue
    local n::Union{Nothing, String} = _preTargetName(ieq.lhs)
    n === nothing || push!(candidates, n)
  end
  isempty(candidates) && return out
  local assigned::Set{String} = Set{String}()
  local atInit::Set{String} = Set{String}()
  for w::SC.WHEN_EQUATION in simCode.whenEquations
    local b::Union{Nothing, SC.WHEN_STMTS} = w.whenEquation
    while b !== nothing
      local initial::Bool = _callsInitial(b.condition)
      for s in b.body
        (s isa SC.ASSIGN && s.left isa SC.EXP_CREF) || continue
        local n::String = SC.crefName(s.left.cref)
        push!(assigned, n)
        initial && push!(atInit, n)
      end
      b = b.elsewhenPart
    end
  end
  local preRead::Set{String} = Set{String}()
  for r::SC.RESIDUAL_EQUATION in simCode.residualEquations
    SC.foreachExp(r.exp) do x
      local n::Union{Nothing, String} = _preTargetName(x)
      n === nothing || push!(preRead, n)
      nothing
    end
  end
  for n in candidates
    (n in atInit || (!(n in assigned) && !(n in preRead))) && push!(out, n)
  end
  return out
end

"Whether the initial equation `ieq` is `pre(v) = e` of a variable in `preOnly` (`_preOnlyTargets`)."
_givesPreOnly(@nospecialize(ieq::SC.Equation), preOnly::Set{String})::Bool =
  !isempty(preOnly) && ieq isa SC.EQUATION && (local n = _preTargetName(ieq.lhs); n !== nothing && n in preOnly)

"""
  Generates initial equations as Symbolics `lhs ~ rhs` Equation forms suitable
  for passing to MTK's `initialization_eqs` kwarg of `System(...)`. Unlike the
  `=>` pair form (which acts as a guess only), `~` form is a real constraint
  that MTK's initialization solver must satisfy at t=0. Required for models
  with `InitialOutput` init mode (e.g. PID controllers' integrator state).
  The parametric ones the build solved are left out, unless a parameter of one is
  still unbound: then the initialization solves it.
"""
function generateInitialEquationsAsConstraints(initialEqs::Vector{SC.Equation}, simCode::SC.SIM_CODE)::Vector{Expr}
  local result = Expr[]
  local preOnly::Set{String} = _preOnlyTargets(simCode)
  for ieq in initialEqs
    _givesPreOnly(ieq, preOnly) && continue
    if ieq isa SC.ARRAY_EQUATION
      @debug "[MTK GEN: initialConstraints] skipping an array equation (array constraints not yet lowered to scalar `~` form)"
      continue
    end
    (isParametricOnlyEquation(ieq, simCode) && !_readsUnboundParameter(ieq, simCode)) && continue
    local eq = _initialEquation(ieq)
    #= A tuple equation of a call the build did not solve: one constraint per variable of the
       left side, its output (MSL Filter's `({r[1], r[2]}, _, _, _) = roots.lowPass(cr, ...)`
       with cr computed by the initialization; dropped, r kept 0 and the filter's states did
       not move). =#
    local targets = MTK_CodeGenerationUtil._tupleEquationTargets(eq.lhs, eq.rhs)
    if targets !== nothing
      for (target, element, _) in targets
        try
          push!(result, :($(expToJuliaExpMTK(target, simCode)) ~ $(_initialEquationRhs(element, simCode))))
        catch err
          OMBackend._fallback(err, :initialConstraintTuple; only = UnsupportedLowering, impact = :result)
          @warn "[CODEGEN: initialConstraints] failed to lower a tuple element; constraint dropped" target err
        end
      end
      continue
    end
    local lhs = try
      expToJuliaExpMTK(eq.lhs, simCode)
    catch err
      OMBackend._fallback(err, :initialConstraintLhs; only = UnsupportedLowering, impact = :result)
      @warn "[CODEGEN: initialConstraints] failed to lower LHS; constraint dropped" lhs=eq.lhs err
      continue
    end
    local rhs = try
      _initialEquationRhs(eq.rhs, simCode)
    catch err
      OMBackend._fallback(err, :initialConstraintRhs; only = UnsupportedLowering, impact = :result)
      @warn "[CODEGEN: initialConstraints] failed to lower RHS; constraint dropped" rhs=eq.rhs err
      continue
    end
    push!(result, :($lhs ~ $rhs))
  end
  return result
end

"""
The right side of an initial equation, lowered (both of its forms:
generateInitialEquationsAsConstraints, generateInitialEquations). `time` (the independent
variable, in no table: MSL ControlledTanks' `v = time`), an unknown and a parameter without
a binding stay references; a bound parameter and an expression are evaluated at the build,
except where they read a tunable parameter, directly or through a binding: `x = p` and `x =
q` with q = 2 * p kept x(0) for every p.
"""
function _initialEquationRhs(@nospecialize(rhs::SC.Exp), simCode::SC.SIM_CODE)
  rhs isa SC.EXP_CREF || return evalExpression(rhs, simCode; keepTunable = true)
  _isTimeCref(rhs) && return expToJuliaExpMTK(rhs, simCode)
  local entry = get(simCode.stringToSimVarHT, SC.crefName(rhs.cref), nothing)
  (entry === nothing || SC.isStateOrAlgebraic(last(entry)) || !SC.hasBindingExp(last(entry))) &&
    return expToJuliaExpMTK(rhs, simCode)
  _readsTunableParameter(rhs, simCode) && return evalExpression(rhs, simCode; keepTunable = true)
  return evalSimCodeParameter(last(entry), simCode)
end

"""
Whether an equation reads a parameter without a binding (a fixed=false one the build did
not solve).
"""
function _readsUnboundParameter(ieq::SC.Equation, simCode::SC.SIM_CODE)::Bool
  local ht::SC.HT = simCode.stringToSimVarHT
  local unbound = (@nospecialize(x::SC.Exp)) -> x isa SC.CrefExp && _isUnboundParameterName(SC.crefName(x.cref), ht)
  local (lhs, rhs) = equationSides(ieq)
  return SC.anyExp(unbound, lhs) || SC.anyExp(unbound, rhs)
end

"Whether `name` is a scalar parameter of `ht` without a binding."
function _isUnboundParameterName(name::String, ht::SC.HT)::Bool
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
  return entry !== nothing && SC.isScalarParameter(last(entry)) && !SC.hasBindingExp(last(entry))
end

"""
Whether `e` reads a state, an algebraic or a discrete variable, or one the passes eliminated
(in no table).
"""
function _readsUnknown(@nospecialize(e::SC.Exp), simCode::SC.SIM_CODE)::Bool
  local ht::SC.HT = simCode.stringToSimVarHT
  return SC.anyExp((@nospecialize(x::SC.Exp)) -> x isa SC.CrefExp && _isUnknownName(SC.crefName(x.cref), ht), e)
end

"Whether `name` is a state, an algebraic or a discrete variable of `ht`, or in it not at all (but `time`)."
function _isUnknownName(name::String, ht::SC.HT)::Bool
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
  entry === nothing && return name != "time"
  return SC.isStateOrAlgebraic(last(entry)) || SC.isDiscrete(last(entry))
end

"""
    generateInitialEquations(initialEqs, simCode; parameterAssignment = true)

The initial equations as guesses `lhs => rhs` (`lhs = rhs` without `parameterAssignment`), in
their order; the parametric ones the build solved left out. A guess only from what the build
knows: an expression reading an unknown is no value here (an eliminated one is not even
defined: the lowered initial if-equation of CDL SunRiseSet reads cosHou); the equation stays a
constraint. A plain unknown is its variable.
"""
function generateInitialEquations(initialEqs::Vector{SC.Equation}, simCode::SC.SIM_CODE; parameterAssignment::Bool = true)::Vector{Expr}
  local initialEqsExps = Expr[]
  local preOnly::Set{String} = _preOnlyTargets(simCode)
  for ieq in initialEqs
    _givesPreOnly(ieq, preOnly) && continue
    ieq isa SC.ARRAY_EQUATION &&
      error("generateInitialEquations: unexpected unexpanded array equation in initial equations — this is a compiler bug upstream")
    isParametricOnlyEquation(ieq, simCode) && continue
    local eq = _guessOrientation(_initialEquation(ieq), parameterAssignment)
    eq === nothing && continue
    !(eq.rhs isa SC.EXP_CREF) && _readsUnknown(eq.rhs, simCode) && continue
    local lhs = expToJuliaExpMTK(eq.lhs, simCode)
    local rhs = _initialEquationRhs(eq.rhs, simCode)
    push!(initialEqsExps, parameterAssignment ? quote $lhs => $rhs end : quote $lhs = $rhs end)
  end
  return initialEqsExps
end

"""
`eq` as a guess `lhs => rhs`: its sides swapped where only the right is a reference (`0 = x[k]`, as the arrays-kept
route gives Buildings' GroundTemperatureResponse `QAgg_flow = zeros(i)`: the guess `0.0 => x[k]`, a number as key,
and ModelingToolkit's System refused it, validate_given_atomic_array_key(::Float64)); nothing where the left is a
literal still. Unchanged as an equation (`parameterAssignment = false`).
"""
function _guessOrientation(eq::SC.EQUATION, parameterAssignment::Bool)::Union{Nothing, SC.EQUATION}
  parameterAssignment || return eq
  local oriented::SC.EQUATION = !(eq.lhs isa SC.CrefExp) && eq.rhs isa SC.EXP_CREF ?
    SC.EQUATION(eq.rhs, eq.lhs, eq.source, eq.attr) : eq
  oriented.lhs isa Union{SC.ICONST, SC.RCONST, SC.BCONST, SC.SCONST} && return nothing
  return oriented
end

"""
  Given a vector of variables and the simulation code
  extracts the start attributes to generate initial conditions.

If `skipDefaultStarts` is true, variables without explicit start values are skipped.
When false, variables without start values get default 0.0 initialization; with
`fixed = true` and no start, 0.0 in either case (it pins the variable there). A variable without
attributes of its own (attributesGiven: compiler-generated ones) defaults without a warning.
"""
function getStartConditionsMTK(vars::Vector{String}, simCode::SC.SIM_CODE; skipDefaultStarts::Bool = false)::Vector{Expr}
  local startExprs = Expr[]
  isempty(vars) && return startExprs
  #= without the skipping each variable gives one =#
  skipDefaultStarts || sizehint!(startExprs, length(vars))
  local ht = simCode.stringToSimVarHT
  local missingStartWarnings = OrderedSet{String}()
  for var in vars
    local simVar = last(ht[var])
    local varName = simVar.name
    local a = simVar.attributes
    if !SC.attributesGiven(simVar.elementType, a)
      skipDefaultStarts || push!(startExprs, :($(Symbol(varName)) => 0.0))
    elseif a.start isa SC.EXP_CREF
      #= Through expToJuliaExpMTK, so a data structure, a parameter or a subscripted reference
         is each read as such (`pars[name]` held only for a parameter). =#
      push!(startExprs, quote $(Symbol(varName)) => $(expToJuliaExpMTK(SC.EXP_CREF(a.start.cref, SC.TYPE_REAL()), simCode)) end)
    elseif a.start !== nothing
      push!(startExprs, quote $(Symbol(varName)) => $(expToJuliaExpMTK(a.start, simCode)) end)
    elseif a.fixed !== nothing
      (skipDefaultStarts && !SC.isTrueLiteral(a.fixed)) && continue
      push!(startExprs, :($(Symbol(varName)) => 0.0))
    elseif !skipDefaultStarts
      push!(missingStartWarnings, varName)
      push!(startExprs, :($(Symbol(varName)) => 0.0))
    end
  end
  if OMBackend.WARN_MISSING_START_VALUES[] && !isempty(missingStartWarnings)
    local warningList = sort!(collect(missingStartWarnings))
    local maxShown = 20
    local shown = warningList[1:min(end, maxShown)]
    local omitted = length(warningList) - length(shown)
    local summary = "Assumed starting value of 0.0 for $(length(warningList)) variable(s): " * join(shown, ", ")
    omitted > 0 && (summary *= ", ... (+$(omitted) more)")
    @warn summary
  end
  return startExprs
end

"""
    equationDefinedDiscreteNames(simCode)

The discretes an equation defines, not a when-equation: a residual's top-level operand (`d -
rhs`, `rhs + d`, `-d`, `d`), or one lifted into a when-equation on the change of the relations
it reads (`liftedDiscreteNames`).
"""
function equationDefinedDiscreteNames(simCode::SC.SIM_CODE)::Set{String}
  local ht::SC.HT = simCode.stringToSimVarHT
  local defined = Set{String}(liftedDiscreteNames(simCode))
  for eq in simCode.residualEquations
    local e::SC.Exp = eq.exp
    if e isa SC.BINARY && (e.op === SC.OP_SUB || e.op === SC.OP_ADD)
      _addDiscreteName!(defined, e.exp1, ht)
      _addDiscreteName!(defined, e.exp2, ht)
    elseif e isa SC.UNARY && e.op === SC.OP_UMINUS
      _addDiscreteName!(defined, e.exp, ht)
    else
      _addDiscreteName!(defined, e, ht)
    end
  end
  return defined
end

"The name of `e` into `names` where it is a reference to a discrete variable of `ht`."
function _addDiscreteName!(names::Set{String}, @nospecialize(e::SC.Exp), ht::SC.HT)::Nothing
  e isa SC.EXP_CREF || return nothing
  local name::String = SC.crefName(e.cref)
  local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
  (entry !== nothing && last(entry).varKind isa SC.DISCRETE) && push!(names, name)
  return nothing
end

"""
  Emit `lhs ~ rhs` constraint Equations for state vars with `fixed=true` and a
  `start` (0 where it has none: the default start, MLS 4.9.1). Goes into
  `initialization_eqs` so MTK pins them at t=0 rather than treating them as soft
  `guesses` the iteration may override. A `v(fixed = true)` without a start was
  left out: v = xa + 1 started at 1, not 0 (OpenModelica: xa(0) = -1).
"""
function getFixedStartConstraintsMTK(vars::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local result = Expr[]
  local ht = simCode.stringToSimVarHT
  #= a discrete an equation defines: its fixed start is its pre() at the initialization (MLS
     8.6), its value the equation's (MSL OpenTank's ports_m_flow_out(each start = true, each
     fixed = true) = false: v = true overdetermined the tank) =#
  local defined = equationDefinedDiscreteNames(simCode)
  for var in vars
    local simVar = last(ht[var])
    SC.isTrueLiteral(simVar.attributes.fixed) || continue
    simVar.name in defined && continue
    local startExp = something(simVar.attributes.start, SC.RCONST(0.0))
    push!(result, :($(Symbol(simVar.name)) ~ $(expToJuliaExpMTK(startExp, simCode))))
  end
  return result
end

#= Initial algorithms =#

"""
The names an initial algorithm's statement assigns (`lhs`; a for loop's iterator too) and
reads (`rhs`).
"""
function _collectInitAlgNames!(lhs::OrderedSet{String}, rhs::OrderedSet{String}, s::SC.Statement)
  if s isa SC.ASSIGN
    if s.left isa SC.TUPLE
      for e::SC.Exp in s.left.elements
        _addAssignedName!(lhs, e)
      end
    else
      _addAssignedName!(lhs, s.left)
    end
    _addReadNames!(rhs, s.right)
  elseif s isa SC.REINIT
    push!(lhs, SC.crefName(s.stateVar))
    _addReadNames!(rhs, s.value)
  elseif s isa SC.NORETCALL
    _addReadNames!(rhs, s.exp)
  elseif s isa SC.ASSERT
    _addReadNames!(rhs, s.condition)
    _addReadNames!(rhs, s.message)
    _addReadNames!(rhs, s.level)
  elseif s isa SC.TERMINATE
    _addReadNames!(rhs, s.message)
  elseif s isa SC.IF
    for b in s.branches
      _addReadNames!(rhs, b.condition)
      _collectInitAlgNames!(lhs, rhs, b.body)
    end
    _collectInitAlgNames!(lhs, rhs, s.elseBody)
  elseif s isa SC.FOR
    _addReadNames!(rhs, s.iterator.range)
    push!(lhs, String(s.iterator.name))
    _collectInitAlgNames!(lhs, rhs, s.body)
  elseif s isa SC.WHILE
    _addReadNames!(rhs, s.condition)
    _collectInitAlgNames!(lhs, rhs, s.body)
  end
  return lhs
end

function _collectInitAlgNames!(lhs::OrderedSet{String}, rhs::OrderedSet{String}, body::Vector{SC.Statement})
  for s::SC.Statement in body
    _collectInitAlgNames!(lhs, rhs, s)
  end
  return lhs
end

_collectInitAlgNames!(lhs::OrderedSet{String}, rhs::OrderedSet{String}, ia::SC.INITIAL_ALGORITHM) =
  _collectInitAlgNames!(lhs, rhs, ia.statements)

"The names `e` reads into `rhs`."
_addReadNames!(rhs::OrderedSet{String}, @nospecialize(e::SC.Exp))::Nothing = (union!(rhs, SC.allCrefNames(e)); nothing)

"The name the target `e` of an assignment is into `lhs`; nothing for a discarded output."
function _addAssignedName!(lhs::OrderedSet{String}, @nospecialize(e::SC.Exp))::Nothing
  e isa SC.EXP_CREF && push!(lhs, SC.crefName(e.cref))
  return nothing
end

"""
What the code generation evaluated at its start time `SC.BUILD_START_TIME[]` (0 unless
OM.simulate's startTime), for a simulation from another start time. The parametric initial
equations it solved that read `time` are refused (MSL Blocks.Math.Mean's t0 = time); one
reading an unbound parameter is solved by the initialization, at the start time. Start values
reading time: the build's u0, for the generation's start. The ticks of a sample() or a Pulse's
period count from the generation's start (PeriodicCallback's phase: sample(0, 0.25) generated
for 0 and solved from 0.1 ticked at 0.1, 0.35). The early initial algorithms run again at the
start time, refused only where a value differs (a Pulse's count is the same over its first
period). Nothing when there is neither.
"""
function _startTimeGuard(simCode::SC.SIM_CODE)::Expr
  local t0::Float64 = SC.BUILD_START_TIME[]
  local what = String[]
  for ieq in simCode.initialEquations
    (isParametricOnlyEquation(ieq, simCode) && !_readsUnboundParameter(ieq, simCode)) || continue
    local sides = equationSides(ieq)
    any(_expMentionsTime, sides) && append!(what, (c for side in sides for c in SC.allCrefNames(side) if c != "time"))
  end
  for (name, (_, sv)) in simCode.stringToSimVarHT
    local start = sv.attributes.start
    (start !== nothing && _expMentionsTime(start)) && push!(what, name * "'s start value")
  end
  local equationGuard = isempty(what) ? :() :
    :(tspan[1] == $(t0) || OMBackend.unsupported($(string("a start time other than ", t0, " (", join(unique(what), ", "),
                                                           " evaluated at the build, for time ", t0, ")")), tspan[1]))
  local periodicGuard = !_hasPeriodicWhen(simCode) ? :() :
    :(tspan[1] == $(t0) || OMBackend.unsupported($(string("a start time other than ", t0, " with sample() or a periodic source (ticks counted from the start time)")), tspan[1]))
  local algorithmGuard = isempty(_earlyInitialAlgorithms(simCode)) ? :() :
    :(tspan[1] == $(t0) ||
      isequal(Base.invokelatest(__runInitialAlgorithmEarly!, $(t0)), Base.invokelatest(__runInitialAlgorithmEarly!, Float64(tspan[1]))) ||
      OMBackend.unsupported($(string("a start time other than ", t0, " (initial algorithm values evaluated at the build, for time ", t0, ", that differ)")), tspan[1]))
  return quote
    $(equationGuard)
    $(periodicGuard)
    $(algorithmGuard)
  end
end

"""
Whether a when (an elsewhen arm too) is lowered to a PeriodicCallback.
"""
function _hasPeriodicWhen(simCode::SC.SIM_CODE)::Bool
  return any(simCode.whenEquations) do weq
    local arm = weq.whenEquation
    while arm !== nothing
      (_containsSampleCall(arm.condition) || _pulsePeriodicSpec(arm.condition, simCode, arm.body) !== nothing) && return true
      arm = arm.elsewhenPart
    end
    false
  end
end

_expMentionsTime(@nospecialize(e::SC.Exp))::Bool = SC.anyExp(_isTimeCref, e)

"""
The initial algorithms the early pass runs: the sections (`initial algorithm`, an
algorithm's `when initial()`) and the other initial arms; less those reading a derivative:
der() reads the problem, which the early pass runs before. A section reading one is refused
(generateInitialAlgorithmEarlyFunction); the other initial arms the runtime pass runs
(_initialDerivativeReads). Not the sections the runtime pass runs (_lateSections). The other
arms were left out where a model had a section: a table's first next event (MSL CombiTimeTable's
`when {time >= pre(nextTimeEvent), initial()}`) started at 0, and a floor of the table's output
at the start was read with it (ArrayPath.TableSection: k(0) = 0 for -1).
"""
function _earlyInitialAlgorithms(simCode::SC.SIM_CODE)::Vector{SC.INITIAL_ALGORITHM}
  local late = Base.IdSet{SC.INITIAL_ALGORITHM}(_lateSections(simCode))
  local early = filter(ia -> !(ia in late), simCode.initialAlgorithms)
  return any(_readsDerivative, early) ? filter(!_readsDerivative, early) : early
end

"""
    _lateSections(simCode) -> Vector{SC.INITIAL_ALGORITHM}

The sections of assignments only that read a variable the initialization determines (not a parameter, a String,
a fixed start, time, or one the section assigns): the runtime pass runs them, after the initialization, with its
values (generateInitialAlgorithmFunction). The early pass runs before it and refused them: MSL MathBoolean's
OnDelay, `when initial() then delaySignal := u; t_next := time - 1`, its input u connected (BooleanNetwork1).
"""
function _lateSections(simCode::SC.SIM_CODE)::Vector{SC.INITIAL_ALGORITHM}
  local ht = simCode.stringToSimVarHT
  local late = SC.INITIAL_ALGORITHM[]
  for ia in simCode.initialAlgorithms
    (ia.section && all(st -> st isa SC.ASSIGN, ia.statements) && !_readsDerivative(ia)) || continue
    local (lhs, rhs) = (OrderedSet{String}(), OrderedSet{String}())
    _collectInitAlgNames!(lhs, rhs, ia)
    _readsDetermined(rhs, lhs, ht) && push!(late, ia)
  end
  return late
end

"""
Whether one of the names `reads`, not in `assigned`, is of a variable of `ht` that the initialization determines
(`_lateSections`).
"""
function _readsDetermined(reads::OrderedSet{String}, assigned::OrderedSet{String}, ht::SC.HT)::Bool
  for name::String in reads
    (name == "time" || name in assigned) && continue
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
    entry === nothing && continue
    local sv::SC.SIMVAR = last(entry)
    (sv.varKind isa Union{SC.PARAMETER, SC.STRING, SC.DATA_STRUCTURE} || _isFixedStart(sv)) || return true
  end
  return false
end

"""
Whether an initial algorithm reads der().
"""
function _readsDerivative(ia::SC.INITIAL_ALGORITHM)::Bool
  #= a Ref: a flag the closure sets is boxed =#
  local found::Base.RefValue{Bool} = Base.RefValue{Bool}(false)
  SC.foreachStatementExp((@nospecialize(e::SC.Exp)) -> (found[] = found[] || containsDerCall(e); nothing), ia.statements)
  return found[]
end

"""
  Emit `Expr`s that push init-algorithm-derived (state => value) pairs into the
  `finalInitialValues` vector inside Model(). Mirrors `emitInitAlgConstraintAppends`
  but the push target is the u0-pair list (consumed by `ODEProblem(...; u0 = ...)`)
  rather than `initialization_eqs`. The merge is required because the pure-ODE
  branch of the ODEProblem build skips MTK's init solver, so the init-eq alone
  would not propagate the init-algorithm value into u0. An existing start entry is
  replaced (not appended): a lifted discrete with both a start value and an
  init-algorithm value left a duplicate key in the u0 pair list (which dropped other
  entries during splitInitialValues).
"""
function emitInitAlgU0Appends(simCode::SC.SIM_CODE)::Vector{Expr}
  isempty(simCode.initialAlgorithms) && return Expr[]
  local early::Vector{SC.INITIAL_ALGORITHM} = _earlyInitialAlgorithms(simCode)
  local lhsNames = OrderedSet{String}()
  local rhsNames = OrderedSet{String}()
  foreach(ia -> _collectInitAlgNames!(lhsNames, rhsNames, ia), early)
  local targets::Vector{InitAlgTarget} = _initAlgTargets(lhsNames, simCode, _initAlgIterators(early))
  local appends = Vector{Expr}(undef, length(targets))
  for (i, (_, el, _)) in enumerate(targets)
    local qn = QuoteNode(Symbol(el))
    appends[i] = :(if haskey(_algResults, $(qn))
                       OMBackend.CodeGeneration._replaceInitialValue!(fiv, $(Symbol(el)), _algResults[$(qn)])
                     end)
  end
  return appends
end

"""
`v => value` in the initial values `fiv`, in place of any other value of `v` (emitInitAlgU0Appends). A function, not
a closure in each append: the build function's lowering is quadratic in its closures (MSL BatchPlant's 181 appends
took 0.8 s of its 2.4 s).
"""
function _replaceInitialValue!(fiv::AbstractVector, v, value)
  filter!(p -> !isequal(p.first, v), fiv)
  push!(fiv, v => value)
  return fiv
end

"""
The value an initial algorithm section reads for the fixed variable `name`: its start (0
without one, MLS 4.9.1), evaluated at the build. A start that does not evaluate there (a
Modelica function's call) is refused, and one that reads a tunable parameter is an error as
a direct read is (the pass runs once, at the build): both were read as 0.0 (y0 := x + 1
gave 1 for `x(start = twice(p), fixed = true)`, OpenModelica 3).
"""
function _fixedStartForInitialAlgorithm(name::String, sv::SC.SIMVAR, simCode::SC.SIM_CODE)::Float64
  local start = sv.attributes.start
  start === nothing && return 0.0
  _readsTunableParameter(start, simCode) &&
    throw(ArgumentError("the start value of $(name), read by an initial algorithm, reads a tunable parameter; " *
                        "the initial algorithm is evaluated when the model is compiled, so it would keep its compiled value"))
  local v = SC.tryEvalNumeric(start, simCode)
  v === nothing || return v
  local folded = _foldParameterBindStatic(start, simCode)
  folded === nothing || return folded
  #= Calls and if-expressions (`sqrt(p) + exp(0 * p)`, `if p > 0 then 2 else 3`). =#
  local evaluated = OMBackend._tryOr(() -> evalExpression(start, simCode), nothing, :initAlgStartEval)
  local parts = evaluated isa Expr && evaluated.head === :block ?
    filter(a -> !(a isa LineNumberNode), evaluated.args) : Any[evaluated]
  local value = isempty(parts) ? nothing : last(parts)
  value isa Real ||
    OMBackend.unsupported("an initial algorithm reading a fixed variable whose start does not evaluate at the build", name)
  return Float64(value)
end

"""
A variable's start value in the early pass: its start attribute, a literal or an expression
that evaluates (`start = x0`, a parameter); else its literal start (0.0 without one).
"""
function _initAlgStartValue(sv::SC.SIMVAR, simCode::SC.SIM_CODE)::Float64
  local start = sv.attributes.start
  start === nothing && return 0.0
  local v = SC.tryEvalNumeric(start, simCode)
  return v === nothing ? _readStartAttributeAsLiteral(sv) : v
end

"The element variables of one-dimensional arrays by the arrays' identifiers (`_arrayElementIndex`)."
const ArrayElements = Dict{String, Vector{Tuple{String, Int}}}

"A target of an initial algorithm (`_initAlgTargets`): the assigned name, the variable, its index into the assigned value."
const InitAlgTarget = Tuple{String, String, Union{Nothing, Int}}

"""
    _arrayElementIndex(simCode) -> ArrayElements

The element variables of the one-dimensional arrays, each with its one literal index (`x[1]`, `x[2]` of `x`; a 2-D
array's not), in the order of their indices, by the array's identifier: the variables whose references are subscripted
on their last part only, by one index, the reference without it the array's. One pass over the variables.
"""
function _arrayElementIndex(simCode::SC.SIM_CODE)::ArrayElements
  local index::ArrayElements = ArrayElements()
  for (key::String, entry::Tuple{Int, SC.SIMVAR}) in simCode.stringToSimVarHT
    local ref::Union{Nothing, SC.IR.ComponentRef} = last(entry).ref
    (ref === nothing || SC.IR.isMember(ref.parts[end])) && continue
    local subscripts::Vector{SC.IR.Subscript} = SC.IR.subscripts(ref)
    length(subscripts) == 1 || continue
    local k::Union{Nothing, Int} = SC.IR.literalIndex(only(subscripts))
    k === nothing && continue
    push!(get!(Vector{Tuple{String, Int}}, index, SC.identifierOf(simCode, SC.IR.withoutLastSubscripts(ref))), (key, k))
  end
  foreach(elements::Vector{Tuple{String, Int}} -> sort!(elements; by = last), values(index))
  return index
end

"""
The non-parameter variables that the assignments to `lhsNames` set, as (assigned name,
variable, index into the assigned value): the name itself (index nothing), or for an array
its element variables by one index (`_arrayElementIndex`, made at the first array, or passed as
`elements`: `x := {1, 2, 3}`; a 2-D array's are not matched). A for loop's iterator (`iterators`,
also among the assigned names) is no variable, even where an array of its name is. An array
parameter is refused (captured as one number; none in MSL 3.2.3: 14 initial algorithms).
"""
function _initAlgTargets(lhsNames::Union{OrderedSet{String}, Vector{String}}, simCode::SC.SIM_CODE,
                         iterators::Set{String} = Set{String}(); parameters::Bool = false,
                         elements::Union{Nothing, ArrayElements} = nothing)::Vector{InitAlgTarget}
  local ht::SC.HT = simCode.stringToSimVarHT
  local out = InitAlgTarget[]
  for name::String in lhsNames
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
    if entry !== nothing
      _addInitAlgTarget!(out, (name, name, nothing), last(entry), parameters)
    elseif !(name in iterators)
      elements === nothing && (elements = _arrayElementIndex(simCode))
      local ofArray::Union{Nothing, Vector{Tuple{String, Int}}} = get(elements, name, nothing)
      ofArray === nothing && continue
      for (el, k) in ofArray
        _addInitAlgTarget!(out, (name, el, k), last(ht[el]), parameters)
      end
    end
  end
  return out
end

"""
The `target` of the variable `sv` into `out`: not a parameter's unless `parameters`; an array parameter is refused
(`_initAlgTargets`).
"""
function _addInitAlgTarget!(out::Vector{InitAlgTarget}, target::InitAlgTarget, sv::SC.SIMVAR, parameters::Bool)::Nothing
  parameters || !(sv.varKind isa SC.PARAMETER) || return nothing
  SC.isArrayParameter(sv) && OMBackend.unsupported("an initial algorithm assigning an array parameter", first(target))
  push!(out, target)
  return nothing
end

"""
The iterators of the for loops of the initial algorithms `early` (`_earlyInitialAlgorithms`).
"""
function _initAlgIterators(early::Vector{SC.INITIAL_ALGORITHM})::Set{String}
  local out::Set{String} = Set{String}()
  for ia in early
    _forIterators!(out, ia.statements)
  end
  return out
end

"The iterators of the for-statements in `body` (nested ones too) into `out`."
function _forIterators!(out::Set{String}, body::Vector{SC.Statement})::Nothing
  for s::SC.Statement in body
    if s isa SC.FOR
      push!(out, String(s.iterator.name))
      _forIterators!(out, s.body)
    elseif s isa SC.IF
      for b in s.branches
        _forIterators!(out, b.body)
      end
      _forIterators!(out, s.elseBody)
    elseif s isa SC.WHILE
      _forIterators!(out, s.body)
    end
  end
  return nothing
end

"""
  Emit `Expr`s that conditionally push init-algorithm-derived constraints into
  the local `_eqs` vector inside `_buildInitialConstraintEqs`. Each emitted line
  looks like `haskey(_algResults, :T_start) && push!(_eqs, T_start ~ _algResults[:T_start])`.
"""
function emitInitAlgConstraintAppends(simCode::SC.SIM_CODE)::Vector{Expr}
  isempty(simCode.initialAlgorithms) && return Expr[]
  local early::Vector{SC.INITIAL_ALGORITHM} = _earlyInitialAlgorithms(simCode)
  local lhsNames = OrderedSet{String}()
  local rhsNames = OrderedSet{String}()
  foreach(ia -> _collectInitAlgNames!(lhsNames, rhsNames, ia), early)
  local targets::Vector{InitAlgTarget} = _initAlgTargets(lhsNames, simCode, _initAlgIterators(early); parameters = true)
  local appends = Vector{Expr}(undef, length(targets))
  for (i, (_, el, _)) in enumerate(targets)
    local qn = QuoteNode(Symbol(el))
    appends[i] = :(haskey(_algResults, $(qn)) &&
                     push!(_eqs, $(Symbol(el)) ~ _algResults[$(qn)]))
  end
  return appends
end

"""
der(x) as the builtin call der(x), which the algorithmic translator emits as a call (a
function has no derivatives): _initialDerivativeReads reads its value from the problem.
"""
_derAsCall(e::SC.Exp)::SC.Exp =
  SC.mapExp((@nospecialize(x::SC.Exp)) ->
              x isa SC.DER ?
                SC.CALL(:der, SC.Exp[SC.EXP_CREF(x.cref, SC.TYPE_REAL())], SC.TYPE_REAL(), SC.CALL_BUILTIN) : x, e)

"""
der(x) in a runtime initial algorithm (the initial() arm of a relation on a derivative,
MSL FluxTubes' `asc = der(Hstat) > 0`) reads the derivative from the problem
(_initialDerivative); there is no `der` function.
"""
function _initialDerivativeReads(@nospecialize(ex))
  ex isa Expr || return ex
  if ex.head === :call && length(ex.args) == 2 && ex.args[1] === :der
    local x = _blockValue(ex.args[2])
    x isa Symbol && return :(OMBackend.CodeGeneration._initialDerivative(LATEST_PROBLEM, $(QuoteNode(x))))
  end
  return Expr(ex.head, map(_initialDerivativeReads, ex.args)...)
end

_callsDer(@nospecialize(ex)) = ex isa Expr && ((ex.head === :call && ex.args[1] === :der) || any(_callsDer, ex.args))

"The value of a `begin #= line =# x end` the algorithm lowering wraps expressions in."
function _blockValue(@nospecialize(ex))
  (ex isa Expr && ex.head === :block) || return ex
  local body = filter(a -> !(a isa LineNumberNode), ex.args)
  return length(body) == 1 ? _blockValue(body[1]) : ex
end

"""
The derivative of the variable `name` at `problem`'s start values: the runtime initial
algorithm runs before the solve. A discrete cluster's start pass evaluates such a relation
again on the solved state.
"""
function _initialDerivative(problem, name::Symbol)
  local sys = problem.f.sys
  local d = ModelingToolkit.Differential(ModelingToolkit.get_iv(sys))(getproperty(sys, name))
  local f = _buildObservedFunction(sys, d)
  return Float64(f(problem.u0, problem.p, first(problem.tspan)))
end

"""
pre(v) at the initialization: the value an initial equation `pre(v) = e` gives (`given`, `_initialPreValues`), else
v's start value (MLS 3.7.3). The runtime pass runs a `when initial()` body after the early pass, which set v already:
`n = pre(n) + 1` gave 2.
"""
function _preAtInitialization(@nospecialize(e::SC.Exp), simCode::SC.SIM_CODE, given::Dict{String, SC.Exp})::SC.Exp
  return SC.mapExp(e) do @nospecialize(x::SC.Exp)
    local name = _preReadName(x)
    name === nothing && return x
    local value::Union{Nothing, SC.Exp} = get(given, name, nothing)
    value === nothing || return value
    local entry = get(simCode.stringToSimVarHT, name, nothing)
    entry === nothing ? x : SC.RCONST(_readStartAttributeAsLiteral(last(entry)))
  end
end

"pre(v) where an initial equation `pre(v) = e` gives it (`given`, `_initialPreValues`): that `e`."
_preGivenAtInitialization(@nospecialize(e::SC.Exp), given::Dict{String, SC.Exp})::SC.Exp =
  isempty(given) ? e : SC.mapExp((@nospecialize(x::SC.Exp)) -> (local n = _preReadName(x);
                                                               n === nothing ? x : get(given, n, x)), e)

"""
The initial equations `pre(v) = e` whose `e`, its parameters folded, reads nothing but time: v => e. A `when initial()`
body reads pre(v) as that (`pre(t) = -inf`, not t's start).
"""
function _initialPreValues(simCode::SC.SIM_CODE)::Dict{String, SC.Exp}
  local out::Dict{String, SC.Exp} = Dict{String, SC.Exp}()
  for ieq in simCode.initialEquations
    ieq isa SC.EQUATION || continue
    local name::Union{Nothing, String} = _preTargetName(ieq.lhs)
    name === nothing && continue
    local value::SC.Exp = _substituteBoundParameters(ieq.rhs, simCode)
    all(==("time"), SC.allCrefNames(value)) || continue
    out[name] = value
  end
  return out
end

"""
Both initialization passes run at the initialization: initial() is true (a body that reads
it, MSL Fluid PumpingSystem's TriggeredTrapezoid: UndefVarError `initial`).
"""
_initialIsTrue(@nospecialize(e::SC.Exp))::SC.Exp = SC.mapExp((@nospecialize(x::SC.Exp)) ->
                SC.isBuiltin(x, :initial) ? SC.BCONST(true) : x, e)

"""
A statement of a runtime initial algorithm (the initial arms of when-equations) as Julia
for module-top eval inside `__runInitialAlgorithm!`: the parameters folded to their
bindings (_substituteBoundParameters) and lowered with the algorithmic translator, so no
Symbolics bindings are needed at the initialization; initial() true and pre(v) the value of an initial equation
`pre(v) = c`, else v's start.

An assignment to a parameter and a reinit write `LATEST_PROBLEM`; an assignment to another
variable is collected in `_hard`, which simulate turns into hard start values of the
unknowns (`remake(prob; u0 = …)`). A `terminate()` (under its if-statement's condition) ends the solve at its start
(`__TERMINATE_AT_START`, simulateFromBuild). The function runs after the ODEProblem is constructed
(`simulate(...)` in the generated module), so LATEST_PROBLEM is in scope. Without this, the
left side stayed at its default (0): `T_start := startTime + count*period` in the trapezoid
signal source was dropped, breaking every model that relies on `initial algorithm` to seed
states. An assert of level error stops the simulation, as an equation's does (on the
initialization's values).
"""
function _initialWhenOpToJulia(wStmt::SC.Statement, simCode::SC.SIM_CODE,
                               renamedNames::OrderedSet{String}, given::Dict{String, SC.Exp})::Expr
  local sub = (@nospecialize(e::SC.Exp)) ->
                _substituteBoundParameters(_preAtInitialization(_initialIsTrue(_derAsCall(e)), simCode, given), simCode)
  local lowerAlg = (@nospecialize(e::SC.Exp)) -> _initialDerivativeReads(_renameAlgIdentifiers(
    _resolveModelicaCallTargets(AlgorithmicCodeGeneration.inCodeView(() -> AlgorithmicCodeGeneration.expToJuliaExpAlg(sub(e)), simCode)),
    renamedNames, ""))
  if wStmt isa SC.NORETCALL
    return :($(lowerAlg(wStmt.exp)); nothing)
  elseif wStmt isa SC.ASSIGN
    local name = SC.crefNameOf(wStmt.left)
    name === nothing && return :($(lowerAlg(wStmt.right)); nothing)
    local sym = Symbol(name)
    local entry = get(simCode.stringToSimVarHT, name, nothing)
    if entry !== nothing && last(entry).varKind isa SC.PARAMETER
      return :($(sym) = $(lowerAlg(wStmt.right)); LATEST_PROBLEM.ps[$(QuoteNode(sym))] = $(sym); nothing)
    end
    return :($(sym) = $(lowerAlg(wStmt.right));
             try
               _hard[getproperty(LATEST_REDUCED_SYSTEM, $(QuoteNode(sym)))] = $(sym)
             catch _e
               OMBackend._fallback(_e, :initialWhenHardStart)
               nothing
             end;
             nothing)
  elseif wStmt isa SC.REINIT
    _refuseInitialReinit(wStmt)
  elseif wStmt isa SC.ASSERT
    local cond = lowerAlg(wStmt.condition)
    local msg = lowerAlg(wStmt.message)
    local violated = AlgorithmicCodeGeneration.isWarningAssertionLevel(wStmt.level) ?
      :(OMBackend.CodeGeneration.assertWarningAtInitialization($(msg))) :
      :(throw(OMBackend.CodeGeneration.ModelicaAssertionError(LATEST_PROBLEM.tspan[1], string($(msg)), $(string(wStmt.condition)))))
    return :(if !($cond); $(violated); end; nothing)
  elseif wStmt isa SC.TERMINATE
    #= the solve ends at its start (simulateFromBuild), as OpenModelica's at the initialization =#
    return :(__TERMINATE_AT_START[] === nothing && (__TERMINATE_AT_START[] = string($(lowerAlg(wStmt.message)))); nothing)
  elseif wStmt isa SC.IF
    local chain::Expr = Expr(:block, Expr[_initialWhenOpToJulia(x, simCode, renamedNames, given) for x in wStmt.elseBody]...,
                             :nothing)
    for b in Iterators.reverse(wStmt.branches)
      local holds::Expr = :(OMBackend.CodeGeneration.boolValue($(lowerAlg(b.condition))))
      chain = Expr(:if, holds, Expr(:block, Expr[_initialWhenOpToJulia(x, simCode, renamedNames, given) for x in b.body]...,
                                    :nothing), chain)
    end
    return chain
  end
  unsupported("initial when-statement variant", wStmt)
end

"""
A statement of an initial arm in the procedural body of `__runInitialAlgorithmEarly!`
(where the model has no initial algorithm section): an assignment `_alg_<lhs> = <rhs>`
(`local` at the first one of its left side), the right side's names renamed
(`_renameAlgIdentifiers`) so they bind to the let-block's locals, not to the module-level
Symbolics bindings of the same name.
"""
function _initialWhenOpToJuliaEarly(wStmt::SC.Statement, simCode::SC.SIM_CODE,
                                    renamedNames::OrderedSet{String}, seenLHS::OrderedSet{String},
                                    given::Dict{String, SC.Exp})::Expr
  local sub = (@nospecialize(e::SC.Exp)) ->
                _substituteBoundParameters(_preGivenAtInitialization(_initialIsTrue(e), given), simCode)
  local lowerAlg = (@nospecialize(e::SC.Exp)) -> _renameAlgIdentifiers(
    _resolveModelicaCallTargets(AlgorithmicCodeGeneration.inCodeView(() -> AlgorithmicCodeGeneration.expToJuliaExpAlg(sub(e)), simCode)),
    renamedNames)
  if wStmt isa SC.NORETCALL
    return :($(lowerAlg(wStmt.exp)); nothing)
  elseif wStmt isa SC.ASSIGN
    local name = SC.crefNameOf(wStmt.left)
    name === nothing && return :($(lowerAlg(wStmt.right)); nothing)
    local algSym = Symbol("_alg_" * name)
    name in seenLHS && return :($(algSym) = $(lowerAlg(wStmt.right)); nothing)
    push!(seenLHS, name)
    return :(local $(algSym) = $(lowerAlg(wStmt.right)); nothing)
  elseif wStmt isa SC.ASSERT
    return :(if !($(lowerAlg(wStmt.condition))); @warn "Modelica assert() during init (early)" message=$(lowerAlg(wStmt.message)); end)
  elseif wStmt isa SC.TERMINATE
    return :(@info "Modelica terminate() during init (early)" message=$(lowerAlg(wStmt.message)))
  elseif wStmt isa SC.REINIT
    _refuseInitialReinit(wStmt)
  end
  #= A block, not the symbol `nothing` (the statements are an Expr vector). =#
  return Expr(:block, :nothing)
end

"""
reinit in a `when initial()` body: OpenModelica ignores it (x keeps its start), the early
pass failed, the runtime pass set it. None in MSL 3.2.3.
"""
_refuseInitialReinit(wStmt::SC.REINIT) = OMBackend.unsupported("reinit in a when initial() body", SC.crefName(wStmt.stateVar))

"""
Modelica function calls in algorithm code are `Base.invokelatest(Name, ...)` with Name bound
in OMBackend.CodeGeneration (createModelicaFunctionWrapper), which a function body runs in.
The early initial algorithm runs in the model's module, where Name is undefined: qualify it.
(MSL WriteRealMatrixToFile: `when initial() then success1 := writeRealMatrix(...)` raised
UndefVarError, swallowed, and success1..4 stayed false.)
"""
function _qualifyInvokedFunctions(@nospecialize(ex))
  ex isa Expr || return ex
  local args = map(_qualifyInvokedFunctions, ex.args)
  if ex.head === :call && length(args) >= 2 && _isInvokeLatest(args[1]) && args[2] isa Symbol
    args[2] = Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)), QuoteNode(args[2]))
  end
  return Expr(ex.head, args...)
end

"""
    generateInitialAlgorithmEarlyFunction(simCode) -> Expr

Emit `function __runInitialAlgorithmEarly!(t0 = SC.BUILD_START_TIME[]) -> Dict{Symbol, Float64}` that executes
the initial algorithms of `_earlyInitialAlgorithms` procedurally at module-load time
(Modelica §11.4: statements run sequentially, the left side's final value becomes the
variable's initial value).

A section is lowered with `AlgorithmicCodeGeneration.generateStatements`, the path of the
algorithm sections and function bodies (if, for, while, assert, reinit), another initial arm
statement by statement (`_initialWhenOpToJuliaEarly`); either renamed (`_renameAlgIdentifiers`)
to prefix every name with `_alg_`, so the locals do not collide with the Symbolics `Num`
bindings of the same name in the surrounding model scope.

The body is wrapped in `let time = t0 ... end` (the build runs it for its start, _startTimeGuard
again for the start time). A name the right sides read gets a pre-seeded `_alg_<name>`: a
parameter its statically folded binding, a String its value, a fixed variable its start,
another its start or 0.0; every left side starts at its start value. After the body, each left
side's final value is captured into the returned `Dict{Symbol, Float64}` (an entry that is not
a number is skipped). A body that throws returns no results (a fallback); the runtime `remake`
path remains for reads whose post-init value differs from the start attribute.
"""
function generateInitialAlgorithmEarlyFunction(simCode::SC.SIM_CODE)::Expr
  #= der() reads the problem, which the early pass runs before (none in MSL 3.2.3; skipped, its
     targets kept their start values). =#
  local readsDer = count(ia -> ia.section && _readsDerivative(ia), simCode.initialAlgorithms)
  readsDer > 0 && OMBackend.unsupported("an initial algorithm reading der()", readsDer)
  local lhsNames = OrderedSet{String}()
  local rhsNames = OrderedSet{String}()
  #= What the sections read (not the other initial arms). =#
  local sectionReads = OrderedSet{String}()
  local early = _earlyInitialAlgorithms(simCode)
  for ia in early
    _collectInitAlgNames!(lhsNames, rhsNames, ia)
    ia.section && _collectInitAlgNames!(OrderedSet{String}(), sectionReads, ia)
  end
  #= With a section, an arm that throws (a call that fails before the initialization) gives up its
     own values only, not the section's. =#
  local guardArms = any(ia -> ia.section, early)
  local noEarlyPass = quote
    function __runInitialAlgorithmEarly!(t0::Float64 = $(SC.BUILD_START_TIME[]))
      return Dict{Symbol, Float64}()
    end
  end
  isempty(lhsNames) && isempty(rhsNames) && return noEarlyPass
  local ht = simCode.stringToSimVarHT
  local renamedNames = union(lhsNames, rhsNames)
  push!(renamedNames, "time")
  #= one per name read or assigned, less the parameters without a value =#
  local prefetches = sizehint!(Expr[], length(renamedNames))
  local unfoldedParameter = false
  for name in setdiff(rhsNames, lhsNames)
    name == "time" && continue
    #= A name the backend eliminated (folded by constant propagation, an alias, an
       RHS-equivalent variable) was read as 0.0: `s := sum(v)` gave 0 and `r := w2 + 1` 1
       (OpenModelica 12 and 2). None in MSL 3.2.3, whose initial algorithms read parameters and
       time. =#
    local inSection = name in sectionReads
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
    if entry === nothing
      inSection && OMBackend.unsupported("an initial algorithm reading a variable the backend eliminated", name)
      push!(prefetches, :(local $(Symbol("_alg_" * name)) = 0.0))
      continue
    end
    local sv::SC.SIMVAR = last(entry)
    if sv.varKind isa SC.PARAMETER
      local paramLit = SC.hasBindingExp(sv) ?
        _foldParameterBindStatic(sv.varKind.bindExp, simCode) : nothing
      if paramLit === nothing
        #= A parameter the initialization computes (fixed = false, no binding): the section's
           results were dropped with the expected UndefVarError below (`s := k + 1`, k = x: s =
           0, OpenModelica 4). =#
        inSection && SC.isScalarParameter(sv) && !SC.hasBindingExp(sv) &&
          OMBackend.unsupported("an initial algorithm reading a parameter the initialization computes", name)
        #= No static value (an array parameter, a binding that does not fold): no local, so a
           statement that reads it throws an UndefVarError, which the body's catch expects
           (below). The statements that do not read it still give their values. =#
        unfoldedParameter = true
        continue
      end
      push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(paramLit)))
      continue
    end
    #= An external object or a record (a table's `tableID`): its module-level value
       (createDataStructureAssignments). It was read as its start, 0.0, the table's call threw,
       and the pass gave no values: the floors of a table's output started at 0 (Buildings CDL
       Integers.Validation.Less, `reaToInt.y` 0 at t = 0 for -1). =#
    if sv.varKind isa SC.DATA_STRUCTURE && sv.varKind.bindExp !== nothing
      push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(Symbol(sv.name))))
      continue
    end
    #= A String parameter (the MSL TraceSubstances sensors' `substanceName`;
       ReadRealMatrixFromFile's `file = loadResource(...)`): its literal, or the module-level
       value its binding gives (createStringParameterAssignments, as the runtime pass reads
       it). It was read as its start, 0.0. =#
    if sv.varKind isa SC.STRING
      local b = sv.varKind.bindExp
      b === nothing && OMBackend.unsupported("an initial algorithm reading a String without a value", name)
      push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(b isa SC.SCONST ? b.value : Symbol(sv.name))))
      continue
    end
    #= A variable the initialization determines: the pass runs before it, and its start value
       is no value (`q := z + 1` with `initial equation z = 5` gave 1, OpenModelica 6). A fixed
       one has its start value. Outside a section its start value, evaluated: a parameter
       (`x(start = x0)`) was read as 0.0. =#
    if !inSection
      push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(_initAlgStartValue(sv, simCode))))
      continue
    end
    _isFixedStart(sv) || OMBackend.unsupported("an initial algorithm reading a variable the initialization determines", name)
    push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(_fixedStartForInitialAlgorithm(name, sv, simCode))))
  end
  #= An assigned variable starts at its start value: read before it is assigned, and what an
     untaken branch leaves (an initial algorithm determines all its left-hand sides). An array,
     the vector of its elements' starts. =#
  local iterators::Set{String} = _initAlgIterators(early)
  local elements::Union{Nothing, ArrayElements} = nothing
  for name in lhsNames
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
    local start = if entry !== nothing
      _initAlgStartValue(last(entry), simCode)
    else
      elements === nothing && (elements = _arrayElementIndex(simCode))
      local elems = _initAlgTargets([name], simCode, iterators; elements)
      local starts = zeros(isempty(elems) ? 0 : maximum(last, elems))
      for (_, el, k) in elems
        starts[k] = _initAlgStartValue(last(ht[el]), simCode)
      end
      isempty(elems) ? 0.0 : Expr(:vect, starts...)
    end
    push!(prefetches, :(local $(Symbol("_alg_" * name)) = $(start)))
  end
  local stmts = Expr[]
  local seenLHS = copy(lhsNames)
  local given::Dict{String, SC.Exp} = _initialPreValues(simCode)
  for ia in early
    if ia.section
      for s in AlgorithmicCodeGeneration.inCodeView(() -> AlgorithmicCodeGeneration.generateStatements(ia.statements), simCode)
        push!(stmts, _qualifyInvokedFunctions(_renameAlgIdentifiers(s, renamedNames)))
      end
    else
      local ops = Expr[_qualifyInvokedFunctions(_initialWhenOpToJuliaEarly(op, simCode, renamedNames, seenLHS, given))
                       for op in ia.statements]
      guardArms ? push!(stmts, :(try
                                   $(ops...)
                                 catch _e
                                   OMBackend._fallback(_e, :initAlgEarlyArm; impact = :result)
                                 end)) : append!(stmts, ops)
    end
  end
  #= A safety net: _earlyInitialAlgorithms leaves out the sections reading a derivative (der()
     reads the problem, which the early pass runs before; the other statements alone would
     make wrong initialization constraints). =#
  any(_callsDer, stmts) && return noEarlyPass
  #= with the array elements' index where the starts above made it =#
  local targets::Vector{InitAlgTarget} = _initAlgTargets(lhsNames, simCode, iterators; parameters = true, elements)
  local captures = Vector{Expr}(undef, length(targets))
  for (i, (name, el, k)) in enumerate(targets)
    local algSym = Symbol("_alg_" * name)
    local qn = QuoteNode(Symbol(el))
    captures[i] = :(try; _results[$(qn)] = Float64($(k === nothing ? algSym : :($(algSym)[$(k)]))); catch _e; OMBackend._fallback(_e, :initAlgEarlyCapture); nothing; end)
  end
  return quote
    function __runInitialAlgorithmEarly!(t0::Float64 = $(SC.BUILD_START_TIME[]))
      local _results = Dict{Symbol, Float64}()
      try
        let time = t0
          $(prefetches...)
          $(stmts...)
          $(captures...)
        end
      catch _err
        OMBackend._fallback(_err, :initAlgEarlyBody; impact = :result,
                            expect = $(unfoldedParameter ? :UndefVarError : :(Union{})))
      end
      return _results
    end
  end
end

"""
The Boolean references an assignment's right side reads.
"""
function _collectBoolRhsCrefs!(names::OrderedSet{String}, op::SC.Statement)::OrderedSet{String}
  op isa SC.ASSIGN || return names
  SC.foreachExp(e -> e isa SC.EXP_CREF && e.ty isa SC.TYPE_BOOL && push!(names, SC.crefName(e.cref)), op.right)
  return names
end

"Whether the runtime initial algorithm (`generateInitialAlgorithmFunction`) has a `terminate()`."
function _initialTerminates(simCode::SC.SIM_CODE)::Bool
  #= the late sections once, not per section =#
  local late::Union{Nothing, Base.IdSet{SC.INITIAL_ALGORITHM}} = nothing
  for ia in simCode.initialAlgorithms
    any(_hasTerminate, ia.statements) || continue
    ia.section || return true
    late === nothing && (late = Base.IdSet{SC.INITIAL_ALGORITHM}(_lateSections(simCode)))
    ia in late && return true
  end
  return false
end

_hasTerminate(s::SC.Statement)::Bool =
  s isa SC.TERMINATE ||
  (s isa SC.IF && any(_hasTerminate, Iterators.flatten((Iterators.flatten(b.body for b in s.branches), s.elseBody))))

"""
    generateInitialAlgorithmFunction(simCode) -> Expr

Emit a `function __runInitialAlgorithm!(t0 = 0.0) ... end` whose body executes once during
the initialization: the initial arms of the when-equations (not the sections: the early pass
emits control-flow-correct `initialization_eqs` for their left sides; but those of `_lateSections`). Parameter literals are
in the bodies already (the SimCode lowering inlines them), so no module-scope parameter
bindings are needed here. A no-op stub when the model has none. `__TERMINATE_AT_START` holds the message of a
`terminate()` it reached (`_initialTerminates`).
"""
function generateInitialAlgorithmFunction(simCode::SC.SIM_CODE)::Expr
  local noRuntimePass = quote
    function __runInitialAlgorithm!(t0::Float64 = 0.0)
      return Dict{Any, Any}()
    end
  end
  local late = Base.IdSet{SC.INITIAL_ALGORITHM}(_lateSections(simCode))
  local whenAlgorithms = filter(ia -> !ia.section || ia in late, simCode.initialAlgorithms)
  isempty(whenAlgorithms) && return noRuntimePass
  local lhsNames = OrderedSet{String}()
  local rhsNames = OrderedSet{String}()
  local boolNames = OrderedSet{String}()
  #= the targets an arm reads itself (`n := n + 1`, a swap's temporaries) =#
  local selfRead = OrderedSet{String}()
  for ia in whenAlgorithms
    local (armLhs, armRhs) = (OrderedSet{String}(), OrderedSet{String}())
    _collectInitAlgNames!(armLhs, armRhs, ia)
    union!(selfRead, intersect(armLhs, armRhs))
    for op in ia.statements
      _collectInitAlgNames!(lhsNames, rhsNames, op)
      _collectBoolRhsCrefs!(boolNames, op)
    end
  end
  local renamedNames = union(lhsNames, rhsNames)
  push!(renamedNames, "time")
  local given::Dict{String, SC.Exp} = _initialPreValues(simCode)
  local stmts = Expr[_initialWhenOpToJulia(op, simCode, renamedNames, given) for ia in whenAlgorithms for op in ia.statements]
  isempty(stmts) && return noRuntimePass
  #= Pre-fetch every non-parameter right-side reference. Names that ALSO appear as left sides
     still need a fetch because Julia compiles `x = if c then v else x end` with `x` as a
     function-local: the else-branch reads `x` before the assignment completes and throws
     UndefVarError. Self-referential if-expressions come from the algorithm lifter when a
     non-when algorithm contains an if/elseif chain whose else-branches keep a discrete left
     side's previous value. =#
  local fetches = sizehint!(Expr[], length(rhsNames))
  local ht = simCode.stringToSimVarHT
  for name in rhsNames
    name == "time" && continue
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, name, nothing)
    if entry !== nothing
      local sv::SC.SIMVAR = last(entry)
      if name in selfRead && !(sv.varKind isa Union{SC.PARAMETER, SC.DATA_STRUCTURE, SC.STRING}) &&
         sv.attributes.start isa Union{Nothing, SC.NumberLiteral}
        #= a target an arm reads itself reads its pre() value, at the initialization its start (MLS 11.1.2): the
           problem holds the early pass's results already (`when {initial(), sample(...)} then n := n + 1` gave 2);
           a start that is no literal, the problem's value as before. Another arm's target read here is the
           initialization's value (OnDelay's `delaySignal := u` of u's own arm read u's start, false) =#
        local start::Float64 = _readStartAttributeAsLiteral(sv)
        local initialValue::Any = sv.elementType isa SC.TYPE_INTEGER ? Int(round(start)) :
          sv.elementType isa SC.TYPE_BOOL ? start != 0 : sv.elementType isa SC.TYPE_ENUM ? max(1, Int(round(start))) : start
        push!(fetches, Expr(:local, Expr(:(=), Symbol(name), initialValue)))
        continue
      end
      if sv.varKind isa SC.PARAMETER
        #= A parameter without a binding (fixed = false, set by the initialization: MSL 4
           DCPowerSupply's vLim from its initial algorithm) is no module global: its value is the
           problem's. =#
        if SC.isScalarParameter(sv) && sv.varKind.bindExp === nothing
          local psym = Symbol(name)
          push!(fetches, quote
            local $(psym)
            try
              $(psym) = LATEST_PROBLEM.ps[$(QuoteNode(psym))]
            catch _e
              OMBackend._fallback(_e, :initAlgGetpValue)
              push!(_unfetched, $(QuoteNode(psym)))
            end
          end)
        end
        continue
      end
      if sv.varKind isa Union{SC.DATA_STRUCTURE, SC.STRING}
        push!(fetches, Expr(:local, Expr(:(=), Symbol(name), :(getfield(@__MODULE__, $(QuoteNode(Symbol(sv.name))))))))
        continue
      end
      #= A discrete Real as it is, an Integer as an Int. An enumeration (Logic) is an array
         index: MTK's initialization may leave it at 0, which BoundsErrors on 1-based index
         vectors (INV3S's UX01Conv[iNV3S_enable]; NXFER), so it is clamped to 1. Every discrete
         was rounded and clamped (`n = m + 5`, m = -2: n = 6, OpenModelica 3; a discrete Real 0.3
         read as 1). Not a Boolean: the clamp made false true (an ideal thyristor's `fire`).
         One the problem does not have stays unassigned, as below (it was 1). =#
      if sv.varKind isa SC.DISCRETE && !(name in boolNames) && !_isBoolDiscreteName(name, simCode)
        local sym = Symbol(name)
        local value = sv.elementType isa SC.TYPE_REAL ? :(Float64(_raw)) :
          sv.elementType isa SC.TYPE_INTEGER ? :(Int(round(Float64(_raw)))) : :(max(1, Int(round(Float64(_raw)))))
        push!(fetches, quote
          local $(sym)
          try
            local _raw = ModelingToolkit.SciMLBase.getu(LATEST_PROBLEM, $(QuoteNode(sym)))(LATEST_PROBLEM)
            $(sym) = $(value)
          catch _e
            OMBackend._fallback(_e, :initAlgGetuFetch)
            push!(_unfetched, $(QuoteNode(sym)))
          end
        end)
        continue
      end
    end
    #= Non-discrete variables (Real states, algebraic variables) and local algorithm
       temporaries not in the table: fetched as Float64, no index clamp. One the problem does
       not have stays unassigned: a temporary is assigned before it is read, and a read of a
       variable the backend eliminated is refused below (it was 0.0: `s = sum(v)` of a folded v
       gave 0, OpenModelica 12). =#
    local sym = Symbol(name)
    push!(fetches, quote
      local $(sym)
      try
        $(sym) = Float64(ModelingToolkit.SciMLBase.getu(LATEST_PROBLEM, $(QuoteNode(sym)))(LATEST_PROBLEM))
      catch _e
        OMBackend._fallback(_e, :initAlgGetuValue)
        push!(_unfetched, $(QuoteNode(sym)))
      end
    end)
  end
  #= `time` the start time (t0): it shadows `Base.time` (a UNIX-time function), which the
     bodies that read `time` (trapezoid sources' `count := integer((time - startTime) /
     period)`) subtracted from (a MethodError). `_hard` collects (symbolic_var => value) pairs
     for each assignment to a non-parameter variable: simulate() passes it to `remake(prob;
     u0=…, initializealg=NoInit())` so MTK treats the values as hard initial conditions
     (Modelica §11.2), not guesses. =#
  local fn::Expr = quote
    function __runInitialAlgorithm!(t0::Float64 = 0.0)
      local _hard = Dict{Any, Any}()
      local _unfetched = Symbol[]
      let time = t0
        $(fetches...)
        try
          $(stmts...)
        catch _e
          (_e isa UndefVarError && _e.var in _unfetched) &&
            OMBackend.unsupported("a when initial() body reading a variable that is not in the solved system", _e.var)
          rethrow()
        end
      end
      return _hard
    end
  end
  _initialTerminates(simCode) || return fn
  #= the message of a terminate() the initial algorithm reached (the solve ends at its start), cleared as it starts =#
  local def::Expr = only(filter(x -> x isa Expr && x.head === :function, fn.args))
  pushfirst!(def.args[2].args, :(__TERMINATE_AT_START[] = nothing))
  return quote
    const __TERMINATE_AT_START = Ref{Union{Nothing, String}}(nothing)
    $fn
  end
end
