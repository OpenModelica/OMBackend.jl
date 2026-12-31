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

#= Discrete-time equations as when-equations (the previous backend's discreteSynthesis.jl):
   a discrete variable changes only at events (MLS 8.6). =#

#= Booleans for the relations of compound when-conditions =#

"""
    booleanizeWhenConditions!(model)

A when-condition that combines relations (`x > 0.3 and y > 0.5`, `x < 0.2 or x > 0.6`, `not
x > 0.5`) fires when the combination becomes true, its relations read at their crossings
(MLS 8.5). The callbacks have a crossing for one relation: each relation of such a condition
with a continuous operand becomes a Boolean variable defined by it (`__whenConditionK = x >
0.3`, an equation `liftDiscreteEquations!` lifts), and the when is on Booleans, fired on an
edge. A single relation keeps its own lowering. Left alone: conditions with `sample()` or
`terminal()`, and relations calling `pre()`, `edge()` or `change()` (self-scheduling time
whens). A vector of triggers `{c1, c2}` fires at each element's rising edge: an element that
is not a Boolean variable, a constant, `initial()`, `sample()` or a reading of `pre()`, `edge()`,
`change()` becomes one defined by it.
"""
function booleanizeWhenConditions!(model::IR.Model)::IR.Model
  for p in model.continuous
    booleanizeWhenConditions!(model.variables, p)
  end
  for mode in model.modes
    booleanizeWhenConditions!(mode.variables, mode.system)
  end
  return model
end

function booleanizeWhenConditions!(variables::IR.VariableSet, partition::IR.Partition)::Nothing
  isempty(variables) && return nothing
  any(eq -> eq isa IR.WHEN_EQUATION && any(needsConditionBooleans, eq.branches), partition.equations) || return nothing
  local known = knownNames(variables)
  local count = Ref(0)
  local define = e -> begin
    local name::Symbol
    while true
      count[] += 1
      name = Symbol("__whenCondition", count[])
      haskey(variables, name) || break
    end
    push!(variables, IR.Variable(name, IR.T_BOOLEAN(), IR.DISCRETE(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION,
                                 false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :booleanizeWhenConditions))
    local lhs = IR.CREF(IR.ComponentRef(name, IR.T_BOOLEAN()), IR.T_BOOLEAN())
    push!(partition.equations, IR.SCALAR_EQUATION(lhs, e, IR.T_BOOLEAN(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
    return lhs
  end
  local rewriteBranch = b -> begin
    if isVectorCondition(b)
      return IR.WhenBranch(IR.Expression[isTriggerAtom(t) ? t : define(t) for t in b.triggers], b.atInitial, b.atTerminal, b.body)
    end
    return isCompoundCondition(b) ? IR.WhenBranch(IR.Expression[booleanizedCondition(b.triggers[1], known, define)], false, false, b.body) : b
  end
  for eq in partition.equations
    eq isa IR.WHEN_EQUATION || continue
    #= the equations `define` appends are no when-equations =#
    eq.branches = IR.WhenBranch[rewriteBranch(b) for b in eq.branches]
  end
  return nothing
end

"""
The compound when-condition `e` (`booleanizeWhenConditions!`) with each relation of a continuous operand outside pre(),
edge() and change() replaced by the Boolean `define` defines for it; through and, or, not.
"""
function booleanizedCondition(e::IR.Expression, known::Set{Symbol}, define::Function)::IR.Expression
  e isa IR.LBINARY && return IR.LBINARY(booleanizedCondition(e.exp1, known, define), e.op, booleanizedCondition(e.exp2, known, define))
  e isa IR.LUNARY && return IR.LUNARY(e.op, booleanizedCondition(e.exp, known, define))
  (e isa IR.RELATION && hasContinuousOperand(e, known) && !callsAnyOf(e, (:pre, :edge, :change))) && return define(e)
  return e
end

"A when-branch whose condition is a vector `{c1, c2, ...}` (`initial()` and `terminal()` count)."
isVectorCondition(b::IR.WhenBranch)::Bool = length(b.triggers) + b.atInitial + b.atTerminal > 1

"Whether a branch's condition gets Boolean variables: a compound one, or a vector with an element that is not a trigger."
needsConditionBooleans(b::IR.WhenBranch)::Bool =
  isVectorCondition(b) ? !all(isTriggerAtom, b.triggers) : isCompoundCondition(b)

"A condition combining relations with and, or, not, without `sample()` or `terminal()`."
function isCompoundCondition(b::IR.WhenBranch)::Bool
  (length(b.triggers) == 1 && !b.atTerminal && !b.atInitial) || return false
  local c = b.triggers[1]
  callsAnyOf(c, (:sample, :terminal)) && return false
  return c isa IR.LBINARY || c isa IR.LUNARY
end

"""
An element of a vector of triggers kept as it is: a Boolean variable, a constant, `sample()`,
and an expression reading `pre()`, `edge()` or `change()` (the MSL tables' self-scheduling
`time >= pre(nextTimeEvent)`).
"""
isTriggerAtom(e::IR.Expression)::Bool =
  e isa IR.CREF || e isa IR.BOOLEAN || isBuiltinCallOf(e, (:initial, :sample, :terminal)) ||
  callsAnyOf(e, (:pre, :edge, :change))

"Whether `e` calls one of the built-ins `names`."
callsAnyOf(@nospecialize(e::IR.Expression), names::Tuple{Vararg{Symbol}})::Bool =
  IR.anyExp(x -> x isa IR.CALL && x.name in names, e)

#= Discrete equations as when-clusters =#

"""
    Candidate(name, lhs, rhs, source, equation)

A discrete equation `lhs = rhs` (Boolean, Integer, enumeration) whose right-hand side is a
discrete-time expression, with the name of its variable.
"""
struct Candidate
  name::Symbol
  lhs::IR.CREF
  rhs::IR.Expression
  source::IR.Source
  equation::IR.Equation
end

withRhs(c::Candidate, rhs::IR.Expression)::Candidate = Candidate(c.name, c.lhs, rhs, c.source, c.equation)

"""
The attributes of a lifted cluster's when-equation (`emitCluster!`): discrete equations (`EQ_DISCRETE`, evaluated at
events), as a when-equation on their relations' events; the array code runs it at every pass of every event
(`SimCode.EQ_ATTR`'s `everyEvent`: OpenModelica's discrete equations, pre() the initial values after the
initialization, a member's pre() read followed).
"""
const LIFTED_CLUSTER = IR.EquationAttributes(IR.EQ_DISCRETE, false, nothing, false)

"""
    liftDiscreteEquations!(model)

The discrete definitions of the equations (MLS 17.4.4: a discrete variable defined by
`v = e`, `e` a discrete-time expression, keeps its value between events) as an initial
when-equation (its value at the initialization) and a when-equation on `change()` of the
relations with a continuous operand in `e`, after the other equations. Definitions that
reference each other (the Coulomb friction's `{startForward, locked, stuck}`) are one cluster,
in topological order, its siblings inlined (a definition without relations is event-driven
through its siblings' relations). Left as equations: aliases `a = b` (they define neither
side; the definitions read through them), sample triggers only when-equations read, variables
with more than one definition, cyclic clusters, clusters without an event source (but a
latch on `pre()` or one with `edge()`/`change()`), the definitions of clocked partitions'
variables.
"""
function liftDiscreteEquations!(model::IR.Model)::IR.Model
  for p in model.continuous
    liftDiscreteEquations!(model.variables, p)
  end
  for mode in model.modes
    liftDiscreteEquations!(mode.variables, mode.system)
  end
  return model
end

function liftDiscreteEquations!(variables::IR.VariableSet, partition::IR.Partition)::Nothing
  (isempty(partition.equations) || isempty(variables)) && return nothing
  local known = knownNames(variables)
  local starts = startValues(variables)
  local constants = initialConstants(partition.initialEquations, known)
  partition.equations = first(liftDiscreteEquations(partition.equations, known, starts, constants, variables))
  return nothing
end

"""
Discrete-time predicate: no continuous Real dependence outside a relation (relations are event
sources, their operands may be continuous).
"""
function isDiscreteTime(@nospecialize(e::IR.Expression), known::Set{Symbol})::Bool
  e isa IR.RELATION && return true
  e isa IR.LBINARY && return isDiscreteTime(e.exp1, known) && isDiscreteTime(e.exp2, known)
  e isa IR.LUNARY && return isDiscreteTime(e.exp, known)
  e isa Union{IR.BOOLEAN, IR.INTEGER, IR.REAL, IR.STRING, IR.ENUM_LITERAL} && return true
  e isa IR.ARRAY && return all(x -> isDiscreteTime(x, known), e.elements)
  e isa IR.ARRAY_CONSTRUCTOR && return isDiscreteTime(e.body, known)
  if e isa IR.CALL
    e.name in (:pre, :initial, :change, :edge, :sample, :noEvent) && return true
    #= a pure function of the model of discrete-time arguments with relations among them: MSL 4's
       Batteries PulseSeries, `on1 = oneTrue({time >= Tstart1[k] and time < Tstart1[k] + T1 for k in
       1:n1})`, was left an equation, its relations made no events, and the steps passed over the
       pulses. One of discrete variables only stays an equation, as before: lifted, MSL
       IntegerNetwork1's `y = expr[firstTrueIndex(u)]` read a parameter array by a runtime index in
       an affect, and StateGraph ShowCompositeStep's `suspend = anyTrue({...}) or ...` had its
       initialization row on an alias outside the lifted names =#
    return !e.attributes.builtin && !e.attributes.impure && !isempty(e.arguments) &&
           all((@nospecialize(a::IR.Expression)) -> isDiscreteTime(a, known), e.arguments) &&
           any((@nospecialize(a::IR.Expression)) ->
                 IR.anyExp((@nospecialize(x::IR.Expression)) -> x isa IR.RELATION, a),
               e.arguments)
  end
  e isa IR.IF_EXPRESSION && return isDiscreteTime(e.condition, known) && isDiscreteTime(e.thenExp, known) &&
                                   isDiscreteTime(e.elseExp, known)
  e isa IR.CREF && return e.cref.name in known || !isRealType(e.ty)
  return false
end

"A discrete definition `v = e` (an equation not classified yet), or `nothing`."
function candidateOf(eq::IR.Equation, known::Set{Symbol})::Union{Nothing, Candidate}
  (eq isa IR.SCALAR_EQUATION && eq.attributes.kind === IR.EQ_UNKNOWN) || return nothing
  local lhs = eq.lhs
  (lhs isa IR.CREF && (isDiscreteType(lhs.ty) || isDiscreteType(lhs.cref.parts[end].ty))) || return nothing
  local name = lhs.cref.name
  (name === :time || name in known) && return nothing
  isDiscreteTime(eq.rhs, known) || return nothing
  #= array constructors over constant ranges as their arrays (`unroll`): the when-body reads the elements
     (`Tstart1[2]`), not the scalarized array's name =#
  return Candidate(name, lhs, unroll(eq.rhs), eq.source, eq)
end

"""
`sample(...)`, or a conjunction with one `sample()` conjunct and no other `sample()`
(Buildings' plotters: `sampleTrigger = active and sample(t0, samplePeriod)`).
"""
function isSampleTrigger(@nospecialize(e::IR.Expression))::Bool
  local conjuncts::Vector{IR.Expression} = andOperands!(IR.Expression[], e)
  local isSample = x -> IR.isBuiltinCall(x, :sample)
  return count(isSample, conjuncts) == 1 && !any(c -> !isSample(c) && callsAnyOf(c, (:sample,)), conjuncts)
end

"The operands of the conjunction `e` (`a and b and c`: a, b, c; another expression: itself), pushed onto `out`."
function andOperands!(out::Vector{IR.Expression}, @nospecialize(e::IR.Expression))::Vector{IR.Expression}
  if e isa IR.LBINARY && e.op === IR.AND
    andOperands!(out, e.exp1)
    andOperands!(out, e.exp2)
  else
    push!(out, e)
  end
  return out
end

"Per name, how many equations other than when-equations mention it."
function readsOutsideWhens(equations::AbstractVector{IR.Equation})::Dict{Symbol, Int}
  local counts = Dict{Symbol, Int}()
  for eq in equations
    eq isa IR.WHEN_EQUATION && continue
    local refs = Set{Symbol}()
    IR.foreachExp(e -> e isa IR.CREF && push!(refs, e.cref.name), eq)
    foreach(r -> counts[r] = get(counts, r, 0) + 1, refs)
  end
  return counts
end

"The start values of the variables that have one: `pre(v)` before the first event (MLS 8.6.2)."
function startValues(variables::IR.VariableSet)::Dict{Symbol, IR.Expression}
  local out = Dict{Symbol, IR.Expression}()
  for v in variables
    v.attributes.start === nothing && continue
    IR.elementType(v.ty) isa IR.ScalarType || continue
    out[v.name] = v.attributes.start
  end
  return out
end

"""
The initial equations' constants (`initialConstants`): values and `pre()` values by name, each in their order; and the
`pre()` values that are expressions.
"""
const InitialConstants = NamedTuple{(:values, :valueOrder, :pre, :preOrder, :preExpressions),
                                    Tuple{Dict{Symbol, IR.Expression}, Vector{Symbol}, Dict{Symbol, IR.Expression}, Vector{Symbol},
                                          Dict{Symbol, IR.Expression}}}

"""
    initialConstants(initialEquations, known)

The initial equations that fix a variable or a `pre()` value to a literal or a parameter
(`pre(y) = pre_y_start`, the MSL Hysteresis and Pre blocks): `values` (name => value) and `pre`
(name => value for `pre(name) = value`); `preExpressions`: name => value for `pre(name) = value` of another value (`pre(b) = x > 0.5`
of a state x).
"""
function initialConstants(initialEquations::Vector{IR.Equation}, known::Set{Symbol})::InitialConstants
  local values = Dict{Symbol, IR.Expression}()
  local valueOrder = Symbol[]
  local pre = Dict{Symbol, IR.Expression}()
  local preOrder = Symbol[]
  local preExpressions = Dict{Symbol, IR.Expression}()
  local isValue = e -> e isa Union{IR.BOOLEAN, IR.INTEGER, IR.REAL, IR.ENUM_LITERAL} || (e isa IR.CREF && e.cref.name in known)
  for eq in initialEquations
    eq isa IR.SCALAR_EQUATION || continue
    for (a, b) in ((eq.lhs, eq.rhs), (eq.rhs, eq.lhs))
      if !isValue(b)
        local n = preArgument(a)
        n === nothing || (preExpressions[n] = b)
        continue
      end
      if a isa IR.CREF
        haskey(values, a.cref.name) || push!(valueOrder, a.cref.name)
        values[a.cref.name] = b
      else
        local x = preArgument(a)
        x === nothing && continue
        haskey(pre, x) || push!(preOrder, x)
        pre[x] = b
      end
    end
  end
  return (values = values, valueOrder = valueOrder, pre = pre, preOrder = preOrder, preExpressions = preExpressions)
end

"The name `n` of `pre(n)`, else `nothing`."
preArgument(e::IR.Expression)::Union{Nothing, Symbol} =
  (IR.isBuiltinCall(e, :pre) && e.arguments[1] isa IR.CREF) ? e.arguments[1].cref.name : nothing

"The alias sets of the discrete aliases `a = b`, in the aliases' order."
function aliasSets(aliases::Vector{Tuple{Symbol, Symbol}})::Vector{Vector{Symbol}}
  local names = Symbol[]
  local adjacent = Dict{Symbol, Vector{Symbol}}()
  for (a, b) in aliases
    #= a name is in `names` once it is a key of `adjacent` =#
    local nextToA::Vector{Symbol} = get!(() -> (push!(names, a); Symbol[]), adjacent, a)
    local nextToB::Vector{Symbol} = get!(() -> (push!(names, b); Symbol[]), adjacent, b)
    b in nextToA || push!(nextToA, b)
    a in nextToB || push!(nextToB, a)
  end
  return connectedComponents(names, adjacent)
end

"The connected components over the undirected graph `adjacent`, in the order of `names`."
function connectedComponents(names::Vector{Symbol}, adjacent::Dict{Symbol, Vector{Symbol}})::Vector{Vector{Symbol}}
  local seen = Set{Symbol}()
  local components = Vector{Symbol}[]
  for start in names
    start in seen && continue
    local component = Symbol[]
    local stack = Symbol[start]
    push!(seen, start)
    while !isempty(stack)
      local n = pop!(stack)
      push!(component, n)
      local next::Union{Nothing, Vector{Symbol}} = get(adjacent, n, nothing)
      next === nothing && continue
      for m in next
        m in seen || (push!(seen, m); push!(stack, m))
      end
    end
    push!(components, component)
  end
  return components
end

"name => the name of its alias set's definition, for the sets with exactly one definition among the candidates."
function aliasDefinitions(candidates::Dict{Symbol, Candidate}, sets::Vector{Vector{Symbol}})::Dict{Symbol, Symbol}
  local definitionOf = Dict{Symbol, Symbol}()
  for set in sets
    local defs = filter(n -> haskey(candidates, n), set)
    length(defs) == 1 || continue
    foreach(n -> definitionOf[n] = only(defs), set)
  end
  return definitionOf
end

"""
Each candidate's right-hand side reading the definition of an alias set in place of its
aliases (`pre()` included: an alias holds at every instant), so the clusters do not depend on
how the connects are oriented.
"""
function readThroughAliases!(candidates::Dict{Symbol, Candidate}, definitionOf::Dict{Symbol, Symbol})::Nothing
  isempty(definitionOf) && return nothing
  local subst = (@nospecialize(e::IR.Expression)) -> begin
    e isa IR.CREF || return e
    local d = get(definitionOf, e.cref.name, e.cref.name)
    return d === e.cref.name ? e : IR.CREF(candidates[d].lhs.cref, e.ty)
  end
  for n in collect(keys(candidates))
    candidates[n] = withRhs(candidates[n], IR.mapExp(subst, candidates[n].rhs))
  end
  return nothing
end

"""
The start lookup that folds `pre()` at the initialization, and the names whose `pre()` the
initial equations fix: on the definitions' names (a start only an alias carries is the
definition's); `pre(n) = v`; and `pre(n)` of a candidate `m = pre(n)` whose value an initial
equation fixes, directly or through an alias (the StateGraph InitialStep).
"""
function initialPreValues(starts::Dict{Symbol, IR.Expression}, names::Vector{Symbol}, candidates::Dict{Symbol, Candidate},
                          sets::Vector{Vector{Symbol}}, definitionOf::Dict{Symbol, Symbol}, constants::InitialConstants)
  local fixed = Symbol[]
  (isempty(sets) && isempty(constants.values) && isempty(constants.pre)) && return (starts, fixed)
  local lookup = copy(starts)
  local valueOf = Dict{Symbol, IR.Expression}()
  for set in sets
    local d = get(definitionOf, first(set), nothing)
    if d !== nothing && !haskey(starts, d)
      local i = findfirst(n -> haskey(starts, n), set)
      i === nothing || (lookup[d] = starts[set[i]])
    end
    local j = findfirst(n -> haskey(constants.values, n), set)
    j === nothing || foreach(n -> valueOf[n] = constants.values[set[j]], set)
  end
  for x in constants.preOrder
    local d = get(definitionOf, x, x)
    lookup[d] = constants.pre[x]
    d in fixed || push!(fixed, d)
  end
  for n in names
    local x = preArgument(candidates[n].rhs)
    x === nothing && continue
    local v = get(constants.values, n, get(valueOf, n, nothing))
    v === nothing && continue
    lookup[x] = v
    x in fixed || push!(fixed, x)
  end
  return (lookup, fixed)
end

"""
The variables `fixed` whose pre() the initial equations fix (`initialPreValues`) with that value as their start: what
pre() of a discrete variable is before the first event (MLS 8.6). The equation names an alias where the definition's
pre() is read: MSL's RSFlipFlop, `pre(pre.u) = pre_u_start` with `pre.u = nor.y`; pre(nor.y) was false at the start,
and the flip-flop started set and stayed so (Clocked LogicalSample's conjunctive clock never ticked). A start with
fixed = true stays.
"""
function initialPreAsStart!(variables::IR.VariableSet, fixed::Vector{Symbol}, values::Dict{Symbol, IR.Expression})::Nothing
  for n in fixed
    local v::Union{Nothing, IR.Variable} = get(variables, n, nothing)
    v === nothing && continue
    local a::IR.VariableAttributes = v.attributes
    (a.fixed isa IR.BOOLEAN && a.fixed.value) && continue
    v.attributes = IR.VariableAttributes(values[n], a.fixed, a.nominal, a.min, a.max, a.unit, a.displayUnit, a.quantity, a.stateSelect)
  end
  return nothing
end

"The names of `restrict` referenced anywhere in `e` (`pre()` included), in order."
function namesReferenced(@nospecialize(e::IR.Expression), restrict::Set{Symbol})::Vector{Symbol}
  return namesReferenced!(Symbol[], e, restrict)
end

"`namesReferenced` onto `out`: the subexpressions' names first."
function namesReferenced!(out::Vector{Symbol}, @nospecialize(x::IR.Expression), restrict::Set{Symbol})::Vector{Symbol}
  for c::IR.Expression in IR.children(x)
    namesReferenced!(out, c, restrict)
  end
  x isa IR.CREF && x.cref.name in restrict && !(x.cref.name in out) && push!(out, x.cref.name)
  return out
end

"The names of `restrict` referenced outside any `pre()`: the topological order's edges."
function namesReferencedOutsidePre(@nospecialize(e::IR.Expression), restrict::Set{Symbol})::Vector{Symbol}
  return namesReferencedOutsidePre!(Symbol[], e, restrict)
end

"`namesReferencedOutsidePre` onto `out`: a reference before its subexpressions' names."
function namesReferencedOutsidePre!(out::Vector{Symbol}, @nospecialize(x::IR.Expression), restrict::Set{Symbol})::Vector{Symbol}
  IR.isBuiltinCall(x, :pre) && return out
  x isa IR.CREF && x.cref.name in restrict && !(x.cref.name in out) && push!(out, x.cref.name)
  for c::IR.Expression in IR.children(x)
    namesReferencedOutsidePre!(out, c, restrict)
  end
  return out
end

"""
`e` with each sibling read outside `pre()`, `edge()` and `change()` replaced by its inlined
right-hand side: `pre(sibling)` keeps reading the value before the event, and `edge()` and
`change()` read `pre()` of their argument, which must stay a variable.
"""
inlineSiblings(e::IR.Expression, subst::Dict{Symbol, IR.Expression})::IR.Expression =
  IR.mapExpTopDown(e) do @nospecialize(x::IR.Expression)
    isBuiltinCallOf(x, (:pre, :edge, :change)) && return (x, false)
    if x isa IR.CREF
      local value::Union{Nothing, IR.Expression} = get(subst, x.cref.name, nothing)
      value === nothing || return (value, false)
    end
    return (x, true)
  end

"The most nodes a lifted cluster's member has with its siblings inlined (`emitCluster!`)."
const MAX_INLINED_CLUSTER = 100_000

"""
The node count of `inlineSiblings(e, subst)` from the members' counts `sizes` (a sibling read outside `pre()`,
`edge()` and `change()` counts as its inlined right-hand side), at most `MAX_INLINED_CLUSTER + 1`: counted on the
members' own right-hand sides, not on the inlined trees.
"""
function inlinedSize(@nospecialize(e::IR.Expression), sizes::Dict{Symbol, Int})::Int
  isBuiltinCallOf(e, (:pre, :edge, :change)) && return 1
  if e isa IR.CREF
    local size::Int = get(sizes, e.cref.name, 0)
    size == 0 || return size
  end
  local n::Int = 1
  for c::IR.Expression in IR.children(e)
    n = min(n + inlinedSize(c, sizes), MAX_INLINED_CLUSTER + 1)
  end
  return n
end

"""
`e` with `pre(n)` for `n` in `members` replaced by its value at the initialization (for one
without a start value, its type's default: `false`, `0`, the first literal).
"""
foldPreOfMembers(e::IR.Expression, members::Set{Symbol}, starts::Dict{Symbol, IR.Expression})::IR.Expression =
  IR.mapExpTopDown(e) do @nospecialize(x::IR.Expression)
    if IR.isBuiltinCall(x, :pre)
      local a = x.arguments[1]
      (a isa IR.CREF && a.cref.name in members) && return (get(() -> defaultStart(a.ty), starts, a.cref.name), false)
      return (x, false)
    end
    return (x, true)
  end

"The start value of a discrete variable without one (MLS 4.8.1): `false`, `0`, the enumeration's first literal, `0.0`."
function defaultStart(ty::IR.ModelicaType)::IR.Expression
  local t = IR.elementType(ty)
  t isa IR.T_INTEGER && return IR.INTEGER(0)
  t isa IR.T_ENUMERATION && return IR.dimensionIndex(IR.DIM_ENUM(t), 1)
  t isa IR.T_REAL && return IR.REAL(0.0)
  return IR.BOOLEAN(false)
end

"""
The topological order of a cluster by its references outside `pre()` (a member after the
members it reads), the names ready at each step in the previous backend's name order;
`nothing` for a cycle (the cluster is left as equations).
"""
function topologicalOrder(cluster::Vector{Symbol}, candidates::Dict{Symbol, Candidate})::Union{Nothing, Vector{Symbol}}
  #= one member: its reads of itself are no edges =#
  length(cluster) == 1 && return cluster
  local members = Set{Symbol}(cluster)
  local indegree = Dict{Symbol, Int}(n => 0 for n in cluster)
  local successors = Dict{Symbol, Vector{Symbol}}(n => Symbol[] for n in cluster)
  for n in cluster, d in namesReferencedOutsidePre(candidates[n].rhs, members)
    d === n && continue
    push!(successors[d], n)
    indegree[n] += 1
  end
  #= each name's key once; the ready names kept sorted by it: a name that becomes ready goes after those of a key not
     greater (`searchsortedlast`), the order a stable sort of the queue after each step gave =#
  local key = Dict{Symbol, String}(n => legacyName(candidates[n].lhs.cref) for n in cluster)
  local queue = sort!([n for n in cluster if indegree[n] == 0]; by = n -> key[n])
  local queueKeys = String[key[n] for n in queue]
  local order::Vector{Symbol} = Vector{Symbol}(undef, length(cluster))
  local ordered::Int = 0
  while !isempty(queue)
    local n = popfirst!(queue)
    popfirst!(queueKeys)
    ordered += 1
    order[ordered] = n
    for m in successors[n]
      local left::Int = indegree[m] - 1
      indegree[m] = left
      if left == 0
        local keyOfM::String = key[m]
        local at::Int = searchsortedlast(queueKeys, keyOfM) + 1
        insert!(queue, at, m)
        insert!(queueKeys, at, keyOfM)
      end
    end
  end
  return ordered == length(cluster) ? order : nothing
end

"The variables a body reads through `pre()`, `edge()` or `change()`, once each."
function preReads(body::Vector{Tuple{IR.CREF, IR.Expression, IR.Source}})::Vector{IR.CREF}
  local found::Vector{IR.CREF} = IR.CREF[]
  for b in body
    preReads!(found, b[2])
  end
  return found
end

"The references `x` reads by pre(), edge() or change() onto `found`, each once by name: the subexpressions' first."
function preReads!(found::Vector{IR.CREF}, @nospecialize(x::IR.Expression))::Vector{IR.CREF}
  for c::IR.Expression in IR.children(x)
    preReads!(found, c)
  end
  if isBuiltinCallOf(x, (:pre, :edge, :change)) && x.arguments[1] isa IR.CREF
    local a::IR.CREF = x.arguments[1]
    any(f -> f.cref.name === a.cref.name, found) || push!(found, a)
  end
  return found
end

"""
Whether a variable the group reads through `pre()` reads a member outside `pre()`: its own
definition (a member), or another equation it is in (`otherRefs()`: per name, the names each
other equation reads outside `pre()`, under `canon`).
"""
function preReadsCloseLoop(held::Vector{IR.CREF}, members::Set{Symbol}, candidates::Dict{Symbol, Candidate},
                           otherRefs::F, canon::G)::Bool where {F, G}
  for h in held
    local n = canon(h.cref.name)
    if n in members
      referencesOutsidePre(candidates[n].rhs, members) && return true
    else
      local readers::Union{Nothing, Vector{Set{Symbol}}} = get(otherRefs(), n, nothing)
      readers === nothing && continue
      for refs in readers
        isdisjoint(refs, members) || return true
      end
    end
  end
  return false
end

"Whether `e` references a name of `restrict` outside any `pre()` (`namesReferencedOutsidePre`: not empty)."
function referencesOutsidePre(@nospecialize(e::IR.Expression), restrict::Set{Symbol})::Bool
  IR.isBuiltinCall(e, :pre) && return false
  e isa IR.CREF && e.cref.name in restrict && return true
  for c::IR.Expression in IR.children(e)
    referencesOutsidePre(c, restrict) && return true
  end
  return false
end

"Per name, the sets of names the equations that read it outside `pre()` read outside `pre()`, under `canon`."
function refsOutsidePreIndex(equations::AbstractVector{IR.Equation}, canon::F)::Dict{Symbol, Vector{Set{Symbol}}} where {F}
  local index = Dict{Symbol, Vector{Set{Symbol}}}()
  for eq in equations
    local refs::Set{Symbol} = Set{Symbol}()
    IR.foreachRootExp((@nospecialize(x::IR.Expression)) -> canonicalRefsOutsidePre!(refs, x, canon), eq)
    for r in refs
      push!(get!(index, r, Set{Symbol}[]), refs)
    end
  end
  return index
end

"The names `x` reads outside pre(), each mapped by `canon`, into `refs` (`refsOutsidePreIndex`)."
function canonicalRefsOutsidePre!(refs::Set{Symbol}, @nospecialize(x::IR.Expression), canon::F)::Nothing where {F}
  IR.isBuiltinCall(x, :pre) && return nothing
  x isa IR.CREF && push!(refs, canon(x.cref.name))
  for c::IR.Expression in IR.children(x)
    canonicalRefsOutsidePre!(refs, c, canon)
  end
  return nothing
end

"`change(c1) or change(c2) or ...` over the relations."
changeCondition(relations::Vector{IR.Expression})::IR.Expression =
  isempty(relations) ? IR.BOOLEAN(false) : foldl((a, b) -> IR.LBINARY(a, IR.OR, b), IR.Expression[changeCall(r) for r in relations])

"""
The condition of a lifted cluster without relations: `change(pre(n1)) or ...` over the values
it follows. Not Modelica (the argument of change() is a variable): the code generation takes
it for a cluster with no relation and never evaluates it (the event iteration runs the body at
every pass).
"""
function changeOfPreCondition(held::Vector{IR.CREF})::IR.Expression
  isempty(held) && unsupported("a discrete cluster without relations or variables it follows", "")
  return foldl((a, b) -> IR.LBINARY(a, IR.OR, b),
               IR.Expression[changeCall(builtinCall(:pre, IR.Expression[h], IR.T_BOOLEAN())) for h in held])
end

"Whether a relation in `e` reads pre() (`u > pre(u)`)."
relationReadsPre(@nospecialize(e::IR.Expression))::Bool =
  IR.anyExp((@nospecialize(x::IR.Expression)) -> x isa IR.RELATION &&
              IR.anyExp((@nospecialize(y::IR.Expression)) -> IR.isBuiltinCall(y, :pre), x), e)

"""
One cluster of coupled discrete equations as a when-cluster: in topological order, the
siblings read outside `pre()` inlined, an initial when-equation (`pre(member)` its start value,
`initial()` true) and a when-equation on `change()` of the cluster's relations with a
continuous operand (`initial()` kept: false after the initialization; the array code runs the cluster in its
initialization too, where it is true: Buildings DisableDedicated's `clr = if initial() then false else edge(u)`, read
false there, cleared the latch it starts). A cluster without an event source stays equations,
but one with `edge()` or `change()` and a latch whose `pre()` reads come back (StateGraph's
`localActive = pre(newActive)` through a Parallel): the event iteration evaluates a lifted
cluster at every pass of every event.
"""
function emitCluster!(out::Vector{IR.Equation}, cluster::Vector{Symbol}, candidates::Dict{Symbol, Candidate},
                      lifted::Vector{Symbol}, starts::Dict{Symbol, IR.Expression}, known::Set{Symbol},
                      initialPre::Vector{Symbol}, otherRefs::F, canon::G)::Nothing where {F, G}
  local order = topologicalOrder(cluster, candidates)
  if order === nothing
    @warn "[OMJLIR: liftDiscreteEquations] cyclic discrete cluster left unlifted" cluster
    foreach(n -> push!(out, candidates[n].equation), cluster)
    return nothing
  end
  local members = Set{Symbol}(cluster)
  #= a member read twice by a later one doubles its size per level: past MAX_INLINED_CLUSTER nodes the cluster stays
     equations, as a cyclic one =#
  local sizes = Dict{Symbol, Int}()
  for n in order
    sizes[n] = inlinedSize(candidates[n].rhs, sizes)
    if sizes[n] > MAX_INLINED_CLUSTER
      @warn "[OMJLIR: liftDiscreteEquations] discrete cluster left unlifted: its inlined right-hand sides exceed $(MAX_INLINED_CLUSTER) nodes" n
      foreach(m -> push!(out, candidates[m].equation), cluster)
      return nothing
    end
  end
  local subst = Dict{Symbol, IR.Expression}()
  local body = Vector{Tuple{IR.CREF, IR.Expression, IR.Source}}(undef, length(order))
  for (k::Int, n::Symbol) in enumerate(order)
    local c = candidates[n]
    local inlined = isempty(subst) ? c.rhs : inlineSiblings(c.rhs, subst)
    subst[n] = inlined
    body[k] = (c.lhs, inlined, c.source)
  end
  local relations = IR.Expression[]
  for (_, r, _) in body, rel in relationsIn(r)
    (rel in relations || !hasContinuousOperand(rel, known)) && continue
    push!(relations, rel)
  end
  local held = isempty(relations) ? preReads(body) : IR.CREF[]
  #= A relation on pre() is an edge() or change() too: CDL Integers.Change's `up = u > pre(u)` of an Integer from a
     table, left an equation, read pre(u) as u (false throughout). =#
  local eventCalls = isempty(relations) && any(b -> callsAnyOf(b[2], (:edge, :change)) || relationReadsPre(b[2]), body)
  if isempty(relations) && !eventCalls && (isempty(held) || !preReadsCloseLoop(held, members, candidates, otherRefs, canon))
    foreach(n -> push!(out, candidates[n].equation), cluster)
    return nothing
  end
  local condition = isempty(relations) ? changeOfPreCondition(held) : changeCondition(relations)
  local folded = isempty(initialPre) ? members : union(members, initialPre)
  local initBody = IR.Statement[IR.ASSIGNMENT(lhs, replaceInitial(foldPreOfMembers(r, folded, starts), true), s) for (lhs, r, s) in body]
  local runBody = IR.Statement[IR.ASSIGNMENT(lhs, r, s) for (lhs, r, s) in body]
  local source = body[1][3]
  push!(out, initialWhen(initBody, source))
  push!(out, IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[condition], false, false, runBody)], IR.REGULAR_WHEN, source,
                              LIFTED_CLUSTER))
  foreach(b -> push!(lifted, b[1].cref.name), body)
  return nothing
end

"""
    continuousForm(e, candidates, known) -> Union{Nothing, Expression}

`e` with the discrete variables it reads as their definitions (`candidates`), until it reads parameters and continuous
variables only (`c` of `c = x > 0.5`); `nothing` where it reads another discrete variable, itself by its definitions, or
`pre()` and the like.
"""
function continuousForm(@nospecialize(e::IR.Expression), candidates::Dict{Symbol, Candidate}, known::Set{Symbol})::Union{Nothing, IR.Expression}
  local form::IR.Expression = e
  #= a chain of definitions is no longer than their number: longer, a cycle =#
  for _ in 0:length(candidates)
    IR.anyExp((@nospecialize(x::IR.Expression)) -> isBuiltinCallOf(x, (:pre, :edge, :change, :sample, :initial)), form) && return nothing
    local subst::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
    for c::IR.ComponentRef in IR.crefsOf(form)
      haskey(candidates, c.name) && (subst[c.name] = candidates[c.name].rhs)
    end
    if isempty(subst)
      local other::Bool = IR.anyExp((@nospecialize(x::IR.Expression)) -> x isa IR.CREF && isDiscreteType(x.ty) && !(x.cref.name in known), form)
      return other ? nothing : form
    end
    form = inlineSiblings(form, subst)
    expressionLargerThan(form, MAX_INLINED_CLUSTER) && return nothing
  end
  return nothing
end

"""
    liftDiscreteEquations(equations, known, starts, constants, variables)

The equations with the discrete definitions lifted (`liftDiscreteEquations!`): the others in
their order, then the clusters. With the names lifted.
"""
function liftDiscreteEquations(equations::Vector{IR.Equation}, known::Set{Symbol}, starts::Dict{Symbol, IR.Expression},
                               constants::InitialConstants, variables::IR.VariableSet)::Tuple{Vector{IR.Equation}, Vector{Symbol}}
  local out = sizehint!(IR.Equation[], length(equations))
  local candidates = Candidate[]
  local aliases = Tuple{Symbol, Symbol}[]
  local reads = Ref{Union{Nothing, Dict{Symbol, Int}}}(nothing)
  local readCount = name -> get(reads[] === nothing ? (reads[] = readsOutsideWhens(equations)) : reads[], name, 0)
  for eq in equations
    local c = candidateOf(eq, known)
    if c === nothing
      push!(out, eq)
    elseif isSampleTrigger(c.rhs) && readCount(c.name) <= 1
      #= A sample trigger only when-equations read: it stays, and the SimCode lowering puts
         it into the whens (lifted, it missed every tick). =#
      push!(out, eq)
    elseif c.rhs isa IR.CREF && !(c.rhs.cref.name in known)
      push!(out, eq)
      push!(aliases, (c.name, c.rhs.cref.name))
    else
      push!(candidates, c)
    end
  end
  isempty(candidates) && return (equations, Symbol[])
  #= A clocked partition's definition stays for the clocked lowering: lifted, MSL Clocked's
     BooleanSignals.Sample1 sampled `sample(step.y, Clock())` at the step's change only. =#
  local clocked = clockedVariables(variables, equations)
  if !isempty(clocked)
    foreach(c -> c.name in clocked && push!(out, c.equation), candidates)
    filter!(c -> !(c.name in clocked), candidates)
    isempty(candidates) && return (equations, Symbol[])
  end
  #= A variable with more than one definition is not a discrete definition. =#
  local definitions = Dict{Symbol, Int}()
  foreach(c -> definitions[c.name] = get(definitions, c.name, 0) + 1, candidates)
  local byName = Dict{Symbol, Candidate}()
  local names = Vector{Symbol}(undef, length(candidates))
  local defined::Int = 0
  for c in candidates
    if definitions[c.name] > 1
      push!(out, c.equation)
    else
      byName[c.name] = c
      defined += 1
      names[defined] = c.name
    end
  end
  resize!(names, defined)
  isempty(names) && return (equations, Symbol[])
  local sets = aliasSets(aliases)
  local definitionOf = aliasDefinitions(byName, sets)
  readThroughAliases!(byName, definitionOf)
  local (initialLookup, initialPre) = initialPreValues(starts, names, byName, sets, definitionOf, constants)
  initialPreAsStart!(variables, initialPre, initialLookup)
  #= an expression of the initial state is no start value (an attribute): in the initial when-equations alone, where the
     start value was read for it (`b = if pre(b) then ... else ...` started from false) =#
  if !isempty(constants.preExpressions)
    initialLookup = copy(initialLookup)
    initialPre = copy(initialPre)
    for x in sortedKeys(keys(constants.preExpressions), variables)
      local d = get(definitionOf, x, x)
      (d in initialPre || !haskey(byName, d)) && continue
      local value::Union{Nothing, IR.Expression} = continuousForm(constants.preExpressions[x], byName, known)
      value === nothing && continue
      initialLookup[d] = value
      push!(initialPre, d)
    end
  end
  local nameSet = Set{Symbol}(names)
  local adjacent = Dict{Symbol, Vector{Symbol}}(n => Symbol[] for n in names)
  for n in names
    local nextToN::Vector{Symbol} = adjacent[n]
    for r in namesReferenced(byName[n].rhs, nameSet)
      r === n && continue
      local nextToR::Vector{Symbol} = adjacent[r]
      r in nextToN || push!(nextToN, r)
      n in nextToR || push!(nextToR, n)
    end
  end
  local lifted = Symbol[]
  local representative = Dict{Symbol, Symbol}()
  for set in sets, n in set
    representative[n] = get(definitionOf, n, first(set))
  end
  local canon = n -> get(representative, n, n)
  local others = length(out)
  local index = Ref{Union{Nothing, Dict{Symbol, Vector{Set{Symbol}}}}}(nothing)
  local otherRefs = () -> (index[] === nothing && (index[] = refsOutsidePreIndex(view(out, 1:others), canon)); index[])
  for cluster in connectedComponents(names, adjacent)
    emitCluster!(out, cluster, byName, lifted, initialLookup, known, initialPre, otherRefs, canon)
  end
  return (out, lifted)
end

#= Event functions as discrete variables (the scalar code's) =#

"""
    liftEventFunctions!(model)

The event functions of the equations (`EVENT_FUNCTIONS` of a continuous-time argument, `readsContinuousTime`; outside
`noEvent()`, when-equations and asserts) as discrete variables that change where the argument crosses an integer
(MLS, "Event Triggering Mathematical Functions"), for the scalar code: its generators made no events of them
(`n = integer(10 time)` changed at the steps only). `floor(q)` is the discrete `\$EVT_k` of `stepWhen`, `integer(q)`
its Integer form, `ceil(q)` `-floor(-q)`,
`div(a, b)` `floor(a / b)` towards zero, `mod(a, b)` `a - floor(a / b) b`, `rem(a, b)` `a - div(a, b) b`. A discrete
variable that one alone defines (`n = integer(q)`, an algorithm's `\$ALG_EVT_k`) is that when-equation's itself. One
whose argument reads `NOT_AT_EVENTS` (`delay()`, `der()`), directly or through the variables equations define from them
(`delayed`), stays inline: the when's body would evaluate it at the event, which the MTK code's affects do not (MSL
Digital's TransportDelay, `integer(x_delayed)` of `x_delayed = delay(x, d)`; it changes at the delay's events). So
does one of an inner one's step variable only (`integer(floor(q))`, `liftEvents`). The
array code makes these events itself (as OpenModelica's event functions, its `EvFn`): `runPassesKeepingArrays!`
leaves this pass out.
"""
function liftEventFunctions!(model::IR.Model)::IR.Model
  for (variables, p) in partitionsWithVariables(model)
    liftEventFunctions!(variables, p)
  end
  return model
end

"""
    EventFunctionLifter(variables, known, delayed, byStep, equations)

`liftEventFunctions!`' state in a partition: its variables and the names of its parameters and constants, the names
`delayedNames` finds, the variable of each step (`floor(q)`, `integer(q)`), the when-equations that define them.
"""
struct EventFunctionLifter
  variables::IR.VariableSet
  known::Set{Symbol}
  delayed::Set{Symbol}
  byStep::Dict{IR.Expression, IR.CREF}
  equations::Vector{IR.Equation}
end

"""
The functions an event's affect does not evaluate (`liftEventFunctions!`): `delay()` (the frontend's
`OpenModelica.Internal.delay2`/`delay3` too), `spatialDistribution()` and `der()` (`integer(der(x))`: "unsupported in
an affect", a lost model).
"""
const NOT_AT_EVENTS = (:delay, Symbol("OpenModelica.Internal.delay2"), Symbol("OpenModelica.Internal.delay3"),
                       :spatialDistribution, :der)

"""
    delayedNames(equations) -> Set{Symbol}

The variables equations `v = e` define from `NOT_AT_EVENTS` (`delay()`, `der()`), directly or through other such
variables.
"""
function delayedNames(equations::Vector{IR.Equation})::Set{Symbol}
  local definitions::Vector{Tuple{Symbol, IR.Expression}} = Tuple{Symbol, IR.Expression}[
    (eq.lhs.cref.name, eq.rhs) for eq in equations if eq isa IR.SCALAR_EQUATION && eq.lhs isa IR.CREF]
  local out::Set{Symbol} = Set{Symbol}(name for (name, rhs) in definitions if callsAnyOf(rhs, NOT_AT_EVENTS))
  #= none calls one: none reads one that does =#
  local grown::Bool = !isempty(out)
  while grown
    grown = false
    for (name, rhs) in definitions
      name in out && continue
      IR.anyExp(x -> x isa IR.CREF && x.cref.name in out, rhs) || continue
      push!(out, name)
      grown = true
    end
  end
  return out
end

"Whether the arguments of an event function make events that `liftEventFunctions!` lifts."
liftable(l::EventFunctionLifter, args::Vector{IR.Expression})::Bool =
  any(a -> readsContinuousTime(a, l.variables, l.known), args) &&
  !any(a -> callsAnyOf(a, NOT_AT_EVENTS) || IR.anyExp(x -> x isa IR.CREF && x.cref.name in l.delayed, a), args)

function liftEventFunctions!(variables::IR.VariableSet, partition::IR.Partition)::Nothing
  local lifter::EventFunctionLifter = EventFunctionLifter(variables, knownNames(variables), delayedNames(partition.equations),
                                                          Dict{IR.Expression, IR.CREF}(), IR.Equation[])
  local kept::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(partition.equations))
  local n::Int = 0
  for eq in partition.equations
    if isStepDefinition(lifter, eq)
      local definition::IR.SCALAR_EQUATION = eq
      local q::IR.Expression = liftEvents(lifter, only(definition.rhs.arguments))
      if liftable(lifter, IR.Expression[q])
        push!(lifter.equations, stepWhen(definition.lhs, q, definition.source))
        continue
      end
      #= of an inner event function's step variable only: an equation of it (`liftEvents`) =#
      definition.rhs = IR.CALL(definition.rhs.name, IR.Expression[q], definition.rhs.ty, definition.rhs.attributes)
    elseif !(eq isa Union{IR.WHEN_EQUATION, IR.ASSERT_EQUATION})
      mapRoots!(e -> liftEvents(lifter, e), eq)
    end
    n += 1
    kept[n] = eq
  end
  isempty(lifter.equations) && return nothing
  partition.equations = append!(resize!(kept, n), lifter.equations)
  return nothing
end

"""
Whether `eq` is `k = floor(q)` (`integer(q)` of an Integer `k`) of a discrete variable `k` and a continuous-time `q`:
`stepWhen` defines `k` itself.
"""
function isStepDefinition(l::EventFunctionLifter, eq::IR.Equation)::Bool
  (eq isa IR.SCALAR_EQUATION && eq.lhs isa IR.CREF && isBuiltinCallOf(eq.rhs, (:integer, :floor)) &&
   length(eq.rhs.arguments) == 1 && liftable(l, eq.rhs.arguments)) || return false
  local k::IR.CREF = eq.lhs
  (eq.rhs.name === :integer) == (k.ty isa IR.T_INTEGER) || return false
  return haskey(l.variables, k.cref.name) ? l.variables[k.cref.name].kind isa IR.DISCRETE : isDiscreteType(k.ty)
end

"`e` with its event functions of continuous-time arguments read from their variables (`liftEventFunctions!`)."
function liftEvents(l::EventFunctionLifter, e::IR.Expression)::IR.Expression
  return IR.mapExpTopDown(e) do @nospecialize(x::IR.Expression)
    isBuiltinCallOf(x, (:noEvent, :pre)) && return (x, false)
    (isBuiltinCallOf(x, EVENT_FUNCTIONS) && liftable(l, x.arguments)) || return (x, true)
    local args::Vector{IR.Expression} = IR.Expression[liftEvents(l, a) for a in x.arguments]
    #= of an inner event function's step variable only (`integer(floor(u + 0.5))`): it changes with that one, inline (a
       step variable of a step variable fired at the inner one's event with a stale value: MSL IntegerNetwork1's 4) =#
    liftable(l, args) || return (IR.CALL(x.name, args, x.ty, x.attributes), false)
    return (eventValue(l, x.name, args, x.ty), false)
  end
end

"The value of the event function `name` of `args` (of type `ty`) from step variables (`liftEventFunctions!`)."
function eventValue(l::EventFunctionLifter, name::Symbol, args::Vector{IR.Expression}, ty::IR.ModelicaType)::IR.Expression
  name === :integer && return stepVariable!(l, args[1], IR.T_INTEGER())
  name === :floor && return stepVariable!(l, args[1], ty)
  name === :ceil && return IR.UNARY(IR.UMINUS, stepVariable!(l, IR.UNARY(IR.UMINUS, args[1], ty), ty), ty)
  local literal::Function = (n::Int) -> ty isa IR.T_INTEGER ? IR.INTEGER(n) : IR.REAL(Float64(n))
  local q::IR.Expression = IR.BINARY(args[1], IR.DIV, args[2], ty)
  local f::IR.CREF = stepVariable!(l, q, ty)
  #= towards zero: a quotient past a negative floor truncates to one more (noEvent: it changes with f only) =#
  local past::IR.Expression = IR.LBINARY(IR.RELATION(f, IR.LESS, literal(0), 0), IR.AND, IR.RELATION(q, IR.GREATER, f, 0))
  local truncated::IR.Expression = IR.IF_EXPRESSION(builtinCall(:noEvent, IR.Expression[past], IR.T_BOOLEAN()),
                                                    IR.BINARY(f, IR.ADD, literal(1), ty), f, ty)
  name === :div && return truncated
  return IR.BINARY(args[1], IR.SUB, IR.BINARY(name === :mod ? f : truncated, IR.MUL, args[2], ty), ty)
end

"The discrete variable of `floor(q)` (`integer(q)` of type Integer `ty`), with its `stepWhen`: one per step."
function stepVariable!(l::EventFunctionLifter, q::IR.Expression, ty::IR.ModelicaType)::IR.CREF
  local step::IR.CALL = builtinCall(ty isa IR.T_INTEGER ? :integer : :floor, IR.Expression[q], ty)
  return get!(l.byStep, step) do
    local n::Int = length(l.byStep) + 1
    while haskey(l.variables, Symbol("\$EVT_", n))
      n += 1
    end
    local cref::IR.ComponentRef = IR.ComponentRef(Symbol("\$EVT_", n), ty)
    push!(l.variables, IR.Variable(cref, ty, IR.DISCRETE(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION, true,
                                   IR.NOT_CONNECTOR, IR.NO_SOURCE, :liftEventFunctions))
    local k::IR.CREF = IR.CREF(cref, ty)
    push!(l.equations, stepWhen(k, q, IR.NO_SOURCE))
    k
  end
end

"""
    stepWhen(k, q, source)

The when-equation of the discrete `k = floor(q)` (`integer(q)` of an Integer `k`) with the events of `q`'s crossings:
`when {initial(), q >= pre(k) + 1, q < pre(k)} then k = if initial() then floor(q) elseif noEvent(floor(q) <> pre(k))
then floor(q) elseif noEvent(q >= pre(k) + 0.5) then pre(k) + 1 else pre(k) - 1; end when`. At its crossing `q` can
read a hair short of the integer it crossed (`floor(q)` still `pre(k)`): the side of `pre(k) + 0.5` gives the
direction (else `k` stayed, and its relation never fell again). The body reads none of the triggers: the MTK code pins
a relation its when's body reads to its value after the crossing, and the down crossing took the up branch (MSL
IntegerNetwork1: 4 for an input of at most 3).
"""
function stepWhen(k::IR.CREF, q::IR.Expression, source::IR.Source)::IR.WHEN_EQUATION
  local ty::IR.ModelicaType = k.ty
  local one::IR.Expression = ty isa IR.T_INTEGER ? IR.INTEGER(1) : IR.REAL(1.0)
  local real::Function = (x::IR.Expression) -> ty isa IR.T_INTEGER ? IR.CAST(x, IR.T_REAL()) : x
  local before::IR.CALL = preCall(k)
  local above::IR.Expression = IR.BINARY(before, IR.ADD, one, ty)
  local up::IR.RELATION = IR.RELATION(q, IR.GREATEREQ, real(above), 0)
  local down::IR.RELATION = IR.RELATION(q, IR.LESS, real(before), 0)
  local step::IR.CALL = builtinCall(ty isa IR.T_INTEGER ? :integer : :floor, IR.Expression[q], ty)
  local half::IR.Expression = IR.BINARY(real(before), IR.ADD, IR.REAL(0.5), IR.T_REAL())
  local quiet::Function = (r::IR.RELATION) -> builtinCall(:noEvent, IR.Expression[r], IR.T_BOOLEAN())
  local moved::IR.Expression = quiet(IR.RELATION(step, IR.NEQUAL, before, 0))
  local upper::IR.Expression = quiet(IR.RELATION(q, IR.GREATEREQ, half, 0))
  local value::IR.Expression =
    IR.IF_EXPRESSION(initialCall(), step,
                     IR.IF_EXPRESSION(moved, step,
                                      IR.IF_EXPRESSION(upper, above, IR.BINARY(before, IR.SUB, one, ty), ty), ty), ty)
  return IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[up, down], true, false, IR.Statement[IR.ASSIGNMENT(k, value, source)])],
                          IR.REGULAR_WHEN, source, IR.DEFAULT_ATTRIBUTES)
end
