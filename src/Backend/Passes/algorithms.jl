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

#= The algorithm sections as equations (the previous backend's algorithm synthesis,
   BDAECreate/algorithmSynthesis.jl): the code generation takes when-equations, initial
   when-equations, residual equations and asserts, not algorithm sections. =#

"""
    liftAlgorithms!(model; starts = false)

The algorithm and initial algorithm sections of the continuous-time partitions (and of the
structural modes) as equations, after the partition's other equations, in this order:

1. the bodies of `when initial()` statements of the algorithm sections, as when-equations
   active at the initialization (their statements run once, as written);
2. the initial algorithm sections, the same;
3. for the regular algorithm sections: their when statements and their discrete-time
   assignments as when-equations (`liftAlgorithmWhens`), their single discrete-time
   assignments as residuals, their Real assignments run symbolically as equations
   (`residualsOfAlgorithms`), their top-level asserts as assert equations.

`starts`: a start for the variables of long values (`earlierValues!`), with the arrays kept. In the scalar code the start
of an alias (`s = \$ALG_VAL_1`) is the variable's: a state's initial value.
"""
function liftAlgorithms!(model::IR.Model; starts::Bool = false)::IR.Model
  for p in model.continuous
    liftAlgorithms!(model.variables, p, starts ? model.functions : nothing)
  end
  for mode in model.modes
    liftAlgorithms!(mode.variables, mode.system, starts ? model.functions : nothing)
  end
  return model
end

function liftAlgorithms!(variables::IR.VariableSet, partition::IR.Partition, functions::Union{Nothing, Vector{IR.ModelicaFunction}})::Nothing
  local algorithms = IR.ALGORITHM[eq for eq in partition.equations if eq isa IR.ALGORITHM]
  local initialAlgorithms = IR.ALGORITHM[eq for eq in partition.initialEquations if eq isa IR.ALGORITHM]
  (isempty(algorithms) && isempty(initialAlgorithms)) && return nothing
  algorithms = whenLoopSections(algorithms)
  local equations = IR.Equation[eq for eq in partition.equations if !(eq isa IR.ALGORITHM)]
  partition.initialEquations = IR.Equation[eq for eq in partition.initialEquations if !(eq isa IR.ALGORITHM)]
  append!(equations, initialWhensOfAlgorithms(algorithms, variables))
  append!(equations, initialAlgorithmWhens(initialAlgorithms, variables))
  if !isempty(algorithms)
    local known = knownNames(variables)
    #= each section's temporaries, shared by its lowerings as when-equations (its symbolic run has its own) =#
    local pools::IdDict{IR.ALGORITHM, Temporaries} = IdDict{IR.ALGORITHM, Temporaries}(alg => Temporaries(variables, false)
                                                                                         for alg in algorithms)
    local (whens::Vector{IR.Equation}, whenLifted::Set{Symbol}) = liftAlgorithmWhens(algorithms, known, pools, realStartValues(variables), functions)
    append!(equations, whens)
    append!(equations, residualsOfAlgorithms(algorithms, whenLifted, realStartValues(variables), pools))
    append!(equations, assertsOfAlgorithms(algorithms))
  end
  partition.equations = equations
  return nothing
end

"""
    whenLoopSections(algorithms) -> Vector{IR.ALGORITHM}

The algorithm sections with each one that is a for-statement over a literal range around a when-statement as its
iterations, a section each, the iterator its value: the algorithm of an array of components with the arrays kept
(`for i in 1:n loop when ... then c[i].y := ...; end when; end for`: the n components' sections, MSL Digital's
InertialDelaySensitive), which the lowerings below take as written sections (their when-statements at the top
level). Another section as it is. Left as one section its when-statements were lowered by none of them and its
variables stayed without an equation. A when-statement in another loop is not supported.
"""
function whenLoopSections(algorithms::Vector{IR.ALGORITHM})::Vector{IR.ALGORITHM}
  any(alg::IR.ALGORITHM -> any(loopsOverWhen, alg.statements), algorithms) || return algorithms
  local out::Vector{IR.ALGORITHM} = IR.ALGORITHM[]
  for alg in algorithms
    if !any(loopsOverWhen, alg.statements)
      push!(out, alg)
      continue
    end
    local loop::IR.Statement = alg.statements[1]
    local range::Union{Nothing, StepRange{Int, Int}} =
      (length(alg.statements) == 1 && loop isa IR.FOR_STATEMENT) ? literalRange(loop.iterator.range) : nothing
    range === nothing && unsupported("a when-statement in a loop of an algorithm", IR.toString(alg))
    for value::Int in range
      local values::Dict{Symbol, Int} = Dict{Symbol, Int}((loop::IR.FOR_STATEMENT).iterator.name => value)
      local at = (@nospecialize(e::IR.Expression)) -> substituteIterators(e, values)
      local outputs::Vector{IR.ComponentRef} = IR.ComponentRef[foldSubscripts(IR.mapCref(at, c)) for c in alg.outputs]
      local section::IR.ALGORITHM =
        IR.ALGORITHM(IR.mapStatements(at, (loop::IR.FOR_STATEMENT).body), outputs, alg.source, alg.attributes)
      #= a loop in a loop: the inner one's iterations in turn =#
      append!(out, whenLoopSections(IR.ALGORITHM[section]))
    end
  end
  return out
end

"Whether a for- or while-statement has a when-statement in its body (in a loop or a branch there too)."
function loopsOverWhen(s::IR.Statement)::Bool
  s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT} || return false
  return any(holdsWhen, s.body)
end

"Whether the statement is a when-statement or holds one (in a loop's body, an if-statement's branches)."
function holdsWhen(s::IR.Statement)::Bool
  s isa IR.WHEN_STATEMENT && return true
  s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT} && return any(holdsWhen, s.body)
  s isa IR.IF_STATEMENT && return any(b -> any(holdsWhen, b.body), s.branches) || any(holdsWhen, s.elseBody)
  return false
end

"""
A when-equation active at the initialization only, with the statements `body`: of `kind`
INITIAL_SECTION for an initial algorithm section's or an algorithm's `when initial()`.
"""
initialWhen(body::Vector{IR.Statement}, source::IR.Source; kind::IR.WhenKind = IR.INITIAL_WHEN)::IR.WHEN_EQUATION =
  IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[], true, false, body)], kind, source, IR.DEFAULT_ATTRIBUTES)

"""
The bodies of the top-level `when initial()` statements of algorithm sections (a first
branch whose condition is `initial()` alone), as initial when-equations (their self-reading array assignments split,
`splitSelfReading`).
"""
function initialWhensOfAlgorithms(algorithms::Vector{IR.ALGORITHM}, variables::IR.VariableSet)::Vector{IR.Equation}
  local out = IR.Equation[]
  for alg in algorithms, s in alg.statements
    s isa IR.WHEN_STATEMENT || continue
    local b = s.branches[1]
    (b.atInitial && isempty(b.triggers) && !b.atTerminal) || continue
    push!(out, initialWhen(splitSelfReading(b.body, Temporaries(variables, false)), s.source; kind = IR.INITIAL_SECTION))
  end
  return out
end

"The initial algorithm sections (those with statements) as initial when-equations (`splitSelfReading`)."
initialAlgorithmWhens(algorithms::Vector{IR.ALGORITHM}, variables::IR.VariableSet)::Vector{IR.Equation} =
  IR.Equation[initialWhen(splitSelfReading(alg.statements, Temporaries(variables, false)), alg.source; kind = IR.INITIAL_SECTION)
              for alg in algorithms if !isempty(alg.statements)]

"""
    Temporaries(variables, symbolic)

The temporaries of an algorithm section (`emitAssignment!`: the values of an assignment that reads elements it assigns
before, `x := {x[2], x[1]}`, `x := A * x`; an if-statement's conditions that read what its branches assign): of its
lowerings that run as when-equations discrete protected variables `\$ALG_TMP_k` added to `variables` (they hold values
at run time); of its symbolic run (`symbolic`, `realAssignmentEquations`) names only (`\$ALG_RUN_k`, no variables:
the run takes their values in place). One per key (`byKey`), shared by the section's statements, each assigning it
before reading it. `earlier`: the variables of the section's earlier values (`earlierValues!`), by the straight-line
statement of the run that gives each.
"""
struct Temporaries
  variables::IR.VariableSet
  byKey::Dict{Any, IR.CREF}
  symbolic::Bool
  earlier::Dict{Int, IR.CREF}
end
Temporaries(variables::IR.VariableSet, symbolic::Bool) = Temporaries(variables, Dict{Any, IR.CREF}(), symbolic, Dict{Int, IR.CREF}())

"The names of a symbolic run of the section of `temps`, whose earlier values it reads."
runTemporaries(temps::Temporaries)::Temporaries = Temporaries(temps.variables, Dict{Any, IR.CREF}(), true, temps.earlier)

"""
    splitSelfReading(stmts, temps)

The statements of a body that runs as written (an initial algorithm), each array assignment of known size as its
element assignments (the array code takes those), the values first into temporaries where they read elements it assigns
before them (`x := {x[2], x[1]}`: in order x[2] read the new x[1]; `temps`, as `emitAssignment!`); in if-, for- and
while-statements too. Others as they are.
"""
function splitSelfReading(stmts::Vector{IR.Statement}, temps::Temporaries)::Vector{IR.Statement}
  local out::Vector{IR.Statement} = IR.Statement[]
  for s in stmts
    if s isa IR.ASSIGNMENT && (s.lhs isa IR.ARRAY || (s.lhs isa IR.CREF && IR.typeOf(s.lhs) isa IR.T_ARRAY))
      local targets::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}} =
        s.lhs isa IR.CREF ? scalarTargets(s.lhs) : literalTargets(s.lhs)
      local writes::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, IR.Expression}} =
        Tuple{IR.CREF, Union{Nothing, IR.Expression}, IR.Expression}[(t, g, scalarizedRead(s.rhs, idx, t)) for (t, g, idx) in targets]
      if !isempty(writes) && all(w -> w[2] === nothing, writes)
        if readsEarlierTarget(writes)
          for (k, (t, _, v)) in enumerate(writes)
            local tmp::IR.CREF = temporary!(temps, (:value, IR.toString(t.ty), k), t.ty)
            push!(out, IR.ASSIGNMENT(tmp, v, s.source))
            writes[k] = (t, nothing, tmp)
          end
        end
        foreach(w -> push!(out, IR.ASSIGNMENT(w[1], w[3], s.source)), writes)
        continue
      end
      push!(out, s)
    elseif s isa IR.ASSIGNMENT && s.lhs isa IR.TUPLE && readsBack(tupleElements(s.lhs.elements, s.rhs), s.rhs) === :array
      #= `(r, state) := random(state)`: the call's outputs into temporaries, then the targets =#
      local outputs::Vector{ElementWrite} = ElementWrite[]
      for (target, value) in tupleElements(s.lhs.elements, s.rhs)
        append!(outputs, ElementWrite[(t, g, scalarizedRead(value, idx, t)) for (t, g, idx) in scalarTargets(target::IR.CREF)])
      end
      (isempty(outputs) || any(w -> w[2] !== nothing, outputs)) && unsupported("a tuple assignment to an array of unknown size", s)
      assignWrites!(out, Symbol[], outputs, s.source, BodyLowering(true, true, "an initial algorithm", temps), true)
    elseif s isa IR.IF_STATEMENT
      push!(out, IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(b.condition, splitSelfReading(b.body, temps)) for b in s.branches],
                                 splitSelfReading(s.elseBody, temps), s.source))
    elseif s isa IR.FOR_STATEMENT
      push!(out, IR.FOR_STATEMENT(s.iterator, splitSelfReading(s.body, temps), s.source))
    elseif s isa IR.WHILE_STATEMENT
      push!(out, IR.WHILE_STATEMENT(s.condition, splitSelfReading(s.body, temps), s.source))
    else
      push!(out, s)
    end
  end
  return out
end

"""
The start value of the Real variable or element `cref` (`starts`: `realStartValues`), 0.0 without one: with the arrays
kept an element's is the array's at its subscripts, or the one value of all (`each start = 3`).
"""
function realStart(cref::IR.ComponentRef, @nospecialize(ty::IR.ModelicaType), starts::Dict{Symbol, IR.Expression})::IR.Expression
  haskey(starts, cref.name) && return starts[cref.name]
  local array::Union{Nothing, IR.Expression} = get(starts, elementBase(cref), nothing)
  array === nothing && return IR.REAL(0.0)
  IR.typeOf(array) isa IR.T_ARRAY || return array
  return Evaluation.selectElement(array, IR.subscripts(cref), ty)
end

"The start values of the Real variables that have one: where an algorithm's Real targets start."
function realStartValues(variables::IR.VariableSet)::Dict{Symbol, IR.Expression}
  local out = Dict{Symbol, IR.Expression}()
  for v in variables
    (isRealType(v.ty) && v.attributes.start !== nothing) && (out[v.name] = v.attributes.start)
  end
  return out
end

#= The statements of a body as assignments =#

"""
    temporary!(temps, key, ty) -> CREF

The temporary of type `ty` for `key` (an assignment's `k`-th value, its type: `(:value, type, k)`; an if-statement's
`k`-th condition: `(:condition, statement, k)`).
"""
function temporary!(temps::Temporaries, key::Any, ty::IR.ModelicaType)::IR.CREF
  return get!(temps.byKey, key) do
    local stem::String = temps.symbolic ? "\$ALG_RUN_" : "\$ALG_TMP_"
    local n::Int = length(temps.byKey) + 1
    while haskey(temps.variables, Symbol(stem, n))
      n += 1
    end
    local cref::IR.ComponentRef = IR.ComponentRef(Symbol(stem, n), ty)
    temps.symbolic || push!(temps.variables, IR.Variable(cref, ty, IR.DISCRETE(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION,
                                                         true, IR.NOT_CONNECTOR, IR.NO_SOURCE, :liftAlgorithms))
    IR.CREF(cref, ty)
  end
end

"Whether `name` is one of the temporaries `temps` made."
isTemporary(temps::Temporaries, name::Symbol)::Bool = any(c::IR.CREF -> c.cref.name === name, values(temps.byKey))

"""
    BodyLowering(initialValue, allowContinuous, where, temporaries = nothing)

How a body's statements become assignments: `initialValue` the value of `initial()` (true
for the initial arm); `allowContinuous` lowers the assignments of Real targets and the
asserts and terminate() too (a when body), else only the discrete-time assignments (a regular
algorithm); `where` names the body in the messages; `temporaries` the section's (`Temporaries`).
"""
struct BodyLowering
  initialValue::Bool
  allowContinuous::Bool
  where::String
  temporaries::Union{Nothing, Temporaries}
end
BodyLowering(initialValue::Bool, allowContinuous::Bool, where::String) = BodyLowering(initialValue, allowContinuous, where, nothing)

"""
    bodyStatements(stmts, lowering)

The statements as straight-line statements (the previous backend's when operators): each
assignment to the scalar variables it assigns, under the conditions of the if-statements it is
in (`v := if c then e else v`), the for loops over constant ranges unrolled, a while loop that
bounds a counter unrolled (`appendWhile!`), an assert under its conditions. With the names of
the variables assigned. `nothing` if the body cannot be so
lowered (a for loop over a non-constant range, an assignment to a slice or to an expression);
for a when body (`allowContinuous`) that is not supported. `ends`: how many straight-line statements there are after each of
`stmts`.
"""
function bodyStatements(stmts::Vector{IR.Statement}, lowering::BodyLowering;
                        ends::Vector{Int} = Int[])::Tuple{Vector{IR.Statement}, Vector{Symbol}}
  local ops = IR.Statement[]
  local assigned = Symbol[]
  local ok = appendBody!(ops, assigned, stmts, nothing, Dict{Symbol, Int}(), lowering, ends)
  ok || lowering.allowContinuous &&
    unsupported("$(lowering.where) with a for loop over a non-constant range, or an assignment to a slice or an expression", stmts)
  ok || return (IR.Statement[], Symbol[])
  #= the lowerings that run as when-equations: the scalar code's callbacks read element variables =#
  (lowering.temporaries === nothing || lowering.temporaries.symbolic) && return (ops, assigned)
  local variables::IR.VariableSet = lowering.temporaries.variables
  return (IR.Statement[mapRoots(e -> elementChains(e, variables), op) for op in ops], assigned)
end

"`e` with the loop iterators' values and `initial()`'s value."
prepare(e::IR.Expression, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::IR.Expression =
  replaceInitial(substituteIterators(e, iterValues), lowering.initialValue)

function appendBody!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, stmts::Vector{IR.Statement},
                     active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering,
                     ends::Vector{Int} = Int[])::Bool
  for (k::Int, s::IR.Statement) in enumerate(stmts)
    local ok::Bool = s isa IR.WHILE_STATEMENT ?
      appendWhile!(ops, assigned, s, view(stmts, 1:(k - 1)), active, iterValues, lowering) :
      appendStatement!(ops, assigned, s, active, iterValues, lowering)
    ok || return false
    push!(ends, length(ops))
  end
  return true
end

"""
A while-statement whose condition bounds a counter: its iterations as that many if-statements of its condition and
body (`if c then body end if`, the conditions that read what the body assigns evaluated into temporaries as an
if-statement's). The counter: a conjunct of the condition `i < n` or `i <= n` (or `n > i`, `n >= i`), `n` an Integer
literal or a parameter bound to one, `i` assigned an Integer literal before the loop in the same statements and
incremented by one at the top level of the body (`i := i + 1`), assigned nowhere else in it (Buildings Templates
TrueArrayConditional: `while iTru < u and iIdx <= nin loop ... iIdx := iIdx + 1;`). Before, every while-statement
of an algorithm section was dropped: its variables kept their start values. Another one still is.
"""
function appendWhile!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, s::IR.WHILE_STATEMENT,
                      before::AbstractVector{IR.Statement}, active::Union{Nothing, IR.Expression},
                      iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  local n::Union{Nothing, Int} = whileIterations(s, before, iterValues, lowering)
  n === nothing && return appendStatement!(ops, assigned, s, active, iterValues, lowering)
  local iteration::IR.IF_STATEMENT = IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(s.condition, s.body)],
                                                     IR.Statement[], s.source)
  for _ in 1:n
    appendStatement!(ops, assigned, iteration, active, iterValues, lowering) || return false
  end
  return true
end

"The most iterations the while-statement `s` makes (`appendWhile!`); `nothing` if its condition bounds no counter."
function whileIterations(s::IR.WHILE_STATEMENT, before::AbstractVector{IR.Statement}, iterValues::Dict{Symbol, Int},
                         lowering::BodyLowering)::Union{Nothing, Int}
  local counts::Dict{Symbol, Int} = assignmentCounts(s.body)
  local best::Union{Nothing, Int} = nothing
  for c::IR.Expression in conjuncts(s.condition)
    c isa IR.RELATION || continue
    local (i, bound, strict) =
      c.op === IR.LESS ? (c.exp1, c.exp2, true) : c.op === IR.LESSEQ ? (c.exp1, c.exp2, false) :
      c.op === IR.GREATER ? (c.exp2, c.exp1, true) : c.op === IR.GREATEREQ ? (c.exp2, c.exp1, false) :
      (nothing, nothing, false)
    (i isa IR.CREF && all(p::IR.CrefPart -> isempty(p.subscripts), i.cref.parts)) || continue
    local name::Symbol = i.cref.name
    (get(counts, name, 0) == 1 && incrementsByOne(name, s.body)) || continue
    local n::Union{Nothing, Int} = boundInteger(prepare(bound, iterValues, lowering), lowering)
    local start::Union{Nothing, Int} = counterStart(name, before, iterValues, lowering)
    (n === nothing || start === nothing) && continue
    local m::Int = max(0, (strict ? n - 1 : n) - start + 1)
    best = best === nothing ? m : min(best, m)
  end
  return best
end

"`e` as an Integer: a literal (`foldInteger`) or a parameter of the section's variables bound to one (`nin`)."
function boundInteger(e::IR.Expression, lowering::BodyLowering)::Union{Nothing, Int}
  local v::Union{Nothing, Int} = foldInteger(e)
  (v !== nothing || !(e isa IR.CREF) || lowering.temporaries === nothing) && return v
  local p::Union{Nothing, IR.Variable} = get(lowering.temporaries.variables, e.cref.name, nothing)
  (p === nothing || !IR.isParameter(p) || p.binding === nothing) && return nothing
  return boundInteger(p.binding, lowering)
end

"The conjuncts of `e` (`a and b and c`: a, b, c)."
conjuncts(e::IR.Expression)::Vector{IR.Expression} =
  e isa IR.LBINARY && e.op === IR.AND ? vcat(conjuncts(e.exp1), conjuncts(e.exp2)) : IR.Expression[e]

"Whether `body` has `name := name + 1` (or `1 + name`) at its top level."
function incrementsByOne(name::Symbol, body::Vector{IR.Statement})::Bool
  local isName = (e::IR.Expression) -> e isa IR.CREF && e.cref.name === name
  return any(body) do st::IR.Statement
    st isa IR.ASSIGNMENT && isName(st.lhs) && st.rhs isa IR.BINARY && st.rhs.op === IR.ADD &&
      ((isName(st.rhs.exp1) && foldInteger(st.rhs.exp2) == 1) || (isName(st.rhs.exp2) && foldInteger(st.rhs.exp1) == 1))
  end
end

"""
The Integer literal the last top-level assignment of `name` in `before` gives it; `nothing` if there is none, it is not
a literal, or a statement after it assigns `name`.
"""
function counterStart(name::Symbol, before::AbstractVector{IR.Statement}, iterValues::Dict{Symbol, Int},
                      lowering::BodyLowering)::Union{Nothing, Int}
  for k in length(before):-1:1
    local st::IR.Statement = before[k]
    (st isa IR.ASSIGNMENT && st.lhs isa IR.CREF && st.lhs.cref.name === name) &&
      return foldInteger(prepare(st.rhs, iterValues, lowering))
    haskey(assignmentCounts(IR.Statement[st]), name) && return nothing
  end
  return nothing
end

function appendStatement!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, s::IR.ASSIGNMENT,
                          active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  if s.lhs isa IR.TUPLE
    #= (a, b, ...) := f(...) (MSL TimeTable's when: (a, b, nextEventScaled, last) :=
       getInterpolationCoefficients(...)): one assignment per target; f runs once per
       target, an impure f is not supported. =#
    (s.rhs isa IR.CALL && s.rhs.attributes.impure) && unsupported("a tuple assignment from an impure function", s.rhs)
    local elements::Vector{Tuple{IR.Expression, IR.Expression}} = tupleElements(s.lhs.elements, s.rhs)
    if lowering.temporaries !== nothing && !lowering.temporaries.symbolic && readsBack(elements, s.rhs) != :last
      #= f reads what it gives (`(x, n) := f(x, n)`): its outputs into temporaries first =#
      local writes::Vector{ElementWrite} = ElementWrite[]
      for (target, element) in elements
        (lowering.allowContinuous || isDiscreteType(IR.typeOf(target))) || continue
        elementWrites!(writes, prepare(target, iterValues, lowering), prepare(element, iterValues, lowering), active, lowering) ||
          return false
      end
      assignWrites!(ops, assigned, writes, s.source, lowering, true)
      return true
    end
    for (target, element) in tupleAssignElements(elements, s.rhs)
      emitAssignment!(ops, assigned, target, element, s.source, active, iterValues, lowering) || return false
    end
    return true
  end
  return emitAssignment!(ops, assigned, s.lhs, s.rhs, s.source, active, iterValues, lowering)
end

"""
An if-statement: each branch's statements under its condition and the earlier ones' negations. Conditions that read a
variable the branches assign are evaluated once, before them, into temporaries (each assignment is `v := if c then e
else v`: `c` read after the branch's earlier assignments, `if n == 0 then n := 1; m := m + 1` left m), each only where
the earlier conditions were false (`if d < 0 ... elseif sqrt(d) > 0` never takes the square root of a negative d).
"""
function appendStatement!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, s::IR.IF_STATEMENT,
                          active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  local guard::Union{Nothing, IR.Expression} = active
  local conditions::Vector{IR.Expression} = IR.Expression[prepare(b.condition, iterValues, lowering) for b in s.branches]
  if lowering.temporaries !== nothing && conditionsReadAssigned(conditions, s)
    local reached::Union{Nothing, IR.Expression} = active
    for (k, c) in enumerate(conditions)
      local tmp::IR.CREF = temporary!(lowering.temporaries, (:condition, objectid(s), k), IR.T_BOOLEAN())
      #= where the if-statement runs and the earlier conditions were false (its value elsewhere is not read) =#
      push!(ops, IR.ASSIGNMENT(tmp, reached === nothing ? c : IR.IF_EXPRESSION(reached, c, IR.BOOLEAN(false), IR.T_BOOLEAN()),
                               s.source))
      push!(assigned, tmp.cref.name)
      conditions[k] = tmp
      reached = andCondition(reached, notCondition(tmp))
    end
  end
  for (b, c) in zip(s.branches, conditions)
    appendBody!(ops, assigned, b.body, andCondition(guard, c), iterValues, lowering) || return false
    guard = andCondition(guard, notCondition(c))
  end
  return appendBody!(ops, assigned, s.elseBody, guard, iterValues, lowering)
end

"Whether one of `conditions` reads (outside `pre()`) a variable the if-statement `s` assigns (by its array: `elementBase`)."
function conditionsReadAssigned(conditions::Vector{IR.Expression}, s::IR.IF_STATEMENT)::Bool
  local targets::Set{Symbol} = assignedBases(IR.Statement[s])
  isempty(targets) && return false
  return any((c::IR.Expression) -> any((r::IR.ComponentRef) -> elementBase(r) in targets, crefsReadOutsidePre(c)), conditions)
end

function appendStatement!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, s::IR.FOR_STATEMENT,
                          active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  local values = rangeValues(prepare(s.iterator.range, iterValues, lowering))
  values === nothing && return false
  #= one table for all the iterations: the statements are lowered with its values at once =#
  local nested::Dict{Symbol, Int} = copy(iterValues)
  for v in values
    nested[s.iterator.name] = v
    appendBody!(ops, assigned, s.body, active, nested, lowering) || return false
  end
  return true
end

#= Nested whens are not Modelica; the top-level ones are lifted on their own. =#
appendStatement!(::Vector{IR.Statement}, ::Vector{Symbol}, ::IR.WHEN_STATEMENT,
                 ::Union{Nothing, IR.Expression}, ::Dict{Symbol, Int}, ::BodyLowering)::Bool = true

"""
An assert in a when body (`allowContinuous`: the when lifter) is checked where the body runs,
under its conditions: `not guard or c`. In a regular algorithm the top-level asserts are
`assertsOfAlgorithms`'.
"""
function appendStatement!(ops::Vector{IR.Statement}, ::Vector{Symbol}, s::IR.ASSERT,
                          active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  lowering.allowContinuous || return true
  local c = prepare(s.condition, iterValues, lowering)
  active === nothing || (c = orCondition(notCondition(active), c))
  push!(ops, IR.ASSERT(c, prepare(s.message, iterValues, lowering), s.level, s.source))
  return true
end

"""
`terminate()`; under a condition an if-statement of it (a when body runs it where the condition holds, an algorithm
section's run makes it the when-equations of its condition: `realAssignmentEquations`).
"""
function appendStatement!(ops::Vector{IR.Statement}, ::Vector{Symbol}, s::IR.TERMINATE,
                          active::Union{Nothing, IR.Expression}, iterValues::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  (lowering.allowContinuous && !isFalse(active)) || return true
  local t::IR.TERMINATE = IR.TERMINATE(prepare(s.message, iterValues, lowering), s.source)
  push!(ops, (active === nothing || active isa IR.BOOLEAN) ? t :
             IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(active, IR.Statement[t])], IR.Statement[], s.source))
  return true
end

#= A call for its side effects (a print, a file): no variable depends on it. Not run. =#
appendStatement!(::Vector{IR.Statement}, ::Vector{Symbol}, ::IR.NORETCALL,
                 ::Union{Nothing, IR.Expression}, ::Dict{Symbol, Int}, ::BodyLowering)::Bool = true

function appendStatement!(::Vector{IR.Statement}, ::Vector{Symbol}, s::IR.Statement,
                          ::Union{Nothing, IR.Expression}, ::Dict{Symbol, Int}, lowering::BodyLowering)::Bool
  lowering.allowContinuous && unsupported("this statement in $(lowering.where)", s)
  return true
end

"""
    emitAssignment!(ops, assigned, lhs, rhs, source, active, iterValues, lowering)

`lhs := rhs` as assignments of the scalar variables `lhs` names (all of an array's elements,
one under a guard `i == k` for a subscript `i` that is not a literal; in a lowering that runs as a when-equation a
record's fields, `recordFieldValues`), each the value `rhs` gives it, under the active condition:
`v := if active then e else v`. A Real target is left out unless `allowContinuous`. `false` if `lhs` is not a
reference or names a slice.
"""
function emitAssignment!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, @nospecialize(lhs::IR.Expression),
                         @nospecialize(rhs::IR.Expression), source::IR.Source, @nospecialize(active::Union{Nothing, IR.Expression}), iterValues::Dict{Symbol, Int},
                         lowering::BodyLowering)::Bool
  (lowering.allowContinuous || isDiscreteType(IR.typeOf(lhs))) || return true
  lhs = prepare(lhs, iterValues, lowering)
  rhs = prepare(rhs, iterValues, lowering)
  local writes::Vector{ElementWrite} = ElementWrite[]
  elementWrites!(writes, lhs, rhs, active, lowering) || return false
  assignWrites!(ops, assigned, writes, source, lowering, readsEarlierTarget(writes))
  return true
end

"An element's assignment: the target, its guard (`nothing`: always) and its value."
const ElementWrite = Tuple{IR.CREF, Union{Nothing, IR.Expression}, IR.Expression}

"The element assignments of `lhs := rhs` under the condition `active` into `writes` (`emitAssignment!`); `false` where there are none."
function elementWrites!(writes::Vector{ElementWrite}, @nospecialize(lhs::IR.Expression), @nospecialize(rhs::IR.Expression),
                        @nospecialize(active::Union{Nothing, IR.Expression}), lowering::BodyLowering)::Bool
  lhs isa Union{IR.CREF, IR.ARRAY} || return false
  if lhs isa IR.CREF && IR.typeOf(lhs) isa IR.T_RECORD && lowering.temporaries !== nothing && !lowering.temporaries.symbolic
    #= in a lowering that runs as a when-equation the variables are its fields (a when's `r := swapR(r)` assigned no
       variable); the symbolic run keeps the record whole (`AlgorithmRun`'s fields, a call's record equation evaluating
       it once) =#
    isFalse(active) && return true
    for (target, value) in recordFieldValues(lhs, rhs, IR.typeOf(lhs))
      push!(writes, (target, active, value))
    end
  else
    local targets::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}} = lhs isa IR.CREF ? scalarTargets(lhs) : literalTargets(lhs)
    isempty(targets) && return false
    for (target, guard, rhsIndices) in targets
      local c = andCondition(active, guard)
      isFalse(c) && continue
      push!(writes, (target, c, scalarizedRead(rhs, rhsIndices, target)))
    end
  end
  return true
end

"""
The element assignments `writes` as statements. `first`: a value reads an element the statement assigns before it (`x :=
{x[2], x[1]}`, `x := A * x`, `(x, n) := f(x, n)`): the right-hand side is evaluated before the assignment (MLS 11.2.1),
the values into temporaries first.
"""
function assignWrites!(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, writes::Vector{ElementWrite}, source::IR.Source,
                       lowering::BodyLowering, first::Bool)::Nothing
  if lowering.temporaries !== nothing && first
    for (k, (target, c, value)) in enumerate(writes)
      local tmp::IR.CREF = temporary!(lowering.temporaries, (:value, IR.toString(target.ty), k), target.ty)
      push!(ops, IR.ASSIGNMENT(tmp, value, source))
      push!(assigned, tmp.cref.name)
      writes[k] = (target, c, tmp)
    end
  end
  for (target, c, value) in writes
    push!(ops, IR.ASSIGNMENT(target, c === nothing ? value : IR.IF_EXPRESSION(c, value, target, target.ty), source))
    push!(assigned, target.cref.name)
  end
  return nothing
end

"""
Whether a value of the element assignments `writes` reads an element an assignment before it writes: by its name, or
the array of one whole, through a subscript that is not a literal, or subscripted from outside (`x`, `x[i]`, `x[1]` of
the arrays kept), or the record of a field whole (`r` of `r.a`: `r := swapR(r)`); not inside `pre()`.
"""
function readsEarlierTarget(writes::Vector{ElementWrite})::Bool
  #= one write (a scalar assignment) has no earlier target =#
  length(writes) > 1 || return false
  local names::Set{Symbol} = Set{Symbol}()
  local bases::Set{Symbol} = Set{Symbol}()
  local earlier::Vector{IR.ComponentRef} = IR.ComponentRef[]
  for (target, _, value) in writes
    local hit::Bool = any(crefsReadOutsidePre(value)) do r::IR.ComponentRef
      local subs::Vector{IR.Subscript} = IR.subscripts(r)
      return r.name in names || (elementBase(r) in bases && (isempty(subs) || !all(IR.isLiteralSubscript, subs))) ||
             any((t::IR.ComponentRef) -> length(t.parts) > length(r.parts) && IR.crefsOverlap(r, t), earlier)
    end
    hit && return true
    push!(names, target.cref.name)
    push!(bases, elementBase(target.cref))
    #= only a target of several parts can be longer than a read (the test above): the element writes of one array
       assignment, of one part each, were all scanned for each read (N writes: N^2 / 2 tests) =#
    length(target.cref.parts) > 1 && push!(earlier, target.cref)
  end
  return false
end

"""
    recordFieldValues(lhs, rhs, ty) -> Vector{Tuple{CREF, Expression}}

`lhs := rhs` of the record type `ty` as the assignments of its fields, a record field's in turn: the value of a
reference, a record value or an if-expression its field (`fieldExpression`); of the record's constructor its argument;
of a function's call its output's field in place (`TUPLE_ELEMENT`: a generated function returns a record's fields in
place, as for `tupleAssignElements`). An array field, or a record field of a call's output: not supported.
"""
function recordFieldValues(lhs::IR.CREF, rhs::IR.Expression, ty::IR.T_RECORD)::Vector{Tuple{IR.CREF, IR.Expression}}
  local out::Vector{Tuple{IR.CREF, IR.Expression}} = Tuple{IR.CREF, IR.Expression}[]
  local constructor::Bool = rhs isa IR.CALL && rhs.name === ty.name && length(rhs.arguments) == length(ty.fields)
  local call::Bool = rhs isa IR.CALL && !rhs.attributes.builtin && !constructor
  for (k, field) in enumerate(ty.fields)
    field.ty isa IR.T_ARRAY && unsupported("an assignment of a record with an array field whole", lhs)
    (call && field.ty isa IR.T_RECORD) && unsupported("an assignment of a function's record output with record fields", rhs)
    local target::IR.CREF = fieldExpression(lhs, field.name, field.ty)
    local value::IR.Expression = constructor ? rhs.arguments[k] : call ? IR.TUPLE_ELEMENT(rhs, k, field.ty) :
                                 fieldExpression(rhs, field.name, field.ty)
    field.ty isa IR.T_RECORD ? append!(out, recordFieldValues(target, value, field.ty)) : push!(out, (target, value))
  end
  return out
end

"""
The subscript of the `k`-th index of a dimension: an enumeration's literal (the scalarized
variables' names carry them), else the integer.
"""
indexOf(d::IR.Dimension, k::Int)::IR.Expression = d isa IR.DIM_ENUM ? IR.dimensionIndex(d, k) : IR.INTEGER(k)

"""
The subscripts of the last part of `cref` padded with whole dimensions to the dimensions of
its component's type, and those dimensions; `nothing` for a scalar.
"""
function paddedSubscripts(cref::IR.ComponentRef)::Union{Nothing, Tuple{Vector{IR.Subscript}, Vector{IR.Dimension}}}
  local dims = IR.dimensions(cref.parts[end].ty)
  isempty(dims) && return nothing
  local subs = copy(IR.subscripts(cref))
  length(subs) < length(dims) && append!(subs, IR.Subscript[IR.WHOLE() for _ in 1:(length(dims) - length(subs))])
  return (subs, dims)
end

"""
    literalTargets(lhs)

The scalar variables an assignment to an array literal of references assigns (`{x[1], x[2]} := {x[2], x[1]}`, the
arrays-kept frontend's `x := ...`): as `scalarTargets`, each element's at its position in the literal (the right-hand
side's element); empty where an element is no reference.
"""
function literalTargets(lhs::IR.ARRAY)::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}}
  local out::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}} = Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[]
  for (k, e) in enumerate(lhs.elements)
    local inner::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}} =
      e isa IR.ARRAY ? literalTargets(e) : e isa IR.CREF ? scalarTargets(e) : Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[]
    isempty(inner) && return Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[]
    for (t, g, idx) in inner
      push!(out, (t, g, Int[k; idx]))
    end
  end
  return out
end

"""
    scalarTargets(lhs)

The scalar variables an assignment to `lhs` assigns: `(target, guard, rhsIndices)` per
element, its guard (`nothing`, or `i == k` for a subscript `i` that is not a literal) and the
indices of the whole dimensions, which select the right-hand side's element.
"""
function scalarTargets(lhs::IR.CREF)::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}}
  local out = Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[]
  local padded = paddedSubscripts(lhs.cref)
  padded === nothing && return Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[(lhs, nothing, Int[])]
  local (subs, dims) = padded
  length(subs) == length(dims) || return out
  local elementTy::IR.ModelicaType = IR.elementType(lhs.cref.parts[end].ty)
  scalarTargets!(out, lhs, subs, dims, elementTy, 1, IR.Subscript[], nothing, Int[]) ||
    return Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}[]
  return out
end

"""
`scalarTargets` from subscript `pos` on, the subscripts before it `newSubs` under `guard`, the right-hand side's
indices `rhsIndices`: false if a subscript cannot be expanded.
"""
function scalarTargets!(out::Vector{Tuple{IR.CREF, Union{Nothing, IR.Expression}, Vector{Int}}}, lhs::IR.CREF,
                        subs::Vector{IR.Subscript}, dims::Vector{IR.Dimension}, elementTy::IR.ModelicaType, pos::Int,
                        newSubs::Vector{IR.Subscript}, guard::Union{Nothing, IR.Expression}, rhsIndices::Vector{Int})::Bool
  if pos > length(dims)
    push!(out, (IR.CREF(IR.withLastSubscripts(lhs.cref, newSubs), elementTy), guard, copy(rhsIndices)))
    return true
  end
  local n::Union{Nothing, Int} = IR.dimensionSize(dims[pos])
  local sub::IR.Subscript = subs[pos]
  if sub isa IR.WHOLE
    n === nothing && return false
    for k in 1:n
      scalarTargets!(out, lhs, subs, dims, elementTy, pos + 1, IR.Subscript[newSubs; IR.INDEX(indexOf(dims[pos], k))],
                     guard, Int[rhsIndices; k]) || return false
    end
  elseif IR.isLiteralSubscript(sub)
    scalarTargets!(out, lhs, subs, dims, elementTy, pos + 1, IR.Subscript[newSubs; sub], guard, rhsIndices) || return false
  elseif sub isa IR.INDEX
    n === nothing && return false
    for k in 1:n
      scalarTargets!(out, lhs, subs, dims, elementTy, pos + 1, IR.Subscript[newSubs; IR.INDEX(indexOf(dims[pos], k))],
                     andCondition(guard, indexEqualsCondition(sub.exp, k)), rhsIndices) || return false
    end
  else
    return false
  end
  return true
end

"""
    scalarizedRead(rhs, rhsIndices, fallback)

The element `rhsIndices` of `rhs`: of a reference, the scalar variable (for a subscript that
is not a literal, the chain `if i == 1 then x[1] elseif ...`, `fallback` last; of an index vector or a range, its
element at the position: `x[{2, 1}]`'s first `x[2]`); of another array expression, the expression subscripted.
"""
function scalarizedRead(rhs::IR.Expression, rhsIndices::Vector{Int}, fallback::IR.Expression)::IR.Expression
  rhs isa IR.CREF && return scalarizedCref(rhs, rhsIndices, fallback)
  isempty(rhsIndices) && return rhs
  local ty = IR.typeOf(rhs)
  local dims = IR.dimensions(ty)
  local elementTy = length(dims) <= length(rhsIndices) ? IR.elementType(ty) :
                    IR.T_ARRAY(IR.elementType(ty), dims[(length(rhsIndices) + 1):end])
  return IR.SUBSCRIPTED(rhs, IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in rhsIndices], elementTy)
end

function scalarizedCref(e::IR.CREF, rhsIndices::Vector{Int}, fallback::IR.Expression)::IR.Expression
  local padded = paddedSubscripts(e.cref)
  padded === nothing && return e
  local (subs, dims) = padded
  length(subs) == length(dims) || return fallback
  local elementTy::IR.ModelicaType = IR.elementType(e.cref.parts[end].ty)
  local candidates = Tuple{Union{Nothing, IR.Expression}, IR.Expression}[]
  scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, 1, 1, IR.Subscript[], nothing)
  isempty(candidates) && return fallback
  local result = fallback
  for (guard, value) in Iterators.reverse(candidates)
    result = guard === nothing ? value : IR.IF_EXPRESSION(guard, value, result, elementTy)
  end
  return result
end

"""
`scalarizedCref`'s elements of `e` from subscript `pos` on (the right-hand side's index `rhsPos`), the subscripts before
it `newSubs` under `guard`, onto `candidates`.
"""
function scalarizedCandidates!(candidates::Vector{Tuple{Union{Nothing, IR.Expression}, IR.Expression}}, e::IR.CREF,
                               rhsIndices::Vector{Int}, subs::Vector{IR.Subscript}, dims::Vector{IR.Dimension},
                               elementTy::IR.ModelicaType, pos::Int, rhsPos::Int, newSubs::Vector{IR.Subscript},
                               guard::Union{Nothing, IR.Expression})::Nothing
  if pos > length(dims)
    push!(candidates, (guard, IR.CREF(IR.withLastSubscripts(e.cref, newSubs), elementTy)))
    return nothing
  end
  local sub::IR.Subscript = subs[pos]
  local n::Union{Nothing, Int} = IR.dimensionSize(dims[pos])
  if sub isa IR.WHOLE
    rhsPos <= length(rhsIndices) || return nothing
    scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, pos + 1, rhsPos + 1,
                          IR.Subscript[newSubs; IR.INDEX(indexOf(dims[pos], rhsIndices[rhsPos]))], guard)
  elseif IR.isLiteralSubscript(sub)
    scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, pos + 1, rhsPos, IR.Subscript[newSubs; sub], guard)
  elseif sub isa IR.INDEX
    n === nothing && return nothing
    for k in 1:n
      scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, pos + 1, rhsPos,
                            IR.Subscript[newSubs; IR.INDEX(indexOf(dims[pos], k))],
                            andCondition(guard, indexEqualsCondition(sub.exp, k)))
    end
  elseif sub isa IR.SLICE
    #= the slice's dimension is the right-hand side's: its index there (`x := x[{2, 1}]` read x[2], then x[1]; it
       read x[1] and x[2], no swap) =#
    rhsPos <= length(rhsIndices) || return nothing
    local picks::Union{Nothing, Vector{IR.Expression}} = sliceIndices(sub.exp)
    (picks === nothing || !(1 <= rhsIndices[rhsPos] <= length(picks))) && return nothing
    local pick::IR.Expression = picks[rhsIndices[rhsPos]]
    if pick isa Union{IR.INTEGER, IR.ENUM_LITERAL}
      scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, pos + 1, rhsPos + 1,
                            IR.Subscript[newSubs; IR.INDEX(pick)], guard)
    else
      n === nothing && return nothing
      for k in 1:n
        scalarizedCandidates!(candidates, e, rhsIndices, subs, dims, elementTy, pos + 1, rhsPos + 1,
                              IR.Subscript[newSubs; IR.INDEX(indexOf(dims[pos], k))],
                              andCondition(guard, indexEqualsCondition(pick, k)))
      end
    end
  end
  return nothing
end

"""
    elementChains(e, variables)

`e` with each read of an element of a scalarized array (no variable of the whole in `variables`: the scalar code's)
through a subscript that is not a literal as the chain of the elements, `if i == 1 then x[1] elseif ... else x[n]`
(`scalarizedCref`; an index past the last reads the last): the callbacks read element variables (a when's
`x[k] := x[3 - k] + 10` read the whole `x`, not supported). Reads in `pre()` are left.
"""
elementChains(e::IR.Expression, variables::IR.VariableSet)::IR.Expression =
  IR.mapExpTopDown(e) do x::IR.Expression
    isBuiltinCallOf(x, (:pre,)) && return (x, false)
    x isa IR.CREF || return (x, true)
    local subs::Vector{IR.Subscript} = IR.subscripts(x.cref)
    (!isempty(subs) && all(s -> s isa IR.INDEX, subs) && !all(IR.isLiteralSubscript, subs) &&
     !haskey(variables, elementBase(x.cref))) || return (x, true)
    local padded = paddedSubscripts(x.cref)
    (padded === nothing || length(first(padded)) != length(subs)) && return (x, true)
    local dims::Vector{IR.Dimension} = last(padded)
    any(d -> IR.dimensionSize(d) === nothing, dims) && return (x, true)
    local lastElement::IR.CREF = IR.CREF(IR.withLastSubscripts(x.cref, IR.Subscript[IR.INDEX(indexOf(d, IR.dimensionSize(d))) for d in dims]),
                                         IR.elementType(x.cref.parts[end].ty))
    return (scalarizedCref(x, Int[], lastElement), false)
  end

"The indices a slice subscript picks (`{2, 1}`, `2:3` of literal bounds), in order; `nothing` for another."
function sliceIndices(e::IR.Expression)::Union{Nothing, Vector{IR.Expression}}
  e isa IR.ARRAY && return e.elements
  local range::Union{Nothing, StepRange{Int, Int}} = IndexReduction.literalRange(IndexReduction.foldTree(e))
  return range === nothing ? nothing : IR.Expression[IR.INTEGER(k) for k in range]
end

"""
    tupleAssignElements(targets, rhs)
    tupleAssignElements(elements, rhs)

`(a, b, ...) := f(...)` as one assignment per target of its output of `f` (`tupleElements`), in the order they
run. Each evaluates `f` again after the ones before it assigned their targets, so a target `f`
reads (outside pre()) goes last and `f` sees its old value in every element: `(s, y) :=
step(s, u)` gave `y` the step from the new `s`. A second such target, or one assigned element by
element (an array, a record), cannot be last: not supported (`appendStatement!` takes the outputs into temporaries).
"""
tupleAssignElements(targets::Vector{IR.Expression}, rhs::IR.Expression)::Vector{Tuple{IR.Expression, IR.Expression}} =
  tupleAssignElements(tupleElements(targets, rhs), rhs)

function tupleAssignElements(elements::Vector{Tuple{IR.Expression, IR.Expression}}, rhs::IR.Expression)::Vector{Tuple{IR.Expression, IR.Expression}}
  local back::Symbol = readsBack(elements, rhs)
  back === :last || unsupported("a tuple assignment whose function reads $(back === :array ? "an array or record" : "two") of its targets", rhs)
  local read::Vector{IR.ComponentRef} = crefsReadOutsidePre(rhs)
  local later::Vector{Bool} = Bool[any(r::IR.ComponentRef -> IR.crefsOverlap(r, target.cref), read) for (target, _) in elements]
  return vcat(elements[.!later], elements[later])
end

"""
    splitTupleEquations!(model, names = Symbol[]) -> Model

Each equation `(a, b, ...) = f(...)` that shares a variable with another one, or whose `f` is one of `names`, as an
equation per output (`tupleElements`): each such equation computes its outputs, an algorithm to the array code, and the shared variable is
known (Fluid.Dissipation's `(_, _, Re, Nu[k], _) = kc_flatTube(con_k, var_k)` for k = 1, 2, `Re` given: the mass flow in
`var_k` is the unknown).
"""
function splitTupleEquations!(model::IR.Model, names::Vector{Symbol} = Symbol[])::IR.Model
  for p::IR.Partition in model.continuous
    any(isTupleCall, p.equations) || continue
    local count::Dict{Symbol, Int} = tupleTargetCounts(p.equations)
    isempty(names) && all(<=(1), values(count)) && continue
    local equations::Vector{IR.Equation} = IR.Equation[]
    sizehint!(equations, length(p.equations) + sum(values(count); init = 0))
    for eq::IR.Equation in p.equations
      isTupleCall(eq) && (eq.rhs.name in names || sharesTarget(eq.lhs, count)) ? splitTupleEquation!(equations, eq) : push!(equations, eq)
    end
    p.equations = equations
  end
  return model
end

"Whether `eq` is `(a, b, ...) = f(...)`."
isTupleCall(::IR.Equation)::Bool = false
isTupleCall(eq::IR.SCALAR_EQUATION)::Bool = eq.lhs isa IR.TUPLE && eq.rhs isa IR.CALL

"How many tuple equations each variable is a target of."
function tupleTargetCounts(equations::Vector{IR.Equation})::Dict{Symbol, Int}
  local count::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for eq::IR.Equation in equations
    isTupleCall(eq) || continue
    for x::IR.Expression in (eq.lhs::IR.TUPLE).elements
      x isa IR.CREF && (count[x.cref.name] = get(count, x.cref.name, 0) + 1)
    end
  end
  return count
end

"Whether a target of `targets` is one of another tuple equation too (`tupleTargetCounts`)."
function sharesTarget(targets::IR.TUPLE, count::Dict{Symbol, Int})::Bool
  for x::IR.Expression in targets.elements
    x isa IR.CREF && count[x.cref.name] > 1 && return true
  end
  return false
end

"""
The equations of the tuple equation `eq`, one per Real output, into `equations`. An Integer or a Boolean output stays the call's
(`(yi, iNew) = interpolate(x, y, xi)`): in an equation of its own it is a discrete expression, computed at events only.
"""
function splitTupleEquation!(equations::Vector{IR.Equation}, eq::IR.SCALAR_EQUATION)::Nothing
  local targets::IR.TUPLE = eq.lhs
  local n::Int = length(targets.elements)
  local held::Vector{IR.Expression} = Vector{IR.Expression}(undef, n)
  local split::Vector{IR.Expression} = Vector{IR.Expression}(undef, n)
  local anyHeld::Bool = false
  for (k::Int, x::IR.Expression) in enumerate(targets.elements)
    local stays::Bool = isDiscreteTarget(x)
    anyHeld |= stays
    held[k] = stays ? x : IR.WILD()
    split[k] = stays ? IR.WILD() : x
  end
  anyHeld && push!(equations, IR.SCALAR_EQUATION(IR.TUPLE(held, targets.ty), eq.rhs, eq.ty, eq.source, eq.attributes))
  for (target::IR.Expression, output::IR.Expression) in tupleElements(split, eq.rhs)
    push!(equations, IR.SCALAR_EQUATION(target, output, IR.typeOf(target), eq.source, eq.attributes))
  end
  return nothing
end

"Whether the target `x` of a tuple is a variable neither Real nor a record."
isDiscreteTarget(::IR.Expression)::Bool = false
isDiscreteTarget(x::IR.CREF)::Bool = !(IR.elementType(IR.typeOf(x)) isa Union{IR.T_REAL, IR.T_RECORD})

"""
How the function of the tuple call `rhs` reads its targets (`tupleElements`): `:last` where one scalar at most, assigned last,
is read outside pre(); `:array` for an array or a record; `:several`.
"""
function readsBack(elements::Vector{Tuple{IR.Expression, IR.Expression}}, rhs::IR.Expression)::Symbol
  local read::Vector{IR.ComponentRef} = crefsReadOutsidePre(rhs)
  local n::Int = 0
  for (target, _) in elements
    any(r::IR.ComponentRef -> IR.crefsOverlap(r, target.cref), read) || continue
    IR.typeOf(target) isa Union{IR.T_ARRAY, IR.T_RECORD} && return :array
    n += 1
  end
  return n > 1 ? :several : :last
end

"""
The targets of `(a, b, ...) := f(...)`, each with its output of `f`; a record output is one element per field (a generated `f`
returns its fields in place).
"""
function tupleElements(targets::Vector{IR.Expression}, rhs::IR.Expression)::Vector{Tuple{IR.Expression, IR.Expression}}
  local outputTypes = rhs isa IR.CALL && rhs.ty isa IR.T_TUPLE ? rhs.ty.types : nothing
  local elements = Tuple{IR.Expression, IR.Expression}[]
  local pos = 0
  for (k, target) in enumerate(targets)
    (target isa IR.CREF || target isa IR.WILD) || unsupported("a tuple assignment to a target that is not a variable", target)
    local outTy = outputTypes === nothing ? IR.typeOf(target) : outputTypes[k]
    if outTy isa IR.T_RECORD
      for field in outTy.fields
        pos += 1
        field.ty isa IR.T_RECORD && unsupported("a tuple assignment of a record output with record fields", rhs)
        target isa IR.WILD ||
          push!(elements, (fieldExpression(target, field.name, field.ty), IR.TUPLE_ELEMENT(rhs, pos, field.ty)))
      end
    else
      pos += 1
      target isa IR.WILD || push!(elements, (target, IR.TUPLE_ELEMENT(rhs, pos, IR.typeOf(target))))
    end
  end
  return elements
end

#= When-equations from regular algorithm sections =#

"""
    liftAlgorithmWhens(algorithms, known)

The when-equations of regular algorithm sections, and the names of the variables they assign:

- an algorithm of when statements only: each when statement (a first branch `when initial()`
  is `initialWhensOfAlgorithms`', its elsewhen arms are here);
- else: each top-level `if c then v := e; end if` of a discrete `v` the section assigns nowhere
  else as `when c then v := e` (`liftIfToWhen!`); the whole body, unless it is one
  discrete assignment, as an initial when-equation (it runs once at the initialization, in
  order) and a when-equation on `change()` of its discrete inputs and of its relations with a
  continuous operand (MLS 17.4.4: a non-when algorithm with discrete targets runs at every
  event that changes its inputs); its when statements, as above.

A Real variable the section assigns outside its when statements is an equation of its value at the end; read before that
assignment, its value there is in its place (`valuesInOrder`, `SectionInOrder`; `realStarts` as `AlgorithmRun`'s).
"""
function liftAlgorithmWhens(algorithms::Vector{IR.ALGORITHM}, known::Set{Symbol}, pools::IdDict{IR.ALGORITHM, Temporaries},
                            realStarts::Dict{Symbol, IR.Expression},
                            functions::Union{Nothing, Vector{IR.ModelicaFunction}})::Tuple{Vector{IR.Equation}, Set{Symbol}}
  local out = IR.Equation[]
  local lifted = Set{Symbol}()
  for alg in algorithms
    isempty(alg.statements) && continue
    local temps::Temporaries = pools[alg]
    if all(s -> s isa IR.WHEN_STATEMENT, alg.statements)
      foreach(s -> liftAlgorithmWhenStatement!(out, s, lifted, temps), alg.statements)
      continue
    end
    local counts = assignmentCounts(alg.statements)
    local last::LastAssignments = LastAssignments(alg.statements)
    earlierValues!(temps, alg.statements, last, realStarts, functions)
    #= the conditions of the ifs lifted on their own: the body's lifting has no when of their sample() =#
    local own::Vector{Int} = ownIfs(alg.statements, counts, last)
    foreach(k::Int -> liftIfToWhen!(out, alg.statements[k], alg.source), own)
    local ownWhens = IR.Expression[alg.statements[k].branches[1].condition for k in own]
    isSingleDiscreteAssignment(alg.statements) ||
      liftBodyToWhens!(out, alg.statements, alg.source, lifted, known, ownWhens, temps, realStarts)
    foreach(s -> s isa IR.WHEN_STATEMENT && liftAlgorithmWhenStatement!(out, s, lifted, temps),
            whensInOrder(alg.statements, last, temps, realStarts))
  end
  return (out, lifted)
end

"Whether `stmts` is one assignment of a discrete-time variable."
isSingleDiscreteAssignment(stmts::Vector{IR.Statement})::Bool =
  length(stmts) == 1 && stmts[1] isa IR.ASSIGNMENT && !(stmts[1].lhs isa IR.TUPLE) && isDiscreteType(IR.typeOf(stmts[1].lhs))

"""
A top-level when statement of an algorithm. A first branch `when initial()` alone is
`initialWhensOfAlgorithms`' (it runs the statements): here only its elsewhen arms. Any other
when entirely, an initial arm (`when {c, initial()}`) as an initial when-equation too.
"""
function liftAlgorithmWhenStatement!(out::Vector{IR.Equation}, s::IR.WHEN_STATEMENT, lifted::Set{Symbol},
                                     temps::Temporaries)::Nothing
  local first = s.branches[1]
  if first.atInitial && isempty(first.triggers) && !first.atTerminal
    length(s.branches) > 1 || return nothing
    local elsewhens::Union{Nothing, IR.WHEN_EQUATION} = whenEquationOf(s.branches[2:end], s.source, lifted, temps)
    elsewhens === nothing || push!(out, elsewhens)
    return nothing
  end
  if first.atInitial
    #= An initial arm the lifter cannot lower stays empty (its variables start from their
       start values): a fallback that changes the result, reported. =#
    local (initOps, initAssigned) = try
      bodyStatements(first.body, BodyLowering(true, true, "a when body", temps))
    catch err
      _fallback(err, :algorithmInitialArm; only = UnsupportedLowering, impact = :result)
      (IR.Statement[], Symbol[])
    end
    union!(lifted, initAssigned)
    isempty(initOps) || push!(out, initialWhen(initOps, s.source))
  end
  local weq::Union{Nothing, IR.WHEN_EQUATION} = whenEquationOf(s.branches, s.source, lifted, temps)
  weq === nothing || push!(out, weq)
  return nothing
end

"""
The when-equation of a when statement's branches: the runtime arm (`initial()` false), every
assignment lifted (continuous and discrete: in a when all targets are event-updated), the
if-statements as guarded assignments. A branch that never runs (`when initial()` alone)
contributes nothing. `nothing` if no branch has statements.
"""
function whenEquationOf(branches::Vector{IR.WhenBranch}, source::IR.Source, lifted::Set{Symbol},
                        temps::Temporaries)::Union{Nothing, IR.WHEN_EQUATION}
  local out = IR.WhenBranch[]
  for b in branches
    local triggers = IR.Expression[replaceInitial(t, false) for t in b.triggers]
    local runs = !isempty(triggers) || b.atTerminal
    local (ops, assigned) = runs ? bodyStatements(b.body, BodyLowering(false, true, "a when body", temps)) : (IR.Statement[], Symbol[])
    union!(lifted, assigned)
    push!(out, IR.WhenBranch(triggers, false, b.atTerminal, preStarts(ops)))
  end
  #= Trailing branches without statements are left out: an elsewhen without effect. =#
  while !isempty(out) && isempty(out[end].body)
    pop!(out)
  end
  isempty(out) && return nothing
  return IR.WHEN_EQUATION(out, IR.REGULAR_WHEN, source, IR.DEFAULT_ATTRIBUTES)
end

"""
A top-level `if c then v := e; end if` of a discrete `v` (one branch of one assignment, no
else) that the section assigns nowhere else (`counts`) as `when c then v := e`: its event is
`c`'s (a `sample()` the body's lifting has no trigger for). An if with an elseif or an else, or a
`v` another statement assigns (`v := v * 10` after it), is the body's lifting's alone, which runs
the section in order: a when of the first branch beside it assigned `v` twice at one event.
"""
function liftIfToWhen!(out::Vector{IR.Equation}, s::IR.IF_STATEMENT, source::IR.Source)::Nothing
  push!(out, IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[s.branches[1].condition], false, false,
                                             preStarts(IR.Statement[s.branches[1].body[1]]))],
                              IR.REGULAR_WHEN, source, IR.DEFAULT_ATTRIBUTES))
  return nothing
end

"Whether the statement `s` is an if that `liftIfToWhen!` takes (`counts`: the section's assignments of each variable)."
function isOwnIf(s::IR.Statement, counts::Dict{Symbol, Int})::Bool
  (s isa IR.IF_STATEMENT && length(s.branches) == 1 && isempty(s.elseBody) && length(s.branches[1].body) == 1) ||
    return false
  local a = s.branches[1].body[1]
  (a isa IR.ASSIGNMENT && a.lhs isa IR.CREF && isDiscreteType(IR.typeOf(a.lhs)) && !(IR.typeOf(a.lhs) isa IR.T_ARRAY)) ||
    return false
  return get(counts, elementBase(a.lhs.cref), 0) == 1
end

"""
    LastAssignments(at, parts)

Of each variable an algorithm section assigns outside its when statements, by its path without subscripts (`c.a` of
`c[i].a[2]`: `unsubscriptedPath`), the last statement that does (`at`); of each record or component with such a part (`r`
of `r.a`) the last that assigns one (`parts`).
"""
struct LastAssignments
  at::Dict{Symbol, Int}
  parts::Dict{Symbol, Int}
end

function LastAssignments(stmts::Vector{IR.Statement})::LastAssignments
  local last::LastAssignments = LastAssignments(Dict{Symbol, Int}(), Dict{Symbol, Int}())
  for (k::Int, s::IR.Statement) in enumerate(stmts)
    s isa IR.WHEN_STATEMENT && continue
    foreachTarget(s) do c::IR.ComponentRef
      local path::Symbol = unsubscriptedPath(c)
      last.at[path] = k
      foreach(whole::Symbol -> (last.parts[whole] = k), pathWholes(path))
    end
  end
  return last
end

"The paths `path` is a part of (`c` and `c.r` of `c.r.a`)."
function pathWholes(path::Symbol)::Vector{Symbol}
  local text::String = String(path)
  return Symbol[Symbol(SubString(text, 1, prevind(text, dot))) for dot in findall('.', text)]
end

"The last statement of the section that may assign the variable `c`, what it is a part of or a part of it; 0 for none."
function lastAssignment(last::LastAssignments, c::IR.ComponentRef)::Int
  local path::Symbol = unsubscriptedPath(c)
  return max(get(last.at, path, 0), get(last.parts, path, 0), maximum(w::Symbol -> get(last.at, w, 0), pathWholes(path); init = 0))
end

"Whether the `k`-th statement `s` reads (outside `pre()`) a variable that a later one assigns (`lastAssignment`), not one of `except`."
function readsAssignedLater(s::IR.Statement, k::Int, last::LastAssignments, except::Set{Symbol} = NO_NAMES)::Bool
  any(>(k), values(last.at)) || return false
  local hit::Base.RefValue{Bool} = Ref(false)
  mapRoots(s) do e::IR.Expression
    hit[] = hit[] || any((c::IR.ComponentRef) -> lastAssignment(last, c) > k && !(elementBase(c) in except),
                         crefsReadOutsidePre(e))
    return e
  end
  return hit[]
end

"""
    ownIfs(stmts, counts, last) -> Vector{Int}

The statements of a section lifted as when-equations of their own (`liftIfToWhen!`). Not one that reads what a later
statement assigns: the body's lifting reads the values in order. Nor one on a `sample()` that a statement left to the
body reads, or whose variable such a statement reads (`m := 2 * n`): the body then has the tick's when-equation, and it
assigns both.
"""
function ownIfs(stmts::Vector{IR.Statement}, counts::Dict{Symbol, Int}, last::LastAssignments)::Vector{Int}
  local own::Vector{Int} = Int[k for (k, s) in enumerate(stmts) if isOwnIf(s, counts) && !readsAssignedLater(s, k, last)]
  isempty(own) && return own
  local samples::Vector{Set{IR.Expression}} = Set{IR.Expression}[samplesOf(s) for s in stmts]
  all(isempty, samples) && return own
  while true
    local left::Set{IR.Expression} = Set{IR.Expression}()
    local read::Set{Symbol} = Set{Symbol}()
    for k::Int in eachindex(stmts)
      (k in own || stmts[k] isa IR.WHEN_STATEMENT) && continue
      union!(left, samples[k])
      mapRoots(e::IR.Expression -> (foreach(c -> push!(read, elementBase(c)), crefsReadOutsidePre(e)); e), stmts[k])
    end
    local kept::Vector{Int} = filter(own) do k::Int
      isempty(samples[k]) || (isdisjoint(samples[k], left) && !(elementBase(stmts[k].branches[1].body[1].lhs.cref) in read))
    end
    length(kept) == length(own) && return own
    own = kept
  end
end

"The `sample()` calls the statement `s` reads."
function samplesOf(s::IR.Statement)::Set{IR.Expression}
  local out::Set{IR.Expression} = Set{IR.Expression}()
  mapRoots(e::IR.Expression -> (union!(out, samplesIn(e)); e), s)
  return out
end

"""
    preStarts(ops)

The straight-line statements of an algorithm's when-branch (or the body a when on its events runs), each target the
body reads before or in its first assignment (`eventReads!`: outside `pre()`, and the subscripts inside it; a read or a
target as far as it may reach, `readExtent`: an element target read through its whole array, a slice, a variable
subscript, `edge()` or `change()` too) first set to its `pre()` value, and every element a target through a subscript
that is not a literal may assign (`targetElements`: `s[k].a` all `s[i].a`): the variables an algorithm assigns start
from their pre() values (MLS 11.1.2), so `(s, y) := step(s)` reads the `s` before the event and `edge(flag)` before
`flag := ...` is false. The array code's event iteration reruns a fired body with the same pre() until nothing changes:
a body that read its targets' values of the previous pass never settled. A target no earlier statement assigns (through
any reference that may overlap it) and its own first assignment reads only as itself (an if-statement's guarded
`v := if c then e else v`) reads `pre(v)` there instead, no start; a body that reads no target before assigning it as
it is. UnsupportedLowering for a target through a subscript of a slice or of a dimension of no known size.
"""
function preStarts(ops::Vector{IR.Statement})::Vector{IR.Statement}
  #= the references read by the statements before, and those assigned, by their variable's first part, each as far as
     it may reach (`readExtent`) =#
  local reads::ReferenceExtents = ReferenceExtents()
  local assignedRefs::ReferenceExtents = ReferenceExtents()
  local assigned::Set{IR.Expression} = Set{IR.Expression}()
  local started::Set{IR.ComponentRef} = Set{IR.ComponentRef}()
  local starts::Vector{IR.Statement} = IR.Statement[]
  local out::Vector{IR.Statement} = Vector{IR.Statement}(undef, length(ops))
  for (k, op) in enumerate(ops)
    if !(op isa IR.ASSIGNMENT)
      mapRoots(e::IR.Expression -> noteReads!(reads, e), op)
      out[k] = op
      continue
    end
    if !(op.lhs isa IR.CREF) || op.lhs in assigned
      noteReads!(reads, op)
      op.lhs isa IR.CREF && addExtent!(assignedRefs, op.lhs.cref)
      out[k] = op
      continue
    end
    push!(assigned, op.lhs)
    local target::IR.ComponentRef = op.lhs.cref
    if readExtent(target) != target
      #= through a subscript that is no literal: every element it may assign starts from pre() (its index may change
         between the passes and within the body) =#
      local elements::Union{Nothing, Vector{IR.ComponentRef}} = targetElements(target)
      elements === nothing && unsupported("an algorithm's target through a subscript of a slice or of a dimension of no known size", target)
      for c::IR.ComponentRef in elements
        startFromPre!(starts, started, c, op)
      end
      noteReads!(reads, op)
      addExtent!(assignedRefs, target)
      out[k] = op
      continue
    end
    local start::Bool = overlapsExtent(reads, target)
    local first::IR.ASSIGNMENT = op
    if !start
      #= its own first assignment reading it only as itself, no earlier statement assigning it (through any reference):
         that reads pre(v), no start =#
      local own::IR.ASSIGNMENT = IR.ASSIGNMENT(op.lhs, IR.mapExpTopDown(op.rhs) do x::IR.Expression
        (IR.isBuiltinCall(x, :pre) || IR.isBuiltinCall(x, :change) || IR.isBuiltinCall(x, :edge)) && return (x, false)
        x == op.lhs && return (builtinCall(:pre, IR.Expression[x], IR.typeOf(x)), false)
        return (x, true)
      end, op.source)
      local ownReads::ReferenceExtents = ReferenceExtents()
      noteReads!(ownReads, own)
      local readsItself::Bool = own.rhs != op.rhs
      if overlapsExtent(ownReads, target) || (readsItself && overlapsExtent(assignedRefs, target))
        start = true
      else
        first = own
      end
    end
    start && startFromPre!(starts, started, target, op)
    noteReads!(reads, first)
    addExtent!(assignedRefs, target)
    out[k] = first
  end
  return isempty(starts) ? out : IR.Statement[starts; out]
end

"References by their variable's first part, each as far as it may reach (`readExtent`), of `preStarts`."
const ReferenceExtents = Dict{Symbol, Set{IR.ComponentRef}}

"The reference `c`, as far as it may reach, into `table`."
function addExtent!(table::ReferenceExtents, c::IR.ComponentRef)::Nothing
  push!(get!(Set{IR.ComponentRef}, table, c.parts[1].name), readExtent(c))
  return nothing
end

"The references `e` reads at the event (`eventReads!`) into `reads`; returns `e` (for `mapRoots`)."
function noteReads!(reads::ReferenceExtents, e::IR.Expression)::IR.Expression
  for c::IR.ComponentRef in eventReads!(IR.ComponentRef[], e)
    addExtent!(reads, c)
  end
  return e
end

"What the assignment `op` reads at the event into `reads`: its value's references and its target's subscripts'."
function noteReads!(reads::ReferenceExtents, op::IR.ASSIGNMENT)::Nothing
  noteReads!(reads, op.rhs)
  local lhs::IR.Expression = op.lhs
  lhs isa IR.CREF || return nothing
  for sub::IR.Subscript in allSubscripts(lhs.cref)
    sub isa IR.INDEX && noteReads!(reads, sub.exp)
  end
  return nothing
end

"Whether `target` may overlap a reference of `table`."
function overlapsExtent(table::ReferenceExtents, target::IR.ComponentRef)::Bool
  local seen::Union{Nothing, Set{IR.ComponentRef}} = get(table, target.parts[1].name, nothing)
  seen === nothing && return false
  local extent::IR.ComponentRef = readExtent(target)
  extent in seen && return true
  for r::IR.ComponentRef in seen
    IR.crefsOverlap(r, extent) && return true
  end
  return false
end

"`c := pre(c)` onto `starts`, once per reference (`started`), of the type and at the source of the assignment `op`."
function startFromPre!(starts::Vector{IR.Statement}, started::Set{IR.ComponentRef}, c::IR.ComponentRef,
                       op::IR.ASSIGNMENT)::Nothing
  c in started && return nothing
  push!(started, c)
  local ty::IR.ModelicaType = IR.typeOf(op.lhs)
  local ref::IR.CREF = IR.CREF(c, ty)
  push!(starts, IR.ASSIGNMENT(ref, builtinCall(:pre, IR.Expression[ref], ty), op.source))
  return nothing
end

"""
    eventReads!(out, e) -> Vector{ComponentRef}

The references `e` reads at the event, pushed onto `out`: outside `pre()`, and inside it the subscripts' (`pre(buf[idx])`
reads `idx` now).
"""
function eventReads!(out::Vector{IR.ComponentRef}, e::IR.Expression)::Vector{IR.ComponentRef}
  if IR.isBuiltinCall(e, :pre)
    IR.foreachExp(e) do x::IR.Expression
      x isa IR.CREF || return nothing
      for sub in allSubscripts(x.cref)
        sub isa IR.INDEX && eventReads!(out, sub.exp)
      end
      return nothing
    end
    return out
  end
  e isa IR.CREF && push!(out, e.cref)
  for c::IR.Expression in IR.children(e)
    eventReads!(out, c)
  end
  return out
end

"The names of the references `ops` assign (the starts `preStarts` adds too)."
assignedNames(ops::Vector{IR.Statement})::Set{Symbol} =
  Set{Symbol}(op.lhs.cref.name for op in ops if op isa IR.ASSIGNMENT && op.lhs isa IR.CREF)

"""
    readExtent(c) -> ComponentRef

The part of the variables a reference `c` may reach: `c`, or `c` cut before its first subscript that is not a literal
(an Integer's or an enumeration literal's: an iterator's, a parameter's, a slice: `x[i]` may be any element of `x`,
`a[i].x` any of `a`).
"""
function readExtent(c::IR.ComponentRef)::IR.ComponentRef
  for (k, p) in enumerate(c.parts)
    all(IR.isLiteralSubscript, p.subscripts) && continue
    return IR.ComponentRef(IR.CrefPart[c.parts[1:(k - 1)]; IR.unsubscriptedPart(p)])
  end
  return c
end

"""
    targetElements(c) -> Union{Nothing, Vector{ComponentRef}}

The elements a target reference may assign: `c` with each subscript that is not a literal replaced by every index of its
dimension (`s[k].a`: `s[1].a`, `s[2].a`; the product of those dimensions' sizes, as a variable has elements);
`nothing` for a slice or a dimension of no known size.
"""
function targetElements(c::IR.ComponentRef)::Union{Nothing, Vector{IR.ComponentRef}}
  local prefixes::Vector{Vector{IR.CrefPart}} = Vector{IR.CrefPart}[IR.CrefPart[]]
  for p in c.parts
    local choices::Vector{Vector{IR.Subscript}} = Vector{IR.Subscript}[IR.Subscript[]]
    local dims::Vector{IR.Dimension} = IR.dimensions(p.ty)
    all(IR.isLiteralSubscript, p.subscripts) || length(dims) >= length(p.subscripts) || return nothing
    for (k, sub) in enumerate(p.subscripts)
      if IR.isLiteralSubscript(sub)
        choices = Vector{IR.Subscript}[IR.Subscript[ch; sub] for ch in choices]
        continue
      end
      sub isa IR.INDEX || return nothing
      local n::Union{Nothing, Int} = IR.dimensionSize(dims[k])
      n === nothing && return nothing
      #= loops, not nested comprehensions: the inner one would capture (box) the reassigned choices =#
      local nextChoices::Vector{Vector{IR.Subscript}} = Vector{Vector{IR.Subscript}}(undef, length(choices) * length(1:n))
      local m::Int = 0
      for ch::Vector{IR.Subscript} in choices, i::Int in 1:n
        m += 1
        nextChoices[m] = IR.Subscript[ch; IR.INDEX(IR.dimensionIndex(dims[k], i))]
      end
      choices = nextChoices
    end
    local nextPrefixes::Vector{Vector{IR.CrefPart}} = Vector{Vector{IR.CrefPart}}(undef, length(prefixes) * length(choices))
    local filled::Int = 0
    for q::Vector{IR.CrefPart} in prefixes, ch::Vector{IR.Subscript} in choices
      filled += 1
      nextPrefixes[filled] = IR.CrefPart[q; IR.CrefPart(p.name, ch, p.ty)]
    end
    prefixes = nextPrefixes
  end
  return IR.ComponentRef[IR.ComponentRef(q) for q in prefixes]
end

"""
    assignmentCounts(stmts)

How often the statements assign each variable (the targets of assignments and tuple
assignments, in if-, for-, while- and when-statements too), an element of an array as its array
(`elementBase`: `x[k]` and `x[1]` are one variable's).
"""
function assignmentCounts(stmts::Vector{IR.Statement})::Dict{Symbol, Int}
  local counts::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for s::IR.Statement in stmts
    countAssignments!(counts, s)
  end
  return counts
end

"`assignmentCounts` of the statement `s` (its nested statements too) added to `counts`."
countAssignments!(counts::Dict{Symbol, Int}, s::IR.Statement)::Nothing =
  foreachTarget((c::IR.ComponentRef) -> (n = elementBase(c); counts[n] = get(counts, n, 0) + 1), s)

"`f` of each variable's reference the statement `s` assigns, in if-, for-, while- and when-statements too."
function foreachTarget(f::F, s::IR.Statement)::Nothing where {F}
  if s isa IR.ASSIGNMENT
    local lhs::IR.Expression = s.lhs
    if lhs isa IR.TUPLE
      for t::IR.Expression in lhs.elements
        t isa IR.CREF && f(t.cref)
      end
    elseif lhs isa IR.CREF
      f(lhs.cref)
    end
  elseif s isa Union{IR.IF_STATEMENT, IR.WHEN_STATEMENT}
    for b in s.branches, x::IR.Statement in b.body
      foreachTarget(f, x)
    end
    if s isa IR.IF_STATEMENT
      for x::IR.Statement in s.elseBody
        foreachTarget(f, x)
      end
    end
  elseif s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT}
    for x::IR.Statement in s.body
      foreachTarget(f, x)
    end
  end
  return nothing
end

"""
A regular algorithm's body as an initial when-equation (the body run once at the
initialization, `initial()` true) and a when-equation on `change()` of its discrete inputs and
of its relations with a continuous operand (`initial()` false): the source-style bodies
`y := y0; y := if time >= t[i] then x[i] else y` have their events in those relations, not in
the constant seed. A `sample()` the body reads (`if sample(t0, T) then n := 1; end if; n := n * 10`)
is an event of its own: a when-equation of the body on it, unless an if on it is lifted on its
own (`ownWhens`, the conditions of `liftIfToWhen!`'s whens: the body there twice at a tick).
"""
function liftBodyToWhens!(out::Vector{IR.Equation}, stmts::Vector{IR.Statement}, source::IR.Source,
                          lifted::Set{Symbol}, known::Set{Symbol}, ownWhens::Vector{IR.Expression}, temps::Temporaries,
                          realStarts::Dict{Symbol, IR.Expression})::Nothing
  local (initOps, initAssigned) = discreteStatements(stmts, true, temps, realStarts)
  local (runOps, runAssigned) = discreteStatements(stmts, false, temps, realStarts)
  union!(lifted, initAssigned)
  union!(lifted, runAssigned)
  (isempty(initOps) && isempty(runOps)) && return nothing
  isempty(initOps) || push!(out, initialWhen(initOps, source))
  #= an input read only through pre() changes the body one pass after it changes: `change(pre(x))`, the
     lifter's iterated form (MSL RadioButtonSource's `pre_reset := pre(reset)` fired on change(reset), read the
     old value, and never ran again: the buttons never reset) =#
  runOps = IR.Statement[op isa IR.ASSIGNMENT ? IR.ASSIGNMENT(op.lhs, preOfElements(op.rhs), op.source) : op for op in runOps]
  #= the run arm reruns at each pass of an event's iteration: the targets it reads start from their pre() values (MLS
     11.1.2; `if u <> pre(u) then n := n + u; end if` grew by u at every pass and never settled) =#
  runOps = preStarts(runOps)
  local events::Vector{IR.CREF} = hoistEventFunctions!(out, runOps, known, temps.variables, source)
  local direct = readOutsidePre(runOps)
  #= an input read through a subscript the body computes (`u[i]` in a loop over i) is each element it may read: change(u[i])
     follows i's last value only (Buildings TrueArrayConditional) =#
  local triggers = IR.Expression[]
  for c in discreteInputs(runOps, union(Set{Symbol}(runAssigned), assignedNames(runOps))), e in readElements(c)
    local t::IR.Expression = c.cref.name in direct ? changeCall(e) : changeCall(builtinCall(:pre, IR.Expression[e], e.ty))
    t in triggers || push!(triggers, t)
  end
  local relationsSeen = IR.Expression[]
  for op in runOps
    op isa IR.ASSIGNMENT || continue
    for r in relationsIn(op.rhs)
      (hasContinuousOperand(r, known) && !(r in relationsSeen)) || continue
      push!(relationsSeen, r)
    end
  end
  append!(triggers, IR.Expression[changeCall(r) for r in relationsSeen])
  #= a Real one (of floor()) is no discrete input by its type =#
  for k in events
    local c::IR.CALL = changeCall(k)
    c in triggers || push!(triggers, c)
  end
  if !isempty(runOps) && !isempty(triggers)
    local condition = foldl((a, b) -> IR.LBINARY(a, IR.OR, b), triggers)
    push!(out, IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[condition], false, false, runOps)],
                                IR.SECTION_WHEN, source, IR.DEFAULT_ATTRIBUTES))
  end
  isempty(runOps) && return nothing
  local owned = Set{IR.Expression}(c for w in ownWhens for c in samplesIn(w))
  for s in unique(c for op in runOps if op isa IR.ASSIGNMENT for c in samplesIn(op.rhs))
    s in owned && continue
    push!(out, IR.WHEN_EQUATION([IR.WhenBranch(IR.Expression[s], false, false, runOps)], IR.REGULAR_WHEN, source,
                                IR.DEFAULT_ATTRIBUTES))
  end
  return nothing
end

"""
The elements a reference through subscripts that are not literals may read (`u[i]`: `u[1]`, ..., `u[n]`; `a[i].b`:
`a[1].b`, ...; `targetElements`); the reference itself for another, where a size is not known, or past
`MAX_ELEMENT_TERMS` elements.
"""
function readElements(e::IR.CREF)::Vector{IR.CREF}
  all(p -> all(IR.isLiteralSubscript, p.subscripts), e.cref.parts) && return IR.CREF[e]
  local elements::Union{Nothing, Vector{IR.ComponentRef}} = targetElements(e.cref)
  (elements === nothing || length(elements) > MAX_ELEMENT_TERMS) && return IR.CREF[e]
  return IR.CREF[IR.CREF(c, e.ty) for c in elements]
end

"""
    hoistEventFunctions!(out, ops, known, variables, source) -> Vector{CREF}

The run arm's assignments `ops` (in place) with each event function of a continuous-time argument
(`EVENT_FUNCTIONS`, `readsContinuousTime`, outside `noEvent()`) read from a discrete protected variable `\$ALG_EVT_k`
of `variables`, an equation of `out` its definition: `k = integer(q)`, `q` the argument with the run's earlier
assignments in place (its value where the statement reads it). The run's trigger is its change: lifted beside other
statements, `n := integer(10 x)` ran at none of the argument's crossings and stayed 0 (MLS, "Event Triggering
Mathematical Functions": these functions make events outside when-clauses). `mod(a, b)` reads `a - k b` of
`k = floor(a / b)`, `rem(a, b)` of `k = div(a, b)`.
An argument that reads what the run assigns where the substitution does not reach (a whole array of assigned
elements) keeps its call, reported. Returns the variables.
"""
function hoistEventFunctions!(out::Vector{IR.Equation}, ops::Vector{IR.Statement}, known::Set{Symbol},
                              variables::IR.VariableSet, source::IR.Source)::Vector{IR.CREF}
  local current::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  local names::Set{Symbol} = assignedNames(ops)
  local bases::Set{Symbol} = Set{Symbol}(elementBase(op.lhs.cref) for op in ops if op isa IR.ASSIGNMENT && op.lhs isa IR.CREF)
  local byStep::Dict{IR.Expression, IR.CREF} = Dict{IR.Expression, IR.CREF}()
  for (i, op) in enumerate(ops)
    (op isa IR.ASSIGNMENT && op.lhs isa IR.CREF) || continue
    local rhs::IR.Expression = IR.mapExpTopDown(op.rhs) do x::IR.Expression
      IR.isBuiltinCall(x, :noEvent) && return (x, false)
      (isBuiltinCallOf(x, EVENT_FUNCTIONS) && any(a -> readsContinuousTime(a, variables, known), x.arguments)) ||
        return (x, true)
      local args::Vector{IR.Expression} = IR.Expression[inlineSiblings(a, current) for a in x.arguments]
      if any(a -> readsUnsubstituted(a, names, bases), args)
        try
          unsupported("an event function of what the algorithm assigns, read as a whole", x)
        catch err
          _fallback(err, :algorithmEventFunction; only = UnsupportedLowering, impact = :result)
        end
        return (x, false)
      end
      local step::IR.CALL = x.name === :mod ? builtinCall(:floor, IR.Expression[IR.BINARY(args[1], IR.DIV, args[2], x.ty)], x.ty) :
                            x.name === :rem ? builtinCall(:div, args, x.ty) : builtinCall(x.name, args, x.ty)
      local k::IR.CREF = get!(byStep, step) do
        local n::Int = length(byStep) + 1
        while haskey(variables, Symbol("\$ALG_EVT_", n))
          n += 1
        end
        local cref::IR.ComponentRef = IR.ComponentRef(Symbol("\$ALG_EVT_", n), x.ty)
        push!(variables, IR.Variable(cref, x.ty, IR.DISCRETE(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION, true,
                                     IR.NOT_CONNECTOR, IR.NO_SOURCE, :liftAlgorithms))
        local v::IR.CREF = IR.CREF(cref, x.ty)
        push!(out, IR.SCALAR_EQUATION(v, step, x.ty, source, IR.DEFAULT_ATTRIBUTES))
        v
      end
      x.name in (:mod, :rem) || return (k, false)
      return (IR.BINARY(x.arguments[1], IR.SUB, IR.BINARY(k, IR.MUL, x.arguments[2], x.ty), x.ty), false)
    end
    ops[i] = IR.ASSIGNMENT(op.lhs, rhs, op.source)
    current[op.lhs.cref.name] = inlineSiblings(rhs, current)
  end
  return collect(IR.CREF, values(byStep))
end

"""
Whether `e` reads, outside `pre()`, one of the assigned `names`, or an array of `bases` whole or by a subscript that is
not literal (what `inlineSiblings` does not replace by the run's values).
"""
function readsUnsubstituted(e::IR.Expression, names::Set{Symbol}, bases::Set{Symbol})::Bool
  local hit::Base.RefValue{Bool} = Ref(false)
  IR.mapExpTopDown(e) do x::IR.Expression
    isBuiltinCallOf(x, (:pre,)) && return (x, false)
    if x isa IR.CREF
      local subs::Vector{IR.Subscript} = IR.subscripts(x.cref)
      (x.cref.name in names ||
       (elementBase(x.cref) in bases && (isempty(subs) || !all(IR.isLiteralSubscript, subs)))) && (hit[] = true)
    end
    return (x, !hit[])
  end
  return hit[]
end

"The `sample()` calls in `e`."
function samplesIn(e::IR.Expression)::Vector{IR.Expression}
  local out = IR.Expression[]
  IR.foreachExp(x -> IR.isBuiltinCall(x, :sample) && push!(out, x), e)
  return out
end

"""
    preOfElements(e)

`e` with `pre({a, b, ...})[k]` (a literal index) as `pre(element k)`: the frontend's form of an array's
`pre()` read by element (RadioButtonSource's `pre(reset)`).
"""
preOfElements(e::IR.Expression)::IR.Expression = IR.mapExp(e) do x
  (x isa IR.SUBSCRIPTED && length(x.subscripts) == 1 && x.subscripts[1] isa IR.INDEX &&
   x.subscripts[1].exp isa IR.INTEGER && IR.isBuiltinCall(x.exp, :pre) && length(x.exp.arguments) == 1 &&
   x.exp.arguments[1] isa IR.ARRAY) || return x
  local elements = x.exp.arguments[1].elements
  local k = x.subscripts[1].exp.value
  (1 <= k <= length(elements)) || return x
  return builtinCall(:pre, IR.Expression[elements[k]], IR.typeOf(elements[k]))
end

"""
    readOutsidePre(ops) -> Set{Symbol}

The variables the statements' expressions read outside `pre()`.
"""
function readOutsidePre(ops::Vector{IR.Statement})::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  for op in ops
    if op isa IR.ASSIGNMENT
      addNamesRead!(out, op.rhs)
    elseif op isa IR.NORETCALL
      addNamesRead!(out, op.call)
    elseif op isa IR.ASSERT
      addNamesRead!(out, op.condition)
      addNamesRead!(out, op.message)
      addNamesRead!(out, op.level)
    end
  end
  return out
end

"The names of the variables `e` reads outside `pre()` (`crefsReadOutsidePre`) into `out`."
function addNamesRead!(out::Set{Symbol}, e::IR.Expression)::Nothing
  for c::IR.ComponentRef in crefsReadOutsidePre(e)
    push!(out, c.name)
  end
  return nothing
end

"""
The discrete-time variables the statements read (not `time`, not the variables they assign,
not the iterators of reductions), each once, in the order read: references whose type is
discrete.
"""
function discreteInputs(ops::Vector{IR.Statement}, assigned::Set{Symbol})::Vector{IR.CREF}
  local out = IR.CREF[]
  local seen = Set{Symbol}()
  local blocked = copy(assigned)
  local visit = e -> begin
    if e isa IR.CREF
      local name = e.cref.name
      (name === :time || name in blocked || name in seen || !isDiscreteType(e.ty)) && return
      push!(seen, name)
      push!(out, e)
    elseif e isa IR.REDUCTION
      foreach(it -> push!(blocked, it.name), e.iterators)
    end
  end
  for op in ops
    if op isa IR.ASSIGNMENT
      IR.foreachExp(visit, op.rhs)
    elseif op isa IR.NORETCALL
      IR.foreachExp(visit, op.call)
    elseif op isa IR.ASSERT
      IR.foreachExp(visit, op.condition); IR.foreachExp(visit, op.message); IR.foreachExp(visit, op.level)
    end
  end
  return out
end

#= Residuals and asserts from regular algorithm sections =#

"""
    residualsOfAlgorithms(algorithms, whenLifted, realStarts)

Equations of regular algorithm sections (not of when statements alone): their Real
assignments run symbolically (`realAssignmentEquations`), and a body of exactly one
assignment (others have order-sensitive semantics a flat list of residuals does not keep: MSL
OneWayClutch, most Digital gates) as the residual `v = e` of its discrete target, unless the
when lifter assigns it. The section is `v`'s one definition also where an equation reads `v` (PNlib's `firingSum := 0`
of a place without output transitions, `t = pret - pre(firingSum)`: `v` had no equation).
"""
function residualsOfAlgorithms(algorithms::Vector{IR.ALGORITHM}, whenLifted::Set{Symbol},
                               realStarts::Dict{Symbol, IR.Expression}, pools::IdDict{IR.ALGORITHM, Temporaries})::Vector{IR.Equation}
  local out = IR.Equation[]
  for alg in algorithms
    any(s -> !(s isa IR.WHEN_STATEMENT), alg.statements) || continue
    append!(out, realAssignmentEquations(alg.statements, alg.source, realStarts, whenLifted, runTemporaries(pools[alg])))
    count(s -> s isa IR.ASSIGNMENT && !(s.lhs isa IR.TUPLE), alg.statements) == 1 || continue
    for s in alg.statements
      (s isa IR.ASSIGNMENT && !(s.lhs isa IR.TUPLE)) || continue
      residualsOfAssignment!(out, s, whenLifted)
    end
  end
  return out
end

"A dynamic equation: already classified, not one for the discrete synthesis."
const DYNAMIC = IR.EquationAttributes(IR.EQ_CONTINUOUS, false, nothing, false)

"""
The residuals of `v := e` for a discrete `v`: `v = e`; of an array `v`, one per element
(`v[k] = e[k]`), each unless the when lifter assigns it.
"""
function residualsOfAssignment!(out::Vector{IR.Equation}, s::IR.ASSIGNMENT, whenLifted::Set{Symbol})::Nothing
  local ty = IR.typeOf(s.lhs)
  isDiscreteType(ty) || return nothing
  local lhs = s.lhs
  if !(ty isa IR.T_ARRAY)
    lhs isa IR.CREF && lhs.cref.name in whenLifted && return nothing
    push!(out, IR.SCALAR_EQUATION(lhs, s.rhs, ty, s.source, DYNAMIC))
    return nothing
  end
  lhs isa IR.CREF && lhs.cref.name in whenLifted && return nothing
  local n = IR.dimensionSize(ty.dimensions[1])
  if !(lhs isa IR.CREF) || n === nothing || n <= 0
    push!(out, IR.SCALAR_EQUATION(lhs, s.rhs, ty, s.source, DYNAMIC))
    return nothing
  end
  local elementTy = IR.elementType(ty)
  for k in 1:n
    local cref::IR.ComponentRef = IR.appendSubscripts(lhs.cref, IR.Subscript[IR.INDEX(IR.INTEGER(k))])
    cref.name in whenLifted && continue
    local rhsK = IR.SUBSCRIPTED(s.rhs, IR.Subscript[IR.INDEX(IR.INTEGER(k))], elementTy)
    push!(out, IR.SCALAR_EQUATION(IR.CREF(cref, elementTy), rhsK, elementTy, s.source, DYNAMIC))
  end
  return nothing
end

"""
    AlgorithmRun(values, assigned, wholes, paths, realStarts, readAsVariable, reassigned, oversized)

An algorithm section run symbolically: the values of the variables assigned so far; every
scalar name it assigns and the names of their wholes (`x` of `x[2]`, `r` of `r.a`); the targets' references without
their subscripts (`paths`: `c.a.x` of `c[1].a.x[2]`); the variables read in der(), edge() or change(), whose argument
is the variable itself; of the records it assigns whole more than once, how many of these assignments are to come;
the discrete variables whose value is past `ALGORITHM_VALUE_NODE_LIMIT` (not supported where it is read).
"""
struct AlgorithmRun
  values::Dict{Symbol, IR.Expression}
  assigned::Set{Symbol}
  wholes::Set{Symbol}
  paths::Set{Symbol}
  realStarts::Dict{Symbol, IR.Expression}
  readAsVariable::Set{Symbol}
  reassigned::Dict{Symbol, Int}
  oversized::Set{Symbol}
end

"""
    AlgorithmRun(ops, assigned, realStarts)

The run of the lowered statements `ops` (their assignments' targets `assigned`): the wholes of each target's
reference (`wholesOf`), its path (`unsubscriptedPath`).
"""
function AlgorithmRun(ops::Vector{IR.Statement}, assigned::Vector{Symbol}, realStarts::Dict{Symbol, IR.Expression})
  local wholes::Set{Symbol} = Set{Symbol}()
  local paths::Set{Symbol} = Set{Symbol}()
  local reassigned::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for op in ops
    op isa IR.ASSIGNMENT || continue
    local target::IR.CREF = op.lhs
    union!(wholes, wholesOf(target.cref))
    push!(paths, unsubscriptedPath(target.cref))
    target.ty isa IR.T_RECORD && (reassigned[target.cref.name] = get(reassigned, target.cref.name, 0) + 1)
  end
  filter!(r -> last(r) > 1, reassigned)
  return AlgorithmRun(Dict{Symbol, IR.Expression}(), Set{Symbol}(assigned), wholes, paths, realStarts, Set{Symbol}(), reassigned, Set{Symbol}())
end

"The name of `cref` without its subscripts (`c.a.x` of `c[1].a.x[2]`)."
unsubscriptedPath(cref::IR.ComponentRef)::Symbol = IR.hasSubscripts(cref) ? IR.withoutSubscripts(cref).name : cref.name

"Whether the path `p` is one of `paths`, a part of one (`c.r` of `c.r.a`) or has one as a part (`c.r.a` of `c.r`)."
function pathOverlaps(p::Symbol, paths::Set{Symbol})::Bool
  p in paths && return true
  local s::String = String(p)
  for q in paths
    local t::String = String(q)
    (isPathPart(t, s) || isPathPart(s, t)) && return true
  end
  return false
end

"Whether the path `path` is one of a part of `whole`: `whole` and a dot before the rest (`c.r.a` of `c.r`)."
isPathPart(whole::String, path::String)::Bool =
  ncodeunits(path) > ncodeunits(whole) && codeunit(path, ncodeunits(whole) + 1) == UInt8('.') && startswith(path, whole)

"""
    wholesOf(cref) -> Vector{Symbol}

The names of the wholes a reference is a part of, by its parts: each part with subscripts without them (`r.a` of
`r.a[2]`, `x` of `x[2]`), each part before the last as it is (`r` of `r.a`, `r.a[2]` of `r.a[2].b`).
"""
function wholesOf(cref::IR.ComponentRef)::Vector{Symbol}
  local out::Vector{Symbol} = Symbol[]
  for (k, p) in enumerate(cref.parts)
    IR.isSubscripted(p) && push!(out, IR.ComponentRef(IR.CrefPart[cref.parts[1:k - 1]; IR.unsubscriptedPart(p)]).name)
    k < length(cref.parts) && push!(out, IR.ComponentRef(cref.parts[1:k]).name)
  end
  return out
end

"Above this many nodes a value is not built: `if v[i] > m then m := v[i]` doubles it each time."
const ALGORITHM_VALUE_NODE_LIMIT = 10_000

"No names: the default of the sets that are only read (`algorithmValue`'s `variables`); never changed."
const NO_NAMES = Set{Symbol}()

"The operators whose argument is the variable itself, not its value so far in a section's run (`algorithmValue`)."
const VARIABLE_OPERATORS = (:pre, :der, :edge, :change, :previous)

"""
    algorithmValue(e, run; variables)

`e` with the section's variables read as their values so far: assigned before, the value;
assigned only later, the start value (Real) or `pre()` (discrete). Inside `pre()` a variable is
the value before the event; inside `der()`, `edge()` and `change()` the variable itself, which
its equation defines (its value at the end: not supported if it is assigned again later). The names `variables` are
read as the variables (their value at that point is the variable's).
"""
function algorithmValue(e::IR.Expression, run::AlgorithmRun; variables::Set{Symbol} = NO_NAMES)::IR.Expression
  local value::IR.Expression = unlimitedValue(e, run, variables)
  expressionLargerThan(value, ALGORITHM_VALUE_NODE_LIMIT) && oversized(e)
  return value
end

oversized(e::IR.Expression)::Union{} =
  unsupported("an algorithm section whose values exceed $(ALGORITHM_VALUE_NODE_LIMIT) nodes as equations", e)

"`algorithmValue` of any size."
function unlimitedValue(e::IR.Expression, run::AlgorithmRun, variables::Set{Symbol})::IR.Expression
  local visit = x -> begin
    if isBuiltinCallOf(x, VARIABLE_OPERATORS)
      x.name in (:pre, :previous) && return (x, false)
      for c in IR.crefsOf(x)
        c.name in run.assigned || continue
        haskey(run.values, c.name) || c.name in run.oversized || unsupported("$(x.name)() of a variable before the algorithm section assigns it", x)
        push!(run.readAsVariable, c.name)
      end
      return (x, false)
    end
    x isa IR.CREF || return (x, true)
    local cref::IR.ComponentRef = IR.hasSubscripts(x.cref) ? foldSubscripts(x.cref) : x.cref
    local name = cref.name
    name in variables && return (x, false)
    haskey(run.values, name) && return (run.values[name], false)
    name in run.oversized && oversized(x)
    if name in run.assigned
      isRealType(x.ty) && return (realStart(cref, x.ty, run.realStarts), false)
      return (preCall(IR.CREF(cref, x.ty)), false)
    end
    name in run.wholes && unsupported("a read of a whole array or record that an algorithm section assigns part by part", x)
    #= a field of a record the section assigns whole again later: of its value so far, not of the variable =#
    if !isempty(run.reassigned)
      local field::Union{Nothing, IR.Expression} = reassignedField(cref, x.ty, run)
      field === nothing || return (field, false)
    end
    #= x[j]: one of the elements the section assigns, chosen by the index (its array by its parts, `elementBase`; a
       target of its path: `c[1].a.y[:]` is none of `c[1].a.x[2]`'s) =#
    local base::Symbol = elementBase(cref)
    if base !== name && base in run.wholes && any(s -> !IR.isLiteralSubscript(s), IR.subscripts(cref)) &&
       pathOverlaps(unsubscriptedPath(cref), run.paths)
      local elements = scalarizedCref(IR.CREF(cref, x.ty), Int[], x)
      elements isa IR.IF_EXPRESSION || unsupported("this read of an array an algorithm section assigns", x)
      return (elementValues(elements, x, run, variables), false)
    end
    return (x, true)
  end
  return IR.mapExpTopDown(visit, e)
end

"The field `cref` (`r.a`, `r.v[2]`) of a record that `run` assigns whole again later, of its value so far; `nothing` for another reference."
function reassignedField(cref::IR.ComponentRef, @nospecialize(ty::IR.ModelicaType), run::AlgorithmRun)::Union{Nothing, IR.Expression}
  for n in 1:(length(cref.parts) - 1)
    local whole::IR.ComponentRef = IR.ComponentRef(cref.parts[1:n])
    (haskey(run.reassigned, whole.name) && haskey(run.values, whole.name)) || continue
    local value::IR.Expression = run.values[whole.name]
    local recordType::IR.ModelicaType = IR.elementType(cref.parts[n].ty)
    for part::IR.CrefPart in @view cref.parts[(n + 1):end]
      local k::Union{Nothing, Int} = recordType isa IR.T_RECORD ? findfirst(f::IR.Field -> f.name === part.name, recordType.fields) : nothing
      k === nothing && unsupported("this field of a record an algorithm section assigns whole", cref)
      value = fieldByIndex(value, k)
      recordType = IR.elementType(recordType.fields[k].ty)
      isempty(part.subscripts) || (value = Evaluation.selectElement(value, part.subscripts, recordType))
    end
    return value
  end
  return nothing
end

"The if-chain over the elements a read `x[j]` may be, each element (and guard) its value (`variables` read as such)."
function elementValues(chain::IR.Expression, read::IR.Expression, run::AlgorithmRun,
                       variables::Set{Symbol})::IR.Expression
  chain === read && return read
  return IR.IF_EXPRESSION(algorithmValue(chain.condition, run; variables),
                          algorithmValue(chain.thenExp, run; variables),
                          elementValues(chain.elseExp, read, run, variables), chain.ty)
end

"""
Whether `e` has more than `cap` nodes, counted as a tree (`nodesUpTo`): by the traversal, which makes no list of a
node's subexpressions (`IR.children`: a vector a node; the derivative solve asks it of every element's value).
"""
function expressionLargerThan(@nospecialize(e::IR.Expression), cap::Int)::Bool
  local n::Base.RefValue{Int} = Ref(0)
  return IR.anyExp((@nospecialize(x::IR.Expression)) -> (n[] += 1) > cap, e)
end

"`n` plus the nodes of `x` (the expression and its subexpressions), counted until the count is over `cap`."
function nodesUpTo(@nospecialize(x::IR.Expression), cap::Int, n::Int)::Int
  n += 1
  n > cap && return n
  for c::IR.Expression in IR.children(x)
    n = nodesUpTo(c, cap, n)
    n > cap && return n
  end
  return n
end

"""
    SectionInOrder(ops, ends, run, last)

An algorithm section outside its when statements, in order: its straight-line statements `ops` as its symbolic run takes
them (`AlgorithmRun`, `realAssignmentEquations`: the Real variables' assignments too, the temporaries names only), how many
there are after each statement of the section (`ends`), the run, and of each target's first part the last statement that assigns it (`last`). For the values of a variable where a
discrete assignment or a when statement reads it before the section's last assignment of it (`valuesInOrder`).
"""
struct SectionInOrder
  ops::Vector{IR.Statement}
  ends::Vector{Int}
  run::AlgorithmRun
  last::Dict{Symbol, Int}
end

"""
    sectionInOrder(stmts, initialValue, temps, realStarts) -> Union{Nothing, SectionInOrder}

The section `stmts` in order (`initialValue`: as `BodyLowering`'s); `nothing` where a statement of it is not lowered
(with Real targets `realAssignmentEquations` reports or refuses that).
"""
function sectionInOrder(stmts::Vector{IR.Statement}, initialValue::Bool, temps::Temporaries,
                        realStarts::Dict{Symbol, IR.Expression})::Union{Nothing, SectionInOrder}
  local ends::Vector{Int} = Int[]
  local (ops::Vector{IR.Statement}, assigned::Vector{Symbol}) = try
    bodyStatements(stmts, BodyLowering(initialValue, true, "an algorithm section with Real targets", runTemporaries(temps)); ends)
  catch err
    err isa UnsupportedLowering || rethrow()
    return nothing
  end
  local last::Dict{Symbol, Int} = Dict{Symbol, Int}(op.lhs.cref.parts[1].name => k for (k, op) in enumerate(ops) if op isa IR.ASSIGNMENT)
  return SectionInOrder(ops, ends, AlgorithmRun(ops, assigned, realStarts), last)
end

"The `k`-th straight-line statement of `section` run (`runAssignment!`), where it is an assignment."
function runStatement!(section::SectionInOrder, k::Int, temps::Temporaries)::Nothing
  local op::IR.Statement = section.ops[k]
  op isa IR.ASSIGNMENT && runAssignment!(section.run, op, get(temps.earlier, k, nothing))
  return nothing
end

"""
    isNamed(value, variables, inWhens, compared) -> Bool

Whether an earlier value may be a variable of its own (`earlierValues!`): it reads no discrete variable, `pre()`, `sample()`
or the like, nor a variable that a when statement of the section assigns (`inWhens`: in `when c then y := s; d := 1` the
variable would be evaluated again with the new d), only `variables` that are parameters or continuous. With relations only
where the section's discrete statements read its Real variables in comparisons alone (`compared`): the relations of
`n := level(s)` are what the statement runs at (`liftBodyToWhens!`).
"""
function isNamed(value::IR.Expression, variables::IR.VariableSet, inWhens::Set{Symbol}, compared::Bool)::Bool
  return !IR.anyExp(value) do x::IR.Expression
    isBuiltinCallOf(x, (:pre, :edge, :change, :sample, :initial)) && return true
    isBuiltinCallOf(x, EVENT_FUNCTIONS) && return !compared
    x isa IR.RELATION && return !compared
    x isa IR.CREF || return false
    elementBase(x.cref) in inWhens && return true
    local v::Union{Nothing, IR.Variable} = get(variables, x.cref.name, nothing)
    v === nothing && (v = get(variables, elementBase(x.cref), nothing))
    return isDiscreteType(x.ty) ? (v === nothing || !IR.isKnown(v)) : (v !== nothing && v.kind isa IR.DISCRETE)
  end
end

"Whether `e` reads the variables `names` in comparisons of Real values only (`s > 1`, not `level(s)` or `level(s) == 1`)."
function readsRealsCompared(@nospecialize(e::IR.Expression), names::Dict{Symbol, Int})::Bool
  local found::Base.RefValue{Bool} = Ref(false)
  IR.mapExpTopDown(e) do x::IR.Expression
    x isa IR.RELATION && isRealType(IR.typeOf(x.exp1)) && isRealType(IR.typeOf(x.exp2)) && return (x, false)
    (x isa IR.CREF && isRealType(x.ty) && (haskey(names, x.cref.name) || any(!IR.isLiteralSubscript, IR.subscripts(x.cref)))) && (found[] = true)
    return (x, true)
  end
  return !found[]
end

"How often the statements after the `k`-th of `ops` read the variable it assigns, up to the one that assigns it again."
function readsUntilReplaced(ops::Vector{IR.Statement}, k::Int)::Int
  local target::IR.ComponentRef = (ops[k]::IR.ASSIGNMENT).lhs.cref
  local base::Symbol = elementBase(target)
  local reads::Base.RefValue{Int} = Ref(0)
  for op::IR.Statement in @view(ops[(k + 1):end])
    if op isa IR.ASSIGNMENT
      reads[] += targetReads(op.rhs, target, base)
      op.lhs.cref == target && break
    else
      mapRoots(e::IR.Expression -> (reads[] += targetReads(e, target, base); e), op)
    end
  end
  return reads[]
end

"How often `e` reads `target` outside `pre()`: itself, or an element of its array `base` that may be it."
function targetReads(e::IR.Expression, target::IR.ComponentRef, base::Symbol)::Int
  local n::Int = 0
  for c::IR.ComponentRef in crefsReadOutsidePre(e)
    (c == target || (elementBase(c) === base && readExtent(c) != c)) && (n += 1)
  end
  return n
end

"Above this many nodes an earlier value of a Real variable is a variable of its own (`earlierValues!`)."
const EARLIER_VALUE_NODES = 30

"In a section without reads by discrete statements only where a value written out has more than this many nodes."
const WRITTEN_OUT_NODES = 1000

"""
    earlierValues!(temps, stmts, last, realStarts, functions) -> Nothing

The variables of the earlier values of a section: each value of more than `EARLIER_VALUE_NODES` nodes that a Real
assignment gives and a later one replaces is a protected variable `\$ALG_VAL_k` (`temps.earlier`), its equation the run's
(`realAssignmentEquations`), where a discrete assignment or a when statement of the section reads a Real variable before
its last assignment, or where the value is read more than once until it is replaced and the section's values get long
(`WRITTEN_OUT_NODES`). Its start is its value at the start values of what it reads, where that evaluates: in an algebraic
loop with the section Newton starts from it, as it did from the variables' own (`s = F(u)` with s given and u(start = -2)
went to the other root from 0). Where they get long, a last
value that later statements read gets one too, not the assigned variable, whose start and `fixed` are the model's. Written out at each read, the k-th
value of a running sum has k terms (`s := s + sin(i*u); n[i] := if s > 0.5 then 1 else 0` of 200: 64 s for a simulation),
and each step of `s := s + 0.1*sin(s)` doubles it. Not one that changes at events otherwise than its reader sees it
(`isNamed`).
"""
function earlierValues!(temps::Temporaries, stmts::Vector{IR.Statement}, last::LastAssignments,
                        realStarts::Dict{Symbol, IR.Expression}, functions::Union{Nothing, Vector{IR.ModelicaFunction}})::Nothing
  local body::Vector{IR.Statement} = IR.Statement[s for s in stmts if !(s isa IR.WHEN_STATEMENT)]
  (!any(hasRealTarget, body) || any(statementMentionsInitial, body)) && return nothing
  local section::Union{Nothing, SectionInOrder} = sectionInOrder(stmts, false, temps, realStarts)
  section === nothing && return nothing
  local readInOrder::Bool = any(k -> stmts[k] isa IR.WHEN_STATEMENT && readsAssignedLater(stmts[k], k, last), eachindex(stmts)) ||
    any(((k, op),) -> op isa IR.ASSIGNMENT && isDiscreteType(op.lhs.ty) && readsRealAfter(section, k, op.rhs), enumerate(section.ops))
  local long::Bool = growsLong(section)
  (readInOrder || long) || return nothing
  local running::SectionInOrder = sectionInOrder(stmts, false, temps, realStarts)::SectionInOrder
  local lastOf::Dict{Symbol, Int} = Dict{Symbol, Int}(op.lhs.cref.name => k for (k, op) in enumerate(running.ops) if op isa IR.ASSIGNMENT)
  local inWhens::Set{Symbol} = assignedBases(IR.Statement[s for s in stmts if s isa IR.WHEN_STATEMENT])
  local compared::Bool = all(op -> !(op isa IR.ASSIGNMENT && isDiscreteType(op.lhs.ty)) || readsRealsCompared(op.rhs, lastOf), running.ops) &&
    all(s -> !(s isa IR.WHEN_STATEMENT) || all(b -> all(t -> readsRealsCompared(t, lastOf), b.triggers), s.branches), stmts)
  local found::Vector{Tuple{Int, IR.CREF, IR.Expression}} = Tuple{Int, IR.CREF, IR.Expression}[]
  local next::Int = 1
  try
    for (k::Int, op::IR.Statement) in enumerate(running.ops)
      op isa IR.ASSIGNMENT || continue
      local value::Union{Nothing, IR.Expression} = runAssignment!(running.run, op)
      local replaced::Bool = k < lastOf[op.lhs.cref.name]
      (op.lhs.ty isa IR.T_REAL && expressionLargerThan(value, EARLIER_VALUE_NODES) &&
       ((readInOrder && replaced) || (long && readsUntilReplaced(running.ops, k) > (replaced ? 1 : 0))) &&
       isNamed(value, temps.variables, inWhens, compared)) || continue
      while haskey(temps.variables, Symbol("\$ALG_VAL_", next))
        next += 1
      end
      local v::IR.CREF = IR.CREF(IR.ComponentRef(Symbol("\$ALG_VAL_", next), op.lhs.ty), op.lhs.ty)
      push!(found, (k, v, value))
      running.run.values[op.lhs.cref.name] = v
      next += 1
    end
  catch err
    #= the lowerings that follow report it =#
    err isa UnsupportedLowering || rethrow()
    return nothing
  end
  local starts::Union{Nothing, Evaluation.StartValues} = functions === nothing ? nothing : Evaluation.StartValues(temps.variables, functions)
  for (k::Int, v::IR.CREF, value::IR.Expression) in found
    temps.earlier[k] = v
    #= in their order: a later one reads the earlier ones' starts =#
    local start::Union{Nothing, Float64} = starts === nothing ? nothing : Evaluation.evaluate(value, starts)
    local a::IR.VariableAttributes = IR.NO_ATTRIBUTES
    (start === nothing || !isfinite(start)) ||
      (a = withStart(a, start))
    push!(temps.variables, IR.Variable(v.cref, v.ty, IR.ALGEBRAIC(), nothing, a, IR.NO_DIRECTION, true, IR.NOT_CONNECTOR,
                                       IR.NO_SOURCE, :liftAlgorithms))
  end
  return nothing
end

"The attributes `a` with the start value `start`."
withStart(a::IR.VariableAttributes, start::Float64)::IR.VariableAttributes =
  IR.VariableAttributes(IR.REAL(start), a.fixed, a.nominal, a.min, a.max, a.unit, a.displayUnit, a.quantity, a.stateSelect)

"Whether a value of `section` written out has more than `WRITTEN_OUT_NODES` nodes, or its run is refused; runs it."
function growsLong(section::SectionInOrder)::Bool
  try
    for op::IR.Statement in section.ops
      op isa IR.ASSIGNMENT || continue
      local value::Union{Nothing, IR.Expression} = runAssignment!(section.run, op)
      (value === nothing || expressionLargerThan(value, WRITTEN_OUT_NODES)) && return true
    end
  catch err
    err isa UnsupportedLowering || rethrow()
    return true
  end
  return false
end

"""
What the statements of `section` after the `k`-th assign, each as far as its reference may reach (`readExtent`): the
variables of the section's equations (Real ones, records), with `discretes` the discrete ones too.
"""
assignedAfter(section::SectionInOrder, k::Int, discretes::Bool)::Vector{IR.ComponentRef} =
  IR.ComponentRef[readExtent(op.lhs.cref) for op in @view(section.ops[(k + 1):end])
                  if op isa IR.ASSIGNMENT && (discretes || !isDiscreteType(op.lhs.ty))]

"Whether the reference `c` may reach a part of one of `extents`."
reaches(c::IR.ComponentRef, extents::Vector{IR.ComponentRef})::Bool =
  (x = readExtent(c); any(e::IR.ComponentRef -> IR.crefsOverlap(e, x), extents))

"Whether `e`, read by the `k`-th statement of `section`, reads (outside `pre()`) a Real variable or a record a later one assigns."
function readsRealAfter(section::SectionInOrder, k::Int, @nospecialize(e::IR.Expression))::Bool
  local reads::Vector{IR.ComponentRef} = filter!(c::IR.ComponentRef -> get(section.last, c.parts[1].name, 0) > k, crefsReadOutsidePre(e))
  isempty(reads) && return false
  map!(readExtent, reads, reads)
  #= `assignedAfter` and `reaches`, up to the first that overlaps =#
  for op::IR.Statement in @view(section.ops[(k + 1):end])
    op isa IR.ASSIGNMENT || continue
    local target::IR.CREF = op.lhs
    isDiscreteType(target.ty) && continue
    local extent::IR.ComponentRef = readExtent(target.cref)
    for c::IR.ComponentRef in reads
      IR.crefsOverlap(extent, c) && return true
    end
  end
  return false
end

"""
`e` with each variable that may be one of `later` read as its value so far in the run of `section` (`algorithmValue`);
in `pre()` and the like the variable itself.
"""
valuesInOrder(@nospecialize(e::IR.Expression), section::SectionInOrder, later::Vector{IR.ComponentRef})::IR.Expression =
  IR.mapExpTopDown(e) do x::IR.Expression
    isBuiltinCallOf(x, VARIABLE_OPERATORS) && return (x, false)
    (x isa IR.CREF && reaches(x.cref, later)) || return (x, true)
    local value::IR.Expression = algorithmValue(x, section.run)
    value === x && unsupported("a read of a variable before an algorithm section assigns it as a part of another", x)
    return (value, false)
  end

"""
    discreteStatements(stmts, initialValue, temps, realStarts) -> Tuple{Vector{Statement}, Vector{Symbol}}

The discrete-time assignments of an algorithm section (`bodyStatements`) and the variables they assign. One that reads a
Real variable the section assigns after it reads its value there: `s := f(t); if s > 1 then s := s/2; n := n + 1; end if`
compared the halved `s`, the variable's only equation, and `n` stayed 0. Where the run does not take the section, they
are as before, reported.
"""
function discreteStatements(stmts::Vector{IR.Statement}, initialValue::Bool, temps::Temporaries,
                            realStarts::Dict{Symbol, IR.Expression})::Tuple{Vector{IR.Statement}, Vector{Symbol}}
  local (ops::Vector{IR.Statement}, assigned::Vector{Symbol}) =
    bodyStatements(stmts, BodyLowering(initialValue, false, "an algorithm section", temps))
  (isempty(ops) || !any(hasRealTarget, stmts)) && return (ops, assigned)
  try
    local section::Union{Nothing, SectionInOrder} = sectionInOrder(stmts, initialValue, temps, realStarts)
    section === nothing && unsupported("a discrete assignment beside a Real one that the section's run does not take", first(ops))
    #= the discrete assignments are those of the run, in the same order; the temporaries under names of their own =#
    local at::Vector{Int} = Int[k for (k, op) in enumerate(section.ops) if op isa IR.ASSIGNMENT && isDiscreteType(op.lhs.ty)]
    local discrete::Vector{Int} = Int[k for (k, op) in enumerate(ops) if op isa IR.ASSIGNMENT]
    length(at) == length(discrete) || unsupported("a discrete assignment the section's run has in another order", first(ops))
    local reads::Vector{Bool} = Bool[readsRealAfter(section, k, ops[i].rhs) for (k, i) in zip(at, discrete)]
    any(reads) || return (ops, assigned)
    local out::Vector{IR.Statement} = copy(ops)
    local next::Int = 1
    for (k::Int, op::IR.Statement) in enumerate(section.ops)
      op isa IR.ASSIGNMENT || continue
      if next <= length(at) && at[next] == k
        local s::IR.ASSIGNMENT = ops[discrete[next]]
        reads[next] &&
          (out[discrete[next]] = IR.ASSIGNMENT(s.lhs, valuesInOrder(s.rhs, section, assignedAfter(section, k, false)), s.source))
        next += 1
      end
      runStatement!(section, k, temps)
    end
    return (out, assigned)
  catch err
    _fallback(err, :algorithmDiscreteReads; only = UnsupportedLowering, impact = :result)
    return (ops, assigned)
  end
end

"""
    whensInOrder(stmts, last, temps, realStarts) -> Vector{Statement}

The section `stmts`, a variable that a when statement reads and the section assigns after it outside a when (`last`) read
as its value there (`discreteStatements`): a discrete one too, which holds its last value. Not one the when statement
itself assigns.
"""
function whensInOrder(stmts::Vector{IR.Statement}, last::LastAssignments, temps::Temporaries,
                      realStarts::Dict{Symbol, IR.Expression})::Vector{IR.Statement}
  local whens::Vector{Int} =
    Int[k for (k, s) in enumerate(stmts)
        if s isa IR.WHEN_STATEMENT && readsAssignedLater(s, k, last, assignedBases(IR.Statement[s]))]
  isempty(whens) && return stmts
  local out::Vector{IR.Statement} = copy(stmts)
  local section::Union{Nothing, SectionInOrder} = sectionInOrder(stmts, false, temps, realStarts)
  local done::Int = 0
  for k::Int in whens
    try
      section === nothing && unsupported("a when statement that reads what a statement not lowered assigns after it", stmts[k])
      #= the straight-line statements before it =#
      while done < section.ends[k]
        runStatement!(section, done + 1, temps)
        done += 1
      end
      local except::Set{Symbol} = assignedBases(IR.Statement[stmts[k]])
      local later::Vector{IR.ComponentRef} = filter!(c::IR.ComponentRef -> !(elementBase(c) in except), assignedAfter(section, done, true))
      out[k] = mapRoots((e::IR.Expression) -> valuesInOrder(e, section, later), stmts[k])
    catch err
      #= a value past the limit: the section is refused, as where a Real assignment reads it =#
      (section !== nothing && !isempty(section.run.oversized)) && rethrow()
      _fallback(err, :algorithmDiscreteReads; only = UnsupportedLowering, impact = :result)
    end
  end
  return out
end

"""
    realAssignmentEquations(stmts, source, realStarts, whenLifted)

The Real variables an algorithm section assigns outside its when statements, as equations
(MLS 11.1.2: the section runs as a whole, in order): the statements run symbolically
(`AlgorithmRun`), each Real variable `v = <its value at the end>`, a record variable the record
equation (`recordValueEquations`); an assert checked on the values at its point. The discrete targets stay the when
lifter's. A section reading `initial()` is reported, not lowered.
"""
function realAssignmentEquations(stmts::Vector{IR.Statement}, source::IR.Source,
                                 realStarts::Dict{Symbol, IR.Expression}, whenLifted::Set{Symbol},
                                 temps::Temporaries)::Vector{IR.Equation}
  local body = IR.Statement[s for s in stmts if !(s isa IR.WHEN_STATEMENT)]
  local assignsReal::Bool = any(hasRealTarget, body)
  #= a section without Real targets runs for its asserts and terminate() (their values where they stand); one reading
     initial() is `assertsOfAlgorithms`' =#
  (!assignsReal && !runsSymbolically(body)) && return IR.Equation[]
  if any(statementMentionsInitial, body)
    try
      unsupported("an algorithm section reading initial() with Real targets outside a when (not lowered)",
                  join(realTargets(body), ", "))
    catch err
      _fallback(err, :algorithmRealAssign; only = UnsupportedLowering, impact = :result)
    end
    return IR.Equation[]
  end
  local (ops::Vector{IR.Statement}, assigned::Vector{Symbol}) = if !assignsReal
    try
      bodyStatements(body, BodyLowering(false, true, "an algorithm section with asserts or terminate()", temps))
    catch err
      #= a body the run does not take (a for loop over a non-constant range): its asserts as they stand =#
      _fallback(err, :algorithmEffects; only = UnsupportedLowering, impact = :result)
      local hoisted::Vector{IR.Equation} = IR.Equation[]
      effectsUnder!(hoisted, body, nothing)
      return hoisted
    end
  else
    bodyStatements(body, BodyLowering(false, true, "an algorithm section with Real targets", temps))
  end
  local run::AlgorithmRun = AlgorithmRun(ops, assigned, realStarts)
  local values = Tuple{Symbol, IR.CREF}[]
  local seen::Set{Symbol} = Set{Symbol}()
  local out = IR.Equation[]
  #= an assert or terminate() reads a discrete target the when lowering assigns as the variable where its value there is
     its last (the run's value inlined, `n >= 5` of `n := if x > 0.5 then 5 else 0` was
     `(if x > 0.5 then 5 else 0) >= 5`, whose operand lands on the threshold: the array code's hysteresis never fired it) =#
  local lastAssigned::Dict{Symbol, Int} = Dict{Symbol, Int}(op.lhs.cref.name => i for (i, op) in enumerate(ops)
                                                            if op isa IR.ASSIGNMENT && op.lhs isa IR.CREF)
  for (i, op) in enumerate(ops)
    local settled::Set{Symbol} = op isa IR.ASSIGNMENT ? NO_NAMES : settledNames(ops, i, lastAssigned, whenLifted, temps)
    if op isa IR.ASSIGNMENT
      local name = op.lhs.cref.name
      name in run.readAsVariable &&
        unsupported("an algorithm section assigning $(name) after reading it in der(), edge() or change()", op.lhs)
      local earlier::Union{Nothing, IR.CREF} = get(temps.earlier, i, nothing)
      local value::Union{Nothing, IR.Expression} = runAssignment!(run, op, earlier)
      earlier === nothing || push!(out, IR.SCALAR_EQUATION(earlier, value, earlier.ty, source, DYNAMIC))
      #= a temporary's value is read in place, it is no variable =#
      if !(name in seen)
        push!(seen, name)
        isTemporary(temps, name) || push!(values, (name, op.lhs))
      end
    elseif op isa IR.ASSERT
      push!(out, IR.ASSERT_EQUATION(algorithmValue(op.condition, run; variables = settled),
                                    algorithmValue(op.message, run; variables = settled), op.level, op.source))
    elseif op isa IR.TERMINATE || (op isa IR.IF_STATEMENT && only(only(op.branches).body) isa IR.TERMINATE)
      #= under its condition's value there =#
      local t::IR.TERMINATE = op isa IR.TERMINATE ? op : only(only(op.branches).body)
      local guard::Union{Nothing, IR.Expression} =
        op isa IR.TERMINATE ? nothing : algorithmValue(only(op.branches).condition, run; variables = settled)
      local message::IR.Expression = algorithmValue(t.message, run; variables = settled)
      append!(out, guardedTerminate(terminateMarker(IR.TERMINATE(message, t.source)), guard))
    else
      unsupported("this statement in an algorithm section with Real targets", op)
    end
  end
  for (name, lhs) in values
    if isRealType(lhs.ty)
      name in whenLifted && unsupported("a Real variable an algorithm section assigns both in a when and outside one", lhs)
      push!(out, IR.SCALAR_EQUATION(lhs, run.values[name], lhs.ty, source, DYNAMIC))
    elseif lhs.ty isa IR.T_RECORD
      append!(out, recordValueEquations(lhs, run.values[name], IR.ComponentRef[last(v).cref for v in values], source))
    end
  end
  return out
end

"""
The discrete variables of `whenLifted` whose last assignment of `ops` (`lastAssigned`) is before the `i`-th statement, not
the temporaries of `temps`.
"""
function settledNames(ops::Vector{IR.Statement}, i::Int, lastAssigned::Dict{Symbol, Int}, whenLifted::Set{Symbol},
                      temps::Temporaries)::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  for (name, j) in lastAssigned
    (j < i && name in whenLifted && !isTemporary(temps, name) && isDiscreteType((ops[j]::IR.ASSIGNMENT).lhs.ty)) &&
      push!(out, name)
  end
  return out
end

"""
    runAssignment!(run, op, earlier) -> Union{Nothing, Expression}

The assignment `op` run symbolically: its target's value from here on (a record's fields' too), `earlier` in its place
where the value has a variable (`earlierValues!`). Returns the value; `nothing` for a discrete one past the limit, which
the section's when-equations assign: only a Real value or an assert that reads it is not supported.
"""
function runAssignment!(run::AlgorithmRun, op::IR.ASSIGNMENT, earlier::Union{Nothing, IR.CREF} = nothing)::Union{Nothing, IR.Expression}
  local target::IR.CREF = op.lhs
  local name::Symbol = target.cref.name
  if isDiscreteType(target.ty)
    local small::Bool = !any(c::IR.ComponentRef -> c.name in run.oversized, IR.crefsOf(op.rhs))
    local v::Union{Nothing, IR.Expression} = small ? unlimitedValue(op.rhs, run, NO_NAMES) : nothing
    if v === nothing || expressionLargerThan(v, ALGORITHM_VALUE_NODE_LIMIT)
      push!(run.oversized, name)
      delete!(run.values, name)
      return nothing
    end
    delete!(run.oversized, name)
    return run.values[name] = v
  end
  local value::IR.Expression = algorithmValue(op.rhs, run)
  run.values[name] = earlier === nothing ? value : earlier
  target.ty isa IR.T_RECORD || return value
  assignFields!(run, target.cref, value, target.ty)
  if haskey(run.reassigned, name)
    run.reassigned[name] -= 1
    #= after the last one the variable has the value =#
    run.reassigned[name] == 0 && delete!(run.reassigned, name)
  end
  return value
end

"""
    assignFields!(run, cref, value, ty)

After the whole record `cref := value`: each of its fields the section also assigns by itself
its field of `value`, until that assignment (`vp := init(rp, lp)` then `vp.m_dConduct := ...`,
MSL Spice3's semiconductor resistor: a read in between is `init(rp, lp)[4]`).
"""
function assignFields!(run::AlgorithmRun, cref::IR.ComponentRef, value::IR.Expression, ty::IR.T_RECORD)::Nothing
  for (k, field) in enumerate(ty.fields)
    local fieldCref::IR.ComponentRef = IR.withField(cref, field.name, field.ty)
    local fieldName::Symbol = fieldCref.name
    local fieldValue = fieldByIndex(value, k)
    fieldName in run.assigned && (run.values[fieldName] = fieldValue)
    fieldName in run.wholes || continue
    field.ty isa IR.T_RECORD ? assignFields!(run, fieldCref, fieldValue, field.ty) :
      unsupported("an algorithm section assigning elements of an array field of a record it assigns whole", fieldName)
  end
  return nothing
end

"""
    recordValueEquations(lhs, value, own, source) -> Vector{Equation}

The equations of a record variable an algorithm section assigns whole, `lhs = value`: as a
record equation of the flat model (one of a call stays whole); without the fields the section
also assigns by themselves (`own`, the targets' references, whose equations are their own: their values at the end),
field by field.
"""
function recordValueEquations(lhs::IR.CREF, value::IR.Expression, own::Vector{IR.ComponentRef}, source::IR.Source)::Vector{IR.Equation}
  local n::Int = length(lhs.cref.parts)
  if !any(c::IR.ComponentRef -> length(c.parts) > n && IR.ComponentRef(c.parts[1:n]) == lhs.cref, own)
    return value isa IR.CALL ? IR.Equation[IR.RECORD_EQUATION(lhs, value, lhs.ty, length(lhs.ty.fields), source, IR.DEFAULT_ATTRIBUTES)] :
                               recordEquations(lhs, value, source)
  end
  local out = IR.Equation[]
  for (k, field) in enumerate(lhs.ty.fields)
    local l = fieldExpression(lhs, field.name, field.ty)::IR.CREF
    any(c::IR.ComponentRef -> c == l.cref, own) && continue
    local r = fieldByIndex(value, k)
    if field.ty isa IR.T_RECORD
      append!(out, recordValueEquations(l, r, own, source))
    elseif field.ty isa IR.T_ARRAY
      push!(out, IR.ARRAY_EQUATION(l, r, field.ty, source, IR.DEFAULT_ATTRIBUTES))
    else
      push!(out, IR.SCALAR_EQUATION(l, r, field.ty, source, IR.DEFAULT_ATTRIBUTES))
    end
  end
  return out
end

"Whether a statement mentions `initial()` in one of its expressions."
statementMentionsInitial(s::IR.Statement)::Bool = IR.anyExp(isInitialCall, s)

"Whether the statement `s` (its nested statements too) has a Real or record target outside when statements (`realTargets`)."
function hasRealTarget(s::IR.Statement)::Bool
  if s isa IR.ASSIGNMENT
    local lhs::IR.Expression = s.lhs
    return lhs isa IR.TUPLE ? any(isRealTarget, lhs.elements) : isRealTarget(lhs)
  elseif s isa IR.IF_STATEMENT
    return any(b -> any(hasRealTarget, b.body), s.branches) || any(hasRealTarget, s.elseBody)
  end
  return s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT} && any(hasRealTarget, s.body)
end

"Whether `t` is a reference to a Real variable (an array too) or to a record."
isRealTarget(::IR.Expression)::Bool = false
isRealTarget(t::IR.CREF)::Bool = isRealType(t.ty) || t.ty isa IR.T_RECORD

"The Real and record targets of the statements, outside when statements, as written."
function realTargets(stmts::Vector{IR.Statement})::Vector{String}
  local out::Vector{String} = String[]
  for s::IR.Statement in stmts
    realTargets!(out, s)
  end
  return out
end

"`realTargets` of the statement `s` (its nested statements too) onto `out`."
function realTargets!(out::Vector{String}, s::IR.Statement)::Nothing
  if s isa IR.ASSIGNMENT
    for t in (s.lhs isa IR.TUPLE ? s.lhs.elements : IR.Expression[s.lhs])
      local ty = IR.typeOf(t)
      (t isa IR.CREF && (isRealType(ty) || ty isa IR.T_RECORD)) && push!(out, IR.toString(t))
    end
  elseif s isa IR.IF_STATEMENT
    for b in s.branches, x::IR.Statement in b.body
      realTargets!(out, x)
    end
    for x::IR.Statement in s.elseBody
      realTargets!(out, x)
    end
  elseif s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT}
    for x::IR.Statement in s.body
      realTargets!(out, x)
    end
  end
  return nothing
end

"""
The asserts and `terminate()` of regular algorithm sections that do not run symbolically (`runsSymbolically`: those
reading `initial()`), their top-level ones and those of their if-statements under the branches' conditions (as
written): assert equations, checked at run time like those of equation sections, and the when-equations of a
`terminate()` (`guardedTerminate`). The others' are `realAssignmentEquations`', where they stand.
"""
function assertsOfAlgorithms(algorithms::Vector{IR.ALGORITHM})::Vector{IR.Equation}
  local out = IR.Equation[]
  for alg in algorithms
    isempty(alg.statements) && continue
    local body = IR.Statement[s for s in alg.statements if !(s isa IR.WHEN_STATEMENT)]
    runsSymbolically(body) && continue
    effectsUnder!(out, body, nothing)
  end
  return out
end

"""
Whether the body of an algorithm section (outside its when-statements) runs symbolically (`realAssignmentEquations`): it
assigns Real variables or has asserts or `terminate()` (read where they stand), and does not read `initial()`.
"""
runsSymbolically(body::Vector{IR.Statement})::Bool =
  (any(hasRealTarget, body) || hasEffects(body)) && !any(statementMentionsInitial, body)

"Whether `stmts` have an assert or a `terminate()`, in if-, for- and while-statements too (not in when-statements)."
hasEffects(stmts::Vector{IR.Statement})::Bool = any(stmts) do s
  s isa Union{IR.ASSERT, IR.TERMINATE} ||
    (s isa IR.IF_STATEMENT && (any(b -> hasEffects(b.body), s.branches) || hasEffects(s.elseBody))) ||
    (s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT} && hasEffects(s.body))
end

"The asserts and `terminate()` of `stmts` under `guard`, in if-statements under their branches' conditions too."
function effectsUnder!(out::Vector{IR.Equation}, stmts::Vector{IR.Statement}, guard::Union{Nothing, IR.Expression})::Nothing
  for s in stmts
    if s isa IR.ASSERT
      push!(out, IR.ASSERT_EQUATION(guard === nothing ? s.condition : orCondition(notCondition(guard), s.condition),
                                    s.message, s.level, s.source))
    elseif s isa IR.TERMINATE
      append!(out, guardedTerminate(terminateMarker(s), guard))
    elseif s isa IR.IF_STATEMENT
      local none::Union{Nothing, IR.Expression} = nothing
      for b in s.branches
        effectsUnder!(out, b.body, andCondition(guard, andCondition(none, b.condition)))
        none = andCondition(none, notCondition(b.condition))
      end
      effectsUnder!(out, s.elseBody, andCondition(guard, none))
    end
  end
  return nothing
end

"`when initial() then terminate(...)`: a `terminate()` of no condition (`lowerFlatModel`'s), for `guardedTerminate`."
terminateMarker(t::IR.TERMINATE)::IR.WHEN_EQUATION =
  IR.WHEN_EQUATION(IR.WhenBranch[IR.WhenBranch(IR.Expression[], true, false, IR.Statement[t])], IR.REGULAR_WHEN, t.source,
                   IR.DEFAULT_ATTRIBUTES)
