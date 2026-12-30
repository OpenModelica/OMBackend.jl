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

#= Bodies of when-statements the straight-line form (`bodyStatements`) does not take, as calls of functions made of them =#

"The built-in functions a function's body cannot call: of events, of the initialization, of a variable's history."
const NOT_IN_FUNCTIONS = (:initial, :terminal, :sample, :edge, :change, :der, :delay, :previous, :spatialDistribution, :reinit)

"""
    whenBodiesAsFunctions!(model) -> Model

The when-statements' bodies of the algorithm sections that have a loop whose iterations are known at the run only (a for
loop `for j in 2:n`, `n` assigned before it; a while-statement that bounds no counter) or a slice with such bounds
(`x[1:n]`), each as a function of its own: `(t1, ..., tn) := \$WHEN_BODY_k(r1, ..., rm)`, the variables it assigns from
those it reads, `pre()` of one as an argument too, and the values of the assigned ones before it. `bodyStatements`
unrolls loops, and refused these: PNlib's places resolve their conflicts so (a random number per enabled transition), 88
of its 92 examples. A function's body runs as written. A body with what no function does (`NOT_IN_FUNCTIONS`,
`terminate()`, a record, an element of a component array) is left to `bodyStatements`.
"""
function whenBodiesAsFunctions!(model::IR.Model)::IR.Model
  for p in model.continuous
    any(eq -> eq isa IR.ALGORITHM, p.equations) || continue
    p.equations = IR.Equation[eq isa IR.ALGORITHM ? withBodyFunctions(eq, model) : eq for eq in p.equations]
  end
  return model
end

"The section `alg` with the bodies `whenBodiesAsFunctions!` takes as calls, their functions added to `model`."
function withBodyFunctions(alg::IR.ALGORITHM, model::IR.Model)::IR.ALGORITHM
  any(s::IR.Statement -> s isa IR.WHEN_STATEMENT && any(b -> runsLoops(b.body, Dict{Symbol, Int}()), s.branches), alg.statements) ||
    return alg
  local statements::Vector{IR.Statement} = map(alg.statements) do s::IR.Statement
    s isa IR.WHEN_STATEMENT || return s
    local branches::Vector{IR.WhenBranch} = map(s.branches) do b::IR.WhenBranch
      runsLoops(b.body, Dict{Symbol, Int}()) || return b
      local body::Vector{IR.Statement} = bodyAsCall(b.body, model, s.source)
      return isempty(body) ? b : IR.WhenBranch(b.triggers, b.atInitial, b.atTerminal, body)
    end
    return IR.WHEN_STATEMENT(branches, s.source)
  end
  return IR.ALGORITHM(statements, alg.outputs, alg.source, alg.attributes)
end

"""
Whether the statements have a loop over a range that is not of Integer literals (`iterValues`: a value of each iterator
around them), a while-statement whose condition bounds no counter, or a slice with such bounds.
"""
function runsLoops(stmts::Vector{IR.Statement}, iterValues::Dict{Symbol, Int})::Bool
  local lowering::BodyLowering = BodyLowering(false, true, "a when body")
  for (k::Int, s::IR.Statement) in enumerate(stmts)
    if s isa IR.FOR_STATEMENT
      local values::Union{Nothing, Vector{Int}} = rangeValues(prepare(s.iterator.range, iterValues, lowering))
      values === nothing && return true
      isempty(values) && continue
      runsLoops(s.body, merge(iterValues, Dict{Symbol, Int}(s.iterator.name => values[1]))) && return true
    elseif s isa IR.WHILE_STATEMENT
      whileIterations(s, view(stmts, 1:(k - 1)), iterValues, lowering) === nothing && return true
      runsLoops(s.body, iterValues) && return true
    elseif s isa IR.IF_STATEMENT
      any(b -> readsRunSlice(b.condition) || runsLoops(b.body, iterValues), s.branches) && return true
      runsLoops(s.elseBody, iterValues) && return true
    elseif s isa IR.ASSIGNMENT
      (readsRunSlice(s.lhs) || readsRunSlice(s.rhs)) && return true
    end
  end
  return false
end

"Whether `e` has a slice of an array over a range that is not of Integer literals (`x[1:n]`)."
readsRunSlice(@nospecialize(e::IR.Expression))::Bool = IR.anyExp(hasRunSlice, e)

"Whether `x` itself is a reference or a subscripted expression with such a slice (`readsRunSlice`)."
hasRunSlice(@nospecialize(x::IR.Expression))::Bool =
  x isa IR.CREF ? any(isRunSlice, IR.subscripts(x.cref)) : x isa IR.SUBSCRIPTED && any(isRunSlice, x.subscripts)

"Whether the subscript is a slice over a range that is not of Integer literals."
isRunSlice(s::IR.Subscript)::Bool = s isa IR.SLICE && s.exp isa IR.RANGE && rangeValues(s.exp) === nothing

"""
    BodyVariables(variables, iterators)

The variables of a when body on their way to a function's: `inputs`, each argument with the name its reads take in the
function, by the argument's text (`v[i]`'s argument is `v`; `pre(v)`'s `pre(v)`); `names` the function's names of the
assigned variables; `iterators` the loops', which keep theirs. `known`: false after a reference to no variable.
"""
mutable struct BodyVariables
  const variables::IR.VariableSet
  const iterators::Set{Symbol}
  const inputs::Vector{Pair{IR.Expression, Symbol}}
  const byText::Dict{String, Symbol}
  const names::Dict{Symbol, Symbol}
  known::Bool
end

"""
    bodyAsCall(body, model, source) -> Vector{Statement}

The when body `body` as the assignment of the variables it assigns from a call of a function made of it, added to
`model`; empty where no function does what the body does.
"""
function bodyAsCall(body::Vector{IR.Statement}, model::IR.Model, source::IR.Source)::Vector{IR.Statement}
  local none::Vector{IR.Statement} = IR.Statement[]
  local iterators::Set{Symbol} = Set{Symbol}()
  all(isFunctionStatement, body) || return none
  local assigned::Vector{IR.ComponentRef} = IR.ComponentRef[]
  foreach(s::IR.Statement -> foreachTarget((c::IR.ComponentRef) -> push!(assigned, c), s), body)
  local targets::Vector{IR.Variable} = IR.Variable[]
  for c::IR.ComponentRef in assigned
    local v::Union{Nothing, IR.Variable} = get(model.variables, elementBase(c), nothing)
    #= an element of a component array (`c[i].x`) has its subscript in a part before the last =#
    (v === nothing || v.ty isa IR.T_RECORD || any(IR.isSubscripted, @view c.parts[1:(end - 1)])) && return none
    v in targets || push!(targets, v)
  end
  isempty(targets) && return none
  local at::BodyVariables = BodyVariables(model.variables, iterators, Pair{IR.Expression, Symbol}[], Dict{String, Symbol}(),
                                          Dict{Symbol, Symbol}(v.name => Symbol("o", k) for (k, v) in enumerate(targets)), true)
  #= each assigned variable from its value before the body =#
  local statements::Vector{IR.Statement} = IR.Statement[]
  for v in targets
    push!(statements, IR.ASSIGNMENT(IR.CREF(IR.ComponentRef(at.names[v.name], v.ty), v.ty),
                                    bodyInput!(at, IR.CREF(v.cref, v.ty)), source))
  end
  append!(statements, mapRoots(e::IR.Expression -> inFunction(e, at), withOwnIterators(body, iterators)))
  at.known || return none
  local variable(name::Symbol, ty::IR.ModelicaType) = IR.FunctionVariable(name, ty, nothing, Pair{Symbol, IR.Expression}[])
  local name::Symbol =
    Symbol("\$WHEN_BODY_", 1 + count(f::IR.ModelicaFunction -> startswith(String(f.name), "\$WHEN_BODY_"), model.functions))
  push!(model.functions,
        IR.ModelicaFunction(name, IR.FunctionVariable[variable(i, IR.typeOf(e)) for (e, i) in at.inputs],
                            IR.FunctionVariable[variable(at.names[v.name], v.ty) for v in targets], IR.FunctionVariable[],
                            statements, nothing, IR.FunctionDerivative[], false, false, source))
  local arguments::Vector{IR.Expression} = IR.Expression[first(p) for p in at.inputs]
  local results::Vector{IR.Expression} = IR.Expression[IR.CREF(v.cref, v.ty) for v in targets]
  length(results) == 1 &&
    return IR.Statement[IR.ASSIGNMENT(results[1], IR.CALL(name, arguments, targets[1].ty, IR.FUNCTION_CALL), source)]
  local ty::IR.T_TUPLE = IR.T_TUPLE(IR.ModelicaType[v.ty for v in targets])
  return IR.Statement[IR.ASSIGNMENT(IR.TUPLE(results, ty), IR.CALL(name, arguments, ty, IR.FUNCTION_CALL), source)]
end

"Whether a function's body can have the statement `s`."
isFunctionStatement(s::IR.Statement)::Bool = s isa Union{IR.ASSIGNMENT, IR.ASSERT, IR.BREAK}
isFunctionStatement(s::Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT})::Bool = all(isFunctionStatement, s.body)
isFunctionStatement(s::IR.IF_STATEMENT)::Bool =
  all(b -> all(isFunctionStatement, b.body), s.branches) && all(isFunctionStatement, s.elseBody)

"""
    withOwnIterators(stmts, names) -> Vector{Statement}

The statements with each loop's, reduction's and array constructor's iterator under a name of its own, `\$iterator_k`, into
`names`: an iterator can have the name of a variable the body reads elsewhere (`y := i; for i in 1:n loop ...`).
"""
withOwnIterators(stmts::Vector{IR.Statement}, names::Set{Symbol})::Vector{IR.Statement} =
  IR.Statement[withOwnIterators(s, names) for s in stmts]

withOwnIterators(s::IR.Statement, names::Set{Symbol})::IR.Statement = mapRoots(e::IR.Expression -> withOwnIterators(e, names), s)

withOwnIterators(s::IR.IF_STATEMENT, names::Set{Symbol})::IR.Statement =
  IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(withOwnIterators(b.condition, names), withOwnIterators(b.body, names)) for b in s.branches],
                  withOwnIterators(s.elseBody, names), s.source)

withOwnIterators(s::IR.WHILE_STATEMENT, names::Set{Symbol})::IR.Statement =
  IR.WHILE_STATEMENT(withOwnIterators(s.condition, names), withOwnIterators(s.body, names), s.source)

function withOwnIterators(s::IR.FOR_STATEMENT, names::Set{Symbol})::IR.Statement
  #= the inner ones first: what is left of the name in the body is this loop's =#
  local body::Vector{IR.Statement} = withOwnIterators(s.body, names)
  local own::Symbol = ownIterator!(names)
  return IR.FOR_STATEMENT(IR.Iterator(own, withOwnIterators(s.iterator.range, names)),
                          mapRoots(e::IR.Expression -> renamedIterator(e, s.iterator.name, own), body), s.source)
end

withOwnIterators(e::IR.Expression, names::Set{Symbol})::IR.Expression = IR.mapExp(e) do x::IR.Expression
  x isa Union{IR.REDUCTION, IR.ARRAY_CONSTRUCTOR} || return x
  local body::IR.Expression = x.body
  local iterators::Vector{IR.Iterator} = Vector{IR.Iterator}(undef, length(x.iterators))
  for (k::Int, i::IR.Iterator) in enumerate(x.iterators)
    local own::Symbol = ownIterator!(names)
    body = renamedIterator(body, i.name, own)
    iterators[k] = IR.Iterator(own, i.range)
  end
  return x isa IR.REDUCTION ? IR.REDUCTION(x.reducer, body, iterators, x.ty) : IR.ARRAY_CONSTRUCTOR(body, iterators, x.ty)
end

"A new name for an iterator, into `names`."
function ownIterator!(names::Set{Symbol})::Symbol
  local own::Symbol = Symbol("\$iterator_", length(names) + 1)
  push!(names, own)
  return own
end

"`e` with the iterator `name` as `own`."
renamedIterator(e::IR.Expression, name::Symbol, own::Symbol)::IR.Expression = IR.mapExp(e) do x::IR.Expression
  (x isa IR.CREF && length(x.cref.parts) == 1 && x.cref.name === name) || return x
  return IR.CREF(IR.ComponentRef(own, x.ty), x.ty)
end

"The function's input for the value `argument`, made at its first read."
function bodyInput!(at::BodyVariables, argument::IR.Expression)::IR.CREF
  local ty::IR.ModelicaType = IR.typeOf(argument)
  local name::Symbol = get!(at.byText, IR.toString(argument)) do
    push!(at.inputs, argument => Symbol("i", length(at.inputs) + 1))
    last(at.inputs[end])
  end
  return IR.CREF(IR.ComponentRef(name, ty), ty)
end

"The expression `e` of a when body in its function: the variables by the function's names (`BodyVariables`)."
function inFunction(e::IR.Expression, at::BodyVariables)::IR.Expression
  return IR.mapExpTopDown(e) do x::IR.Expression
    if x isa IR.CALL && x.attributes.builtin
      x.name in NOT_IN_FUNCTIONS && (at.known = false)
      x.name === :noEvent && return (inFunction(x.arguments[1], at), false)
      if x.name === :pre
        local held::IR.Expression = x.arguments[1]
        held isa IR.CREF || (at.known = false; return (x, false))
        return (bodyReference(held, at, true), false)
      end
    elseif x isa IR.CALL && x.attributes.impure
      #= it runs in each pass of an event: a new value every time =#
      at.known = false
    elseif x isa IR.CREF
      return (bodyReference(x, at, false), false)
    end
    return (x, true)
  end
end

"The reference `x` of a when body, or `pre(x)`, in its function."
function bodyReference(x::IR.CREF, at::BodyVariables, before::Bool)::IR.Expression
  (length(x.cref.parts) == 1 && x.cref.name in at.iterators) && return x
  isTime(x) && return bodyInput!(at, x)
  local v::Union{Nothing, IR.Variable} = get(at.variables, elementBase(x.cref), nothing)
  if v === nothing || v.ty isa IR.T_RECORD || any(IR.isSubscripted, @view x.cref.parts[1:(end - 1)])
    at.known = false
    return x
  end
  local whole::IR.CREF = IR.CREF(v.cref, v.ty)
  local own::Union{Nothing, Symbol} = get(at.names, v.name, nothing)
  local base::IR.CREF = before ? bodyInput!(at, IR.CALL(:pre, IR.Expression[whole], v.ty, IR.BUILTIN_CALL)) :
    own === nothing ? bodyInput!(at, whole) : IR.CREF(IR.ComponentRef(own, v.ty), v.ty)
  local subscripts::Vector{IR.Subscript} = IR.subscripts(x.cref)
  isempty(subscripts) && return base
  local mapped::Vector{IR.Subscript} = IR.Subscript[s isa IR.INDEX ? IR.INDEX(inFunction(s.exp, at)) :
                                                    s isa IR.SLICE ? IR.SLICE(inFunction(s.exp, at)) : s for s in subscripts]
  return IR.CREF(IR.withLastSubscripts(base.cref, mapped), x.ty)
end

#= Variables an algorithm section assigns both in a when-statement and outside: values of one pass of the event iteration =#

"""
    whenPulsesAsEquations!(model) -> Model

The algorithm sections that assign a discrete variable in a when-statement and outside one, `v := false; when c then v :=
e; end when; w := v`, as equations and when-statements of their own. The section runs as a whole at each pass of an event's
iteration (MLS 11.1.2), so `v` has the when's value in the pass in which `c` rises, and the other one in the next:
`when c then \$ALG_PULSE_1 := e; end when`, `v = if edge(c) then \$ALG_PULSE_1 else false`, `w = v`'s value. Lifted apart, the
statement outside ran when an input of its own changed only, and `v` stayed (PNlib's enabled transitions, whose places then
counted one token and no more). A trigger that reads what the section assigns has its value where the when stands. A
section the run does not take is left as it is, reported (`_fallback`: its `v` keeps the when's value).
"""
function whenPulsesAsEquations!(model::IR.Model)::IR.Model
  for p in model.continuous
    any(eq -> eq isa IR.ALGORITHM, p.equations) || continue
    local equations::Vector{IR.Equation} = IR.Equation[]
    sizehint!(equations, length(p.equations))
    for eq::IR.Equation in p.equations
      eq isa IR.ALGORITHM ? append!(equations, pulsesAsEquations(eq, model.variables)) : push!(equations, eq)
    end
    p.equations = equations
  end
  return model
end

"The names of the variables (their arrays') the statements `stmts` assign."
function assignedBases(stmts::Vector{IR.Statement})::Set{Symbol}
  local names::Set{Symbol} = Set{Symbol}()
  foreach(s::IR.Statement -> foreachTarget((c::IR.ComponentRef) -> push!(names, elementBase(c)), s), stmts)
  return names
end

"""
The section `alg` as equations and when-statements of their own (`whenPulsesAsEquations!`) where it has a pulse; else the
section.
"""
function pulsesAsEquations(alg::IR.ALGORITHM, variables::IR.VariableSet)::Vector{IR.Equation}
  local unchanged::Vector{IR.Equation} = IR.Equation[alg]
  local whens::Vector{IR.Statement} = IR.Statement[s for s in alg.statements if s isa IR.WHEN_STATEMENT]
  local others::Vector{IR.Statement} = IR.Statement[s for s in alg.statements if !(s isa IR.WHEN_STATEMENT)]
  (isempty(whens) || isempty(others)) && return unchanged
  local outside::Set{Symbol} = assignedBases(others)
  local pulses::Set{Symbol} = intersect(assignedBases(whens), outside)
  isempty(pulses) && return unchanged
  local before::Int = length(variables)
  try
    for n in pulses
      (haskey(variables, n) && isDiscreteType(variables[n].ty)) ||
        unsupported("a variable that is not discrete assigned in a when-statement and outside it", n)
    end
    any(w -> any(b -> b.atTerminal, w.branches), whens) &&
      unsupported("a when-statement with terminal() in a section that assigns its variables outside it too", IR.toString(alg))
    return pulseEquations(alg, variables, pulses, outside)
  catch err
    _fallback(err, :algorithmPulses; only = UnsupportedLowering, impact = :result)
    #= the variables made for it =#
    foreach(v::IR.Variable -> delete!(variables.index, v.name), @view variables.variables[(before + 1):end])
    resize!(variables.variables, before)
    return unchanged
  end
end

function pulseEquations(alg::IR.ALGORITHM, variables::IR.VariableSet, pulses::Set{Symbol}, outside::Set{Symbol})::Vector{IR.Equation}
  local out::Vector{IR.Equation} = IR.Equation[]
  #= per when-statement, the variables its pulses are held in: the next when's start from what this one gave =#
  local held::Dict{Int, Dict{Symbol, IR.Variable}} = Dict{Int, Dict{Symbol, IR.Variable}}()
  #= the variables of the triggers that are expressions, and per when-statement theirs in its branches =#
  local triggers::Dict{Int, Vector{Vector{IR.Expression}}} = Dict{Int, Vector{Vector{IR.Expression}}}()
  #= the section without its when-statements: after each, the pulses it gave =#
  local plain::Vector{IR.Statement} = map(enumerate(alg.statements)) do (k, s)
    s isa IR.WHEN_STATEMENT || return s
    local given::Vector{Symbol} = sort!(collect(intersect(assignedBases(IR.Statement[s]), pulses)))
    held[k] = Dict{Symbol, IR.Variable}(n => sectionVariable!(variables, "\$ALG_PULSE_", variables[n].ty, variables[n].attributes) for n in given)
    triggers[k] = Vector{IR.Expression}[IR.Expression[triggerVariable!(t, outside, variables) for t in b.triggers] for b in s.branches]
    local branches::Vector{IR.StatementBranch} = map(enumerate(s.branches)) do (j, b)
      local rises::Vector{IR.Expression} = IR.Expression[edgeCall(t) for t in triggers[k][j]]
      b.atInitial && push!(rises, initialCall())
      local here::Set{Symbol} = assignedBases(b.body)
      return IR.StatementBranch(foldl(orCondition, rises),
                                IR.Statement[IR.ASSIGNMENT(IR.CREF(variables[n].cref, variables[n].ty),
                                                           IR.CREF(held[k][n].cref, held[k][n].ty), s.source) for n in given if n in here])
    end
    return IR.IF_STATEMENT(branches, IR.Statement[], s.source)
  end
  local ends::Vector{Int} = Int[]
  local (ops::Vector{IR.Statement}, assigned::Vector{Symbol}) =
    bodyStatements(plain, BodyLowering(false, true, "an algorithm section with when-statements", Temporaries(variables, true)); ends)
  local run::AlgorithmRun = AlgorithmRun(ops, assigned, realStartValues(variables))
  local targets::Vector{IR.CREF} = IR.CREF[]
  local targetNames::Set{Symbol} = Set{Symbol}()
  local done::Int = 0
  for (k::Int, s::IR.Statement) in enumerate(alg.statements)
    #= a when's body reads the section's variables where it stands; its own, the pulses, start from their values there =#
    if s isa IR.WHEN_STATEMENT
      for (b, own) in zip(s.branches, triggers[k]), (t, c) in zip(b.triggers, own)
        t === c || push!(out, IR.SCALAR_EQUATION(c, algorithmValue(t, run), IR.T_BOOLEAN(), s.source, IR.DEFAULT_ATTRIBUTES))
      end
      push!(out, IR.ALGORITHM(IR.Statement[whenOfPulses(s, triggers[k], held[k], outside, variables, run)], IR.ComponentRef[],
                              alg.source, alg.attributes))
    end
    for op::IR.Statement in @view ops[(done + 1):ends[k]]
      if op isa IR.ASSERT
        push!(out, IR.ASSERT_EQUATION(algorithmValue(op.condition, run), algorithmValue(op.message, run), op.level, op.source))
        continue
      end
      op isa IR.ASSIGNMENT || unsupported("this statement in an algorithm section with when-statements", op)
      runAssignment!(run, op) === nothing && oversized(op.lhs)
      local target::IR.CREF = op.lhs
      target.cref.name in targetNames || (push!(targetNames, target.cref.name); push!(targets, target))
    end
    done = ends[k]
  end
  for t in targets
    startswith(String(t.cref.name), "\$ALG_RUN_") && continue
    t.ty isa IR.T_RECORD && unsupported("a record in an algorithm section with when-statements", t)
    push!(out, IR.SCALAR_EQUATION(t, run.values[t.cref.name], t.ty, alg.source, isRealType(t.ty) ? DYNAMIC : IR.DEFAULT_ATTRIBUTES))
  end
  return out
end

"A new protected discrete variable `stem`k of the type `ty`."
function sectionVariable!(variables::IR.VariableSet, stem::String, ty::IR.ModelicaType, attributes::IR.VariableAttributes)::IR.Variable
  local k::Int = 1
  while haskey(variables, Symbol(stem, k))
    k += 1
  end
  local v::IR.Variable = IR.Variable(IR.ComponentRef(Symbol(stem, k), ty), ty, IR.DISCRETE(), nothing, attributes, IR.NO_DIRECTION,
                                     true, IR.NOT_CONNECTOR, IR.NO_SOURCE, :liftAlgorithms)
  push!(variables, v)
  return v
end

"The Boolean whose rise is the trigger `t`'s: `t` itself, a variable the section does not assign, or a new one for its value."
function triggerVariable!(t::IR.Expression, outside::Set{Symbol}, variables::IR.VariableSet)::IR.Expression
  (t isa IR.CREF && t.ty isa IR.T_BOOLEAN && !(elementBase(t.cref) in outside)) && return t
  local v::IR.Variable = sectionVariable!(variables, "\$ALG_WHEN_", IR.T_BOOLEAN(), IR.NO_ATTRIBUTES)
  return IR.CREF(v.cref, v.ty)
end

"""
The when-statement `s` on its `triggers`' variables, with its pulses under their `held` names, the section's other variables
read as their values so far (`run`).
"""
function whenOfPulses(s::IR.WHEN_STATEMENT, triggers::Vector{Vector{IR.Expression}}, held::Dict{Symbol, IR.Variable}, outside::Set{Symbol}, variables::IR.VariableSet,
                      run::AlgorithmRun)::IR.WHEN_STATEMENT
  local renamed::Function = (c::IR.ComponentRef) -> IR.withLastSubscripts(held[elementBase(c)].cref, IR.subscripts(c))
  local read::Function = (e::IR.Expression) -> IR.mapExpTopDown(e) do x::IR.Expression
    #= pre(v): the variable's own value before the event =#
    isBuiltinCallOf(x, VARIABLE_OPERATORS) && return (x, false)
    x isa IR.CREF || return (x, true)
    local base::Symbol = elementBase(x.cref)
    haskey(held, base) && return (IR.CREF(renamed(x.cref), x.ty), true)
    return base in outside ? (algorithmValue(x, run), false) : (x, true)
  end
  local branches::Vector{IR.WhenBranch} = map(zip(s.branches, triggers)) do (b, own)
    local seeds::Vector{IR.Statement} = IR.Statement[]
    for n in sort!(collect(intersect(assignedBases(b.body), keys(held)))), (t, _, _) in scalarTargets(IR.CREF(variables[n].cref, variables[n].ty))
      push!(seeds, IR.ASSIGNMENT(IR.CREF(renamed(t.cref), t.ty), algorithmValue(t, run), s.source))
    end
    return IR.WhenBranch(own, b.atInitial, false, IR.Statement[seeds; mapRoots(read, b.body)])
  end
  return IR.WHEN_STATEMENT(branches, s.source)
end
