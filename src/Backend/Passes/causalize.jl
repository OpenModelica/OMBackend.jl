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

#= The passes before the lowering to SimCode (the previous backend's Causalize), in its order:
   the Integer and enumeration variables bound to literals as parameters, the subscripts of
   der() moved into its argument, higher derivatives as first ones of auxiliary variables;
   after the derivative variables (derivatives.jl): the elements of vectors chosen at run
   time, the references of bindings resolved, the if-expressions as if-equations of auxiliary
   variables, the record field arrays as their elements, the record and array equations as
   scalar ones, the reductions over constant ranges unrolled.

   They reach an equation's expressions, those of a when-equation's statements included, and
   not the statements of an algorithm section: its code generation takes them as written. =#

#= The expressions of an equation =#

"""
    mapRoots!(g, eq)

`eq` with each of its root expressions `e` (the sides, the conditions and triggers, the
expressions of a when-equation's statements, a for-equation's range, an assert's arguments)
replaced by `g(e)`, in place, and the equations in it in turn: `g` rewrites a whole expression
and descends itself. The statements of an algorithm section are left as written.
"""
function mapRoots!(g::G, eq::Union{IR.SCALAR_EQUATION, IR.ARRAY_EQUATION, IR.RECORD_EQUATION})::IR.Equation where {G}
  eq.lhs = g(eq.lhs)
  eq.rhs = g(eq.rhs)
  return eq
end
mapRoots!(::G, eq::IR.ALGORITHM) where {G} = eq
function mapRoots!(g::G, eq::IR.IF_EQUATION)::IR.Equation where {G}
  eq.branches = IR.EquationBranch[IR.EquationBranch(g(b.condition), b.equations) for b in eq.branches]
  for b in eq.branches
    for e::IR.Equation in b.equations
      mapRoots!(g, e)
    end
  end
  for e::IR.Equation in eq.elseEquations
    mapRoots!(g, e)
  end
  return eq
end
function mapRoots!(g::G, eq::IR.FOR_EQUATION)::IR.Equation where {G}
  eq.iterator = IR.Iterator(eq.iterator.name, g(eq.iterator.range))
  for e::IR.Equation in eq.body
    mapRoots!(g, e)
  end
  return eq
end
function mapRoots!(g::G, eq::IR.WHEN_EQUATION)::IR.Equation where {G}
  eq.branches = IR.WhenBranch[IR.WhenBranch(IR.Expression[g(t) for t in b.triggers], b.atInitial, b.atTerminal,
                                            mapRoots(g, b.body)) for b in eq.branches]
  return eq
end
function mapRoots!(g::G, eq::IR.ASSERT_EQUATION)::IR.Equation where {G}
  eq.condition = g(eq.condition)
  eq.message = g(eq.message)
  eq.level = g(eq.level)
  return eq
end

"The statements with `g` applied to their root expressions (`mapRoots!`); the targets of `reinit` and of OMJL's structural changes kept."
mapRoots(g::G, body::Vector{IR.Statement}) where {G} = IR.Statement[mapRoots(g, s) for s in body]
mapRoots(g::G, s::IR.ASSIGNMENT) where {G} = IR.ASSIGNMENT(g(s.lhs), g(s.rhs), s.source)
mapRoots(g::G, s::IR.IF_STATEMENT) where {G} =
  IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(g(b.condition), mapRoots(g, b.body)) for b in s.branches],
                  mapRoots(g, s.elseBody), s.source)
mapRoots(g::G, s::IR.FOR_STATEMENT) where {G} =
  IR.FOR_STATEMENT(IR.Iterator(s.iterator.name, g(s.iterator.range)), mapRoots(g, s.body), s.source)
mapRoots(g::G, s::IR.WHILE_STATEMENT) where {G} = IR.WHILE_STATEMENT(g(s.condition), mapRoots(g, s.body), s.source)
mapRoots(g::G, s::IR.WHEN_STATEMENT) where {G} =
  IR.WHEN_STATEMENT(IR.WhenBranch[IR.WhenBranch(IR.Expression[g(t) for t in b.triggers], b.atInitial, b.atTerminal,
                                                mapRoots(g, b.body)) for b in s.branches], s.source)
mapRoots(g::G, s::IR.ASSERT) where {G} = IR.ASSERT(g(s.condition), g(s.message), g(s.level), s.source)
mapRoots(g::G, s::IR.TERMINATE) where {G} = IR.TERMINATE(g(s.message), s.source)
mapRoots(g::G, s::IR.REINIT) where {G} = IR.REINIT(s.state, g(s.value), s.source)
mapRoots(g::G, s::IR.NORETCALL) where {G} = IR.NORETCALL(g(s.call), s.source)
mapRoots(g::G, s::IR.RECOMPILATION) where {G} = IR.RECOMPILATION(s.component, g(s.newValue))
mapRoots(::G, s::Union{IR.RETURN, IR.BREAK, IR.AGENTIC_RECOMPILATION, IR.TRANSITION}) where {G} = s

"The continuous-time partitions and the structural modes' systems, each with its variables."
partitionsWithVariables(model::IR.Model) =
  Iterators.flatten((((model.variables, p) for p in model.continuous), ((m.variables, m.system) for m in model.modes)))

#= Integer and enumeration variables bound to literals =#

"""
    resolveIntegerVariables!(model)

The Integer and enumeration variables (and elements of arrays of them) a literal binds, as
parameters of its value: a variable `i` defined by `i = literal` (or `literal = i`), or by an
alias `i = j` of one so defined, has no continuous derivative and its equation goes (as a
variable with the equation, MSL Digital's `auxiliary` tables unbalanced the system). A variable
a when-equation or an algorithm assigns is discrete state and stays, as one another equation
defines (`y = pre(auxiliary_n)`). An assignment to an element of an array keeps all of its
elements (`elementBase`).
"""
function resolveIntegerVariables!(model::IR.Model)::IR.Model
  for (variables, p) in partitionsWithVariables(model)
    resolveIntegerVariables!(variables, p)
  end
  return model
end

function resolveIntegerVariables!(variables::IR.VariableSet, partition::IR.Partition)::Nothing
  local isCandidate = v -> v.kind isa IR.ALGEBRAIC && IR.elementType(v.ty) isa Union{IR.T_INTEGER, IR.T_ENUMERATION}
  local names = Set{Symbol}(v.name for v in variables if isCandidate(v))
  isempty(names) && return nothing
  local namesAndBases = union(names, Set{Symbol}(elementBase(v.cref) for v in variables if isCandidate(v)))
  local assigned = Set{Symbol}()
  for eq in partition.equations
    if eq isa IR.WHEN_EQUATION
      for b in eq.branches
        addAssignedNames!(assigned, b.body, namesAndBases; nested = false)
      end
    elseif eq isa IR.ALGORITHM
      addAssignedNames!(assigned, eq.statements, namesAndBases; nested = true)
    end
  end
  local isLiteral = e -> e isa Union{IR.INTEGER, IR.ENUM_LITERAL}
  local nameOf = e -> e isa IR.CREF ? e.cref.name : nothing
  local isFree = n -> n !== nothing && n in names && !(n in assigned)
  local keep = trues(length(partition.equations))
  local values = Dict{Symbol, IR.Expression}()
  local defined = Set{Symbol}()
  for (i, eq) in enumerate(partition.equations)
    eq isa IR.SCALAR_EQUATION || continue
    local (l, r) = (nameOf(eq.lhs), nameOf(eq.rhs))
    if isFree(l) && isLiteral(eq.rhs)
      keep[i] = false; push!(defined, l); values[l] = eq.rhs
    elseif isFree(r) && isLiteral(eq.lhs)
      keep[i] = false; push!(defined, r); values[r] = eq.lhs
    end
  end
  #= Aliases `a = b` of variables so defined, until none is left (chains of them) =#
  local progress = true
  while progress
    progress = false
    for (i, eq) in enumerate(partition.equations)
      (keep[i] && eq isa IR.SCALAR_EQUATION) || continue
      local (l, r) = (nameOf(eq.lhs), nameOf(eq.rhs))
      (isFree(l) && isFree(r)) || continue
      for (target, source) in ((l, r), (r, l))
        if source in defined && !(target in defined)
          keep[i] = false
          push!(defined, target)
          haskey(values, source) && (values[target] = values[source])
          progress = true
          break
        end
      end
    end
  end
  for v in variables
    isCandidate(v) || continue
    local base = elementBase(v.cref)
    (v.name in assigned || base in assigned) && continue
    (v.name in defined || base in defined) || continue
    v.kind = IR.PARAMETER()
    #= its value is known: a `fixed = false` of the variable (Media's `medium.phase(start = 1, fixed = false)`) would
       make the parameter an unknown of the initialization =#
    local a::IR.VariableAttributes = v.attributes
    a.fixed === nothing ||
      (v.attributes = IR.VariableAttributes(a.start, nothing, a.nominal, a.min, a.max, a.unit, a.displayUnit, a.quantity, a.stateSelect))
    v.ty isa Union{IR.T_INTEGER, IR.T_ENUMERATION} && (v.binding = get(values, v.name, IR.INTEGER(0)))
  end
  partition.equations = partition.equations[keep]
  return nothing
end

"""
    elementBase(cref)

The name of the array the previous backend took an element to be of: its name up to the
first subscript, of an element whose last part has subscripts (`x[2]` of `x`, `a.x[2]` of
`a.x`, `a[1].x[2]` of `a`); the reference's own name otherwise.
"""
elementBase(cref::IR.ComponentRef)::Symbol = isempty(IR.subscripts(cref)) ? cref.name : IR.upToFirstSubscripted(cref).name

"""
    addAssignedNames!(names, body, candidates; nested)

The names in `candidates` that the statements `body` assign, a target's own and its
`elementBase`; in the branches of if-statements, and if `nested` in loops too (a
when-equation's body, an algorithm's).
"""
function addAssignedNames!(names::Set{Symbol}, body::Vector{IR.Statement}, candidates::Set{Symbol}; nested::Bool)::Nothing
  for s in body
    if s isa IR.ASSIGNMENT && s.lhs isa IR.CREF
      s.lhs.cref.name in candidates && push!(names, s.lhs.cref.name)
      local base = elementBase(s.lhs.cref)
      base in candidates && push!(names, base)
    elseif s isa IR.IF_STATEMENT
      for b in s.branches
        addAssignedNames!(names, b.body, candidates; nested)
      end
      addAssignedNames!(names, s.elseBody, candidates; nested)
    elseif nested && s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT}
      addAssignedNames!(names, s.body, candidates; nested)
    end
  end
  return nothing
end

#= Subscripts of der() =#

"""
    moveSubscriptsIntoDer!(model)

`der(x)[i]` as `der(x[i])` (the derivative of an element is the element of the derivative),
and an array value's element at a literal index as that element (`{a, b}[2]` as `b`), in the
equations of the continuous-time partitions and the structural modes.
"""
function moveSubscriptsIntoDer!(model::IR.Model)::IR.Model
  local g = (@nospecialize(e::IR.Expression)) -> IR.mapExp(moveSubscriptIntoDer, e)
  for (_, p) in partitionsWithVariables(model)
    foreach(eq -> mapRoots!(g, eq), p.equations)
  end
  return model
end

function moveSubscriptIntoDer(@nospecialize(e::IR.Expression))::IR.Expression
  e isa IR.SUBSCRIPTED || return e
  if IR.isBuiltinCall(e.exp, :der) && length(e.exp.arguments) == 1
    local element = elementOfArrayValue(IR.SUBSCRIPTED(e.exp.arguments[1], e.subscripts, e.ty))
    return IR.CALL(:der, IR.Expression[element], e.ty, e.exp.attributes)
  end
  return elementOfArrayValue(e)
end

"`{e1, e2, ...}[k]` as `ek` for a literal `k`; another expression itself."
function elementOfArrayValue(e::IR.SUBSCRIPTED)::IR.Expression
  (e.exp isa IR.ARRAY && length(e.subscripts) == 1 && e.subscripts[1] isa IR.INDEX &&
   e.subscripts[1].exp isa IR.INTEGER) || return e
  local k = e.subscripts[1].exp.value
  if !(1 <= k <= length(e.exp.elements))
    @warn "The index $k is outside the array $(IR.toString(e.exp))"
    return e
  end
  return e.exp.elements[k]
end

#= Higher derivatives =#

"""
    lowerHigherOrderDerivatives!(model)

A derivative of a derivative as the first derivative of an auxiliary variable:
`der(der(x))` is `der(der.x)` with the variable `der.x` (`IR.auxiliaryDerivativeCref`, `der_x` in the code) and the
equation `der.x = der(x)` (after the others; once per variable), recursively for higher ones. In the equations of the
continuous-time partitions and the structural modes.
"""
function lowerHigherOrderDerivatives!(model::IR.Model)::IR.Model
  for (variables, p) in partitionsWithVariables(model)
    local auxiliaries = Dict{IR.ComponentRef, IR.ComponentRef}()
    local equations = IR.Equation[]
    local lower = (@nospecialize(x::IR.Expression)) -> lowerNestedDer(x, variables, auxiliaries, equations)
    local g = (@nospecialize(e::IR.Expression)) -> IR.mapExp(lower, e)
    foreach(eq -> mapRoots!(g, eq), p.equations)
    append!(p.equations, equations)
  end
  return model
end

isDerOf(e::IR.Expression)::Bool = IR.isBuiltinCall(e, :der) && length(e.arguments) == 1

"Whether `e` is `der(...der(x)...)` of a reference `x`."
endsInReference(e::IR.Expression)::Bool = e isa IR.CREF || (isDerOf(e) && endsInReference(e.arguments[1]))

function lowerNestedDer(e::IR.Expression, variables::IR.VariableSet, auxiliaries::Dict{IR.ComponentRef, IR.ComponentRef},
                        equations::Vector{IR.Equation})::IR.Expression
  (isDerOf(e) && isDerOf(e.arguments[1]) && endsInReference(e.arguments[1].arguments[1])) || return e
  local aux = derivativeVariable(e.arguments[1], e.attributes, variables, auxiliaries, equations)
  return IR.CALL(:der, IR.Expression[IR.CREF(aux, IR.T_REAL())], e.ty, e.attributes)
end

"""
    derivativeVariable(d, attributes, variables, auxiliaries, equations)

The auxiliary variable equal to the derivative `d = der(a)`: `der.a` (`IR.auxiliaryDerivativeCref`, of `a` lowered
first if itself a derivative), with its equation `der.a = der(a)`; one per variable (`auxiliaries`, by `a`).
"""
function derivativeVariable(d::IR.CALL, attributes::IR.CallAttributes, variables::IR.VariableSet,
                            auxiliaries::Dict{IR.ComponentRef, IR.ComponentRef}, equations::Vector{IR.Equation})::IR.ComponentRef
  local arg::IR.Expression = d.arguments[1]
  local base::IR.ComponentRef = arg isa IR.CREF ? arg.cref : derivativeVariable(arg, attributes, variables, auxiliaries, equations)
  local existing::Union{Nothing, IR.ComponentRef} = get(auxiliaries, base, nothing)
  existing === nothing || return existing
  local aux::IR.ComponentRef = IR.auxiliaryDerivativeCref(base)
  push!(variables, IR.Variable(aux, IR.T_REAL(), IR.ALGEBRAIC(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION,
                               false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :lowerHigherOrderDerivatives))
  push!(equations, IR.SCALAR_EQUATION(IR.CREF(aux, IR.T_REAL()),
                                      IR.CALL(:der, IR.Expression[IR.CREF(base, IR.T_REAL())], IR.T_REAL(), attributes),
                                      IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
  auxiliaries[base] = aux
  return aux
end

#= Run-time indices, binding references =#

"""
    chooseRuntimeIndices!(model)

An element of a vector selected by an index known only at run time (MSL MultiSwitch's
`expr[firstActiveIndex]`) as the choice `if i == 1 then x[1] elseif ... else x[n]`: the
elements are separate variables. An index outside `1:n` (an error in Modelica) selects `x[n]`.
An iterator (of a reduction, an array constructor, a for-equation) as the index stays; the
unrolling replaces it. In the equations of the continuous-time partitions and the structural
modes, and the variables' bindings.
"""
function chooseRuntimeIndices!(model::IR.Model)::IR.Model
  for (variables, p) in partitionsWithVariables(model)
    for eq in p.equations
      IR.anyExp(isRuntimeIndexed, eq) || continue
      local iterators = iteratorNames(eq)
      mapRoots!((@nospecialize(e::IR.Expression)) ->
                IR.mapExp((@nospecialize(x::IR.Expression)) -> runtimeIndexChoice(x, iterators), e), eq)
    end
    for v in variables
      local binding::Union{Nothing, IR.Expression} = v.binding
      (binding === nothing || !IR.anyExp(isRuntimeIndexed, binding)) && continue
      local iterators = iteratorNames(binding)
      v.binding = IR.mapExp((@nospecialize(x::IR.Expression)) -> runtimeIndexChoice(x, iterators), binding)
    end
  end
  return model
end

"The names of the iterators of the reductions, array constructors and for-equations in `x`."
function iteratorNames(@nospecialize(x::Union{IR.Expression, IR.Equation}))::Set{Symbol}
  local names = Set{Symbol}()
  local visit = e -> e isa Union{IR.REDUCTION, IR.ARRAY_CONSTRUCTOR} && foreach(it -> push!(names, it.name), e.iterators)
  if x isa IR.Expression
    IR.foreachExp(visit, x)
  else
    IR.foreachExp(visit, x)
    addForIterators!(names, x)
  end
  return names
end

addForIterators!(names::Set{Symbol}, eq::IR.FOR_EQUATION) =
  (push!(names, eq.iterator.name); foreach(e -> addForIterators!(names, e), eq.body))
addForIterators!(names::Set{Symbol}, eq::IR.IF_EQUATION) =
  (foreach(b -> foreach(e -> addForIterators!(names, e), b.equations), eq.branches);
   foreach(e -> addForIterators!(names, e), eq.elseEquations))
addForIterators!(::Set{Symbol}, ::IR.Equation) = nothing

"""
Whether `e` is a reference whose last part has one index that is itself a reference: a variable (known only at run
time, `runtimeIndexChoice`) or an iterator.
"""
function isRuntimeIndexed(@nospecialize(e::IR.Expression))::Bool
  e isa IR.CREF || return false
  local subscripts::Vector{IR.Subscript} = e.cref.parts[end].subscripts
  length(subscripts) == 1 || return false
  local s::IR.Subscript = subscripts[1]
  return s isa IR.INDEX && s.exp isa IR.CREF
end

"The element `k` of the vector `cref`, of type `ty`: the reference with `k` as its last part's subscript."
elementAtIndex(cref::IR.ComponentRef, k::Int, ty::IR.ModelicaType)::IR.CREF =
  IR.CREF(IR.withLastSubscripts(cref, IR.Subscript[IR.INDEX(IR.INTEGER(k))]), ty)

function runtimeIndexChoice(e::IR.Expression, iterators::Set{Symbol})::IR.Expression
  isRuntimeIndexed(e) || return e
  local cref::IR.ComponentRef = (e::IR.CREF).cref
  local last::IR.CrefPart = cref.parts[end]
  local index::IR.CREF = (last.subscripts[1]::IR.INDEX).exp::IR.CREF
  (length(index.cref.parts) == 1 && index.cref.name in iterators) && return e
  local ty::IR.ModelicaType = last.ty
  (ty isa IR.T_ARRAY && length(ty.dimensions) == 1 && ty.dimensions[1] isa IR.DIM_SIZE) || return e
  local n::Int = (ty.dimensions[1]::IR.DIM_SIZE).size
  n > 0 || return e
  local choice::IR.Expression = elementAtIndex(cref, n, ty.elementType)
  for k in n-1:-1:1
    choice = IR.IF_EXPRESSION(IR.RELATION(index, IR.EQUAL, IR.INTEGER(k), 0), elementAtIndex(cref, k, ty.elementType),
                              choice, ty.elementType)
  end
  return choice
end

"""
    resolveBindingReferences!(model)

A binding that references a variable with a binding is that binding (`p2 = p1` with
`p1 = 3` is `p2 = 3`), through chains of references, unless the referenced variable is tunable
(withTunableParameters: its value may change). The reference is looked up by its name without
its last subscripts (the previous backend's): a reference to an array's element stays. With arrays
kept, a reference to an element of an array whose binding is an array value is that value's element
(MSL MultiBody's `I_31 = I[3, 1]` with `I = resolveDyade1(R, diagonal(...))`: the whole matrix was
the binding of the scalar I_31).
"""
function resolveBindingReferences!(model::IR.Model)::IR.Model
  for (variables, _) in partitionsWithVariables(model)
    resolveBindingReferences!(variables)
  end
  return model
end

function resolveBindingReferences!(variables::IR.VariableSet)::Nothing
  local bindings = Dict{String, IR.Expression}()
  for v in variables
    v.binding === nothing || (bindings[legacyName(v.cref)] = v.binding)
  end
  for _ in 1:100
    local changed = false
    for v in variables
      v.binding isa IR.CREF || continue
      local target::String = legacyName(IR.withoutLastSubscripts(v.binding.cref))
      isTunableParameter(target) && continue
      local b::Union{Nothing, IR.Expression} = get(bindings, target, nothing)
      (b === nothing || b isa IR.CREF) && continue
      local subscripts::Vector{IR.Subscript} = v.binding.cref.parts[end].subscripts
      local value::IR.Expression = (isempty(subscripts) || !(IR.typeOf(b) isa IR.T_ARRAY)) ? b :
        Evaluation.selectElement(b, subscripts, v.binding.ty)
      v.binding = value
      bindings[legacyName(v.cref)] = value
      changed = true
    end
    changed || return nothing
  end
  @warn "resolveBindingReferences!: no fixed point after 100 rounds (circular parameter bindings?)"
  return nothing
end

#= If-expressions =#

"Whether `e` is an if-expression."
isIfExpression(e::IR.Expression)::Bool = e isa IR.IF_EXPRESSION

"""
    liftIfExpressions!(model)

The if-expressions of the equations as if-equations of auxiliary variables (after the
others): `if c then a else b` is the Real `ifEq_tmp<k>` with
`if c then ifEq_tmp<k> = a else ifEq_tmp<k> = b`, whose condition makes events. An elseif
chain (an else-branch that is an if-expression with events) is one if-equation. Equal
if-expressions share one variable (two zero-crossing callbacks of one condition in MTK leave
the other's parameter pinned). Stays inline: an if-expression in `noEvent` or of a condition
whose relations all are (no events, MLS 8.5); of a record value (the variable is a Real); with a call without a
result in a branch (a hoisted call equation, an assert's condition: `isNoResultCall`); in
the branches of a lifted one, one whose condition does not depend on time (a state-dependent
condition crosses in both directions: its branches are evaluated as a continuous product); in a
for-equation (arrays kept), one that reads its iterator (the array code reads it inline; where such a
model is scalarized after its reduction, `liftIfExpressions!(model, selected)` lifts it then); in an array
constructor or a reduction, one that reads its iterator. The
when-equations (their code generation evaluates them in place), the asserts (checked where they are, not in the
right-hand side: a Boolean if-expression of a condition lifted as a Real variable was read as a Boolean) and
algorithms are left. `logical`: a nested Boolean if-expression as logic first (`logicalIfs`).
"""
function liftIfExpressions!(model::IR.Model; logical::Bool = false)::IR.Model
  for (variables, p) in partitionsWithVariables(model)
    local lifter = IfExpressionLifter(variables, logical)
    for eq in p.equations
      (eq isa IR.WHEN_EQUATION && eq.kind !== IR.STRUCTURAL_WHEN) && continue
      eq isa Union{IR.ASSERT_EQUATION, IR.ALGORITHM} && continue
      IR.anyExp(isIfExpression, eq) && liftRoots!(lifter, eq)
    end
    append!(p.equations, lifter.equations)
  end
  return model
end

"""
    liftIfExpressions!(model, selected) -> Model

The if-expressions of the equations `selected` (their positions in the model's continuous partition) lifted as
`liftIfExpressions!(model)` lifts them, the other equations left as they are: for the equations a model reduced with
its arrays kept had in for-equations, whose if-expressions on the iterator stayed inline until it was scalarized.
"""
function liftIfExpressions!(model::IR.Model, selected::Vector{Int})::IR.Model
  isempty(selected) && return model
  local p::IR.Partition = only(model.continuous)
  local lifter = IfExpressionLifter(model.variables, true)
  for i in selected
    mapRoots!((@nospecialize(e::IR.Expression)) -> lift(lifter, IR.mapChildren(logicalIfs, e), false), p.equations[i])
  end
  append!(p.equations, lifter.equations)
  return model
end

"""
    ifReadsIterator(eq, scope) -> Bool

Whether an if-expression in the body of the for-equation `eq` (or of the for-equations in it) reads one of
their iterators (`scope`, the enclosing ones).
"""
function ifReadsIterator(eq::IR.FOR_EQUATION, scope::Set{Symbol} = Set{Symbol}())::Bool
  local inner = union(scope, Set{Symbol}((eq.iterator.name,)))
  local readsInner = x -> x isa IR.CREF && x.cref.name in inner
  for b in eq.body
    if b isa IR.FOR_EQUATION
      ifReadsIterator(b, inner) && return true
      continue
    end
    IR.anyExp((x::IR.Expression) -> x isa IR.IF_EXPRESSION && IR.anyExp(readsInner, x), b) && return true
  end
  return false
end

"""
A call without a result (`hoistIfEquationAsserts!`'s call equation under its branch's condition, `if c then f() else
true`, an assert's condition): a statement, not a value a Real variable could take.
"""
isNoResultCall(e::IR.Expression)::Bool = e isa IR.CALL && e.ty isa IR.T_NORETCALL

"The state of the lifting in a partition: the lifted if-expressions' variables (by shape), their equations, the next number."
struct IfExpressionLifter
  variables::IR.VariableSet
  lifted::Dict{Any, IR.CREF}
  equations::Vector{IR.Equation}
  tick::Base.RefValue{Int}
  logical::Bool   #= nested Boolean if-expressions as logic (`logicalIfs`) =#
end

"A lifter of `variables`, numbering after the lifted if-expressions they already have (`ifEq_tmp<k>`)."
function IfExpressionLifter(variables::IR.VariableSet, logical::Bool)::IfExpressionLifter
  local next::Int = 0
  while haskey(variables, Symbol("ifEq_tmp", next))
    next += 1
  end
  return IfExpressionLifter(variables, Dict{Any, IR.CREF}(), IR.Equation[], Ref(next), logical)
end

"""
The if-expressions of the equation `eq` lifted (`liftIfExpressions!`), but those of a for-equation that read its
iterator, in an if-equation's branch too. For-equations come here only with the arrays kept: such an if-expression
stays inline, the array code and index reduction read it in the loop. Lifted, its if-equation read the iterator outside
the loop: MSL RobotR3.oneAxis's `moving[i] = if abs(q_end[i] - q_begin[i]) > eps then ...`, a free `i` in the
generated code; LossyGear's `if ideal then ... else for i in 1:4 loop interpolation_result[1, i] = if smoothness ==
... then getTable1DValueNoDer(tableID, i, ...) ...`, "unknown variable i".
"""
function liftRoots!(lifter::IfExpressionLifter, eq::IR.Equation)::Nothing
  local g::Function = (@nospecialize(e::IR.Expression)) -> lift(lifter, lifter.logical ? IR.mapChildren(logicalIfs, e) : e, false)
  if eq isa IR.FOR_EQUATION
    ifReadsIterator(eq) && return nothing
    eq.iterator = IR.Iterator(eq.iterator.name, g(eq.iterator.range))
    for x::IR.Equation in eq.body
      liftRoots!(lifter, x)
    end
  elseif eq isa IR.IF_EQUATION
    eq.branches = IR.EquationBranch[IR.EquationBranch(g(lifter.logical ? logicalIfs(b.condition) : b.condition), b.equations) for b in eq.branches]
    for b in eq.branches
      for x::IR.Equation in b.equations
        liftRoots!(lifter, x)
      end
    end
    for x::IR.Equation in eq.elseEquations
      liftRoots!(lifter, x)
    end
  else
    mapRoots!(g, eq)
  end
  return nothing
end

"The most nodes of a Boolean if-expression's condition that `logicalIfs` writes twice."
const LOGICAL_CONDITION_NODES = 100

"""
`e` with each Boolean if-expression as `c and a or not c and b`: its lifted variable is a Real, which a condition cannot
read (`if (if s > 0.4 then false else s > 0.2) then ...`, an algorithm's `if s > 0.4 ... elseif s > 0.2` whose branches
assign s: "non-boolean (Float64) used in boolean context"). As it is where its condition, which that writes twice, has more
than `LOGICAL_CONDITION_NODES` nodes: nested in each other's conditions they double at each level. With the arrays kept:
the scalar code does not evaluate such a condition's relations at all its events.
"""
logicalIfs(@nospecialize(e::IR.Expression))::IR.Expression =
  IR.mapExp(e) do @nospecialize(x::IR.Expression)
    (x isa IR.IF_EXPRESSION && x.ty isa IR.T_BOOLEAN) || return x
    x.elseExp isa IR.BOOLEAN && return x.elseExp.value ? orCondition(notCondition(x.condition), x.thenExp) :
                                                         andCondition(x.condition, x.thenExp)
    x.thenExp isa IR.BOOLEAN && return x.thenExp.value ? orCondition(x.condition, x.elseExp) :
                                                         andCondition(notCondition(x.condition), x.elseExp)
    expressionLargerThan(x.condition, LOGICAL_CONDITION_NODES) && return x
    return orCondition(andCondition(x.condition, x.thenExp), andCondition(notCondition(x.condition), x.elseExp))
  end

"""
    lift(lifter, e, timeDependentOnly)

`e` with its if-expressions lifted; `timeDependentOnly` in the branches of a lifted one.
"""
function lift(lifter::IfExpressionLifter, @nospecialize(e::IR.Expression), timeDependentOnly::Bool)::IR.Expression
  IR.isBuiltinCall(e, :noEvent) && return e
  #= an array constructor or a reduction with an if-expression that reads its iterator stays as it is, as a
     for-equation with one (`ifReadsIterator`): lifted, the if-equation read the iterator outside its scope (`{... /
     (if i == 2 then 3 else 2) ... for i in 2:n - 1}`, the work of the pressure in MSL Fluid's pipes: "unknown
     variable i") =#
  if e isa Union{IR.ARRAY_CONSTRUCTOR, IR.REDUCTION}
    local bound::Set{Symbol} = Set{Symbol}(it.name for it in e.iterators)
    local readsBound = (@nospecialize(y::IR.Expression)) -> y isa IR.CREF && y.cref.name in bound
    local ifReads = (@nospecialize(x::IR.Expression)) -> x isa IR.IF_EXPRESSION && IR.anyExp(readsBound, x)
    IR.anyExp(ifReads, e.body) && return e
  end
  e isa IR.IF_EXPRESSION || return IR.mapChildren((@nospecialize(x::IR.Expression)) ->
                                                    lift(lifter, x, timeDependentOnly), e)
  if (timeDependentOnly && !dependsOnTime(e.condition)) || relationsAllInNoEvent(e.condition) ||
     isRecordValued(e.thenExp) || isRecordValued(e.elseExp) || isNoResultCall(e.thenExp) || isNoResultCall(e.elseExp)
    return IR.IF_EXPRESSION(lift(lifter, e.condition, true), lift(lifter, e.thenExp, true),
                            lift(lifter, e.elseExp, true), e.ty)
  end
  local conditions = IR.Expression[lift(lifter, e.condition, true)]
  local values = IR.Expression[lift(lifter, e.thenExp, true)]
  local rest::IR.Expression = e.elseExp
  while rest isa IR.IF_EXPRESSION && !relationsAllInNoEvent(rest.condition)
    push!(conditions, lift(lifter, rest.condition, true))
    push!(values, lift(lifter, rest.thenExp, true))
    rest = rest.elseExp
  end
  local elseValue = lift(lifter, rest, true)
  local key = (conditions, values, elseValue)
  local existing = get(lifter.lifted, key, nothing)
  existing === nothing || return existing
  local name = Symbol("ifEq_tmp", lifter.tick[])
  lifter.tick[] += 1
  #= an array-valued if-expression (arrays kept): an array variable, its branches array equations =#
  local ty::IR.ModelicaType = e.ty isa IR.T_ARRAY ? e.ty : IR.T_REAL()
  local v = IR.CREF(IR.ComponentRef(name, ty), ty)
  push!(lifter.variables, IR.Variable(name, ty, IR.ALGEBRAIC(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION,
                                      false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :liftIfExpressions))
  local branches = IR.EquationBranch[IR.EquationBranch(c, liftedAssignment(v, x)) for (c, x) in zip(conditions, values)]
  push!(lifter.equations, IR.IF_EQUATION(branches, liftedAssignment(v, elseValue), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
  lifter.lifted[key] = v
  return v
end

"The equation of a branch of a lifted if-expression, `v = x`, `v` its variable (`lift`): an array equation of an array."
function liftedAssignment(v::IR.CREF, x::IR.Expression)::Vector{IR.Equation}
  local ty::IR.ModelicaType = v.ty
  return IR.Equation[ty isa IR.T_ARRAY ? IR.ARRAY_EQUATION(v, x, ty, IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES) :
                     IR.SCALAR_EQUATION(v, x, IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)]
end

dependsOnTime(e::IR.Expression)::Bool = IR.anyExp(isTime, e)

"Whether every relation of `e` is inside `noEvent`, and `e` has a `noEvent`: `e` makes no events."
function relationsAllInNoEvent(e::IR.Expression)::Bool
  local seen::Tuple{Bool, Bool} = _noEventsAndBareRelations(e, (false, false))
  return seen[1] && !seen[2]
end

"`seen` and whether `e` has a noEvent() and whether it has a relation outside one (`relationsAllInNoEvent`)."
function _noEventsAndBareRelations(e::IR.Expression, seen::Tuple{Bool, Bool})::Tuple{Bool, Bool}
  IR.isBuiltinCall(e, :noEvent) && return (true, seen[2])
  e isa IR.RELATION && return (seen[1], true)
  for c::IR.Expression in IR.children(e)
    seen = _noEventsAndBareRelations(c, seen)
  end
  return seen
end

"A record value: a reference, a call or a record of a record type, or an if-expression of one."
isRecordValued(e::IR.Expression)::Bool =
  e isa IR.IF_EXPRESSION ? isRecordValued(e.thenExp) || isRecordValued(e.elseExp) :
  e isa Union{IR.CREF, IR.CALL, IR.RECORD} && IR.typeOf(e) isa IR.T_RECORD

#= Record field arrays =#

"""
    expandRecordFieldArrays!(model)

The variables that are an array field of a record (`R.T` of a `Frames.Orientation R`) as
their elements' variables, as the frontend scalarizes other arrays; for a parameter or a
constant also the array itself (`R.T`, its binding assembled from its elements' bindings, a
missing one 0.0): the code generation resolves a function call's array argument by it. The
variables of elements the frontend scalarized stay, their array added in front of the
variables.
"""
function expandRecordFieldArrays!(model::IR.Model)::IR.Model
  for (variables, _) in partitionsWithVariables(model)
    expandRecordFieldArrays!(variables)
  end
  return model
end

function expandRecordFieldArrays!(variables::IR.VariableSet)::Nothing
  any(v -> isRecordFieldArray(v.cref), variables) || return nothing
  local out = IR.Variable[]
  #= The array of each group of scalarized elements of a known array field, by the array's
     name, with its elements' bindings. A Dict: the arrays go in front in its order (the
     previous backend's). =#
  local groups = Dict{String, Tuple{IR.ComponentRef, IR.Variable, Dict{Vector{Int}, IR.Expression}}}()
  for v in variables
    if !isRecordFieldArray(v.cref) || isOfComponentArray(v)
      push!(out, v)
    elseif !isempty(v.cref.parts[end].subscripts)
      push!(out, v)
      local array::IR.ComponentRef = IR.withoutLastSubscripts(v.cref)
      (IR.isKnown(v) && all(d -> d isa IR.DIM_SIZE, array.parts[end].ty.dimensions)) || continue
      local (_, _, elements) = get!(groups, legacyName(array)) do
        (array, v, Dict{Vector{Int}, IR.Expression}())
      end
      local index::Union{Nothing, Vector{Int}} = IR.literalIndices(v.cref.parts[end].subscripts)
      (index === nothing || v.binding === nothing) || (elements[index] = v.binding)
    else
      append!(out, recordFieldArrayElements(v))
    end
  end
  local names::Set{Symbol} = isempty(groups) ? Set{Symbol}() : Set{Symbol}(v.name for v in out)
  for (name, (array, template, elements)) in groups
    array.name in names && continue
    push!(names, array.name)
    local ty = array.parts[end].ty
    local sizes = Int[d.size for d in ty.dimensions]
    pushfirst!(out, IR.Variable(array, ty, template.kind, assembledBinding(sizes, elements, name), template.attributes,
                                template.direction, template.isProtected, template.connector, template.source,
                                :expandRecordFieldArrays))
  end
  empty!(variables)
  foreach(v -> push!(variables, v), out)
  return nothing
end

"""
Whether the array `v` holds the dimensions of a component array besides its own (`cylinders.R.T` of
`Shape cylinders[3]`, arrays kept: `Real[3, 3, 3]`, the field's own type `Real[3, 3]`). Such an array stays one
variable: its elements by the field's own type alone would be those of one component.
"""
isOfComponentArray(v::IR.Variable)::Bool =
  v.ty isa IR.T_ARRAY && length(IR.dimensions(v.ty)) > length(IR.dimensions(v.cref.parts[end].ty))

"""
Whether `cref` is an array field of a record: its last part of an array type, the one before of a record type; not a
derivative's (`IR.isDerivativeCref`: `\$DER.r.f` stays one variable).
"""
isRecordFieldArray(cref::IR.ComponentRef)::Bool =
  length(cref.parts) >= 2 && cref.parts[end].ty isa IR.T_ARRAY && cref.parts[end-1].ty isa IR.T_RECORD && !IR.isDerivativeCref(cref)

"""
    assembledBinding(sizes, elements, name)

The binding of an array of dimensions `sizes` from its elements' bindings (by index); a
missing element 0.0 (as an unbound parameter, with a warning: a binding the frontend did not
give); `nothing` without any.
"""
function assembledBinding(sizes::Vector{Int}, elements::Dict{Vector{Int}, IR.Expression}, name::String)::Union{Nothing, IR.Expression}
  isempty(elements) && return nothing
  local missing::Vector{Vector{Int}} = Vector{Int}[]
  local index::Vector{Int} = ones(Int, length(sizes))
  for _ in 1:prod(sizes)
    haskey(elements, index) || push!(missing, copy(index))
    nextIndex!(index, sizes)
  end
  isempty(missing) || @warn "$(length(missing)) of $(prod(sizes)) element bindings missing for the array $(name); 0.0 for them" missing
  return _assembledArray(sizes, elements, index, 1)
end

"""
The array of `assembledBinding` under the first `k - 1` indices of `index` (the others are written here): its
elements' bindings, 0.0 for a missing one.
"""
function _assembledArray(sizes::Vector{Int}, elements::Dict{Vector{Int}, IR.Expression}, index::Vector{Int},
                         k::Int)::IR.Expression
  k > length(sizes) && return get(elements, index, IR.REAL(0.0))
  local out::Vector{IR.Expression} = Vector{IR.Expression}(undef, sizes[k])
  for i in 1:sizes[k]
    index[k] = i
    out[i] = _assembledArray(sizes, elements, index, k + 1)
  end
  return IR.ARRAY(out, IR.T_ARRAY(IR.T_REAL(), IR.Dimension[IR.DIM_SIZE(s) for s in @view sizes[k:end]]))
end

"""
The index after `index` in an array of dimensions `sizes`, written in place, the first fastest (`CartesianIndices`' order);
after the last one the first.
"""
function nextIndex!(index::Vector{Int}, sizes::Vector{Int})::Nothing
  for k in eachindex(index)
    if index[k] < sizes[k]
      index[k] += 1
      return nothing
    end
    index[k] = 1
  end
  return nothing
end

"""
    recordFieldArrayElements(v)

The variables of the elements of the record field array `v` (in the order of Julia's
`CartesianIndices`, the first index fastest), each with its element of `v`'s binding; for a
parameter or a constant `v` itself first. `v` alone for an array of a dimension that is not a
size.
"""
function recordFieldArrayElements(v::IR.Variable)::Vector{IR.Variable}
  local last = v.cref.parts[end]
  local ty = last.ty::IR.T_ARRAY
  if !all(d -> d isa IR.DIM_SIZE, ty.dimensions)
    @warn "A record field array of a dimension that is not a size: $(v.name) stays an array"
    return IR.Variable[v]
  end
  local sizes::Vector{Int} = Int[(d::IR.DIM_SIZE).size for d in ty.dimensions]
  local own::Int = IR.isKnown(v) ? 1 : 0
  local out::Vector{IR.Variable} = Vector{IR.Variable}(undef, own + prod(sizes))
  own == 1 && (out[1] = v)
  local index::Vector{Int} = ones(Int, length(sizes))
  for n in own + 1:length(out)
    local cref::IR.ComponentRef = IR.withLastSubscripts(v.cref, IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in index])
    local binding = v.binding === nothing ? nothing : bindingElement(v.binding, index)
    #= the element's own start, fixed, nominal, min and max: with the array's, `state.X[1]` had the start
       `{0.01, 0.99}` (MSL Media MoistAir: "the start of medium.state.X[1] does not evaluate") =#
    local a::IR.VariableAttributes = v.attributes
    local attributes::IR.VariableAttributes =
      IR.VariableAttributes(attributeElement(a.start, index), attributeElement(a.fixed, index),
                            attributeElement(a.nominal, index), attributeElement(a.min, index),
                            attributeElement(a.max, index), a.unit, a.displayUnit, a.quantity, a.stateSelect)
    out[n] = IR.Variable(cref, ty.elementType, v.kind, binding, attributes, v.direction, v.isProtected, v.connector,
                         v.source, :expandRecordFieldArrays)
    nextIndex!(index, sizes)
  end
  return out
end

"""
The element `index` of an attribute of an array variable: of an array value (a start `{0.01, 0.99}`) its element
(`bindingElement`), a scalar's (given for each element) itself.
"""
attributeElement(::Nothing, ::Vector{Int})::Nothing = nothing
attributeElement(a::IR.Expression, index::Vector{Int})::Union{Nothing, IR.Expression} =
  (a isa IR.ARRAY || IR.typeOf(a) isa IR.T_ARRAY) ? bindingElement(a, index) : a

"""
The element `index` (its indices from the position `from`) of an array binding: of an array value its element
(`nothing` outside it), of another expression the subscripted expression.
"""
function bindingElement(b::IR.Expression, index::Vector{Int}, from::Int = 1)::Union{Nothing, IR.Expression}
  from > length(index) && return b
  if b isa IR.ARRAY
    1 <= index[from] <= length(b.elements) || return nothing
    return bindingElement(b.elements[index[from]], index, from + 1)
  end
  local subscripts = IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in @view index[from:end]]
  return IR.SUBSCRIPTED(b, subscripts, IR.elementType(IR.typeOf(b)))
end

#= Record and array equations =#

"""
    expandEquations!(model)

The record and array equations of the continuous-time partitions and the structural modes as
scalar equations; of the initial equations the record equations (the initial-equation code
generation takes array equations). A record equation with a reference on a side is one
equation per field (per element of an array field) of the reference: `r.f = e[k]` (`f` the
`k`-th field), the reference on the left. Another, as an array equation, is one per element:
`a[i, j] = b[i, j]`, each side's element taken from an array value's elements (a cast's, an
array constructor's over a constant range), from a reference by its subscripts, from another
expression subscripted; a record value's `k`-th element is its `k`-th field.
"""
function expandEquations!(model::IR.Model)::IR.Model
  for (_, p) in partitionsWithVariables(model)
    p.equations = expandEquations(p.equations; arrays = true)
    p.initialEquations = expandEquations(p.initialEquations; arrays = false)
  end
  return model
end

function expandEquations(equations::Vector{IR.Equation}; arrays::Bool)::Vector{IR.Equation}
  local out = IR.Equation[]
  sizehint!(out, length(equations))
  for eq in equations
    if eq isa IR.RECORD_EQUATION
      local fields = fieldEquations(eq)
      append!(out, fields !== nothing ? fields : elementEquations(eq, [[k] for k in 1:eq.size], eq.ty))
    elseif arrays && eq isa IR.ARRAY_EQUATION
      local sizes = Int[knownSize(d, eq) for d in eq.ty.dimensions]
      for element::IR.Equation in elementEquations(eq, rowMajor(sizes), eq.ty)
        recordElementEquations!(out, element)
      end
    else
      push!(out, eq)
    end
  end
  return out
end

"""
    recordElementEquations!(out, eq)

An element equation of an array equation of records (`{setState_phX(...), setState_phX(...)} = states`, a Complex
vector's `aw = {...}`: `states[1] = setState_phX(...)`) as the equations of its fields (`fieldEquations`:
`states[1].p = call[1]`), a reference on one side; `eq` itself for another; added to `out`. Left whole it is one row for the unknowns
of all its fields (MSL Fluid's flow models, with arrays kept: fewer rows than unknowns).
"""
function recordElementEquations!(out::Vector{IR.Equation}, eq::IR.Equation)::Nothing
  local fields::Union{Nothing, Vector{IR.Equation}} = nothing
  if eq isa IR.SCALAR_EQUATION
    local ty::IR.ModelicaType = eq.ty
    if ty isa IR.T_RECORD
      fields = fieldEquations(IR.RECORD_EQUATION(eq.lhs, eq.rhs, ty, length(ty.fields), eq.source, eq.attributes))
    end
  end
  fields === nothing ? push!(out, eq) : append!(out, fields)
  return nothing
end

"The size of an equation's dimension; an unknown one is not supported (its equations would be left out)."
function knownSize(d::IR.Dimension, eq::IR.Equation)::Int
  local n = IR.dimensionSize(d)
  n === nothing && unsupported("an array equation of a dimension of unknown size", IR.toString(eq))
  return n
end

"""
    fieldEquations(eq)

The record equation `eq` as one equation per field of the reference on one side (the left
one first): `r.f = e[k]`; `nothing` if neither side is a reference of a record type.
"""
function fieldEquations(eq::IR.RECORD_EQUATION)::Union{Nothing, Vector{IR.Equation}}
  local (r, e) = isRecordReference(eq.lhs) ? (eq.lhs, eq.rhs) : isRecordReference(eq.rhs) ? (eq.rhs, eq.lhs) : (nothing, nothing)
  r === nothing && return nothing
  local out = IR.Equation[]
  local record::IR.ComponentRef = (r::IR.CREF).cref
  for (k, field) in enumerate((r.ty::IR.T_RECORD).fields)
    local value = fieldByIndex(e, k)
    local ty::IR.ModelicaType = field.ty
    if ty isa IR.T_ARRAY
      local sizes::Vector{Int} = Int[knownSize(d, eq) for d in ty.dimensions]
      local index::Vector{Int} = ones(Int, length(sizes))
      for _ in 1:prod(sizes)
        local subs = IR.Subscript[IR.INDEX(IR.INTEGER(j)) for j in index]
        local elementRef = IR.ComponentRef(IR.CrefPart[record.parts; IR.CrefPart(field.name, subs, ty)])
        push!(out, IR.SCALAR_EQUATION(IR.CREF(elementRef, ty.elementType), IR.SUBSCRIPTED(value, subs, ty.elementType),
                                      ty.elementType, eq.source, eq.attributes))
        nextIndex!(index, sizes)
      end
    else
      push!(out, IR.SCALAR_EQUATION(IR.CREF(IR.withField(record, field.name, ty), ty), value, ty, eq.source, eq.attributes))
    end
  end
  return out
end

isRecordReference(e::IR.Expression)::Bool = e isa IR.CREF && e.ty isa IR.T_RECORD

"""
    elementEquations(eq, indices, ty)

The equations `lhs[i] = rhs[i]` of `eq` for each index of `indices` (in order), its sides of
type `ty` (an array's elements of its element type, a record's of its fields' types).
"""
function elementEquations(eq::Union{IR.ARRAY_EQUATION, IR.RECORD_EQUATION}, indices::Vector{Vector{Int}},
                          ty::IR.ModelicaType)::Vector{IR.Equation}
  local (lhsElements, rhsElements) = (arrayElements(eq.lhs), arrayElements(eq.rhs))
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(indices))
  for (n, index) in enumerate(indices)
    local l = lhsElements !== nothing && n <= length(lhsElements) ? lhsElements[n] : elementOf(eq.lhs, index)
    local r = rhsElements !== nothing && n <= length(rhsElements) ? rhsElements[n] : elementOf(eq.rhs, index)
    local elementTy = ty isa IR.T_RECORD && index[1] <= length(ty.fields) ? ty.fields[index[1]].ty :
                      elementTypeOf(ty, length(index))
    out[n] = IR.SCALAR_EQUATION(l, r, elementTy, eq.source, eq.attributes)
  end
  return out
end

"""
    arrayElements(e)

The leaf elements of an array value (nested ones flattened, the last index fastest), of a
tuple, of a cast's expression, of an array constructor over a constant range; `nothing` for
another expression.
"""
function arrayElements(e::IR.Expression)::Union{Nothing, Vector{IR.Expression}}
  if e isa IR.ARRAY
    local out = IR.Expression[]
    sizehint!(out, length(e.elements))
    for x in e.elements
      local inner = arrayElements(x)
      inner === nothing ? push!(out, x) : append!(out, inner)
    end
    return out
  end
  e isa IR.TUPLE && return e.elements
  e isa IR.CAST && return arrayElements(e.exp)
  e isa IR.ARRAY_CONSTRUCTOR && return reductionElements(e.body, e.iterators)
  return nothing
end

"""
    elementOf(e, index)

The element `index` of the array or record expression `e`: of a reference the reference with
the subscripts; of a record value its field (one index); of another expression the
subscripted expression.
"""
function elementOf(e::IR.Expression, index::Vector{Int})::IR.Expression
  local subs = IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in index]
  local ty = elementTypeOf(IR.typeOf(e), length(index))
  if e isa IR.CREF
    any(p -> any(s -> !(s isa IR.INDEX), p.subscripts), e.cref.parts) || return IR.CREF(IR.appendSubscripts(e.cref, subs), ty)
    local selected::Union{Nothing, IR.ComponentRef} = sliceElement(e.cref, index)
    return selected === nothing ? IR.SUBSCRIPTED(e, subs, ty) : IR.CREF(selected, ty)
  end
  local recordTy = IR.typeOf(e)
  (recordTy isa IR.T_RECORD && length(index) == 1 && index[1] <= length(recordTy.fields)) && return fieldByIndex(e, index[1])
  return IR.SUBSCRIPTED(e, subs, ty)
end

"""
    sliceElement(cref, index)

The element `index` of the reference `cref` that has slices: each slice, in the order of the
parts, takes the next index (`x[{2, 3, 4}]`'s element 1 is `x[2]`, `x[2:4]`'s too, `x[:]`'s
`x[1]`), a scalar index stays, the indices left are appended to the last part. Appended to
the slice, the index made `x[{2, 3, 4}, 1]`, a second dimension of a vector (MSL
BranchingDynamicPipes' `Wb_flows[2:n-1] = {...}`). `nothing` where a slice's values are not
Integer literals.
"""
function sliceElement(cref::IR.ComponentRef, index::Vector{Int})::Union{Nothing, IR.ComponentRef}
  local next::Int = 1
  local parts::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(cref.parts))
  for (i::Int, p::IR.CrefPart) in enumerate(cref.parts)
    local subs::Vector{IR.Subscript} = Vector{IR.Subscript}(undef, length(p.subscripts))
    for (j::Int, s::IR.Subscript) in enumerate(p.subscripts)
      if s isa IR.INDEX
        subs[j] = s
        continue
      end
      next <= length(index) || return nothing
      local k::Int = index[next]
      next += 1
      if s isa IR.WHOLE
        subs[j] = IR.INDEX(IR.INTEGER(k))
        continue
      end
      local values::Union{Nothing, Vector{Int}} = sliceValues((s::IR.SLICE).exp)
      (values === nothing || !(1 <= k <= length(values))) && return nothing
      subs[j] = IR.INDEX(IR.INTEGER(values[k]))
    end
    parts[i] = IR.CrefPart(p.name, subs, p.ty)
  end
  local rest::Vector{IR.Subscript} = IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in @view index[next:end]]
  return IR.appendSubscripts(IR.ComponentRef(parts), rest)
end

"The values of a slice's Integer literals: a range (`rangeValues`), an array of literals; `nothing` for another."
function sliceValues(e::IR.Expression)::Union{Nothing, Vector{Int}}
  e isa IR.RANGE && return rangeValues(e)
  (e isa IR.ARRAY && all(x -> x isa IR.INTEGER, e.elements)) || return nothing
  return Int[(x::IR.INTEGER).value for x in e.elements]
end

"""
    fieldByIndex(e, k)

The `k`-th field of the record expression `e` as `e[k]`: the previous backend's form of the
fields of an expanded record equation, which the code generation reads (a call's result is
indexed by field).
"""
fieldByIndex(e::IR.Expression, k::Int)::IR.Expression =
  IR.SUBSCRIPTED(e, IR.Subscript[IR.INDEX(IR.INTEGER(k))], (IR.typeOf(e)::IR.T_RECORD).fields[k].ty)

"The type of an element `n` subscripts into the type `ty`: its dimensions after the first `n`."
function elementTypeOf(ty::IR.ModelicaType, n::Int)::IR.ModelicaType
  ty isa IR.T_ARRAY || return ty
  n < length(ty.dimensions) || return ty.elementType
  return IR.T_ARRAY(ty.elementType, ty.dimensions[n+1:end])
end

#= Reductions =#

"""
    unrollConstantReductions!(model)

The reductions of one iterator over a constant Integer range (`a:b`, `a:s:b`, `{1, 3}`)
unrolled, so that no iterator survives into SimCode (its references have literal
subscripts): `sum`/`product` as a chain of `+`/`*`, `min`/`max` as nested two-argument calls,
an array constructor as the array value. A call of `sum`, `product`, `min` or `max` of one
array value folds the same way. In the equations and the initial equations of the
continuous-time partitions and the structural modes.
"""
function unrollConstantReductions!(model::IR.Model)::IR.Model
  for (_, p) in partitionsWithVariables(model)
    foreach(eq -> mapRoots!(unroll, eq), p.equations)
    foreach(eq -> mapRoots!(unroll, eq), p.initialEquations)
  end
  return model
end

"`e` with its constant reductions unrolled, top-down: an unrolled one's elements in turn."
unroll(@nospecialize(e::IR.Expression))::IR.Expression = IR.mapChildren(unroll, unrollAt(e))

const FOLDED_REDUCERS = (:sum, :product, :min, :max)

function unrollAt(@nospecialize(e::IR.Expression))::IR.Expression
  if e isa IR.CALL && e.attributes.builtin && e.name in FOLDED_REDUCERS && length(e.arguments) == 1
    local arg = e.arguments[1]
    local elements = arg isa IR.ARRAY_CONSTRUCTOR ? reductionElements(arg.body, arg.iterators) :
                     arg isa IR.ARRAY ? literalElements!(IR.Expression[], arg) : nothing
    elements === nothing && return e
    return something(foldReduction(e.name, elements, e.ty, e.attributes), e)
  elseif e isa IR.REDUCTION && e.reducer in FOLDED_REDUCERS
    local elements = reductionElements(e.body, e.iterators)
    elements === nothing && return e
    return something(foldReduction(e.reducer, elements, e.ty, IR.BUILTIN_CALL), e)
  elseif e isa IR.ARRAY_CONSTRUCTOR
    local elements = reductionElements(e.body, e.iterators)
    elements === nothing && return e
    return IR.ARRAY(elements, e.ty)
  end
  return e
end

"""
    reductionElements(body, iterators)

`body` for each value of a single iterator over a constant Integer range, the iterator
replaced by the value; `nothing` for another.
"""
function reductionElements(body::IR.Expression, iterators::Vector{IR.Iterator})::Union{Nothing, Vector{IR.Expression}}
  length(iterators) == 1 || return nothing
  local range = iterators[1].range
  local values = if range isa IR.RANGE
    rangeValues(range)
  elseif range isa IR.ARRAY && all(x -> x isa IR.INTEGER, range.elements)
    Int[x.value for x in range.elements]
  else
    nothing
  end
  values === nothing && return nothing
  local name::Symbol = iterators[1].name
  local at::Dict{Symbol, Int} = Dict{Symbol, Int}()
  local out::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(values))
  for (n, k) in enumerate(values)
    at[name] = k
    out[n] = substituteIterators(body, at)
  end
  return out
end

"""
The elements of an array literal, of its nested literals and of its array variables of known sizes in turn
(`max({{v[1], v[2]}, {w[1], w[2]}})`, `max({v, w})` with the arrays kept, reduce over the four: folded over the two
rows it was `max` of two arrays).
"""
function literalElements!(out::Vector{IR.Expression}, e::IR.ARRAY)::Vector{IR.Expression}
  for x in e.elements
    x isa IR.ARRAY ? literalElements!(out, x) : arrayElements!(out, x)
  end
  return out
end

"The elements of `x`, row-major, where it is a reference to an array of known sizes (`v` of Real[2]: `v[1]`, `v[2]`); else `x`."
function arrayElements!(out::Vector{IR.Expression}, x::IR.Expression)::Vector{IR.Expression}
  local ty::IR.ModelicaType = IR.typeOf(x)
  (x isa IR.CREF && ty isa IR.T_ARRAY) || return push!(out, x)
  local n::Union{Nothing, Int} = IR.dimensionSize(first(ty.dimensions))
  n === nothing && return push!(out, x)
  local inner::IR.ModelicaType = length(ty.dimensions) == 1 ? ty.elementType : IR.T_ARRAY(ty.elementType, ty.dimensions[2:end])
  for k in 1:n
    arrayElements!(out, IR.CREF(IR.appendSubscripts(x.cref, IR.Subscript[IR.INDEX(IR.INTEGER(k))]), inner))
  end
  return out
end

"""
The reduction `reducer` of `elements` as a chain of `+` or `*`, or nested `min`/`max` calls (of
`attributes`). Of no elements: `sum` is 0 and `product` 1 of a Real or Integer result (MLS 10.3.4; a tank's
`sum(topPorts.m_flow)` without top ports, arrays kept: `sum({})` reached the generated code as `sum(Any[])`, MSL
AST_BatchPlant's tank tests), `nothing` for `min`, `max` and another type.
"""
function foldReduction(reducer::Symbol, elements::Vector{IR.Expression}, ty::IR.ModelicaType,
                       attributes::IR.CallAttributes)::Union{Nothing, IR.Expression}
  if isempty(elements)
    reducer in (:sum, :product) || return nothing
    ty isa IR.T_REAL && return IR.REAL(reducer === :sum ? 0.0 : 1.0)
    ty isa IR.T_INTEGER && return IR.INTEGER(reducer === :sum ? 0 : 1)
    return nothing
  end
  local acc = elements[1]
  for x in @view elements[2:end]
    acc = reducer === :sum ? IR.BINARY(acc, IR.ADD, x, ty) :
          reducer === :product ? IR.BINARY(acc, IR.MUL, x, ty) :
          IR.CALL(reducer, IR.Expression[acc, x], ty, attributes)
  end
  return acc
end
