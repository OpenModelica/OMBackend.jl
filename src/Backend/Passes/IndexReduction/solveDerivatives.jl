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

#= The derivative unknowns of a reduced partition solved for (M6, its first step): the code
   generators solve an equation for a variable whose coefficient is constant; one that reads
   unknowns (`icap = C(v) * der(v)`) they leave an algebraic equation of the derivative, an
   unknown the integrator does not control. =#

"""
    isDerivativeUnknown(v) -> Bool

Whether `v` is a derivative unknown of a reduced partition: a dummy derivative, or a state's
derivative variable that its link `\$STATEDER.x = \$DER.x` made algebraic (ALGEBRAIC_DER).
"""
isDerivativeUnknown(v::IR.Variable)::Bool = v.kind isa Union{IR.DUMMY_DER, IR.ALGEBRAIC_DER}

"Whether `eq` is a state's derivative link `\$STATEDER.x = \$DER.x` (its attributes' `derivativeLink`): the state's differential row, which determines no derivative unknown."
isDerivativeLink(eq::IR.Equation)::Bool = eq isa IR.SCALAR_EQUATION && eq.attributes.derivativeLink

"Whether `e` reads no unknown (only parameters, constants and literals; not `time`): a coefficient the code generators solve through."
function readsNoUnknown(e::IR.Expression, variables::IR.VariableSet)::Bool
  return !IR.anyExp(e) do x::IR.Expression
    x isa IR.CREF || return false
    local v::Union{Nothing, IR.Variable} = get(variables, x.cref.name, nothing)
    return v === nothing || !(v.kind isa Union{IR.PARAMETER, IR.CONSTANT})
  end
end

"""
    isZeroConstant(e) -> Bool

Whether `e` is 0 by its form: a literal 0, an array (or a concatenation) of such, an element of
one, its negation, a product with one, a sum of them (`-cat(1, cat(2, {{0.0}}, ...), ...)[1, 1]`,
the derivative of a record's field that does not read the variable).
"""
function isZeroConstant(@nospecialize(e::IR.Expression))::Bool
  e isa Union{IR.REAL, IR.INTEGER} && return e.value == 0
  e isa IR.ARRAY && return all(isZeroConstant, e.elements)
  e isa IR.SUBSCRIPTED && return isZeroConstant(e.exp)
  e isa IR.UNARY && e.op === IR.UMINUS && return isZeroConstant(e.exp)
  e isa IR.CALL && e.name === :cat && return length(e.arguments) > 1 && all(isZeroConstant, @view(e.arguments[2:end]))
  if e isa IR.BINARY
    e.op in (IR.MUL, IR.MUL_ARRAY_SCALAR, IR.MUL_SCALAR_ARRAY) && return isZeroConstant(e.exp1) || isZeroConstant(e.exp2)
    e.op in (IR.ADD, IR.SUB, IR.ADD_EW, IR.SUB_EW) && return isZeroConstant(e.exp1) && isZeroConstant(e.exp2)
  end
  return false
end

"""
    isPiecewise(e) -> Bool

Whether `e` reads an if-expression with a branch 0 by its form (`isZeroConstant`): a
coefficient 0 in some branch (MSL Media's smooth state transition, 1 in one branch and 0 in
the other). A coefficient piecewise with no such branch is solved through: MSL R134a's
`rho_ph_der` reads `der(p)` through one expression for the two-phase region and another
outside it; left an algebraic unknown, `der(p)` of R134a2's volumes jumped where their states
crossed the dew line, and the steps fell to 1e-16 (Unstable).
"""
function isPiecewise(e::IR.Expression)::Bool
  return IR.anyExp((x::IR.Expression) -> x isa IR.IF_EXPRESSION && (isZeroConstant(x.thenExp) || isZeroConstant(x.elseExp)), e)
end

"Whether `e` reads only variables whose start the model gives (parameters, constants, a `start` attribute): its value at the start values means something."
function readsGivenStarts(e::IR.Expression, variables::IR.VariableSet)::Bool
  return !IR.anyExp(e) do x::IR.Expression
    x isa IR.CREF || return false
    local v::Union{Nothing, IR.Variable} = get(variables, x.cref.name, nothing)
    return v === nothing || !(v.kind isa Union{IR.PARAMETER, IR.CONSTANT} || v.attributes.start !== nothing)
  end
end

"Whether `eq` reads `homotopy`: solved through its actual argument only, the simplified one would drop out of the initialization."
function readsHomotopy(eq::IR.Equation)::Bool
  return IR.anyExp((x::IR.Expression) -> x isa IR.CALL && x.name === :homotopy, eq)
end

"""
    DerivativeEdge(equation, unknown, coefficient, constant, pivot, reads)

An equation reading a derivative unknown linearly: the equation's index, the unknown's number in its
`DerivativeGraph`, the partial derivative of its residual by the unknown (`nothing` for an if-equation; its value,
a literal, where it reads no unknown), whether that coefficient is such a constant, its magnitude at the start values
(`Inf` for a constant or an if-equation; 0 where it does not evaluate, or reads a variable without a given start),
the derivative unknowns the equation reads (`reads`: their range in the graph's `reads`, the unknown among them).
A class's edge (`ShapeSolutions.edges`) has no equation, unknown or reads (0, 0, `1:0`).
"""
struct DerivativeEdge
  equation::Int
  unknown::Int
  coefficient::Union{Nothing, IR.Expression}
  constant::Bool
  pivot::Float64
  reads::UnitRange{Int}
end

"`e` as the edge of the `equation`-th equation to the unknown `unknown`, which reads the unknowns `reads`."
placedEdge(e::DerivativeEdge, equation::Int, unknown::Int, reads::UnitRange{Int})::DerivativeEdge =
  DerivativeEdge(equation, unknown, e.coefficient, e.constant, e.pivot, reads)

"""
    DerivativeGraph

The derivative solve's bipartite graph on integers (as Abdelhak's scalar integer graph): the derivative unknowns
numbered in the order of their names (`names`, `ids`: the matching's order), the edges by unknown (`edgesOf`), each
unknown's in the order of their equations, then by pivot, the largest first (`matchDerivatives` tries them so); the
unknowns each equation reads in `reads` (sorted, once an equation).
"""
struct DerivativeGraph
  names::Vector{Symbol}
  ids::Dict{Symbol, Int}
  edges::Vector{DerivativeEdge}
  first::Vector{Int}
  reads::Vector{Int}
  equations::Int
end

"The edges of the unknown `u` (their indices in `g.edges`)."
edgesOf(g::DerivativeGraph, u::Int)::UnitRange{Int} = g.first[u]:(g.first[u + 1] - 1)

"The names of the derivative unknowns the equation of `e` reads but its own."
othersOf(g::DerivativeGraph, e::DerivativeEdge)::Vector{Symbol} =
  Symbol[g.names[v] for v in @view(g.reads[e.reads]) if v != e.unknown]

"""
    DerivativeGraph(unknowns, made, reads, equations) -> DerivativeGraph

The graph of the edges `made` (in the order of their equations; each equation's unknowns in order) of the unknowns
numbered by `ids`: grouped by unknown, keeping that order, then each unknown's sorted by pivot (stable).
"""
function DerivativeGraph(names::Vector{Symbol}, ids::Dict{Symbol, Int}, made::Vector{DerivativeEdge}, reads::Vector{Int},
                         equations::Int)::DerivativeGraph
  local n::Int = length(names)
  local first::Vector{Int} = zeros(Int, n + 1)
  for e::DerivativeEdge in made
    first[e.unknown + 1] += 1
  end
  first[1] = 1
  for u::Int in 1:n
    first[u + 1] += first[u]
  end
  local next::Vector{Int} = first[1:n]
  local edges::Vector{DerivativeEdge} = Vector{DerivativeEdge}(undef, length(made))
  for e::DerivativeEdge in made
    edges[next[e.unknown]] = e
    next[e.unknown] += 1
  end
  for u::Int in 1:n
    sort!(@view(edges[first[u]:(first[u + 1] - 1)]); by = (e::DerivativeEdge) -> -e.pivot)
  end
  return DerivativeGraph(names, ids, edges, first, reads, equations)
end

"""
    ClassValue(value, names, shapes, variables)

A shape class's first equation solved for one of its references (`ShapeSolutions.values`): the `value`, over the
class's `names`, with what a row of the class has of it by its own names: the positions among `names` of the
references it reads (`reads`, each once) and the names it reads that are none of them (`others`); its nodes outside
the references to the class's names (`fixedNodes`) and each such reference's position and own nodes (`occurrences`:
a row's value has its own reference there, of other subscripts and so of another number of nodes, `shapedNodes`);
`countable` false where such a reference has a reference inside its subscripts (a row's nodes are counted on its
value written then). `shapes`, `variables`: the references a row's names are written by (`renamed`). `folded`: the
class value of its arithmetic folded (itself where folding leaves it), once asked (`foldedValue`).
"""
mutable struct ClassValue
  const value::IR.Expression
  const names::Vector{Symbol}
  const shapes::EquationShapes
  const variables::IR.VariableSet
  const reads::Vector{Int}
  const others::Vector{Symbol}
  const fixedNodes::Int
  const occurrences::Vector{Tuple{Int, Int}}
  const countable::Bool
  folded::Union{Nothing, ClassValue}
end

function ClassValue(value::IR.Expression, names::Vector{Symbol}, shapes::EquationShapes, variables::IR.VariableSet)::ClassValue
  local reads::Vector{Int} = Int[]
  local others::Vector{Symbol} = Symbol[]
  IR.foreachExp(value) do x::IR.Expression
    x isa IR.CREF || return nothing
    local k::Int = IR.shapePosition(names, x.cref.name)
    k == 0 ? (x.cref.name in others || push!(others, x.cref.name)) : (k in reads || push!(reads, k))
    nothing
  end
  local occurrences::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[]
  local (fixed::Int, countable::Bool) = classNodes!(occurrences, names, value)
  return ClassValue(value, names, shapes, variables, reads, others, fixed, occurrences, countable, nothing)
end

"""
The nodes of `e` outside its references to `names` (as `expressionLargerThan` counts them: the subscripts'
expressions too), each such reference's position and own nodes onto `occurrences`; and whether none of them has a
reference inside its subscripts (`ClassValue`).
"""
function classNodes!(occurrences::Vector{Tuple{Int, Int}}, names::Vector{Symbol}, @nospecialize(e::IR.Expression))::Tuple{Int, Bool}
  if e isa IR.CREF
    local k::Int = IR.shapePosition(names, e.cref.name)
    if k != 0
      push!(occurrences, (k, nodesUpTo(e, typemax(Int) - 1, 0)))
      return (0, !any(c::IR.Expression -> IR.anyExp((@nospecialize(x::IR.Expression)) -> x isa IR.CREF, c), IR.children(e)))
    end
  end
  local n::Int = 1
  local countable::Bool = true
  for c::IR.Expression in IR.children(e)
    local (m::Int, ok::Bool) = classNodes!(occurrences, names, c)
    n += m
    countable = countable && ok
  end
  return (n, countable)
end

"The nodes of a reference to `cref` (as `expressionLargerThan` counts them): itself and its subscripts' expressions."
function referenceNodes(cref::IR.ComponentRef)::Int
  local n::Int = 1
  for p::IR.CrefPart in cref.parts, s::IR.Subscript in p.subscripts
    s isa IR.INDEX && (n += s.exp isa IR.INTEGER ? 1 : nodesUpTo(s.exp, typemax(Int) - 1, 0))
    s isa IR.SLICE && (n += nodesUpTo(s.exp, typemax(Int) - 1, 0))
  end
  return n
end

"""
    ShapedValue(class, names)

A solved derivative's value not written: its row's class's value (`ClassValue`) with the row's own `names` (the k-th
the class's k-th renamed). What the solve asks of a value is answered from the class and the names: what it reads
(`readsAmong`), whether it is large (`valueIsLarge`), its shape (`valueShape!`). Written only where an expression is
read (`valueExpression`): a value put into another, a row written. A heated rod of N cells had N values written,
resolved, measured and compared, and none of them is in the solved model (its for-equation's body is solved once).
"""
struct ShapedValue
  class::ClassValue
  names::Vector{Symbol}
end

"A solved derivative's value: an expression, or its class's with its row's names (`ShapedValue`)."
const DerivativeValue = Union{IR.Expression, ShapedValue}

"""
    shapedNodes(v, cap) -> Int

The nodes of the shaped value `v` written (`valueExpression`), counted until over `cap`, without writing it: its
class's outside the references to the class's names, and at each such reference the row's own reference's (the
class's own where the row's name is the class's: `renamed` keeps that node).
"""
function shapedNodes(v::ShapedValue, cap::Int)::Int
  local c::ClassValue = v.class
  c.countable || return nodesUpTo(valueExpression(v), cap, 0)
  local n::Int = c.fixedNodes
  for (k::Int, own::Int) in c.occurrences
    n > cap && return n
    n += v.names[k] === c.names[k] ? own : referenceNodes(referenceOf(v.names[k], c.shapes, c.variables))
  end
  return n
end

"The solved value `v` as an expression: a shaped one written, its class's with the row's names (`renamed`)."
function valueExpression(@nospecialize(v::DerivativeValue))::IR.Expression
  v isa ShapedValue || return v::IR.Expression
  local c::ClassValue = v.class
  return renamed(c.value, c.names, v.names, c.shapes, c.variables)
end

"Whether the solved value `v` is larger than `SUBSTITUTED_VALUE_NODE_LIMIT` nodes: not put into the equations that read it."
valueIsLarge(@nospecialize(v::DerivativeValue))::Bool =
  v isa ShapedValue ? shapedNodes(v, SUBSTITUTED_VALUE_NODE_LIMIT) > SUBSTITUTED_VALUE_NODE_LIMIT :
  expressionLargerThan(v::IR.Expression, SUBSTITUTED_VALUE_NODE_LIMIT)

"The names of `among` the solved value `v` reads; `NO_READS` (never changed) for none of a shaped one."
function readsAmong(@nospecialize(v::DerivativeValue), among::Union{Set{Symbol}, AbstractDict{Symbol}})::Set{Symbol}
  if v isa ShapedValue
    local out::Set{Symbol} = NO_READS
    for k::Int in v.class.reads
      local n::Symbol = v.names[k]
      isAmong(among, n) || continue
      out === NO_READS && (out = Set{Symbol}())
      push!(out, n)
    end
    for n::Symbol in v.class.others
      isAmong(among, n) || continue
      out === NO_READS && (out = Set{Symbol}())
      push!(out, n)
    end
    return out
  end
  local r::Set{Symbol} = Set{Symbol}()
  IR.foreachExp((@nospecialize(x::IR.Expression)) -> (x isa IR.CREF && isAmong(among, x.cref.name) && push!(r, x.cref.name); nothing), v::IR.Expression)
  return r
end

"Whether `n` is of the set, or a key of the table, `among` (`readsAmong`)."
isAmong(among::Set{Symbol}, n::Symbol)::Bool = n in among
isAmong(among::AbstractDict{Symbol}, n::Symbol)::Bool = haskey(among, n)

"No names read (`readsAmong`); never changed."
const NO_READS = Set{Symbol}()

"""
The shaped value `v` with its arithmetic folded (`foldTree`): its class's value folded once (`ClassValue.folded`),
with the row's names. Folding compares references and reads no name, so a row's folded value is its class's renamed.
"""
function foldedValue(v::ShapedValue)::ShapedValue
  local c::ClassValue = v.class
  if c.folded === nothing
    local folded::IR.Expression = foldTree(c.value)
    c.folded = folded == c.value ? c : ClassValue(folded, c.names, c.shapes, c.variables)
  end
  local f::ClassValue = c.folded::ClassValue
  return f === c ? v : ShapedValue(f, v.names)
end

"""
    ShapeSolutions()

What the derivative solve found for a shape class (`Evaluation.ShapeClass`) once, for every unwritten equation of it:
whether the class reads `homotopy`; by a reference's position among the class's names, the partial derivative of its
first equation by that reference (`nothing`: none) and that equation solved for the reference through it
(`solvedValue`, a `ClassValue`). A row's are these with its own names (`renamed`, `ShapedValue`): differentiating and solving read an equation's
form, not its names. `edges`: of a partial derivative that reads no reference (EngineV6: 9325 of 11031), the edge
every row of the class has (`derivativeEdgeOf` once; its equation 0, no others), or `nothing` for none.
"""
struct ShapeSolutions
  homotopy::IdDict{ShapeClass, Bool}
  coefficients::Dict{Tuple{ShapeClass, Int}, Union{Nothing, IR.Expression}}
  values::Dict{Tuple{ShapeClass, Int}, ClassValue}
  edges::Dict{Tuple{ShapeClass, Int}, Union{Nothing, DerivativeEdge}}
end

ShapeSolutions() = ShapeSolutions(IdDict{ShapeClass, Bool}(), Dict{Tuple{ShapeClass, Int}, Union{Nothing, IR.Expression}}(),
                                  Dict{Tuple{ShapeClass, Int}, ClassValue}(), Dict{Tuple{ShapeClass, Int}, Union{Nothing, DerivativeEdge}}())

"A coefficient at most this large at given start values is 0: not solved through."
const ZERO_PIVOT = 1e-12

"""
    derivativeEdges(model, partition, unknowns, functions, known, start; simValues) -> DerivativeGraph

For each derivative unknown the equations that can determine it: those reading it linearly (a
partial derivative that does not read it, not 0); an if-equation reading it as one with a
constant coefficient (its branches are not solved here). Not the derivative links, not another
kind of equation (a when-equation, an assert), not one that reads `homotopy`. A
coefficient that reads only parameters is evaluated with the values known before the
simulation (`known`): 0 or not finite is no edge (MSL MultiBody's axis `n = {0, 0, 1}`:
`n[1] * der(phi)`), an unknown value one through a coefficient that reads unknowns, tried by its
magnitude at the start values (`start`; 0 where it does not evaluate, or reads a variable
without a given start: an unknown's default start is not its value; 0 at given starts is no
edge, a division by 0 at the initialization). A
coefficient 0 by its form (`isZeroConstant`, in a form the folding misses: MultiBody's
`R.T[1,1] = from_Q(Q, angularVelocity2(Q, der(Q)))[1][1]` reads `der(Q)` only in the record's
other field) is no edge, nor a piecewise one 0 in a branch that reads unknowns (`isPiecewise`: MSL Media's
smooth state transition, 1 in one branch and 0 in another), nor one 0 or not finite with `simValues` (the
simulation code's values of the variables a function call defines, `functionDefinedValues`) for the
variables it reads: MSL Spice3's diodes without a junction capacitance, `icap = m_dCap * der(v)` with
`(cc, m_dCap) = diodeNoBypassCode(...)` 0, solved for der(v), divided by 0. `literalCoefficients` false: a coefficient
that reads only parameters stays an expression (its value still decides the edge), as the array form's, whose
coefficient differs per element (`solvedInArrays`). `shapes`: the shape table of the partition's unwritten equations
(an element view's regular bodies' rows): those by their shape (`shapeEdges!`, `byShape`), not written. The edges
on integers (`DerivativeGraph`): an unknown is a number, an edge holds no names.
"""
function derivativeEdges(model::IR.Model, partition::IR.Partition, unknowns::Set{Symbol},
                         functions::Dict{Symbol, IR.ModelicaFunction}, known::StartValues,
                         start::StartValues;
                         simValues::Dict{Symbol, Tuple{IR.Expression, Int}} = Dict{Symbol, Tuple{IR.Expression, Int}}(),
                         literalCoefficients::Bool = true,
                         shapes::Union{Nothing, EquationShapes} = nothing,
                         byShape::ShapeSolutions = ShapeSolutions())::DerivativeGraph
  local names::Vector{Symbol} = sort!(collect(unknowns))
  local ids::Dict{Symbol, Int} = Dict{Symbol, Int}(n => k for (k, n) in enumerate(names))
  local made::Vector{DerivativeEdge} = DerivativeEdge[]
  local reads::Vector{Int} = Int[]
  #= the unknowns an equation reads, in order (one vector for all equations, emptied) =#
  local row::Vector{Int} = Int[]
  local equations::Vector{IR.Equation} = partition.equations
  for i::Int in eachindex(equations)
    #= an unwritten equation by its shape; written where asking for its shape wrote it, or it cannot be read so =#
    if !isassigned(equations, i)
      local shape::EquationShape = shapeAt!(shapes::EquationShapes, equations, i)::EquationShape
      if !isassigned(equations, i)
        shapeEdges!(made, reads, i, shape, rowHead(shapes.sources[equations], i), names, ids, functions, model.variables,
                    known, start, simValues, literalCoefficients, shapes, byShape, row) && continue
        equationAt!(shapes, equations, i)
      end
    end
    local eq::IR.Equation = equations[i]
    #= a written scalar Real equation by its shape too: its class's partial derivatives, once a class =#
    if shapes !== nothing && eq isa IR.SCALAR_EQUATION
      local own::Union{Nothing, EquationShape} = shapeOf!(shapes, eq)
      own === nothing ||
        shapeEdges!(made, reads, i, own, (eq.ty, eq.source, eq.attributes), names, ids, functions, model.variables, known,
                    start, simValues, literalCoefficients, shapes, byShape, row) && continue
    end
    (isDerivativeLink(eq) || !(eq isa Union{IR.SCALAR_EQUATION, IR.IF_EQUATION}) || readsHomotopy(eq)) && continue
    empty!(row)
    IR.foreachExp(eq) do x::IR.Expression
      x isa IR.CREF || return nothing
      local u::Int = get(ids, x.cref.name, 0)
      (u == 0 || u in row) || push!(row, u)
      nothing
    end
    isempty(row) && continue
    local at::UnitRange{Int} = rowReads!(reads, row)
    for u::Int in row
      if !(eq isa IR.SCALAR_EQUATION)
        push!(made, DerivativeEdge(i, u, nothing, true, Inf, at))
        continue
      end
      local edge::Union{Nothing, DerivativeEdge} =
        derivativeEdgeOf(partialDerivative(eq, names[u], functions; derivativeCalls = true), names[u], model.variables,
                         known, start, simValues, literalCoefficients)
      edge === nothing || push!(made, placedEdge(edge, i, u, at))
    end
  end
  return DerivativeGraph(names, ids, made, reads, length(equations))
end

"The unknowns `row` an equation reads, sorted, onto `reads`: their range there."
function rowReads!(reads::Vector{Int}, row::Vector{Int})::UnitRange{Int}
  sort!(row)
  local from::Int = length(reads) + 1
  append!(reads, row)
  return from:length(reads)
end

"""
    derivativeEdgeOf(c, d, variables, known, start, simValues, literalCoefficients) -> Union{Nothing, DerivativeEdge}

The edge of the derivative unknown `d` to an equation, which reads it with the partial derivative `c` (`nothing`:
none), as `derivativeEdges` takes it, not placed (`placedEdge`); `nothing` for no edge.
"""
function derivativeEdgeOf(@nospecialize(c::Union{Nothing, IR.Expression}), d::Symbol,
                          variables::IR.VariableSet, known::StartValues, start::StartValues,
                          simValues::Dict{Symbol, Tuple{IR.Expression, Int}}, literalCoefficients::Bool)::Union{Nothing, DerivativeEdge}
  (c === nothing || isZeroConstant(c)) && return nothing
  #= linear in d: the coefficient does not read d =#
  IR.anyExp((x::IR.Expression) -> x isa IR.CREF && x.cref.name === d, c) && return nothing
  local value::Union{Nothing, Float64} = readsNoUnknown(c, variables) ? evaluate(c, known) : nothing
  (value !== nothing && (value == 0 || !isfinite(value))) && return nothing
  value === nothing || return DerivativeEdge(0, 0, literalCoefficients ? real(value) : c, true, Inf, 1:0)
  isPiecewise(c) && return nothing
  if !isempty(simValues)
    local withValues::IR.Expression = IR.mapExp((@nospecialize(x::IR.Expression)) -> withSimValue(x, simValues), c)
    local byValues::Union{Nothing, Float64} = readsNoUnknown(withValues, variables) ? evaluate(withValues, known) : nothing
    (byValues !== nothing && (byValues == 0 || !isfinite(byValues))) && return nothing
  end
  local atStart::Union{Nothing, Float64} = evaluate(c, start)
  local given::Bool = atStart !== nothing && isfinite(atStart) && readsGivenStarts(c, variables)
  (given && abs(atStart) <= ZERO_PIVOT) && return nothing
  return DerivativeEdge(0, 0, c, false, given ? abs(atStart) : 0.0, 1:0)
end

"The value of the reference `x` in `simValues` (`derivativeEdges`), where it has one; else `x`."
function withSimValue(@nospecialize(x::IR.Expression), simValues::Dict{Symbol, Tuple{IR.Expression, Int}})::IR.Expression
  x isa IR.CREF || return x
  local known::Union{Nothing, Tuple{IR.Expression, Int}} = get(simValues, x.cref.name, nothing)
  return known === nothing ? x : first(known)
end

"The first equation of the class `class`, with the type, source and attributes `head` (of a row of it)."
classEquation(class::ShapeClass, head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes})::IR.SCALAR_EQUATION =
  IR.SCALAR_EQUATION(class.lhs, class.rhs, head[1], head[2], head[3])

"The partial derivative of the first equation of `class` by its `k`-th reference (`partialDerivative`), made once (`ShapeSolutions`)."
function classCoefficient!(byShape::ShapeSolutions, class::ShapeClass, k::Int,
                           @nospecialize(head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes}),
                           functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.Expression}
  local key::Tuple{ShapeClass, Int} = (class, k)
  local kept::Union{Nothing, IR.Expression} = get(byShape.coefficients, key, nothing)
  (kept !== nothing || haskey(byShape.coefficients, key)) && return kept
  local c::Union{Nothing, IR.Expression} = partialDerivative(classEquation(class, head), class.names[k], functions; derivativeCalls = true)
  byShape.coefficients[key] = c
  return c
end

"""
    shapeEdges!(made, reads, i, shape, head, names, ids, functions, variables, known, start, simValues,
                literalCoefficients, shapes, byShape, row) -> Bool

The edges of the unwritten `i`-th equation, of the shape `shape` and the type, source and attributes `head`, onto
`made` (`derivativeEdges` by its shape): its class's partial derivatives (`classCoefficient!`) with its own names.
False where a reference of it has no reference to name it by (`referenceOf`): it is written then, and read as such.
"""
function shapeEdges!(made::Vector{DerivativeEdge}, reads::Vector{Int}, i::Int, shape::EquationShape,
                     @nospecialize(head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes}), names::Vector{Symbol},
                     ids::Dict{Symbol, Int}, functions::Dict{Symbol, IR.ModelicaFunction}, variables::IR.VariableSet,
                     known::StartValues, start::StartValues, simValues::Dict{Symbol, Tuple{IR.Expression, Int}},
                     literalCoefficients::Bool, shapes::EquationShapes, byShape::ShapeSolutions, row::Vector{Int})::Bool
  head[3].derivativeLink && return true
  local class::ShapeClass = shape.class
  local homotopy::Union{Nothing, Bool} = get(byShape.homotopy, class, nothing)
  if homotopy === nothing
    homotopy = readsHomotopy(classEquation(class, head))
    byShape.homotopy[class] = homotopy
  end
  homotopy && return true
  empty!(row)
  for n::Symbol in shape.names
    local u::Int = get(ids, n, 0)
    (u == 0 || u in row) || push!(row, u)
  end
  isempty(row) && return true
  for n::Symbol in shape.names
    (haskey(variables, n) || haskey(shapes.crefs, n)) || return false
  end
  local at::UnitRange{Int} = rowReads!(reads, row)
  for u::Int in row
    local d::Symbol = names[u]
    local k::Int = IR.shapePosition(shape.names, d)
    local key::Tuple{ShapeClass, Int} = (class, k)
    #= of a coefficient that reads no reference, the class's edge: the same at every row (kept: not walked again) =#
    local classEdge::Union{Nothing, DerivativeEdge} = get(byShape.edges, key, nothing)
    if classEdge === nothing && !haskey(byShape.edges, key)
      local c::Union{Nothing, IR.Expression} = classCoefficient!(byShape, class, k, head, functions)
      if c !== nothing && IR.anyExp((x::IR.Expression) -> x isa IR.CREF, c)
        local edge::Union{Nothing, DerivativeEdge} =
          derivativeEdgeOf(renamed(c, class.names, shape.names, shapes, variables), d, variables, known, start, simValues,
                           literalCoefficients)
        edge === nothing || push!(made, placedEdge(edge, i, u, at))
        continue
      end
      classEdge = derivativeEdgeOf(c, class.names[k], variables, known, start, simValues, literalCoefficients)
      byShape.edges[key] = classEdge
    end
    classEdge === nothing || push!(made, placedEdge(classEdge, i, u, at))
  end
  return true
end

"""
    matchedValue(equations, e, d, coefficient, literalCoefficients, shapes, byShape, variables, functions) -> DerivativeValue

The equation of the edge `e` solved for the derivative unknown `d` through `coefficient` of its coefficient
(`solvedValue`); one of a shape (`shapes`; unwritten or written) as its class's (`ShapeSolutions`) with its own names
(a `ShapedValue`, not written), where its coefficient is its class's (`coefficient` the identity, not a literal value
per row) and each of its names has a reference (`referenceOf`); else the equation, written, solved.
"""
function matchedValue(equations::Vector{IR.Equation}, e::DerivativeEdge, d::Symbol, coefficient::Function,
                      literalCoefficients::Bool, shapes::Union{Nothing, EquationShapes}, byShape::ShapeSolutions,
                      variables::IR.VariableSet, functions::Dict{Symbol, IR.ModelicaFunction})::DerivativeValue
  local j::Int = e.equation
  if shapes !== nothing && coefficient === identity && !(literalCoefficients && e.constant)
    local shape::Union{Nothing, EquationShape} = isassigned(equations, j) ? shapeOf!(shapes, equations[j]) : shapeAt!(shapes, equations, j)
    if shape !== nothing && all(n::Symbol -> haskey(variables, n) || haskey(shapes.crefs, n), shape.names)
      local class::ShapeClass = shape.class
      local k::Int = IR.shapePosition(shape.names, d)
      local key::Tuple{ShapeClass, Int} = (class, k)
      local value::Union{Nothing, ClassValue} = get(byShape.values, key, nothing)
      if value === nothing
        local head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes} =
          isassigned(equations, j) ? (equations[j].ty, equations[j].source, equations[j].attributes) :
          rowHead(shapes.sources[equations], j)
        value = ClassValue(solvedValue(classEquation(class, head), class.names[k],
                                       classCoefficient!(byShape, class, k, head, functions)::IR.Expression),
                           class.names, shapes, variables)
        byShape.values[key] = value
      end
      return ShapedValue(value, shape.names)
    end
  end
  return solvedValue(equationAt!(shapes, equations, j)::IR.SCALAR_EQUATION, d, coefficient(e.coefficient))
end

"""
    DerivativeMatching

A matching of `matchDerivatives`: by unknown its edge (an index into the graph's `edges`, 0: none), and the unknowns
in the order they were first matched (`order`: the matching's Dict of old was filled so, and the values are made in
its order; `coefficientParameter!` numbers its parameters by it).
"""
struct DerivativeMatching
  edgeOf::Vector{Int}
  order::Vector{Int}
end

"""
    matchDerivatives(g) -> DerivativeMatching

A matching of the derivative unknowns of the graph `g` to equations (each equation for one unknown): first over
the edges with constant coefficients, then augmented, so an equation is solved through a
coefficient that reads unknowns only for an unknown no constant one can determine, and only an
equation whose other derivative unknowns the first matching determined (not a block of
derivatives coupled through such coefficients: a quaternion's `w = angularVelocity2(Q, der(Q))`
divided one equation at a time by components that pass 0; such a block stays the solver's);
those tried by their magnitude at the start values, the largest first (pivoting). An unknown
with such a coefficient in more than one equation is not solved through any of them
(`pivotsMove`): which one is not 0 changes during the simulation (a mass that slides along a
turning axis, `T[2, i] * der(der(s))` in the three force equations, `T[2, :]` a row of a
rotation: every component passes 0); it stays an unknown of the solver's linear system. The unknowns in the order of
their numbers (their names').
"""
function matchDerivatives(g::DerivativeGraph)::DerivativeMatching
  local n::Int = length(g.names)
  local unknownOf::Vector{Int} = zeros(Int, g.equations)
  local matching::DerivativeMatching = DerivativeMatching(zeros(Int, n), Int[])
  local pivotsMove::BitVector = falses(n)
  for u::Int in 1:n
    local moving::Int = 0
    for k::Int in edgesOf(g, u)
      g.edges[k].constant || (moving += 1)
    end
    pivotsMove[u] = moving > 1
  end
  local determined::BitVector = falses(n)
  local search::AugmentingSearch = AugmentingSearch(zeros(Int, g.equations), 0, Tuple{Int, Int}[], Tuple{Int, Int}[])
  #= the equations a failed search visited lead to no free equation while the matching stays as it is: the next
     search keeps them visited (`fresh` false), a new stamp only after a search that changed the matching or when the
     allowed edges change (the second phase). F failed searches each walked the edges again (F * E). =#
  local fresh::Bool = true
  for u::Int in 1:n
    fresh = augmentDerivative!(u, g, unknownOf, matching, determined, pivotsMove, true, search; fresh)
  end
  for u::Int in 1:n
    determined[u] = matching.edgeOf[u] != 0
  end
  fresh = true
  for u::Int in 1:n
    matching.edgeOf[u] == 0 || continue
    fresh = augmentDerivative!(u, g, unknownOf, matching, determined, pivotsMove, false, search; fresh)
  end
  return matching
end

"""
The state of the augmenting path searches of a matching (`augmentDerivative!`), kept over them: the equations a
search visited (`visited[i] == stamp`; `stamp` a new number a search), its stack (unknown, next edge position) and
its path (unknown, edge).
"""
mutable struct AugmentingSearch
  const visited::Vector{Int}
  stamp::Int
  const stack::Vector{Tuple{Int, Int}}
  const path::Vector{Tuple{Int, Int}}
end

"Whether `matchDerivatives` may take the edge `e` of the unknown `u` (`augmentDerivative!`)."
function allowedEdge(g::DerivativeGraph, u::Int, e::DerivativeEdge, determined::BitVector, pivotsMove::BitVector,
                     constantOnly::Bool)::Bool
  e.constant && return true
  (constantOnly || pivotsMove[u]) && return false
  for v::Int in @view g.reads[e.reads]
    (v == e.unknown || determined[v]) || return false
  end
  return true
end

"""
    augmentDerivative!(u, g, unknownOf, matching, determined, pivotsMove, constantOnly, search) -> Bool

An augmenting path from the unknown `u` (depth first, with an explicit stack: alias chains can be
long), over constant edges only or over the edges `matchDerivatives` allows (of an unknown in
`pivotsMove` the constant ones); the matching (`unknownOf` by equation, `matching`) flipped along it. Whether one was
found. `fresh` false: the equations the last search visited stay visited (it failed, the matching and the allowed
edges are as they were: none of them leads to a free equation).
"""
function augmentDerivative!(u0::Int, g::DerivativeGraph, unknownOf::Vector{Int}, matching::DerivativeMatching,
                            determined::BitVector, pivotsMove::BitVector, constantOnly::Bool,
                            search::AugmentingSearch; fresh::Bool = true)::Bool
  fresh && (search.stamp += 1)
  local stamp::Int = search.stamp
  local visited::Vector{Int} = search.visited
  local stack::Vector{Tuple{Int, Int}} = search.stack
  local path::Vector{Tuple{Int, Int}} = search.path
  empty!(stack); empty!(path)
  push!(stack, (u0, 1))
  while !isempty(stack)
    local (u::Int, k::Int) = stack[end]
    local range::UnitRange{Int} = edgesOf(g, u)
    local advanced::Bool = false
    while k <= length(range)
      local index::Int = range[k]
      local e::DerivativeEdge = g.edges[index]
      k += 1
      (allowedEdge(g, u, e, determined, pivotsMove, constantOnly) && visited[e.equation] != stamp) || continue
      visited[e.equation] = stamp
      stack[end] = (u, k)
      push!(path, (u, index))
      local other::Int = unknownOf[e.equation]
      if other == 0
        for (v::Int, edge::Int) in path
          unknownOf[g.edges[edge].equation] = v
          matching.edgeOf[v] == 0 && push!(matching.order, v)
          matching.edgeOf[v] = edge
        end
        return true
      end
      push!(stack, (other, 1))
      advanced = true
      break
    end
    if !advanced
      pop!(stack)
      isempty(path) || pop!(path)
    end
  end
  return false
end

"""
    solvedValue(eq, d, coefficient) -> Expression

The equation `eq`, affine in `d` (its residual `r = c * d + r0`), solved for `d`: `-r0 / c`, by
a literal `c` as the product with its reciprocal (no integer division for the code generators'
symbolic arithmetic to make rationals of).
"""
function solvedValue(eq::IR.SCALAR_EQUATION, d::Symbol, @nospecialize(coefficient::IR.Expression))::IR.Expression
  local zero = x -> (x isa IR.CREF && x.cref.name === d) ? ZERO : x
  local r0 = minus(foldTree(IR.mapExp(zero, eq.lhs)), foldTree(IR.mapExp(zero, eq.rhs)))
  if isLiteral(coefficient)
    local k = 1.0 / literalValue(coefficient)
    return foldTree(k == -1.0 ? r0 : times(negate(r0), real(k)))
  end
  return foldTree(divide(negate(r0), coefficient))
end

"Above this many nodes a solved derivative's value is not substituted: it stays a reference (no copies of large expressions)."
const SUBSTITUTED_VALUE_NODE_LIMIT = 40

"""
    resolvedValues(values) -> Dict{Symbol, DerivativeValue}

Each solved derivative's value with the other solved derivatives it reads replaced by theirs, in
turn (in dependency order, no recursion: alias chains can be long): a value in variables that are
not solved derivatives. Derivatives that depend on each other in a cycle (`der(a) + der(b) = f`,
`der(a) - der(b) = g` solved one each), and those that read one, are not resolved: left out,
they stay unknowns. A value larger than `SUBSTITUTED_VALUE_NODE_LIMIT` nodes stays a reference
in the values that read it, as does one of `kept`. A value not written (`ShapedValue`) that no value is put into
stays so, its class's value folded (`foldedValue`).
"""
function resolvedValues(values::Dict{Symbol, <:DerivativeValue}; kept::Set{Symbol} = Set{Symbol}())::Dict{Symbol, DerivativeValue}
  local reads = Dict{Symbol, Set{Symbol}}()
  for (d, value) in values
    reads[d] = readsAmong(value, values)
  end
  local readers = Dict{Symbol, Vector{Symbol}}()
  for (d, r) in reads, x in r
    push!(get!(() -> Symbol[], readers, x), d)
  end
  local pending = Dict{Symbol, Int}(d => length(r) for (d, r) in reads)
  local ready = sort!([d for (d, n) in pending if n == 0])
  local resolved = Dict{Symbol, DerivativeValue}()
  while !isempty(ready)
    local d = popfirst!(ready)
    local value::DerivativeValue = values[d]
    if value isa ShapedValue && all(n::Symbol -> n in kept, reads[d])
      #= no value put into it: its class's value folded, not written =#
      resolved[d] = foldedValue(value)
    else
      resolved[d] = foldTree(IR.mapExp((@nospecialize(x::IR.Expression)) -> solvedInPlace(x, resolved, kept),
                                       valueExpression(value)))
    end
    for r in get(readers, d, NO_READERS)
      local left::Int = pending[r] - 1
      pending[r] = left
      left == 0 && push!(ready, r)
    end
  end
  return resolved
end

"The value in `values` of the reference `x` (`substitutable`), where it has one and is none of `kept`; else `x`."
function solvedInPlace(@nospecialize(x::IR.Expression), values::Dict{Symbol, DerivativeValue},
                       kept::Set{Symbol})::IR.Expression
  (x isa IR.CREF && !(x.cref.name in kept)) || return x
  local value::Union{Nothing, DerivativeValue} = get(values, x.cref.name, nothing)
  return value === nothing ? x : substitutable(x, value)
end

"No readers (`resolvedValues`); never changed."
const NO_READERS = Symbol[]

"`value` in the place of the reference `ref` where it is small enough to copy (`valueIsLarge`), else `ref`."
substitutable(ref::IR.CREF, @nospecialize(value::DerivativeValue))::IR.Expression =
  valueIsLarge(value) ? ref : valueExpression(value)

"""
    solveThroughSolved!(solved, equationOf, graph, partition, unknowns, functions, start)

Two derivative unknowns whose solved values read each other (a cycle `resolvedValues` would leave the solver's)
solved by substitution: the one whose equation, the other's value put in, reads neither the other nor another
unknown in a cycle, and is linear in it with a coefficient that does not vanish at the start values, solved from
that; the other's value then resolves. Then an unknown the matching left (an equation through a coefficient that
reads unknowns only once its other derivatives are determined by constant ones, `matchDerivatives`) the same way
from a free equation. MSL Media's lumped volumes with p and h the states (StateSelect.prefer): der(h) from the
specific internal energy reads der(p), der(p) from the density's derivative (`rho_ph_der`, linear in its derivative
inputs: `derivativeFunctionCall`) reads der(h); left the solver's, der(p) of R134a2's volumes jumped at the dew line
(rho_ph_der's two branches) and the steps fell to 1e-16. Not where a branch of the coefficient is 0
(`isPiecewise`), nor where it is 0 or does not evaluate at the start. Returns the unknowns so solved, each with
the unknowns whose values were put into its equation (their values as matched, `solved` at that time). `shapes`:
the shape table of the partition's unwritten equations (`derivativeEdges`): those read are written.
"""
function solveThroughSolved!(solved::Dict{Symbol, DerivativeValue}, equationOf::Dict{Symbol, Int},
                             graph::DerivativeGraph, partition::IR.Partition, unknowns::Set{Symbol},
                             functions::Dict{Symbol, IR.ModelicaFunction}, start::StartValues;
                             shapes::Union{Nothing, EquationShapes} = nothing)::Dict{Symbol, Set{Symbol}}
  local through::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  #= cycles of two; each value's reads once (`readsNow`), again after it is solved anew =#
  local readsNow::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  for a in sort!(collect(keys(solved)))
    local ra::Set{Symbol} = readsOnce!(readsNow, solved, unknowns, a)
    isempty(ra) && continue
    for b in sort!(collect(ra))
      (b !== a && haskey(solved, b) && a in readsOnce!(readsNow, solved, unknowns, b)) || continue
      local other::Set{Symbol} = Set{Symbol}((b,))
      local value::Union{Nothing, IR.Expression} =
        solvedWithValues(solved, equationAt!(shapes, partition.equations, equationOf[a]), a, other, unknowns,
                         functions, start)
      value === nothing && continue
      solved[a] = value
      delete!(readsNow, a)
      through[a] = other
      break
    end
  end
  #= unknowns left =#
  local used = Set{Int}(values(equationOf))
  for d in sort!([u for u in unknowns if !haskey(solved, u)])
    for k::Int in edgesOf(graph, graph.ids[d])
      local e::DerivativeEdge = graph.edges[k]
      (e.coefficient === nothing || e.equation in used) && continue
      local others::Vector{Symbol} = othersOf(graph, e)
      all(o -> haskey(solved, o), others) || continue
      local value::Union{Nothing, IR.Expression} =
        solvedWithValues(solved, equationAt!(shapes, partition.equations, e.equation), d, Set{Symbol}(others),
                         unknowns, functions, start)
      value === nothing && continue
      solved[d] = value
      through[d] = Set{Symbol}(others)
      equationOf[d] = e.equation
      push!(used, e.equation)
      break
    end
  end
  return through
end

"The names of `unknowns` the solved value of `u` reads (`readsAmong`), found once (`readsNow`)."
readsOnce!(readsNow::Dict{Symbol, Set{Symbol}}, solved::Dict{Symbol, DerivativeValue}, unknowns::Set{Symbol},
           u::Symbol)::Set{Symbol} =
  get!(() -> readsAmong(solved[u], unknowns), readsNow, u)

"""
    solvedWithValues(solved, eq, d, others, unknowns, functions, start) -> Union{Nothing, Expression}

The derivative unknown `d` from the equation `eq` with the values (`solved`) of `others` put in (`solveThroughSolved!`);
`nothing` where it reads one of `others` still, not `d`, or `d` not linearly with a coefficient not 0 at the start.
"""
function solvedWithValues(solved::Dict{Symbol, DerivativeValue}, @nospecialize(eq::IR.Equation), d::Symbol,
                          others::Set{Symbol}, unknowns::Set{Symbol}, functions::Dict{Symbol, IR.ModelicaFunction},
                          start::StartValues)::Union{Nothing, IR.Expression}
  eq isa IR.SCALAR_EQUATION || return nothing
  local insert = (@nospecialize(x::IR.Expression)) ->
                   (x isa IR.CREF && x.cref.name in others) ? valueExpression(solved[x.cref.name]) : x
  local substituted = IR.SCALAR_EQUATION(IR.mapExp(insert, eq.lhs), IR.mapExp(insert, eq.rhs), eq.ty, eq.source,
                                          eq.attributes)
  local reads = Set{Symbol}()
  IR.foreachExp(x -> (x isa IR.CREF && x.cref.name in unknowns && push!(reads, x.cref.name); nothing), substituted)
  (d in reads && !any(o -> o in reads, others)) || return nothing
  local c = partialDerivative(substituted, d, functions; derivativeCalls = true)
  (c === nothing || isZeroConstant(c) || isPiecewise(c)) && return nothing
  IR.anyExp((@nospecialize(x::IR.Expression)) -> x isa IR.CREF && x.cref.name === d, c) && return nothing
  local atStart = evaluate(c, start)
  (atStart !== nothing && isfinite(atStart) && abs(atStart) > ZERO_PIVOT) || return nothing
  return solvedValue(substituted, d, c)
end

"""
    solveDerivatives!(model, partition; known, literalCoefficients = true) -> Vector{Symbol}

The derivative unknowns of a reduced partition solved for and substituted: each assigned an
equation that determines it (`matchDerivatives`), that equation solved for it (`d = -r0 / c`,
through a coefficient that reads unknowns only where no constant one determines it: MSL Spice3's
diode, `icap = m_dCap * (der(pin) - der(n.v))`, is `der(pin) = icap / m_dCap + der(n.v)`), its
value substituted into the other equations (the state's link, `\$STATEDER.x = ...`, too). A
derivative then occurs only in its own equation and the code generators compute it from the
others: the unknowns an algebraic loop keeps are the model's (the diodes' `icap`, under the
integrator's error control), not the derivatives (left out of it). An unknown an if-equation
determines stays, so do derivatives in a cycle (`resolvedValues`). `known`: the simulation code's
values the plan was made with (`Plan`'s), of which those of variables a function call defines
evaluate the coefficients (`derivativeEdges`); `literalCoefficients` false: a coefficient of parameters stays an
expression (the array code's, whose parameters can be overridden), one more than a parameter or a literal a parameter
of its own (`coefficientParameter!`). The unknowns so solved for, in order.
"""
function solveDerivatives!(model::IR.Model, partition::IR.Partition;
                           known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
                           literalCoefficients::Bool = true)::Vector{Symbol}
  local made::Dict{String, IR.Expression} = Dict{String, IR.Expression}()
  local coefficient::Function = literalCoefficients ? identity : (c::IR.Expression) -> coefficientParameter!(model, c, made)
  local solution::Union{Nothing, DerivativeSolution} = derivativeSolution(model, partition; known, literalCoefficients, coefficient)
  return solution === nothing ? Symbol[] : substituteDerivatives!(partition, solution, model.variables)
end

"""
    coefficientParameter!(model, c, made) -> Expression

A derivative's coefficient `c` that reads only parameters (`readsNoUnknown`), solved through as an expression
(`literalCoefficients` false), as a parameter of its own whose binding it is (`\$DER_COEFFICIENT_k`, added to the
model's variables): the array code computes it once at each start, again where an override changes a parameter it
reads, not in each right-hand side (`sin(p) * der(x) = 1`: `1.0 / sin(p)`). A literal, a reference, their negation as
they are, and one that reads a parameter the initialization computes (fixed = false, through bindings too: a binding of
it is no parameter rule the array code takes). `made`: the ones made, by their text (one parameter for a coefficient
of several equations).
"""
function coefficientParameter!(model::IR.Model, c::IR.Expression, made::Dict{String, IR.Expression})::IR.Expression
  (isSimpleCoefficient(c) || (c isa IR.UNARY && c.op === IR.UMINUS && isSimpleCoefficient(c.exp))) && return c
  readsNoUnknown(c, model.variables) || return c
  readsFreeParameter(c, model.variables, Set{Symbol}()) && return c
  return get!(made, IR.toString(c)) do
    #= the names before are taken: those of `made` took the first free ones =#
    local k::Int = length(made) + 1
    while haskey(model.variables, Symbol("\$DER_COEFFICIENT_", k))
      k += 1
    end
    local cref::IR.ComponentRef = IR.ComponentRef(Symbol("\$DER_COEFFICIENT_", k), IR.T_REAL())
    push!(model.variables, IR.Variable(cref, IR.T_REAL(), IR.PARAMETER(), c, IR.NO_ATTRIBUTES, IR.NO_DIRECTION, true,
                                       IR.NOT_CONNECTOR, IR.NO_SOURCE, :solveDerivatives))
    IR.CREF(cref, IR.T_REAL())
  end
end

"Whether the coefficient `x` is a literal or a reference: no parameter made of it (`coefficientParameter!`)."
isSimpleCoefficient(x::IR.Expression)::Bool = isLiteral(x) || x isa Union{IR.CREF, IR.SUBSCRIPTED}

"""
Whether `e` reads a parameter with fixed = false (one the initialization computes), directly or through the bindings of
the parameters it reads (`seen`: those followed).
"""
function readsFreeParameter(e::IR.Expression, variables::IR.VariableSet, seen::Set{Symbol})::Bool
  return IR.anyExp(e) do x::IR.Expression
    (!(x isa IR.CREF) || x.cref.name in seen) && return false
    push!(seen, x.cref.name)
    local v::Union{Nothing, IR.Variable} = get(variables, x.cref.name, nothing)
    #= an element of an array parameter: the array's =#
    (v === nothing && !isempty(IR.subscripts(x.cref))) && (v = get(variables, IR.upToFirstSubscripted(x.cref).name, nothing))
    #= a whole record: its fields' =#
    (v === nothing && x.ty isa IR.T_RECORD) &&
      return any(f -> readsFreeParameter(fieldReference(x, f), variables, seen), (x.ty::IR.T_RECORD).fields)
    (v === nothing || !(v.kind isa IR.PARAMETER)) && return false
    local fixed::Union{Nothing, IR.Expression} = v.attributes.fixed
    (fixed !== nothing && !(fixed isa IR.BOOLEAN && fixed.value)) && return true
    return v.binding !== nothing && readsFreeParameter(v.binding, variables, seen)
  end
end

"The reference to the field `f` of the record `x`."
fieldReference(x::IR.CREF, f)::IR.CREF =
  IR.CREF(IR.ComponentRef(IR.CrefPart[x.cref.parts..., IR.CrefPart(f.name, IR.Subscript[], f.ty)]), f.ty)

"""
    DerivativeSolution(resolved, equationOf, through, solved)

What `solveDerivatives!` substitutes: each solved derivative unknown's value (`resolvedValues`), the equation it is
solved from (its index in the partition), and the unknowns `solveThroughSolved!` solved, or solved again, from an
equation with the values of others put in, each with those others. `solved`: the values before they were resolved,
for `withKept`. A value is an expression or, of a row read by its shape, not written (`ShapedValue`).
"""
struct DerivativeSolution
  resolved::Dict{Symbol, DerivativeValue}
  equationOf::Dict{Symbol, Int}
  through::Dict{Symbol, Set{Symbol}}
  solved::Dict{Symbol, DerivativeValue}
end

"""
    withKept(solution, kept) -> DerivativeSolution

`solution` with the derivatives `kept` defined by their equations but their values not put into the others' values
(`resolvedValues` with `kept`): what `substituteDerivatives!` with `kept` puts in. `solution` itself where `kept` is
empty.
"""
function withKept(solution::DerivativeSolution, kept::Set{Symbol})::DerivativeSolution
  isempty(kept) && return solution
  return DerivativeSolution(resolvedValues(solution.solved; kept), solution.equationOf, solution.through, solution.solved)
end

"""
    derivativeSolution(model, partition; known) -> Union{Nothing, DerivativeSolution}

The decisions of `solveDerivatives!` (the matching, the solved values, resolved), the partition not changed;
`nothing` where no derivative unknown is solved for. `literalCoefficients`: `derivativeEdges`'. `coefficient`: the
expression a matched equation is solved through for its coefficient (`solveDerivatives!`: `coefficientParameter!`).
`shapes`: the shape table of the partition's unwritten equations (an element view's: `solvedInArrays`), read by their
shapes (`derivativeEdges`, `matchedValue`), the few the solve reads written.
"""
function derivativeSolution(model::IR.Model, partition::IR.Partition;
                            known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
                            literalCoefficients::Bool = true,
                            coefficient::Function = identity,
                            shapes::Union{Nothing, EquationShapes} = nothing)::Union{Nothing, DerivativeSolution}
  local unknowns = Set{Symbol}(v.name for v in model.variables if isDerivativeUnknown(v))
  isempty(unknowns) && return nothing
  local functions = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  local parameters = StartValues(model.variables, model.functions; parametersOnly = true)
  local start = shapes === nothing ?
    StartValues(model.variables, model.functions; equations = vcat(partition.equations, partition.initialEquations)) :
    StartValues(model.variables, model.functions; rows = partition.equations, shapes, equations = partition.initialEquations)
  local byShape::ShapeSolutions = ShapeSolutions()
  local graph::DerivativeGraph = derivativeEdges(model, partition, unknowns, functions, parameters, start;
                                                 simValues = functionDefinedValues(partition, known; shapes), literalCoefficients,
                                                 shapes, byShape)
  local matching::DerivativeMatching = matchDerivatives(graph)
  #= the matched unknowns by name, in the order they were first matched: the values made in that Dict's order
     (`coefficientParameter!` numbers its parameters so) =#
  local matched::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for u::Int in matching.order
    matched[graph.names[u]] = matching.edgeOf[u]
  end
  local solved = Dict{Symbol, DerivativeValue}()
  local equationOf = Dict{Symbol, Int}()
  for (d::Symbol, k::Int) in matched
    local e::DerivativeEdge = graph.edges[k]
    e.coefficient === nothing && continue
    solved[d] = matchedValue(partition.equations, e, d, coefficient, literalCoefficients, shapes, byShape, model.variables, functions)
    equationOf[d] = e.equation
  end
  local through::Dict{Symbol, Set{Symbol}} =
    solveThroughSolved!(solved, equationOf, graph, partition, unknowns, functions, start; shapes)
  isempty(solved) && return nothing
  local resolved = resolvedValues(solved)
  isempty(resolved) && return nothing
  return DerivativeSolution(resolved, equationOf, through, solved)
end

"""
    substituteDerivatives!(partition, solution, variables) -> Vector{Symbol}

The solved derivatives of `solution` substituted into the partition: each one's equation `d = value` (`d` by its
reference in `variables`), its value in the other equations; the unknowns so solved for, in order. `shapes`: the
shape table of the partition's unwritten equations: one that reads no solved derivative stays unwritten (its
substitution changes nothing), a definition takes its row's source and attributes (`rowHead`). `kept`: derivatives
defined by their equations whose values are not put in (`withKept`; the array form's pieces, `arrayTemplates`).
"""
function substituteDerivatives!(partition::IR.Partition, solution::DerivativeSolution, variables::IR.VariableSet;
                                shapes::Union{Nothing, EquationShapes} = nothing,
                                substituted::BitVector = falses(0), kept::Set{Symbol} = Set{Symbol}())::Vector{Symbol}
  local definedValues::Dict{Symbol, DerivativeValue} = solution.resolved
  local definitions::Dict{Int, Symbol} = Dict{Int, Symbol}(solution.equationOf[d] => d for d in keys(definedValues))
  #= the values put into the other equations: all but the kept ones' =#
  local resolved::Dict{Symbol, DerivativeValue} =
    isempty(kept) ? definedValues : Dict{Symbol, DerivativeValue}(d => v for (d, v) in definedValues if !(d in kept))
  local substitute = (@nospecialize(x::IR.Expression)) -> solvedInPlace(x, resolved, kept)
  local equations::Vector{IR.Equation} = partition.equations
  local source::Union{Nothing, RowSource} = rowSource(shapes, equations)
  local rows::Union{Nothing, SubstitutedRows} = source === nothing ? nothing :
    SubstitutedRows(Vector{EquationShape}(undef, length(equations)), Dict{SubstitutionKey, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}(),
                    Dict{Symbol, Union{Nothing, EquationShape}}(), EquationShapes(),
                    IdDict{ClassValue, Union{Nothing, Tuple{EquationShape, Vector{Int}}}}(),
                    Int[], ShapeClass[], Symbol[], Int[], Symbol[Symbol("")])
  for i::Int in eachindex(equations)
    local d::Union{Nothing, Symbol} = get(definitions, i, nothing)
    #= whether the row's key is made (in the buffers of `rows`, `substitutionKey!`), and its class =#
    local keyed::Bool = false
    local keyClass::Union{Nothing, ShapeClass} = nothing
    if !isassigned(equations, i)
      local head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes} = rowHead(source::RowSource, i)
      if d !== nothing
        if head[1] isa IR.T_REAL
          (rows::SubstitutedRows).single[1] = d
          keyed = substitutionKey!(rows::SubstitutedRows, nothing, (rows::SubstitutedRows).single, d, definedValues, variables, shapes::EquationShapes, head)
        end
        (keyed && keptSubstituted!(rows::SubstitutedRows, nothing, i)) && (substituted[i] = true; continue)
        equations[i] = IR.SCALAR_EQUATION(IR.CREF(variables[d].cref, IR.T_REAL()), valueExpression(definedValues[d]), IR.T_REAL(), head[2], head[3])
        keyed && learnSubstituted!(rows::SubstitutedRows, nothing, equations[i], shapes::EquationShapes)
        continue
      end
      local shape::EquationShape = shapeAt!(shapes::EquationShapes, equations, i)::EquationShape
      if !isassigned(equations, i)
        if !any(n::Symbol -> haskey(resolved, n), shape.names)
          (rows::SubstitutedRows).shapes[i] = shape
          continue
        end
        keyClass = shape.class
        keyed = substitutionKey!(rows::SubstitutedRows, keyClass, shape.names, nothing, resolved, variables, shapes::EquationShapes, head)
        (keyed && keptSubstituted!(rows::SubstitutedRows, keyClass, i)) && (substituted[i] = true; continue)
      end
      equationAt!(shapes, equations, i)
    end
    local eq::IR.Equation = equations[i]
    equations[i] = d === nothing ? IR.mapEquation!(substitute, eq) :
      IR.SCALAR_EQUATION(IR.CREF(variables[d].cref, IR.T_REAL()), valueExpression(definedValues[d]), IR.T_REAL(), eq.source, eq.attributes)
    keyed && learnSubstituted!(rows::SubstitutedRows, keyClass, equations[i], shapes::EquationShapes)
  end
  #= the rows kept unwritten stood for by their substituted shapes (`DerivedRows`) =#
  rows === nothing || allWritten(equations) ||
    rowsOf!(shapes::EquationShapes, equations, DerivedRows(source::RowSource, (rows::SubstitutedRows).shapes, variables))
  return sort!(collect(keys(definedValues)))
end

"""
The key of a row's substituted shape (`substituteDerivatives!` by shape): the row's class (`nothing`: a definition
`d = value`), the class positions of its solved derivatives (a definition: none), the classes of their values (their
shapes in `SubstitutedRows.values`; a value too large to put in, `substitutable`, by its class too: it is so for the
class), and the pattern of equal names among the substituted row's names (`substitutedNames`: each name's first
position). Two rows of one key are one another renamed: the first written fixes the class.
"""
const SubstitutionKey = Tuple{Union{Nothing, ShapeClass}, Vector{Int}, Vector{ShapeClass}, Vector{Int}}

"""
    SubstitutedRows(shapes, classes, valueShapes, values)

The rows `substituteDerivatives!` keeps unwritten: by row its shape (`shapes`: substituted, or the row's own where it
reads no solved derivative), the class and the slots of each key (`SubstitutionKey`; `nothing`: its rows written),
the shapes of the solved derivatives' values (`valueShapes`, by name; `nothing`: none), in a table of their own
(`values`); of a value not written (`ShapedValue`) its class's shape and the positions of that shape's names among
the class's (`classValues`), so its own shape is those names of its row. MSL EngineV6: the final check wrote 1152
rows to put values in, one element at a time. `positions`, `keyClasses`, `pattern`, `list`: the key of the row at
hand and its substituted names (`substitutionKey!` fills them again at each row: a heated rod made ten small vectors
and tuples a row for them); `single`: the one name of a definition's row.
"""
struct SubstitutedRows
  shapes::Vector{EquationShape}
  classes::Dict{SubstitutionKey, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}
  valueShapes::Dict{Symbol, Union{Nothing, EquationShape}}
  values::EquationShapes
  classValues::IdDict{ClassValue, Union{Nothing, Tuple{EquationShape, Vector{Int}}}}
  positions::Vector{Int}
  keyClasses::Vector{ShapeClass}
  list::Vector{Symbol}
  pattern::Vector{Int}
  single::Vector{Symbol}
end

"The shape of the solved value of `n`, an expression (as the right side of `0 = value`), once; `nothing` for none."
function valueShape!(rows::SubstitutedRows, n::Symbol, @nospecialize(value::IR.Expression),
                     head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes})::Union{Nothing, EquationShape}
  local kept::Union{Nothing, EquationShape} = get(rows.valueShapes, n, nothing)
  (kept !== nothing || haskey(rows.valueShapes, n)) && return kept
  local shape::Union{Nothing, EquationShape} =
    shapeOf!(rows.values, IR.SCALAR_EQUATION(IR.REAL(0.0), value, IR.T_REAL(), head[2], head[3]))
  rows.valueShapes[n] = shape
  return shape
end

"""
The shape of the class value `c` (as the right side of `0 = value`) and the positions of that shape's names among
the class's (0: a name that is none of them), once a class (`SubstitutedRows.classValues`); `nothing` for none. A
row's value of the class (`ShapedValue`) has that shape's class and, as names, the row's at those positions.
"""
function classValueShape!(rows::SubstitutedRows, c::ClassValue,
                          head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes})::Union{Nothing, Tuple{EquationShape, Vector{Int}}}
  local kept::Union{Nothing, Tuple{EquationShape, Vector{Int}}} = get(rows.classValues, c, nothing)
  (kept !== nothing || haskey(rows.classValues, c)) && return kept
  local of::Union{Nothing, EquationShape} =
    shapeOf!(rows.values, IR.SCALAR_EQUATION(IR.REAL(0.0), c.value, IR.T_REAL(), head[2], head[3]))
  local found::Union{Nothing, Tuple{EquationShape, Vector{Int}}} =
    of === nothing ? nothing : (of, Int[IR.shapePosition(c.names, m) for m in of.names])
  rows.classValues[c] = found
  return found
end

"The names of the shaped value `v` in the order of its class's shape `found` (`classValueShape!`), onto `list`."
function appendValueNames!(list::Vector{Symbol}, found::Tuple{EquationShape, Vector{Int}}, v::ShapedValue)::Nothing
  local (shape::EquationShape, positions::Vector{Int}) = found
  for (t::Int, k::Int) in enumerate(positions)
    push!(list, k == 0 ? shape.names[t] : v.names[k])
  end
  return nothing
end

"""
    substitutionKey!(rows, class, names, d, resolved, variables, shapes, head) -> Bool

The key of a row of the class `class` and the names `names` with the solved derivatives' values put in (`d`: the
definition of `d` instead), into the buffers of `rows` (`positions`, `keyClasses`, `pattern`: with `class` its
`SubstitutionKey`), and the substituted row's names (`rows.list`): a name that is no solved derivative, then a
value's names where it is put in, its own where not (`substitutable`). A value not written by its class
(`classValueShape!`). False where a value has no shape or a name no reference to name it by (`referenceOf`): the row
is written.
"""
function substitutionKey!(rows::SubstitutedRows, class::Union{Nothing, ShapeClass}, names::Vector{Symbol},
                          d::Union{Nothing, Symbol}, resolved::Dict{Symbol, DerivativeValue}, variables::IR.VariableSet,
                          shapes::EquationShapes, head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes})::Bool
  local positions::Vector{Int} = empty!(rows.positions)
  local classes::Vector{ShapeClass} = empty!(rows.keyClasses)
  local list::Vector{Symbol} = empty!(rows.list)
  for (k::Int, n::Symbol) in enumerate(names)
    (haskey(variables, n) || haskey(shapes.crefs, n)) || return false
    local value::Union{Nothing, DerivativeValue} = get(resolved, n, nothing)
    if value === nothing
      push!(list, n)
      continue
    end
    #= a definition reads its value whole; another row the value put in where it is small enough =#
    if value isa ShapedValue
      local found::Union{Nothing, Tuple{EquationShape, Vector{Int}}} = classValueShape!(rows, value.class, head)
      found === nothing && return false
      push!(positions, k)
      push!(classes, found[1].class)
      if d !== nothing
        push!(list, n)
        appendValueNames!(list, found, value)
      elseif valueIsLarge(value)
        push!(list, n)
      else
        appendValueNames!(list, found, value)
      end
      continue
    end
    local shape::Union{Nothing, EquationShape} = valueShape!(rows, n, value::IR.Expression, head)
    shape === nothing && return false
    push!(positions, k)
    push!(classes, shape.class)
    if d !== nothing
      push!(list, n)
      append!(list, shape.names)
    elseif valueIsLarge(value)
      push!(list, n)
    else
      append!(list, shape.names)
    end
  end
  for n::Symbol in list
    (haskey(variables, n) || haskey(shapes.crefs, n)) || return false
  end
  local pattern::Vector{Int} = resize!(rows.pattern, length(list))
  for t::Int in eachindex(list)
    local first::Int = t
    for m::Int in 1:(t - 1)
      list[m] === list[t] && (first = m; break)
    end
    pattern[t] = first
  end
  return true
end

"""
    keptSubstituted!(rows, class, i) -> Bool

Whether the `i`-th row, of the key in the buffers of `rows` (`substitutionKey!`, with its class `class`), stays
unwritten: its key's class known, its shape that class with the row's own names in the class's order (by the key's
slots). False for a key not met yet (the row is written, `learnSubstituted!`) or one whose rows are written.
"""
function keptSubstituted!(rows::SubstitutedRows, class::Union{Nothing, ShapeClass}, i::Int)::Bool
  local found::Union{Nothing, Tuple{ShapeClass, Vector{Int}}} =
    get(rows.classes, (class, rows.positions, rows.keyClasses, rows.pattern), nothing)
  found === nothing && return false
  local (of::ShapeClass, slots::Vector{Int}) = found
  local own::Vector{Symbol} = Vector{Symbol}(undef, length(of.names))
  for (t::Int, n::Symbol) in enumerate(rows.list)
    own[slots[t]] = n
  end
  rows.shapes[i] = EquationShape(of, own, of.lhs, of.rhs)
  return true
end

"""
    learnSubstituted!(rows, class, eq, shapes)

The class of the key in the buffers of `rows` (`substitutionKey!`, with its class `class`) from its first row `eq`,
written with the values put in: its shape, and the position among the shape's names of each of the row's
substituted names (slots); kept under a copy of the key. A key whose written row does not name exactly those names
(one to one) has its rows written (`nothing`).
"""
function learnSubstituted!(rows::SubstitutedRows, class::Union{Nothing, ShapeClass}, @nospecialize(eq::IR.Equation),
                           shapes::EquationShapes)::Nothing
  haskey(rows.classes, (class, rows.positions, rows.keyClasses, rows.pattern)) && return nothing
  local key::SubstitutionKey = (class, copy(rows.positions), copy(rows.keyClasses), copy(rows.pattern))
  local shape::Union{Nothing, EquationShape} = shapeOf!(shapes, eq)
  if shape === nothing
    rows.classes[key] = nothing
    return nothing
  end
  local slots::Vector{Int} = Int[IR.shapePosition(shape.names, n) for n in rows.list]
  rows.classes[key] = (all(>(0), slots) && length(unique(slots)) == length(shape.names)) ? (shape.class, slots) : nothing
  return nothing
end
