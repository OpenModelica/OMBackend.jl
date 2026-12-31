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

#= The scalar equations of a model by shape. Author: John Tinnerholm

   The scalar equations of a model repeat: the elements of an array equation, the instances of a component. Two
   equations of one shape (`IR.sameShape`) are one another with their references renamed one to one, and what is found
   for one by looking at its form alone holds for the other, renamed: whether folding changes it, whether it has a
   der(), what it reads once its calls are inlined. `EquationShapes` keeps the shape of each equation it was asked for
   and, per shape, what the passes found; a pass asks for an equation's shape and does its work on the first of the
   shape only (MSL EngineV6: 10492 scalar equations of 210 shapes; a heated rod of 3200 cells: 6401 of 6). =#

"""
    ShapeClass(lhs, rhs, names)

A shape of scalar Real equations: the first one met, `lhs = rhs`, and its references `names` in the order met
(`IR.shapeHash`). What the passes found for the shape, each `nothing` until asked: `foldsAlone`, whether folding its
arithmetic leaves it as it is (`foldsAlone!`); `derivative`, whether it has a der() (`hasDerivative!`). `reads`: the
references it reads once its calls are inlined (the structure's `sharedReads!`), each by its position among the
equation's references and the text after that name; `readsKnown` once asked (`reads` nothing then: read one by one).
"""
mutable struct ShapeClass
  const lhs::IR.Expression
  const rhs::IR.Expression
  const names::Vector{Symbol}
  const indexed::IR.ShapeNames   # the names with their table, where they are many
  foldsAlone::Union{Nothing, Bool}
  derivative::Union{Nothing, Bool}
  reads::Union{Nothing, Vector{Tuple{Int, String}}}
  readsKnown::Bool
end

ShapeClass(lhs::IR.Expression, rhs::IR.Expression, indexed::IR.ShapeNames) =
  ShapeClass(lhs, rhs, indexed.list, indexed, nothing, nothing, nothing, false)
ShapeClass(lhs::IR.Expression, rhs::IR.Expression, names::Vector{Symbol}) = ShapeClass(lhs, rhs, IR.ShapeNames(names))

"""
    EquationShape(class, names, lhs, rhs)

An equation's shape: its class and its own references `names` (the k-th is the class's k-th renamed), of the sides
`lhs`, `rhs` it had when asked: an equation changed in place since has other sides, and its shape is taken again.
An object of its own (mutable, its fields constant): asked for through `Union{Nothing, EquationShape}` about 20 times
a row over the passes, an immutable one was boxed at each (a heated rod: 1.9 KB a cell).
"""
mutable struct EquationShape
  const class::ShapeClass
  const names::Vector{Symbol}
  const lhs::IR.Expression
  const rhs::IR.Expression
end

"""
    InlinedShape(same, lhs, rhs, names, references, from, parts)

The first equation of a shape class with its calls inlined (index reduction's `inlineEquation`), for the others of
the class: `same`, inlining leaves it as it is; else its sides, its references' `names`, the first node of each
(`references`), and what each is made of: the reference of the equation at the position `from`, with the parts
`parts` after its own (a field or an element of a record or array passed to a function; none: that reference
itself). Another equation of the class inlines to these sides with its own references in place (`inlinedByShape`):
inlining reads an equation's form, not its names (MSL EngineV6: 150 KB allocated to inline one side that calls a
MultiBody function, the result a few nodes).
"""
struct InlinedShape
  same::Bool
  lhs::IR.Expression
  rhs::IR.Expression
  names::Vector{Symbol}
  references::Vector{IR.Expression}
  from::Vector{Int}
  parts::Vector{Vector{IR.CrefPart}}
end

"""
    RowSource

What stands for the equations of a vector of equations that are not written (places of it not assigned): for the
`j`-th, its shape without the equation (`rowShape!`), the equation written (`writtenRow`), and its type, source and
attributes (`rowHead`). An equation of a for-equation's regular body is the body with its references mapped to the
elements its iteration reads (the index mapping of pseudo-array causalization: Abdelhak, Symbolic Methods for Systems
of Array-Based DAEs, 5.1.2): its shape and its references' names follow from the iteration without it, and a pass
that works per shape needs no more. The element view of an arrays-kept model is one (`IndexReduction.Scalarized`),
the rows a pass made of another's by shape another (`DerivedRows`).
"""
abstract type RowSource end

"""
    KeptFold

A fold of `withKnownValuesAndConstants` without values from elsewhere (`keep = true`): the variables it read, the
folded partition and the variables taken as constant. The next fold of the same equations that has no values from
elsewhere either takes it instead of folding again (MSL EngineV6: the known values' fold and the plan's, 36 MiB).
"""
const KeptFold = Tuple{IR.VariableSet, IR.Partition, Set{Symbol}}

"""
    EquationShapes()

The shapes of the equations asked for (`shapeOf!`): each equation's by its identity, the classes by their hash.
`sources`: what stands for the unwritten equations of a vector of equations (`RowSource`), by the vector (its
identity); `crefs`: the references of the names a pass made that no variable has yet (a derivative's,
`derivativeName!`), `derivatives`: a variable's derivative's name once made; `folded`: a fold of a vector of
equations kept for the next fold of it (`KeptFold`).
"""
struct EquationShapes
  ofEquation::IdDict{IR.Equation, EquationShape}
  byHash::Dict{UInt, Vector{ShapeClass}}
  sources::IdDict{Vector{IR.Equation}, RowSource}
  crefs::Dict{Symbol, IR.ComponentRef}
  derivatives::Dict{Symbol, Symbol}
  inlined::IdDict{ShapeClass, Union{Nothing, InlinedShape}}
  folded::IdDict{Vector{IR.Equation}, KeptFold}
end

EquationShapes() = EquationShapes(IdDict{IR.Equation, EquationShape}(), Dict{UInt, Vector{ShapeClass}}(),
                                  IdDict{Vector{IR.Equation}, RowSource}(), Dict{Symbol, IR.ComponentRef}(),
                                  Dict{Symbol, Symbol}(), IdDict{ShapeClass, Union{Nothing, InlinedShape}}(),
                                  IdDict{Vector{IR.Equation}, KeptFold}())

"The classes of `shapes`."
classesOf(shapes::EquationShapes)::Vector{ShapeClass} = ShapeClass[c for classes in values(shapes.byHash) for c in classes]

"""
    shapeOf!(shapes, eq) -> Union{Nothing, EquationShape}

The shape of the scalar Real equation `eq` (no tuple on its left): the one kept for it where its sides are those it
had then, else found (`IR.shapeHash`, `IR.sameShape` against the classes of its hash) and kept. `nothing` for another
kind of equation.
"""
function shapeOf!(shapes::EquationShapes, @nospecialize(eq::IR.Equation))::Union{Nothing, EquationShape}
  (eq isa IR.SCALAR_EQUATION && !(eq.lhs isa IR.TUPLE) && eq.ty isa IR.T_REAL) || return nothing
  local kept::Union{Nothing, EquationShape} = get(shapes.ofEquation, eq, nothing)
  (kept !== nothing && kept.lhs === eq.lhs && kept.rhs === eq.rhs) && return kept
  #= the names with their table (`IR.ShapeNames`): found in O(1) each, an equation of n references in O(n) =#
  local indexed::IR.ShapeNames = IR.ShapeNames()
  local h::UInt = IR.shapeHash(eq.rhs, IR.shapeHash(eq.lhs, zero(UInt), indexed), indexed)
  local names::Vector{Symbol} = indexed.list
  local classes::Vector{ShapeClass} = get!(() -> ShapeClass[], shapes.byHash, h)
  local class::Union{Nothing, ShapeClass} = nothing
  for c::ShapeClass in classes
    if IR.sameShape(c.lhs, eq.lhs, c.indexed, indexed) && IR.sameShape(c.rhs, eq.rhs, c.indexed, indexed)
      class = c
      break
    end
  end
  if class === nothing
    class = ShapeClass(eq.lhs, eq.rhs, indexed)
    push!(classes, class)
  end
  local shape::EquationShape = EquationShape(class, names, eq.lhs, eq.rhs)
  shapes.ofEquation[eq] = shape
  return shape
end

"The shape `shape` kept for `eq`, an equation of the sides `shape` is of (a copy that shares them)."
function keepShape!(shapes::EquationShapes, eq::IR.SCALAR_EQUATION, shape::EquationShape)::Nothing
  shapes.ofEquation[eq] = EquationShape(shape.class, shape.names, eq.lhs, eq.rhs)
  return nothing
end

"Whether folding the arithmetic of the class's equations (`foldScalar` of every node but a reference) leaves them as they are."
function foldsAlone!(class::ShapeClass)::Bool
  local known::Union{Nothing, Bool} = class.foldsAlone
  known === nothing || return known
  local fold::Function = (@nospecialize(x::IR.Expression)) -> x isa IR.CREF ? x : foldScalar(x)
  local alone::Bool = IR.mapExp(fold, class.lhs) === class.lhs && IR.mapExp(fold, class.rhs) === class.rhs
  class.foldsAlone = alone
  return alone
end

"Whether the class's equations have a der()."
function hasDerivative!(class::ShapeClass)::Bool
  local known::Union{Nothing, Bool} = class.derivative
  known === nothing || return known
  local isDer::Function = (x::IR.Expression) -> x isa IR.CALL && x.attributes.builtin && x.name === :der
  local has::Bool = IR.anyExp(isDer, class.lhs) || IR.anyExp(isDer, class.rhs)
  class.derivative = has
  return has
end

#= Rows not written =#

"""
    rowShape!(shapes, source, j) -> EquationShape

The shape of the `j`-th equation of what `source` stands for, without the equation.
"""
function rowShape! end

"""
    writtenRow(shapes, source, j) -> IR.SCALAR_EQUATION

The `j`-th equation of what `source` stands for, written: a new equation each time.
"""
function writtenRow end

"""
    rowHead(source, j) -> Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes}

The type, the source and the attributes of the `j`-th equation of what `source` stands for.
"""
function rowHead end

"What stands for the unwritten equations of `equations`; `nothing` for a vector with every equation written."
rowSource(shapes::EquationShapes, equations::Vector{IR.Equation})::Union{Nothing, RowSource} =
  get(shapes.sources, equations, nothing)
rowSource(::Nothing, ::Vector{IR.Equation})::Nothing = nothing

"`source` stands for the unwritten equations of `equations`."
function rowsOf!(shapes::EquationShapes, equations::Vector{IR.Equation}, source::RowSource)::Nothing
  shapes.sources[equations] = source
  return nothing
end

"""
    shapeAt!(shapes, equations, j) -> Union{Nothing, EquationShape}

The shape of the `j`-th of `equations` (`shapeOf!`); of one not written from what stands for it (`rowShape!`).
"""
function shapeAt!(shapes::EquationShapes, equations::Vector{IR.Equation}, j::Int)::Union{Nothing, EquationShape}
  isassigned(equations, j) && return shapeOf!(shapes, equations[j])
  return rowShape!(shapes, shapes.sources[equations], j)
end

"""
    equationAt!(shapes, equations, j) -> IR.Equation

The `j`-th of `equations`; one not written is written (`writtenRow`), kept there, and its shape with it.
"""
function equationAt!(shapes::EquationShapes, equations::Vector{IR.Equation}, j::Int)::IR.Equation
  isassigned(equations, j) && return equations[j]
  local source::RowSource = shapes.sources[equations]
  local shape::EquationShape = rowShape!(shapes, source, j)
  #= the shape may have written it (the first of its kind: `rowShape!` of an element view) =#
  isassigned(equations, j) && return equations[j]
  local made::IR.SCALAR_EQUATION = keptRow!(shapes, source, equations, j)::IR.SCALAR_EQUATION
  keepShape!(shapes, made, shape)
  return made
end

"The unwritten `j`-th of `equations`, which `source` stands for, written and kept there (`writtenRow`)."
function keptRow!(shapes::EquationShapes, source::RowSource, equations::Vector{IR.Equation}, j::Int)::IR.Equation
  equations[j] = writtenRow(shapes, source, j)
  return equations[j]
end
equationAt!(::Nothing, equations::Vector{IR.Equation}, j::Int)::IR.Equation = equations[j]

"Every equation of `equations` written (`equationAt!`): for a pass that reads each one."
function writeRows!(shapes::Union{Nothing, EquationShapes}, equations::Vector{IR.Equation})::Vector{IR.Equation}
  shapes === nothing && return equations
  haskey(shapes.sources, equations) || return equations
  for j::Int in eachindex(equations)
    isassigned(equations, j) || equationAt!(shapes, equations, j)
  end
  return equations
end

"Whether every equation of `equations` is written."
allWritten(equations::Vector{IR.Equation})::Bool = all(j::Int -> isassigned(equations, j), eachindex(equations))

"""
    DerivedRows(parent, shapes, variables)

The equations a pass made of those `parent` stands for, by shape (`RowSource`): the `j`-th has the shape `shapes[j]`
(its class's first equation with its own names: written by renaming that one, `renamed`), and the type, source and
attributes of the `parent`'s. `variables`: the model's, for the references of the names.
"""
struct DerivedRows <: RowSource
  parent::RowSource
  shapes::Vector{EquationShape}
  variables::IR.VariableSet
end

rowShape!(::EquationShapes, rows::DerivedRows, j::Int)::EquationShape = rows.shapes[j]
rowHead(rows::DerivedRows, j::Int)::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes} = rowHead(rows.parent, j)

function writtenRow(shapes::EquationShapes, rows::DerivedRows, j::Int)::IR.SCALAR_EQUATION
  local shape::EquationShape = rows.shapes[j]
  local class::ShapeClass = shape.class
  local (ty::IR.ModelicaType, source::IR.Source, attributes::IR.EquationAttributes) = rowHead(rows.parent, j)
  #= a reference that is no variable (a record passed whole) has no reference of its own to name it by: the node of
     the equation these rows were made of =#
  local nodes::Dict{Symbol, IR.CREF} =
    renamesUnknown(shape, shapes, rows.variables) ? firstNodes(writtenRow(shapes, rows.parent, j)) : NO_NODES
  return IR.SCALAR_EQUATION(renamed(class.lhs, class.names, shape.names, shapes, rows.variables, nodes),
                            renamed(class.rhs, class.names, shape.names, shapes, rows.variables, nodes), ty, source, attributes)
end

"Whether a name `shape` gives its class's first equation has no reference (`referenceOf`): no variable, none made by a pass."
function renamesUnknown(shape::EquationShape, shapes::EquationShapes, variables::IR.VariableSet)::Bool
  local own::Vector{Symbol} = shape.class.names
  for (k::Int, name::Symbol) in enumerate(shape.names)
    (name === own[k] || haskey(variables, name) || haskey(shapes.crefs, name)) || return true
  end
  return false
end

"The first node of each name `eq` reads."
function firstNodes(eq::IR.SCALAR_EQUATION)::Dict{Symbol, IR.CREF}
  local nodes::Dict{Symbol, IR.CREF} = Dict{Symbol, IR.CREF}()
  local keep = (@nospecialize(x::IR.Expression)) -> (x isa IR.CREF && get!(nodes, x.cref.name, x); nothing)
  IR.foreachExp(keep, eq.lhs)
  IR.foreachExp(keep, eq.rhs)
  return nodes
end

"The reference of the variable `name`: the model's, or the one a pass made for a name no variable has (`EquationShapes.crefs`)."
function referenceOf(name::Symbol, shapes::EquationShapes, variables::IR.VariableSet)::IR.ComponentRef
  local v::Union{Nothing, IR.Variable} = get(variables, name, nothing)
  return v === nothing ? shapes.crefs[name] : v.cref
end

"""
    renamed(e, from, to, shapes, variables) -> IR.Expression

`e` with each reference named the k-th of `from` named the k-th of `to` (the references of `variables`,
`referenceOf`; of a name in `nodes`, that node): an equation of a shape from its class's first one.
"""
function renamed(e::IR.Expression, from::Vector{Symbol}, to::Vector{Symbol}, shapes::EquationShapes,
                 variables::IR.VariableSet, nodes::Dict{Symbol, IR.CREF} = NO_NODES)::IR.Expression
  local rename::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return x
    local k::Int = IR.shapePosition(from, x.cref.name)
    (k == 0 || from[k] === to[k]) && return x
    local own::Union{Nothing, IR.CREF} = get(nodes, to[k], nothing)
    return own === nothing ? IR.CREF(referenceOf(to[k], shapes, variables), x.ty) : own
  end
  return IR.mapExp(rename, e)
end

"No reference nodes (`renamed`); never changed."
const NO_NODES = Dict{Symbol, IR.CREF}()

"""
    derivativeName!(shapes, name, variables) -> Symbol

The name of the derivative variable of `name` (`IR.derivativeCref` of its reference), made once and kept with its
reference (`EquationShapes.derivatives`, `crefs`).
"""
function derivativeName!(shapes::EquationShapes, name::Symbol, variables::IR.VariableSet)::Symbol
  local known::Union{Nothing, Symbol} = get(shapes.derivatives, name, nothing)
  known === nothing || return known
  local cref::IR.ComponentRef = IR.derivativeCref(referenceOf(name, shapes, variables))
  shapes.derivatives[name] = cref.name
  haskey(variables, cref.name) || (shapes.crefs[cref.name] = cref)
  return cref.name
end
