#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2026, Open Source Modelica Consortium (OSMC),
* c/o Linköpings universitet, Department of Computer and Information Science,
* SE-58183 Linköping, Sweden.
*
* All rights reserved.
*
* THIS PROGRAM IS PROVIDED UNDER THE TERMS OF GPL VERSION 3 LICENSE OR
* THIS OSMC PUBLIC LICENSE (OSMC-PL) VERSION 1.2.
* ANY USE, REPRODUCTION OR DISTRIBUTION OF THIS PROGRAM CONSTITUTES
* RECIPIENT'S ACCEPTANCE OF THE OSMC PUBLIC LICENSE OR THE GPL VERSION 3,
* ACCORDING TO RECIPIENTS CHOICE.
*
* The OpenModelica software and the Open Source Modelica
* Consortium (OSMC) Public License (OSMC-PL) are obtained
* from OSMC, either from the above address,
* from the URLs: http:www.ida.liu.se/projects/OpenModelica or
* http:www.openmodelica.org, and in the OpenModelica distribution.
* GNU version 3 is obtained from: http:www.gnu.org/copyleft/gpl.html.
*
* This program is distributed WITHOUT ANY WARRANTY; without
* even the implied warranty of  MERCHANTABILITY or FITNESS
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
  foldsAlone::Union{Nothing, Bool}
  derivative::Union{Nothing, Bool}
  reads::Union{Nothing, Vector{Tuple{Int, String}}}
  readsKnown::Bool
end

ShapeClass(lhs::IR.Expression, rhs::IR.Expression, names::Vector{Symbol}) =
  ShapeClass(lhs, rhs, names, nothing, nothing, nothing, false)

"""
    EquationShape(class, names, lhs, rhs)

An equation's shape: its class and its own references `names` (the k-th is the class's k-th renamed), of the sides
`lhs`, `rhs` it had when asked: an equation changed in place since has other sides, and its shape is taken again.
"""
struct EquationShape
  class::ShapeClass
  names::Vector{Symbol}
  lhs::IR.Expression
  rhs::IR.Expression
end

"""
    EquationShapes()

The shapes of the equations asked for (`shapeOf!`): each equation's by its identity, the classes by their hash.
"""
struct EquationShapes
  ofEquation::IdDict{IR.Equation, EquationShape}
  byHash::Dict{UInt, Vector{ShapeClass}}
end

EquationShapes() = EquationShapes(IdDict{IR.Equation, EquationShape}(), Dict{UInt, Vector{ShapeClass}}())

"The classes of `shapes`."
classesOf(shapes::EquationShapes)::Vector{ShapeClass} = reduce(vcat, values(shapes.byHash); init = ShapeClass[])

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
  local names::Vector{Symbol} = Symbol[]
  local h::UInt = IR.shapeHash(eq.rhs, IR.shapeHash(eq.lhs, zero(UInt), names), names)
  local classes::Vector{ShapeClass} = get!(() -> ShapeClass[], shapes.byHash, h)
  local class::Union{Nothing, ShapeClass} = nothing
  for c::ShapeClass in classes
    if IR.sameShape(c.lhs, eq.lhs, c.names, names) && IR.sameShape(c.rhs, eq.rhs, c.names, names)
      class = c
      break
    end
  end
  if class === nothing
    class = ShapeClass(eq.lhs, eq.rhs, names)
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
