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

#= The forms omc's vectorized model of an array of components (its arrays kept) has that name no element of the array:
   an if-equation's condition written as the array of all the components' values, a variable's value filled with an
   expression of one component's iterator. Resolved before the other passes and before the backend's scalarization. =#

"""
    elementsOfComponentArrays!(model) -> Model

The conditions of if-equations over an array of components as the component's element (`subscriptConditions!`), the
variables' values that fill an array with an expression of the components' iterators as the array over those
iterators (`constructedFills!`), and the subscripts of a component's equation as that component's
(`elementIndices!`).
"""
elementsOfComponentArrays!(model::IR.Model)::IR.Model = elementIndices!(constructedFills!(subscriptConditions!(model)))

"""
    subscriptConditions!(model) -> Model

Each if-equation condition that is a Boolean array, in the for-equations a frontend makes of an array of components
(their iterators `\$i1`, `\$i2`, ...), as its element at those iterators. omc with its arrays kept writes the
if-equation of a component of an array once, in a for-equation over the array, and a condition that is a constant or a
parameter of the component as the array of all the components' values: MSL Fluid's `pipe.mediums[\$i1]` have
`if {true, true} then mediums[\$i1].X[1] = ...`, CCCV_Stack's 3 x 2 cells `if {{false, false}, ...} then`. The array
has the for-equations' sizes, the outermost first; one of other sizes is left as it is. An array of equal literals is
that literal, which `foldConstantConditions!` resolves.
"""
function subscriptConditions!(model::IR.Model)::IR.Model
  for p::IR.Partition in model.continuous, equations::Vector{IR.Equation} in (p.equations, p.initialEquations)
    foreach((eq::IR.Equation) -> _subscriptConditions!(eq, IR.Iterator[]), equations)
  end
  return model
end

"`subscriptConditions!` of `eq` in for-equations of the frontend's iterators `iterators`, the outermost first."
function _subscriptConditions!(@nospecialize(eq::IR.Equation), iterators::Vector{IR.Iterator})::Nothing
  if eq isa IR.FOR_EQUATION
    local inner::Vector{IR.Iterator} =
      startswith(String(eq.iterator.name), "\$i") ? IR.Iterator[iterators; eq.iterator] : iterators
    foreach((b::IR.Equation) -> _subscriptConditions!(b, inner), eq.body)
  elseif eq isa IR.IF_EQUATION
    if !isempty(iterators)
      map!((b::IR.EquationBranch) -> IR.EquationBranch(_conditionElement(b.condition, iterators), b.equations),
           eq.branches, eq.branches)
    end
    for b::IR.EquationBranch in eq.branches, x::IR.Equation in b.equations
      _subscriptConditions!(x, iterators)
    end
    foreach((x::IR.Equation) -> _subscriptConditions!(x, iterators), eq.elseEquations)
  end
  return nothing
end

"The condition `e` at the outermost of `iterators` where it is a Boolean array of their ranges' sizes (1 to n); else `e`."
function _conditionElement(@nospecialize(e::IR.Expression), iterators::Vector{IR.Iterator})::IR.Expression
  local ty::IR.ModelicaType = IR.typeOf(e)
  (ty isa IR.T_ARRAY && ty.elementType isa IR.T_BOOLEAN && length(ty.dimensions) <= length(iterators)) || return e
  for (k::Int, d::IR.Dimension) in enumerate(ty.dimensions)
    local n::Union{Nothing, Int} = IR.dimensionSize(d)
    (n !== nothing && rangeValues(iterators[k].range) == 1:n) || return e
  end
  local uniform::Union{Nothing, IR.BOOLEAN} = e isa IR.ARRAY ? _uniformLiteral(e) : nothing
  uniform === nothing || return uniform
  local subscripts::Vector{IR.Subscript} =
    IR.Subscript[IR.INDEX(IR.CREF(IR.ComponentRef(IR.CrefPart[IR.CrefPart(iterators[k].name, IR.Subscript[], IR.T_INTEGER())]),
                                  IR.T_INTEGER())) for k in eachindex(ty.dimensions)]
  return Evaluation.selectElement(e, subscripts, ty.elementType)
end

"The Boolean literal every element of the array literal `e` is (nested ones' too), or `nothing`."
function _uniformLiteral(e::IR.ARRAY)::Union{Nothing, IR.BOOLEAN}
  local found::Union{Nothing, IR.BOOLEAN} = nothing
  for x::IR.Expression in e.elements
    local value::Union{Nothing, IR.BOOLEAN} = x isa IR.ARRAY ? _uniformLiteral(x) : x isa IR.BOOLEAN ? x : nothing
    (value === nothing || (found !== nothing && found.value != value.value)) && return nothing
    found = value
  end
  return found
end

"""
    constructedFills!(model) -> Model

Each binding and start, min, max and nominal value `fill(x, n, ...)` of a variable whose `x` reads iterators no
expression binds (omc's `\$mediums1` of the component array `mediums`), as many as the sizes: the array constructor
over them, `{x for \$mediums1 in 1:n}`. MSL IncompressibleFluidNetwork's
`pipe1.mediums.T_degC = fill(to_degC(pipe1.mediums[\$mediums1].T), 2)`. The iterators in the order `x` names them are
the dimensions in theirs (`a[\$a1].b[\$b1]`), so the constructor has them reversed (MLS 10.4.1.2). Another fill is left.
"""
function constructedFills!(model::IR.Model)::IR.Model
  for v::IR.Variable in model.variables
    v.binding === nothing || (v.binding = _constructedFill(v.binding))
    local a::IR.VariableAttributes = v.attributes
    local of::Function = (e::Union{Nothing, IR.Expression}) -> e === nothing ? nothing : _constructedFill(e)
    any((e::Union{Nothing, IR.Expression}) -> of(e) !== e, (a.start, a.nominal, a.min, a.max)) || continue
    v.attributes = IR.VariableAttributes(of(a.start), a.fixed, of(a.nominal), of(a.min), of(a.max), a.unit,
                                         a.displayUnit, a.quantity, a.stateSelect)
  end
  return model
end

"`constructedFills!` of one value."
function _constructedFill(@nospecialize(e::IR.Expression))::IR.Expression
  (IR.isBuiltinCall(e, :fill) && e.ty isa IR.T_ARRAY && length(e.arguments) >= 2) || return e
  local free::Vector{Symbol} = _freeComponentIterators(e.arguments[1])
  length(free) == length(e.arguments) - 1 || return e
  local iterators::Vector{IR.Iterator} =
    IR.Iterator[IR.Iterator(name, IR.RANGE(IR.INTEGER(1), nothing, e.arguments[k + 1],
                                           IR.T_ARRAY(IR.T_INTEGER(), IR.Dimension[e.ty.dimensions[k]])))
                for (k::Int, name::Symbol) in enumerate(free)]
  return IR.ARRAY_CONSTRUCTOR(e.arguments[1], reverse!(iterators), e.ty)
end

"The generated iterators (`\$name`) `e` reads and does not bind, each once, in the order it reads them."
function _freeComponentIterators(@nospecialize(e::IR.Expression))::Vector{Symbol}
  local read::Vector{Symbol} = Symbol[]
  local bound::Set{Symbol} = Set{Symbol}()
  IR.foreachExp(e) do @nospecialize(x::IR.Expression)
    if x isa IR.CREF && length(x.cref.parts) == 1 && !IR.hasSubscripts(x.cref) && startswith(String(x.cref.name), "\$")
      x.cref.name in read || push!(read, x.cref.name)
    elseif x isa Union{IR.ARRAY_CONSTRUCTOR, IR.REDUCTION}
      foreach((i::IR.Iterator) -> push!(bound, i.name), x.iterators)
    end
    nothing
  end
  return filter!((name::Symbol) -> !(name in bound), read)
end

"""
    elementIndices!(model) -> Model

Each scalar equation of one component's variable in an array of components, `c.y[k] = ...`, whose other side has a
subscript that reads variables of all the components: of component k. omc gives a declaration's equation of a
component in an array as the equations of its elements, the references in its subscripts left without the element
(MSL Digital Counter's flip-flops: `FF.Not1.auxiliary[2] = {...}[FF.Not1.x]`,
`FF.RS2.TD1.x_delayed[2] = {...}[integer(delay(FF.RS2.TD1.xr, FF.RS2.TD1.delayTime))]`).
"""
function elementIndices!(model::IR.Model)::IR.Model
  for p::IR.Partition in model.continuous, equations::Vector{IR.Equation} in (p.equations, p.initialEquations)
    for (i::Int, eq::IR.Equation) in enumerate(equations)
      (eq isa IR.SCALAR_EQUATION && _isComponentElement(eq.lhs)) || continue
      local element::IR.SUBSCRIPTED = eq.lhs::IR.SUBSCRIPTED
      local rhs::IR.Expression = IR.mapExp((@nospecialize(x::IR.Expression)) -> _subscriptsOfComponent(x, element), eq.rhs)
      rhs === eq.rhs || (equations[i] = IR.SCALAR_EQUATION(eq.lhs, rhs, eq.ty, eq.source, eq.attributes))
    end
  end
  return model
end

"""
Whether `e` is the element at literal subscripts of a scalar variable of an array of components (`FF.Not1.x[2]`, FF
the array, one subscript per dimension of the component arrays).
"""
function _isComponentElement(@nospecialize(e::IR.Expression))::Bool
  (e isa IR.SUBSCRIPTED && e.exp isa IR.CREF && IR.literalIndices(e.subscripts) !== nothing) || return false
  local parts::Vector{IR.CrefPart} = e.exp.cref.parts
  return !IR.hasSubscripts(e.exp.cref) && !(parts[end].ty isa IR.T_ARRAY) &&
         sum((p.ty isa IR.T_ARRAY ? length(p.ty.dimensions) : 0 for p in parts); init = 0) == length(e.subscripts)
end

"`x[i]` with the references in its subscripts to variables of `element`'s array of components as that component's."
function _subscriptsOfComponent(@nospecialize(x::IR.Expression), element::IR.SUBSCRIPTED)::IR.Expression
  x isa IR.SUBSCRIPTED || return x
  local of::Function = (@nospecialize(e::IR.Expression)) -> e isa IR.CREF ? _referenceOfComponent(e, element) : e
  local subscripts::Vector{IR.Subscript} =
    IR.Subscript[s isa IR.INDEX ? IR.INDEX(IR.mapExp(of, s.exp)) : s for s in x.subscripts]
  return all((a, b)::Tuple -> a == b, zip(subscripts, x.subscripts)) ? x : IR.SUBSCRIPTED(x.exp, subscripts, x.ty)
end

"""
The reference `e` with `element`'s subscripts at the component arrays the two have in common (`FF.RS2.TD1.xr` of
`FF.RS2.TD1.x_delayed[2]`: `FF[2].RS2.TD1.xr`); as it is where it is no variable of the same components.
"""
function _referenceOfComponent(e::IR.CREF, element::IR.SUBSCRIPTED)::IR.CREF
  local own::Vector{IR.CrefPart} = (element.exp::IR.CREF).cref.parts
  local parts::Vector{IR.CrefPart} = copy(e.cref.parts)
  local last::Int = findlast((p::IR.CrefPart) -> p.ty isa IR.T_ARRAY, own)::Int
  length(parts) > last || return e
  local next::Int = 0
  for k::Int in 1:last
    parts[k].name === own[k].name || return e
    own[k].ty isa IR.T_ARRAY || continue
    isempty(parts[k].subscripts) || return e
    local n::Int = length((own[k].ty::IR.T_ARRAY).dimensions)
    parts[k] = IR.CrefPart(parts[k].name, element.subscripts[(next + 1):(next + n)], parts[k].ty)
    next += n
  end
  return IR.CREF(IR.ComponentRef(parts), e.ty)
end
