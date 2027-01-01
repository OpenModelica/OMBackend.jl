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

#= The elements and fields of OMJLIR expressions: an element or a field picked from a record, an
   array literal or a built-in's result (`selectElement`), a subscripted expression where it cannot
   be; the references to an array's elements; the shape of an expression; arrays of zeros. =#

function zeroArray(sizes::Vector{Int}, element::IR.ModelicaType)::IR.Expression
  isempty(sizes) && return ZERO
  local inner = sizes[2:end]
  local ty = IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(n) for n in sizes])
  return IR.ARRAY(IR.Expression[zeroArray(inner, element) for _ in 1:sizes[1]], ty)
end

"The sizes of the dimensions `dims`; `nothing` where one is not known."
function literalSizes(dims::Vector{IR.Dimension})::Union{Nothing, Vector{Int}}
  local sizes::Vector{Int} = Vector{Int}(undef, length(dims))
  for (k::Int, d::IR.Dimension) in enumerate(dims)
    local n::Union{Nothing, Int} = IR.dimensionSize(d)
    n === nothing && return nothing
    sizes[k] = n
  end
  return sizes
end

"""
    shapeOf(e) -> Union{Nothing, Vector{Int}}

The dimensions of `e` from its operands where its type does not give them (an inlined body's
types are its function's, `Real[size(e, 1), 1]`): an array literal's, a reference's, an
element-wise operation's, a matrix product's, promote's, transpose's, identity's; `Int[]` for a
scalar; `nothing` where not known.
"""
function shapeOf(@nospecialize(e::IR.Expression))::Union{Nothing, Vector{Int}}
  local ty = IR.typeOf(e)
  ty isa IR.T_ARRAY || return Int[]
  local typed::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(ty))
  typed === nothing || return typed
  if e isa IR.ARRAY
    isempty(e.elements) && return nothing
    local inner = shapeOf(e.elements[1])
    return inner === nothing ? nothing : vcat(length(e.elements), inner)
  elseif e isa IR.BINARY
    local (a, b) = (shapeOf(e.exp1), shapeOf(e.exp2))
    (a === nothing || b === nothing) && return nothing
    e.op === IR.MATRIX_PRODUCT && return (length(a) == 2 && length(b) == 2) ? [a[1], b[2]] : nothing
    e.op === IR.MUL_MATRIX_VECTOR && return length(a) == 2 ? [a[1]] : nothing
    e.op === IR.MUL_VECTOR_MATRIX && return length(b) == 2 ? [b[2]] : nothing
    return isempty(a) ? b : a
  elseif e isa IR.UNARY
    return shapeOf(e.exp)
  elseif e isa IR.CALL && e.attributes.builtin
    local args = e.arguments
    if e.name === :promote && length(args) == 2 && args[2] isa IR.INTEGER
      local a = shapeOf(args[1])
      a === nothing && return nothing
      return vcat(a, ones(Int, max(0, args[2].value - length(a))))
    elseif e.name === :transpose && length(args) == 1
      local a = shapeOf(args[1])
      return (a === nothing || length(a) != 2) ? nothing : [a[2], a[1]]
    elseif e.name === :identity && length(args) == 1 && args[1] isa IR.INTEGER
      return [args[1].value, args[1].value]
    elseif e.name in (:skew,)
      return [3, 3]
    end
  end
  return nothing
end

"""
    zeroOf(e) -> Union{Nothing, Expression}

The zero of `e`'s shape (`shapeOf`): `0.0` or an array of zeros; `nothing` where the shape is
not known (the caller keeps its expression).
"""
function zeroOf(e::IR.Expression)::Union{Nothing, IR.Expression}
  local shape = shapeOf(e)
  shape === nothing && return nothing
  return zeroArray(shape, IR.T_REAL())
end

"The subscripts `own` with each whole dimension replaced by the next of `subscripts` (as many as `own` has whole ones)."
function fillWhole(own::Vector{IR.Subscript}, subscripts::Vector{IR.Subscript})::Vector{IR.Subscript}
  local out::Vector{IR.Subscript} = Vector{IR.Subscript}(undef, length(own))
  local next::Int = 0
  for k in eachindex(own)
    local s::IR.Subscript = own[k]
    out[k] = s isa IR.WHOLE ? subscripts[next += 1] : s
  end
  return out
end

"""
    selectElement(e, subscripts, ty) -> Expression

`e[subscripts]`, picked where `e` is a record or an array literal and the subscripts are
literals (the frontend reads a field of a record-valued call by its position, `f(x)[1]`; the
derivative of the call is a record literal); a subscripted expression otherwise. Subscripts of a
subscripted expression's whole dimensions take their places (`fire[ka + 1, :][k]` is `fire[ka + 1, k]`,
of any element type: a row of SVPWM's constant Boolean table by a discrete index; left nested, the
generated lookup of the row was one term and its second element out of bounds).
"""
function selectElement(@nospecialize(e::IR.Expression), subscripts::Vector{IR.Subscript},
                       @nospecialize(ty::IR.ModelicaType))::IR.Expression
  isempty(subscripts) && return e
  if e isa IR.SUBSCRIPTED && count(s -> s isa IR.WHOLE, e.subscripts) == length(subscripts) &&
     all(s -> s isa Union{IR.INDEX, IR.WHOLE}, e.subscripts) && all(s -> s isa IR.INDEX, subscripts)
    return selectElement(e.exp, fillWhole(e.subscripts, subscripts), ty)
  end
  #= a reference of whole dimensions in its last part, the same (`val[idx, :][1]` is `val[idx, 1]`, as the frontend's
     scalarization writes it: a row of a parameter table by a discrete index, CDL's TimeTable; left subscripted, the
     scalar model read the array `val`, which it has as elements only: UndefVarError) =#
  if e isa IR.CREF && !isempty(e.cref.parts)
    local last::IR.CrefPart = e.cref.parts[end]
    if count(s -> s isa IR.WHOLE, last.subscripts) == length(subscripts) &&
       all(s -> s isa Union{IR.INDEX, IR.WHOLE}, last.subscripts) && all(s -> s isa IR.INDEX, subscripts)
      local parts::Vector{IR.CrefPart} = copy(e.cref.parts)
      parts[end] = IR.CrefPart(last.name, fillWhole(last.subscripts, subscripts), last.ty)
      return IR.CREF(IR.ComponentRef(parts), ty)
    end
  end
  #= a reference with slices, its slices take the indices (`Wb_flows[{2, ..., 20}][19]` is `Wb_flows[20]`, MSL
     HeatExchangerSimulation's `Wb_flows[2:n-1] = ...` as elements; left subscripted, the scalar model read the
     array `Wb_flows`, which it has as elements only: UndefVarError) =#
  if e isa IR.CREF && any(p -> any(s -> s isa IR.SLICE, p.subscripts), e.cref.parts) &&
     all(s -> IR.literalIndex(s) !== nothing, subscripts)
    local selected::Union{Nothing, IR.ComponentRef} = sliceElement(e.cref, Int[IR.literalIndex(s)::Int for s in subscripts])
    selected === nothing || return IR.CREF(selected, ty)
  end
  local k::Union{Nothing, Int} = IR.literalIndex(subscripts[1])
  if k !== nothing
    local fields::Union{Nothing, Vector{IR.Expression}} = length(subscripts) == 1 ? recordElements(e) : nothing
    if fields !== nothing && 1 <= k <= length(fields)
      return fields[k]
    end
    if e isa IR.ARRAY && 1 <= k <= length(e.elements)
      return length(subscripts) == 1 ? e.elements[k] : selectElement(e.elements[k], subscripts[2:end], ty)
    end
  end
  #= an element of a range of Reals (`T = 0:0.01:0.5`, MSL MultiBody's color maps) =#
  if e isa IR.RANGE && ty isa IR.T_REAL && length(subscripts) == 1 && subscripts[1] isa IR.INDEX
    local offset::IR.Expression = k === nothing ?
      IR.BINARY(IR.CAST(subscripts[1].exp, IR.T_REAL()), IR.SUB, IR.REAL(1.0), IR.T_REAL()) : IR.REAL(k - 1.0)
    return plus(e.start, times(offset, something(e.step, IR.REAL(1.0))))
  end
  #= pre(x)[k] is pre(x[k]), of any element type (a Boolean array's initial `pre(u) = {false, false}`) =#
  (IR.isBuiltinCall(e, :pre) && length(e.arguments) == 1) &&
    return IR.CALL(:pre, IR.Expression[selectElement(e.arguments[1], subscripts, ty)], ty, e.attributes)
  #= the built-ins that pick an element of an argument, of any element type (the matrix literal `[1, 2]`,
     `cat(2, {{1}}, {{2}})`, an Integer one: its `[1, 1]` the 1); the other distributions (arithmetic) of Reals =#
  local picking::Bool = e isa IR.CALL && e.attributes.builtin && e.name in (:cat, :fill, :promote, :vector)
  local distributed = ty isa IR.T_REAL ? scalarElement(e, subscripts, ty) :
    picking ? builtinElement(e::IR.CALL, subscripts, ty) : nothing
  distributed === nothing || return distributed
  local picked = IR.SUBSCRIPTED(e, subscripts, ty)
  local z = isZeroExp(e) ? zeroOf(picked) : nothing
  return z === nothing ? picked : z
end

"""
    scalarElement(e, subscripts, ty) -> Union{Nothing, Expression}

A scalar element of element-wise or array-scalar arithmetic (`({0, 0, 1} * w)[3]` is `1 * w`,
folded: `w`; `*` and `/` of an array result whose operands are of its rank or scalars), the
operands' elements picked (of `transpose(A)[i, j]`, `A[j, i]`; of an if-expression, each
branch's; of a cast, of `smooth` and of `noEvent`, the operand's), or of a matrix-matrix, matrix-vector or
vector-matrix product, the sum over the inner index (`(R_rel.T * {{0, 0, 0}, ..., {0, 0, 1}})[1, 1]`,
a MultiBody frame's partial derivative); `nothing` for another expression.
"""
function scalarElement(e::IR.Expression, subscripts::Vector{IR.Subscript}, ty::IR.ModelicaType)::Union{Nothing, IR.Expression}
  local pick = (@nospecialize(x::IR.Expression)) -> selectElement(x, subscripts, ty)
  if e isa IR.BINARY
    e.op === IR.MUL_ARRAY_SCALAR && return times(pick(e.exp1), e.exp2)
    e.op === IR.MUL_SCALAR_ARRAY && return times(e.exp1, pick(e.exp2))
    e.op === IR.DIV_ARRAY_SCALAR && return divide(pick(e.exp1), e.exp2)
    e.op === IR.ADD_ARRAY_SCALAR && return plus(pick(e.exp1), e.exp2)
    e.op === IR.SUB_ARRAY_SCALAR && return minus(pick(e.exp1), e.exp2)
    e.op === IR.ADD_SCALAR_ARRAY && return plus(e.exp1, pick(e.exp2))
    e.op === IR.SUB_SCALAR_ARRAY && return minus(e.exp1, pick(e.exp2))
    e.op in (IR.ADD, IR.ADD_EW) && return plus(pick(e.exp1), pick(e.exp2))
    e.op in (IR.SUB, IR.SUB_EW) && return minus(pick(e.exp1), pick(e.exp2))
    e.op === IR.MUL_EW && return times(pick(e.exp1), pick(e.exp2))
    e.op === IR.DIV_EW && return divide(pick(e.exp1), pick(e.exp2))
    e.op === IR.DIV_SCALAR_ARRAY && return divide(e.exp1, pick(e.exp2))
    #= element-wise powers (`i .^ 2`: MSL Machines' quasiRMS, `sqrt(sum(i .^ 2 / m))`) =#
    e.op === IR.POW_EW && return IR.BINARY(pick(e.exp1), IR.POW, pick(e.exp2), ty)
    e.op === IR.POW_ARRAY_SCALAR && return IR.BINARY(pick(e.exp1), IR.POW, e.exp2, ty)
    e.op === IR.POW_SCALAR_ARRAY && return IR.BINARY(e.exp1, IR.POW, pick(e.exp2), ty)
    #= `*`, `/` of an array result whose operands are arrays of its rank or scalars: element-wise (the lowering's
       `{1, 0.5, 2} .* w`) =#
    if e.op in (IR.MUL, IR.DIV) && e.ty isa IR.T_ARRAY
      local rank::Int = length(IR.dimensions(e.ty))
      local (a, b) = (operandElement(e.exp1, rank, subscripts, ty), operandElement(e.exp2, rank, subscripts, ty))
      (a === nothing || b === nothing) && return nothing
      return e.op === IR.MUL ? times(a, b) : divide(a, b)
    end
    e.op in (IR.MATRIX_PRODUCT, IR.MUL_MATRIX_VECTOR, IR.MUL_VECTOR_MATRIX) && return productElement(e, subscripts, ty)
  elseif e isa IR.UNARY && e.op === IR.UMINUS
    return negate(pick(e.exp))
  elseif e isa IR.CALL && e.attributes.builtin && e.name === :transpose && length(subscripts) == 2
    return selectElement(only(e.arguments), IR.Subscript[subscripts[2], subscripts[1]], ty)
  elseif e isa IR.IF_EXPRESSION
    return ifThenElse(e.condition, pick(e.thenExp), pick(e.elseExp), ty)
  elseif e isa IR.CAST
    return pick(e.exp)
  elseif IR.isBuiltinCall(e, :smooth) && length(e.arguments) == 2
    #= smooth(p, x)[i] is smooth(p, x[i]) =#
    return IR.CALL(:smooth, IR.Expression[e.arguments[1], pick(e.arguments[2])], ty, e.attributes)
  elseif IR.isBuiltinCall(e, :noEvent) && length(e.arguments) == 1
    return IR.CALL(:noEvent, IR.Expression[pick(e.arguments[1])], ty, e.attributes)
  elseif e isa IR.CALL && e.attributes.builtin
    return builtinElement(e, subscripts, ty)
  end
  return nothing
end

"An operand of an element-wise operation of `rank` dimensions at `subscripts`: a scalar itself, `nothing` for another rank."
function operandElement(@nospecialize(x::IR.Expression), rank::Int, subscripts::Vector{IR.Subscript},
                        @nospecialize(ty::IR.ModelicaType))::Union{Nothing, IR.Expression}
  local t::IR.ModelicaType = IR.typeOf(x)
  t isa IR.T_ARRAY || return x
  return length(IR.dimensions(t)) == rank ? selectElement(x, subscripts, ty) : nothing
end

"""
    builtinElement(e, subscripts, ty) -> Union{Nothing, Expression}

A scalar element of an array built-in of literal subscripts: `identity(n)[i, j]` 1 or 0,
`promote(a, n)[i, 1]` `a[i]` (the added dimensions of size 1), `fill(x, ...)[...]` x (of an array x its element
at the subscripts after fill's dimensions),
`vector(a)[i]` `a[1, i, 1]` (along a's one dimension that is not of size 1),
`cat(d, a, b, ...)` the element of the argument whose span along d holds the index;
`nothing` for another call.
"""
function builtinElement(e::IR.CALL, subscripts::Vector{IR.Subscript}, ty::IR.ModelicaType)::Union{Nothing, IR.Expression}
  local index::Union{Nothing, Vector{Int}} = IR.literalIndices(subscripts)
  index === nothing && return nothing
  if e.name === :identity && length(index) == 2
    return index[1] == index[2] ? ONE : ZERO
  elseif e.name === :promote && length(e.arguments) == 2
    local k = length(IR.dimensions(IR.typeOf(e.arguments[1])))
    (k <= length(index) && all(==(1), @view(index[k + 1:end]))) || return nothing
    return selectElement(e.arguments[1], subscripts[1:k], ty)
  elseif e.name === :fill && length(index) >= length(e.arguments) - 1
    #= the filled value; where it is an array (an each-modifier over a component array, `fill({0, 0, 0}, 2)[1, 3]`),
       its element at the subscripts after fill's dimensions =#
    local filled::Int = length(e.arguments) - 1
    return length(index) == filled ? e.arguments[1] : selectElement(e.arguments[1], subscripts[filled + 1:end], ty)
  elseif e.name === :vector && length(e.arguments) == 1 && length(index) == 1
    #= the element along the one dimension of the argument that is not of size 1 (the first, where all are) =#
    local sizes::Vector{Union{Nothing, Int}} =
      Union{Nothing, Int}[IR.dimensionSize(d) for d in IR.dimensions(IR.typeOf(e.arguments[1]))]
    (isempty(sizes) || any(isnothing, sizes) || count(!=(1), sizes) > 1) && return nothing
    local along::Int = something(findfirst(!=(1), sizes), 1)
    return selectElement(e.arguments[1],
                         IR.Subscript[IR.INDEX(IR.INTEGER(d == along ? index[1] : 1)) for d in eachindex(sizes)], ty)
  elseif e.name === :cat && e.arguments[1] isa IR.INTEGER
    #= the argument whose span along the dimension holds the index, the index shifted into it =#
    local d = e.arguments[1].value
    1 <= d <= length(index) || return nothing
    local offset = 0
    for a in @view(e.arguments[2:end])
      local dims = IR.dimensions(IR.typeOf(a))
      local n = length(dims) >= d ? IR.dimensionSize(dims[d]) : nothing
      n === nothing && return nothing
      if index[d] <= offset + n
        local shifted = copy(subscripts)
        shifted[d] = IR.INDEX(IR.INTEGER(index[d] - offset))
        return selectElement(a, shifted, ty)
      end
      offset += n
    end
  end
  return nothing
end

"""
    productElement(e, subscripts, ty) -> Union{Nothing, Expression}

The scalar element `subscripts` of the matrix or matrix-vector product `e`: the sum over the
inner index k of the left operand's element (row, k) times the right's (k, column); `nothing`
where the inner dimension is not known or the subscripts do not pick a scalar.
"""
function productElement(e::IR.BINARY, subscripts::Vector{IR.Subscript}, ty::IR.ModelicaType)::Union{Nothing, IR.Expression}
  local dims = IR.dimensions(IR.typeOf(e.exp1))
  local n = isempty(dims) ? nothing : IR.dimensionSize(last(dims))
  n === nothing && return nothing
  #= the row of a left matrix, the column of a right one =#
  local hasRow::Bool = e.op in (IR.MATRIX_PRODUCT, IR.MUL_MATRIX_VECTOR)
  local hasColumn::Bool = e.op !== IR.MUL_MATRIX_VECTOR
  length(subscripts) == hasRow + hasColumn || return nothing
  local sum = ZERO
  for k in 1:n
    local inner::IR.INDEX = IR.INDEX(IR.INTEGER(k))
    local left::Vector{IR.Subscript} = hasRow ? IR.Subscript[subscripts[1], inner] : IR.Subscript[inner]
    local right::Vector{IR.Subscript} = hasColumn ? IR.Subscript[inner, subscripts[end]] : IR.Subscript[inner]
    sum = plus(sum, times(selectElement(e.exp1, left, ty), selectElement(e.exp2, right, ty)))
  end
  return sum
end

"""
    expandWhole(e) -> Expression

A reference to a whole array or record (an input's field `R.T` in an inlined body) as the array
or record literal of its elements' references (`{{R.T[1,1], ...}, ...}`): in a scalarized model
only the elements are variables, as the frontend writes them (`{e[1], e[2], e[3]}`). Other
expressions as they are; an array of unknown size stays a reference.
"""
function expandWhole(@nospecialize(e::IR.Expression))::IR.Expression
  e isa IR.CREF || return e
  local ty = e.ty
  if ty isa IR.T_RECORD
    return IR.RECORD(IR.Expression[expandWhole(fieldOf(e, f.name, f.ty)) for f in ty.fields], ty)
  elseif ty isa IR.T_ARRAY
    local sizes::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(ty))
    sizes === nothing && return e
    return elementReferences(e, sizes, Vector{Int}(undef, length(sizes)), 0, IR.elementType(ty))
  end
  return e
end

"""
The references to the elements of the array `e` (of `sizes`) under the first `depth` subscripts of `index`: an array
literal of them, nested by dimension. `index` (as long as `sizes`) is written after `depth`.
"""
function elementReferences(e::IR.CREF, sizes::Vector{Int}, index::Vector{Int}, depth::Int,
                           element::IR.ModelicaType)::IR.Expression
  if depth == length(sizes)
    return expandWhole(subscripted(e, IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in index], element))
  end
  local at::Int = depth + 1
  local ty = IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(sizes[k]) for k in at:length(sizes)])
  local elements::Vector{IR.Expression} = Vector{IR.Expression}(undef, max(0, sizes[at]))
  for k in eachindex(elements)
    index[at] = k
    elements[k] = elementReferences(e, sizes, index, at, element)
  end
  return IR.ARRAY(elements, ty)
end

"`e[subscripts]`: a reference with the subscripts appended (its flat name), else a subscripted expression."
function subscripted(e::IR.Expression, subscripts::Vector{IR.Subscript}, ty::IR.ModelicaType)::IR.Expression
  e isa IR.ARRAY && return selectElement(e, subscripts, ty)
  if e isa IR.CREF && all(sub -> IR.literalIndex(sub) !== nothing, subscripts)
    return IR.CREF(IR.appendSubscripts(e.cref, subscripts), ty)
  end
  return IR.SUBSCRIPTED(e, subscripts, ty)
end

"The field `name` of a record expression: of a reference, the reference to it; of a record or a constructor call, its element; of a call, the call's field."
function fieldOf(@nospecialize(e::IR.Expression), name::Symbol,
                 @nospecialize(ty::IR.ModelicaType))::Union{Nothing, IR.Expression}
  #= an element of an array of records written out (`{DataRecord(...), DataRecord(...)}[1].R_s`: a function called for
     each of a mixture's gases, MSL MixtureGases) =#
  (e isa IR.SUBSCRIPTED && e.exp isa IR.ARRAY) && (e = selectElement(e.exp, e.subscripts, e.ty))
  if e isa IR.CREF
    local own::Vector{IR.CrefPart} = e.cref.parts
    local parts::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(own) + 1)
    copyto!(parts, own)
    parts[end] = IR.CrefPart(name, IR.Subscript[], ty)
    return IR.CREF(IR.ComponentRef(parts), ty)
  end
  local rty = IR.typeOf(e)
  rty isa IR.T_RECORD || return nothing
  local index = findfirst(fl -> fl.name === name, rty.fields)
  index === nothing && return nothing
  local elements::Union{Nothing, Vector{IR.Expression}} = recordElements(e)
  elements === nothing || return elements[index]
  return IR.RECORD_ELEMENT(e, index, name, ty)
end

"""
    asRecord(e) -> Union{Nothing, RECORD}

`e` as a record expression: itself, or a call of a record's constructor with every field given
(positionally, in the record's field order); `nothing` otherwise.
"""
function asRecord(@nospecialize(e::IR.Expression))::Union{Nothing, IR.RECORD}
  e isa IR.RECORD && return e
  local elements::Union{Nothing, Vector{IR.Expression}} = recordElements(e)
  return elements === nothing ? nothing : IR.RECORD(copy(elements), IR.typeOf(e)::IR.T_RECORD)
end

"The elements of `e` as a record expression (`asRecord`), to read only: its own vector, no copy; `nothing` for another."
function recordElements(@nospecialize(e::IR.Expression))::Union{Nothing, Vector{IR.Expression}}
  e isa IR.RECORD && return e.elements
  (e isa IR.CALL && e.ty isa IR.T_RECORD && e.name === e.ty.name &&
   length(e.arguments) == length(e.ty.fields)) || return nothing
  return e.arguments
end
