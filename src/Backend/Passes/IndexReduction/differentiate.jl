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

#= Symbolic differentiation of OMJLIR expressions and equations: d/dt for the equations
   Pantelides' algorithm differentiates, partial derivatives for the Jacobians of state
   selection. One set of rules, a seed telling what a variable reference and time become. The
   derivatives are built with Evaluation's simplifying constructors (Evaluation/algebra.jl), a
   call without derivative annotation inlined (Evaluation/inline.jl). =#

"""
    ArrayVariables(variable)

The `variable` of the seeds of an arrays-kept model (`arraySeeds`): it knows an array variable as a whole, so a
reference to an element it does not know by name (`x[i]`, `c[i].T`) is that element of the array's derivative
(`arrayElementDerivative`).
"""
struct ArrayVariables
  variable::Function
end

(a::ArrayVariables)(name::Symbol)::Union{Nothing, IR.Expression} = a.variable(name)

"""
    Seeds

What differentiation replaces the leaves by: `variable(name)` the derivative of a reference to
the variable `name` (an expression; `nothing`: the variable is time-invariant or discrete, its
derivative 0), `time` the derivative of `time` (1 for d/dt, 0 for a partial derivative). The
`functions` by name: a call's derivative annotation, or its body for inlining; `active` the
functions whose bodies are being differentiated (a recursive call is not inlined again);
`derivativeCalls`: a call of a derivative function differentiated by its linearity in its
derivative inputs (`derivativeFunctionCall`; solving for derivative unknowns only, not the choice
of states, whose Jacobian it would give entries it cannot tell from 0); `inFunction`: the statements of a function's
algorithm, whose variables have a derivative that can be 0 at run time only (`algorithmDerivative`): the rules of powers
and square roots keep to their domain then (`powerDerivative`).
"""
struct Seeds{V <: Union{Function, ArrayVariables}}
  variable::V
  time::Float64
  functions::Dict{Symbol, IR.ModelicaFunction}
  active::Vector{Symbol}
  derivativeCalls::Bool
  inFunction::Bool
  #= two types of seeds, not one per closure: the differentiation's methods compile once for all callers' functions
     (`Seeds{Function}`) and once for an arrays-kept model's (`Seeds{ArrayVariables}`), into the package image. Typed
     by the closure, EngineV6 compiled `derivativeOf` again for two closures no workload had (0.2 s). =#
  Seeds(variable::Function, time::Float64, functions::Dict{Symbol, IR.ModelicaFunction}, active::Vector{Symbol} = Symbol[],
        derivativeCalls::Bool = false) = new{Function}(variable, time, functions, active, derivativeCalls, false)
  Seeds(variable::ArrayVariables, time::Float64, functions::Dict{Symbol, IR.ModelicaFunction},
        active::Vector{Symbol} = Symbol[], derivativeCalls::Bool = false, inFunction::Bool = false) =
    new{ArrayVariables}(variable, time, functions, active, derivativeCalls, inFunction)
end

"The derivative `seeds` give the variable `name` (`nothing`: none, its derivative 0 or found otherwise)."
seedOf(seeds::Seeds, name::Symbol)::Union{Nothing, IR.Expression} = seeds.variable(name)

builtin(name::Symbol, args::IR.Expression...)::IR.Expression = IR.CALL(name, IR.Expression[args...], IR.T_REAL(), IR.BUILTIN_CALL)
"`e` with its scalar arithmetic folded throughout (`foldScalar`, bottom-up)."
foldTree(e::IR.Expression)::IR.Expression = IR.mapExp(foldScalar, e)

isArrayTyped(e::IR.Expression)::Bool = IR.typeOf(e) isa IR.T_ARRAY

"""
    sumOf(a, op, b, ty) -> Expression

`a op b` for an additive operator (`+`, `-` and their element-wise and scalar-array forms) of
result type `ty`, a zero term dropped where the other has the result's shape.
"""
function sumOf(@nospecialize(a::IR.Expression), op::IR.Op, @nospecialize(b::IR.Expression), @nospecialize(ty::IR.ModelicaType))::IR.Expression
  local subtracting = op in (IR.SUB, IR.SUB_EW, IR.SUB_SCALAR_ARRAY, IR.SUB_ARRAY_SCALAR)
  local zeroA = isZeroExp(a)
  local zeroB = isZeroExp(b)
  if zeroA && zeroB
    local z = zeroOf(IR.BINARY(a, op, b, ty))
    z === nothing || return z
  end
  if zeroB && isArrayTyped(a) == (ty isa IR.T_ARRAY)
    return a
  end
  if zeroA && isArrayTyped(b) == (ty isa IR.T_ARRAY)
    return subtracting ? IR.UNARY(IR.UMINUS, b, IR.typeOf(b)) : b
  end
  return IR.BINARY(a, op, b, ty)
end

"`a op b` for a bilinear operator (products), of result type `ty`; a zero factor makes the zero of `ty`."
function productOf(@nospecialize(a::IR.Expression), op::IR.Op, @nospecialize(b::IR.Expression),
                   @nospecialize(ty::IR.ModelicaType))::IR.Expression
  local z = (isZeroExp(a) || isZeroExp(b)) ? zeroOf(IR.BINARY(a, op, b, ty)) : nothing
  return z === nothing ? IR.BINARY(a, op, b, ty) : z
end

"Whether `e` is of a type with no derivative (Integer, Boolean, String, an enumeration): piecewise constant."
isPiecewiseConstant(e::IR.Expression)::Bool = IR.typeOf(e) isa Union{IR.DiscreteType, IR.T_STRING}

"""
    differentiate(e, seeds) -> Expression

The derivative of `e` by the rules of calculus, the leaves by `seeds` (see `Seeds`). Throws
NotHandled for an expression without rules here (a call without a derivative annotation and a
body to inline, an array expression, ...).
"""
function differentiate(@nospecialize(e::IR.Expression), seeds::Seeds)::IR.Expression
  isPiecewiseConstant(e) && return ZERO
  return derivativeOf(e, seeds)
end

derivativeOf(::Union{IR.INTEGER, IR.REAL, IR.BOOLEAN, IR.STRING, IR.ENUM_LITERAL}, ::Seeds)::IR.Expression = ZERO

function derivativeOf(e::IR.CREF, seeds::Seeds)::IR.Expression
  e.cref.name === :time && return real(seeds.time)
  e.ty isa Union{IR.T_ARRAY, IR.T_RECORD} && return wholeDerivative(e, seeds)
  local d = seedOf(seeds, e.cref.name)
  return d === nothing ? arrayElementDerivative(e, seeds) : d
end

"The derivative of a whole array or record reference (`wholeDerivative` by its reference); with arrays kept (`ArrayVariables`) an array variable's derivative array where the seeds give one, of a part of one that part."
wholeDerivative(e::IR.CREF, seeds::Seeds)::IR.Expression = wholeDerivative(e.cref, e.ty, seeds)
function wholeDerivative(e::IR.CREF, seeds::Seeds{<:ArrayVariables})::IR.Expression
  e.ty isa IR.T_ARRAY || return wholeDerivative(e.cref, e.ty, seeds)
  if IR.hasSubscripts(e.cref)
    #= a part of an array (a rolled component's vector, `G[\$c].cylinder.e`): that part of its derivative array; of
       an array without one, by literal subscripts its elements' derivatives (a record's array field whose elements are
       variables, `frame_a.R.w`: theirs; a parameter's: 0), by others zeros where its elements have no derivative (a
       parameter's), NotHandled where they do =#
    local array = seedOf(seeds, unsubscriptedName(e.cref))
    if array === nothing
      local sizes::Vector{Int} = knownSizes(e.ty, "a part of the array", e.cref)
      local subscripts::Vector{IR.Subscript} = allSubscripts(e.cref)
      local given::Union{Nothing, Vector{Int}} = IR.literalIndices(subscripts)
      if given !== nothing
        local whole::Vector{Int} = [given; sizes]
        return elementsDerivative(IR.withoutSubscripts(e.cref), whole, copy(whole), length(given), IR.elementType(e.ty),
                                  seeds)
      end
      local probe::IR.ComponentRef = withIteratorsAsOne(e.cref)
      local probeElement::Symbol = IR.appendSubscripts(probe, IR.Subscript[IR.INDEX(IR.INTEGER(1)) for _ in sizes]).name
      seedOf(seeds, probeElement) === nothing ||
        throw(NotHandled("the derivative of a part of an array ($(e.cref.name)) whose elements are variables of their own"))
      local zeros::Union{Nothing, IR.Expression} = zeroOf(e)
      zeros === nothing && throw(NotHandled("the derivative of a part of an array ($(e.cref.name)) of a size not known"))
      return zeros
    end
    (array isa IR.CREF && array.ty isa IR.T_ARRAY && !IR.hasSubscripts(array.cref) && IR.isDerivativeCref(array.cref)) ||
      throw(NotHandled("the derivative of a part of an array ($(e.cref.name)), its array's derivative $(IR.toString(array))"))
    return IR.CREF(IR.withLastSubscripts(array.cref, allSubscripts(e.cref)), e.ty)
  end
  local d = seedOf(seeds, e.cref.name)
  return d === nothing ? wholeDerivative(e.cref, e.ty, seeds) : d
end

"A reference with every subscript that is not a literal index as 1 (a probe element of a part of an array)."
withIteratorsAsOne(cref::IR.ComponentRef)::IR.ComponentRef =
  IR.ComponentRef(IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[IR.literalIndex(x) !== nothing ? x : IR.INDEX(IR.INTEGER(1))
                                                         for x in p.subscripts], p.ty) for p in cref.parts])

"""
    arrayElementDerivative(e, seeds) -> Expression

The derivative of an element of an array whose derivative the seeds (`ArrayVariables`) give as a whole: that
element of the derivative array (`\$DER.x[i]`, `\$DER.c.T[i]`, the subscripts of all parts on its last part,
`IR.withLastSubscripts`); of a
slice's element the slice's; of an element of an array that is no variable, the derivatives of the elements its
subscripts reach at the subscripts (`reachedElementsDerivative`); 0 for another reference, and with other seeds (the
variable has no derivative).
"""
arrayElementDerivative(::IR.CREF, ::Seeds)::IR.Expression = ZERO

function arrayElementDerivative(e::IR.CREF, seeds::Seeds{<:ArrayVariables})::IR.Expression
  IR.hasSubscripts(e.cref) || return ZERO
  local array = seedOf(seeds, unsubscriptedName(e.cref))
  if array === nothing
    #= an element of an array split along its inner dimensions: the slice's (`slicedCref`) =#
    local sliced::Union{Nothing, IR.ComponentRef} = slicedCref(e.cref, (n::Symbol) -> seedOf(seeds, n) !== nothing)
    sliced === nothing || return derivativeOf(IR.CREF(sliced, e.ty), seeds)
    #= an element by subscripts of an array that is no variable but whose elements are (a record's array field,
       `frame_a.R.w[\$i1]`): the array of the derivatives of the elements the subscripts reach (by name, 0 for a
       parameter's) at the subscripts that are no literals =#
    local last::IR.CrefPart = e.cref.parts[end]
    if last.ty isa IR.T_ARRAY && length(IR.dimensions(last.ty)) == length(last.subscripts) &&
       !any(IR.isSubscripted, @view e.cref.parts[1:end - 1]) && all(x::IR.Subscript -> x isa IR.INDEX, last.subscripts)
      local sizes::Vector{Int} = knownSizes(last.ty, "the array", e.cref)
      local fixed::Vector{Int} = Int[something(IR.literalIndex(x), 0) for x in last.subscripts]
      local free::Vector{IR.Subscript} = IR.Subscript[x for (x, k) in zip(last.subscripts, fixed) if k == 0]
      local reached::IR.Expression =
        reachedElementsDerivative(IR.withoutSubscripts(e.cref), sizes, fixed, copy(fixed), 0, IR.elementType(last.ty), seeds)
      return foldTree(selectElement(reached, free, e.ty))
    end
    return ZERO
  end
  (array isa IR.CREF && array.ty isa IR.T_ARRAY && !IR.hasSubscripts(array.cref) && IR.isDerivativeCref(array.cref)) ||
    throw(NotHandled("the derivative of the element $(e.cref.name), its array's derivative $(IR.toString(array))"))
  return IR.CREF(IR.withLastSubscripts(array.cref, allSubscripts(e.cref)), e.ty)
end

"""
    wholeDerivative(cref, ty, seeds) -> Expression

The derivative of a whole array or record `cref` (a reference the scalarized model keeps as a
function argument): the array or record of its elements' derivatives (`x[1,2]`, `r.f`: their
references, by their flat names).
"""
function wholeDerivative(cref::IR.ComponentRef, ty::IR.ModelicaType, seeds::Seeds)::IR.Expression
  if ty isa IR.T_RECORD
    return IR.RECORD(IR.Expression[wholeDerivative(IR.withField(cref, f.name, f.ty), f.ty, seeds)
                                   for f in ty.fields], ty)
  elseif ty isa IR.T_ARRAY
    local sizes::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(ty))
    sizes === nothing && throw(NotHandled("the derivative of the array $(cref.name) of unknown size"))
    return elementsDerivative(cref, sizes, copy(sizes), 0, IR.elementType(ty), seeds)
  end
  ty isa IR.T_REAL || return ZERO
  local d::Union{Nothing, IR.Expression} = seedOf(seeds, cref.name)
  return d === nothing ? ZERO : d
end

"""
The dimensions of the array type `ty`; NotHandled for one of a size not known: `what` and the name of `cref` without its
subscripts name the array in the message, built only there.
"""
function knownSizes(@nospecialize(ty::IR.ModelicaType), what::String, cref::IR.ComponentRef)::Vector{Int}
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(ty))
  sizes === nothing && throw(NotHandled("$(what) $(unsubscriptedName(cref)) of a dimension whose size is not known"))
  return sizes
end

"""
    elementsDerivative(cref, sizes, index, depth, element, seeds) -> Expression

The derivative of the elements of the array `cref` (of `sizes`) under the first `depth` subscripts of `index`, on its
last part: an array literal of them, nested by dimension. `index` is a buffer of the length of `sizes`: its entries
after `depth` are set here.
"""
function elementsDerivative(cref::IR.ComponentRef, sizes::Vector{Int}, index::Vector{Int}, depth::Int,
                            element::IR.ModelicaType, seeds::Seeds)::IR.Expression
  local k::Int = depth + 1
  k > length(sizes) &&
    return wholeDerivative(IR.appendSubscripts(cref, IR.Subscript[IR.INDEX(IR.INTEGER(i)) for i in index]), element, seeds)
  local ty::IR.T_ARRAY = IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(sizes[j]) for j in k:length(sizes)])
  local elements::Vector{IR.Expression} = Vector{IR.Expression}(undef, sizes[k])
  for i::Int in eachindex(elements)
    index[k] = i
    elements[i] = elementsDerivative(cref, sizes, index, k, element, seeds)
  end
  return IR.ARRAY(elements, ty)
end

"""
    reachedElementsDerivative(cref, sizes, fixed, index, depth, element, seeds) -> Expression

The derivatives of the elements of the array `cref` (of `sizes`) that subscripts reach, under the first `depth` subscripts
of `index` (a buffer, first a copy of `fixed`: its zeros after `depth` are set here):
a dimension of a literal subscript (`fixed`, its index; 0 for another) at that index only, another whole; an
array literal over the whole ones, nested by dimension. `x[3, \$i1]` reads the derivatives of `x[3, 1:n]`, not of
the elements no differentiated equation reads, which Pantelides' algorithm gives none (MSL Engine1a: a connection's
rows 2 and 3 of `frame_a.R.T`, not its `R.T[1, 1]`).
"""
function reachedElementsDerivative(cref::IR.ComponentRef, sizes::Vector{Int}, fixed::Vector{Int}, index::Vector{Int},
                                   depth::Int, element::IR.ModelicaType, seeds::Seeds)::IR.Expression
  local k::Int = depth + 1
  k > length(sizes) &&
    return wholeDerivative(IR.appendSubscripts(cref, IR.Subscript[IR.INDEX(IR.INTEGER(i)) for i in index]), element, seeds)
  fixed[k] == 0 || return reachedElementsDerivative(cref, sizes, fixed, index, k, element, seeds)
  local ty::IR.T_ARRAY =
    IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(sizes[j]) for j in k:length(sizes) if fixed[j] == 0])
  local elements::Vector{IR.Expression} = Vector{IR.Expression}(undef, sizes[k])
  for i::Int in eachindex(elements)
    index[k] = i
    elements[i] = reachedElementsDerivative(cref, sizes, fixed, index, k, element, seeds)
  end
  return IR.ARRAY(elements, ty)
end

function derivativeOf(e::IR.BINARY, seeds::Seeds)::IR.Expression
  local (a, b) = (e.exp1, e.exp2)
  local (da, db) = (differentiate(a, seeds), differentiate(b, seeds))
  local op = e.op
  if op in (IR.ADD, IR.SUB) && !(e.ty isa IR.T_ARRAY)
    return op === IR.ADD ? plus(da, db) : minus(da, db)
  end
  op in ADDITIVE && return sumOf(da, op, db, e.ty)
  if op === IR.MUL && !(e.ty isa IR.T_ARRAY)
    return plus(times(da, b), times(a, db))
  end
  op in BILINEAR && return sumOf(productOf(da, op, b, e.ty), IR.ADD_EW, productOf(a, op, db, e.ty), e.ty)
  if op === IR.DIV && !(e.ty isa IR.T_ARRAY)
    return minus(divide(da, b), divide(times(a, db), power(b, real(2.0))))
  end
  if op in (IR.DIV_EW, IR.DIV_ARRAY_SCALAR)
    #= (a ./ b)' = da ./ b - a .* db ./ b.^2 (b an array or a scalar) =#
    local square = IR.BINARY(b, op === IR.DIV_EW ? IR.POW_EW : IR.POW, real(2.0), IR.typeOf(b))
    local first = productOf(da, op, b, e.ty)
    local second = productOf(IR.BINARY(a, op === IR.DIV_EW ? IR.MUL_EW : IR.MUL_ARRAY_SCALAR, db, e.ty), op, square, e.ty)
    return sumOf(first, IR.SUB_EW, second, e.ty)
  end
  if op === IR.POW && !(e.ty isa IR.T_ARRAY)
    #= a^b: b * a^(b - 1) * da where b is constant, else a^b * (db * log(a) + b * da / a) =#
    seeds.inFunction && return powerDerivative(e, da, db)
    isZero(db) && return times(times(b, power(a, minus(b, ONE))), da)
    return times(e, plus(times(db, builtin(:log, a)), divide(times(b, da), a)))
  end
  throw(NotHandled("the derivative of the operator $(op)"))
end

"""
    powerDerivative(e, da, db) -> Expression

The derivative of the power `e` (`a^b`) in a function's algorithm, `b * a^(b - 1) * da + a^b * log(a) * db`, each term 0
outside its domain where its factor is 0: an exponent that is an input of the function, 2 in the call, has the derivative
0 at run time only, and `log(a)` is not defined at a < 0; the power b - 1 is infinite at a = 0 for b < 1 (`c * u^(k - 1)`
of a polynomial's term k = 1).
"""
function powerDerivative(e::IR.BINARY, da::IR.Expression, db::IR.Expression)::IR.Expression
  local (a::IR.Expression, b::IR.Expression) = (e.exp1, e.exp2)
  local byBase::IR.Expression = times(times(b, power(a, minus(b, ONE))), da)
  if !isZero(da) && !(b isa Union{IR.REAL, IR.INTEGER} && b.value >= 1)
    local outside::IR.Expression = both(compared(b, IR.LESS, ONE), both(compared(a, IR.EQUAL, ZERO), compared(da, IR.EQUAL, ZERO)))
    byBase = ifThenElse(IR.LBINARY(compared(b, IR.EQUAL, ZERO), IR.OR, outside), ZERO, byBase, IR.T_REAL())
  end
  isZero(db) && return byBase
  local byExponent::IR.Expression =
    ifThenElse(both(compared(a, IR.LESSEQ, ZERO), compared(db, IR.EQUAL, ZERO)), ZERO, times(e, times(db, builtin(:log, a))), IR.T_REAL())
  return plus(byBase, byExponent)
end

"The relation `x op y`, without an event."
compared(x::IR.Expression, op::IR.Op, y::IR.Expression)::IR.RELATION = IR.RELATION(x, op, y, 0)

"`p and q`."
both(p::IR.Expression, q::IR.Expression)::IR.LBINARY = IR.LBINARY(p, IR.AND, q)

"Additive operators: the derivative of `a op b` is `da op db`."
const ADDITIVE = (IR.ADD, IR.SUB, IR.ADD_EW, IR.SUB_EW, IR.ADD_SCALAR_ARRAY, IR.ADD_ARRAY_SCALAR,
                  IR.SUB_SCALAR_ARRAY, IR.SUB_ARRAY_SCALAR)

"Bilinear operators (products): the derivative of `a op b` is `da op b + a op db`."
const BILINEAR = (IR.MUL, IR.MUL_EW, IR.MUL_SCALAR_ARRAY, IR.MUL_ARRAY_SCALAR, IR.MUL_VECTOR_MATRIX,
                  IR.MUL_MATRIX_VECTOR, IR.SCALAR_PRODUCT, IR.MATRIX_PRODUCT)

function derivativeOf(e::IR.UNARY, seeds::Seeds)::IR.Expression
  e.op === IR.UMINUS || throw(NotHandled("the derivative of the operator $(e.op)"))
  return negate(differentiate(e.exp, seeds))
end

"The condition stays (the branch taken is decided at events); each branch differentiated."
derivativeOf(e::IR.IF_EXPRESSION, seeds::Seeds)::IR.Expression =
  ifThenElse(e.condition, differentiate(e.thenExp, seeds), differentiate(e.elseExp, seeds), e.ty)

derivativeOf(e::IR.CAST, seeds::Seeds)::IR.Expression = differentiate(e.exp, seeds)

function derivativeOf(e::IR.TUPLE_ELEMENT, seeds::Seeds)::IR.Expression
  e.exp isa IR.CALL && !e.exp.attributes.builtin || throw(NotHandled("the derivative of a tuple element of $(nameof(typeof(e.exp)))"))
  return IR.TUPLE_ELEMENT(functionDerivative(e.exp, seeds), e.index, e.ty)
end

derivativeOf(e::IR.ARRAY, seeds::Seeds)::IR.Expression =
  IR.ARRAY(IR.Expression[differentiate(x, seeds) for x in e.elements], e.ty)

"""
    derivativeOf(e::ARRAY_CONSTRUCTOR, seeds)

The derivative of `{body for i in 1:n}` (one iterator over `1:n`, `n` a literal: the known
values folded, `withKnownValues`): of the array of its elements, `i` replaced by its value, in
subscripts too (`withIterator`: MSL Media's mixtures, `{h_T(data[i], T) for i in 1:nX}`).
"""
function derivativeOf(e::IR.ARRAY_CONSTRUCTOR, seeds::Seeds)::IR.Expression
  local range = length(e.iterators) == 1 ? e.iterators[1].range : nothing
  (range isa IR.RANGE && isOne(range.start) && range.step === nothing && range.stop isa IR.INTEGER) ||
    throw(NotHandled("the derivative of an array constructor not over 1:n"))
  local n = range.stop.value
  local name = e.iterators[1].name
  local ty = IR.T_ARRAY(e.ty.elementType, IR.Dimension[IR.DIM_SIZE(n)])
  return derivativeOf(IR.ARRAY(IR.Expression[withIterator(e.body, name, k) for k in 1:n], ty), seeds)
end

"""
    withIterator(e, name, k) -> Expression

`e` with the iterator `name` replaced by the value `k`, in subscripts too (folded: `data[i]` is
`data[2]`); not inside a nested constructor or reduction that binds `name` again.
"""
withIterator(e::IR.Expression, name::Symbol, k::Int)::IR.Expression = withIterators(e, Dict(name => k))

"""
    withIterators(e, values) -> Expression

`e` with each iterator of `values` (name => value) replaced by its value, in one pass (`withIterator`);
inside a nested constructor or reduction, the iterators it binds again are not.
"""
function withIterators(@nospecialize(e::IR.Expression), values::Dict{Symbol, Int})::IR.Expression
  isempty(values) && return e
  return IR.mapExpTopDown(e) do x
    if x isa Union{IR.ARRAY_CONSTRUCTOR, IR.REDUCTION} && any(it -> haskey(values, it.name), x.iterators)
      local inner = filter(((name, _),) -> all(it -> it.name !== name, x.iterators), values)
      return (IR.mapChildren(c -> withIterators(c, inner), x), false)
    end
    x isa IR.CREF || return (x, true)
    if !IR.hasSubscripts(x.cref)
      local value::Union{Nothing, Int} = length(x.cref.parts) == 1 ? get(values, x.cref.name, nothing) : nothing
      return value === nothing ? (x, false) : (IR.INTEGER(value), false)
    end
    local parts = IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[subscriptWithIterators(s, values) for s in p.subscripts], p.ty)
                              for p in x.cref.parts]
    return (IR.CREF(foldSubscripts(IR.ComponentRef(parts)), x.ty), false)
  end
end

derivativeOf(e::IR.SUBSCRIPTED, seeds::Seeds)::IR.Expression = selectElement(differentiate(e.exp, seeds), e.subscripts, e.ty)

derivativeOf(e::IR.RECORD, seeds::Seeds)::IR.Expression =
  IR.RECORD(IR.Expression[differentiate(x, seeds) for x in e.elements], e.ty)

"""
A field of a record expression: of a record constructor, its element; of a call, the field of
the call's derivative (its body inlined where it runs into one expression, `inlineBody`, as
MSL's Frames.planarRotation); of an if-expression, the derivative of the if-expression of its branches' fields.
"""
function derivativeOf(e::IR.RECORD_ELEMENT, seeds::Seeds)::IR.Expression
  local inner = e.exp
  local record = asRecord(inner)
  record === nothing || return differentiate(record.elements[e.index], seeds)
  if inner isa IR.CALL && !inner.attributes.builtin
    local f = get(seeds.functions, inner.name, nothing)
    local body = f === nothing ? nothing : inlineBody(f, inner)
    local inlined = body === nothing ? nothing : asRecord(body)
    inlined === nothing || return differentiate(inlined.elements[e.index], seeds)
    return IR.RECORD_ELEMENT(functionDerivative(inner, seeds), e.index, e.field, e.ty)
  end
  inner isa IR.CREF &&
    return differentiate(IR.CREF(IR.withField(inner.cref, e.field, e.ty), e.ty), seeds)
  #= of an if-expression of records the if-expression of its branches' fields (`(if n == 2 then
     ThermodynamicState(p, T, X) else ...).p`, a pipe's state at a port chosen by a size in MSL Fluid: the preferred
     states of a volume beside it were given up, and its mass and energy, of start 0, were the states) =#
  inner isa IR.IF_EXPRESSION &&
    return differentiate(IR.IF_EXPRESSION(inner.condition, IR.RECORD_ELEMENT(inner.thenExp, e.index, e.field, e.ty),
                                          IR.RECORD_ELEMENT(inner.elseExp, e.index, e.field, e.ty), e.ty), seeds)
  throw(NotHandled("the derivative of a field of a $(nameof(typeof(inner)))"))
end

derivativeOf(e::IR.Expression, ::Seeds)::IR.Expression = throw(NotHandled("the derivative of a $(nameof(typeof(e)))"))

function derivativeOf(e::IR.CALL, seeds::Seeds)::IR.Expression
  e.attributes.builtin || return functionDerivative(e, seeds)
  local args = e.arguments
  local a = isempty(args) ? ZERO : args[1]
  local da() = differentiate(a, seeds)
  local n = e.name
  n === :sin && return times(builtin(:cos, a), da())
  n === :cos && return negate(times(builtin(:sin, a), da()))
  n === :tan && return divide(da(), power(builtin(:cos, a), real(2.0)))
  n === :asin && return divide(da(), builtin(:sqrt, minus(ONE, power(a, real(2.0)))))
  n === :acos && return negate(divide(da(), builtin(:sqrt, minus(ONE, power(a, real(2.0))))))
  n === :atan && return divide(da(), plus(ONE, power(a, real(2.0))))
  if n === :atan2
    local (y, x) = (args[1], args[2])
    return divide(minus(times(x, differentiate(y, seeds)), times(y, differentiate(x, seeds))),
                  plus(power(x, real(2.0)), power(y, real(2.0))))
  end
  n === :sinh && return times(builtin(:cosh, a), da())
  n === :cosh && return times(builtin(:sinh, a), da())
  n === :tanh && return times(minus(ONE, power(builtin(:tanh, a), real(2.0))), da())
  n === :exp && return times(e, da())
  n === :log && return divide(da(), a)
  n === :log10 && return divide(da(), times(a, real(log(10.0))))
  if n === :sqrt
    local dx::IR.Expression = da()
    local slope::IR.Expression = divide(dx, times(real(2.0), e))
    (seeds.inFunction && !isZero(dx)) || return slope
    return ifThenElse(both(compared(a, IR.EQUAL, ZERO), compared(dx, IR.EQUAL, ZERO)),
                      ZERO, slope, IR.T_REAL())
  end
  n === :abs && return times(builtin(:noEvent, builtin(:sign, a)), da())
  n in (:sign, :integer, :floor, :ceil, :div, :pre, :previous, :edge, :change, :initial, :terminal, :sample) && return ZERO
  n === :noEvent && return builtin(:noEvent, da())
  n === :smooth && return differentiate(args[2], seeds)
  n === :homotopy && return da()
  if n in (:min, :max) && length(args) == 1
    #= of an array, max({a, b, c}), as max(max(a, b), c) (Buildings' borefield; its args[2] was a BoundsError and the
       model left its arrays) =#
    a isa IR.ARRAY && !isempty(a.elements) && !any(x -> x isa IR.ARRAY, a.elements) ||
      throw(NotHandled("the derivative of $(n) of a $(nameof(typeof(a)))"))
    return differentiate(foldl((x, y) -> builtin(n, x, y), a.elements), seeds)
  end
  if n in (:min, :max)
    #= the branch by noEvent: no new zero crossing, the derivative jumps where the operands cross =#
    local (b, db) = (args[2], differentiate(args[2], seeds))
    local cond = builtin(:noEvent, IR.RELATION(a, n === :min ? IR.LESS : IR.GREATER, b, 0))
    return ifThenElse(cond, da(), db, IR.T_REAL())
  end
  if n in (:mod, :rem)
    #= mod(x, y) = x - floor(x/y)*y, rem(x, y) = x - div(x, y)*y: piecewise x' - k y' =#
    local (x, y) = (args[1], args[2])
    local k = n === :mod ? builtin(:floor, divide(x, y)) : builtin(:div, x, y)
    return minus(differentiate(x, seeds), times(k, differentiate(y, seeds)))
  end
  if n === :semiLinear
    local (x, kp, km) = (args[1], args[2], args[3])
    local cond = builtin(:noEvent, IR.RELATION(x, IR.GREATEREQ, ZERO, 0))
    return ifThenElse(cond, plus(times(differentiate(x, seeds), kp), times(x, differentiate(kp, seeds))),
                            plus(times(differentiate(x, seeds), km), times(x, differentiate(km, seeds))), IR.T_REAL())
  end
  if n in LINEAR_BUILTINS
    #= linear in its first argument (the others are sizes or dimensions) =#
    local d = da()
    local arguments::Vector{IR.Expression} = copy(args)
    arguments[1] = d
    local call = IR.CALL(n, arguments, e.ty, e.attributes)
    local z = isZeroExp(d) ? zeroOf(call) : nothing
    return z === nothing ? call : z
  end
  if n in CONSTANT_BUILTINS
    local z = zeroOf(e)
    #= of unknown size: the call times 0 =#
    return z === nothing ? IR.BINARY(e, e.ty isa IR.T_ARRAY ? IR.MUL_ARRAY_SCALAR : IR.MUL, ZERO, e.ty) : z
  end
  if n in BILINEAR_BUILTINS
    local (x, y) = (args[1], args[2])
    local first = IR.CALL(n, IR.Expression[differentiate(x, seeds), y], e.ty, e.attributes)
    local second = IR.CALL(n, IR.Expression[x, differentiate(y, seeds)], e.ty, e.attributes)
    return sumOf(first, e.ty isa IR.T_ARRAY ? IR.ADD_EW : IR.ADD, second, e.ty)
  end
  if n === :cat
    return IR.CALL(n, IR.Expression[k == 1 ? args[k] : differentiate(args[k], seeds) for k in eachindex(args)], e.ty,
                   e.attributes)
  end
  if n === :der
    #= der(der-free expression) of a call: d/dt of its argument's derivative =#
    return differentiate(differentiate(a, Seeds(seeds.variable, 1.0, seeds.functions, seeds.active)), seeds)
  end
  throw(NotHandled("the derivative of the built-in $(n)"))
end

"Built-ins linear in their first argument: the derivative is the call of the argument's derivative."
const LINEAR_BUILTINS = (:promote, :transpose, :vector, :matrix, :scalar, :sum, :diagonal, :skew, :fill, :symmetric)

"Built-ins of no continuous argument: a zero derivative."
const CONSTANT_BUILTINS = (:identity, :zeros, :ones, :size, :ndims)

"Built-ins bilinear in their two arguments: `f(da, b) + f(a, db)`."
const BILINEAR_BUILTINS = (:cross, :outerProduct)

"Whether a value of type `ty` contains a Real (a Real, an array of Reals, a record with one): an input a derivative function takes the derivative of."
containsReal(ty::IR.ModelicaType)::Bool =
  IR.elementType(ty) isa IR.T_REAL || (ty isa IR.T_RECORD && any(f -> containsReal(f.ty), ty.fields))

"""
    derivativeFunctionCall(call, seeds) -> Union{Nothing, Expression}

The derivative of a call of a derivative function (the function another's annotation of order 1 names) where the
seeds read none of its leading inputs, those of the function it is the derivative of: it is linear in its derivative
inputs (MLS 12.7.1), so its derivative is the call with each derivative input's derivative in its place. MSL R134a's
`rho_ph_der(p, h, derivs, p_der, h_der)` by `der(p)`: its body (an if-statement on a record another call computes)
does not inline, and the equation `der(d) = rho_ph_der(...)` determined no derivative unknown. `nothing` for another
call, or where the seeds read a leading input.
"""
function derivativeFunctionCall(call::IR.CALL, seeds::Seeds)::Union{Nothing, IR.Expression}
  local n::Int = -1
  for g::IR.ModelicaFunction in values(seeds.functions)
    annotationNaming(g, call.name) == 0 && continue
    n = length(g.inputs)
    break
  end
  (n < 0 || n >= length(call.arguments)) && return nothing
  anyReadsSeeded(call.arguments, n, seeds) && return nothing
  local arguments::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(call.arguments))
  copyto!(arguments, 1, call.arguments, 1, n)
  for k::Int in (n + 1):length(call.arguments)
    arguments[k] = differentiate(call.arguments[k], seeds)
  end
  return IR.CALL(call.name, arguments, call.ty, call.attributes)
end

"Whether one of the first `n` of `args` reads a variable the seeds differentiate (`readsSeeded`)."
function anyReadsSeeded(args::Vector{IR.Expression}, n::Int, seeds::Seeds)::Bool
  for k::Int in 1:n
    readsSeeded(args[k], seeds) && return true
  end
  return false
end

"The position of `f`'s derivative annotation of order 1 that names the function `derivative`, 0 where it has none."
function annotationNaming(f::IR.ModelicaFunction, derivative::Symbol)::Int
  for (k::Int, d::IR.FunctionDerivative) in enumerate(f.derivatives)
    d.order == 1 && d.derivative === derivative && return k
  end
  return 0
end

"The position of `f`'s derivative annotation of order `order`, 0 where it has none."
function annotationOfOrder(f::IR.ModelicaFunction, order::Int)::Int
  for (k::Int, d::IR.FunctionDerivative) in enumerate(f.derivatives)
    d.order == order && return k
  end
  return 0
end

"""
    secondDerivativeCall(call, f, seeds) -> Union{Nothing, Expression}

The derivative of a call of the derivative function `f` by its annotation of order 2 (MLS 12.7.1): the function it
names, of `f`'s arguments and the derivatives of its derivative inputs. It holds where these are the derivatives of
the inputs (`getDerTable1DValue(id, col, u, der(u))`, the derivative of `getTable1DValue` by time); where the seeds
read none of the leading inputs, `f` is linear in the others (`derivativeFunctionCall`). `nothing` elsewhere. MSL's
tables differentiated twice: 64 models of ModelicaTest's tables left the array route.
"""
function secondDerivativeCall(call::IR.CALL, f::IR.ModelicaFunction, seeds::Seeds)::Union{Nothing, IR.Expression}
  local annotation::IR.FunctionDerivative = f.derivatives[annotationOfOrder(f, 2)]
  for g::IR.ModelicaFunction in values(seeds.functions)
    local k::Int = annotationNaming(g, call.name)
    k == 0 && continue
    local n::Int = length(g.inputs)
    local differentiated::Vector{Int} =
      Int[i for i in 1:n if !(i in g.derivatives[k].excludedInputs) && containsReal(g.inputs[i].ty)]
    length(call.arguments) == n + length(differentiated) || return nothing
    anyReadsSeeded(call.arguments, n, seeds) || return derivativeFunctionCall(call, seeds)
    local given::Int = length(call.arguments)
    local arguments::Vector{IR.Expression} = Vector{IR.Expression}(undef, given + length(differentiated))
    copyto!(arguments, call.arguments)
    for (j::Int, i::Int) in enumerate(differentiated)
      local derivative::IR.Expression = call.arguments[n + j]
      foldTree(differentiate(call.arguments[i], seeds)) == foldTree(derivative) || return nothing
      arguments[given + j] = differentiate(derivative, seeds)
    end
    return IR.CALL(annotation.derivative, arguments, call.ty, call.attributes)
  end
  return nothing
end

"""
    readsSeeded(e, seeds) -> Bool

Whether `e` reads a variable the seeds differentiate: a reference they give a derivative (an array's element by the
array's name too), `time` with a time derivative, an array or record reference whose derivative is not 0 (or does
not evaluate).
"""
function readsSeeded(@nospecialize(e::IR.Expression), seeds::Seeds)::Bool
  return IR.anyExp(e) do x
    x isa IR.CREF || return false
    x.cref.name === :time && return seeds.time != 0
    if x.ty isa Union{IR.T_ARRAY, IR.T_RECORD}
      return try
        !isZeroExp(foldTree(wholeDerivative(x, seeds)))
      catch err
        err isa NotHandled || rethrow()
        true
      end
    end
    seedOf(seeds, x.cref.name) !== nothing && return true
    return IR.hasSubscripts(x.cref) && seedOf(seeds, unsubscriptedName(x.cref)) !== nothing
  end
end

"""
    functionDerivative(call, seeds) -> Expression

The derivative of a call of a user function: by its derivative annotation of order 1 (MLS
12.7.1: the inputs, then the derivatives of those that contain a Real, `containsReal`, and the
annotation does not exclude), of a derivative function by its annotation of order 2
(`secondDerivativeCall`), else by its body where that runs symbolically into one expression (`inlineBody`: assignments and
if-statements, the inputs substituted), else NotHandled (so is a recursive call within its own
body, `seeds.active`).
"""
function functionDerivative(call::IR.CALL, seeds::Seeds)::IR.Expression
  local f = get(seeds.functions, call.name, nothing)
  f === nothing && throw(NotHandled("the derivative of $(call.name) (a function not in the model)"))
  local annotation::Int = annotationOfOrder(f, 1)
  if annotation > 0
    local d::IR.FunctionDerivative = f.derivatives[annotation]
    #= the arguments, then the derivatives of at most as many =#
    local n::Int = length(call.arguments)
    local args::Vector{IR.Expression} = Vector{IR.Expression}(undef, 2n)
    copyto!(args, call.arguments)
    local k::Int = n
    for i::Int in 1:n
      (i in d.excludedInputs || !containsReal(f.inputs[i].ty)) && continue
      k += 1
      args[k] = differentiate(call.arguments[i], seeds)
    end
    resize!(args, k)
    local dty = length(f.outputs) == 1 ? f.outputs[1].ty : call.ty
    return IR.CALL(d.derivative, args, dty, call.attributes)
  end
  local linear = seeds.derivativeCalls ? derivativeFunctionCall(call, seeds) : nothing
  linear === nothing || return linear
  #= not in the choice of states (partial derivatives), as `derivativeCalls` =#
  if (seeds.time != 0 || seeds.derivativeCalls || seeds.inFunction) && annotationOfOrder(f, 2) > 0
    local second::Union{Nothing, IR.Expression} = secondDerivativeCall(call, f, seeds)
    second === nothing || return second
  end
  call.name in seeds.active && throw(NotHandled("the derivative of $(call.name): a recursive function without derivative annotation"))
  local body = inlineBody(f, call)
  body === nothing && throw(NotHandled("the derivative of $(call.name): no derivative annotation, and a body that does not run into one expression", call.name))
  push!(seeds.active, call.name)
  try
    return differentiate(body, seeds)
  finally
    pop!(seeds.active)
  end
end

"""
    differentiateEquation(eq, seeds) -> Equation

The derivative of a continuous equation as a new equation (its source; attributes
`differentiated`): a scalar equation side by side, an if-equation branch by branch (its
conditions kept). Throws NotHandled for an algorithm and the other kinds.
"""
function differentiateEquation(eq::IR.SCALAR_EQUATION, seeds::Seeds)::IR.Equation
  #= the outputs of a function of several: its derivative by output (`withAlgorithmDerivatives!`) =#
  eq.lhs isa IR.TUPLE && eq.rhs isa IR.CALL && !eq.rhs.attributes.builtin &&
    throw(NotHandled("the derivative of a TUPLE", eq.rhs.name))
  return IR.SCALAR_EQUATION(differentiate(eq.lhs, seeds), differentiate(eq.rhs, seeds), eq.ty, eq.source,
                            IR.EquationAttributes(eq.attributes.kind, true, nothing, false))
end

function differentiateEquation(eq::IR.IF_EQUATION, seeds::Seeds)::IR.Equation
  local branches = IR.EquationBranch[IR.EquationBranch(b.condition, IR.Equation[differentiateEquation(e, seeds) for e in b.equations])
                                      for b in eq.branches]
  return IR.IF_EQUATION(branches, IR.Equation[differentiateEquation(e, seeds) for e in eq.elseEquations], eq.source,
                        IR.EquationAttributes(eq.attributes.kind, true, nothing, false))
end

differentiateEquation(eq::IR.Equation, ::Seeds)::IR.Equation =
  throw(NotHandled("differentiating a $(nameof(typeof(eq)))"))
