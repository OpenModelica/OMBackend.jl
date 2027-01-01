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

#= Helpers the passes share: built-in calls, conditions, type queries, names. =#

#= Built-in calls =#

"The call of the built-in `name` with `args`, of type `ty`."
builtinCall(name::Symbol, args::Vector{IR.Expression}, ty::IR.ModelicaType)::IR.CALL =
  IR.CALL(name, args, ty, IR.BUILTIN_CALL)

"`initial()`."
initialCall()::IR.CALL = builtinCall(:initial, IR.Expression[], IR.T_BOOLEAN())

"`change(e)`."
changeCall(e::IR.Expression)::IR.CALL = builtinCall(:change, IR.Expression[e], IR.T_BOOLEAN())

"`edge(e)`."
edgeCall(e::IR.Expression)::IR.CALL = builtinCall(:edge, IR.Expression[e], IR.T_BOOLEAN())

"`pre(e)`, of `e`'s type."
preCall(e::IR.Expression)::IR.CALL = builtinCall(:pre, IR.Expression[e], IR.typeOf(e))

"Whether `e` is a call of one of the built-ins `names`."
isBuiltinCallOf(e::IR.Expression, names::Tuple{Vararg{Symbol}})::Bool =
  e isa IR.CALL && e.attributes.builtin && e.name in names

isInitialCall(e::IR.Expression)::Bool = IR.isBuiltinCall(e, :initial)

#= Conditions, simplified where an operand is a literal =#

"`a and b`; `nothing` is no condition (true)."
function andCondition(a::Union{Nothing, IR.Expression}, b::Union{Nothing, IR.Expression})::Union{Nothing, IR.Expression}
  a === nothing && return b
  b === nothing && return a
  a isa IR.BOOLEAN && return a.value ? b : a
  b isa IR.BOOLEAN && return b.value ? a : b
  return IR.LBINARY(a, IR.AND, b)
end

"`a or b`; `nothing` is no condition."
function orCondition(a::Union{Nothing, IR.Expression}, b::Union{Nothing, IR.Expression})::Union{Nothing, IR.Expression}
  a === nothing && return b
  b === nothing && return a
  a isa IR.BOOLEAN && return a.value ? a : b
  b isa IR.BOOLEAN && return b.value ? b : a
  return IR.LBINARY(a, IR.OR, b)
end

"`not c`."
notCondition(c::IR.Expression)::IR.Expression = c isa IR.BOOLEAN ? IR.BOOLEAN(!c.value) : IR.LUNARY(IR.NOT, c)

"`e == value`, a relation without events."
indexEqualsCondition(e::IR.Expression, value::Int)::IR.Expression = IR.RELATION(e, IR.EQUAL, IR.INTEGER(value), 0)

isFalse(e::Union{Nothing, IR.Expression})::Bool = e isa IR.BOOLEAN && !e.value

#= Types =#

"A discrete-time type: Integer, Boolean or an enumeration, or an array of them."
isDiscreteType(ty::IR.ModelicaType)::Bool =
  IR.elementType(ty) isa IR.DiscreteType

"A continuous type: Real, or an array of Real."
isRealType(ty::IR.ModelicaType)::Bool = IR.elementType(ty) isa IR.T_REAL

isRecordType(ty::IR.ModelicaType)::Bool = ty isa IR.T_RECORD

#= Expressions =#

"Whether `e` is the built-in variable `time`."
isTime(e::IR.Expression)::Bool = e isa IR.CREF && e.cref.name === :time

"""
    rowMajor(sizes) -> Vector{Vector{Int}}

The subscripts of an array of dimensions `sizes`, the last subscript fastest (the order of an
array value's elements, and of the frontend's scalarized elements: `x[1,1]`, `x[1,2]`, ...).
"""
function rowMajor(sizes::Vector{Int})::Vector{Vector{Int}}
  any(==(0), sizes) && return Vector{Int}[]
  local out::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, prod(sizes))
  local index::Vector{Int} = ones(Int, length(sizes))
  for i::Int in eachindex(out)
    out[i] = copy(index)
    local d::Int = length(sizes)
    while d > 0 && index[d] == sizes[d]
      index[d] = 1
      d -= 1
    end
    d == 0 || (index[d] += 1)
  end
  return out
end

"The flat name of `cref` without its subscripts (`c[2].p.T` and `c.p.T[2]` are `c.p.T`; a slice's part keeps its inner ones, `T_SLICE`): the name of the variable it reads."
unsubscriptedName(cref::IR.ComponentRef)::Symbol =
  !IR.hasSubscripts(cref) ? cref.name :
    (length(cref.parts) == 1 && !(cref.parts[1].ty isa IR.T_SLICE)) ? IR.arrayName(cref.parts[1]) : IR.unsubscriptedFlatName(cref.parts)

"The variable a reference is to or into: its own name, else (an element) its array's."
variableNameOf(c::IR.ComponentRef, variables::IR.VariableSet)::Symbol =
  (IR.hasSubscripts(c) && !haskey(variables, c.name)) ? unsubscriptedName(c) : c.name

"""
The subscripts of all parts of `cref`, in order (`c[2].v[3]`: 2, 3; `IR.partSubscripts`): those of the element of an
array variable it names. The dimensions a part does not subscript before a part that does are whole
(`generator.T_s_b[1]` of a component array `generator[4]` with `T_s_b[5]` is `[:, 1]`, MLS 10.5: ScalableTestSuite
PowerSystemStepLoad's component equations; before, `[1]` took `generator[1]`). Not where a part has more subscripts
than its type has dimensions (`c.p.T[2]`, the passes' field of a record array subscripted at its end; a group member's
index) or is a slice or a group: all in order then. Nor in a derivative's reference, which the passes write with its
subscripts at the last part, the leading ones (`\$DER.c.x[\$i]` is der(c[\$i].x), `distributedCref`: `c[2]` with
`x[3]`, a for-equation over the components as OMCompiler writes it; read as `[:, \$i]`, its element 3 of component 1
was `\$DER.c.x[3, 1]`, outside the dimensions [2, 3], and the array route declined the model).
"""
function allSubscripts(cref::IR.ComponentRef)::Vector{IR.Subscript}
  local parts::Vector{IR.CrefPart} = cref.parts
  length(parts) == 1 && return IR.partSubscripts(parts[1])
  local out::Vector{IR.Subscript} = IR.Subscript[]
  if IR.isDerivativeCref(cref) || !_wholeBeforeSubscripted(parts)
    for p::IR.CrefPart in parts
      append!(out, IR.partSubscripts(p))
    end
    return out
  end
  local pending::Int = 0
  for p::IR.CrefPart in parts
    local subs::Vector{IR.Subscript} = IR.partSubscripts(p)
    if !isempty(subs)
      for _ in 1:pending
        push!(out, IR.WHOLE())
      end
      pending = 0
      append!(out, subs)
    end
    pending += length(IR.dimensions(p.ty)) - length(subs)
  end
  return out
end

"""
Whether a part of `parts` has dimensions it does not subscript before a part that subscripts, each part with at most
as many subscripts as its type has dimensions and none a slice or a group (`allSubscripts`).
"""
function _wholeBeforeSubscripted(parts::Vector{IR.CrefPart})::Bool
  local open::Bool = false
  local found::Bool = false
  for p::IR.CrefPart in parts
    (p.ty isa IR.T_SLICE || p.ty isa IR.T_COMPONENTS) && return false
    local n::Int = length(IR.partSubscripts(p))
    local d::Int = length(IR.dimensions(p.ty))
    n <= d || return false
    (open && n > 0) && (found = true)
    n < d && (open = true)
  end
  return found
end

"""
    foldInteger(e)

The value of an Integer expression of literals, `+`, `-` and `*` (`2 - 1` after a loop's
iterator was replaced), of an element of a range or an array literal of them (`(1:2 - 1)[1]`, the
frontend's element of a slice; `{1, 2, 2}[k]`, `{{1, 2, 2}}[1, k]`) and of a sum of them over a range
(`sum({1, 2, 2}[k] for k in 1:(1 - 1))`, Buildings' layer offsets of `conExtWin[1].opa.Q_flow`: 0);
`nothing` for another.
"""
function foldInteger(e::IR.Expression)::Union{Nothing, Int}
  e isa IR.INTEGER && return e.value
  if e isa IR.SUBSCRIPTED && e.exp isa IR.RANGE && length(e.subscripts) == 1 && e.subscripts[1] isa IR.INDEX
    local values::Union{Nothing, StepRange{Int, Int}} = literalRange(e.exp)
    local k::Union{Nothing, Int} = foldInteger(e.subscripts[1].exp)
    return (values === nothing || k === nothing || !(1 <= k <= length(values))) ? nothing : values[k]
  end
  if e isa IR.SUBSCRIPTED && e.exp isa IR.ARRAY && all(s -> s isa IR.INDEX, e.subscripts)
    #= an index per level of the literal (`{{1, 2, 2}}[1, k]`: an array of components' layer sizes) =#
    local x::IR.Expression = e.exp
    for s::IR.Subscript in e.subscripts
      local j::Union{Nothing, Int} = foldInteger((s::IR.INDEX).exp)
      (x isa IR.ARRAY && j !== nothing && 1 <= j <= length(x.elements)) || return nothing
      x = x.elements[j]
    end
    return foldInteger(x)
  end
  if e isa IR.REDUCTION && e.reducer === :sum && length(e.iterators) == 1
    local over::Union{Nothing, StepRange{Int, Int}} = literalRange(e.iterators[1].range)
    over === nothing && return nothing
    local total::Int = 0
    local at::Dict{Symbol, Int} = Dict{Symbol, Int}()
    for v::Int in over
      at[e.iterators[1].name] = v
      local x::Union{Nothing, Int} = foldInteger(substituteIterators(e.body, at))
      x === nothing && return nothing
      total += x
    end
    return total
  end
  if e isa IR.UNARY && e.op === IR.UMINUS
    local v = foldInteger(e.exp)
    return v === nothing ? nothing : -v
  end
  if e isa IR.BINARY && e.op in (IR.ADD, IR.SUB, IR.MUL)
    local (a, b) = (foldInteger(e.exp1), foldInteger(e.exp2))
    (a === nothing || b === nothing) && return nothing
    return e.op === IR.ADD ? a + b : e.op === IR.SUB ? a - b : a * b
  end
  return nothing
end

"""
    substituteIterators(e, values)

`e` with the iterators of `values` (name => value) replaced by their values (`x[i]` with
`i = 2` is the reference to the variable `x[2]`; `x[i + 1]` the reference to `x[3]` where 3 is
within the size of `x`, `subscriptsInBounds`).
"""
function substituteIterators(e::IR.Expression, values::Dict{Symbol, Int})::IR.Expression
  isempty(values) && return e
  local replace = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return x
    IR.hasSubscripts(x.cref) && return subscriptsInBounds(x)
    length(x.cref.parts) == 1 || return x
    local value::Union{Nothing, Int} = get(values, x.cref.name, nothing)
    return value === nothing ? x : IR.INTEGER(value)
  end
  return IR.mapExp(replace, e)
end

"""
    subscriptsInBounds(x)

`x` with each index subscript that is an Integer constant expression folded to its literal
where the value is within the dimension's known size: `c[i + 1]` of a comprehension at `i = 1`
is the variable `c[2]`. Kept as an expression, the read named the whole array, an array of
eliminated elements of no variable (MSL BranchingDynamicPipes' `dps_fg` over
`crossAreas[i + 1]`). A value out of the size (`x[i - 1]` at `i = 1` in a branch not taken) or
a dimension of unknown size keeps the subscript.
"""
function subscriptsInBounds(x::IR.CREF)::IR.CREF
  local parts::Vector{IR.CrefPart} = x.cref.parts
  for (k::Int, p::IR.CrefPart) in enumerate(x.cref.parts)
    local subs::Vector{IR.Subscript} = subscriptsInBounds(p.subscripts, p.ty)
    subs === p.subscripts && continue
    parts === x.cref.parts && (parts = copy(x.cref.parts))
    parts[k] = IR.CrefPart(p.name, subs, p.ty)
  end
  return parts === x.cref.parts ? x : IR.CREF(IR.ComponentRef(parts), x.ty)
end

"The subscripts `subs` of a part of the type `ty`, each index in bounds folded; `subs` itself where none is."
function subscriptsInBounds(subs::Vector{IR.Subscript}, ty::IR.ModelicaType)::Vector{IR.Subscript}
  (ty isa IR.T_ARRAY && any(s -> s isa IR.INDEX && !(s.exp isa IR.INTEGER), subs)) || return subs
  local dims::Vector{IR.Dimension} = ty.dimensions
  local folded::Vector{IR.Subscript} =
    IR.Subscript[k <= length(dims) ? indexInBounds(s, IR.dimensionSize(dims[k])) : s for (k, s) in enumerate(subs)]
  return any(k -> folded[k] !== subs[k], eachindex(subs)) ? folded : subs
end

"The index `s` as a literal where it folds to an Integer within `1:size`; `s` itself otherwise."
function indexInBounds(s::IR.Subscript, size::Union{Nothing, Int})::IR.Subscript
  (s isa IR.INDEX && !(s.exp isa IR.INTEGER) && size !== nothing) || return s
  local v::Union{Nothing, Int} = foldInteger(s.exp)
  return (v === nothing || !(1 <= v <= size)) ? s : IR.INDEX(IR.INTEGER(v))
end

"""
    subscriptWithIterators(s, values) -> Subscript

The subscript `s` with the iterators of `values` replaced (`substituteIterators`): an index's expression, a slice's
(`x[i:5]` at `i = 2` is `x[2:5]`: a sum over a slice by a comprehension's iterator, Buildings' DHC FlowDistribution).
"""
subscriptWithIterators(s::IR.INDEX, values::Dict{Symbol, Int})::IR.Subscript = IR.INDEX(substituteIterators(s.exp, values))
subscriptWithIterators(s::IR.SLICE, values::Dict{Symbol, Int})::IR.Subscript = IR.SLICE(substituteIterators(s.exp, values))
subscriptWithIterators(s::IR.Subscript, ::Dict{Symbol, Int})::IR.Subscript = s

"`cref` with its index subscripts folded to literals where they are integer constants."
function foldSubscripts(cref::IR.ComponentRef)::IR.ComponentRef
  local parts::Vector{IR.CrefPart} = cref.parts
  for (k::Int, p::IR.CrefPart) in enumerate(cref.parts)
    local folded::Vector{IR.Subscript} = foldedSubscripts(p.subscripts)
    folded === p.subscripts && continue
    parts === cref.parts && (parts = copy(cref.parts))
    parts[k] = IR.CrefPart(p.name, folded, p.ty)
  end
  #= the name is made anew only where a subscript changed =#
  return parts === cref.parts ? cref : IR.ComponentRef(parts)
end

"The subscripts `subs`, each index that is an integer constant as its literal; `subs` itself where none changes."
function foldedSubscripts(subs::Vector{IR.Subscript})::Vector{IR.Subscript}
  local out::Vector{IR.Subscript} = subs
  for (k::Int, s::IR.Subscript) in enumerate(subs)
    (s isa IR.INDEX && !(s.exp isa IR.INTEGER)) || continue
    local v::Union{Nothing, Int} = foldInteger(s.exp)
    v === nothing && continue
    out === subs && (out = copy(subs))
    out[k] = IR.INDEX(IR.INTEGER(v))
  end
  return out
end

"`e` with `initial()` replaced by `value`."
replaceInitial(@nospecialize(e::IR.Expression), value::Bool)::IR.Expression =
  IR.mapExp((@nospecialize(x::IR.Expression)) -> isInitialCall(x) ? IR.BOOLEAN(value) : x, e)

"""
    literalRange(e) -> Union{Nothing, StepRange{Int, Int}}

The values of a range of Integer literals (`1:n - 1` once `n` is folded; `1:n` with a parameter `n` is not);
`nothing` for another expression. `rangeValues` without the vector.
"""
function literalRange(@nospecialize(e::IR.Expression))::Union{Nothing, StepRange{Int, Int}}
  e isa IR.RANGE || return nothing
  local start::Union{Nothing, Int} = foldInteger(e.start)
  local stop::Union{Nothing, Int} = foldInteger(e.stop)
  local step::Union{Nothing, Int} = e.step === nothing ? 1 : foldInteger(e.step)
  (start === nothing || stop === nothing || step === nothing || step == 0) && return nothing
  return start:step:stop
end

"""
    rangeValues(range)

The values of a range of Integer literals, `a:b` or `a:s:b`; `nothing` for another.
"""
function rangeValues(range::IR.Expression)::Union{Nothing, Vector{Int}}
  local values::Union{Nothing, StepRange{Int, Int}} = literalRange(range)
  return values === nothing ? nothing : collect(values)
end

"The references `e` reads, those inside `pre()` (values before the event) left out."
crefsReadOutsidePre(e::IR.Expression)::Vector{IR.ComponentRef} = crefsReadOutsidePre!(IR.ComponentRef[], e)

"The references `e` reads outside `pre()`, pushed onto `out`."
function crefsReadOutsidePre!(out::Vector{IR.ComponentRef}, e::IR.Expression)::Vector{IR.ComponentRef}
  IR.isBuiltinCall(e, :pre) && return out
  e isa IR.CREF && push!(out, e.cref)
  for c::IR.Expression in IR.children(e)
    crefsReadOutsidePre!(out, c)
  end
  return out
end

"The names of the variables `e` reads, those inside `pre()` (values before the event) left out."
namesReadOutsidePre(e::IR.Expression)::Vector{Symbol} = Symbol[c.name for c in crefsReadOutsidePre(e)]

"The relations in `e`, each once (structurally), in a bottom-up order."
function relationsIn(@nospecialize(e::IR.Expression))::Vector{IR.RELATION}
  return relationsIn!(IR.RELATION[], e)
end

"`relationsIn` of `x` onto `out`: the subexpressions' relations first."
function relationsIn!(out::Vector{IR.RELATION}, @nospecialize(x::IR.Expression))::Vector{IR.RELATION}
  for c::IR.Expression in IR.children(x)
    relationsIn!(out, c)
  end
  x isa IR.RELATION && !(x in out) && push!(out, x)
  return out
end

"""
    hasContinuousOperand(rel, known)

Whether the relation `rel` reads a continuous Real variable that is not in `known` (the
parameters and constants): a relation with a zero crossing.
"""
hasContinuousOperand(rel::IR.Expression, known::Set{Symbol})::Bool =
  IR.anyExp(x -> x isa IR.CREF && !(x.cref.name in known) && isRealType(x.ty), rel)

"The names of the parameters and constants of `variables`."
knownNames(variables::IR.VariableSet)::Set{Symbol} = Set{Symbol}(v.name for v in variables if IR.isKnown(v))

"""
The built-ins whose value jumps where their argument crosses an integer: outside when-clauses and `noEvent()` they
make events (MLS, "Event Triggering Mathematical Functions").
"""
const EVENT_FUNCTIONS = (:integer, :floor, :ceil, :div, :mod, :rem)

"""
    readsContinuousTime(e, variables, known)

Whether `e` reads, outside `pre()`, `time` or a Real variable that is no parameter or constant (`known`) and no
discrete one of `variables`: an event function of it makes events.
"""
function readsContinuousTime(e::IR.Expression, variables::IR.VariableSet, known::Set{Symbol})::Bool
  local hit::Base.RefValue{Bool} = Ref(false)
  IR.mapExpTopDown(e) do x::IR.Expression
    IR.isBuiltinCall(x, :pre) && return (x, false)
    if x isa IR.CREF && isRealType(x.ty) && !(x.cref.name in known)
      local v::Union{Nothing, IR.Variable} = get(variables, x.cref.name, nothing)
      (v !== nothing && v.kind isa IR.DISCRETE) || (hit[] = true)
    end
    return (x, !hit[])
  end
  return hit[]
end

"""
    legacyName(cref)

The previous backend's name of a reference (BDAE's `string` of a reference): the parts
joined by `_`, each subscript in brackets of its own, an enumeration literal as its type's
last name, the literal and its index (`Logic.'1'(4)`): `a.b[1,2]` was `a_b[1][2]`. Where an
order sorted by name must be the previous one, and the names of the simulation code.
"""
function legacyName(cref::IR.ComponentRef)::String
  local io = IOBuffer()
  for (i, p) in enumerate(cref.parts)
    i > 1 && print(io, '_')
    print(io, p.name)
    #= a slice's inner subscripts (`T[1,2]`, `T_SLICE`, splitInner!) each in brackets of its own, as subscripts are =#
    p.ty isa IR.T_SLICE && foreach(k::Int -> print(io, '[', k, ']'), (p.ty::IR.T_SLICE).inner)
    for sub in p.subscripts
      print(io, '[')
      printLegacySubscript(io, sub)
      print(io, ']')
    end
  end
  return String(take!(io))
end

function printLegacySubscript(io::IO, s::IR.Subscript)
  if s isa IR.INDEX && s.exp isa IR.ENUM_LITERAL
    local segments = split(String(s.exp.ty.name), '.')
    print(io, segments[end], '.', s.exp.name, '(', s.exp.index, ')')
  elseif s isa IR.INDEX && (s.exp isa IR.INTEGER || s.exp isa IR.BOOLEAN)
    print(io, s.exp.value)
  else
    print(io, IR.toString(s))
  end
end
