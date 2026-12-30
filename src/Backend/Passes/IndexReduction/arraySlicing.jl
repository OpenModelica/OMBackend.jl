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
#= Slicing in the array form of a plan: an array whose elements the plan treats differently (a boundary element, the
   planar loops' positions of which two of three are differentiated) is split into its element variables, with the
   arrays derived from it or it from (`$DER.x` of x: one family), and the for-equations that read it unrolled; the
   other arrays and equations stay as they are, and the plan, made on the same element view, is committed again
   (`reduceIndexArrays!`). The element variables are the element view's (`scalarizeArrays`): their names and
   attributes those of the scalarized model. =#

"""
    familyBase(name, variables) -> Symbol

The array a backend-made array is made of, through its prefixes (`x` of `\$DER.\$DER.x`); the array itself for
another.
"""
function familyBase(name::Symbol, variables::IR.VariableSet)::Symbol
  local current::Symbol = name
  while true
    local v::Union{Nothing, IR.Variable} = get(variables, current, nothing)
    v === nothing && return current
    local from::Union{Nothing, Tuple{Vector{IR.CrefPart}, Symbol}} = derivedFrom(v, variables)
    from === nothing && return current
    current = from[2]
  end
end

"""
    readsArrays(eq, arrays, containers, names) -> Bool

Whether the equation `eq` reads one of the arrays `arrays` (by any subscripts, or whole), or a whole record or array
that contains one (`containers`, `arrayContainers`: a record argument `G[\$c].frame.R` whose field `R.T` is split).
`names`: the references' array names made (`arrayNameOf`).
"""
function readsArrays(eq::IR.Equation, arrays::Set{Symbol}, containers::Set{Symbol},
                     names::IdDict{Vector{IR.CrefPart}, Symbol})::Bool
  return IR.anyExp(eq) do x::IR.Expression
    x isa IR.CREF || return false
    local name::Symbol = readName(x, names)
    return name in arrays || (x.ty isa Union{IR.T_RECORD, IR.T_ARRAY} && name in containers)
  end
end

"The names that contain one of the arrays `arrays` (their prefixes up to a `.`: the records and components around them)."
function arrayContainers(arrays::Set{Symbol})::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  for a in arrays
    local name::String = String(a)
    local depth::Int = 0
    for (i, c) in pairs(name)
      c == '[' && (depth += 1)
      c == ']' && (depth -= 1)
      (c == '.' && depth == 0) && push!(out, Symbol(name[1:prevind(name, i)]))
    end
  end
  return out
end

"""
    splitReference(x, E, split, variables) -> Expression

A reference of an unrolled equation (in the element view's form, `scalarEquations!`) in the split model's form: an
element of a split array its element variable's (the element view's reference), an element of another array a
reference into that array (`arrayReference`); a whole split array (a call's argument) the array of its elements.
"""
function splitReference(x::IR.Expression, E::Elements, split::Set{Symbol}, variables::IR.VariableSet)::IR.Expression
  x isa IR.CREF || return x
  local element::Union{Nothing, Tuple{Symbol, Int}} = get(E.array, x.cref.name, nothing)
  element === nothing && return wholeSplitArray(x, E, split)
  element[1] in split && return IR.CREF(E.arrays[element[1]].crefs[element[2]], x.ty)
  return arrayReference(x, E, variables)
end

"""
    wholeSplitArray(x, E, split) -> Expression

A reference to a whole split array of one dimension as the array of its element variables; another as it is.
NotHandled for a whole split array of more dimensions.
"""
function wholeSplitArray(x::IR.CREF, E::Elements, split::Set{Symbol})::IR.Expression
  (!IR.hasSubscripts(x.cref) && x.cref.name in split) || return x
  local sizes::Vector{Int} = E.sizes[x.cref.name]
  length(sizes) == 1 || throw(NotHandled("the whole split array $(x.cref.name) of $(length(sizes)) dimensions"))
  local element::IR.ModelicaType = IR.elementType(x.ty)
  return IR.ARRAY(IR.Expression[IR.CREF(c, element) for c in E.arrays[x.cref.name].crefs],
                  IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(sizes[1])]))
end

"The origin of an unrolled equation's one element equation, relative to it (`ScalarCache`): a scalar equation's."
const UNROLLED_ORIGIN = EquationOrigin(0)

"The array (or scalar) a row solves an element of, and the place in its body it is solved through (`solvedReference`)."
const SolvedElement = Tuple{Symbol, Int}

"The `SolvedElement` of each row of an equation, by the row's (path, iteration) (`solvedRanges`)."
const SolvedAt = Dict{Tuple{Vector{Int}, Vector{Int}}, SolvedElement}

"A row that solves no derivative (`solvedFlags!`)."
const NOT_SOLVED = (Symbol(""), 0)

"The place (in `IR.foreachExp`'s order) of the first reference of `body` that is the element `d` at the iterators' `values`; 0 for none."
function solvedReference(body::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, d::Symbol, E::Elements)::Int
  local k::Base.RefValue{Int} = Ref(0)
  for side in (body.lhs, body.rhs)
    #= in `IR.foreachExp`'s order, up to the first =#
    local found::Bool = IR.anyExp(side) do x::IR.Expression
      x isa IR.CREF || return false
      k[] += 1
      return isElementAt(x, values, d, E)
    end
    found && return k[]
  end
  return 0
end

"""
    solvedRanges(model, view, solution, equations) -> Dict{Int, Vector{IR.Equation}}

Of the for-equations `equations` (indices in `model`'s partition), those whose bodies the element view `view` solves
a derivative from at some iterations only, or solves elements of different arrays from (`solution`; MSL EngineV6: a
cylinder's frame in the crankshaft's loop, cylinders 3 and 6 of 6), each as the for-equations over the runs of its
iterations that solve alike (`solvedRuns`): a split round takes them in place of unrolling them (`splitEquations`).
"""
function solvedRanges(model::IR.Model, view::Scalarized, solution::DerivativeSolution,
                      equations::Vector{Int})::Dict{Int, Vector{IR.Equation}}
  local out::Dict{Int, Vector{IR.Equation}} = Dict{Int, Vector{IR.Equation}}()
  isempty(equations) && return out
  local wanted::Set{Int} = Set{Int}(equations)
  local E::Elements = view.elements
  local partition::IR.Partition = model.continuous[1]
  #= each row's solved array (or scalar) and the reference of its body it is solved through, by (path, iteration) =#
  local solved::Dict{Int, SolvedAt} = Dict{Int, SolvedAt}()
  for d in keys(solution.resolved)
    local o::EquationOrigin = view.origins[solution.equationOf[d]]
    (o.equation in wanted && isempty(o.element)) || continue
    local eq::IR.Equation = partition.equations[o.equation]
    eq isa IR.FOR_EQUATION || continue
    local (body::IR.Equation, iterators::Vector{Symbol}) = bodyAt(eq, o.path)
    body isa IR.SCALAR_EQUATION || continue
    local at::Int = solvedReference(body, Dict{Symbol, Int}(zip(iterators, o.iteration)), d, E)
    local of::Union{Nothing, Tuple{Symbol, Int}} = get(E.array, d, nothing)
    get!(() -> SolvedAt(), solved, o.equation)[(o.path, o.iteration)] = (of === nothing ? d : of[1], at)
  end
  for (i, rows) in solved
    local eq::IR.Equation = partition.equations[i]
    eq isa IR.FOR_EQUATION || continue
    local runs::Union{Nothing, Vector{IR.Equation}} = solvedRuns(eq, rows, Int[], Int[])
    (runs === nothing || (length(runs) == 1 && runs[1] === eq)) && continue
    out[i] = runs
  end
  return out
end

"""
    solvedRuns(eq, solved, path, iteration) -> Union{Nothing, Vector{IR.Equation}}

The for-equation `eq` (at `path` in its equation, inside the iterations `iteration`) as for-equations over the runs
of its iterator's values at which its bodies solve a derivative alike (`solved`: the array each row solves an element
of, by (path, iteration)): in each, a body solves elements of one array at all of its iterations or none at any, a
for-equation in it split the same way. In the order of the iterations: the element view's rows keep theirs. `[eq]` where it solves alike throughout;
`nothing` for a range that is not of literals or a body that is neither a scalar nor a for-equation.
"""
function solvedRuns(eq::IR.FOR_EQUATION, solved::SolvedAt, path::Vector{Int},
                    iteration::Vector{Int})::Union{Nothing, Vector{IR.Equation}}
  local range::Union{Nothing, StepRange{Int, Int}} = literalRange(foldTree(eq.iterator.range))
  range === nothing && return nothing
  #= the rows' solved arrays at each value, by body =#
  local flags::Vector{Vector{Vector{SolvedElement}}} = Vector{Vector{Vector{SolvedElement}}}(undef, length(range))
  for (i::Int, v::Int) in enumerate(range)
    local at::Vector{Vector{SolvedElement}} = Vector{Vector{SolvedElement}}(undef, length(eq.body))
    for (b, body) in enumerate(eq.body)
      local f::Vector{SolvedElement} = SolvedElement[]
      solvedFlags!(f, body, solved, vcat(path, b), vcat(iteration, v)) || return nothing
      at[b] = f
    end
    flags[i] = at
  end
  #= runs of positions that solve alike =#
  local out::Vector{IR.Equation} = IR.Equation[]
  local start::Int = 1
  for k in 1:length(range)
    (k == length(range) || flags[k + 1] != flags[start]) || continue
    local values::StepRange{Int, Int} = range[start]:step(range):range[k]
    local whole::Bool = start == 1 && k == length(range)
    local iterator::IR.Iterator = whole ? eq.iterator :
      IR.Iterator(eq.iterator.name, IR.RANGE(IR.INTEGER(first(values)), step(values) == 1 ? nothing : IR.INTEGER(step(values)),
                                             IR.INTEGER(last(values)), IR.T_ARRAY(IR.T_INTEGER(), IR.Dimension[IR.DIM_SIZE(length(values))])))
    local body::Vector{IR.Equation} = IR.Equation[]
    local changed::Bool = !whole
    for (b, inner) in enumerate(eq.body)
      local f::Vector{SolvedElement} = flags[start][b]
      if inner isa IR.FOR_EQUATION && !allequal(f)
        local split::Union{Nothing, Vector{IR.Equation}} = solvedRuns(inner, solved, vcat(path, b), vcat(iteration, range[start]))
        split === nothing && return nothing
        append!(body, split)
        changed = true
      else
        push!(body, inner)
      end
    end
    push!(out, changed ? IR.FOR_EQUATION(iterator, IR.Equation[IR.copyEquation(x) for x in body], eq.source, eq.attributes) : eq)
    start = k + 1
  end
  return out
end

"""
The arrays the rows of `eq` at `path` and `iteration` solve an element of (`solvedRuns`; `NOT_SOLVED` for none), in
their order, into `f`; false for an equation of another kind than a scalar or a for-equation over literals.
"""
function solvedFlags!(f::Vector{SolvedElement}, eq::IR.Equation, solved::SolvedAt, path::Vector{Int},
                      iteration::Vector{Int})::Bool
  if eq isa IR.SCALAR_EQUATION
    push!(f, get(solved, (path, iteration), NOT_SOLVED))
    return true
  end
  eq isa IR.FOR_EQUATION || return false
  local range::Union{Nothing, StepRange{Int, Int}} = literalRange(foldTree(eq.iterator.range))
  range === nothing && return false
  for v in range, (b, body) in enumerate(eq.body)
    solvedFlags!(f, body, solved, vcat(path, b), vcat(iteration, v)) || return false
  end
  return true
end

"""
    splitEquations(equations, E, split, unroll, variables; cache) -> Vector{IR.Equation}

The equations of a partition with the arrays `split` split: an equation that reads one or a record around one (or
whose index is in `unroll`, a for-equation differentiated unequally) unrolled into the element view's equations
(`scalarEquations!`; copies of those `cache` has of it, all written: the view's), its references then in the split
model's form (`splitReference`); another as it is. An unrolled scalar equation's element equation in the next view is
the row it was made of, put into `cache` (EngineV6: 8.5k rows not scalarized again over 5 rounds). `ranges`: the
for-equations an equation of `unroll` is taken as instead (`solvedRanges`), where it reads no split array.
"""
function splitEquations(equations::Vector{IR.Equation}, E::Elements, split::Set{Symbol}, unroll::Set{Int},
                        variables::IR.VariableSet; cache::Union{Nothing, ScalarCache} = nothing,
                        ranges::Dict{Int, Vector{IR.Equation}} = Dict{Int, Vector{IR.Equation}}())::Vector{IR.Equation}
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(equations))
  local containers::Set{Symbol} = arrayContainers(split)
  for (i, eq) in enumerate(equations)
    local reads::Bool = readsArrays(eq, split, containers, E.arrayNames)
    #= a for-equation over the runs of its iterations that solve alike (`solvedRanges`), not unrolled =#
    if haskey(ranges, i) && !reads
      append!(out, ranges[i])
      continue
    end
    if !(i in unroll) && !reads
      push!(out, eq)
      continue
    end
    local unrolled::Vector{IR.Equation} = IR.Equation[]
    local entry::Union{Nothing, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}} =
      cache === nothing ? nothing : get(cache, eq, nothing)
    if entry !== nothing && (eq isa IR.FOR_EQUATION || allWritten(entry[1]))
      #= the rows a view left unwritten (a body's) written from the body =#
      local rows::Vector{IR.Equation} = entry[1]
      resize!(unrolled, length(rows))
      for k::Int in eachindex(rows)
        unrolled[k] = isassigned(rows, k) ? rows[k] : rowOfBody(eq::IR.FOR_EQUATION, entry[2][k], E)
      end
    else
      scalarEquations!(unrolled, EquationOrigin[], eq, EquationOrigin(i), NO_ITERATORS, written(E))
    end
    local before::Int = length(out)
    resize!(out, before + length(unrolled))
    for (k::Int, u::IR.Equation) in enumerate(unrolled)
      local made::IR.Equation =
        IR.mapEquation!(x::IR.Expression -> splitReference(x, E, split, variables), IR.copyEquation(u))
      out[before + k] = made
      #= its element equation in the next view: the row it is made of (`splitReference` undone by the scalarization) =#
      (cache === nothing || !(made isa IR.SCALAR_EQUATION)) || (cache[made] = (IR.Equation[u], EquationOrigin[UNROLLED_ORIGIN]))
    end
  end
  return out
end

"""
    innerSplittable(model, name) -> Bool

Whether the array `name` of the model is one of rolled components (its first part rolled, `IR.isRolled`) of more
dimensions than the instances'.
"""
function innerSplittable(model::IR.Model, name::Symbol)::Bool
  local v::Union{Nothing, IR.Variable} = get(model.variables, name, nothing)
  v === nothing && return false
  return IR.isRolled(v.cref.parts[1].ty) && length(IR.dimensions(v.ty)) > 1
end

"""
    sliceParts(parts, t) -> Vector{CrefPart}

The parts after the instances' of a rolled array's reference as its slice `t`'s (the inner subscripts), without
subscripts: each part that carries inner dimensions a slice part (`T_SLICE`) with its share of `t`, in order: the last
part where it is the array (`T[1,2]` of `G.b.T`), a part in the middle where the dimension is an array of components'
(`R[1].p.i` of `line1|line2.R.p.i`, R the line's resistors: with the subscripts all on the last part the part `R` kept
its dimension, "its reference of more dimensions than 1", MSL's lines, plugs and terminal boxes). NotHandled where
the parts' dimensions are not those of `t`.
"""
function sliceParts(parts::AbstractVector{IR.CrefPart}, t::Vector{Int})::Vector{IR.CrefPart}
  local out::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(parts))
  local k::Int = 0
  for (j::Int, p::IR.CrefPart) in enumerate(parts)
    local n::Int = length(IR.dimensions(p.ty))
    if n == 0
      out[j] = IR.CrefPart(p.name, IR.Subscript[], p.ty)
      continue
    end
    k + n <= length(t) ||
      throw(NotHandled("a slice by $(length(t)) inner subscripts of a reference of more inner dimensions"))
    out[j] = IR.CrefPart(p.name, IR.Subscript[], IR.T_SLICE(t[(k + 1):(k + n)], p.ty))
    k += n
  end
  k == length(t) ||
    throw(NotHandled("a slice by $(length(t)) inner subscripts of a reference of $(k) inner dimensions"))
  return out
end

"""
    sliceCref(cref, t) -> ComponentRef

The reference of the slice `t` (the inner subscripts) of the array of reference `cref` (without subscripts): the parts
that carry the inner dimensions of type `T_SLICE` (`sliceParts`), named with them (`G.b.T[1,2]`,
`line1|line2.R[1].p.i`), as an element of the instance is (`cylinder3.b.T[1,2]`); of a reference of one part that
part; of a derivative (`\$DER.G.b.T`) the derivative of the slice's (`\$DER.G.b.T[1,2]`, `\$DER.line1|line2.L[1].i`:
its elements the derivatives of the slice's elements by name).
"""
function sliceCref(cref::IR.ComponentRef, t::Vector{Int})::IR.ComponentRef
  #= a derivative's (of any order, `\$DER.\$DER.x`): its operators before the slice of what they are of =#
  IR.isDerivativeCref(cref) &&
    return IR.withOperatorsOf(cref, sliceCref(IR.ComponentRef(cref.parts[IR.operandStart(cref):end]), t))
  local last::IR.CrefPart = cref.parts[end]
  length(cref.parts) == 1 &&
    return IR.ComponentRef(IR.CrefPart[IR.CrefPart(last.name, IR.Subscript[], IR.T_SLICE(t, last.ty))])
  return IR.ComponentRef(IR.CrefPart[cref.parts[1]; sliceParts(@view(cref.parts[2:end]), t)])
end

"""
    sliceable(cref, t) -> Bool

Whether `sliceCref(cref, t)` has the slice `t` (else NotHandled): a reference of one part (of a derivative, its
operand's), or one whose parts after the first have `length(t)` inner dimensions in all (`sliceParts`). Asked first
where a reference may not be a slice's (`slicedCref`: MSL EngineV6, 402 throws a round, 0.16 ms each).
"""
function sliceable(cref::IR.ComponentRef, t::Vector{Int})::Bool
  local start::Int = IR.isDerivativeCref(cref) ? IR.operandStart(cref) : 1
  start == length(cref.parts) && return true
  local n::Int = 0
  for k::Int in (start + 1):length(cref.parts)
    n += length(IR.dimensions(cref.parts[k].ty))
  end
  return n == length(t)
end

"""
The slice references of a split (`splitInner!`) by array name and inner subscripts: `sliceCref` of the array's
reference without subscripts, made once for its references (MSL EngineV6: 3324 references a round, 3 names made each).
"""
const SliceReferences = Dict{Tuple{Symbol, Vector{Int}}, IR.ComponentRef}

"The type of a reference's part without its subscripts (`IR.unsubscriptedPart`): a member's its group's."
unsubscriptedType(t::IR.T_MEMBER)::IR.ModelicaType = t.components
unsubscriptedType(t::IR.ModelicaType)::IR.ModelicaType = t

"`sliceable` of `cref` without its subscripts (`IR.withoutSubscripts`), without making it."
function unsubscriptedSliceable(cref::IR.ComponentRef, t::Vector{Int})::Bool
  local start::Int = IR.isDerivativeCref(cref) ? IR.operandStart(cref) : 1
  start == length(cref.parts) && return true
  local n::Int = 0
  for k::Int in (start + 1):length(cref.parts)
    n += length(IR.dimensions(unsubscriptedType(cref.parts[k].ty)))
  end
  return n == length(t)
end

"""
    splitInner!(model, bases, names) -> Dict{Symbol, Vector{Symbol}}

The rolled arrays `bases`, with the arrays derived from them (`\$DER.`), split along their inner dimensions: one array
over the instances per inner subscript (`G.b.T[1,2]`, its elements `cylinder3.b.T[1,2]` as before), its kind, binding
and attributes the slice's; the references with literal inner subscripts the slices' elements, a reference by the
instance only the array literal of the slices; the for-equations whose iterators subscript an inner dimension unrolled
over them (`unrollIterators`). The model changed in place. Returned: each split array's slices by name, in the
row-major order of the inner subscripts.
"""
function splitInner!(model::IR.Model, bases::Set{Symbol}, names::IdDict{Vector{IR.CrefPart}, Symbol})::Dict{Symbol, Vector{Symbol}}
  #= each family member's slices: name => inner sizes =#
  local family::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for v in model.variables
    familyBase(v.name, model.variables) in bases || continue
    family[v.name] = knownSizes(v.ty, "the array $(v.name)")[2:end]
  end
  #= the members' references, their slices' named by them (`sliceCref`) =#
  local crefOf::Dict{Symbol, IR.ComponentRef} = Dict{Symbol, IR.ComponentRef}(v.name => v.cref for v in model.variables if haskey(family, v.name))
  #= the variables: each member by its slices, in its place =#
  local out::Vector{IR.Variable} = IR.Variable[]
  local slices::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}()
  for v in model.variables
    if !haskey(family, v.name)
      push!(out, v)
      continue
    end
    local sizes::Vector{Int} = family[v.name]
    local n::Int = knownSizes(v.ty, "the array $(v.name)")[1]
    local element::IR.ModelicaType = IR.elementType(v.ty)
    local places::Vector{Vector{Int}} = rowMajor(sizes)
    local own::Vector{Symbol} = Vector{Symbol}(undef, length(places))
    slices[v.name] = own
    for (i::Int, t::Vector{Int}) in enumerate(places)
      local cref::IR.ComponentRef = sliceCref(v.cref, t)
      own[i] = cref.name
      local a::IR.VariableAttributes = v.attributes
      local attributes::IR.VariableAttributes =
        IR.VariableAttributes(sliceValue(a.start, n, t), sliceValue(a.fixed, n, t), sliceValue(a.nominal, n, t),
                              sliceValue(a.min, n, t), sliceValue(a.max, n, t), sliceValue(a.unit, n, t),
                              sliceValue(a.displayUnit, n, t), sliceValue(a.quantity, n, t), a.stateSelect)
      push!(out, IR.Variable(cref, IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(n)]), slicedKind(v.kind, crefOf, t),
                             sliceValue(v.binding, n, t), attributes, v.direction, v.isProtected, v.connector, v.source,
                             v.origin))
    end
  end
  empty!(model.variables)
  sizehint!(model.variables, length(out))
  for v::IR.Variable in out
    push!(model.variables, v)
  end
  local partition::IR.Partition = model.continuous[1]
  local sliceRefs::SliceReferences = SliceReferences()
  partition.equations = IR.Equation[slicedEquation(eq, family, names, sliceRefs) for eq in partition.equations]
  partition.initialEquations = IR.Equation[slicedEquation(eq, family, names, sliceRefs) for eq in partition.initialEquations]
  local unknowns::Vector{Symbol} = sizehint!(Symbol[], length(partition.unknowns))
  for u in partition.unknowns
    local its::Union{Nothing, Vector{Symbol}} = get(slices, u, nothing)
    its === nothing ? push!(unknowns, u) : append!(unknowns, its)
  end
  empty!(partition.unknowns); append!(partition.unknowns, unknowns)
  return slices
end

"""
    slicedCref(cref, isVariable) -> Union{Nothing, IR.ComponentRef}

A reference to an element of an array split along its inner dimensions (`splitInner!`) as the reference to the
slice's element: `G[\$c].f.R.T[2, 1]` (an inlined body's field) is `G[\$c].f.R.T[2,1]` (the last part's literal
subscripts its slice's, `T_SLICE`), a derivative's likewise (`\$DER.G.f.R.T[\$c, 2, 1]` is `\$DER.G.f.R.T[2,1][\$c]`, on its last part).
`nothing` where no such slice is a variable (`isVariable` of its name).
"""
function slicedCref(cref::IR.ComponentRef, isVariable::Function)::Union{Nothing, IR.ComponentRef}
  local last::IR.CrefPart = cref.parts[end]
  #= a derivative's element, its subscripts all on its last part (`\$DER.line1|line2.L.i[\$c, 1]`): the derivative of
     the slice (`sliceCref`: `\$DER.line1|line2.L[1].i`) by the subscripts before the literal inner ones =#
  if IR.isDerivativeCref(cref)
    #= the reference without subscripts made where it has a slice (MSL EngineV6: 7644 of 7839 references have none) =#
    local bare::Union{Nothing, IR.ComponentRef} = nothing
    for j in 0:length(last.subscripts) - 1
      local innerOf::Union{Nothing, Vector{Int}} = IR.literalIndices(last.subscripts, j + 1)
      innerOf === nothing && continue
      unsubscriptedSliceable(cref, innerOf) || continue
      bare === nothing && (bare = IR.withoutSubscripts(cref))
      local slice::IR.ComponentRef = sliceCref(bare, innerOf)
      isVariable(slice.name) && return IR.withLastSubscripts(slice, last.subscripts[1:j])
    end
    return nothing
  end
  #= the parts after the first each by all of its dimensions' literal subscripts (`line[\$c].R[1].p.i`): a slice
     whose inner dimensions are those parts' (`sliceParts`) =#
  if length(cref.parts) > 1
    #= the parts made from the first one sliced (EngineV6: 6428 of 6626 references have none) =#
    local parts::Union{Nothing, Vector{IR.CrefPart}} = nothing
    for k::Int in 2:length(cref.parts)
      local p::IR.CrefPart = cref.parts[k]
      local inner::Union{Nothing, Vector{Int}} = isempty(p.subscripts) ? nothing : IR.literalIndices(p.subscripts)
      if inner !== nothing && length(inner) == length(IR.dimensions(p.ty)) && !(p.ty isa IR.T_SLICE)
        parts === nothing && (parts = cref.parts[1:(k - 1)])
        push!(parts, IR.CrefPart(p.name, IR.Subscript[], IR.T_SLICE(inner, p.ty)))
      elseif parts !== nothing
        push!(parts, p)
      end
    end
    if parts !== nothing
      local byParts::IR.ComponentRef = IR.ComponentRef(parts)
      isVariable(unsubscriptedName(byParts)) && return byParts
    end
  end
  for j in 0:length(last.subscripts) - 1
    local inner::Union{Nothing, Vector{Int}} = IR.literalIndices(last.subscripts, j + 1)
    inner === nothing && continue
    local made::Vector{IR.CrefPart} = copy(cref.parts)
    made[end] = IR.CrefPart(last.name, last.subscripts[1:j], IR.T_SLICE(inner, last.ty))
    local candidate::IR.ComponentRef = IR.ComponentRef(made)
    isVariable(unsubscriptedName(candidate)) && return candidate
  end
  return nothing
end

"""
    sliceValue(x, n, t) -> Union{Nothing, IR.Expression}

A binding or attribute of a rolled array as its slice `t`'s: a scalar (each element's) as it is, an array literal by
its instances' elements at `t`, another by the instances' elements selected (`selectElement`).
"""
function sliceValue(x::Union{Nothing, IR.Expression}, n::Int, t::Vector{Int})::Union{Nothing, IR.Expression}
  x === nothing && return nothing
  local ty::IR.ModelicaType = IR.typeOf(x)
  ty isa IR.T_ARRAY || return x
  local element::IR.ModelicaType = IR.elementType(ty)
  local inner::Vector{IR.Subscript} = IR.Subscript[IR.INDEX(IR.INTEGER(i)) for i in t]
  local values::Vector{IR.Expression} = IR.Expression[foldTree(selectElement(x, IR.Subscript[IR.INDEX(IR.INTEGER(k)); inner], element)) for k in 1:n]
  return IR.ARRAY(values, IR.T_ARRAY(element, IR.Dimension[IR.DIM_SIZE(n)]))
end

"The kind of a slice: the array's, the variable it names (a state's derivative, a derivative's state) that one's slice."
function slicedKind(kind::IR.VariableKind, crefOf::Dict{Symbol, IR.ComponentRef}, t::Vector{Int})::IR.VariableKind
  #= a clocked state's previous value is not split with it =#
  kind isa IR.CLOCKED_STATE && return kind
  return IR.mapKindNames(x::Symbol -> slicedName(x, crefOf, t), kind)
end

"The name of the slice `t` of the variable `x` a kind names (`crefOf`: the split arrays'); NotHandled for another."
function slicedName(x::Symbol, crefOf::Dict{Symbol, IR.ComponentRef}, t::Vector{Int})::Symbol
  local cref::Union{Nothing, IR.ComponentRef} = get(crefOf, x, nothing)
  cref === nothing && throw(NotHandled("a slice whose kind names $(x), not split with it"))
  return sliceCref(cref, t).name
end

"""
    slicedEquation(eq, family, names, sliceRefs) -> IR.Equation

An equation reading the split arrays `family` by their slices (`slicedReference`); its for-equations whose iterators
subscript an inner dimension unrolled first (`unrollIterators`). `names`: the references' array names (`arrayNameOf`).
"""
function slicedEquation(@nospecialize(eq::IR.Equation), family::Dict{Symbol, Vector{Int}},
                        names::IdDict{Vector{IR.CrefPart}, Symbol}, sliceRefs::SliceReferences)::IR.Equation
  local iterators::Set{Symbol} = Set{Symbol}()
  #= a Ref: a flag the closure sets is boxed =#
  local reads::Base.RefValue{Bool} = Base.RefValue{Bool}(false)
  IR.foreachExp(eq) do x::IR.Expression
    x isa IR.CREF || return nothing
    local name::Symbol = readName(x, names)
    haskey(family, name) || return nothing
    reads[] = true
    local subscripts::Vector{IR.Subscript} = allSubscripts(x.cref)
    for s in @view subscripts[2:end]
      #= a literal index; a slice or the whole dimension (`slicedReference` writes them out) =#
      (IR.literalIndex(s) !== nothing || !(s isa IR.INDEX)) && continue
      IR.foreachExp(y::IR.Expression -> ((y isa IR.CREF && length(y.cref.parts) == 1 && !IR.hasSubscripts(y.cref)) && push!(iterators, y.cref.name); nothing),
                    (s::IR.INDEX).exp)
    end
    nothing
  end
  reads[] || return eq
  local unrolled::Vector{IR.Equation} = isempty(iterators) ? IR.Equation[eq] : unrollIterators(eq, iterators)
  local mapped::Vector{IR.Equation} = IR.Equation[IR.mapEquation!(x::IR.Expression -> slicedReference(x, family, names, sliceRefs), IR.copyEquation(u)) for u in unrolled]
  length(mapped) == 1 && return mapped[1]
  #= several equations from one: kept together in a for-equation of one iteration =#
  return IR.FOR_EQUATION(IR.Iterator(Symbol("\$u"), IR.RANGE(IR.INTEGER(1), nothing, IR.INTEGER(1), IR.T_ARRAY(IR.T_INTEGER(), IR.Dimension[IR.DIM_SIZE(1)]))),
                         mapped, mapped[1].source, IR.DEFAULT_ATTRIBUTES)
end

"""
    unrollIterators(eq, iterators) -> Vector{IR.Equation}

The equation with its for-equations over `iterators` unrolled (their bodies once per value, `withIterators`), the
others kept around their bodies.
"""
function unrollIterators(eq::IR.Equation, iterators::Set{Symbol})::Vector{IR.Equation}
  eq isa IR.FOR_EQUATION || return IR.Equation[eq]
  local body::Vector{IR.Equation} = IR.Equation[b for x in eq.body for b in unrollIterators(x, iterators)]
  if eq.iterator.name in iterators
    local range::Union{Nothing, StepRange{Int, Int}} = literalRange(foldTree(eq.iterator.range))
    range === nothing && throw(NotHandled("a for-equation over $(eq.iterator.name) of a range not known, to unroll"))
    local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(range) * length(body))
    local n::Int = 0
    for k::Int in range
      local at::Dict{Symbol, Int} = Dict{Symbol, Int}(eq.iterator.name => k)
      for b::IR.Equation in body
        n += 1
        out[n] = IR.mapEquation!(x::IR.Expression -> withIterators(x, at), IR.copyEquation(b))
      end
    end
    return out
  end
  return IR.Equation[IR.FOR_EQUATION(eq.iterator, body, eq.source, eq.attributes)]
end

"""
    slicedReference(x, family, names, sliceRefs) -> IR.Expression

A reference to a split array by its slices: with literal inner subscripts the slice's element (the instance's
subscript kept), by the instance's subscript only the array literal of the slices' elements (picked where literal
subscripts follow); NotHandled for another (a whole array, an inner subscript not literal). The slices' references
from `sliceRefs` (`SliceReferences`), made where missing.
"""
function slicedReference(x::IR.Expression, family::Dict{Symbol, Vector{Int}}, names::IdDict{Vector{IR.CrefPart}, Symbol},
                         sliceRefs::SliceReferences)::IR.Expression
  #= the array literal of slices a part became, at literal subscripts (an unrolled `R.T[2, \$i1]`): the element =#
  (x isa IR.SUBSCRIPTED && x.exp isa IR.ARRAY && IR.literalIndices(x.subscripts) !== nothing) &&
    return foldTree(selectElement(x.exp, x.subscripts, x.ty))
  x isa IR.CREF || return x
  local name::Symbol = readName(x, names)
  local known::Union{Nothing, Vector{Int}} = get(family, name, nothing)
  known === nothing && return x
  local sizes::Vector{Int} = known
  local subscripts::Vector{IR.Subscript} = allSubscripts(x.cref)
  isempty(subscripts) && throw(NotHandled("the whole array $(name), split along its inner dimensions"))
  local instance::IR.Subscript = subscripts[1]
  local element::IR.ModelicaType = IR.elementType(x.ty)
  if length(subscripts) == 1 + length(sizes)
    local t::Union{Nothing, Vector{Int}} = IR.literalIndices(subscripts, 2)
    t === nothing || return sliceElementReference(x, name, t, instance, element, sliceRefs)
    local inner::Vector{IR.Subscript} = subscripts[2:end]
    #= literal slices or whole dimensions among them (MSL SegmentedTransmissionLine's `line.L[2:N].i`): the array
       literal of the slices' elements, a dimension per slice =#
    local choices::Vector{Vector{Int}} = Vector{Int}[innerValues(s, n, name) for (s, n) in zip(inner, sizes)]
    local slicing::Vector{Bool} = Bool[!(s isa IR.INDEX) for s in inner]
    local counts::Vector{Int} = Int[length(c) for (c, kept) in zip(choices, slicing) if kept]
    local places::Vector{Vector{Int}} = rowMajor(counts)
    local leaves::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(places))
    for (i::Int, k::Vector{Int}) in enumerate(places)
      local at::Vector{Int} = Vector{Int}(undef, length(inner))
      local j::Int = 0
      for d in eachindex(inner)
        slicing[d] ? (j += 1; at[d] = choices[d][k[j]]) : (at[d] = choices[d][1])
      end
      leaves[i] = sliceElementReference(x, name, at, instance, element, sliceRefs)
    end
    return nestedArray(counts, element, leaves)
  end
  length(subscripts) == 1 || throw(NotHandled("the split array $(name) partly subscripted"))
  return nestedArray(sizes, element, IR.Expression[sliceElementReference(x, name, t, instance, element, sliceRefs)
                                                   for t in rowMajor(sizes)])
end

"""
    sliceElementReference(x, name, t, instance, element, sliceRefs) -> IR.CREF

The reference `x` to the split array `name` as its slice `t`'s element of the instance `instance`, of the type
`element` (`slicedReference`); the slice's reference from `sliceRefs`, made where missing.
"""
function sliceElementReference(x::IR.CREF, name::Symbol, t::Vector{Int}, instance::IR.Subscript, element::IR.ModelicaType,
                               sliceRefs::SliceReferences)::IR.CREF
  local kept::Union{Nothing, IR.ComponentRef} = get(sliceRefs, (name, t), nothing)
  local slice::IR.ComponentRef =
    kept === nothing ? (sliceRefs[(name, copy(t))] = sliceCref(IR.withoutSubscripts(x.cref), t)) : kept
  #= a derivative's slice (the derivative of the slice's) and one of one part subscripted on its last part
     (`IR.withLastSubscripts`); another's on its first (the instance), the inner subscripts on the parts that carry
     the dimensions (`sliceParts`) =#
  (IR.isDerivativeCref(x.cref) || length(x.cref.parts) == 1) &&
    return IR.CREF(IR.withLastSubscripts(slice, IR.Subscript[instance]), element)
  local instances::IR.CrefPart = IR.withSubscripts(x.cref.parts[1], IR.Subscript[instance])
  return IR.CREF(IR.ComponentRef(IR.CrefPart[instances; @view slice.parts[2:end]]), element)
end

"""
The inner indices a subscript of a split array reads (`slicedReference`): a literal index its own, a slice of a literal
range its values, a whole dimension (of size `n`) all; NotHandled for another.
"""
function innerValues(s::IR.Subscript, n::Int, name::Symbol)::Vector{Int}
  local k::Union{Nothing, Int} = IR.literalIndex(s)
  k === nothing || return Int[k]
  s isa IR.WHOLE && return collect(1:n)
  local range::Union{Nothing, StepRange{Int, Int}} = s isa IR.SLICE ? literalRange(foldTree(s.exp)) : nothing
  range === nothing && throw(NotHandled("the split array $(name) by an inner subscript not literal"))
  return collect(range)
end

"""
    splitView(model, view, split, cache) -> Scalarized

The element view of `model` once the arrays `split` of its view `view` are split into their element variables and
the equations that read them unrolled (`splitArrays!`): what `scalarizeArrays(model; cache)` gives, made from `view`.
The element variables are the same ones in the same order (a split array's elements took its place), so `view`'s are
kept; the tables are `view`'s without the split arrays, whose elements are variables of their own now; only the
equations are taken again (`scalarPartition`, from `cache` but for the unrolled ones). MSL EngineV6: 0.05 s and
100 MiB a view for its 23001 element variables and their tables, 5 such views a solve. The tables are taken from
`view` (changed in place: the callers go on with the view returned; 2.5 MiB a round copied before).
"""
function splitView(model::IR.Model, view::Scalarized, split::Set{Symbol}, cache::Union{Nothing, ScalarCache})::Scalarized
  local old::Elements = view.elements
  local E::Elements = Elements(old.elements, old.sizes, old.array, old.arrays, old.structural,
                               old.passesFollow, old.arrayNames, old.plain, old.rows, old.lazy, old.shared, old.known)
  local splitElements::Vector{Vector{Symbol}} = Vector{Symbol}[old.elements[a] for a in split]
  for names::Vector{Symbol} in splitElements, n::Symbol in names
    delete!(E.array, n)
  end
  for a::Symbol in split
    delete!(E.elements, a)
    delete!(E.sizes, a)
    delete!(E.arrays, a)
  end
  local (partition::IR.Partition, origins::Vector{EquationOrigin}, starts::Vector{Int}) = scalarPartition(model.continuous[1], E, cache)
  local scalar::IR.Model = IR.Model(model.name, view.model.variables, IR.Partition[partition], model.clocked, model.baseClocks,
                                    model.functions, model.initialMode, model.modes, model.transitions, model.frontendModel)
  return scalarized(scalar, origins, E, copy(model.continuous[1].equations), starts, cache)
end

"""
    innerSplitKeeps(model, view, slices) -> Bool

Whether the element view of `model` once arrays of its view `view` are split along their inner dimensions
(`splitInner!`, `slices`: each array's slices) can be made from `view` (`innerSplitView`): each split array has
elements in `view` (a slice's are its share of them, the same variables), and no other variable's element variables
read one (its binding, attributes or kind: `ElementVariables.arrays`), or it is a variable of `view` itself.
"""
function innerSplitKeeps(model::IR.Model, view::Scalarized, slices::Dict{Symbol, Vector{Symbol}})::Bool
  local E::Elements = view.elements
  local shared::Union{Nothing, ElementCache} = E.shared
  shared === nothing && return false
  for (a::Symbol, own::Vector{Symbol}) in slices
    (haskey(E.elements, a) && haskey(E.sizes, a)) || return false
    local sizes::Vector{Int} = E.sizes[a]
    (length(sizes) > 1 && prod(@view sizes[2:end]) == length(own)) || return false
  end
  local mine::IR.VariableSet = view.model.variables
  for v in model.variables
    local kept::Union{Nothing, ElementVariables} = get(shared.variables, v, nothing)
    if kept === nothing
      #= a slice, or a variable of the view itself (an element a split made the model's: its values the elements') =#
      get(mine, v.name, nothing) === v && continue
      haskey(E.elements, v.name) && return false
      continue
    end
    for (n::Symbol, _) in kept.arrays
      haskey(slices, n) && return false
    end
  end
  return true
end

"""
    innerSplitView(model, view, slices, cache) -> Scalarized

The element view of `model` once arrays of its view `view` are split along their inner dimensions (`splitInner!`,
`slices`; `innerSplitKeeps`): what `scalarizeArrays(model; cache)` gives, made from `view`. The slices' elements and
element variables made (`elements`, `scalarVariables` of the slices alone: their elements are their arrays', named by
the slices' references), the other variables' element variables and table entries `view`'s (its tables changed in
place, as `splitView`'s); the equations taken again (`scalarPartition`). Where the slices' elements are not their
arrays' (one by one), `scalarizeArrays`. MSL EngineV6: 18 of 31 MiB of the view after its first inner split.
"""
function innerSplitView(model::IR.Model, view::Scalarized, slices::Dict{Symbol, Vector{Symbol}},
                        cache::Union{Nothing, ScalarCache})::Scalarized
  local E::Elements = view.elements
  local sliceNames::Set{Symbol} = Set{Symbol}()
  for own::Vector{Symbol} in values(slices)
    union!(sliceNames, own)
  end
  local sliceSet::IR.VariableSet = IR.VariableSet()
  for v in model.variables
    v.name in sliceNames && push!(sliceSet, v)
  end
  local S::Elements = elements(sliceSet; rows = E.rows, shared = E.shared)
  length(S.elements) == length(sliceSet) || return scalarizeArrays(model; cache, rows = E.rows, shared = E.shared)
  #= the slices' elements are their arrays', one by one =#
  local before::Int = 0
  for a::Symbol in keys(slices)
    before += length(E.elements[a])
  end
  local after::Int = 0
  for (s::Symbol, names::Vector{Symbol}) in S.elements
    after += length(names)
    for e::Symbol in names
      local of::Union{Nothing, Tuple{Symbol, Int}} = get(E.array, e, nothing)
      (of !== nothing && haskey(slices, of[1])) || return scalarizeArrays(model; cache, rows = E.rows, shared = E.shared)
    end
  end
  after == before || return scalarizeArrays(model; cache, rows = E.rows, shared = E.shared)
  for a::Symbol in keys(slices)
    delete!(E.elements, a)
    delete!(E.sizes, a)
    delete!(E.arrays, a)
  end
  for (s::Symbol, names::Vector{Symbol}) in S.elements
    E.elements[s] = names
    E.sizes[s] = S.sizes[s]
    for e::Symbol in names
      E.array[e] = S.array[e]
    end
    E.arrays[s] = S.arrays[s]
  end
  local made::IR.VariableSet = scalarVariables(sliceSet, E)
  local mine::IR.VariableSet = view.model.variables
  local variables::IR.VariableSet = sizehint!(IR.VariableSet(), length(mine))
  for v in model.variables
    if haskey(sliceSet, v.name)
      for e::Symbol in E.elements[v.name]
        push!(variables, made[e])
      end
    else
      local names::Union{Nothing, Vector{Symbol}} = get(E.elements, v.name, nothing)
      if names === nothing
        push!(variables, mine[v.name])
      else
        for e::Symbol in names
          push!(variables, mine[e])
        end
      end
    end
  end
  local (partition::IR.Partition, origins::Vector{EquationOrigin}, starts::Vector{Int}) = scalarPartition(model.continuous[1], E, cache)
  local scalar::IR.Model = IR.Model(model.name, variables, IR.Partition[partition], model.clocked, model.baseClocks,
                                    model.functions, model.initialMode, model.modes, model.transitions, model.frontendModel)
  return scalarized(scalar, origins, E, copy(model.continuous[1].equations), starts, cache)
end

"""
    splitArrays!(model, view, arrays, equations; cache) -> Scalarized

The arrays `arrays` of the arrays-kept `model` split into their element variables (the element view `view`'s), with
the arrays of their families (`familyBase`), and the equations that read them unrolled (`splitEquations`), with the
for-equations `equations` (indices in the partition); the initial equations likewise. The model changed in place;
its element view then is returned (`splitView`: made from the view the split was made on; after an inner split
alone, a new one). `cache`: the caller's element equations (`ScalarCache`), for the views made (`splitInner!` keeps
the equations it does not change: MSL EngineV6's first split round 0.36 s without). `ranges`: for-equations of
`equations` split into runs of their iterations instead (`solvedRanges`, made of the model as it is: with no `arrays`).
"""
function splitArrays!(model::IR.Model, view::Scalarized, arrays::Vector{Symbol}, equations::Vector{Int};
                      cache::Union{Nothing, ScalarCache} = nothing,
                      ranges::Dict{Int, Vector{IR.Equation}} = Dict{Int, Vector{IR.Equation}}())::Scalarized
  local E::Elements = view.elements
  local bases::Set{Symbol} = Set{Symbol}(familyBase(a, model.variables) for a in arrays)
  #= a rolled array of more dimensions than the instances' (rolled components): along its inner dimensions only =#
  local inner::Set{Symbol} = Set{Symbol}(b for b in bases if innerSplittable(model, b))
  if !isempty(inner)
    local slices::Dict{Symbol, Vector{Symbol}} = splitInner!(model, inner, E.arrayNames)
    setdiff!(bases, inner)
    view = innerSplitKeeps(model, view, slices) ? innerSplitView(model, view, slices, cache) :
      scalarizeArrays(model; cache, rows = E.rows, shared = E.shared)
    (isempty(bases) && isempty(equations)) && return view
    E = view.elements
  end
  local split::Set{Symbol} = Set{Symbol}(n for n in keys(E.elements) if familyBase(n, model.variables) in bases)
  local partition::IR.Partition = model.continuous[1]
  local newEquations::Vector{IR.Equation} = splitEquations(partition.equations, E, split, Set{Int}(equations), model.variables; cache, ranges)
  local newInitial::Vector{IR.Equation} = splitEquations(partition.initialEquations, E, split, Set{Int}(), model.variables)
  empty!(partition.equations); append!(partition.equations, newEquations)
  empty!(partition.initialEquations); append!(partition.initialEquations, newInitial)
  #= the variables: each split array by its elements, in its place =#
  local kept::Vector{IR.Variable} = sizehint!(IR.Variable[], length(model.variables))
  for v in model.variables
    if v.name in split
      #= a loop, not a closure: it would box the reassigned view =#
      #= copies: the model's variables are changed in place (the commit), the views' shared (`scalarVariables`) =#
      for n::Symbol in E.elements[v.name]
        push!(kept, variableCopy(view.model.variables[n]))
      end
    else
      push!(kept, v)
    end
  end
  empty!(model.variables)
  sizehint!(model.variables, length(kept))
  for v::IR.Variable in kept
    push!(model.variables, v)
  end
  local unknowns::Vector{Symbol} = sizehint!(Symbol[], length(partition.unknowns))
  for n in partition.unknowns
    n in split ? append!(unknowns, E.elements[n]) : push!(unknowns, n)
  end
  empty!(partition.unknowns); append!(partition.unknowns, unknowns)
  return splitView(model, view, split, cache)
end
