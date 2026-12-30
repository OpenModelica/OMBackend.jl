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
#= The derivative unknowns of a model reduced in array form solved for in array form, so that its arrays reach the
   code generation (ArrayPreserveDE): the decisions those of `solveDerivatives!` on the element view, committed per
   for-equation as the plan is (arrayCommit.jl). A body whose iterations determine the elements of a derivative array
   is solved once for it, its iterators kept, and its value put into the equations that read the array; the result
   scalarized is checked against the element view solved, equation by equation. Where the elements of one array are
   solved differently (a boundary element) or the array form is not the elements' (a coefficient that differs per
   element), NotHandled: the caller takes the scalarized path. =#

"""
    SolveForms(compact, used)

How `solvedInArrays` takes what is solved unevenly. `compact` (the default): an array solved from several bodies stays
whole, in pieces (`arrayTemplates`); a for-equation solved at some iterations only is taken over the runs of its
iterations (`solvedRanges`); a body may be solved for a reference with literal subscripts beside its iterators
(`solvedTemplate`). Not `compact`: such an array is split into its elements and such a for-equation unrolled, as before
these forms. `used`: set where a compact form was taken: the caller solves again without them where the array code
does not take the result (`_arrayModuleCode`): their bodies stay inside for-equations, and can be ones it declines.
"""
struct SolveForms
  compact::Bool
  used::Base.RefValue{Bool}
end

SolveForms() = SolveForms(true, Ref(false))

"""
    SolvedTemplate(cref, iterators, value)

A derivative unknown solved in array form: its reference in the body it is solved from (`\$DER.x[\$i1]`, or a
scalar's own), the iterators of the for-equations around that body (outermost first), and its value, over them.
"""
struct SolvedTemplate
  cref::IR.CREF
  iterators::Vector{Symbol}
  value::IR.Expression
end

"""
    withIteratorExpressions(e, values) -> Expression

`e` with each iterator of `values` (name => expression) replaced by its expression, in one pass, in the subscripts of
its references too (`withIterators` with expressions); inside a nested constructor or reduction, the iterators it
binds again are not.
"""
function withIteratorExpressions(e::IR.Expression, values::Dict{Symbol, IR.Expression})::IR.Expression
  isempty(values) && return e
  return IR.mapExpTopDown(e) do x::IR.Expression
    if x isa Union{IR.ARRAY_CONSTRUCTOR, IR.REDUCTION} && any(it::IR.Iterator -> haskey(values, it.name), x.iterators)
      local inner::Dict{Symbol, IR.Expression} =
        filter(((name, _)::Pair{Symbol, IR.Expression},) -> all(it::IR.Iterator -> it.name !== name, x.iterators), values)
      return (IR.mapChildren(c::IR.Expression -> withIteratorExpressions(c, inner), x), false)
    end
    x isa IR.CREF || return (x, true)
    IR.hasSubscripts(x.cref) || return (length(x.cref.parts) == 1 ? get(values, x.cref.name, x) : x, false)
    #= an index's and a slice's (`y[i:n]`) =#
    local parts::Vector{IR.CrefPart} = IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[s isa IR.INDEX ? IR.INDEX(withIteratorExpressions(s.exp, values)) :
                                                                                  s isa IR.SLICE ? IR.SLICE(withIteratorExpressions(s.exp, values)) : s
                                                               for s in p.subscripts], p.ty) for p in x.cref.parts]
    return (IR.CREF(foldSubscripts(IR.ComponentRef(parts)), x.ty), false)
  end
end

"""
    solvedTarget(x, E, templates) -> Union{Nothing, Symbol}

The solved derivative a reference reads: the array of a reference to an element of a solved derivative array (by
any subscripts) or to the whole array (`R * \$DER.r`), a solved scalar by its name; `nothing` for another.
"""
function solvedTarget(x::IR.Expression, E::Elements, templates::Dict{Symbol, SolvedTemplate})::Union{Nothing, Symbol}
  x isa IR.CREF || return nothing
  #= a scalar of its own first (an element of an array split for index reduction, `x[2]`) =#
  (haskey(templates, x.cref.name) && !haskey(E.sizes, x.cref.name)) && return x.cref.name
  local array::Symbol = readName(x, E.arrayNames)
  return (haskey(E.sizes, array) && haskey(templates, array)) ? array : nothing
end

"""
    instantiated(t, x, values) -> Expression

The value `values` (over the iterators of the template `t`) of the solved derivative at the reference `x`: its
iterators by `x`'s subscripts (`\$DER.x[\$i1]`'s value at `\$DER.x[j + 1]` with `\$i1` as `j + 1`); a scalar's as
it is; at a reference to the whole array, `wholeArray`. NotHandled for a reference by a slice.
"""
function instantiated(t::SolvedTemplate, x::IR.CREF, @nospecialize(values::IR.Expression))::IR.Expression
  isempty(t.iterators) && return values
  local subscripts::Vector{IR.Subscript} = allSubscripts(x.cref)
  local own::Vector{IR.Subscript} = allSubscripts(t.cref.cref)
  isempty(subscripts) && return wholeArray(t, x, values)
  (length(subscripts) == length(own) && all(s::IR.Subscript -> s isa IR.INDEX, subscripts)) ||
    throw(NotHandled("a solved derivative read by a slice or partly subscripted ($(x.cref.name))"))
  local map::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  for (s, o) in zip(subscripts, own)
    #= a literal of its own (a piece's `\$DER.R.T[\$c, 3, \$i1]`): read where `x` is that element =#
    local k::Union{Nothing, Int} = IR.literalIndex(o)
    if k !== nothing
      local at::Union{Nothing, Int} = IR.literalIndex(s)
      (at === nothing || at == k) ||
        throw(NotHandled("a solved derivative read at another element than its template's ($(x.cref.name))"))
      continue
    end
    map[(o::IR.INDEX).exp.cref.name] = (s::IR.INDEX).exp
  end
  return withIteratorExpressions(values, map)
end

"The most elements of a solved derivative array whose value `wholeArray` writes out as an array literal."
const WHOLE_ARRAY_ELEMENTS = 27

"""
    wholeArray(t, x, values) -> Expression

The value `values` of the solved derivative array of the template `t` at `x`, a reference to the whole array
(`R * \$DER.r`, a vector or matrix expression): the array its value reads by the template's own subscripts in their
order (`v[\$i1]`: `v`, of the same sizes), else the array literal of its elements' values (`instantiated` at each),
up to `WHOLE_ARRAY_ELEMENTS` elements. NotHandled for a larger array, sizes not known, or a template whose own
subscripts are not its iterators.
"""
function wholeArray(t::SolvedTemplate, x::IR.CREF, values::IR.Expression)::IR.Expression
  local own::Vector{IR.Subscript} = allSubscripts(t.cref.cref)
  local iterators::Vector{Symbol} = Symbol[]
  for o in own
    (o isa IR.INDEX && o.exp isa IR.CREF && length(o.exp.cref.parts) == 1 && o.exp.cref.name in t.iterators) ||
      throw(NotHandled("a solved derivative read as a whole array, its template subscripted by other than its iterators ($(x.cref.name))"))
    push!(iterators, o.exp.cref.name)
  end
  local sizes::Vector{Union{Nothing, Int}} = x.ty isa IR.T_ARRAY ? Union{Nothing, Int}[IR.dimensionSize(d) for d in x.ty.dimensions] : Union{Nothing, Int}[]
  (length(sizes) == length(own) && all((s::Union{Nothing, Int}) -> s !== nothing, sizes)) ||
    throw(NotHandled("a solved derivative read as a whole array of sizes not known ($(x.cref.name))"))
  local known::Vector{Int} = Int[s for s in sizes]
  local same::Union{Nothing, IR.CREF} = sameSizedArray(values, iterators, known, x.ty)
  same === nothing || return same
  prod(known) <= WHOLE_ARRAY_ELEMENTS ||
    throw(NotHandled("a solved derivative read as a whole array of $(prod(known)) elements ($(x.cref.name))"))
  local places::Vector{Vector{Int}} = rowMajor(known)
  local leaves::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(places))
  for (k::Int, at::Vector{Int}) in enumerate(places)
    leaves[k] = withIteratorExpressions(values, Dict{Symbol, IR.Expression}(it => IR.INTEGER(i) for (it, i) in zip(iterators, at)))
  end
  return nestedArray(known, (x.ty::IR.T_ARRAY).elementType, leaves)
end

"""
    sameSizedArray(values, iterators, sizes, ty) -> Union{Nothing, CREF}

The array `values` reads by `iterators` in their order as its only subscripts, on its last part (`v[\$i1, \$i2]`: `v`),
where its dimensions are `sizes`; `nothing` for another value.
"""
function sameSizedArray(values::IR.Expression, iterators::Vector{Symbol}, sizes::Vector{Int}, ty::IR.ModelicaType)::Union{Nothing, IR.CREF}
  values isa IR.CREF || return nothing
  local parts::Vector{IR.CrefPart} = values.cref.parts
  (any(IR.isMember, parts) || any(p::IR.CrefPart -> !isempty(p.subscripts), @view(parts[1:end-1]))) && return nothing
  local subscripts::Vector{IR.Subscript} = last(parts).subscripts
  length(subscripts) == length(iterators) || return nothing
  for (s, it) in zip(subscripts, iterators)
    (s isa IR.INDEX && s.exp isa IR.CREF && length(s.exp.cref.parts) == 1 && s.exp.cref.name === it) || return nothing
  end
  local whole::IR.CrefPart = IR.unsubscriptedPart(last(parts))
  (whole.ty isa IR.T_ARRAY && Union{Nothing, Int}[IR.dimensionSize(d) for d in whole.ty.dimensions] == sizes) || return nothing
  local wholeParts::Vector{IR.CrefPart} = IR.CrefPart[parts[1:end-1]; whole]
  return IR.CREF(IR.ComponentRef(wholeParts), ty)
end

"""
    templateBody(partition, key) -> Tuple{SCALAR_EQUATION, Vector{Symbol}}

The scalar equation of the arrays-kept partition an element view's equation comes from (`key`: the origin's equation
and path; an if-equation's derivative as one, `asScalarEquation`), and the iterators around it; NotHandled for another
kind of equation.
"""
function templateBody(partition::IR.Partition, key::Tuple{Int, Vector{Int}})::Tuple{IR.SCALAR_EQUATION, Vector{Symbol}}
  local (i::Int, path::Vector{Int}) = key
  local eq::IR.Equation = partition.equations[i]
  local (body::IR.Equation, iterators::Vector{Symbol}) = isempty(path) ? (eq, Symbol[]) :
    eq isa IR.FOR_EQUATION ? bodyAt(eq, path) : throw(NotHandled("an equation path through a $(nameof(typeof(eq)))"))
  body = asScalarEquation(body)
  body isa IR.SCALAR_EQUATION || throw(NotHandled("a derivative solved from a $(nameof(typeof(body))) in array form"))
  return (body, iterators)
end

"`eq` (of a deep copy) with its body equation at `path` (in nested for-equations) replaced by `new`."
function replaceBody!(eq::IR.FOR_EQUATION, path::Vector{Int}, new::IR.Equation)::Nothing
  local current::IR.FOR_EQUATION = eq
  for k in path[1:(end - 1)]
    current = current.body[k]::IR.FOR_EQUATION
  end
  current.body[path[end]] = new
  return nothing
end

"Whether every subscript of `cref` is an Integer literal (none: true)."
function hasLiteralSubscripts(cref::IR.ComponentRef)::Bool
  for p::IR.CrefPart in cref.parts, s::IR.Subscript in IR.partSubscripts(p)
    (s isa IR.INDEX && s.exp isa IR.INTEGER) || return false
  end
  return true
end

"""
Whether the body's reference `x` is the element `d` at the iterators' values `values` (`equationExpression`); one
without subscripts by its name (a scalar variable's, an element variable's: its own element; a whole array none), one
into an array of `E` by known subscripts by the table (`directPosition`), one by literal subscripts by its element
reference (`elementReference`: what `equationExpression` makes of it at any values; MSL EngineV6: 5028 of the 7705
references of its templates' bodies, elements split into variables of their own, `R.T[2,3]`).
"""
isElementAt(x::IR.CREF, values::Dict{Symbol, Int}, d::Symbol, E::Elements)::Bool = elementNameAt(x, values, E) === d

"The element (or scalar) the body's reference `x` is at the iterators' values `values` (`isElementAt`); `NO_ELEMENT_NAME` for none."
function elementNameAt(x::IR.CREF, values::Dict{Symbol, Int}, E::Elements)::Symbol
  IR.hasSubscripts(x.cref) || return x.cref.name
  local array::Symbol = arrayNameOf(x.cref, E)
  local k::Int = directPosition(x, array, values, E)
  k == 0 || return E.elements[array][k]
  if hasLiteralSubscripts(x.cref)
    local element::IR.Expression = elementReference(x, E)
    return element isa IR.CREF ? element.cref.name : NO_ELEMENT_NAME
  end
  local scalar::IR.Expression = equationExpression(x, values, E)
  return scalar isa IR.CREF ? scalar.cref.name : NO_ELEMENT_NAME
end

"No element (`elementNameAt`)."
const NO_ELEMENT_NAME = Symbol("")

"""
    solvedTemplate(body, iterators, rows, view, E, model, functions) -> SolvedTemplate

The body equation `body` solved in array form for the derivative its iterations `rows` (element view row => the
derivative solved from it) are solved for: the reference in the body that is each row's derivative at its iteration
(one for all of them, subscripted by the iterators, each once), the coefficient as the element view's (an expression
where it reads only parameters too: `literalCoefficients = false`; the literal it is at every iteration,
`rowLiteral`), the value `solvedValue`'s. NotHandled where the
rows solve for references the body does not have alike.
"""
function solvedTemplate(body::IR.SCALAR_EQUATION, iterators::Vector{Symbol}, rows::Vector{Pair{Int, Symbol}},
                        view::Scalarized, E::Elements, model::IR.Model,
                        functions::Dict{Symbol, IR.ModelicaFunction}, forms::SolveForms = SolveForms())::SolvedTemplate
  local canonical::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION(canonicalReferences(body.lhs, E, model.variables), canonicalReferences(body.rhs, E, model.variables),
                                       body.ty, body.source, body.attributes)
  local (r1::Int, d1::Symbol) = rows[1]
  local candidates::Dict{Symbol, IR.CREF} = Dict{Symbol, IR.CREF}()
  local values1::Dict{Symbol, Int} = Dict{Symbol, Int}(zip(iterators, view.origins[r1].iteration))
  for side in (canonical.lhs, canonical.rhs)
    IR.foreachExp(x::IR.Expression -> ((x isa IR.CREF && isElementAt(x, values1, d1, E)) && (candidates[x.cref.name] = x); nothing), side)
  end
  length(candidates) == 1 ||
    throw(NotHandled("a body solved for $(d1) through $(length(candidates)) references ($(equationLine(body)))"))
  local cref::IR.CREF = only(values(candidates))
  #= the first row's table filled again at each row (not read after) =#
  all(((r, d)::Pair{Int, Symbol},) -> isElementAt(cref, iterationValues!(values1, iterators, view, r), d, E), rows) ||
    throw(NotHandled("a for-equation whose iterations are solved for different references ($(equationLine(body)))"))
  #= each iterator once, as a subscript of its own: the value is over the iterators, read at any subscripts; a variable
     of its own (an element of an array split for index reduction, `\$DER.x[2]`, as `solvedTarget` reads it) has none =#
  local own::Vector{IR.Subscript} = haskey(model.variables, cref.cref.name) ? IR.Subscript[] : allSubscripts(cref.cref)
  #= an iterator the reference does not read, of one value at all the rows (the for-equation of one iteration that
     keeps a sliced equation's equations together, `slicedEquation`): as that value =#
  local fixed::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  for (k, it) in enumerate(iterators)
    any(s::IR.Subscript -> isIterator(s, it), own) && continue
    local v::Int = view.origins[r1].iteration[k]
    all(((r, _)::Pair{Int, Symbol},) -> view.origins[r].iteration[k] == v, rows) && (fixed[it] = IR.INTEGER(v))
  end
  local kept::Vector{Symbol} = isempty(fixed) ? iterators : Symbol[it for it in iterators if !haskey(fixed, it)]
  #= a scalar equation's reference to the one element of its array (`\$DER.star.pin.i[1]`, a plug of one phase: the
     zero-sequence star of MSL Machines' IMC_DOL_CommonLeakage) has literal subscripts and no iterator: as a scalar =#
  (isempty(kept) && all(s::IR.Subscript -> IR.literalIndex(s) !== nothing, own)) && (own = IR.Subscript[])
  #= the others literals: a piece of an array solved from several bodies (`\$DER.R.T[\$c, 3, \$i1]`, a row of it) =#
  local named::Vector{Symbol} = Symbol[s.exp.cref.name for s in own if any(it::Symbol -> isIterator(s, it), kept)]
  (length(named) == length(kept) && allunique(named) &&
   all(s::IR.Subscript -> IR.literalIndex(s) !== nothing || any(it::Symbol -> isIterator(s, it), kept), own)) ||
    throw(NotHandled("a derivative solved through $(cref.cref.name), not subscripted by its iterators $(kept)"))
  #= a reference by its iterators alone where the compact forms are off (`SolveForms`) =#
  if !isempty(fixed) || length(own) != length(kept)
    forms.compact || throw(NotHandled("a derivative solved through $(cref.cref.name), not subscripted by its iterators $(iterators) alone"))
    forms.used[] = true
  end
  #= the fixed iterators' values put into the body, the elements their literals pick picked (`({a, b} * L)[\$i1]` at
     `\$i1 = 1`: `a * L`, as the element view's row has it), before it is solved =#
  local solvedBody::IR.SCALAR_EQUATION = isempty(fixed) ? canonical :
    IR.SCALAR_EQUATION(pickedElements(withIteratorExpressions(canonical.lhs, fixed)),
                       pickedElements(withIteratorExpressions(canonical.rhs, fixed)), canonical.ty, canonical.source, canonical.attributes)
  local c::Union{Nothing, IR.Expression} = partialDerivative(solvedBody, cref.cref.name, functions; derivativeCalls = true)
  c === nothing && throw(NotHandled("the coefficient of $(cref.cref.name) in $(equationLine(body))"))
  return SolvedTemplate(cref, kept, solvedValue(solvedBody, cref.cref.name, rowLiteral(c, rows, r::Int -> iterationValues!(values1, iterators, view, r), E)))
end

"`e` with the elements its literal subscripts pick out of an expression picked (`selectElement`), folded."
pickedElements(e::IR.Expression)::IR.Expression =
  foldTree(IR.mapExp(x::IR.Expression -> (x isa IR.SUBSCRIPTED && !(x.exp isa IR.CREF) && IR.literalIndices(x.subscripts) !== nothing) ?
                                          selectElement(x.exp, x.subscripts, x.ty) : x, e))

"Whether the subscript `s` is the iterator `name` alone."
isIterator(s::IR.Subscript, name::Symbol)::Bool =
  s isa IR.INDEX && s.exp isa IR.CREF && length(s.exp.cref.parts) == 1 && !IR.hasSubscripts(s.exp.cref) && s.exp.cref.name === name

"The values of `iterators` at the element view's row `r`, into `values` (one table filled again at each row)."
function iterationValues!(values::Dict{Symbol, Int}, iterators::Vector{Symbol}, view::Scalarized, r::Int)::Dict{Symbol, Int}
  local iteration::Vector{Int} = view.origins[r].iteration
  for (k::Int, it::Symbol) in enumerate(iterators)
    values[it] = iteration[k]
  end
  return values
end

"""
    rowLiteral(c, rows, valuesAt, E) -> Expression

The coefficient `c` of a body's derivative as the literal it is at every one of its iterations `rows`, where they
all give the same one; else `c`. A product rule's terms on a matrix read by the iterator (FreeMotion's
`w = 2 * (M(Q) * der(Q))` differentiated: `0.0 * der(Q[k])` per element) are zero only once the iterator has a value:
in array form the coefficient was an expression, the value divided by it, and the element view's value (the literal's
reciprocal) was another form.
"""
function rowLiteral(c::IR.Expression, rows::Vector{Pair{Int, Symbol}}, valuesAt::F, E::Elements)::IR.Expression where {F}
  isLiteral(c) && return c
  local literal::Union{Nothing, IR.Expression} = nothing
  for (r, _) in rows
    local atRow::IR.Expression = foldTree(equationExpression(c, valuesAt(r), E))
    isLiteral(atRow) || return c
    (literal === nothing || literalValue(literal) == literalValue(atRow)) || return c
    literal = atRow
  end
  return something(literal, c)
end

"""
    PieceReads(equations, templates)

The references into arrays solved in pieces whose piece's value is put in (`pieceReads`), each with its piece: by the
partition's equation they are in, and by the template whose value they are in.
"""
struct PieceReads
  equations::Dict{Tuple{Int, IR.CREF}, Symbol}
  templates::Dict{Tuple{Symbol, IR.CREF}, Symbol}
end

PieceReads() = PieceReads(Dict{Tuple{Int, IR.CREF}, Symbol}(), Dict{Tuple{Symbol, IR.CREF}, Symbol}())

"""
    RolledReads(equations, templates)

The references that read another one-element piece of an array at each iteration (`pieceReads`), by array: those of
the partition's equations (by equation) and those of the templates' values (by template). Their array's value is
rolled (`rolledTemplate!`) and put in there.
"""
struct RolledReads
  equations::Dict{Symbol, Vector{Tuple{Int, IR.CREF}}}
  templates::Dict{Symbol, Vector{Tuple{Symbol, IR.CREF}}}
end

RolledReads() = RolledReads(Dict{Symbol, Vector{Tuple{Int, IR.CREF}}}(), Dict{Symbol, Vector{Tuple{Symbol, IR.CREF}}}())

"The arrays of `rolling`, sorted."
rolledArrays(rolling::RolledReads)::Vector{Symbol} = sort!(collect(union(keys(rolling.equations), keys(rolling.templates))))

"The array `a` out of `rolling`, its references out of `pieces` (`rolledSolution`: an array that does not roll)."
function dropRolled!(rolling::RolledReads, pieces::PieceReads, a::Symbol)::Nothing
  foreach(k::Tuple{Int, IR.CREF} -> delete!(pieces.equations, k), get(rolling.equations, a, Tuple{Int, IR.CREF}[]))
  foreach(k::Tuple{Symbol, IR.CREF} -> delete!(pieces.templates, k), get(rolling.templates, a, Tuple{Symbol, IR.CREF}[]))
  delete!(rolling.equations, a)
  delete!(rolling.templates, a)
  return nothing
end

"""
    resolvedTemplates(templates, E, small, pieces, rolling, pieceOf, rolled) -> Dict{Symbol, IR.Expression}

Each template's value with the solved derivatives it reads replaced by theirs, in dependency order (`resolvedValues`
in array form: a value read at its reference's subscripts, `instantiated`); those in a cycle, and those that read one,
left out. A value stays a reference where the element view's values are larger than `SUBSTITUTED_VALUE_NODE_LIMIT`
nodes (`small`: the solved derivatives whose values are put in): the template's size counts the iterators'
subscripts, which the elements do not have. A piece's value where `pieces` has the reference (`templateRead`). An
array of `rolling` is rolled once its elements' pieces (`pieceOf`) have their values (`rolledTemplate!`, into
`rolled`: its template with its value), before the templates that read it (`pieces`: under `rolledPieceName`); one
that does not roll is not in `rolled`, and its readers are left out.
"""
function resolvedTemplates(templates::Dict{Symbol, SolvedTemplate}, E::Elements, small::Set{Symbol},
                           pieces::PieceReads, rolling::RolledReads = RolledReads(),
                           pieceOf::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}(),
                           rolled::Dict{Symbol, SolvedTemplate} = Dict{Symbol, SolvedTemplate}())::Dict{Symbol, IR.Expression}
  local reads::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  for (target, t) in templates
    local r::Set{Symbol} = Set{Symbol}()
    IR.foreachExp(x::IR.Expression -> (local s::Union{Nothing, Symbol} = templateRead(x, target, E, templates, pieces); s === nothing || push!(r, s); nothing),
                  t.value)
    reads[target] = r
  end
  #= a rolled array reads its elements' pieces =#
  local arrayOf::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}(rolledPieceName(a) => a for a in rolledArrays(rolling))
  for (name, a) in arrayOf
    reads[name] = Set{Symbol}(pieceOf[d] for d in E.elements[a])
  end
  local readers::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}(t => Symbol[] for t in keys(reads))
  foreach(((t, r)::Pair{Symbol, Set{Symbol}},) -> foreach(x::Symbol -> push!(readers[x], t), r), reads)
  local pending::Dict{Symbol, Int} = Dict{Symbol, Int}(t => length(r) for (t, r) in reads)
  local ready::Vector{Symbol} = sort!(Symbol[t for (t, n) in pending if n == 0])
  local resolved::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  while !isempty(ready)
    local t::Symbol = popfirst!(ready)
    if haskey(arrayOf, t)
      rolledTemplate!(rolled, arrayOf[t], templates, resolved, small, pieceOf, E) || continue
    else
      resolved[t] = foldTree(IR.mapExp(templates[t].value) do x::IR.Expression
        local s::Union{Nothing, Symbol} = templateRead(x, t, E, templates, pieces)
        s === nothing && return x
        haskey(rolled, s) && return instantiated(rolled[s], x, rolled[s].value)
        return (haskey(resolved, s) && s in small) ? instantiated(templates[s], x, resolved[s]) : x
      end)
    end
    for r in readers[t]
      pending[r] -= 1
      pending[r] == 0 && push!(ready, r)
    end
  end
  return resolved
end

"""
    rolledSolution(whole, kept, templates, namesOf, pieceOf, pieces, rolling, rolled, E)
        -> Tuple{DerivativeSolution, Set{Symbol}, Dict{Symbol, IR.Expression}}

The solution `whole` with the elements `kept` not put in (`withKept`), the solved derivatives small in it
(`smallTargets`) and the templates' values (`resolvedTemplates`); into `rolled` the arrays of `rolling` rolled
(`rolledTemplate!`), the references `rolling` names read through them (`pieces`). A piece that is not small is kept
too, the small elements of an array that is not (`mixedSmallElements`), and an array that does not roll (their
elements added to `kept`, the array's references out of `pieces`), then all again: more kept leaves the others'
values as small as they were.
"""
function rolledSolution(whole::DerivativeSolution, kept::Set{Symbol}, templates::Dict{Symbol, SolvedTemplate},
                        namesOf::Dict{Symbol, Vector{Symbol}}, pieceOf::Dict{Symbol, Symbol}, pieces::PieceReads,
                        rolling::RolledReads, rolled::Dict{Symbol, SolvedTemplate},
                        E::Elements)::Tuple{DerivativeSolution, Set{Symbol}, Dict{Symbol, IR.Expression}}
  for (a, references) in rolling.equations, k in references
    pieces.equations[k] = rolledPieceName(a)
  end
  for (a, references) in rolling.templates, k in references
    pieces.templates[k] = rolledPieceName(a)
  end
  while true
    local solution::DerivativeSolution = withKept(whole, kept)
    local small::Set{Symbol} = smallTargets(templates, namesOf, kept, solution, E)
    local grown::Vector{Symbol} = Symbol[d for (d, p) in pieceOf if !(d in kept) && !(p in small)]
    append!(grown, mixedSmallElements(templates, namesOf, kept, small, solution, E.elements))
    local arrays::Vector{Symbol} = rolledArrays(rolling)
    if !isempty(grown) && isempty(arrays)
      union!(kept, grown)
      continue
    end
    empty!(rolled)
    local resolved::Dict{Symbol, IR.Expression} = resolvedTemplates(templates, E, small, pieces, rolling, pieceOf, rolled)
    local failed::Vector{Symbol} = Symbol[a for a in arrays if !haskey(rolled, rolledPieceName(a))]
    (isempty(grown) && isempty(failed)) && return (solution, small, resolved)
    union!(kept, grown)
    for a in failed
      dropRolled!(rolling, pieces, a)
      union!(kept, E.elements[a])
    end
  end
end

"""
    mixedSmallElements(templates, namesOf, kept, small, solution, elements) -> Vector{Symbol}

The elements, not `kept`, whose values in `solution` are small, of the solved derivative arrays (`templates`, not
pieces: `namesOf`) that are not `small`: the element view puts an element's value in where it is small
(`substituteDerivatives!`), the array form an array's where all its elements' are (`smallTargets`). Kept, neither
puts them in. MSL PlanarLoops_analytic: of the derivative of JointUSR's `rRod_a = resolve2(R, rRod_0)`, element 3 is
small (`R.T[3, :] * der(rRod_0)`), 1 and 2 are not; the element view had element 3's value in `body1.z_a[1]`, the
array form its reference, and the check refused the array form.
"""
function mixedSmallElements(templates::Dict{Symbol, SolvedTemplate}, namesOf::Dict{Symbol, Vector{Symbol}},
                            kept::Set{Symbol}, small::Set{Symbol}, solution::DerivativeSolution,
                            elements::Dict{Symbol, Vector{Symbol}})::Vector{Symbol}
  local mixed::Vector{Symbol} = Symbol[]
  for target::Symbol in keys(templates)
    (haskey(namesOf, target) || target in small || !haskey(elements, target)) && continue
    for d::Symbol in elements[target]
      (!(d in kept) && hasSmallValue(solution, d)) && push!(mixed, d)
    end
  end
  return mixed
end

"Whether `d` has a value in `solution` that is not large (`valueIsLarge`)."
function hasSmallValue(solution::DerivativeSolution, d::Symbol)::Bool
  local value::Union{Nothing, DerivativeValue} = get(solution.resolved, d, nothing)
  return value !== nothing && !valueIsLarge(value)
end

"The name of the template of the array `a` rolled from its one-element pieces (`rolledTemplate!`)."
rolledPieceName(a::Symbol)::Symbol = Symbol("#rolled ", a)

"The iterator of a rolled template (`rolledTemplate!`)."
const ROLLED_ITERATOR = Symbol("\$rolled")

"""
    rolledTemplate!(into, a, templates, resolved, small, pieceOf, E) -> Bool

The value of the vector `a`, each of whose elements is a piece of its own (`pieceOf`), over one iterator
(`ROLLED_ITERATOR`), into `into` (`rolledPieceName`): its first element's value, each Integer literal subscript that
changes from element to element an affine function of the element's index (`m[k].v`, `m[k + 1].v` of
`\$DER.r.a.s[k]`: `m[\$rolled].v`, `m[\$rolled + 1].v`), checked at every element. False where an element's value is
not small, the values differ in more than such subscripts, or `a` is no vector.
"""
function rolledTemplate!(into::Dict{Symbol, SolvedTemplate}, a::Symbol, templates::Dict{Symbol, SolvedTemplate},
                         resolved::Dict{Symbol, IR.Expression}, small::Set{Symbol}, pieceOf::Dict{Symbol, Symbol},
                         E::Elements)::Bool
  (haskey(E.sizes, a) && length(E.sizes[a]) == 1) || return false
  local elements::Vector{Symbol} = E.elements[a]
  length(elements) >= 2 || return false
  local values::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(elements))
  local indices::Vector{Int} = Vector{Int}(undef, length(elements))
  for (j, d) in enumerate(elements)
    local p::Symbol = pieceOf[d]
    (p in small && haskey(resolved, p)) || return false
    local index::Vector{Int} = elementIndexOf(E, d)
    local own::Vector{IR.Subscript} = allSubscripts(templates[p].cref.cref)
    (length(own) == 1 && length(index) == 1) || return false
    local o::IR.Subscript = own[1]
    local at::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
    if IR.literalIndex(o) === nothing
      (o isa IR.INDEX && o.exp isa IR.CREF) || return false
      at[o.exp.cref.name] = IR.INTEGER(index[1])
    end
    values[j] = foldTree(withIteratorExpressions(resolved[p], at))
    indices[j] = index[1]
  end
  local first::Vector{Int} = Int[]
  local second::Vector{Int} = Int[]
  maskedSubscripts(values[1], first) == maskedSubscripts(values[2], second) || return false
  local step::Int = indices[2] - indices[1]
  (step != 0 && length(first) == length(second)) || return false
  local slopes::Vector{Int} = Vector{Int}(undef, length(first))
  local offsets::Vector{Int} = Vector{Int}(undef, length(first))
  for j in eachindex(first)
    local change::Int = second[j] - first[j]
    change % step == 0 || return false
    slopes[j] = change ÷ step
    offsets[j] = first[j] - slopes[j] * indices[1]
  end
  local value::IR.Expression = withAffineSubscripts(values[1], slopes, offsets)
  for j in eachindex(values)
    local at::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(ROLLED_ITERATOR => IR.INTEGER(indices[j]))
    foldTree(withIteratorExpressions(value, at)) == values[j] || return false
  end
  local head::SolvedTemplate = templates[pieceOf[elements[1]]]
  local iterator::IR.Subscript = IR.INDEX(IR.CREF(IR.ComponentRef(ROLLED_ITERATOR, IR.T_INTEGER()), IR.T_INTEGER()))
  local parts::Vector{IR.CrefPart} = IR.CrefPart[IR.CrefPart(q.name, IR.Subscript[s isa IR.INDEX ? iterator : s for s in q.subscripts], q.ty)
                                                 for q in head.cref.cref.parts]
  into[rolledPieceName(a)] = SolvedTemplate(IR.CREF(IR.ComponentRef(parts), head.cref.ty), Symbol[ROLLED_ITERATOR], value)
  return true
end

"`e` with the Integer literal subscripts of its references 0, their values into `literals` (in `IR.mapExp`'s order)."
function maskedSubscripts(e::IR.Expression, literals::Vector{Int})::IR.Expression
  return IR.mapExp(e) do x::IR.Expression
    (x isa IR.CREF && IR.hasSubscripts(x.cref)) || return x
    local parts::Vector{IR.CrefPart} = IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[maskedSubscript(s, literals) for s in p.subscripts], p.ty)
                                                   for p in x.cref.parts]
    return IR.CREF(IR.ComponentRef(parts), x.ty)
  end
end

"The subscript `s`, 0 for an Integer literal, its value into `literals` (`maskedSubscripts`)."
function maskedSubscript(s::IR.Subscript, literals::Vector{Int})::IR.Subscript
  local k::Union{Nothing, Int} = IR.literalIndex(s)
  k === nothing && return s
  push!(literals, k)
  return IR.INDEX(IR.INTEGER(0))
end

"""
`e` with its Integer literal subscripts (in `IR.mapExp`'s order, as `maskedSubscripts`) `slopes[j] * \$rolled +
offsets[j]`; those of slope 0 as they are.
"""
function withAffineSubscripts(e::IR.Expression, slopes::Vector{Int}, offsets::Vector{Int})::IR.Expression
  local next::Base.RefValue{Int} = Ref(0)
  return IR.mapExp(e) do x::IR.Expression
    (x isa IR.CREF && IR.hasSubscripts(x.cref)) || return x
    local parts::Vector{IR.CrefPart} = IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[affineSubscript(s, next, slopes, offsets) for s in p.subscripts], p.ty)
                                                   for p in x.cref.parts]
    return IR.CREF(IR.ComponentRef(parts), x.ty)
  end
end

"The subscript `s`, an Integer literal the `next` affine one of `withAffineSubscripts`."
function affineSubscript(s::IR.Subscript, next::Base.RefValue{Int}, slopes::Vector{Int}, offsets::Vector{Int})::IR.Subscript
  IR.literalIndex(s) === nothing && return s
  next[] += 1
  local j::Int = next[]
  slopes[j] == 0 && return s
  local k::IR.Expression = IR.CREF(IR.ComponentRef(ROLLED_ITERATOR, IR.T_INTEGER()), IR.T_INTEGER())
  local scaled::IR.Expression = slopes[j] == 1 ? k : IR.BINARY(IR.INTEGER(slopes[j]), IR.MUL, k, IR.T_INTEGER())
  return IR.INDEX(offsets[j] == 0 ? scaled : IR.BINARY(IR.INTEGER(offsets[j]), IR.ADD, scaled, IR.T_INTEGER()))
end

"""
    smallTargets(templates, namesOf, kept, solution, E) -> Set{Symbol}

The solved derivatives (arrays, scalars, pieces: their elements `namesOf`) whose elements' values in `solution` are
all at most `SUBSTITUTED_VALUE_NODE_LIMIT` nodes, put in where the element view puts them in; not a piece with an
element `kept`.
"""
function smallTargets(templates::Dict{Symbol, SolvedTemplate}, namesOf::Dict{Symbol, Vector{Symbol}}, kept::Set{Symbol},
                      solution::DerivativeSolution, E::Elements)::Set{Symbol}
  local small::Set{Symbol} = Set{Symbol}()
  for target in keys(templates)
    local piece::Bool = haskey(namesOf, target)
    local elementNames::Vector{Symbol} = piece ? namesOf[target] : haskey(E.elements, target) ? E.elements[target] : Symbol[target]
    (piece && any(d::Symbol -> d in kept, elementNames)) && continue
    all(d::Symbol -> hasSmallValue(solution, d), elementNames) &&
      push!(small, target)
  end
  return small
end

"The solved derivative (array, scalar or piece: `pieces`) the reference `x` in the value of the template `target` reads; `nothing` for none."
function templateRead(x::IR.Expression, target::Symbol, E::Elements, templates::Dict{Symbol, SolvedTemplate},
                      pieces::PieceReads)::Union{Nothing, Symbol}
  local s::Union{Nothing, Symbol} = solvedTarget(x, E, templates)
  (s !== nothing || !(x isa IR.CREF) || isempty(pieces.templates)) && return s
  return get(pieces.templates, (target, x), nothing)
end

"The solved derivative (array, scalar or piece: `pieces`) the reference `x` in the `i`-th equation reads; `nothing` for none."
function equationRead(x::IR.Expression, i::Int, E::Elements, templates::Dict{Symbol, SolvedTemplate},
                      pieces::PieceReads)::Union{Nothing, Symbol}
  local s::Union{Nothing, Symbol} = solvedTarget(x, E, templates)
  (s !== nothing || !(x isa IR.CREF) || isempty(pieces.equations)) && return s
  return get(pieces.equations, (i, x), nothing)
end

"""
    pieceReads(partition, view, templates, bodyOf, pieceOf) -> Tuple{PieceReads, Set{Symbol}, RolledReads}

The references into arrays solved in pieces (`pieceOf`: each piece's element => the piece) of the equations of
`partition` and of the templates' values that read elements of one piece at all the iterations of their equation or
template: that piece's value is put in there (`instantiated`). And the elements kept (`withKept`: defined by their
bodies, their values not put in): those of an array another reference reads (elements of several pieces, one not
solved, the whole array, or inside an equation that is neither a scalar nor a for-equation of them). And the
references, of equations and of templates' values, to arrays each of whose elements is a piece of its own, by array,
that read another piece at another iteration (rodChain's flanges, `\$DER.r.b.s[\$i1] = \$DER.r.a.s[\$i1]` with
`\$DER.r.a.s[k] = m[k].v`): their array's value is rolled (`rolledTemplate!`). The bodies the templates are made of
are not looked at: their definitions replace them.
"""
function pieceReads(partition::IR.Partition, view::Scalarized, templates::Dict{Symbol, SolvedTemplate},
                    bodyOf::Dict{Symbol, Tuple{Int, Vector{Int}}},
                    pieceOf::Dict{Symbol, Symbol})::Tuple{PieceReads, Set{Symbol}, RolledReads}
  local reads::PieceReads = PieceReads()
  local rolling::RolledReads = RolledReads()
  isempty(pieceOf) && return (reads, Set{Symbol}(), rolling)
  local E::Elements = view.elements
  local pieced::Set{Symbol} = Set{Symbol}(E.array[d][1] for d in keys(pieceOf))
  #= the iterations of each body; the equations of an array equation's elements =#
  local iterationsOf::Dict{Tuple{Int, Vector{Int}}, Vector{Vector{Int}}} = Dict{Tuple{Int, Vector{Int}}, Vector{Vector{Int}}}()
  local elementwise::Set{Int} = Set{Int}()
  for o in view.origins
    isempty(o.element) || (push!(elementwise, o.equation); continue)
    push!(get!(() -> Vector{Int}[], iterationsOf, (o.equation, o.path)), o.iteration)
  end
  local definitions::Set{Tuple{Int, Vector{Int}}} = Set{Tuple{Int, Vector{Int}}}(values(bodyOf))
  local keptArrays::Set{Symbol} = Set{Symbol}()
  for (i, eq) in enumerate(partition.equations)
    if i in elementwise
      keepPiecedReads!(keptArrays, eq, pieced, E)
      continue
    end
    equationPieceReads!(reads, keptArrays, rolling.equations, eq, i, Int[], Symbol[], iterationsOf, definitions, pieced, pieceOf, E)
  end
  for (target, t) in templates
    local key::Tuple{Int, Vector{Int}} = bodyOf[target]
    local iterations::Vector{Vector{Int}} = get(iterationsOf, key, Vector{Int}[])
    local iterators::Vector{Symbol} = templateBody(partition, key)[2]
    IR.foreachExp(x::IR.Expression -> (x isa IR.CREF && uniformPieceRead!(reads.templates, keptArrays, rolling.templates, (target, x), x, iterations, iterators, pieced, pieceOf, E); nothing),
                  t.value)
  end
  #= rolled: a vector of one-element pieces, not kept, not read at the same reference alike =#
  local pieceSize::Dict{Symbol, Int} = Dict{Symbol, Int}()
  foreach(p::Symbol -> (pieceSize[p] = get(pieceSize, p, 0) + 1), values(pieceOf))
  for a in rolledArrays(rolling)
    (a in keptArrays || !(haskey(E.sizes, a) && length(E.sizes[a]) == 1) ||
     !all(d::Symbol -> haskey(pieceOf, d) && pieceSize[pieceOf[d]] == 1, E.elements[a]) ||
     any(k::Tuple{Int, IR.CREF} -> haskey(reads.equations, k), get(rolling.equations, a, Tuple{Int, IR.CREF}[])) ||
     any(k::Tuple{Symbol, IR.CREF} -> haskey(reads.templates, k), get(rolling.templates, a, Tuple{Symbol, IR.CREF}[]))) || continue
    push!(keptArrays, a)
    dropRolled!(rolling, reads, a)
  end
  local kept::Set{Symbol} = Set{Symbol}(d for d in keys(pieceOf) if E.array[d][1] in keptArrays)
  return (reads, kept, rolling)
end

"The references of `eq` (the `i`-th equation, at `path` inside the `iterators`) into the arrays `pieced` (`pieceReads`)."
function equationPieceReads!(reads::PieceReads, keptArrays::Set{Symbol}, rolling::Dict{Symbol, Vector{Tuple{Int, IR.CREF}}}, eq::IR.Equation, i::Int, path::Vector{Int},
                             iterators::Vector{Symbol}, iterationsOf::Dict{Tuple{Int, Vector{Int}}, Vector{Vector{Int}}},
                             definitions::Set{Tuple{Int, Vector{Int}}}, pieced::Set{Symbol}, pieceOf::Dict{Symbol, Symbol},
                             E::Elements)::Nothing
  if eq isa IR.FOR_EQUATION
    local inner::Vector{Symbol} = vcat(iterators, eq.iterator.name)
    for (b, body) in enumerate(eq.body)
      equationPieceReads!(reads, keptArrays, rolling, body, i, vcat(path, b), inner, iterationsOf, definitions, pieced, pieceOf, E)
    end
    return nothing
  end
  eq isa IR.SCALAR_EQUATION || (keepPiecedReads!(keptArrays, eq, pieced, E); return nothing)
  (i, path) in definitions && return nothing
  local iterations::Union{Nothing, Vector{Vector{Int}}} = get(iterationsOf, (i, path), nothing)
  iterations === nothing && return nothing
  for side in (eq.lhs, eq.rhs)
    IR.foreachExp(x::IR.Expression -> (x isa IR.CREF && uniformPieceRead!(reads.equations, keptArrays, rolling, (i, x), x, iterations, iterators, pieced, pieceOf, E); nothing),
                  side)
  end
  return nothing
end

"The arrays of `pieced` that `eq` reads, kept (`pieceReads`)."
function keepPiecedReads!(keptArrays::Set{Symbol}, eq::IR.Equation, pieced::Set{Symbol}, E::Elements)::Nothing
  IR.foreachExp(eq) do x::IR.Expression
    x isa IR.CREF || return nothing
    local array::Symbol = readName(x, E.arrayNames)
    array in pieced && push!(keptArrays, array)
    nothing
  end
  return nothing
end

"""
The piece the reference `x` reads at all its `iterations` (values of `iterators`) into `into` under `key`; where it
reads an element that is not a piece's (the whole array), its array kept (`pieceReads`); elements of several pieces:
`key` into `rolling` under its array.
"""
function uniformPieceRead!(into::Dict{K, Symbol}, keptArrays::Set{Symbol}, rolling::Dict{Symbol, Vector{K}},
                           key::K, x::IR.CREF, iterations::Vector{Vector{Int}}, iterators::Vector{Symbol}, pieced::Set{Symbol},
                           pieceOf::Dict{Symbol, Symbol}, E::Elements)::Nothing where {K}
  local array::Symbol = readName(x, E.arrayNames)
  (array in pieced && !(array in keptArrays)) || return nothing
  local piece::Symbol = NO_ELEMENT_NAME
  local mixed::Bool = false
  #= the whole array: no element's piece =#
  if !IR.hasSubscripts(x.cref)
    push!(keptArrays, array)
    return nothing
  end
  local values::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for iteration in iterations
    for (k::Int, iterator::Symbol) in enumerate(iterators)
      values[iterator] = iteration[k]
    end
    local n::Symbol = elementNameAt(x, values, E)
    local p::Symbol = get(pieceOf, n, NO_ELEMENT_NAME)
    if p === NO_ELEMENT_NAME
      push!(keptArrays, array)
      return nothing
    end
    piece === NO_ELEMENT_NAME ? (piece = p) : (mixed = mixed || p !== piece)
  end
  piece === NO_ELEMENT_NAME && return nothing
  if mixed
    push!(get!(() -> K[], rolling, array), key)
    return nothing
  end
  local before::Symbol = get(into, key, piece)
  before === piece ? (into[key] = piece) : push!(keptArrays, array)
  return nothing
end

"""
    workingModel(model) -> IR.Model

A copy of `model` that `solvedInArrays` may change in place (`splitArrays!`) while `model` stays as it is: new
variables (`variableCopy`) and new partitions of new equations (`IR.copyEquation`: the expressions, immutable,
shared); the rest shared. In place of a `deepcopy` (MSL EngineV6: every expression node of 3716 equations made again).
"""
function workingModel(model::IR.Model)::IR.Model
  local variables::IR.VariableSet = variableSetCopy(model.variables)
  local partitions::Vector{IR.Partition} = IR.Partition[
    IR.Partition(p.index, p.association, copy(p.unknowns), IR.Equation[IR.copyEquation(eq) for eq in p.equations],
                 IR.Equation[IR.copyEquation(eq) for eq in p.initialEquations], deepcopy(p.adjacency), deepcopy(p.matching),
                 deepcopy(p.components)) for p in model.continuous]
  return IR.Model(model.name, variables, partitions, model.clocked, model.baseClocks, model.functions, model.initialMode,
                  model.modes, model.transitions, model.frontendModel)
end

"""
    takeReducedElements!(model, working) -> ElementCache

The elements the index reduction of `model` left (`REDUCED_ELEMENTS`), taken out, for its copy `working`
(`workingModel`: its variables, in the same order, the keys); a new cache where there are none.
"""
function takeReducedElements!(model::IR.Model, working::IR.Model)::ElementCache
  isempty(model.continuous) && return ElementCache()
  local kept::Union{Nothing, ElementCache} = pop!(REDUCED_ELEMENTS, model.continuous[1], nothing)
  kept === nothing && return ElementCache()
  local out::ElementCache = ElementCache(IdDict{IR.Variable, ArrayElements}(), IdDict{IR.Variable, ElementVariables}(),
                                         IdDict{IR.Equation, Union{Nothing, LazyBody}}(), kept.arrayNames)
  for (v::IR.Variable, w::IR.Variable) in zip(model.variables, working.variables)
    local elements::Union{Nothing, ArrayElements} = get(kept.arrays, v, nothing)
    elements === nothing || (out.arrays[w] = elements)
    local made::Union{Nothing, ElementVariables} = get(kept.variables, v, nothing)
    made === nothing || (out.variables[w] = made)
  end
  return out
end

"""
    solvedInArrays(model; known, shared) -> Tuple{IR.Model, Vector{Symbol}}

The model reduced in array form (`reduceIndexArrays!`) with its derivative unknowns solved for in array form (the
switch OMBACKEND_SOLVE_DERIVATIVES): a new model (its variables shared, its partition's equations new) and the
derivatives so solved (arrays and scalars). `model` is changed in place where a derivative array is split
(`splitArrays!`: its meaning and its scalarized form unchanged, but a split that throws part-way leaves it half split):
a caller that goes on with `model` passes a copy. The decisions are `solveDerivatives!`'s on the element
view (`derivativeSolution`; `known` as there); each body solved once for the derivative its iterations determine
(`solvedTemplate`), the values resolved (`resolvedTemplates`) and put in; an array solved from several bodies in
pieces (`arrayTemplates`). Checked: the result scalarized is the element view solved. NotHandled for a derivative
solved from an element of an array equation, or where the check fails. A derivative the element view solved with
the values of others put into its equation (`solveThroughSolved!`:
a stray inductance in series with a main one, MSL Machines' air gaps) is solved from its body with the others'
values put in (`withTemplateValues`). `shared`: the elements of its index reduction (`takeReducedElements!`). `forms`:
whether the compact forms are taken (`SolveForms`).
"""
function solvedInArrays(model::IR.Model;
                        known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
                        shared::ElementCache = ElementCache(),
                        forms::SolveForms = SolveForms())::Tuple{IR.Model, Vector{Symbol}}
  envSwitch("OMBACKEND_SOLVE_DERIVATIVES") || return (model, Symbol[])
  #= the element equations of the equations a split keeps (`ScalarCache`): the views of the split rounds share them;
     the view after the solve is new (the solve puts the derivatives into its view's) =#
  local cache::ScalarCache = ScalarCache()
  #= and the elements and element variables of the arrays a split leaves as they are (`ElementCache`; `shared`: the
     index reduction's, `takeReducedElements!`). The element equations of regular bodies not written (a shape table:
     the derivative solve reads them by their shapes, `derivativeSolution`; EngineV6: 11822 of 15779) =#
  local view::Scalarized = scalarizeArrays(model; cache, rows = EquationShapes(), shared)
  #= the coefficients that read only parameters as expressions: the array form's differ per element =#
  local solution::Union{Nothing, DerivativeSolution} =
    derivativeSolution(view.model, view.model.continuous[1]; known, literalCoefficients = false, shapes = view.elements.rows)
  solution === nothing && return (model, Symbol[])
  #= a derivative array whose elements are solved differently (slicing): split into its elements (`splitArrays!`, in
     place: the model's meaning, and its scalarized form, unchanged), then grouped again. The splits follow the element
     view's matching, which stays (its equations and unknowns do), so its solution is kept and only the array form's
     elements and origins are new (a scalarization); the values put in are the final view's, solved once more (its
     variables' order shapes the resolved expressions, and so which are small). MSL EngineV6 splits along its frames'
     chain, a frame per round (29 rounds): solving the element view each round took 18 s. =#
  local stale::Bool = false
  #= the templates of the bodies the splits keep (`TemplateCache`), made once over the rounds =#
  local templates::TemplateCache = TemplateCache()
  for _ in 1:64
    try
      stale || return solvedInArraysOnce(model, view, solution, cache, arrayTemplates(model, view, solution; templates, forms))
      #= after a split only the splits asked for (`arrayTemplates`), then the view solved: the stale view's values
         and check were made and dropped (EngineV6: 0.8 s). `view` is the model's view already (made after the last
         split; neither call changes the model or the view): scalarized again, 0.22 s. The templates are kept where
         the view solved made the same decisions (`sameDecisions`; EngineV6: 0.21 s) =#
      local found::TemplatesAndBodies = arrayTemplates(model, view, solution; templates, forms)
      local fresh::Union{Nothing, DerivativeSolution} =
        derivativeSolution(view.model, view.model.continuous[1]; known, literalCoefficients = false, shapes = view.elements.rows)
      fresh === nothing && return (model, Symbol[])
      sameDecisions(solution, fresh) || return solvedInArraysOnce(model, view, fresh, cache, arrayTemplates(model, view, fresh; templates, forms))
      return solvedInArraysOnce(model, view, fresh, cache, found)
    catch err
      (err isa NotHandled && needsSplit(err)) || rethrow()
      #= a for-equation solved from at some iterations only: over the runs of those that solve alike, not unrolled =#
      local ranges::Dict{Int, Vector{IR.Equation}} =
        (forms.compact && isempty(err.arrays)) ? solvedRanges(model, view, solution, err.equations) : Dict{Int, Vector{IR.Equation}}()
      isempty(ranges) || (forms.used[] = true)
      view = splitArrays!(model, view, err.arrays, err.equations; cache, ranges)
      stale = true
    end
  end
  throw(NotHandled("derivatives solved in array form: more splits than 64"))
end

"""
The solved derivatives' templates and their bodies (equation, path) by derivative array, scalar or piece
(`arrayTemplates`), and the elements the pieces solve, each with its piece.
"""
const TemplatesAndBodies = Tuple{Dict{Symbol, SolvedTemplate}, Dict{Symbol, Tuple{Int, Vector{Int}}}, Dict{Symbol, Symbol}}

"""
    pieceName(target, key) -> Symbol

The name of the piece of the derivative array `target` its body `key` (equation, path) solves (`arrayTemplates`): a
name no reference has (`solvedTarget` finds none): a piece's value is put in where `pieceReads` names its reference.
"""
pieceName(target::Symbol, key::Tuple{Int, Vector{Int}})::Symbol = Symbol("#piece ", target, " ", key[1], " ", join(key[2], ","))

"""
    sameDecisions(a, b) -> Bool

Whether the derivative solutions `a` and `b` solve the same derivatives from the same equations, the same through
others: what `arrayTemplates` reads of a solution (its values not), so the templates of `a` are `b`'s.
"""
sameDecisions(a::DerivativeSolution, b::DerivativeSolution)::Bool =
  keys(a.resolved) == keys(b.resolved) && a.equationOf == b.equationOf && a.through == b.through

"""
    unsubstitutedNote(eq, solution, E, templates, small) -> String

For a refusal: the solved derivatives an element equation of the array form still reads, and why their values were
not put in (no template of the array form, its values not small in the element view, or not resolved).
"""
function unsubstitutedNote(eq::IR.Equation, solution::DerivativeSolution, E::Elements, templates::Dict{Symbol, SolvedTemplate},
                           small::Set{Symbol})::String
  local notes::Vector{String} = String[]
  IR.foreachExp(eq) do x::IR.Expression
    (x isa IR.CREF && haskey(solution.resolved, x.cref.name)) || return nothing
    local target::Symbol = haskey(E.array, x.cref.name) ? E.array[x.cref.name][1] : x.cref.name
    push!(notes, "$(x.cref.name): " * (!haskey(templates, target) ? "no template ($(target))" : !(target in small) ? "not small" :
                                       "not resolved, reads " * readChain(target, E, templates)))
    nothing
  end
  return isempty(notes) ? "" : " (still read: " * join(unique(notes), "; ") * ")"
end

"A cycle among the templates' reads reachable from `target` (depth first), or the reads of `target`: for a refusal."
function readChain(target::Symbol, E::Elements, templates::Dict{Symbol, SolvedTemplate})::String
  local cycle::Vector{Symbol} = Symbol[]
  _findReadCycle!(cycle, Symbol[], Set{Symbol}(), target, E, templates) && return "cycle " * join(String.(cycle), " -> ")
  return join(String.(_solvedReads(target, E, templates)), ", ")
end

"The solved targets the template of `t` reads, each once, in the order read (`readChain`)."
function _solvedReads(t::Symbol, E::Elements, templates::Dict{Symbol, SolvedTemplate})::Vector{Symbol}
  local reads::Vector{Symbol} = Symbol[]
  IR.foreachExp(x::IR.Expression -> (local s::Union{Nothing, Symbol} = solvedTarget(x, E, templates); (s === nothing || s in reads) || push!(reads, s); nothing),
                templates[t].value)
  return reads
end

"""
Whether a chain of reads from `t` comes back to a target on `stack` (`readChain`, depth first; `done`: the targets
searched without one): the cycle onto `cycle`.
"""
function _findReadCycle!(cycle::Vector{Symbol}, stack::Vector{Symbol}, done::Set{Symbol}, t::Symbol, E::Elements,
                         templates::Dict{Symbol, SolvedTemplate})::Bool
  t in done && return false
  local at::Union{Nothing, Int} = findfirst(==(t), stack)
  if at !== nothing
    append!(cycle, stack[at:end]); push!(cycle, t)
    return true
  end
  push!(stack, t)
  for r in _solvedReads(t, E, templates)
    _findReadCycle!(cycle, stack, done, r, E, templates) && return true
  end
  pop!(stack); push!(done, t)
  return false
end

"""
    throughPartners(solution, E, bodyOf, namesOf, pieceOf) -> Dict{Symbol, Set{Symbol}}

The solved derivatives (arrays, scalars or pieces, the keys of `bodyOf`) the element view solved with the values of
others put into their equation (`DerivativeSolution.through`), each with those others (arrays, scalars, or the piece
of an element: `pieceOf`; a piece's elements `namesOf`). NotHandled, naming the arrays to split, where only some
elements of an array are solved so.
"""
function throughPartners(solution::DerivativeSolution, E::Elements, bodyOf::Dict{Symbol, Tuple{Int, Vector{Int}}},
                         namesOf::Dict{Symbol, Vector{Symbol}}, pieceOf::Dict{Symbol, Symbol})::Dict{Symbol, Set{Symbol}}
  local partners::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  isempty(solution.through) && return partners
  local mixed::Vector{Symbol} = Symbol[]
  for target in keys(bodyOf)
    local names::Vector{Symbol} = haskey(namesOf, target) ? namesOf[target] :
      haskey(E.elements, target) ? E.elements[target] : Symbol[target]
    local n::Int = count(d::Symbol -> haskey(solution.through, d), names)
    n == 0 && continue
    if n != length(names)
      push!(mixed, target)
      continue
    end
    local others::Set{Symbol} = Set{Symbol}()
    for d in names, o in solution.through[d]
      push!(others, haskey(pieceOf, o) ? pieceOf[o] : haskey(E.array, o) ? E.array[o][1] : o)
    end
    partners[target] = others
  end
  #= of a cycle of two the element view solves the one first by name again, per element: an array whose elements
     meet partners of other names (a rotation, MSL Machines' `i_ms = i_ss + RotationMatrix * i_rr`) is split =#
  isempty(mixed) ||
    throw(NotHandled("derivative arrays solved through the values of others for some of their elements " *
                     "($(length(mixed)) arrays: slicing)", sort!(mixed), Int[]))
  return partners
end

"""
    withTemplateValues(body, others, rows, iterators, view, solution, E, pieceOf, pieced, templates) -> SCALAR_EQUATION

The body `body` with the values of the solved derivatives `others` put in at their references (`instantiated`). A
reference into an array solved in pieces (`pieced`) takes the piece of the element it reads (`pieceRead`).
"""
function withTemplateValues(body::IR.SCALAR_EQUATION, others::Set{Symbol}, rows::Vector{Pair{Int, Symbol}},
                            iterators::Vector{Symbol}, view::Scalarized, solution::DerivativeSolution, E::Elements,
                            pieceOf::Dict{Symbol, Symbol}, pieced::Set{Symbol},
                            templates::Dict{Symbol, SolvedTemplate})::IR.SCALAR_EQUATION
  local insert::Function = (x::IR.Expression) -> begin
    local s::Union{Nothing, Symbol} = solvedTarget(x, E, templates)
    s === nothing && (s = pieceRead(x, rows, iterators, view, solution, E, pieceOf, pieced))
    return (s !== nothing && s in others) ? instantiated(templates[s], x::IR.CREF, templates[s].value) : x
  end
  return IR.SCALAR_EQUATION(IR.mapExp(insert, body.lhs), IR.mapExp(insert, body.rhs), body.ty, body.source,
                            body.attributes)
end

"""
    pieceRead(x, rows, iterators, view, solution, E, pieceOf, pieced) -> Union{Nothing, Symbol}

The piece whose value the element view put in at the reference `x` of a body (`DerivativeSolution.through`): at each
of its iterations `rows` (element view row => the derivative solved from it) `x` reads an element the row's
derivative was solved through, of the same piece. `nothing` for a reference into no array of `pieced`, or one read
so at none of the iterations; NotHandled where it is at only some of them, or reads elements of different pieces.
"""
function pieceRead(x::IR.Expression, rows::Vector{Pair{Int, Symbol}}, iterators::Vector{Symbol}, view::Scalarized,
                   solution::DerivativeSolution, E::Elements, pieceOf::Dict{Symbol, Symbol},
                   pieced::Set{Symbol})::Union{Nothing, Symbol}
  (x isa IR.CREF && IR.hasSubscripts(x.cref)) || return nothing
  readName(x, E.arrayNames) in pieced || return nothing
  local piece::Union{Nothing, Symbol} = nothing
  local hits::Int = 0
  #= one map of the iterators' values, set per row =#
  local values::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for (r, d) in rows
    for (iterator::Symbol, value::Int) in zip(iterators, view.origins[r].iteration)
      values[iterator] = value
    end
    for o in solution.through[d]
      (haskey(pieceOf, o) && isElementAt(x, values, o, E)) || continue
      piece === nothing || piece === pieceOf[o] ||
        throw(NotHandled("a reference read through elements of different pieces ($(x.cref.name))"))
      piece = pieceOf[o]
      hits += 1
      break
    end
  end
  hits == 0 && return nothing
  hits == length(rows) || throw(NotHandled("a reference read through a piece at only some iterations ($(x.cref.name))"))
  return piece
end

"""
The templates `solvedTemplate` made of a body, by its partition equation (identity), then its path and the rows it
solved (each row's iteration and derivative): a split round's `arrayTemplates` takes those of the equations the
splits kept (`splitEquations` keeps an equation that reads no split array, and its elements stay), the others are
new equations. MSL EngineV6: 2421 templates solved in each of its last 3 split rounds.
"""
const TemplateCache = IdDict{IR.Equation, Dict{Tuple{Vector{Int}, Vector{Tuple{Vector{Int}, Symbol}}}, SolvedTemplate}}

"The key of a body's rows in a `TemplateCache` entry: its path, each row's iteration and derivative."
templateKey(path::Vector{Int}, rows::Vector{Pair{Int, Symbol}}, view::Scalarized)::Tuple{Vector{Int}, Vector{Tuple{Vector{Int}, Symbol}}} =
  (path, Tuple{Vector{Int}, Symbol}[(view.origins[r].iteration, d) for (r, d) in rows])

"""
    arrayTemplates(model, view, solution; templates) -> Tuple{Dict{Symbol, SolvedTemplate}, Dict{Symbol, Tuple{Int, Vector{Int}}}}

The solved derivatives (arrays or scalars) of `model` in array form, of its element view `view` and its derivatives'
solution `solution`: each one's template (`solvedTemplate`) and its body (equation, path). A derivative array whose
elements are solved from several bodies (MSL EngineV6: each cylinder's frame from its own connection to the
crankshaft), or only some of them from one: a piece per body (`pieceName`), each body the definition of the elements
it solves (the elements returned, each with its piece; their values put in by `pieceReads`). The array stays whole,
no for-equation that reads it unrolled. A piece solved through the values of another piece's elements takes that piece's value
(`pieceRead`). NotHandled, naming the for-equations to split (iterations solved differently, or only some of them: a
split round takes them over runs of their iterations, `solvedRanges`, or unrolls them), and the arrays to split where
a piece reads another's elements at only some iterations: the only place `solvedInArraysOnce` asks for splits.
`templates`: those made in the rounds before (`TemplateCache`), taken and added to.
"""
function arrayTemplates(model::IR.Model, view::Scalarized, solution::DerivativeSolution;
                        templates::TemplateCache = TemplateCache(), forms::SolveForms = SolveForms())::TemplatesAndBodies
  local E::Elements = view.elements
  local partition::IR.Partition = model.continuous[1]
  #= the number of element rows of each body =#
  local rowCounts::Dict{Tuple{Int, Vector{Int}}, Base.RefValue{Int}} = Dict{Tuple{Int, Vector{Int}}, Base.RefValue{Int}}()
  for o::EquationOrigin in view.origins
    local rowCount::Base.RefValue{Int} = get!(() -> Ref(0), rowCounts, (o.equation, o.path))
    rowCount[] += 1
  end
  #= the rows each body's iterations solve, by body; each solved derivative array (or scalar) from one body =#
  local solvedRows::Dict{Tuple{Int, Vector{Int}}, Vector{Pair{Int, Symbol}}} = Dict{Tuple{Int, Vector{Int}}, Vector{Pair{Int, Symbol}}}()
  local bodyOf::Dict{Symbol, Tuple{Int, Vector{Int}}} = Dict{Symbol, Tuple{Int, Vector{Int}}}()
  #= every array split and for-equation unrolled (slicing), collected: together =#
  local splitArrays::Set{Symbol} = Set{Symbol}()
  local splitEquations::Set{Int} = Set{Int}()
  #= the bodies each target is solved from, in the order met =#
  local keysOf::Dict{Symbol, Vector{Tuple{Int, Vector{Int}}}} = Dict{Symbol, Vector{Tuple{Int, Vector{Int}}}}()
  for d in sort!(collect(keys(solution.resolved)))
    local r::Int = solution.equationOf[d]
    local origin::EquationOrigin = view.origins[r]
    isempty(origin.element) || throw(NotHandled("the derivative $(d) solved from an element of an array equation"))
    local key::Tuple{Int, Vector{Int}} = (origin.equation, origin.path)
    push!(get!(() -> Pair{Int, Symbol}[], solvedRows, key), r => d)
    local target::Symbol = haskey(E.array, d) ? E.array[d][1] : d
    local bodies::Vector{Tuple{Int, Vector{Int}}} = get!(() -> Tuple{Int, Vector{Int}}[], keysOf, target)
    key in bodies || push!(bodies, key)
  end
  #= a body whose iterations do not all solve a derivative: unrolled =#
  for (_, bodies) in keysOf, key in bodies
    length(solvedRows[key]) == rowCounts[key][] || push!(splitEquations, key[1])
  end
  #= arrays solved from several bodies, or only partly from one: in pieces, each piece's elements by name (`pieceOf`),
     the elements of a piece (`namesOf`) =#
  local pieced::Set{Symbol} = Set{Symbol}()
  for (target, bodies) in keysOf
    (length(bodies) > 1 || (haskey(E.elements, target) && length(solvedRows[bodies[1]]) != length(E.elements[target]))) &&
      push!(pieced, target)
  end
  #= without the compact forms (`SolveForms`): those arrays split, the for-equations that read them unrolled =#
  if !forms.compact && !(isempty(pieced) && isempty(splitEquations))
    for (target, bodies) in keysOf
      bodyOf[target] = bodies[1]
    end
    union!(splitArrays, pieced)
    splitClosure!(splitArrays, splitEquations, model, E, bodyOf)
    throw(NotHandled("derivative arrays solved element by element differently ($(length(splitArrays)) arrays, " *
                     "$(length(splitEquations)) for-equations: slicing)", sort!(collect(splitArrays)), sort!(collect(splitEquations))))
  end
  isempty(pieced) || (forms.used[] = true)
  local pieceOf::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}()
  local namesOf::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}()
  local ownerOf::Dict{Symbol, Symbol} = Dict{Symbol, Symbol}()
  for (target, bodies) in keysOf
    if !(target in pieced)
      bodyOf[target] = bodies[1]
      continue
    end
    for key in bodies
      local piece::Symbol = pieceName(target, key)
      bodyOf[piece] = key
      ownerOf[piece] = target
      local names::Vector{Symbol} = Symbol[d for (_, d) in solvedRows[key]]
      namesOf[piece] = names
      for d in names
        pieceOf[d] = piece
      end
    end
  end
  isempty(splitEquations) ||
    throw(NotHandled("for-equations whose iterations do not all solve a derivative ($(length(splitEquations)): slicing)",
                     Symbol[], sort!(collect(splitEquations))))
  local functions::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  local made::Dict{Symbol, SolvedTemplate} = Dict{Symbol, SolvedTemplate}()
  local partners::Dict{Symbol, Set{Symbol}} = throughPartners(solution, E, bodyOf, namesOf, pieceOf)
  for (target, key) in bodyOf
    haskey(partners, target) && continue
    local rows::Vector{Pair{Int, Symbol}} = solvedRows[key]
    local (body::IR.SCALAR_EQUATION, iterators::Vector{Symbol}) = templateBody(partition, key)
    local ofEquation::Dict{Tuple{Vector{Int}, Vector{Tuple{Vector{Int}, Symbol}}}, SolvedTemplate} =
      get!(() -> Dict{Tuple{Vector{Int}, Vector{Tuple{Vector{Int}, Symbol}}}, SolvedTemplate}(), templates, partition.equations[key[1]])
    local rowsKey::Tuple{Vector{Int}, Vector{Tuple{Vector{Int}, Symbol}}} = templateKey(key[2], rows, view)
    local before::Union{Nothing, SolvedTemplate} = get(ofEquation, rowsKey, nothing)
    if before !== nothing
      made[target] = before
      continue
    end
    #= a body its iterations solve for different references, or not in array form: unrolled (slicing) =#
    try
      made[target] = solvedTemplate(body, iterators, rows, view, E, model, functions, forms)
      ofEquation[rowsKey] = made[target]
    catch err
      (err isa NotHandled && !isempty(iterators)) || rethrow()
      push!(splitEquations, key[1])
    end
  end
  #= then those solved with the values of others put into their body (`solveThroughSolved!`): the body with the
     others' templates' values put in, as the element view puts their matched values in, solved the same way =#
  for target in sort!(collect(keys(partners)))
    local key::Tuple{Int, Vector{Int}} = bodyOf[target]
    key[1] in splitEquations && continue
    local others::Set{Symbol} = partners[target]
    all(o::Symbol -> haskey(made, o), others) ||
      throw(NotHandled("derivatives solved through the values of others that have no value in array form ($(target))"))
    local (body::IR.SCALAR_EQUATION, iterators::Vector{Symbol}) = templateBody(partition, key)
    local substituted::IR.SCALAR_EQUATION = body
    try
      substituted = withTemplateValues(body, others, solvedRows[key], iterators, view, solution, E, pieceOf, pieced, made)
    catch err
      err isa NotHandled || rethrow()
      #= a piece's elements read at only some of its iterations: its array split (slicing) =#
      push!(splitArrays, get(ownerOf, target, target))
      continue
    end
    try
      made[target] = solvedTemplate(substituted, iterators, solvedRows[key], view, E, model, functions, forms)
    catch err
      (err isa NotHandled && !isempty(iterators)) || rethrow()
      push!(splitEquations, key[1])
    end
  end
  if !isempty(splitArrays)
    splitClosure!(splitArrays, splitEquations, model, E, bodyOf)
    throw(NotHandled("derivative arrays solved element by element differently through others ($(length(splitArrays)) arrays, " *
                     "$(length(splitEquations)) for-equations: slicing)", sort!(collect(splitArrays)), sort!(collect(splitEquations))))
  end
  isempty(splitEquations) ||
    throw(NotHandled("for-equations whose iterations are solved differently ($(length(splitEquations)): slicing)",
                     Symbol[], sort!(collect(splitEquations))))
  return (made, bodyOf, pieceOf)
end

"""
    splitClosure!(arrays, equations, model, E, bodyOf)

The splits that splitting `arrays` and unrolling `equations` (`splitArrays!`) asks for next, added to `arrays`: an
equation that reads a split array is unrolled, so a derivative array of more than one element solved from it has its
elements from different equations, and is split in the next round; its readers are unrolled in turn. MSL EngineV6
split the angular velocities along its frames' chain, a frame per round (rounds 3 to 7 of 7, 0.1 s each). Not where
an array is split along its inner dimensions only (`innerSplittable`: its slices are new arrays of the next view),
nor for such an array found: the next round asks for those.
"""
function splitClosure!(arrays::Set{Symbol}, equations::Set{Int}, model::IR.Model, E::Elements,
                       bodyOf::Dict{Symbol, Tuple{Int, Vector{Int}}})::Nothing
  local variables::IR.VariableSet = model.variables
  local bases::Set{Symbol} = Set{Symbol}(familyBase(a, variables) for a in arrays)
  any(b::Symbol -> innerSplittable(model, b), bases) && return nothing
  #= the element view's arrays by their family; the equations reading each name (`readsArrays`), a whole record or
     array apart (the containers of a split array) =#
  local members::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}()
  for n in keys(E.elements)
    push!(get!(() -> Symbol[], members, familyBase(n, variables)), n)
  end
  local readers::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  local wholeReaders::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for (i, eq) in enumerate(model.continuous[1].equations)
    IR.foreachExp(eq) do x::IR.Expression
      x isa IR.CREF || return nothing
      local name::Symbol = readName(x, E.arrayNames)
      push!(get!(() -> Int[], readers, name), i)
      x.ty isa Union{IR.T_RECORD, IR.T_ARRAY} && push!(get!(() -> Int[], wholeReaders, name), i)
      nothing
    end
  end
  #= the derivative arrays of more than one element, by the equation they are solved from =#
  local solvedFrom::Dict{Int, Vector{Symbol}} = Dict{Int, Vector{Symbol}}()
  for (target, key) in bodyOf
    (haskey(E.elements, target) && length(E.elements[target]) > 1) && push!(get!(() -> Symbol[], solvedFrom, key[1]), target)
  end
  local unrolled::Set{Int} = copy(equations)
  local newEquations::Vector{Int} = collect(equations)
  local queue::Vector{Symbol} = collect(bases)
  while !(isempty(queue) && isempty(newEquations))
    for b in queue, n in get(members, b, Symbol[])
      local reading::Vector{Int} = copy(get(readers, n, Int[]))
      foreach(c::Symbol -> append!(reading, get(wholeReaders, c, Int[])), arrayContainers(Set{Symbol}((n,))))
      for i in reading
        i in unrolled && continue
        push!(unrolled, i); push!(newEquations, i)
      end
    end
    empty!(queue)
    for i in newEquations, target in get(solvedFrom, i, Symbol[])
      local b::Symbol = familyBase(target, variables)
      (b in bases || innerSplittable(model, b)) && continue
      push!(bases, b); push!(arrays, target); push!(queue, b)
    end
    empty!(newEquations)
  end
  return nothing
end

"Copies of the written equations of `rows` (`IR.copyEquation`), its unwritten places unwritten."
function copiedRows(rows::Vector{IR.Equation})::Vector{IR.Equation}
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(rows))
  for k::Int in eachindex(rows)
    isassigned(rows, k) && (out[k] = IR.copyEquation(rows[k]))
  end
  return out
end

"""
    shareLazyBodies!(lazy, copy, original)

The bodies of `copy`, an equation of the same content as `original` (a copy left as it was), as those of `original`
in `lazy` (`Elements.lazy`): a row of a body that is not regular stays unwritten where an iteration written before
names it (`RenamedRows`), which a body met anew does not know.
"""
function shareLazyBodies!(lazy::IdDict{IR.Equation, Union{Nothing, LazyBody}}, copy::IR.Equation, original::IR.Equation)::Nothing
  if copy isa IR.FOR_EQUATION && original isa IR.FOR_EQUATION
    for (a::IR.Equation, b::IR.Equation) in zip(copy.body, original.body)
      shareLazyBodies!(lazy, a, b)
    end
  elseif haskey(lazy, original)
    lazy[copy] = lazy[original]
  end
  return nothing
end

"""
Whether the `j`-th equations of `a` and `b`, not both written, are of one shape with the same names (`shapeAt!`):
the same equation (each its class's first renamed by those names), compared without writing an unwritten one.
"""
function sameRowShape(shapes::Union{Nothing, EquationShapes}, a::Vector{IR.Equation}, b::Vector{IR.Equation}, j::Int)::Bool
  (shapes === nothing || (isassigned(a, j) && isassigned(b, j))) && return false
  local sa::Union{Nothing, EquationShape} = shapeAt!(shapes, a, j)
  local sb::Union{Nothing, EquationShape} = shapeAt!(shapes, b, j)
  (sa === nothing || sb === nothing) && return false
  return sa.class === sb.class && sa.names == sb.names
end

"""
    solvedInArraysOnce(model, view, solution, cache[, found]) -> Tuple{IR.Model, Vector{Symbol}}

`solvedInArrays` without splitting, of the model's element view `view` and its derivatives' solution `solution`:
NotHandled, naming the arrays or for-equations to split, where solved differently (`arrayTemplates`). `found`:
`arrayTemplates` of `view` already (of a solution of the same decisions, `sameDecisions`). `cache`: the element
equations `view` was made of (`ScalarCache`); the check takes those of the equations the solve leaves as they are
from there (copies), and scalarizes the others (EngineV6: 5056 of 8150 equations left as they were; with the
templates kept its solve took 2.40 s, 2.80 s before).
"""
function solvedInArraysOnce(model::IR.Model, view::Scalarized, whole::DerivativeSolution, cache::ScalarCache,
                            found::TemplatesAndBodies = arrayTemplates(model, view, whole))::Tuple{IR.Model, Vector{Symbol}}
  local elementPartition::IR.Partition = view.model.continuous[1]
  local E::Elements = view.elements
  local partition::IR.Partition = model.continuous[1]
  local (templates::Dict{Symbol, SolvedTemplate}, bodyOf::Dict{Symbol, Tuple{Int, Vector{Int}}}, pieceOf::Dict{Symbol, Symbol}) = found
  #= a piece's value put in where a reference reads that piece alone (`pieceReads`); the elements of the others kept:
     defined by their equations, their values not put into others' (`withKept`) =#
  local (pieces::PieceReads, kept::Set{Symbol}, rolling::RolledReads) =
    pieceReads(partition, view, templates, bodyOf, pieceOf)
  local namesOf::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}()
  for (d, p) in pieceOf
    push!(get!(() -> Symbol[], namesOf, p), d)
  end
  #= a solved derivative put in where the element view puts its elements' values in (all of them small); an array of
     one-element pieces read at another piece per iteration by its value rolled (`rolledSolution`) =#
  local rolled::Dict{Symbol, SolvedTemplate} = Dict{Symbol, SolvedTemplate}()
  local (solution::DerivativeSolution, small::Set{Symbol}, resolved::Dict{Symbol, IR.Expression}) =
    rolledSolution(whole, kept, templates, namesOf, pieceOf, pieces, rolling, rolled, E)
  local readTemplates::Dict{Symbol, SolvedTemplate} = isempty(rolled) ? templates : merge(templates, rolled)
  local readValues::Dict{Symbol, IR.Expression} =
    isempty(rolled) ? resolved : merge(resolved, Dict{Symbol, IR.Expression}(n => t.value for (n, t) in rolled))
  local readSmall::Set{Symbol} = isempty(rolled) ? small : union(small, keys(rolled))
  #= the values put in (a copy: the model with its arrays stays the scalarized path's), the bodies their definitions =#
  local equations::Vector{IR.Equation} = IR.Equation[IR.copyEquation(eq) for eq in partition.equations]
  #= whether a value was put into the equation mapped (the ones left keep their element equations for the check) =#
  local putIn::Base.RefValue{Bool} = Ref(false)
  #= the equation mapped (`equationRead`) =#
  local current::Base.RefValue{Int} = Ref(0)
  local substitute::Function = (x::IR.Expression) -> begin
    local s::Union{Nothing, Symbol} = equationRead(x, current[], E, readTemplates, pieces)
    (s === nothing || !(s in readSmall)) && return x
    local value::Union{Nothing, IR.Expression} = get(readValues, s, nothing)
    value === nothing && return x
    putIn[] = true
    return instantiated(readTemplates[s], x, value)
  end
  local left::Vector{Bool} = fill(true, length(equations))
  for (i, eq) in enumerate(equations)
    putIn[] = false
    current[] = i
    equations[i] = IR.mapEquation!(substitute, eq)
    left[i] = !putIn[]
  end
  for (target, value) in resolved
    local (i::Int, path::Vector{Int}) = bodyOf[target]
    local old::IR.SCALAR_EQUATION = templateBody(partition, (i, path))[1]
    local definition::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION(templates[target].cref, value, IR.T_REAL(), old.source, old.attributes)
    isempty(path) ? (equations[i] = definition) : replaceBody!(equations[i]::IR.FOR_EQUATION, path, definition)
    left[i] = false
  end
  local solvedPartition::IR.Partition = IR.Partition(partition.index, partition.association, partition.unknowns, equations,
                                       partition.initialEquations)
  local solved::IR.Model = IR.Model(model.name, model.variables, IR.Partition[solvedPartition], model.clocked, model.baseClocks,
                          model.functions, model.initialMode, model.modes, model.transitions, model.frontendModel)
  #= the check: the array form's elements are the element view's solved equations. Those of an equation left as it
     was are its element equations in `view`, copied before the solve changes them in place (`substituteDerivatives!`) =#
  local leftElements::ScalarCache = ScalarCache()
  for (i, eq) in enumerate(equations)
    left[i] || continue
    local entry::Union{Nothing, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}} = get(cache, partition.equations[i], nothing)
    entry === nothing && continue
    leftElements[eq] = (copiedRows(entry[1]), entry[2])
    #= its unwritten rows are the view's: by the bodies the view met (their rows renamed so far, `RenamedRows`) =#
    E.rows === nothing || shareLazyBodies!(E.lazy, eq, partition.equations[i])
  end
  local shapes::Union{Nothing, EquationShapes} = E.rows
  #= the rows of the element view kept unwritten with values put in (by shape: `SubstitutedRows`) =#
  local substitutedRows::BitVector = falses(length(elementPartition.equations))
  substituteDerivatives!(elementPartition, solution, view.model.variables; shapes, substituted = substitutedRows, kept)
  #= the solved model has the model's variables: the view's tables are its own; its unwritten rows stood for by a
     view of their own (`scalarized`, the element view's variables) =#
  local (minePartition::IR.Partition, mineOrigins::Vector{EquationOrigin}, mineStarts::Vector{Int}) =
    scalarPartition(solvedPartition, E, leftElements)
  local mine::Vector{IR.Equation} = minePartition.equations
  shapes === nothing ||
    scalarized(IR.Model(model.name, view.model.variables, IR.Partition[minePartition], model.clocked, model.baseClocks,
                        model.functions, model.initialMode, model.modes, model.transitions, model.frontendModel),
               mineOrigins, E, copy(equations), mineStarts, leftElements)
  length(mine) == length(elementPartition.equations) ||
    throw(NotHandled("derivatives solved in array form: $(length(mine)) element equations, the element view $(length(elementPartition.equations))"))
  #= scalar and if-equations folded (`sameEquation`: a whole array's value written out per element, `{0, 0, 0}[1] * r`);
     two unwritten rows of an equation left as it was are the view's row (`shareLazyBodies!`), of another by their
     shapes (`sameRowShape`; written or not) =#
  local viewRows::Vector{IR.Equation} = elementPartition.equations
  for j::Int in eachindex(mine)
    (!isassigned(mine, j) && !isassigned(viewRows, j) && left[view.origins[j].equation] && !substitutedRows[j]) && continue
    sameRowShape(shapes, mine, viewRows, j) && continue
    local a::IR.Equation = equationAt!(shapes, mine, j)
    local b::IR.Equation = equationAt!(shapes, elementPartition.equations, j)
    (a isa Union{IR.SCALAR_EQUATION, IR.IF_EQUATION} ? sameEquation(a, b) : string(a) == string(b)) ||
      throw(NotHandled("derivatives solved in array form: $(equationLine(a)) for the element view's $(equationLine(b))" *
                       unsubstitutedNote(a, solution, E, templates, small)))
  end
  #= the solved derivatives: a piece by its array =#
  local names::Set{Symbol} = Set{Symbol}(t for t in keys(resolved) if !haskey(namesOf, t))
  for d in keys(pieceOf)
    push!(names, E.array[d][1])
  end
  return (solved, sort!(collect(names)))
end
