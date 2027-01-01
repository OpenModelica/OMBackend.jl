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

#= The structure of a continuous partition as index reduction sees it: scalar rows over the
   continuous-time Real variables, each variable linked to its derivative. =#

"""
    NotHandled(reason)
    NotHandled(reason, arrays, equations)
    NotHandled(reason, underived)

What index reduction does not handle (yet): the model is left to the MTK path. With arrays kept, the arrays whose
elements a plan treats differently and the for-equations (by index in the partition) whose iterations it
differentiates differently: the array form takes the plan once those are split (`splitArrays!`). `underived`: the function whose derivative is missing,
which may have one from its algorithm (`withAlgorithmDerivatives!`).
"""
struct NotHandled <: Exception
  reason::String
  arrays::Vector{Symbol}
  equations::Vector{Int}
  underived::Union{Nothing, Symbol}
end

NotHandled(reason::String) = NotHandled(reason, Symbol[], Int[], nothing)
NotHandled(reason::String, arrays::Vector{Symbol}, equations::Vector{Int}) = NotHandled(reason, arrays, equations, nothing)
NotHandled(reason::String, underived::Symbol) = NotHandled(reason, Symbol[], Int[], underived)

"Whether `e` names arrays or for-equations whose splitting would let the array form take the plan (slicing)."
needsSplit(e::NotHandled)::Bool = !(isempty(e.arrays) && isempty(e.equations))

Base.showerror(io::IO, e::NotHandled) = print(io, "index reduction does not handle ", e.reason)

"""
    Row(equation, position)

A scalar equation of the partition: the `position`-th equation of `partition.equations[equation]`
(a scalar equation's only one; an if-equation's `position`-th equation of each branch; an
algorithm's `position`-th output).
"""
struct Row
  equation::Int
  position::Int
end

"""
A shape class's partial derivative by one of its references, kept for its equations (`partialDerivative!`): the
expression; `nothing`, differentiation does not give it (for none of the class); `missing`, not one the others take
renamed (each equation's is made for it).
"""
const ShapePartial = Union{Nothing, Missing, IR.Expression}

"""
    Structure

The continuous-time structure of a partition (Pantelides' bipartite graph with its derivative
links), grown by `pantelides!`:
- `variables`: the continuous Real variables by name, the derivatives `pantelides!` adds after
  them, `crefs` their references (a derivative's `IR.derivativeCref` of its variable's);
  `derivative[v]` the variable holding v's derivative (0: none), `antiderivative[v]` the
  variable v is the derivative of (0: none).
- `rows`: the partition's scalar equations, then the differentiated ones; `incidence[r]` the
  variables row r reads (each lower derivative too), `differentiated[r]` the row holding r's
  derivative (0: none), `origin[r]` the row r is the derivative of (0: none).
"""
mutable struct Structure
  variables::Vector{Symbol}
  crefs::Vector{IR.ComponentRef}
  index::Dict{Symbol, Int}
  derivative::Vector{Int}
  antiderivative::Vector{Int}
  rows::Vector{Row}
  incidence::Vector{Vector{Int}}
  differentiated::Vector{Int}
  origin::Vector{Int}
  inlined::Dict{Int, IR.Equation}
  shapes::EquationShapes
  "The partial derivatives made per shape (`partialDerivative!`): of a class's first equation by its k-th reference."
  partials::Dict{Tuple{ShapeClass, Int}, ShapePartial}
end

"""
    inlinedEquation!(s, eq, partition, functions) -> Equation

The `eq`-th equation of `partition`, the one `s` is the structure of, with its calls inlined (`inlineEquation`), made
once and kept in `s`: the differentiated equations, the start values carried through the equations and the generic
point each read it (MSL EngineV6: the 10498 equations inlined again for the carried start values, 193 of the 233 MiB
of the choice of dummy derivatives). Read only: the passes share it.
"""
function inlinedEquation!(s::Structure, eq::Int, partition::IR.Partition, functions::Dict{Symbol, IR.ModelicaFunction})::IR.Equation
  local kept::Union{Nothing, IR.Equation} = get(s.inlined, eq, nothing)
  kept === nothing || return kept
  local e::IR.Equation = partition.equations[eq]
  local byShape::Union{Nothing, IR.Equation} = inlinedByShape(s.shapes, e, functions)
  local made::IR.Equation = byShape === nothing ? inlineEquation(e, functions) : byShape
  s.inlined[eq] = made
  return made
end

"""
    inlinedByShape(shapes, e, functions) -> Union{Nothing, Equation}

`inlineEquation` of the scalar equation `e` from its shape class's first equation inlined (`InlinedShape`, made once
per class): that one's sides with the references of `e` in place, a field or element of one by the same parts after
it. `nothing` where `e` has no shape, the class's inlined form names a reference this does not tell, or `e` names a
variable by references that differ (`ownReferences`): inlined itself then.
"""
function inlinedByShape(shapes::EquationShapes, @nospecialize(e::IR.Equation), functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.Equation}
  local shape::Union{Nothing, EquationShape} = shapeOf!(shapes, e)
  shape === nothing && return nothing
  local class::ShapeClass = shape.class
  local template::Union{Nothing, InlinedShape} = get!(() -> inlinedShape(shapes, class, functions), shapes.inlined, class)
  template === nothing && return nothing
  local eq::IR.SCALAR_EQUATION = e::IR.SCALAR_EQUATION
  template.same && return eq
  local own::Union{Nothing, Vector{IR.Expression}} = ownReferences(eq, shape.names)
  own === nothing && return nothing
  local nodes::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(template.names))
  for j::Int in eachindex(nodes)
    local base::IR.CREF = own[template.from[j]]::IR.CREF
    nodes[j] = isempty(template.parts[j]) ? base :
               IR.CREF(IR.ComponentRef(IR.CrefPart[base.cref.parts; template.parts[j]]), (template.references[j]::IR.CREF).ty)
  end
  return IR.SCALAR_EQUATION(withReferences(template.lhs, template.names, nodes), withReferences(template.rhs, template.names, nodes),
                            eq.ty, eq.source, eq.attributes)
end

"The `InlinedShape` of `class`: its first equation inlined, each reference of the result told by one of the equation's; `nothing` where one is not."
function inlinedShape(shapes::EquationShapes, class::ShapeClass, functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, InlinedShape}
  local leading::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION(class.lhs, class.rhs, IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)
  local inlined::IR.SCALAR_EQUATION = inlineEquation(leading, functions)::IR.SCALAR_EQUATION
  (inlined.lhs === class.lhs && inlined.rhs === class.rhs) &&
    return InlinedShape(true, class.lhs, class.rhs, class.names, IR.Expression[], Int[], Vector{IR.CrefPart}[])
  local own::Union{Nothing, Vector{IR.Expression}} = ownReferences(leading, class.names)
  own === nothing && return nothing
  local made::Union{Nothing, EquationShape} = shapeOf!(shapes, inlined)
  made === nothing && return nothing
  local references::Union{Nothing, Vector{IR.Expression}} = ownReferences(inlined, made.names)
  references === nothing && return nothing
  local from::Vector{Int} = Vector{Int}(undef, length(references))
  local parts::Vector{Vector{IR.CrefPart}} = Vector{Vector{IR.CrefPart}}(undef, length(references))
  for (j::Int, reference::IR.Expression) in enumerate(references)
    local result::Vector{IR.CrefPart} = (reference::IR.CREF).cref.parts
    #= a subscript that is no literal reads a reference of its own: not told by the parts =#
    isempty(IR.openSubscripts(reference.cref)) || return nothing
    #= the equation's reference whose parts are the first of the result's: the longest =#
    local (best::Int, length_::Int) = (0, 0)
    for (k::Int, x::IR.Expression) in enumerate(own)
      local given::Vector{IR.CrefPart} = (x::IR.CREF).cref.parts
      (length(given) > length_ && length(given) <= length(result) && isempty(IR.openSubscripts(x.cref)) &&
       all(i::Int -> sameCrefPart(given[i], result[i]), eachindex(given))) || continue
      (best, length_) = (k, length(given))
    end
    best == 0 && return nothing
    #= the same reference: the equation's own node, of its type =#
    (length_ == length(result) && !isequal((own[best]::IR.CREF).ty, reference.ty)) && return nothing
    from[j] = best
    parts[j] = result[(length_ + 1):end]
  end
  return InlinedShape(false, inlined.lhs, inlined.rhs, made.names, references, from, parts)
end

"""
    ownReferences(e, names) -> Union{Nothing, Vector{IR.Expression}}

The reference of `e` to each of `names` (its shape's): the node itself. `nothing` where `e` names one of them by two
references that are not the same (their parts or types differ): which one a renamed form takes is then not told by
name.
"""
function ownReferences(e::IR.SCALAR_EQUATION, names::Vector{Symbol})::Union{Nothing, Vector{IR.Expression}}
  local nodes::Vector{IR.Expression} = Vector{IR.Expression}(undef, length(names))
  local uniform::Base.RefValue{Bool} = Ref(true)
  local visit::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return nothing
    local k::Int = IR.shapePosition(names, x.cref.name)
    k == 0 && return nothing
    if !isassigned(nodes, k)
      nodes[k] = x
    elseif nodes[k] !== x && !sameReference(nodes[k]::IR.CREF, x)
      uniform[] = false
    end
    return nothing
  end
  IR.foreachExp(visit, e.lhs)
  IR.foreachExp(visit, e.rhs)
  (uniform[] && all(k::Int -> isassigned(nodes, k), eachindex(nodes))) || return nothing
  return nodes
end

"Whether two references are the same node for node: their types and their parts (`sameCrefPart`)."
sameReference(a::IR.CREF, b::IR.CREF)::Bool =
  isequal(a.ty, b.ty) && length(a.cref.parts) == length(b.cref.parts) &&
  all(i::Int -> sameCrefPart(a.cref.parts[i], b.cref.parts[i]), eachindex(a.cref.parts))

"`e` with each reference named the k-th of `from` replaced by the k-th of `nodes`."
function withReferences(e::IR.Expression, from::Vector{Symbol}, nodes::Vector{IR.Expression})::IR.Expression
  local replace::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return x
    local k::Int = IR.shapePosition(from, x.cref.name)
    return k == 0 ? x : nodes[k]
  end
  return IR.mapExp(replace, e)
end

"Whether two parts of references are the same: name, subscripts and type."
sameCrefPart(a::IR.CrefPart, b::IR.CrefPart)::Bool = a.name === b.name && a.subscripts == b.subscripts && a.ty == b.ty

"The number of times `v` is a derivative: 0 for a variable, 1 for a derivative, ..."
function derivativeOrder(s::Structure, v::Int)::Int
  local n = 0
  while s.antiderivative[v] != 0
    v = s.antiderivative[v]
    n += 1
  end
  return n
end

"The variable `v` is a derivative of, at order 0 (itself for a variable)."
function baseVariable(s::Structure, v::Int)::Int
  while s.antiderivative[v] != 0
    v = s.antiderivative[v]
  end
  return v
end

"Whether `v` is a highest derivative: an unknown of the matching (no derivative of it occurs)."
isHighest(s::Structure, v::Int)::Bool = s.derivative[v] == 0

"""
    addVariable!(s, cref) -> Int

The variable of reference `cref` as a variable of the structure (once, by its name); its index.
"""
function addVariable!(s::Structure, cref::IR.ComponentRef)::Int
  local name::Symbol = cref.name
  local i = get(s.index, name, 0)
  i != 0 && return i
  push!(s.variables, name)
  push!(s.crefs, cref)
  push!(s.derivative, 0)
  push!(s.antiderivative, 0)
  s.index[name] = length(s.variables)
  return length(s.variables)
end

"""
    discreteTargets(partition) -> Set{Symbol}

The variables a when-equation of the partition assigns: discrete, known to the continuous
system (as parameters, constants and time are).
"""
function discreteTargets(partition::IR.Partition)::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  for i::Int in eachindex(partition.equations)
    #= an equation not written (`RowSource`) is a scalar one =#
    isassigned(partition.equations, i) || continue
    local eq::IR.Equation = partition.equations[i]
    eq isa IR.WHEN_EQUATION || continue
    for b in eq.branches, s::IR.Statement in b.body
      whenAssignedNames!(out, s)
    end
  end
  return out
end

"The names the statement `s` assigns a reference to (its nested statements too) into `out` (`discreteTargets`)."
function whenAssignedNames!(out::Set{Symbol}, s::IR.Statement)::Nothing
  if s isa IR.ASSIGNMENT
    s.lhs isa IR.CREF && push!(out, s.lhs.cref.name)
  elseif s isa Union{IR.IF_STATEMENT, IR.WHEN_STATEMENT}
    for b in s.branches, x::IR.Statement in b.body
      whenAssignedNames!(out, x)
    end
    if s isa IR.IF_STATEMENT
      for x::IR.Statement in s.elseBody
        whenAssignedNames!(out, x)
      end
    end
  elseif s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT}
    for x::IR.Statement in s.body
      whenAssignedNames!(out, x)
    end
  end
  return nothing
end

"""
    isContinuousVariable(v, discretes) -> Bool

Whether `v` is a continuous-time unknown or state of the continuous system: Real, a state, a
state derivative or an algebraic variable, not a when-equation's target.
"""
function isContinuousVariable(v::IR.Variable, discretes::Set{Symbol})::Bool
  v.ty isa IR.T_REAL || return false
  v.name in discretes && return false
  return v.kind isa IR.ContinuousKind
end

"The built-in calls whose arguments are not read at the current time as continuous variables."
const NOT_CONTINUOUS_READS = (:pre, :previous, :edge, :change, :initial, :terminal, :sample, :delay,
                              :spatialDistribution, :cardinality)

"""
    continuousReads!(out, e, resolve)

The continuous variables `e` reads, into `out`: `resolve(name)` gives the variables a reference
names (itself; a record's fields or an array's elements for a whole record or array passed to
a function, `Frames.resolve2(frame_a.R, ...)`; none for a parameter or a discrete). Not those
under pre(), edge(), change() and delay() (known at the current time); only the actual
argument of homotopy(). Each once, in the order first met: the reads collected, then the repeated ones dropped
(`unique!`), not each looked up among those before (a sum of 4000 elements, O(n^2): 11 ms of a structure).
"""
function continuousReads!(out::Vector{Symbol}, @nospecialize(e::IR.Expression), resolve::F)::Vector{Symbol} where {F}
  local before::Int = length(out)
  _continuousReads!(out, e, resolve)
  length(out) > before && unique!(out)
  return out
end

"`continuousReads!` without dropping the repeated reads."
function _continuousReads!(out::Vector{Symbol}, @nospecialize(e::IR.Expression), resolve::F)::Vector{Symbol} where {F}
  if e isa IR.CREF
    appendReads!(out, resolve, e.cref.name)
    #= a reference's children are its subscripts' expressions: no vector of them for one without =#
    if IR.hasSubscripts(e.cref)
      for c in IR.children(e)
        _continuousReads!(out, c, resolve)
      end
    end
    return out
  end
  if e isa IR.CALL && e.attributes.builtin
    e.name in NOT_CONTINUOUS_READS && return out
    if e.name === :homotopy
      return _continuousReads!(out, e.arguments[1], resolve)
    end
    #= der() of an expression is expanded first (`expandDerivatives!`): one left is not handled =#
    e.name === :der && throw(NotHandled("der() of an expression ($(IR.toString(e)))"))
  end
  if e isa IR.ARRAY_CONSTRUCTOR
    #= the body for each value of its iterator (`x[i]` is `x[2]`: a variable), over a literal 1:n =#
    local range = length(e.iterators) == 1 ? e.iterators[1].range : nothing
    if range isa IR.RANGE && isOne(range.start) && range.step === nothing && range.stop isa IR.INTEGER
      for k::Int in 1:range.stop.value
        _continuousReads!(out, withIterator(e.body, e.iterators[1].name, k), resolve)
      end
      return out
    end
    readsIterated(e) && throw(NotHandled("an array constructor reading variables by its iterator over a range that is not constant"))
  end
  for c in IR.children(e)
    _continuousReads!(out, c, resolve)
  end
  return out
end

"""
    expandDerivatives!(equations, continuous, variables, functions) -> Vector{Symbol}

der() of an expression in `equations` (in place) replaced by its time derivative, each variable
of `continuous` it reads by that variable's derivative (`der(a - k * b)` is `der(a) - k * der(b)`,
`der({x, y})` is `{der(x), der(y)}`, a parameter's derivative 0): MSL FluxTubes' hysteresis
`der(hystR - mu0 * Hstat)`, a MultiBody constraint's `der(frame_b.r_0)`. The variables read
this way (each one's derivative the structure adds). `shapes`: the equations' shapes; one of a shape without a
der() (`hasDerivative!`) is not walked.
"""
function expandDerivatives!(equations::Vector{IR.Equation}, continuous::Set{Symbol}, variables::IR.VariableSet,
                            functions::Dict{Symbol, IR.ModelicaFunction};
                            shapes::Union{Nothing, EquationShapes} = nothing)::Vector{Symbol}
  local derived = Symbol[]
  local seen::Set{Symbol} = Set{Symbol}()
  #= the variables whose derivative the expansion of one equation asked for, in order =#
  local asked::Vector{Symbol} = Symbol[]
  local recording::Base.RefValue{Bool} = Ref(false)
  local variable = (name::Symbol) -> begin
    name in continuous || return nothing
    name in seen || (push!(seen, name); push!(derived, name))
    recording[] && push!(asked, name)
    return IR.CREF(IR.derivativeCref(variables[name].cref), IR.T_REAL())
  end
  local seeds = Seeds(variable, 1.0, functions)
  local expand = (@nospecialize(e::IR.Expression)) -> (e isa IR.CALL && e.attributes.builtin && e.name === :der) ?
    differentiate(only(e.arguments), seeds) : e
  #= the equations not written (`RowSource`), where a pass's rows by shape stand for them (`DerivedRows`): expanded by
     shape, the first of a class and a key (`DerivativeTemplates`) written and expanded =#
  local source::Union{Nothing, RowSource} = rowSource(shapes, equations)
  local templates::DerivativeTemplates = DerivativeTemplates()
  for i::Int in eachindex(equations)
    if !isassigned(equations, i)
      local row::EquationShape = shapeAt!(shapes::EquationShapes, equations, i)::EquationShape
      if !isassigned(equations, i)
        hasDerivative!(row.class) || continue
        if source isa DerivedRows
          local expanded::Union{Nothing, EquationShape} =
            expandedShape!(templates, row, continuous, variables, shapes::EquationShapes, derived, seen)
          if expanded !== nothing
            source.shapes[i] = expanded
            continue
          end
        end
        empty!(asked)
        local made::IR.Equation = equationAt!(shapes::EquationShapes, equations, i)
        recording[] = true
        IR.mapEquation!(expand, made)
        recording[] = false
        unique!(asked)
        keepExpansion!(templates, row, shapeOf!(shapes::EquationShapes, made), asked, continuous, variables, shapes::EquationShapes)
        continue
      end
    end
    local eq::IR.Equation = equations[i]
    if shapes !== nothing
      local shape::Union{Nothing, EquationShape} = shapeOf!(shapes, eq)
      (shape !== nothing && !hasDerivative!(shape.class)) && continue
    end
    #= a when-equation without der(): nothing to expand, and rebuilding it costs its size (MSL Rectifier12pulseFFT's
       realFFT at terminal(), 6.4 M nodes) =#
    (eq isa IR.WHEN_EQUATION && !IR.anyExp(_isDerCall, eq)) && continue
    IR.mapEquation!(expand, eq)
  end
  return derived
end

"Whether `e` is a call of der()."
_isDerCall(@nospecialize(e::IR.Expression))::Bool = e isa IR.CALL && e.attributes.builtin && e.name === :der

"""
    DerivativeTemplates()

What `expandDerivatives!` makes of the equations of a shape, by the shape's class and what each of its references is
to the expansion (`derivativeKey`: a continuous variable, time, another): the class of the expanded equation; for each
of its references the position of that name among the unexpanded equation's, negative for the derivative of the
variable there (`derivativeName!`); and the positions of the variables whose derivative it asks for, in order.
`nothing` for an expansion whose result names another reference.
"""
const DerivativeTemplates =
  IdDict{ShapeClass, Dict{Vector{UInt8}, Union{Nothing, Tuple{ShapeClass, Vector{Int}, Vector{Int}}}}}

"What each of `names` is to the expansion of der(): 1 a continuous variable (its derivative a variable), 2 time, 0 another."
derivativeKey(names::Vector{Symbol}, continuous::Set{Symbol})::Vector{UInt8} =
  UInt8[n in continuous ? 0x01 : n === :time ? 0x02 : 0x00 for n in names]

"""
The expanded shape of an unwritten equation of the shape `row` from the templates, the variables it asks the
derivative of added to `derived` (`seen`: those in it); `nothing` where there is no template yet, or none to use.
"""
function expandedShape!(templates::DerivativeTemplates, row::EquationShape, continuous::Set{Symbol}, variables::IR.VariableSet,
                        shapes::EquationShapes, derived::Vector{Symbol}, seen::Set{Symbol})::Union{Nothing, EquationShape}
  local byKey = get(templates, row.class, nothing)
  byKey === nothing && return nothing
  local found::Union{Nothing, Tuple{ShapeClass, Vector{Int}, Vector{Int}}} =
    get(byKey, derivativeKey(row.names, continuous), nothing)
  found === nothing && return nothing
  local (class::ShapeClass, positions::Vector{Int}, asks::Vector{Int}) = found
  for k::Int in asks
    local name::Symbol = row.names[k]
    name in seen || (push!(seen, name); push!(derived, name))
  end
  local names::Vector{Symbol} = Symbol[k > 0 ? row.names[k] : derivativeName!(shapes, row.names[-k], variables) for k in positions]
  return EquationShape(class, names, class.lhs, class.rhs)
end

"The expansion of an equation of the shape `row` gave one of the shape `expanded`, asking for the derivatives of `asked`: kept as the template of its class and key (`DerivativeTemplates`)."
function keepExpansion!(templates::DerivativeTemplates, row::EquationShape, expanded::Union{Nothing, EquationShape},
                        asked::Vector{Symbol}, continuous::Set{Symbol}, variables::IR.VariableSet, shapes::EquationShapes)::Nothing
  local byKey = get!(() -> Dict{Vector{UInt8}, Union{Nothing, Tuple{ShapeClass, Vector{Int}, Vector{Int}}}}(), templates, row.class)
  local key::Vector{UInt8} = derivativeKey(row.names, continuous)
  haskey(byKey, key) && return nothing
  byKey[key] = nothing
  expanded === nothing && return nothing
  #= many names by their table (`IR.ShapeNames`), not a walk per name =#
  local own::IR.ShapeNameList = IR.indexedNames(row.names)
  local asks::Vector{Int} = Int[IR.shapePosition(own, n) for n in asked]
  all(>(0), asks) || return nothing
  local positions::Vector{Int} = Vector{Int}(undef, length(expanded.names))
  for (j::Int, n::Symbol) in enumerate(expanded.names)
    local k::Int = IR.shapePosition(own, n)
    if k == 0
      for a::Int in asks
        derivativeName!(shapes, row.names[a], variables) === n && (k = -a; break)
      end
    end
    k == 0 && return nothing
    positions[j] = k
  end
  byKey[key] = (expanded.class, positions, asks)
  return nothing
end

"Whether the body of an array constructor reads a reference subscripted by one of its iterators (`x[i]`)."
function readsIterated(e::IR.ARRAY_CONSTRUCTOR)::Bool
  local names = Set{Symbol}(it.name for it in e.iterators)
  return IR.anyExp(e.body) do x::IR.Expression
    x isa IR.CREF || return false
    for p::IR.CrefPart in x.cref.parts, sub::IR.Subscript in p.subscripts
      (sub isa IR.INDEX && any((c::IR.ComponentRef) -> c.name in names, IR.crefsOf(sub.exp))) && return true
    end
    return false
  end
end

"""
    Resolver(names)

`resolver(name)`: the variables of `names` a reference to `name` reads: the variable itself, or
for a record or an array (not a variable after scalarization) every variable under it
(`frame_a.R` -> `frame_a.R.T[1,1]`, ..., `frame_a.R.w[3]`).
"""
struct Resolver
  variables::Set{Symbol}
  under::Dict{Symbol, Vector{Symbol}}
end

function Resolver(names::Vector{Symbol})
  local under::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}()
  for n::Symbol in names
    local str::String = String(n)
    #= by byte index (`pairs`): a prefix of a name with a character of several bytes before its separator; a
       SubString's Symbol is made without a String =#
    for (i::Int, c::Char) in pairs(str)
      (c == '.' || c == '[') || continue
      push!(get!(() -> Symbol[], under, Symbol(SubString(str, 1, prevind(str, i)))), n)
    end
  end
  return Resolver(Set{Symbol}(names), under)
end

function (r::Resolver)(name::Symbol)
  name in r.variables && return (name,)
  return get(r.under, name, ())
end

"The variables `r` gives for `name`, onto `out`: `append!(out, r(name))` without the Union it returns."
function appendReads!(out::Vector{Symbol}, r::Resolver, name::Symbol)::Nothing
  if name in r.variables
    push!(out, name)
    return nothing
  end
  local under::Union{Nothing, Vector{Symbol}} = get(r.under, name, nothing)
  under === nothing || append!(out, under)
  return nothing
end

"""
    equationReads(eq, resolve, functions) -> Vector{Vector{Symbol}}

The rows of an equation by position and the continuous variables each reads (`nothing`: the
position is no row, a non-Real equation): one for a scalar equation; for a tuple equation one
per continuous variable its targets name, each reading what the equation reads;
for an if-equation one per equation of a branch, row k reading the k-th equation of each branch
(the branch taken changes at events); for an algorithm one per output, each reading what the
algorithm reads and writes. An assert gives none. Array, record and for-equations, which the
scalarized pipeline has expanded, are not handled.
"""
function equationReads(@nospecialize(eq::IR.Equation), resolve::F, functions::Dict{Symbol, IR.ModelicaFunction})::Vector{Union{Nothing, Vector{Symbol}}} where {F}
  if eq isa IR.SCALAR_EQUATION && eq.lhs isa IR.TUPLE
    #= `(cc, m_dCap) = diodeNoBypassCode(...)`: a row per continuous variable its targets name (a record
       target's fields), each reading what the equation reads (as an algorithm's) =#
    local out = Symbol[]
    continuousReads!(out, eq.lhs, resolve)
    local targets = length(out)
    continuousReads!(out, inlineCalls(eq.rhs, functions), resolve)
    return Union{Nothing, Vector{Symbol}}[copy(out) for _ in 1:targets]
  elseif eq isa IR.SCALAR_EQUATION
    eq.ty isa IR.T_REAL || return Union{Nothing, Vector{Symbol}}[nothing]
    local out = Symbol[]
    continuousReads!(out, inlineCalls(eq.lhs, functions), resolve)
    continuousReads!(out, inlineCalls(eq.rhs, functions), resolve)
    return Union{Nothing, Vector{Symbol}}[out]
  elseif eq isa IR.IF_EQUATION
    local counts = Int[length(b.equations) for b in eq.branches]
    push!(counts, length(eq.elseEquations))
    all(==(counts[1]), counts) || throw(NotHandled("an if-equation whose branches have different numbers of equations"))
    #= row k reads the k-th equation of each branch (the code generators write residual k as
       ifelse(condition, branch 1's k-th, ...)); the lowering keeps the else-branch reversed =#
    local rows = Union{Nothing, Vector{Symbol}}[nothing for _ in 1:counts[1]]
    for k in 1:counts[1], e in positionEquations(eq, k)
      #= a position of non-Real equations (a Boolean `noWphase = ...`) is no row =#
      local reads = equationReads(e, resolve, functions)
      any(r -> r !== nothing, reads) || continue
      rows[k] === nothing && (rows[k] = Symbol[])
      local row::Vector{Symbol} = rows[k]::Vector{Symbol}
      for r::Union{Nothing, Vector{Symbol}} in reads
        r === nothing || append!(row, r)
      end
    end
    return Union{Nothing, Vector{Symbol}}[r === nothing ? nothing : unique!(r) for r in rows]
  elseif eq isa IR.ALGORITHM
    #= its own name: `if` opens no scope, and the closure boxed the `out` the branches above assign =#
    local algorithmReads = Symbol[]
    IR.foreachRootExp(e -> continuousReads!(algorithmReads, e, resolve), eq)
    local outputs = sum(c -> length(resolve(c.name)), eq.outputs; init = 0)
    return Union{Nothing, Vector{Symbol}}[copy(algorithmReads) for _ in 1:outputs]
  elseif eq isa Union{IR.ASSERT_EQUATION, IR.WHEN_EQUATION}
    return Union{Nothing, Vector{Symbol}}[]
  end
  throw(NotHandled("an equation of kind $(nameof(typeof(eq)))"))
end

"A resolver that keeps the names it is asked for, in order (`sharedReads!`; repeated, `unique!` takes them out)."
struct RecordingResolver
  resolve::Resolver
  asked::Vector{Symbol}
end

function appendReads!(out::Vector{Symbol}, r::RecordingResolver, name::Symbol)::Nothing
  push!(r.asked, name)
  return appendReads!(out, r.resolve, name)
end

"""
    referencesByName(asked, names) -> Union{Nothing, Vector{Tuple{Int, String}}}

The names `asked` each as one of `names` and the text after it (a field or subscripts: it starts with `.` or `[`);
`nothing` where one is named after none of them, or after several.
"""
function referencesByName(asked::Vector{Symbol}, names::Vector{Symbol})::Union{Nothing, Vector{Tuple{Int, String}}}
  local out::Vector{Tuple{Int, String}} = Vector{Tuple{Int, String}}(undef, length(asked))
  local texts::Vector{String} = String[String(n) for n in names]
  #= many names by their table (`IR.ShapeNames`), not a walk per name =#
  local table::IR.ShapeNameList = IR.indexedNames(names)
  for (j::Int, q::Symbol) in enumerate(asked)
    local own::Int = IR.shapePosition(table, q)
    if own != 0
      out[j] = (own, "")
      continue
    end
    local text::String = String(q)
    local found::Int = 0
    for (k::Int, t::String) in enumerate(texts)
      #= the byte after a matched prefix starts a character =#
      (startswith(text, t) && ncodeunits(text) > ncodeunits(t) && text[ncodeunits(t) + 1] in ('.', '[')) || continue
      found == 0 || return nothing
      found = k
    end
    found == 0 && return nothing
    out[j] = (found, text[(ncodeunits(texts[found]) + 1):end])
  end
  return out
end

"""
    sharedReads!(shapes, eq, resolve, functions) -> Vector{Union{Nothing, Vector{Symbol}}}

`equationReads` of `eq`, made once per shape (`EquationShapes`): a scalar Real equation that is an earlier one with
its references renamed one to one (`IR.sameShape`) reads what that one reads, renamed (`ShapeClass.reads`: the names
it asks the resolver for, by this equation's references), each resolved for this equation. Inlining and folding tell
a reference from another only by whether they are the same, so the inlined form of this equation is the earlier one's
renamed and asks for the renamed names in the same order; what a name resolves to (a variable, the variables under a
record) is looked up for each equation. The first equation of a shape, and one whose shape's reads are not named
after its references, is read as before. MSL EngineV6: 10492 scalar equations of 210 shapes, 1128 of them with calls
of Modelica functions in 128 shapes; the inlining of those calls was 172 of a structure's 235 MiB.
"""
function sharedReads!(shapes::EquationShapes, @nospecialize(eq::IR.Equation), resolve::Resolver,
                      functions::Dict{Symbol, IR.ModelicaFunction})::Vector{Union{Nothing, Vector{Symbol}}}
  local shape::Union{Nothing, EquationShape} = shapeOf!(shapes, eq)
  shape === nothing && return equationReads(eq, resolve, functions)
  local reads::Union{Nothing, Vector{Symbol}} = shapeReads!(shape, resolve, functions)
  return reads === nothing ? equationReads(eq, resolve, functions) : Union{Nothing, Vector{Symbol}}[reads]
end

"""
    shapeReads!(shape, resolve, functions) -> Union{Nothing, Vector{Symbol}}

What an equation of the shape `shape` reads (`sharedReads!`): the references its class reads (found once, on the
class's first equation: `ShapeClass.reads`), by the equation's own names, each resolved. `nothing` where the class's
reads are not named after its references: the equation is read itself.
"""
function shapeReads!(shape::EquationShape, resolve::Resolver, functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, Vector{Symbol}}
  local class::ShapeClass = shape.class
  if !class.readsKnown
    local recorder::RecordingResolver = RecordingResolver(resolve, Symbol[])
    local unused::Vector{Symbol} = Symbol[]
    continuousReads!(unused, inlineCalls(class.lhs, functions), recorder)
    continuousReads!(unused, inlineCalls(class.rhs, functions), recorder)
    class.reads = referencesByName(unique!(recorder.asked), class.names)
    class.readsKnown = true
  end
  local references::Union{Nothing, Vector{Tuple{Int, String}}} = class.reads
  references === nothing && return nothing
  local reads::Vector{Symbol} = sizehint!(Symbol[], length(references))
  for (k::Int, after::String) in references
    local name::Symbol = isempty(after) ? shape.names[k] : Symbol(shape.names[k], after)
    appendReads!(reads, resolve, name)
  end
  return unique!(reads)
end

"""
    Structure(variables, partition, functions; derived) -> Structure

The continuous-time structure of `partition`: its continuous Real variables (a state linked to
its derivative variable, so is each of `derived`: the variables expanded der() of expressions
read, `expandDerivatives!`) and its scalar rows with the variables each reads (through the
inlined form of the calls: `planarRotation(e, phi, w).T` reads phi, not w).
"""
function Structure(variables::IR.VariableSet, partition::IR.Partition, functions::Vector{IR.ModelicaFunction};
                   derived::Vector{Symbol} = Symbol[], shared::Bool = true,
                   shapes::EquationShapes = EquationShapes())::Structure
  local functionsByName = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions)
  local discretes = discreteTargets(partition)
  local s::Structure = Structure(Symbol[], IR.ComponentRef[], Dict{Symbol, Int}(), Int[], Int[], Row[], Vector{Int}[], Int[], Int[],
                                 Dict{Int, IR.Equation}(), shapes,
                                 Dict{Tuple{ShapeClass, Int}, ShapePartial}())
  for v in variables
    isContinuousVariable(v, discretes) && addVariable!(s, v.cref)
  end
  for v in variables
    local kind::IR.VariableKind = v.kind
    (kind isa IR.STATE && kind.derivative !== nothing) || continue
    local x::Int = get(s.index, v.name, 0)
    local d::Int = get(s.index, kind.derivative::Symbol, 0)
    (x == 0 || d == 0) && continue
    s.derivative[x] = d
    s.antiderivative[d] = x
  end
  for name::Symbol in derived
    local base::Int = get(s.index, name, 0)
    base == 0 || addDerivative!(s, base)
  end
  local resolve::Resolver = Resolver(s.variables)
  #= most equations are one row =#
  local nEquations::Int = length(partition.equations)
  sizehint!(s.rows, nEquations); sizehint!(s.incidence, nEquations)
  sizehint!(s.differentiated, nEquations); sizehint!(s.origin, nEquations)
  #= the reads of an equation made once per shape (`sharedReads!`, with the caller's `shapes`: the equations' shapes
     and their reads kept from an earlier structure); `shared` false: each equation's own, as before (the tests
     compare the two) =#
  for i::Int in eachindex(partition.equations)
    #= an equation not written (`RowSource`): its reads from its shape, the equation written only where the shape's
       reads are not named after its references =#
    if !isassigned(partition.equations, i)
      local row::EquationShape = shapeAt!(shapes, partition.equations, i)::EquationShape
      local rowReads::Union{Nothing, Vector{Symbol}} =
        (shared && !isassigned(partition.equations, i)) ? shapeReads!(row, resolve, functionsByName) : nothing
      if rowReads !== nothing
        push!(s.rows, Row(i, 1))
        push!(s.incidence, Int[s.index[n] for n in rowReads])
        push!(s.differentiated, 0)
        push!(s.origin, 0)
        continue
      end
    end
    local eq::IR.Equation = equationAt!(shapes, partition.equations, i)
    for (k, reads) in enumerate(shared ? sharedReads!(shapes, eq, resolve, functionsByName) : equationReads(eq, resolve, functionsByName))
      reads === nothing && continue
      push!(s.rows, Row(i, k))
      push!(s.incidence, Int[s.index[n] for n in reads])
      push!(s.differentiated, 0)
      push!(s.origin, 0)
    end
  end
  #= a state whose derivative no equation reads (a fold took it out: Spice3's `capbx * der(vbx)`, capbx 0) is no
     state, as SimCode's demoteDeadStates makes it =#
  local read::BitVector = variablesRead(s)
  for v in eachindex(s.variables)
    local d = s.derivative[v]
    (d != 0 && !read[d]) || continue
    s.derivative[v] = 0
    s.antiderivative[d] = 0
  end
  return s
end

"""
    unknownCount(s) -> Int

The unknowns of the continuous system: its highest derivatives that a row reads.
"""
function unknownCount(s::Structure)::Int
  #= a derivative a fold took out of every equation (`0 * der(x)`: MSL Spice3's capbx 0, a rotor's nJ[2] 0) is no
     unknown: its state was demoted (the constructor) and no row reads it =#
  local read::BitVector = variablesRead(s)
  return count(v -> isHighest(s, v) && read[v], eachindex(s.variables))
end

"Per variable of `s` whether a row reads it."
function variablesRead(s::Structure)::BitVector
  local read::BitVector = falses(length(s.variables))
  for row::Vector{Int} in s.incidence, v::Int in row
    read[v] = true
  end
  return read
end

"""
    inlineCalls(e, functions) -> Expression

`e` with each call of a function whose algorithm runs into one expression replaced by that
expression (its inputs substituted, `inlineBody`), and a field or element of a record or array literal
picked (`f(x)[1]` of an inlined record constructor); scalar arithmetic folded (`0 * w` is `0`:
what a literal argument, a known parameter's value, makes of a body): the dependencies as they
are, for the structure. Calls that do not inline stay, so does a recursive call within its own
inlined body (`active`: the functions being inlined), a call with a record argument at an iterator's
subscript (`iteratorIndexedRecord`), and a call of a function with a derivative
annotation whose inlined form reads a call that neither inlines nor has an annotation (`opaqueCall`):
differentiation takes its derivative from the annotation (`functionDerivative`). Inlined, MSL IF97's
`rho_props_pT(p, T, aux)` (`Inline = false, LateInline = true`, derivative `rho_pT_der` with
`noDerivative = aux`) became `waterBaseProp_pT(p, T, region).rho`, and the derivative of the property
record, which MSL does not give, was needed. Other annotated functions inline (MultiBody's `resolve1`,
`noDerivative = R`, reads the frame's variables): kept, the Jacobian entries of EngineV6 were calls of the
derivative functions nested in each other's arguments, and its choice of states ran past 8 minutes (10 s
inlined).
`differentiated`: no derivative is taken of the result any more (after index reduction,
`Passes.inlineAfterIndexReduction!`), so such a call inlines as any other. Kept there, MSL IF97's `rho_ph(p, h)` and
`T_ph(p, h)` at one point each computed `waterBaseProp_ph(p, h)` again, the inversion of the properties, beside the
one the derivative functions' inlined bodies share (`sharedPartial`): MSL BatchPlant_StandardWater's loops of a
valve and a pipe, 16 of them in the five loops' residuals, 7 inlined.
"""
function inlineCalls(e::IR.Expression, functions::Dict{Symbol, IR.ModelicaFunction};
                     active::Vector{Symbol} = Symbol[], noEvents::Bool = false,
                     differentiated::Bool = false)::IR.Expression
  return IR.mapExp(e) do @nospecialize(x::IR.Expression)
    if x isa IR.CALL && !x.attributes.builtin
      local f = get(functions, x.name, nothing)
      (f === nothing || x.name in active || any(iteratorIndexedRecord, x.arguments)) && return x
      local body = inlineBody(f, x)
      body === nothing && return x
      push!(active, x.name)
      local inlined = inlineCalls(body, functions; active, noEvents, differentiated)
      pop!(active)
      (!differentiated && any(d -> d.order == 1, f.derivatives) && IR.anyExp(y -> opaqueCall(y, functions), inlined)) &&
        return x
      return noEvents ? withoutEvents(inlined, x.ty, f) : inlined
    elseif x isa IR.SUBSCRIPTED
      return subscriptedReference(foldTree(selectElement(x.exp, x.subscripts, x.ty)))
    elseif x isa IR.RECORD_ELEMENT
      local record = asRecord(x.exp)
      return record === nothing ? x : foldTree(record.elements[x.index])
    end
    return foldScalar(x)
  end
end

"""
    withoutEvents(e, ty, f) -> Expression

The inlined body `e` of a call of `f` of the scalar type `ty` as `noEvent(e)` where `f`'s own body holds a relation or
an event-generating call (`integer(x)`, `floor(x)`, ...): those of a function's body generate no events (MLS 3.7.5,
12.2), and inlined as they are they became the equation's, with events (MSL Fluid's `regSquare2(m_flow, m_flow_small,
k1, k2)`, `if x >= x_small then k1 * x^2 else ...` in the equation of a tank's port pressure: its branch held during
the solve of the loop it is in, the loop's residual kinked at zero flow; AST_BatchPlant TwoTanks failed where the
levels meet). A body without them as it is: the caller's arguments keep their events (`f(integer(time))`). A record or
array value stays as it is (its fields and elements are picked from the literal).
"""
function withoutEvents(e::IR.Expression, ty::IR.ModelicaType, f::IR.ModelicaFunction)::IR.Expression
  ty isa IR.NumberType || return e
  (IR.isBuiltinCall(e, :noEvent) || !IR.anyExp(_generatesEvents, e) || !_bodyGeneratesEvents(f)) && return e
  return builtinCall(:noEvent, IR.Expression[e], ty)
end

"Whether `x` generates events outside a function: a relation, a call of an event function (`EVENT_FUNCTIONS`)."
_generatesEvents(@nospecialize(x::IR.Expression))::Bool =
  x isa IR.RELATION || (x isa IR.CALL && x.attributes.builtin && x.name in EVENT_FUNCTIONS)

"Whether `f`'s statements or its variables' bindings hold an expression that generates events (`_generatesEvents`)."
function _bodyGeneratesEvents(f::IR.ModelicaFunction)::Bool
  any(s::IR.Statement -> IR.anyExp(_generatesEvents, s), f.body) && return true
  for v in Iterators.flatten((f.inputs, f.outputs, f.locals))
    v.binding === nothing || IR.anyExp(_generatesEvents, v.binding) && return true
  end
  return false
end

"""
    subscriptedReference(e) -> Expression

A reference subscripted further (`(G[\$c].frame.R.T)[2, \$i1]`, an inlined body's field of a rolled component's
record) as the reference with the subscripts on its parts that have dimensions left (`G[\$c].frame.R.T[2, \$i1]`),
which differentiation and the element view read as an element; a derivative's on its last part
(`IR.withLastSubscripts`, as many as its type has dimensions left); another expression as it is.
"""
function subscriptedReference(e::IR.Expression)::IR.Expression
  (e isa IR.SUBSCRIPTED && e.exp isa IR.CREF && all(s::IR.Subscript -> s isa IR.INDEX, e.subscripts)) || return e
  local cref::IR.ComponentRef = (e.exp::IR.CREF).cref
  if IR.isDerivativeCref(cref)
    length(e.subscripts) <= length(IR.dimensions((e.exp::IR.CREF).ty)) || return e
    any(s::IR.Subscript -> !(s isa IR.INDEX), cref.parts[end].subscripts) && return e
    return IR.CREF(IR.appendSubscripts(cref, e.subscripts), e.ty)
  end
  local parts::Vector{IR.CrefPart} = copy((e.exp::IR.CREF).cref.parts)
  local next::Int = 1
  for (k, p) in enumerate(parts)
    local free::Int = length(IR.dimensions(p.ty)) - length(p.subscripts)
    (free > 0 && next <= length(e.subscripts)) || continue
    any(s::IR.Subscript -> !(s isa IR.INDEX), p.subscripts) && return e
    local taken::Int = min(free, length(e.subscripts) - next + 1)
    parts[k] = IR.CrefPart(p.name, IR.Subscript[p.subscripts; e.subscripts[next:next + taken - 1]], p.ty)
    next += taken
  end
  next > length(e.subscripts) || return e
  return IR.CREF(IR.ComponentRef(parts), e.ty)
end

"""
Whether `e` is a record element of an array at a subscript that is no literal (`data[i]` in a constructor
over `i`): inlined, a function's body reads its fields, `data[i].Tlimit`, which the simulation code cannot
name (MSL Media's mixtures, `{h_T(data[i], T) for i in 1:nX}`: SimpleNaturalGas ran with undefined
parameters once its medium's T was a state). The call stays. Not a record of rolled components (`G[\$c].frame_a.R`,
`rollComponents!`), whose fields are arrays the code names.
"""
iteratorIndexedRecord(e::IR.Expression)::Bool =
  e isa IR.CREF && e.ty isa IR.T_RECORD &&
  any(p -> !(p.ty isa IR.T_COMPONENTS) && any(sub -> sub isa IR.INDEX && !(sub.exp isa IR.INTEGER), p.subscripts), e.cref.parts)

"""
    opaqueCall(e, functions) -> Bool

Whether `e` is a call of a user function that differentiation cannot take a derivative of: without a derivative
annotation, its body left a call by `inlineCalls` (an external function, a loop, IF97's `waterBaseProp_pT`).
"""
function opaqueCall(e::IR.Expression, functions::Dict{Symbol, IR.ModelicaFunction})::Bool
  (e isa IR.CALL && !e.attributes.builtin) || return false
  local f = get(functions, e.name, nothing)
  return f === nothing || !any(d -> d.order == 1, f.derivatives)
end

"""
    inlineEquation(eq, functions) -> Equation

A scalar, array or if-equation with its calls inlined (`inlineCalls`): the form the structure reads
and index reduction differentiates, so both see the same dependencies. Other kinds as they are. `noEvents`: the
relations of an inlined body under noEvent (`withoutEvents`: the equations the array code computes).
`differentiated`: as `inlineCalls`'.
"""
function inlineEquation(eq::IR.SCALAR_EQUATION, functions::Dict{Symbol, IR.ModelicaFunction};
                        noEvents::Bool = false, differentiated::Bool = false)::IR.Equation
  local lhs::IR.Expression = inlineCalls(eq.lhs, functions; noEvents, differentiated)
  return IR.SCALAR_EQUATION(lhs, inlineCalls(eq.rhs, functions; noEvents, differentiated), eq.ty, eq.source, eq.attributes)
end

function inlineEquation(eq::IR.ARRAY_EQUATION, functions::Dict{Symbol, IR.ModelicaFunction};
                        noEvents::Bool = false, differentiated::Bool = false)::IR.Equation
  local lhs::IR.Expression = inlineCalls(eq.lhs, functions; noEvents, differentiated)
  return IR.ARRAY_EQUATION(lhs, inlineCalls(eq.rhs, functions; noEvents, differentiated), eq.ty, eq.source, eq.attributes)
end

function inlineEquation(eq::IR.IF_EQUATION, functions::Dict{Symbol, IR.ModelicaFunction};
                        noEvents::Bool = false, differentiated::Bool = false)::IR.Equation
  local inlined = (e::IR.Equation) -> inlineEquation(e, functions; noEvents, differentiated)
  local branches = IR.EquationBranch[IR.EquationBranch(b.condition, IR.Equation[inlined(e) for e in b.equations])
                                      for b in eq.branches]
  return IR.IF_EQUATION(branches, IR.Equation[inlined(e) for e in eq.elseEquations], eq.source, eq.attributes)
end

inlineEquation(eq::IR.Equation, ::Dict{Symbol, IR.ModelicaFunction}; noEvents::Bool = false,
               differentiated::Bool = false)::IR.Equation = eq

"""
    positionEquations(eq, k) -> Vector{Equation}

The equations of an if-equation at position `k`: the k-th of each branch and the else-branch's
k-th from the end (the lowering reverses the else-branch, OMBackendOMFrontendExt's LowerFlatModel).
"""
function positionEquations(eq::IR.IF_EQUATION, k::Int)::Vector{IR.Equation}
  local n::Int = length(eq.branches)
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, n + 1)
  for j::Int in 1:n
    out[j] = eq.branches[j].equations[k]
  end
  out[n + 1] = eq.elseEquations[length(eq.elseEquations) + 1 - k]
  return out
end
