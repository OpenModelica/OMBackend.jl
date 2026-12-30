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
#= Arrays kept (the frontend's no-scalarize mode): the element view of a model's arrays, on which index reduction
   plans as on a scalarized model (the scalar graph of Pseudo Array Causalization: Abdelhak, Casella, Bachmann,
   Modelica Conference 2023), and the same scalarization of the reduced model for the code generators, which take
   scalars. =#

"""
    RenamedRows(class, names, values, arrays, indices, dims)

The element equations of a body that is not regular (`LazyBody`) at the iterations that differ only in its naming
iterators (the iterators it reads as the subscript of a reference alone: the component index of rolled components,
an element's index): one another with their references renamed. Of the first of them, written: its shape `class`
and references `names`, the naming iterators' `values` there, and per reference the array it is an element of (none:
the same reference at every iteration), its indices there and, per naming iterator, the dimensions that iterator
indexes. Another iteration's references are the elements at the indices with those dimensions at its values
(`renamedNames`): found from one more written iteration per naming iterator (`RowLearning`). A reference that is no
element (a record passed whole, `c[i].frame_a.R`): its reference there (`crefs`) and, per naming iterator, the parts
of it that iterator names (`parts`: the part and the subscript's place, 0 for a member of rolled components).
"""
struct RenamedRows
  class::ShapeClass
  names::Vector{Symbol}
  values::Vector{Int}
  arrays::Vector{Symbol}
  indices::Vector{Vector{Int}}
  dims::Vector{Vector{Vector{Int}}}
  crefs::Vector{Union{Nothing, IR.ComponentRef}}
  parts::Vector{Vector{Vector{Tuple{Int, Int}}}}
end

"""
    RowLearning

`RenamedRows` being found for the iterations of a body that share the other iterators' values: the first of them
written (`shape`, the naming iterators' `values`, each reference's array and indices) and, per naming iterator, the
dimensions it indexes once an iteration that differs in it alone was written (`sampled`).
"""
struct RowLearning
  shape::EquationShape
  values::Vector{Int}
  arrays::Vector{Symbol}
  indices::Vector{Vector{Int}}
  dims::Vector{Vector{Vector{Int}}}
  crefs::Vector{Union{Nothing, IR.ComponentRef}}
  parts::Vector{Vector{Vector{Tuple{Int, Int}}}}
  sampled::BitVector
end

"""
    LazyBody(body, fixed, arrays, sizes, subscripts)

The scalar equation `body` of a for-equation whose element equations need not be written out (`lazyBody`): every
reference of it is either the same at every iteration (`fixed`: its names) or into an array by index subscripts (per
such reference its array, the array's sizes and its subscripts' expressions). The element equation of an iteration
is the body with those references mapped (the index mapping of pseudo-array causalization: Abdelhak, Symbolic
Methods for Systems of Array-Based DAEs, 5.1.2), so its shape and its references' names follow from the iteration's
values without the equation. `classes`: by the pattern of equal names among its references at an iteration, the
shape of the element equations of that pattern and each reference's position among the shape's names (`rowShape!`;
`nothing`: written out); `iterators`: the iterators around the body, outermost first, once asked (`lazyRow`).
A body that is not `regular` (a whole record or array passed to a function, a side that is not plain) has `naming`
iterators instead (`namingIterators`; `others`: the rest, both sorted): its iterations that differ only in those are
one another renamed (`RenamedRows`, by the others' values in `renamed`; `learning`: being found, `nothing`: written).
`specializes`: whether its renamings are still tried from the body (`specializedRenaming`; false once one is not).
`head`: the type, source and attributes of its element equations (`rowHead`), made once.
"""
mutable struct LazyBody
  const body::IR.SCALAR_EQUATION
  const head::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes}
  const fixed::Vector{Symbol}
  const arrays::Vector{Symbol}
  const sizes::Vector{Vector{Int}}
  const subscripts::Vector{Vector{IR.Expression}}
  const classes::Dict{Vector{Int}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}
  iterators::Union{Nothing, Vector{Symbol}}
  const regular::Bool
  const naming::Vector{Symbol}
  const others::Vector{Symbol}
  const renamed::Dict{Vector{Int}, Union{Nothing, RenamedRows}}
  const learning::Dict{Vector{Int}, RowLearning}
  specializes::Bool
end

"""
    IterationValues(names, values)

The iterators around a for-equation's body and their values at one iteration (outermost first): `iteratorValue`.
"""
struct IterationValues
  names::Vector{Symbol}
  values::Vector{Int}
end

"The values of iterators at an iteration: by name (the unrolling's), or in order (`IterationValues`)."
const IteratorValues = Union{Dict{Symbol, Int}, IterationValues}

"The value of the iterator `name`; `nothing` for a name that is none."
iteratorValue(values::Dict{Symbol, Int}, name::Symbol)::Union{Nothing, Int} = get(values, name, nothing)
function iteratorValue(values::IterationValues, name::Symbol)::Union{Nothing, Int}
  for k::Int in eachindex(values.names)
    values.names[k] === name && return values.values[k]
  end
  return nothing
end

"""
    ArrayElements(ty, base, sizes, names, crefs, indices)

The elements of an array variable as an element view names them, kept between the views of one reduction
(`ElementCache`): of the array of type `ty` (a derivative array's made of the elements `base` of the array it is the
derivative of), its `sizes`, and per element (row-major) its name, reference and indices. Making them is a reference
and a name per element (MSL EngineV6: 35 MiB a view, 18986 elements).
"""
struct ArrayElements
  ty::IR.ModelicaType
  base::Union{Nothing, Vector{Symbol}}
  sizes::Vector{Int}
  names::Vector{Symbol}
  crefs::Vector{IR.ComponentRef}
  indices::Vector{Vector{Int}}
end

"""
    ElementVariables

The element variables an element view made of a variable (`scalarVariables`; of a scalar, the one view variable), kept
between the views of one reduction (`ElementCache`) with what they were made of: the variable's type, kind, binding,
attributes, direction, protection and connector kind; its elements then (`own`); and, of every name its binding,
attributes and kind read, the elements of the array of that name then and its structural value then (`arrays`,
`structural`). Another view takes `made` where all of that is the same (`sameAsMade`): scalarizing the
attributes of each element was 56 MiB a view of EngineV6.
"""
struct ElementVariables
  ty::IR.ModelicaType
  kind::IR.VariableKind
  binding::Union{Nothing, IR.Expression}
  attributes::IR.VariableAttributes
  direction::IR.Direction
  isProtected::Bool
  connector::IR.ConnectorKind
  own::Union{Nothing, Vector{Symbol}}
  arrays::Vector{Tuple{Symbol, Union{Nothing, Vector{Symbol}}}}
  structural::Vector{Tuple{Symbol, Union{Nothing, Int}}}
  made::Vector{IR.Variable}
end

"""
    ElementCache()

What the element views of one index reduction, or of one solve of the derivatives, share: the elements of each array
variable (`ArrayElements`) and the element variables made of each variable (`ElementVariables`), by the variable (its
identity). The views of a reduction differ in the arrays a step changed (an alias substituted, an array split); the
others' names, references and element variables are taken as made before. `lazy`: the bodies whose element equations
are not written (`LazyBody`, `Elements.lazy`), by body: a view made of another's element equations finds what that one
found of a body (the equations a step changes are new ones). `arrayNames`: the views' `Elements.arrayNames`, one table
(a name is of its reference's parts alone): the passes between the views (a split round's `splitEquations`,
`splitClosure!`, `splitInner!`) ask it of the same references (MSL EngineV6: 22874 a walk, 355 B a name made).
"""
struct ElementCache
  arrays::IdDict{IR.Variable, ArrayElements}
  variables::IdDict{IR.Variable, ElementVariables}
  lazy::IdDict{IR.Equation, Union{Nothing, LazyBody}}
  arrayNames::IdDict{Vector{IR.CrefPart}, Symbol}
end

ElementCache() = ElementCache(IdDict{IR.Variable, ArrayElements}(), IdDict{IR.Variable, ElementVariables}(),
                              IdDict{IR.Equation, Union{Nothing, LazyBody}}(), IdDict{Vector{IR.CrefPart}, Symbol}())

"""
The elements and element variables (`ElementCache`) the index reduction in array form of a model left
(`reduceIndexArrays!`), by its reduced partition: the derivatives' solve takes them for its first element view
(`solvedInArrays`, `takeReducedElements!`: MSL EngineV6 65 MiB instead of 115). Taken once; the entry of a partition
no longer reachable is dropped (a weak key). Not its element equations: the solve's view has a shape table of its
own (`rows`), its regular bodies' rows not written.
"""
const REDUCED_ELEMENTS = WeakKeyDict{IR.Partition, ElementCache}()

"""
    Elements

The element variables of the array variables of a model (`elements(variables)`): `elements[a]` the elements of
the array `a` in row-major order (the last subscript fastest, as the frontend scalarizes: `x[1,1]`, `x[1,2]`,
...), `sizes[a]` its dimensions, `array[e]` the array of the element `e` and its position there (row-major, from
1), `arrays[a]` the array's own table (`ArrayElements`): per element its subscripts (`elementIndexOf`) and its
reference as the scalarized model names it (`elementCrefOf`: `c[2].p.T` of the array `c.p.T`, whose dimension is
the record array's; `\$DER.c[2].T` of the backend's `\$DER.c.T`). An element holds no table of its own. `passesFollow`: the view is of a model as lowered, for
the scalar passes (`scalarizeArrays(model; passesFollow = true)`), and keeps what they take as the frontend's
scalarization does: a reference by a subscript known at run time only (`chooseRuntimeIndices!`), a record equation
of a call (`fieldEquations`). The view the array form's index reduction plans on does not. `structural[p]` the value
of the structural Integer parameter `p` (`structuralValues`): a range over it (`1:N`) has its translated value.
`arrayNames`: the array a reference of several parts is into, by its parts (their identity; `arrayNameOf`): the
references of a for-equation's body are the same at every iteration, and the name is made once. `plain`: whether the
sides of a scalar equation are plain (`isPlain`), by the equation (its identity), found once for all its iterations.
`rows`: the shape table of a view that leaves the element equations of a for-equation's regular body unwritten
(`LazyBody`, kept per body in `lazy`; `nothing` for a body that is not regular); the view stands there for its
equations (`Evaluation.RowSource`). `nothing`: every equation written. `shared`: the elements and element variables
the views of one reduction share (`ElementCache`). An object of its own (mutable, its fields constant): passed to a
call chosen at run time (an equation's kind, a closure) an immutable one of 11 fields was copied to the heap at each
(a heated rod: 1.2 KB a cell). `known`: the arrays that are parameters or constants with a value before the
simulation (not `fixed = false`): an equation may read one by a subscript known at run time only (`danglingReference`).
"""
mutable struct Elements
  const elements::Dict{Symbol, Vector{Symbol}}
  const sizes::Dict{Symbol, Vector{Int}}
  const array::Dict{Symbol, Tuple{Symbol, Int}}
  const arrays::Dict{Symbol, ArrayElements}
  const structural::Dict{Symbol, Int}
  const passesFollow::Bool
  const arrayNames::IdDict{Vector{IR.CrefPart}, Symbol}
  const plain::IdDict{IR.Equation, Tuple{Bool, Bool}}
  const rows::Union{Nothing, EquationShapes}
  const lazy::IdDict{IR.Equation, Union{Nothing, LazyBody}}
  const shared::Union{Nothing, ElementCache}
  const known::Set{Symbol}
end

"The reference of the element `name` of `E` as the scalarized model names it (its array's `ArrayElements`)."
function elementCrefOf(E::Elements, name::Symbol)::IR.ComponentRef
  local (array::Symbol, k::Int) = E.array[name]
  return E.arrays[array].crefs[k]
end

"The subscripts of the element `name` of `E` in its array (its array's `ArrayElements`)."
function elementIndexOf(E::Elements, name::Symbol)::Vector{Int}
  local (array::Symbol, k::Int) = E.array[name]
  return E.arrays[array].indices[k]
end

"""
    EquationOrigin(equation, path, iteration, element)

Where an equation of a scalarized partition comes from: the `equation`-th equation of the partition with arrays,
inside it the positions `path` in the bodies of nested for-equations (outermost first; empty outside one), at the
iterator values `iteration`; `element` the element of an array equation (empty for a scalar one). The equations
of an if-equation's branch taken whatever the time have the if-equation's origin.
"""
struct EquationOrigin
  equation::Int
  path::Vector{Int}
  iteration::Vector{Int}
  element::Vector{Int}
end

"The origin of a scalar equation outside a for-equation, the `i`-th of its partition."
EquationOrigin(i::Int) = EquationOrigin(i, Int[], Int[], Int[])

"The `element` of the origin of a row of a for-equation's scalar body: none, one vector for all (no origin's vectors are changed)."
const NO_ELEMENT = Int[]

"""
    Scalarized(model, origins, elements)

A model with arrays as its scalarized form (`scalarizeArrays`): the model of the element variables and the
partition's equations one per element (for-equations unrolled, array equations per element), `origins[j]` the
origin of the `j`-th equation of its continuous partition, `elements` the arrays' elements. `sources`: the equations
of the partition with arrays the view was made of (`origins[j].equation` indexes them). With `elements.rows` an
element equation of a regular body is not written: its place in the scalar partition's equations is not assigned
(`isLazyRow`), and the view stands for it in that shape table (`Evaluation.RowSource`): read by `equationAt!`
(written then), `shapeAt!` (its shape and references without it, kept in `rowShapes`), or all written by
`materialize!`. `starts`: the place of the first element equation of each of `sources`; `cache`: the element equations
the view was made with (`ScalarCache`), where a row written later is kept too, for the views that share them.
"""
struct Scalarized <: RowSource
  model::IR.Model
  origins::Vector{EquationOrigin}
  elements::Elements
  sources::Vector{IR.Equation}
  rowShapes::Vector{EquationShape}
  starts::Vector{Int}
  cache::Union{Nothing, IdDict{IR.Equation, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}}}
end

"The element view of `scalar`, standing for its unwritten equations in the shape table of `E` (`Elements.rows`)."
function scalarized(scalar::IR.Model, origins::Vector{EquationOrigin}, E::Elements, sources::Vector{IR.Equation},
                    starts::Vector{Int}, cache::Union{Nothing, IdDict{IR.Equation, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}}})::Scalarized
  local view::Scalarized = Scalarized(scalar, origins, E, sources,
                                      Vector{EquationShape}(undef, E.rows === nothing ? 0 : length(origins)), starts, cache)
  E.rows === nothing || rowsOf!(E.rows, scalar.continuous[1].equations, view)
  return view
end

"No iterator values: an expression outside a for-equation."
const NO_ITERATORS = Dict{Symbol, Int}()

"No names bound by for-statements (`scalarExpression`'s `bound`); never changed."
const NO_BOUND_NAMES = Set{Symbol}()

"Whether `x` is a reference to the iterator of an enclosing for-statement, one of `bound` (one part, no subscripts)."
isBoundIterator(x::IR.CREF, bound::Set{Symbol})::Bool =
  !isempty(bound) && length(x.cref.parts) == 1 && isempty(x.cref.parts[1].subscripts) && x.cref.parts[1].name in bound

"The dimensions of an array type; NotHandled for a dimension of a size not known (`what` names it)."
function knownSizes(@nospecialize(ty::IR.ModelicaType), what::String)::Vector{Int}
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(ty))
  sizes === nothing && throw(NotHandled("$(what) of a dimension whose size is not known"))
  return sizes
end

"`index` with `k` after it, a new vector (`vcat` of a vector and a number: 40 times slower)."
function appendedIndex(index::Vector{Int}, k::Int)::Vector{Int}
  local n::Int = length(index)
  local out::Vector{Int} = Vector{Int}(undef, n + 1)
  copyto!(out, index)
  out[n + 1] = k
  return out
end

"The position of the subscripts `index` in an array of `sizes`, row-major."
function rowMajorIndex(index::Vector{Int}, sizes::Vector{Int})::Int
  local k = 0
  for (i, n) in zip(index, sizes)
    k = k * n + (i - 1)
  end
  return k + 1
end

"""
    derivedFrom(v, variables) -> Union{Nothing, Tuple{Vector{IR.CrefPart}, Symbol}}

Of a derivative array (`\$DER.c.T`, `\$STATEDER.x`: `IR.isDerivativeCref`), its operator part and the array it is the
derivative of (`\$DER`, `c.T`: `IR.operand`); of one whose operand is no variable (a derivative the array code's form
dropped, `Passes.dropUnreadDerivatives!`), the operator parts, outermost first, down to the first operand that is
(`\$DER`, `\$DER`, `x` of `\$DER.\$DER.x`); `nothing` for another variable.
"""
function derivedFrom(v::IR.Variable, variables::IR.VariableSet)::Union{Nothing, Tuple{Vector{IR.CrefPart}, Symbol}}
  local operators::Vector{IR.CrefPart} = IR.CrefPart[]
  local cref::IR.ComponentRef = v.cref
  while IR.isDerivativeCref(cref)
    push!(operators, cref.parts[1])
    cref = IR.operand(cref)::IR.ComponentRef
    local of::Union{Nothing, IR.Variable} = get(variables, cref.name, nothing)
    of === nothing && continue
    return of.ty isa IR.T_ARRAY ? (operators, of.name) : nothing
  end
  return nothing
end

"""
    modelElementCref(v, index) -> ComponentRef

The reference of the element `index` of the array variable `v` as the scalarized model names it: the subscripts
on the parts whose types are arrays (`c[2].p.T` of `c.p.T`, a field of the record array `c`), each the index of its
dimension (`IR.dimensionIndex`: the literal of an enumeration's, `t[Logic.'0']`).
"""
function modelElementCref(v::IR.Variable, index::Vector{Int})::IR.ComponentRef
  local dims::Vector{IR.Dimension} = IR.dimensions(v.ty)
  return distributedCref(v, IR.Subscript[indexSubscript(dims[d], k) for (d, k) in enumerate(index)])
end

"The subscript `[k]` of a dimension `d` (`IR.dimensionIndex`); of an integer up to 1024 one made once (`INTEGER_INDICES`)."
indexSubscript(d::IR.Dimension, k::Int)::IR.Subscript =
  (d isa Union{IR.DIM_ENUM, IR.DIM_BOOLEAN} || !(1 <= k <= length(INTEGER_INDICES))) ? IR.INDEX(IR.dimensionIndex(d, k)) :
  INTEGER_INDICES[k]

"The subscripts `[1]` to `[1024]`, made once: the element references share them (values; MSL EngineV6: 19318 references a first view)."
const INTEGER_INDICES = IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in 1:1024]

"The subscript `[k]` of an integer; up to 1024 the one made once (`INTEGER_INDICES`)."
integerSubscript(k::Int)::IR.Subscript = 1 <= k <= length(INTEGER_INDICES) ? INTEGER_INDICES[k] : IR.INDEX(IR.INTEGER(k))

"The subscripts of the integers `index` (`integerSubscript`)."
integerSubscripts(index::AbstractVector{Int})::Vector{IR.Subscript} = IR.Subscript[integerSubscript(k) for k in index]

"The elements `crefs` (row-major) of the array `v` of `sizes` into `E`; kept for the views to come (`Elements.shared`), a derivative array's with the elements `base` it is made of."
function addElements!(E::Elements, v::IR.Variable, sizes::Vector{Int}, crefs::Vector{IR.ComponentRef},
                      base::Union{Nothing, Vector{Symbol}} = nothing)::Nothing
  local made::ArrayElements = ArrayElements(v.ty, base, sizes, Symbol[c.name for c in crefs], crefs, rowMajor(sizes))
  addElements!(E, v, made)
  E.shared === nothing || (E.shared.arrays[v] = made)
  return nothing
end

"The elements `made` of the array `v` into `E`."
function addElements!(E::Elements, v::IR.Variable, made::ArrayElements)::Nothing
  for (k::Int, name::Symbol) in enumerate(made.names)
    haskey(E.array, name) && throw(NotHandled("the element $(name) of two arrays"))
    E.array[name] = (v.name, k)
  end
  E.elements[v.name] = made.names
  E.sizes[v.name] = made.sizes
  E.arrays[v.name] = made
  return nothing
end

"The elements kept of the array `v` (`ElementCache`), made of it as it is now (its type; a derivative array's of the elements `base`); `nothing` where there are none."
function keptElements(E::Elements, v::IR.Variable, base::Union{Nothing, Vector{Symbol}})::Union{Nothing, ArrayElements}
  E.shared === nothing && return nothing
  local kept::Union{Nothing, ArrayElements} = get(E.shared.arrays, v, nothing)
  (kept !== nothing && kept.ty === v.ty && kept.base === base) || return nothing
  return kept
end

"""
    elements(variables) -> Elements

The element variables of the array variables of `variables`, by their scalarized names (`Elements`): a model
array's by its reference (`modelElementCref`), a derivative array's (`\$DER.x`) by its operator part before the
elements of the array it is the derivative of (`\$DER.x[2]`, `\$DER.c[2].T`), after that array's. Not an array whose elements are variables
already (a record field array of a parameter, `expandRecordFieldArrays`). `passesFollow` as `Elements` has it.
"""
function elements(variables::IR.VariableSet; passesFollow::Bool = false,
                  rows::Union{Nothing, EquationShapes} = nothing,
                  shared::Union{Nothing, ElementCache} = nothing)::Elements
  local E = Elements(Dict{Symbol, Vector{Symbol}}(), Dict{Symbol, Vector{Int}}(), Dict{Symbol, Tuple{Symbol, Int}}(),
                     Dict{Symbol, ArrayElements}(), structuralValues(variables), passesFollow,
                     shared === nothing ? IdDict{Vector{IR.CrefPart}, Symbol}() : shared.arrayNames,
                     IdDict{IR.Equation, Tuple{Bool, Bool}}(), rows,
                     (passesFollow || shared === nothing) ? IdDict{IR.Equation, Union{Nothing, LazyBody}}() : shared.lazy,
                     passesFollow ? nothing : shared,
                     Set{Symbol}(v.name for v in variables
                                 if v.ty isa IR.T_ARRAY && v.kind isa Union{IR.PARAMETER, IR.CONSTANT} &&
                                    !(v.attributes.fixed isa IR.BOOLEAN && !v.attributes.fixed.value)))
  local derived::Vector{Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}} = Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}[]
  #= room for the elements (the table grown an element at a time: 11 of 41 MiB of a heated rod's view) =#
  sizehint!(E.array, sum(elementCountHint, variables; init = 0))
  #= the arrays of rolled components first (their elements may be another array's, kept beside them: rollComponents!) =#
  local rolledFirst::Vector{IR.Variable} = Vector{IR.Variable}(undef, length(variables))
  local placed::Int = 0
  for rolled::Bool in (true, false), v::IR.Variable in variables
    IR.isRolled(v.cref.parts[1].ty) == rolled || continue
    placed += 1
    rolledFirst[placed] = v
  end
  for v in rolledFirst
    v.ty isa IR.T_ARRAY || continue
    local from = derivedFrom(v, variables)
    if from === nothing
      local sizes = knownSizes(v.ty, "the array $(v.name)")
      local kept::Union{Nothing, ArrayElements} = keptElements(E, v, nothing)
      local crefs = kept === nothing ? IR.ComponentRef[modelElementCref(v, index) for index in rowMajor(sizes)] : kept.crefs
      #= a record field array of a parameter or a constant: its elements are variables already, the array kept beside
         them for a call's whole argument (expandRecordFieldArrays), as in the scalarized model; or elements of a rolled
         array (an instance's array kept beside it) =#
      local existing = count(c -> haskey(variables, c.name) || haskey(E.array, c.name), crefs)
      existing == length(crefs) && continue
      existing == 0 || throw(NotHandled("the array $(v.name), $(existing) of its $(length(crefs)) elements variables of their own"))
      kept === nothing ? addElements!(E, v, sizes, crefs) : addElements!(E, v, kept)
    else
      push!(derived, (v, from[1], from[2]))
    end
  end
  addDerivedArrays!(E, derived)
  addStructuralElements!(E, variables)
  return E
end

"""
    addStructuralElements!(E, variables)

The values of the elements of the structural Integer array parameters of `variables` whose binding is an array of
Integers (also through the structural parameters, `withStructural`), into `E.structural` by the elements' names: a
loop's range read by an element (Buildings ThermalZones.Detailed: `for k in 1:roo.conExtWin[i2].opa.lay[i1].nSta`,
`lay.nSta = {2, 2, 2}`) is then constant at the iterators' values (`iterationRange`). A binding shaped as the
trailing dimensions of the array is the same for each element of the leading ones, the enclosing component arrays
(`w.lay.nSta :: Integer[2, 3] = {2, 2, 2}`): its values repeat (the elements' names are in row-major order).
"""
function addStructuralElements!(E::Elements, variables::IR.VariableSet)::Nothing
  for v in variables
    (v.kind isa IR.PARAMETER && v.kind.structural && v.ty isa IR.T_ARRAY && IR.elementType(v.ty) isa IR.T_INTEGER &&
     v.binding !== nothing) || continue
    local names::Union{Nothing, Vector{Symbol}} = get(E.elements, v.name, nothing)
    names === nothing && continue
    local binding::IR.Expression = withStructural(v.binding, E.structural)
    local values::Union{Nothing, Vector{Int}} = integerLeaves(binding)
    (values === nothing || isempty(values)) && continue
    length(values) == length(names) || sharedOverLeading(binding, v.ty) || continue
    for (j::Int, n::Symbol) in enumerate(names)
      E.structural[n] = values[(j - 1) % length(values) + 1]
    end
  end
  return nothing
end

"Whether the array literal `e`'s shape is the trailing dimensions (sizes) of `ty`, fewer than all."
function sharedOverLeading(@nospecialize(e::IR.Expression), ty::IR.T_ARRAY)::Bool
  local shape::Vector{Int} = Int[]
  local x::IR.Expression = e
  while x isa IR.ARRAY
    push!(shape, length(x.elements))
    isempty(x.elements) && break
    x = x.elements[1]
  end
  local dims = ty.dimensions
  (isempty(shape) || length(shape) >= length(dims)) && return false
  for (k::Int, s::Int) in enumerate(shape)
    local d::IR.Dimension = dims[length(dims) - length(shape) + k]
    (d isa IR.DIM_SIZE && d.size == s) || return false
  end
  return true
end

"The Integers of the array literal `e` (nested) in row-major order (`foldInteger` of each); `nothing` where one is not."
function integerLeaves(@nospecialize(e::IR.Expression))::Union{Nothing, Vector{Int}}
  local out::Vector{Int} = Int[]
  return integerLeaves!(out, e) ? out : nothing
end

function integerLeaves!(out::Vector{Int}, @nospecialize(e::IR.Expression))::Bool
  if e isa IR.ARRAY
    for x::IR.Expression in e.elements
      integerLeaves!(out, x) || return false
    end
    return true
  end
  local k::Union{Nothing, Int} = foldInteger(e)
  k === nothing && return false
  push!(out, k)
  return true
end

"The number of elements of the array variable `v` where its dimensions are sizes (0 for another): for size hints."
function elementCountHint(v::IR.Variable)::Int
  local ty::IR.ModelicaType = v.ty
  ty isa IR.T_ARRAY || return 0
  local n::Int = 1
  for d::IR.Dimension in ty.dimensions
    d isa IR.DIM_SIZE || return 0
    n *= d.size
  end
  return n
end

"""
    structuralValues(variables) -> Dict{Symbol, Int}

The values of the structural Integer parameters of `variables` (`IR.PARAMETER(true)`: the frontend evaluated them,
the generated code holds their translated values) whose bindings fold to an Integer, also through other structural
parameters (`M = 2 * N`).
"""
function structuralValues(variables::IR.VariableSet)::Dict{Symbol, Int}
  local values::Dict{Symbol, Int} = Dict{Symbol, Int}()
  local todo::Vector{IR.Variable} = IR.Variable[v for v in variables
                                               if v.kind isa IR.PARAMETER && v.kind.structural && v.binding !== nothing]
  local progress::Bool = true
  while progress && !isempty(todo)
    progress = false
    for k in length(todo):-1:1
      local value::Union{Nothing, Int} = foldInteger(withStructural(todo[k].binding, values))
      value === nothing && continue
      values[todo[k].name] = value
      deleteat!(todo, k)
      progress = true
    end
  end
  return values
end

"""
`e` with the references to the structural parameters of `values` (`structuralValues`) replaced by their values; an
element of a structural array by literal subscripts too (`addStructuralElements!`).
"""
function withStructural(e::IR.Expression, values::Dict{Symbol, Int})::IR.Expression
  isempty(values) && return e
  local replace = (@nospecialize(x::IR.Expression)) -> begin
    (x isa IR.CREF && haskey(values, x.cref.name) &&
     (!IR.hasSubscripts(x.cref) || all(IR.isLiteralSubscript, IR.subscripts(x.cref)))) || return x
    return IR.INTEGER(values[x.cref.name])
  end
  return IR.mapExp(replace, e)
end

"""
    iterationRange(range, values, E) -> Union{Nothing, StepRange{Int, Int}}

The values of a loop's `range` at the iterators `values`: literal once the iterators and the structural parameters
(`E.structural`) are replaced (`1:N`); `nothing` where it is not.
"""
function iterationRange(@nospecialize(range::IR.Expression), values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, StepRange{Int, Int}}
  # a range of Integer literals as it is (`literalRange` of it)
  if range isa IR.RANGE && range.start isa IR.INTEGER && range.stop isa IR.INTEGER && (range.step === nothing || range.step isa IR.INTEGER)
    local step::Int = range.step === nothing ? 1 : (range.step::IR.INTEGER).value
    step == 0 && return nothing
    return (range.start::IR.INTEGER).value:step:(range.stop::IR.INTEGER).value
  end
  return literalRange(withStructural(scalarExpression(range, values, E), E.structural))
end

"""
    addDerivedElements!(E, v, operators, of)

The elements of the derivative array `v` (`\$DER.x`) into `E`: its operator parts `operators` (`derivedFrom`) before
the references of the elements of the array `of` it is the derivative of (`\$DER.x[2]`), which `E` has.
"""
function addDerivedElements!(E::Elements, v::IR.Variable, operators::Vector{IR.CrefPart}, of::Symbol)::Nothing
  local sizes = knownSizes(v.ty, "the array $(v.name)")
  sizes == E.sizes[of] || throw(NotHandled("the array $(v.name) of other dimensions than $(of)'s"))
  local base::Vector{Symbol} = E.elements[of]
  local kept::Union{Nothing, ArrayElements} = keptElements(E, v, base)
  if kept !== nothing
    addElements!(E, v, kept)
    return nothing
  end
  local operated = (c::IR.ComponentRef) -> foldr(IR.withOperator, operators; init = c)
  addElements!(E, v, sizes, IR.ComponentRef[operated(elementCrefOf(E, e)) for e in base], base)
  return nothing
end

"The derivative arrays `derived` (each with its operator part and the array it is the derivative of) into `E`, each after the array it is the derivative of (`\$DER.\$DER.x` after `\$DER.x`)."
function addDerivedArrays!(E::Elements, derived::Vector{Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}})::Nothing
  #= the first one (in `derived`'s order) whose array `E` has, as by a scan per step: the ready ones in a min-heap of
     their positions, the others waiting for their array, which an added one (`E.elements[v.name]`) releases =#
  local ready::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}()
  local waiting::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for (k::Int, d::Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}) in enumerate(derived)
    haskey(E.elements, d[3]) ? push!(ready, k) : push!(get!(Vector{Int}, waiting, d[3]), k)
  end
  local done::Int = 0
  while !isempty(ready)
    local (v::IR.Variable, operators::Vector{IR.CrefPart}, of::Symbol) = derived[pop!(ready)]
    addDerivedElements!(E, v, operators, of)
    done += 1
    local released::Union{Nothing, Vector{Int}} = pop!(waiting, v.name, nothing)
    released === nothing && continue
    for k::Int in released
      push!(ready, k)
    end
  end
  if done < length(derived)
    local left::Vector{Int} = sort!(collect(Iterators.flatten(values(waiting))))
    throw(NotHandled("the arrays $(join((derived[k][1].name for k in left), ", ")), made of arrays not known"))
  end
  empty!(derived)
  return nothing
end

"""
    extendedElements(E, added, variables) -> Elements

`E` with the elements of the backend-made arrays `added` (of `variables`, which has them and the arrays they are
made of), a new `Elements`; `E` not changed. NotHandled for an added array that is no backend-made one.
"""
function extendedElements(E::Elements, added::Vector{IR.Variable}, variables::IR.VariableSet)::Elements
  local out = Elements(copy(E.elements), copy(E.sizes), copy(E.array), copy(E.arrays), E.structural, E.passesFollow,
                       E.arrayNames, E.plain, E.rows, E.lazy, E.shared, E.known)
  local derived::Vector{Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}} = Tuple{IR.Variable, Vector{IR.CrefPart}, Symbol}[]
  for v in added
    v.ty isa IR.T_ARRAY || continue
    local from = derivedFrom(v, variables)
    from === nothing && throw(NotHandled("the new array $(v.name), not made of an array"))
    push!(derived, (v, from[1], from[2]))
  end
  addDerivedArrays!(out, derived)
  return out
end

"""
    selectedIndices(s, n) -> Union{Nothing, Int, Vector{Int}}

The indices a subscript selects of a dimension of size `n`: one (`x[2]`; `x[1 + 1]`, `x[(1:2)[1]]`, `foldInteger`),
several (`x[2:3]`, `x[{1, 3}]`, `x[:]`); `nothing` where they are not literals (an iterator, a parameter).
"""
function selectedIndices(s::IR.INDEX, ::Int)::Union{Nothing, Int, Vector{Int}}
  local e::IR.Expression = s.exp
  e isa IR.ENUM_LITERAL && return e.index   # a dimension of an enumeration: the literal's position
  e isa IR.BOOLEAN && return e.value ? 2 : 1
  return foldInteger(e)
end
selectedIndices(::IR.WHOLE, n::Int)::Union{Nothing, Int, Vector{Int}} = collect(1:n)
function selectedIndices(s::IR.SLICE, ::Int)::Union{Nothing, Int, Vector{Int}}
  local range = literalRange(s.exp)
  range === nothing || return collect(range)
  s.exp isa IR.ARRAY && all(e -> e isa IR.INTEGER, s.exp.elements) && return Int[e.value for e in s.exp.elements]
  return nothing
end

"""
    selectedElements(array, index, selection, E, element) -> Expression

The elements of `array` the per-dimension `selection` (an index or indices, `selectedIndices`) picks, after the
subscripts `index` so far: the reference to an element variable, an array literal of them (nested by the
dimensions selected by several indices).
"""
function selectedElements(array::Symbol, index::Vector{Int}, selection::Vector{Union{Int, Vector{Int}}}, E::Elements,
                          @nospecialize(element::IR.ModelicaType))::IR.Expression
  local d = length(index) + 1
  if d > length(selection)
    local sizes = E.sizes[array]
    all(k -> 1 <= index[k] <= sizes[k], eachindex(index)) ||
      throw(NotHandled("the element $(array)$(index) outside the array's dimensions $(sizes)"))
    return IR.CREF(E.arrays[array].crefs[rowMajorIndex(index, sizes)], element)
  end
  local picked = selection[d]
  picked isa Int && return selectedElements(array, appendedIndex(index, picked), selection, E, element)
  local dims = IR.Dimension[IR.DIM_SIZE(length(s)) for s in @view(selection[d:end]) if s isa Vector{Int}]
  return IR.ARRAY(IR.Expression[selectedElements(array, appendedIndex(index, k), selection, E, element) for k in picked],
                  IR.T_ARRAY(element, dims))
end

"""
    elementReference(e, E) -> Expression

A reference to an array variable by its element variables: an element by its variable (`x[2]`; `c.p.T[2]`, as
the passes subscript a field of a record array, is `c[2].p.T`), a whole array or a part or slice of one (`x`,
`R[1]`, `x[2:3]`) by the array literal of them. A subscript that is not literal (an iterator of an algorithm's
loop) leaves the reference as it is; `danglingReference` finds those where they may not stay.
"""
function elementReference(e::IR.CREF, E::Elements)::IR.Expression
  #= an element variable's reference already (`directElement`'s; an unrolled equation's): the table's =#
  local subscripted::Bool = IR.hasSubscripts(e.cref)
  if subscripted
    local (of::Symbol, k::Int) = get(E.array, e.cref.name, (NO_ARRAY, 0))
    k == 0 || return IR.CREF(E.arrays[of].crefs[k], IR.elementType(e.ty))
  end
  local array::Symbol = subscripted ? unsubscriptedName(e.cref) : e.cref.name
  local sizes = get(E.sizes, array, nothing)
  #= an array without elements has no variables: the empty array literal, as the frontend's scalarization writes it =#
  (sizes === nothing && isEmptyArrayType(e.ty)) && return IR.ARRAY(IR.Expression[], e.ty)
  sizes === nothing && return recordReference(e)
  local selection::Union{Nothing, Vector{Union{Int, Vector{Int}}}} = referenceSelection(e.cref, sizes)
  selection === nothing && return e
  return selectedElements(array, Int[], selection, E, IR.elementType(e.ty))
end

"Whether `ty` is an array type with a dimension of size 0."
isEmptyArrayType(ty::IR.ModelicaType)::Bool = ty isa IR.T_ARRAY && any(d -> IR.dimensionSize(d) == 0, ty.dimensions)

"""
    withoutEmptyTargets(e) -> Expression

A tuple of targets (the left-hand side of an equation or an assignment of a call with several outputs) with each
array without elements discarded (`_`), as the frontend's scalarization writes it; another expression as it is.
"""
function withoutEmptyTargets(@nospecialize(e::IR.Expression))::IR.Expression
  (e isa IR.TUPLE && any(isEmptyArray, e.elements)) || return e
  return IR.TUPLE(IR.Expression[isEmptyArray(x) ? IR.WILD() : x for x in e.elements], e.ty)
end

isEmptyArray(e::IR.Expression)::Bool = e isa IR.ARRAY && isempty(e.elements)

"""
    referenceSelection(cref, sizes) -> Union{Nothing, Vector{Union{Int, Vector{Int}}}}

What the subscripts of `cref` (of all its parts, the leading dimensions: `allSubscripts`) select of an array of
`sizes`, per dimension (`selectedIndices`; a dimension without a subscript whole); `nothing` where one is not
literal.
"""
function referenceSelection(cref::IR.ComponentRef, sizes::Vector{Int})::Union{Nothing, Vector{Union{Int, Vector{Int}}}}
  local subscripts::Vector{IR.Subscript} = allSubscripts(cref)
  length(subscripts) > length(sizes) &&
    throw(NotHandled("the reference $(cref.name) of more subscripts than its array's dimensions"))
  local selection = Vector{Union{Int, Vector{Int}}}(undef, length(sizes))
  for d in eachindex(sizes)
    local picked::Union{Nothing, Int, Vector{Int}} =
      d <= length(subscripts) ? selectedIndices(subscripts[d], sizes[d]) : collect(1:sizes[d])
    picked === nothing && return nothing
    selection[d] = picked
  end
  return selection
end

"""
    recordSizes(cref) -> Union{Nothing, Vector{Int}}

The dimensions the types of the parts of `cref` have, in order (`[3]` of `s.pin.i`, `pin[3]`): those of the array
of records a reference to a record names. `nothing` where one is not known, or a part is not a plain array (a slice,
heterogeneous components).
"""
function recordSizes(cref::IR.ComponentRef)::Union{Nothing, Vector{Int}}
  local sizes::Vector{Int} = Int[]
  for p in cref.parts
    (p.ty isa IR.T_SLICE || p.ty isa IR.T_COMPONENTS) && return nothing
    for d in IR.dimensions(p.ty)
      local n::Union{Nothing, Int} = IR.dimensionSize(d)
      n === nothing && return nothing
      push!(sizes, n)
    end
  end
  return sizes
end

"""
The reference to the element `index` of the array of records `cref` names: the subscripts on the parts whose types
are arrays (`s.pin[2].i`); a part of no dimensions as it is (`c[1]` of a component array its type does not give:
`withoutFixedElementParts`).
"""
function recordElementCref(cref::IR.ComponentRef, index::Vector{Int})::IR.ComponentRef
  local parts::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(cref.parts))
  local k::Int = 0
  for (j::Int, p::IR.CrefPart) in enumerate(cref.parts)
    local n::Int = length(IR.dimensions(p.ty))
    parts[j] = n == 0 ? p : IR.CrefPart(p.name, integerSubscripts(@view index[(k + 1):(k + n)]), p.ty)
    k += n
  end
  return IR.ComponentRef(parts)
end

"""
    recordReference(e) -> Expression

A reference to a record of an array (`s.pin.i` of `pin[3]`, `i` of `Complex i[m]`; the view has the arrays of its
scalar fields, `s.pin.i.re`, not one of the record): an element by its subscripts on the parts whose types are
arrays (`s.pin[2].i`, whose fields are the element variables), a whole array or a slice by the array literal of
them. Another reference, and one by a subscript that is not literal, as it is.
"""
function recordReference(e::IR.CREF)::IR.Expression
  local element::IR.ModelicaType = IR.elementType(e.ty)
  element isa IR.T_RECORD || return e
  local sizes::Union{Nothing, Vector{Int}} = recordSizes(e.cref)
  (sizes === nothing || isempty(sizes)) && return e
  local selecting::Union{Nothing, IR.ComponentRef} = withoutFixedElementParts(e.cref)
  selecting === nothing && return e
  local selection::Union{Nothing, Vector{Union{Int, Vector{Int}}}} = referenceSelection(selecting, sizes)
  selection === nothing && return e
  return selectedRecords(e.cref, Int[], selection, sizes, element)
end

"""
    withoutFixedElementParts(cref) -> Union{Nothing, ComponentRef}

`cref` without the subscripts of its parts whose types have no dimensions (`c[1]` of `c[1].g[2].r`, a component
array its part's type does not give: `recordSizes` counts none of it), the subscripts of the dimensions `recordSizes`
counts; `nothing` where such a subscript is not literal.
"""
function withoutFixedElementParts(cref::IR.ComponentRef)::Union{Nothing, IR.ComponentRef}
  any(p -> isempty(IR.dimensions(p.ty)) && !isempty(p.subscripts), cref.parts) || return cref
  local parts::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(cref.parts))
  for (j::Int, p::IR.CrefPart) in enumerate(cref.parts)
    if isempty(IR.dimensions(p.ty)) && !isempty(p.subscripts)
      all(IR.isLiteralSubscript, p.subscripts) || return nothing
      parts[j] = IR.CrefPart(p.name, IR.Subscript[], p.ty)
    else
      parts[j] = p
    end
  end
  return IR.ComponentRef(parts)
end

"The records of the array `cref` names that `selection` picks after `index`: `selectedElements` of record references."
function selectedRecords(cref::IR.ComponentRef, index::Vector{Int}, selection::Vector{Union{Int, Vector{Int}}},
                         sizes::Vector{Int}, element::IR.T_RECORD)::IR.Expression
  local d::Int = length(index) + 1
  if d > length(selection)
    all(k -> 1 <= index[k] <= sizes[k], eachindex(index)) ||
      throw(NotHandled("the element $(cref.name)$(index) outside the array's dimensions $(sizes)"))
    return IR.CREF(recordElementCref(cref, index), element)
  end
  local picked::Union{Int, Vector{Int}} = selection[d]
  picked isa Int && return selectedRecords(cref, appendedIndex(index, picked), selection, sizes, element)
  local dims = IR.Dimension[IR.DIM_SIZE(length(s)) for s in @view(selection[d:end]) if s isa Vector{Int}]
  local elements::Vector{IR.Expression} =
    IR.Expression[selectedRecords(cref, appendedIndex(index, k), selection, sizes, element) for k in picked]
  return IR.ARRAY(elements, IR.T_ARRAY(element, dims))
end

"""
    danglingReference(e, E) -> Union{Nothing, Symbol}

A reference in `e` to an array that the scalarized model has as elements only, by a subscript that is not literal
(`x[n]`, `n` a parameter): an equation may not keep one (an algorithm's loop may: `x[i]`). `nothing` if none. Not a
reference to an array of known values (`E.known`: a parameter matrix's row by an index a when-equation sets, CDL's
TimeTable `y = val[idx, :]` in its initial equations): no unknown is behind it, the equation reads the subscript's
variables.
"""
function danglingReference(e::IR.Expression, E::Elements)::Union{Nothing, Symbol}
  local found = Ref{Union{Nothing, Symbol}}(nothing)
  IR.foreachExp(e) do x
    #= an element variable's reference (most of them, in a scalarized expression) before the tests that allocate =#
    if found[] === nothing && x isa IR.CREF && IR.hasSubscripts(x.cref) && !haskey(E.array, x.cref.name) &&
       IR.literalIndices(allSubscripts(x.cref)) === nothing
      local array::Symbol = unsubscriptedName(x.cref)
      (haskey(E.sizes, array) && !(array in E.known)) && (found[] = x.cref.name)
    end
    nothing
  end
  return found[]
end

"""
    constructorElement(e, k) -> Union{Nothing, Expression}

The `k`-th element of an array constructor whose last iterator is over a literal range (`{f(i) for i in 1:n}`): its
body at that iterator's `k`-th value; of several iterators, the constructor of the others over that body (the last
iterator is the first dimension, MLS 10.4.1.2: `{f(i, j) for j in 1:2, i in 1:3}[1]` is `{f(1, j) for j in 1:2}`, a
row of a parameter matrix's binding, CDL's TimeTable). `nothing` for another constructor.
"""
function constructorElement(e::IR.ARRAY_CONSTRUCTOR, k::Int)::Union{Nothing, IR.Expression}
  isempty(e.iterators) && return nothing
  local values::Union{Nothing, StepRange{Int, Int}} = literalRange(e.iterators[end].range)
  (values === nothing || !(1 <= k <= length(values))) && return nothing
  local body::IR.Expression = withIterator(e.body, e.iterators[end].name, values[k])
  length(e.iterators) == 1 && return body
  #= the iterators' dimensions, then the body's (`withBodyDimensions`) =#
  length(e.ty.dimensions) >= length(e.iterators) || return nothing
  return IR.ARRAY_CONSTRUCTOR(body, e.iterators[1:end - 1], IR.T_ARRAY(e.ty.elementType, e.ty.dimensions[2:end]))
end

"""
    withBodyDimensions(e) -> Expression

`e` with each array constructor whose type has its iterators' dimensions only, its body an array, typed with the
body's dimensions after them (MLS 10.4.1). omc types `array(array(m[\$m1].i[\$i1].xs for \$i1 in 1:2) for \$m1 in 1:3)`,
`xs` a `Real[1]`, as `Real[3, 2]`: the start of `x[size(a, 1) - 1](start = x_start)` of MSL's TransferFunction in
`transferFunction[na]` of PowerConverters' Filter in `filter[m]`. Its elements were taken as `{m[1].i[2].xs[1]}`, an
array, and the start did not evaluate ("the start of filter.transferFunction.x does not evaluate"). The same for
`fill(v, n)` of an array `v`: `fill({1.0}, 20)`, typed `Real[20]`, is a `Real[20, 1]` (the start of
`mediums.X` of MSL's HeatExchangerSimulation, "the start of HEX.pipe_1.mediums[1].X[1] does not evaluate").
"""
function withBodyDimensions(@nospecialize(e::IR.Expression))::IR.Expression
  return IR.mapExp(e) do x
    if x isa IR.CALL && x.name === :fill && x.ty isa IR.T_ARRAY && length(x.ty.dimensions) == length(x.arguments) - 1
      local filled::IR.ModelicaType = IR.typeOf(x.arguments[1])
      filled isa IR.T_ARRAY || return x
      return IR.CALL(x.name, x.arguments, IR.T_ARRAY(x.ty.elementType, vcat(x.ty.dimensions, filled.dimensions)),
                     x.attributes)
    end
    (x isa IR.ARRAY_CONSTRUCTOR && x.ty isa IR.T_ARRAY && length(x.ty.dimensions) == length(x.iterators)) || return x
    local body::IR.ModelicaType = IR.typeOf(x.body)
    body isa IR.T_ARRAY || return x
    return IR.ARRAY_CONSTRUCTOR(x.body, x.iterators, IR.T_ARRAY(x.ty.elementType, vcat(x.ty.dimensions, body.dimensions)))
  end
end

"""
    pickElement(e, subscripts, ty, E) -> Expression

`e[subscripts]` for an expression `e` of the scalarized model and literal subscripts: picked out of an array value
(`(2 * {a, b})[1]` is `2 * a`, `selectElement`; `{f(i) for i in 1:n}[2]` is `f(2)`, a nested constructor by each
subscript in turn; `cos({a, b})[2]` is `cos(b)`, `der({a, b})[2]` is `der(b)`, `(not {a, b})[2]` is `not b`: an
element-wise operator, `isElementwise`, also where it is left inside the picked element); subscripted where it is not.
A scalar is its own element: omc's `mean.t0 = time` of a `Real[2] mean.t0` (MSL Blocks.Math.Mean in an array of
components) is `mean[2].t0 = time`, where `time[2]` was a BoundsError at the build.
"""
function pickElement(@nospecialize(e::IR.Expression), subscripts::Vector{IR.Subscript}, @nospecialize(ty::IR.ModelicaType),
                     E::Elements)::IR.Expression
  (!isArrayValued(e) && IR.typeOf(e) isa IR.ScalarType) && return e
  local index::Union{Nothing, Vector{Int}} = IR.literalIndices(subscripts)
  if e isa IR.ARRAY_CONSTRUCTOR && index !== nothing
    local body = constructorElement(e, index[1])
    if body !== nothing
      local element = foldTree(scalarExpression(body, NO_ITERATORS, E))
      return length(subscripts) == 1 ? element : pickElement(element, subscripts[2:end], ty, E)
    end
  end
  if e isa IR.CALL && isElementwise(e)
    return IR.CALL(e.name, IR.Expression[pickElement(e.arguments[1], subscripts, ty, E)], ty, e.attributes)
  elseif e isa IR.LUNARY && isElementwise(e)
    return IR.LUNARY(e.op, pickElement(e.exp, subscripts, ty, E))
  elseif e isa IR.LBINARY && isElementwise(e)
    return IR.LBINARY(logicalOperand(e.exp1, subscripts, ty, E), e.op, logicalOperand(e.exp2, subscripts, ty, E))
  end
  local picked::IR.Expression = selectElement(e, subscripts, ty)
  #= an element-wise operator left subscripted inside the element (`(a + der(b))[2]`: `a[2] + der(b)[2]`) =#
  if IR.anyExp(isSubscriptedElementwise, picked)
    picked = IR.mapExp(x -> isSubscriptedElementwise(x) ? pickElement(x.exp, x.subscripts, x.ty, E) : x, picked)
  end
  return foldTree(picked)
end

"An operand of an element-wise `and` or `or`: its element where it is an array, the scalar otherwise."
logicalOperand(@nospecialize(e::IR.Expression), subscripts::Vector{IR.Subscript}, @nospecialize(ty::IR.ModelicaType), E::Elements)::IR.Expression =
  isArrayValued(e) ? pickElement(e, subscripts, ty, E) : e

"""
The built-in functions and operators of one argument applied element-wise to an array (MLS 12.4.6; `der`, `pre`,
`previous` and `noEvent` of an array are those of its elements, MLS 3.7.4).
"""
const ELEMENTWISE_BUILTINS = (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :exp, :log, :log10, :sqrt,
                              :abs, :sign, :floor, :ceil, :der, :pre, :previous, :noEvent)

"""
    isElementwise(e) -> Bool

Whether `e` is an operator applied to an array element by element, so that an element of it is the operator of the
operand's element: a built-in of `ELEMENTWISE_BUILTINS` of one array argument, `not`, `and`, `or` of arrays.
"""
isElementwise(e::IR.CALL)::Bool =
  e.attributes.builtin && e.name in ELEMENTWISE_BUILTINS && length(e.arguments) == 1 && isArrayValued(e.arguments[1])
isElementwise(e::IR.LUNARY)::Bool = isArrayValued(e.exp)
isElementwise(e::IR.LBINARY)::Bool = isArrayValued(e.exp1) || isArrayValued(e.exp2)
isElementwise(::IR.Expression)::Bool = false

"Whether `e` is an array (a logical operator has no type of its own: by its operands)."
isArrayValued(e::IR.LUNARY)::Bool = isArrayValued(e.exp)
isArrayValued(e::IR.LBINARY)::Bool = isArrayValued(e.exp1) || isArrayValued(e.exp2)
isArrayValued(e::IR.Expression)::Bool = IR.typeOf(e) isa IR.T_ARRAY

"Whether `x` is an element-wise operator subscripted by literals (`pickElement` takes the operand's element)."
isSubscriptedElementwise(x::IR.Expression)::Bool =
  x isa IR.SUBSCRIPTED && isElementwise(x.exp) && IR.literalIndices(x.subscripts) !== nothing

"""
    selectedParts(e) -> Expression

`e` (its iterators replaced) with what its literals select taken before the rest is mapped: an element of an array
literal (a table of pivots, a binding), an element of a constructor (`{f(i) for i in 1:1000}[100]`: its body there,
the others not made), the branch of an if-expression whose condition is of literals (`if j == {1, 2, 3}[i] then a
else b` at an `i` and a `j`, as the frontend's scalarization takes it; the other branch may read an element its
array does not have, `x[i - 1]` at `i = 1`).
"""
selectedParts(e::IR.Expression)::IR.Expression = IR.mapExpTopDown(x -> (selectedPart(x), true), e)

"The part of `x` its literals select (`selectedParts`), in turn (an element that is an if-expression); `x` without."
function selectedPart(@nospecialize(x::IR.Expression))::IR.Expression
  while true
    local taken::IR.Expression = x
    if x isa IR.IF_EXPRESSION
      local known::Union{Nothing, Bool} = literalCondition(foldTree(selectedParts(x.condition)))
      known === nothing || (taken = known ? x.thenExp : x.elseExp)
    elseif x isa IR.SUBSCRIPTED && IR.literalIndices(x.subscripts) !== nothing
      if x.exp isa IR.ARRAY
        taken = selectElement(x.exp, x.subscripts, x.ty)
        #= an element the literal does not have: subscripted again, as it was =#
        (taken isa IR.SUBSCRIPTED && taken.exp === x.exp) && return x
      elseif x.exp isa IR.ARRAY_CONSTRUCTOR
        local body::Union{Nothing, IR.Expression} = constructorElement(x.exp, IR.literalIndex(x.subscripts[1]))
        body === nothing ||
          (taken = length(x.subscripts) == 1 ? body : IR.SUBSCRIPTED(body, x.subscripts[2:end], x.ty))
      end
    end
    taken === x && return x
    x = taken
  end
end

"""
    arrayNameOf(cref, E) -> Symbol

The array the subscripted reference `cref` is into (`unsubscriptedName`); of a reference of several parts kept by
its parts in `E.arrayNames`: making that name builds a reference (0.2 us, 0.8 KB), per iteration of a for-equation.
"""
arrayNameOf(cref::IR.ComponentRef, E::Elements)::Symbol = arrayNameOf(cref, E.arrayNames)

function arrayNameOf(cref::IR.ComponentRef, names::IdDict{Vector{IR.CrefPart}, Symbol})::Symbol
  length(cref.parts) == 1 && return unsubscriptedName(cref)
  local known::Union{Nothing, Symbol} = get(names, cref.parts, nothing)
  known === nothing || return known
  local name::Symbol = unsubscriptedName(cref)
  names[cref.parts] = name
  return name
end

"The variable a reference reads, by its name or (subscripted) its array's (`arrayNameOf`, of the table `names`)."
readName(x::IR.CREF, names::IdDict{Vector{IR.CrefPart}, Symbol})::Symbol =
  IR.hasSubscripts(x.cref) ? arrayNameOf(x.cref, names) : x.cref.name

"""
    iteratorIndex(e, values) -> Union{Nothing, Int}

The value of the Integer subscript expression `e` at the iterators `values`, where it is of literals, iterators,
`+`, `-` and `*` (`i`, `i + 1`, `2 * j - 1`): what `substituteIterators` and `foldInteger` give, without building the
expression. `nothing` for another (a range's element, a parameter).
"""
function iteratorIndex(@nospecialize(e::IR.Expression), values::IteratorValues)::Union{Nothing, Int}
  e isa IR.INTEGER && return e.value
  if e isa IR.CREF
    (length(e.cref.parts) == 1 && !IR.hasSubscripts(e.cref)) || return nothing
    return iteratorValue(values, e.cref.name)
  end
  if e isa IR.UNARY && e.op === IR.UMINUS
    local v::Union{Nothing, Int} = iteratorIndex(e.exp, values)
    return v === nothing ? nothing : -v
  end
  if e isa IR.BINARY && e.op in (IR.ADD, IR.SUB, IR.MUL)
    local a::Union{Nothing, Int} = iteratorIndex(e.exp1, values)
    a === nothing && return nothing
    local b::Union{Nothing, Int} = iteratorIndex(e.exp2, values)
    b === nothing && return nothing
    return e.op === IR.ADD ? a + b : e.op === IR.SUB ? a - b : a * b
  end
  return nothing
end

"""
    directElement(x, values, E) -> Union{Nothing, CREF}

The element variable the subscripted reference `x` reads at the iterators `values`, straight from the table
(`E.arrays`): where `x` is into an array of `E` by as many subscripts as it has dimensions, each an index known
there (`iteratorIndex`) inside its dimension. What `withIterators` and `elementReference` give for it, without the
reference `x[2]` between them, built twice with its name (MSL EngineV6: 1.2 us and 3.3 KB per reference, 47752
of them a view; 76 ns so). `nothing` for another reference: those two take it.
"""
function directElement(x::IR.CREF, values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, IR.CREF}
  local array::Symbol = arrayNameOf(x.cref, E)
  local k::Int = directPosition(x, array, values, E)
  k == 0 && return nothing
  return IR.CREF(E.arrays[array].crefs[k], IR.elementType(x.ty))
end

"""
The position (row-major, from 1) in the array `array` of `E` (`arrayNameOf` of `x`) of the element the subscripted
reference `x` reads at `values` (`directElement`); 0 for none.
"""
function directPosition(x::IR.CREF, array::Symbol, values::Dict{Symbol, Int}, E::Elements)::Int
  local sizes::Union{Nothing, Vector{Int}} = get(E.sizes, array, nothing)
  sizes === nothing && return 0
  #= the element's position, row-major (`rowMajorIndex`) =#
  local k::Int = 0
  local d::Int = 0
  for p::IR.CrefPart in x.cref.parts, s::IR.Subscript in IR.partSubscripts(p)
    d += 1
    (d <= length(sizes) && s isa IR.INDEX) || return 0
    local i::Union{Nothing, Int} = iteratorIndex(s.exp, values)
    (i === nothing || !(1 <= i <= sizes[d])) && return 0
    k = k * sizes[d] + (i - 1)
  end
  d == length(sizes) || return 0
  return k + 1
end

"""
    slicedElement(x, values) -> Union{Nothing, CREF}

The reference that `x`, a variable sliced by literals and subscripted again (`T[{2, 3, ..., n}][i]`: the frontend's
`Ttilde = T[2:n]` as an equation over its elements), reads at the iterators `values`: each slice taken at its outer
index (`T[i + 1]`), so that the slice is not rebuilt, nor its elements made, at each of its elements (ScalableTestSuite
SimpleAdvection_N_6400: 12 s and 16 GiB, quadratic in N). A part before the last with dimensions it does not
subscript takes each of them whole, at its outer index (a component array's field: ScalableTestSuite
PowerSystemStepLoad's `generator.T_s_b[{2, 3, 4, 5}][\$i1, \$i2]`, `generator[4]`, is `generator[\$i1].T_s_b[\$i2 + 1]`;
before, the slice was taken of `generator`'s dimension). `nothing` where a slice is not of Integer literals or a range
of them, or an outer subscript is not known at `values` or out of its slice.
"""
function slicedElement(x::IR.SUBSCRIPTED, values::Dict{Symbol, Int})::Union{Nothing, IR.CREF}
  x.exp isa IR.CREF || return nothing
  local parts::Vector{IR.CrefPart} = x.exp.cref.parts
  local outer::Vector{Int} = Vector{Int}(undef, length(x.subscripts))
  for (k, s) in enumerate(x.subscripts)
    s isa IR.INDEX || return nothing
    local i::Union{Nothing, Int} = iteratorIndex(s.exp, values)
    i === nothing && return nothing
    outer[k] = i
  end
  local used::Int = 0
  local out::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(parts))
  for (n, p) in enumerate(parts)
    local whole::Int = (n < length(parts) && p.ty isa IR.T_ARRAY) ? max(length(p.ty.dimensions) - length(p.subscripts), 0) : 0
    local subs::Vector{IR.Subscript} = Vector{IR.Subscript}(undef, length(p.subscripts) + whole)
    for (k, s) in enumerate(p.subscripts)
      if s isa IR.INDEX
        subs[k] = s
      elseif s isa IR.SLICE
        used += 1
        used <= length(outer) || return nothing
        local v::Union{Nothing, Int} = sliceValue(s.exp, outer[used])
        v === nothing && return nothing
        subs[k] = integerSubscript(v)
      else
        return nothing
      end
    end
    for k in (length(p.subscripts) + 1):length(subs)
      used += 1
      used <= length(outer) || return nothing
      subs[k] = integerSubscript(outer[used])
    end
    out[n] = IR.CrefPart(p.name, subs, p.ty)
  end
  used == length(outer) || return nothing
  return IR.CREF(IR.ComponentRef(out), x.ty)
end

"The `k`th value of the slice `e`, an array of Integer literals or a range of literals; `nothing` for another or out of it."
function sliceValue(@nospecialize(e::IR.Expression), k::Int)::Union{Nothing, Int}
  if e isa IR.ARRAY
    (1 <= k <= length(e.elements)) || return nothing
    local element::IR.Expression = e.elements[k]
    return element isa IR.INTEGER ? element.value : nothing
  end
  e isa IR.RANGE || return nothing
  local a::Union{Nothing, Int} = foldInteger(e.start)
  local b::Union{Nothing, Int} = foldInteger(e.stop)
  local step::Union{Nothing, Int} = e.step === nothing ? 1 : foldInteger(e.step)
  (a === nothing || b === nothing || step === nothing || step == 0 || k < 1) && return nothing
  local v::Int = a + (k - 1) * step
  return (step > 0 ? v <= b : v >= b) ? v : nothing
end

"""
    scalarWithIterators(e, values, E) -> Expression

`withIterators` for the scalarized model: a reference into an array of `E` whose subscripts are known at `values`
is its element variable's at once (`directElement`), also through a slice by literals (`slicedElement`); another
reference, and the rest, as `withIterators` does.
"""
function scalarWithIterators(e::IR.Expression, values::Dict{Symbol, Int}, E::Elements)::IR.Expression
  isempty(values) && return e
  return IR.mapExpTopDown(e) do x
    if x isa Union{IR.ARRAY_CONSTRUCTOR, IR.REDUCTION} && any(it -> haskey(values, it.name), x.iterators)
      local inner::Dict{Symbol, Int} = filter(((name, _),) -> all(it -> it.name !== name, x.iterators), values)
      return (IR.mapChildren(c -> scalarWithIterators(c, inner, E), x), false)
    end
    if x isa IR.SUBSCRIPTED
      local sliced::Union{Nothing, IR.CREF} = slicedElement(x, values)
      sliced === nothing || return (scalarCref(sliced, values, E), false)
    end
    x isa IR.CREF || return (x, true)
    return (scalarCref(x, values, E), false)
  end
end

"A reference `x` at the iterators `values` (`scalarWithIterators`)."
function scalarCref(x::IR.CREF, values::Dict{Symbol, Int}, E::Elements)::IR.Expression
  (length(x.cref.parts) == 1 && !IR.hasSubscripts(x.cref) && haskey(values, x.cref.name)) &&
    return IR.INTEGER(values[x.cref.name])
  IR.hasSubscripts(x.cref) || return x
  local direct::Union{Nothing, IR.CREF} = directElement(x, values, E)
  direct === nothing || return direct
  local parts::Vector{IR.CrefPart} =
    IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[subscriptWithIterators(s, values) for s in p.subscripts], p.ty)
                for p in x.cref.parts]
  return IR.CREF(foldSubscripts(IR.ComponentRef(parts)), x.ty)
end

"""
    scalarExpression(e, values, E) -> Expression

`e` in the scalarized model: the iterators of `values` replaced by their values (`scalarWithIterators`: a reference
into an array at known subscripts its element variable's at once), references to arrays by their element variables
(`elementReference`), an element picked out of an array value where its subscripts are literals (`pickElement`).
What literals select is taken first (`selectedParts`). A name in `bound` is the iterator of a for-statement around
`e`, which shadows a variable of that name (MLS 11.2.2.1): it stays.
"""
function scalarExpression(e::IR.Expression, values::Dict{Symbol, Int}, E::Elements;
                          bound::Set{Symbol} = NO_BOUND_NAMES)::IR.Expression
  local pruned::IR.Expression = selectedParts(scalarWithIterators(e, values, E))
  return IR.mapExp(pruned) do x
    x isa IR.CREF && return isBoundIterator(x, bound) ? x : elementReference(x, E)
    (x isa IR.SUBSCRIPTED && IR.literalIndices(x.subscripts) !== nothing) && return pickElement(x.exp, x.subscripts, x.ty, E)
    (x isa IR.BINARY && x.op == IR.SCALAR_PRODUCT) && return expandedScalarProduct(x, E)
    x isa IR.ARRAY_CONSTRUCTOR && return expandedConstructor(x, E)
    return x
  end
end

"""
    expandedConstructor(e, E) -> Expression

An array constructor of one iterator over a literal range as the array literal of its body at each of the
iterator's values, each scalarized (`{f(x[i]) for i in 1:3}` is `{f(x[1]), f(x[2]), f(x[3])}`, as the frontend's
scalarization writes it: the references by the iterator are to element variables); as it is for another one (a
range that is not constant, several iterators).
"""
function expandedConstructor(e::IR.ARRAY_CONSTRUCTOR, E::Elements)::IR.Expression
  length(e.iterators) == 1 || return e
  local range::Union{Nothing, StepRange{Int, Int}} = literalRange(e.iterators[1].range)
  range === nothing && return e
  local name::Symbol = e.iterators[1].name
  local elements::Vector{IR.Expression} =
    IR.Expression[scalarExpression(withIterator(e.body, name, k), NO_ITERATORS, E) for k in range]
  return IR.ARRAY(elements, e.ty)
end

"""
    expandedScalarProduct(e, E) -> Expression

A scalar product of two vectors of a known size in the scalarized model: the sum of the products of their elements
(`pickElement`), as the frontend's scalarization writes it (MultiBody's `tau = -frame_b.t * e`); as it is where the
size of neither is known (one's may be an expression of parameters, `bb[2:na] * x`: the other's holds).
"""
function expandedScalarProduct(e::IR.BINARY, E::Elements)::IR.Expression
  local ty1::IR.ModelicaType = IR.typeOf(e.exp1)
  local size::Union{Nothing, Int} = vectorSize(ty1)
  size === nothing && (size = vectorSize(IR.typeOf(e.exp2)))
  size === nothing && return e
  local element::IR.ModelicaType = IR.elementType(ty1)
  local terms::Vector{IR.Expression} = IR.Expression[scalarProductTerm(e, k, element, E) for k in 1:size]
  isempty(terms) && return zeroOf(e)
  return foldTree(foldl(plus, terms))
end

"The product of the `k`-th elements (of type `element`) of the vectors of `e` (`expandedScalarProduct`)."
function scalarProductTerm(e::IR.BINARY, k::Int, @nospecialize(element::IR.ModelicaType), E::Elements)::IR.Expression
  local index::Vector{IR.Subscript} = IR.Subscript[integerSubscript(k)]
  return times(pickElement(e.exp1, index, element, E), pickElement(e.exp2, index, element, E))
end

"The size of a vector type where it is a literal; `nothing` for another type."
function vectorSize(ty::IR.ModelicaType)::Union{Nothing, Int}
  (ty isa IR.T_ARRAY && length(ty.dimensions) == 1) || return nothing
  return IR.dimensionSize(ty.dimensions[1])
end

"""
    isPlain(e) -> Bool

Whether the scalarization of `e` is the mapping of its references alone: it has no node the scalarization selects
from or expands (`selectedPart`, `scalarExpression`: an if-expression, a subscripted value, an array constructor, a
reduction, a scalar product). Most equations are: MSL EngineV6, 31402 sides, a view of four walks a side.
"""
isPlain(e::IR.Expression)::Bool =
  !IR.anyExp((x::IR.Expression) -> x isa Union{IR.IF_EXPRESSION, IR.SUBSCRIPTED, IR.ARRAY_CONSTRUCTOR, IR.REDUCTION} ||
                                   (x isa IR.BINARY && x.op == IR.SCALAR_PRODUCT), e)

"Whether the sides of the scalar equation `eq` are plain (`isPlain`), kept by the equation in `E.plain`."
function plainSides(eq::IR.SCALAR_EQUATION, E::Elements)::Tuple{Bool, Bool}
  local known::Union{Nothing, Tuple{Bool, Bool}} = get(E.plain, eq, nothing)
  known === nothing || return known
  local sides::Tuple{Bool, Bool} = (isPlain(eq.lhs), isPlain(eq.rhs))
  E.plain[eq] = sides
  return sides
end

"""
    plainScalarExpression(e, values, E) -> Tuple{Expression, Bool}

`scalarExpression` of a plain `e` (`isPlain`) in one walk: an iterator by its value, a reference into an array at
subscripts known at `values` by its element variable from the table (`directElement`: the index mapping), another
reference as the general way maps it (`withIterators`' reference, then `elementReference`). With nothing to select
or expand, the general way's other walks change nothing. Whether every subscripted reference was taken from the
table: then none is left by a subscript that is not literal (`danglingReference` has nothing to find).
"""
function plainScalarExpression(e::IR.Expression, values::Dict{Symbol, Int}, E::Elements)::Tuple{IR.Expression, Bool}
  local direct::Base.RefValue{Bool} = Ref(true)
  local scalar::IR.Expression = IR.mapExpTopDown(e) do x
    x isa IR.CREF || return (x, true)
    local (mapped::IR.Expression, fromTable::Bool) = plainReference(x, values, E)
    fromTable || (direct[] = false)
    return (mapped, false)
  end
  return (scalar, direct[])
end

"""
    plainReference(x, values, E) -> Tuple{Expression, Bool}

The reference `x` of a plain expression at the iterators' `values`, as `plainScalarExpression` maps it, and whether
it was not one by subscripts that are not in the table (`directElement`).
"""
function plainReference(x::IR.CREF, values::Dict{Symbol, Int}, E::Elements)::Tuple{IR.Expression, Bool}
  (length(x.cref.parts) == 1 && !IR.hasSubscripts(x.cref) && haskey(values, x.cref.name)) &&
    return (IR.INTEGER(values[x.cref.name]), true)
  IR.hasSubscripts(x.cref) || return (elementReference(x, E), true)
  local element::Union{Nothing, IR.CREF} = directElement(x, values, E)
  element === nothing || return (element, true)
  isempty(values) && return (elementReference(x, E), false)
  local parts::Vector{IR.CrefPart} =
    IR.CrefPart[IR.CrefPart(p.name, IR.Subscript[subscriptWithIterators(s, values) for s in p.subscripts], p.ty)
                for p in x.cref.parts]
  return (elementReference(IR.CREF(foldSubscripts(IR.ComponentRef(parts)), x.ty), E), false)
end

"""
    BodyReferences(values, E)

The map of a regular body's references to its row's at the iterators' `values` (`plainReference`): for
`IR.mappedShapeHash`, its row's shape without the row. The references are mapped once, in the order the hash meets
them (`mapped`); a comparison after it (`IR.mappedSameShape`, the same walk) reads them in that order from `next`.
"""
mutable struct BodyReferences
  const values::Dict{Symbol, Int}
  const E::Elements
  const mapped::Vector{IR.Expression}
  hashed::Bool
  next::Int
end

BodyReferences(values::Dict{Symbol, Int}, E::Elements) = BodyReferences(values, E, IR.Expression[], false, 0)

function IR.mapReference(map::BodyReferences, x::IR.CREF)::IR.Expression
  if !map.hashed
    local mapped::IR.Expression = first(plainReference(x, map.values, map.E))
    push!(map.mapped, mapped)
    return mapped
  end
  map.next += 1
  return map.mapped[map.next]
end

"""
    equationExpression(e, values, E; plain = false) -> Expression

`scalarExpression` of an expression of an equation, which may not keep a reference to an array by a subscript
that is not literal (`danglingReference`): NotHandled for one, unless the scalar passes follow (`E.passesFollow`).
`plain`: `e` is plain (`isPlain`), scalarized in one walk (`plainScalarExpression`).
"""
function equationExpression(@nospecialize(e::IR.Expression), values::Dict{Symbol, Int}, E::Elements; plain::Bool = false)::IR.Expression
  if plain
    local (mapped::IR.Expression, direct::Bool) = plainScalarExpression(e, values, E)
    (direct || E.passesFollow) && return mapped
    local left::Union{Nothing, Symbol} = danglingReference(mapped, E)
    left === nothing || throw(NotHandled("the reference $(left) to an array by a subscript that is not constant"))
    return mapped
  end
  local scalar = scalarExpression(e, values, E)
  E.passesFollow && return scalar
  local dangling = danglingReference(scalar, E)
  dangling === nothing || throw(NotHandled("the reference $(dangling) to an array by a subscript that is not constant"))
  return scalar
end

"""
    ElementValue

An attribute or binding of an array variable, for its elements (`elementValue`, `valueAt`): `EachValue` the same
for every element, `ArrayValue` an array value picked per element (of a component array, per element of the field
in each component), `ComponentValue` a value reading the fields of the element's own component.
"""
abstract type ElementValue end

"The same value for every element (`each start = 0`, `each start = sum(m)`), scalarized once."
struct EachValue <: ElementValue
  value::IR.Expression
end

"""
    ArrayValue(value, ty, lead)

An array value, scalarized once (`scalarExpression`), its element picked per element: of the variable's dimensions
(`lead` 0), or of its trailing ones, the same for each component of a component array (`b = {1, 2}` of `b[2]` in
`f[3]`, as the frontend keeps the class's value; `lead` the component's dimensions before it, 1).
"""
struct ArrayValue <: ElementValue
  value::IR.Expression
  ty::IR.T_ARRAY
  lead::Int
end

"""
    NestedValue(value, ty, kept)

An array value of the variable's dimensions `kept`, the same over the others: the frontend keeps the value of an outer
component array's field for the inner components of a nested one, without their dimensions (Buildings'
ZonedBorefields, `borHol[2]`'s `intHex[6]` with `each borFieDat = borFieDat`: `kFil[2, 6] = {1.15, 1.15}`, `cooBor[2,
6, 228, 2]` of a `[2, 228, 2]` value). Its element picked by the indices of those dimensions.
"""
struct NestedValue <: ElementValue
  value::IR.Expression
  ty::IR.T_ARRAY
  kept::Vector{Int}
end

"""
    ComponentValue(value, cref, ty, lead)

A value of a variable `cref` in a component array that reads fields of its own component (`p.L * cos(p.angle)` of
`p.x`, `bb[1] / a` of `d`: the class's value, its references typed as in the class, as the frontend keeps it for
`p[3]`): for each element the fields of the element's component (`componentElement`), then, of an array value (`ty`
of the field's own dimensions, after the `lead` of its components), the element's.
"""
struct ComponentValue <: ElementValue
  value::IR.Expression
  cref::IR.ComponentRef
  ty::IR.ModelicaType
  lead::Int
end

elementValue(::Nothing, ::IR.Variable, ::Elements)::Nothing = nothing

"""
    elementValue(a, v, E) -> ElementValue

The attribute or binding `a` of the array variable `v` for its elements: one reading fields of `v`'s own component
(`isComponentField`) a `ComponentValue`; another array value, of `v`'s dimensions or of its trailing ones (a field
array of a component array, the value of each component), an `ArrayValue`; one of its dimensions without a block of inner
ones, a `NestedValue`; another scalar one an `EachValue` (read
as written). A dimension of the value without a literal size (`fill(0.0, n)` typed `Real[n]`) is the variable's.
NotHandled for an array value of other dimensions.
"""
function elementValue(@nospecialize(written::IR.Expression), v::IR.Variable, E::Elements)::ElementValue
  local a::IR.Expression = withBodyDimensions(written)
  local sizes = E.sizes[v.name]
  local ty = IR.typeOf(a)
  local dims::Vector{Int} = ty isa IR.T_ARRAY ? Int[something(IR.dimensionSize(d), -1) for d in IR.dimensions(ty)] : Int[]
  local lead::Int = length(sizes) - length(dims)
  if ty isa IR.T_ARRAY && !(lead >= 0 && all(k -> dims[k] == -1 || dims[k] == sizes[lead + k], eachindex(dims)))
    #= of the variable's dimensions without a block of inner ones (`NestedValue`), where not of the last ones =#
    local kept::Union{Nothing, Vector{Int}} = lead > 0 ? nestedDimensions(dims, sizes) : nothing
    (kept !== nothing && !IR.anyExp(x -> isComponentField(x, v.cref, sizes, E), a)) ||
      throw(NotHandled("an attribute of $(v.name) of dimensions $(dims), the variable's $(sizes)"))
    return NestedValue(scalarExpression(a, NO_ITERATORS, E), ty, kept)
  end
  IR.anyExp(x -> isComponentField(x, v.cref, sizes, E), a) && return ComponentValue(a, v.cref, ty, lead)
  local value::IR.Expression = scalarExpression(a, NO_ITERATORS, E)
  return ty isa IR.T_ARRAY ? ArrayValue(value, ty, lead) : EachValue(value)
end

"""
    componentDimensions(x, E) -> Int

The leading dimensions of the array `x` references that its type does not have and its subscripts do not index:
those of the component arrays it is a field of, in a value kept as the class has it (`p.L` typed `Real`, `p.w[1]`
of `Real w[2]`, in a value of a field of `p[3]`: 1). 0 for a reference typed with all its dimensions (`s` typed
`Real[3]` in `p(k = s)`), and for one to no array.
"""
function componentDimensions(x::IR.CREF, E::Elements)::Int
  local full::Union{Nothing, Vector{Int}} =
    get(E.sizes, IR.hasSubscripts(x.cref) ? unsubscriptedName(x.cref) : x.cref.name, nothing)
  full === nothing && IR.elementType(x.ty) isa IR.T_RECORD && (full = recordSizes(x.cref))
  #= a record of a component array whose parts carry no types (the class's value: `vol.dynBal.state_default` in the
     binding `cp_default = Medium.specificHeatCapacityCp(state_default)` of Buildings' volumes in `vol[5]`): the
     dimensions of its fields' arrays before the fields' own. Read whole, every element's binding named the fields'
     arrays, which the scalarized model does not have (UndefVarError `..._state_default_p`) =#
  #= so where a part's type gives fewer: `reg.ele.sta` of a binding in `reg[2].ele[1, 3]`, its part `reg` typed
     unknown, gave [1, 3]; `reg[i].ele.sta` then read every `ele`'s record (Buildings' discretized coils,
     `hexReg[1].ele[1, 3]`: UndefVarError `hex_hexReg[1]_ele[1][1]_sta1_nominal`) =#
  if x.ty isa IR.T_RECORD && !IR.hasSubscripts(x.cref)
    local byField::Union{Nothing, Vector{Int}} = recordFieldSizes(x.cref.name, x.ty, E)
    if byField !== nothing && (full === nothing || length(byField) > length(full))
      full = byField
    end
  end
  full === nothing && return 0
  return length(full) - count(s -> s isa IR.INDEX, allSubscripts(x.cref)) - length(IR.dimensions(x.ty))
end

"""
The dimensions of the array of records named `name` (a record of type `ty` whose fields are array variables of `E`):
those of its first field that is one, without the field's own (`[5]` of `vol.state.p`, `Real[5]`; of `vol.state.X`,
`Real[5, 2]`, a field `X[2]`); through a record field in turn. `nothing` where no field is an array of `E`.
"""
function recordFieldSizes(name::Symbol, ty::IR.T_RECORD, E::Elements)::Union{Nothing, Vector{Int}}
  for field in ty.fields
    local fieldName::Symbol = Symbol(name, ".", field.name)
    local sizes::Union{Nothing, Vector{Int}} = get(E.sizes, fieldName, nothing)
    if sizes !== nothing
      local own::Int = length(IR.dimensions(field.ty))
      return own <= length(sizes) ? sizes[1:(end - own)] : nothing
    end
    if field.ty isa IR.T_RECORD
      local inner::Union{Nothing, Vector{Int}} = recordFieldSizes(fieldName, field.ty, E)
      inner === nothing || return inner
    end
  end
  return nothing
end

"""
    componentCref(cref, own, index, missing) -> ComponentRef

The reference `cref` of a value of the element `index` of the variable `own`, with the element's component named:
the component arrays both are fields of (the parts of the same names from the first, before `own`'s last), where
`cref` does not subscript them, subscripted by the element's indices of them (`p[2].L` for `p.L` in the value of
`p.x[2]`), up to `missing` dimensions (`componentDimensions`); the parts' types `own`'s (a value's reference may
lack those of the parts before its component). `cref` itself where it names none.
"""
componentCref(cref::IR.ComponentRef, own::IR.ComponentRef, index::Vector{Int}, missing::Int)::IR.ComponentRef =
  componentCref(cref, own, integerSubscripts(index), missing)

"`componentCref` by the subscripts `index` of the element (the iterators of a for-equation over the elements)."
function componentCref(cref::IR.ComponentRef, own::IR.ComponentRef, index::Vector{IR.Subscript},
                       missing::Int)::IR.ComponentRef
  local parts::Vector{IR.CrefPart} = cref.parts
  local at::Int = 0
  for k in 1:min(length(cref.parts), length(own.parts) - 1)
    local p::IR.CrefPart = cref.parts[k]
    local q::IR.CrefPart = own.parts[k]
    p.name === q.name || break
    local n::Int = q.ty isa IR.T_ARRAY ? length(IR.dimensions(q.ty)) : 0
    if 0 < n <= missing && isempty(p.subscripts)
      parts === cref.parts && (parts = copy(cref.parts))
      parts[k] = IR.CrefPart(p.name, index[at + 1:at + n], q.ty)
      missing -= n
    end
    at += n
  end
  return parts === cref.parts ? cref : IR.ComponentRef(parts)
end

"""
Whether `x` reads a field of the component an element of the variable `own` (of dimensions `sizes`) is in: a
reference typed without its components' dimensions (`componentDimensions`) that shares them with `own`
(`componentCref`).
"""
function isComponentField(x::IR.Expression, own::IR.ComponentRef, sizes::Vector{Int}, E::Elements)::Bool
  x isa IR.CREF || return false
  local missing::Int = componentDimensions(x, E)
  return missing > 0 && componentCref(x.cref, own, sizes, missing) !== x.cref
end

"""
    valueAt(v, index, E) -> Union{Nothing, Expression}

The value for the element `index` (`ElementValue`); `nothing` for no value. NotHandled for one the element view
cannot scalarize (a reference by a subscript that is not literal, an element-wise built-in of an array left).
"""
valueAt(::Nothing, ::Vector{Int}, ::Elements)::Nothing = nothing
valueAt(v::EachValue, ::Vector{Int}, E::Elements)::IR.Expression = checkedValue(v.value, E)
function valueAt(v::ArrayValue, index::Vector{Int}, E::Elements)::IR.Expression
  #= a literal of an array of literals: itself (MSL EngineV6: 4649 of 7241 element bindings; picked and checked the
     general way 5 KB each, 36 of the 57 MiB of a view's element variables) =#
  local literal::Union{Nothing, IR.Expression} = literalElement(v.value, index, v.lead)
  literal === nothing || return literal
  return checkedValue(pickElement(v.value, integerSubscripts(@view index[(v.lead + 1):end]), IR.elementType(v.ty), E), E)
end

"A literal value: a number, a truth value, a string, an enumeration's literal."
const LiteralValue = Union{IR.REAL, IR.INTEGER, IR.BOOLEAN, IR.STRING, IR.ENUM_LITERAL}

"The element `index` (from its place `lead + 1` on) of the array `e` of arrays, where it is a literal (`LiteralValue`); `nothing` for another."
function literalElement(@nospecialize(e::IR.Expression), index::Vector{Int}, lead::Int)::Union{Nothing, IR.Expression}
  local at::IR.Expression = e
  for k::Int in (lead + 1):length(index)
    (at isa IR.ARRAY && 1 <= index[k] <= length(at.elements)) || return nothing
    at = at.elements[index[k]]
  end
  return at isa LiteralValue ? at : nothing
end
valueAt(v::ComponentValue, index::Vector{Int}, E::Elements)::IR.Expression = checkedValue(componentElement(v, index, E), E)
function valueAt(v::NestedValue, index::Vector{Int}, E::Elements)::IR.Expression
  local at::Vector{Int} = index[v.kept]
  local literal::Union{Nothing, IR.Expression} = literalElement(v.value, at, 0)
  literal === nothing || return literal
  return checkedValue(pickElement(v.value, integerSubscripts(at), IR.elementType(v.ty), E), E)
end

"""
The dimensions of `sizes` that a value of dimensions `dims` (a literal size each) has, the others a block after the
first one (`NestedValue`): `[1]` of `[2, 6]` for `[2]`, `[1, 3, 4]` of `[2, 6, 228, 2]` for `[2, 228, 2]`; the
first such block. Nothing where there is none.
"""
function nestedDimensions(dims::Vector{Int}, sizes::Vector{Int})::Union{Nothing, Vector{Int}}
  local skip::Int = length(sizes) - length(dims)
  (skip > 0 && !isempty(dims)) || return nothing
  for a::Int in 1:length(dims)
    dims[1:a] == sizes[1:a] && dims[(a + 1):end] == sizes[(a + skip + 1):end] &&
      return Int[1:a; (a + skip + 1):length(sizes)]
  end
  return nothing
end

"`value`, scalarized for an element; NotHandled where it is not (`valueAt`)."
function checkedValue(@nospecialize(value::IR.Expression), E::Elements)::IR.Expression
  value isa LiteralValue && return value
  local dangling = E.passesFollow ? nothing : danglingReference(value, E)
  dangling === nothing || throw(NotHandled("an attribute reading $(dangling) by a subscript that is not constant"))
  IR.anyExp(x -> x isa IR.CALL && isElementwise(x), value) &&
    throw(NotHandled("an attribute of an element-wise built-in of an array ($(IR.toString(value)))"))
  return value
end

"""
    componentElement(v, index, E) -> Expression

The component value `v` for the element `index`: each field of its component by that of the element's component
(`componentCref`), scalarized (`scalarExpression`), and of an array value the element's (`pickElement`).
"""
function componentElement(v::ComponentValue, index::Vector{Int}, E::Elements)::IR.Expression
  local named::IR.Expression = IR.mapExp(v.value) do x
    x isa IR.CREF || return x
    local missing::Int = componentDimensions(x, E)
    missing > 0 || return x
    return IR.CREF(componentCref(x.cref, v.cref, index, missing), x.ty)
  end
  local value::IR.Expression = scalarExpression(named, NO_ITERATORS, E)
  v.lead == length(index) && return value
  return pickElement(value, integerSubscripts(@view index[(v.lead + 1):end]), IR.elementType(v.ty), E)
end

"The element of the array `name` at `index` where `name` is an array of `E`; NotHandled for a scalar."
function elementName(name::Symbol, index::Vector{Int}, E::Elements)::Symbol
  haskey(E.elements, name) || throw(NotHandled("an array variable whose kind names the scalar $(name)"))
  return E.elements[name][rowMajorIndex(index, E.sizes[name])]
end

"""
    elementKind(kind, index, E) -> VariableKind

The kind of the element `index` of an array of kind `kind`: the variables it names (a state's derivative, a
derivative's state) by their elements at `index`.
"""
elementKind(kind::IR.VariableKind, index::Vector{Int}, E::Elements)::IR.VariableKind =
  IR.mapKindNames((x::Symbol) -> elementName(x, index, E), kind)

"An optional expression scalarized (`scalarExpression`)."
scalarOptional(::Nothing, ::Elements)::Nothing = nothing
scalarOptional(e::IR.Expression, E::Elements)::IR.Expression = scalarExpression(e, NO_ITERATORS, E)

"""
    scalarVariables(variables, E) -> VariableSet

The variables with each array variable as its elements, in its place: of the element's type, kind
(`elementKind`), binding and attributes (`ElementValue`, scalarized once per array); the scalar variables, and the
arrays whose elements are variables already, as new variables of the same fields (their bindings and attributes
reading arrays by the elements). The views that share an `ElementCache` share the element variables themselves (a
heated rod: 22 variables made a cell, as copies; 9 so): nothing changes a view's variable in place, and one that
becomes the model's is a copy (`splitArrays!`: the commit changes the model's).
"""
function scalarVariables(variables::IR.VariableSet, E::Elements)::IR.VariableSet
  local out = IR.VariableSet()
  #= room for all (a heated rod's view: 12 of 41 MiB were this set growing) =#
  sizehint!(out, length(variables) + length(E.array))
  local shared::Union{Nothing, ElementCache} = E.shared
  for v in variables
    #= as an earlier view of the reduction made them, where the variable and what it reads are as then =#
    local kept::Union{Nothing, ElementVariables} = shared === nothing ? nothing : get(shared.variables, v, nothing)
    if kept !== nothing && sameAsMade(kept, v, E)
      for x::IR.Variable in kept.made
        push!(out, x)
      end
      continue
    end
    local made::Vector{IR.Variable} = elementVariables(v, E)
    for x::IR.Variable in made
      push!(out, x)
    end
    shared === nothing || (shared.variables[v] = madeOf(v, E, made))
  end
  return out
end

"A new variable of the fields of `x`."
variableCopy(x::IR.Variable)::IR.Variable =
  IR.Variable(x.cref, x.ty, x.kind, x.binding, x.attributes, x.direction, x.isProtected, x.connector, x.source, x.origin)

"""
A new set of new variables (`variableCopy`) of `variables`, in order: a variable's fields set on the copy leave
`variables` as they are; its expressions and attributes, immutable, shared (in place of a `deepcopy`).
"""
variableSetCopy(variables::IR.VariableSet)::IR.VariableSet =
  IR.VariableSet(copy(variables.index), IR.Variable[variableCopy(v) for v in variables])

"The variables an element view has for `v`: itself for a scalar or an array whose elements are variables already, else its elements (`scalarVariables`)."
function elementVariables(v::IR.Variable, E::Elements)::Vector{IR.Variable}
  local a::IR.VariableAttributes = v.attributes
  #= a scalar, or an array whose elements are variables already (`elements`): itself =#
  if !haskey(E.elements, v.name)
    local attributes = IR.VariableAttributes(scalarOptional(a.start, E), scalarOptional(a.fixed, E), scalarOptional(a.nominal, E),
                                             scalarOptional(a.min, E), scalarOptional(a.max, E), a.unit, a.displayUnit,
                                             a.quantity, a.stateSelect)
    return IR.Variable[IR.Variable(v.cref, v.ty, v.kind, scalarOptional(v.binding, E), attributes, v.direction,
                                   v.isProtected, v.connector, v.source, v.origin)]
  end
  local element = IR.elementType(v.ty)
  #= external objects (a table of each of an array of components: the array code makes one per element,
     `_objectElementRead`); clocks: variables of the scalar passes only (the array form has no element of them) =#
  element isa Union{IR.ScalarType, IR.T_STRING} ||
    element isa IR.T_EXTERNAL_OBJECT || (E.passesFollow && element isa IR.T_CLOCK) ||
    throw(NotHandled("the array $(v.name) of $(element) elements"))
  local (binding, start, fixed, nominal, low, high) =
    (elementValue(v.binding, v, E), elementValue(a.start, v, E), elementValue(a.fixed, v, E), elementValue(a.nominal, v, E),
     elementValue(a.min, v, E), elementValue(a.max, v, E))
  local own::ArrayElements = E.arrays[v.name]
  local out::Vector{IR.Variable} = Vector{IR.Variable}(undef, length(own.names))
  #= the attributes of the element before, where this one's are the same values (`each start = 0`): one object =#
  local before::Union{Nothing, IR.VariableAttributes} = nothing
  for (k::Int, name::Symbol) in enumerate(own.names)
    local index::Vector{Int} = own.indices[k]
    local (s, f, n, l, h) = (valueAt(start, index, E), valueAt(fixed, index, E), valueAt(nominal, index, E),
                             valueAt(low, index, E), valueAt(high, index, E))
    local attributes::IR.VariableAttributes =
      (before !== nothing && before.start === s && before.fixed === f && before.nominal === n && before.min === l && before.max === h) ?
      before : IR.VariableAttributes(s, f, n, l, h, a.unit, a.displayUnit, a.quantity, a.stateSelect)
    before = attributes
    out[k] = IR.Variable(own.crefs[k], element, elementKind(v.kind, index, E), valueAt(binding, index, E), attributes,
                         v.direction, v.isProtected, v.connector, v.source, v.origin)
  end
  return out
end

"""
    madeOf(v, E, made) -> ElementVariables

`made`, the element variables of `v` in the view of `E`, with what they were made of: the fields of `v`, its elements,
and for each name its binding, attributes and kind read (the name itself and the array a reference is into) the
elements of the array of that name and its structural value, as `E` has them.
"""
function madeOf(v::IR.Variable, E::Elements, made::Vector{IR.Variable})::ElementVariables
  local names::Vector{Symbol} = Symbol[]
  local read::Function = (@nospecialize(x::IR.Expression)) -> begin
    if x isa IR.CREF
      x.cref.name in names || push!(names, x.cref.name)
      local array::Symbol = arrayNameOf(x.cref, E)
      array in names || push!(names, array)
    end
    return nothing
  end
  local a::IR.VariableAttributes = v.attributes
  for e::Union{Nothing, IR.Expression} in (v.binding, a.start, a.fixed, a.nominal, a.min, a.max)
    e === nothing || IR.foreachExp(read, e)
  end
  IR.mapKindNames((x::Symbol) -> (x in names || push!(names, x); x), v.kind)
  return ElementVariables(v.ty, v.kind, v.binding, v.attributes, v.direction, v.isProtected, v.connector,
                          get(E.elements, v.name, nothing),
                          Tuple{Symbol, Union{Nothing, Vector{Symbol}}}[(n, get(E.elements, n, nothing)) for n in names],
                          Tuple{Symbol, Union{Nothing, Int}}[(n, get(E.structural, n, nothing)) for n in names], made)
end

"Whether the variable `v` and what it reads are, in the view of `E`, as when `kept` was made of it (`madeOf`)."
function sameAsMade(kept::ElementVariables, v::IR.Variable, E::Elements)::Bool
  (kept.ty === v.ty && kept.kind === v.kind && kept.binding === v.binding && kept.attributes === v.attributes &&
   kept.direction === v.direction && kept.isProtected == v.isProtected && kept.connector === v.connector &&
   kept.own === get(E.elements, v.name, nothing)) || return false
  for (n::Symbol, then::Union{Nothing, Vector{Symbol}}) in kept.arrays
    get(E.elements, n, nothing) === then || return false
  end
  for (n::Symbol, value::Union{Nothing, Int}) in kept.structural
    get(E.structural, n, nothing) === value || return false
  end
  return true
end

"`E` for equations all written (no `Elements.rows`), its tables shared."
written(E::Elements)::Elements =
  E.rows === nothing ? E :
  Elements(E.elements, E.sizes, E.array, E.arrays, E.structural, E.passesFollow, E.arrayNames, E.plain, nothing, E.lazy, E.shared,
           E.known)

"An equation's attributes `a` without the link to its derivative (an equation of the array model)."
unlinked(a::IR.EquationAttributes)::IR.EquationAttributes = IR.EquationAttributes(a.kind, a.differentiated, nothing, a.derivativeLink)

"""
    scalarEquations!(out, origins, eq, origin, values, E)

The equation `eq` (at the iterator `values`) as scalar equations into `out`, each with its `origin` into
`origins`: a for-equation unrolled over its literal range, an if-equation of literal conditions as its branch
taken, an array equation one per element; references by the element variables (`equationExpression`; statements
by `scalarExpression`). NotHandled for a for-equation over a range that is not constant and a record equation.
"""
function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.FOR_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local range::Union{Nothing, StepRange{Int, Int}} = iterationRange(eq.iterator.range, values, E)
  range === nothing && throw(NotHandled("a for-equation over a range that is not constant ($(IR.toString(eq.iterator.range)))"))
  local inner = copy(values)
  local paths = Vector{Int}[vcat(origin.path, b) for b in eachindex(eq.body)]
  for k in range
    inner[eq.iterator.name] = k
    local iteration::Vector{Int} = appendedIndex(origin.iteration, k)
    for (b, body) in enumerate(eq.body)
      local at::EquationOrigin = EquationOrigin(origin.equation, paths[b], iteration, NO_ELEMENT)
      #= a scalar body by a call known here (one chosen at run time copies the origin to the heap, a row) =#
      body isa IR.SCALAR_EQUATION ? scalarEquations!(out, origins, body, at, inner, E) : scalarEquations!(out, origins, body, at, inner, E)
    end
  end
  return nothing
end

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.SCALAR_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  #= a regular body's element equation is not written (`LazyBody`): its place left unassigned; nor one of another
     body that is an iteration written before, renamed (`RenamedRows`) =#
  local lazy::Union{Nothing, LazyBody} = (E.rows !== nothing && !isempty(values)) ? lazyBody(eq, values, E) : nothing
  #= the first iteration of the other iterators' values of a body that is not regular: its renaming from the body
     specialized there (`specializedRenaming`), no rows written to find it =#
  if lazy !== nothing && !lazy.regular
    local key::Vector{Int} = iteratorValues(lazy.others, values)
    if lazy.specializes && !haskey(lazy.renamed, key) && !haskey(lazy.learning, key)
      local derived::Union{Nothing, RenamedRows} = specializedRenaming(lazy, values, E)
      derived === nothing ? (lazy.specializes = false) : (lazy.renamed[key] = derived)
    end
  end
  if lazy !== nothing && (lazy.regular ? lazyResolves(lazy, values) : renamedResolves(lazy, values, E))
    resize!(out, length(out) + 1)
    push!(origins, origin)
    return nothing
  end
  local (plainLhs::Bool, plainRhs::Bool) = plainSides(eq, E)
  local lhs::IR.Expression = withoutEmptyTargets(equationExpression(eq.lhs, values, E; plain = plainLhs))
  local made::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION(lhs, equationExpression(eq.rhs, values, E; plain = plainRhs), eq.ty, eq.source,
                                                      unlinked(eq.attributes))
  push!(out, made)
  push!(origins, origin)
  (lazy !== nothing && !lazy.regular) && learnRenaming!(lazy, made, values, E)
  return nothing
end

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.ARRAY_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local (lhs, rhs) = (equationExpression(eq.lhs, values, E), equationExpression(eq.rhs, values, E))
  #= As lowered, an array equation is `rhs = lhs` of its source (LowerFlatModel's `lowerEquation`); its elements for
     the scalar passes are `lhs[i] = rhs[i]` again, as the frontend's scalarization writes them: the initialization
     takes `pre(x) = value` as the start of `pre(x)` in that orientation only (MSL Noise's `pre(state) =
     initialState(...)`: with the sides swapped the model did not build, "DAE init: residual 2e9") =#
  E.passesFollow && ((lhs, rhs) = (rhs, lhs))
  local element = IR.elementType(eq.ty)
  local indices::Vector{Vector{Int}} = rowMajor(knownSizes(eq.ty, "an array equation"))
  #= and in the frontend's order, the last element first: the order of the equations decides the alias roots and the
     states the passes choose (MSL MultiBody PrismaticConstraint: other states, and a build the frontend's order
     does not need) =#
  E.passesFollow && reverse!(indices)
  for index in indices
    local subscripts::Vector{IR.Subscript} = integerSubscripts(index)
    local (l, r) = (pickElement(lhs, subscripts, element, E), pickElement(rhs, subscripts, element, E))
    local at = EquationOrigin(origin.equation, origin.path, origin.iteration, index)
    if element isa IR.T_RECORD   # an element of an array of records: the record equation of the two elements
      local fieldwise::IR.RECORD_EQUATION =
        IR.RECORD_EQUATION(l, r, element, length(element.fields), eq.source, eq.attributes)
      scalarEquations!(out, origins, fieldwise, at, NO_ITERATORS, E)
      continue
    end
    push!(out, IR.SCALAR_EQUATION(l, r, element, eq.source, unlinked(eq.attributes)))
    push!(origins, at)
  end
  return nothing
end

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.IF_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local branches = IR.EquationBranch[]
  local elseEquations = eq.elseEquations
  #= the equations of a branch are written: an unwritten row is a for-equation's own body (`lazyRow` finds it by its path) =#
  local W::Elements = written(E)
  for b in eq.branches
    local condition = foldTree(equationExpression(b.condition, values, E))
    local known = literalCondition(condition)
    known === false && continue
    #= a branch taken whatever the time ends the if-equation: the else of the branches before it =#
    known === true && (elseEquations = b.equations; break)
    push!(branches, IR.EquationBranch(condition, scalarBranch(b.equations, origin, values, W)))
  end
  if isempty(branches)
    foreach(e -> scalarEquations!(out, origins, e, origin, values, W), elseEquations)
  else
    push!(out, IR.IF_EQUATION(branches, scalarBranch(elseEquations, origin, values, W), eq.source, unlinked(eq.attributes)))
    push!(origins, origin)
  end
  return nothing
end

"The equations of a branch of an if-equation the scalarized model keeps, scalarized."
function scalarBranch(equations::Vector{IR.Equation}, origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Vector{IR.Equation}
  local out::Vector{IR.Equation} = IR.Equation[]
  local origins::Vector{EquationOrigin} = EquationOrigin[]
  sizehint!(out, length(equations))
  sizehint!(origins, length(equations))
  for e::IR.Equation in equations
    scalarEquations!(out, origins, e, origin, values, E)
  end
  return out
end

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.WHEN_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local branches = IR.WhenBranch[IR.WhenBranch(elementTriggers(IR.Expression[equationExpression(t, values, E)
                                                                             for t in b.triggers]),
                                               b.atInitial, b.atTerminal,
                                               elementAssignments(scalarStatements(b.body, values, E), E))
                                 for b in eq.branches]
  push!(out, IR.WHEN_EQUATION(branches, eq.kind, eq.source, unlinked(eq.attributes)))
  push!(origins, origin)
  return nothing
end

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.ALGORITHM,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local loop::Union{Nothing, IR.FOR_STATEMENT} = E.passesFollow ? independentLoop(eq.statements) : nothing
  local range::Union{Nothing, StepRange{Int, Int}} =
    loop === nothing ? nothing : iterationRange(loop.iterator.range, values, E)
  if loop !== nothing && range !== nothing
    #= one algorithm per iteration, as the frontend's scalarization has one per component =#
    local inner::Dict{Symbol, Int} = copy(values)
    local each::IR.ALGORITHM = IR.ALGORITHM(loop.body, assignedCrefs(loop.body), eq.source, eq.attributes)
    for k::Int in range
      inner[loop.iterator.name] = k
      scalarEquations!(out, origins, each,
                       EquationOrigin(origin.equation, origin.path, appendedIndex(origin.iteration, k), Int[]), inner, E)
    end
    return nothing
  end
  local outputs = IR.ComponentRef[]
  for c in eq.outputs
    pushReferences!(outputs, elementReference(IR.CREF(withIteratorCref(c, values), IR.T_UNKNOWN()), E))
  end
  local statements::Vector{IR.Statement} = IR.Statement[]
  algorithmStatements!(statements, eq.statements, values, E)
  push!(out, IR.ALGORITHM(statements, outputs, eq.source, unlinked(eq.attributes)))
  push!(origins, origin)
  return nothing
end

"""
The statements of `body` scalarized into `out` (`scalarStatements`, `wholeTargets`); a for-statement over a literal
range whose body reads a slice by its iterator (`x[i, :]`) one body per iteration: with the iterator unbound the slice
was not its elements (a whole array the elements replaced, unknown in the code).
"""
function algorithmStatements!(out::Vector{IR.Statement}, body::Vector{IR.Statement}, values::Dict{Symbol, Int},
                              E::Elements; bodies::Int = 1)::Nothing
  for s in body
    local range::Union{Nothing, StepRange{Int, Int}} = unrolledRange(s, values, E, bodies)
    if range === nothing
      local scalar::Vector{IR.Statement} = scalarStatements(IR.Statement[s], values, E)
      push!(out, wholeTargets(s, only(scalar), values))
    else
      local loop::IR.FOR_STATEMENT = s
      local inner::Dict{Symbol, Int} = copy(values)
      for k in range
        inner[loop.iterator.name] = k
        algorithmStatements!(out, loop.body, inner, E; bodies = bodies * length(range))
      end
    end
  end
  return nothing
end

"""
The range a for-statement `s` is unrolled over (`algorithmStatements!`); `nothing` for one kept as a loop. `bodies`:
the copies the unrolled loops around it make; all of them at most MAX_UNROLLED_ITERATIONS.
"""
function unrolledRange(s::IR.Statement, values::Dict{Symbol, Int}, E::Elements,
                       bodies::Int)::Union{Nothing, StepRange{Int, Int}}
  s isa IR.FOR_STATEMENT || return nothing
  local name::Symbol = s.iterator.name
  any(_hasJump, s.body) && return nothing
  any(b -> IR.anyExp(x -> x isa IR.CREF && sliceByIterator(x.cref, name), b), s.body) || return nothing
  local range::Union{Nothing, StepRange{Int, Int}} = iterationRange(s.iterator.range, values, E)
  return range !== nothing && bodies * length(range) <= MAX_UNROLLED_ITERATIONS ? range : nothing
end

"How many bodies the unrolled for-statements of an algorithm make at most (`unrolledRange`)."
const MAX_UNROLLED_ITERATIONS = 256

"Whether a statement has a break or a return in it (`unrolledRange` keeps its loop)."
_hasJump(s::IR.Statement)::Bool = s isa Union{IR.BREAK, IR.RETURN}
_hasJump(s::IR.FOR_STATEMENT)::Bool = any(_hasJump, s.body)
_hasJump(s::IR.WHILE_STATEMENT)::Bool = any(_hasJump, s.body)
_hasJump(s::IR.IF_STATEMENT)::Bool = any(b -> any(_hasJump, b.body), s.branches) || any(_hasJump, s.elseBody)
_hasJump(s::IR.WHEN_STATEMENT)::Bool = any(b -> any(_hasJump, b.body), s.branches)

"Whether `cref` is a slice (a subscript not an index) with an index by the iterator `name` (`x[i, :]`)."
function sliceByIterator(cref::IR.ComponentRef, name::Symbol)::Bool
  local subscripts::Vector{IR.Subscript} = allSubscripts(cref)
  any(s -> !(s isa IR.INDEX), subscripts) || return false
  return any(s -> s isa IR.INDEX && IR.anyExp(x -> x isa IR.CREF && x.cref.name === name && !IR.hasSubscripts(x.cref), s.exp),
             subscripts)
end

"The references of `e` (a reference, or an array literal of them, `elementReference`) into `out`."
pushReferences!(out::Vector{IR.ComponentRef}, e::IR.CREF)::Nothing = (push!(out, e.cref); nothing)
pushReferences!(out::Vector{IR.ComponentRef}, e::IR.ARRAY)::Nothing = (foreach(x -> pushReferences!(out, x), e.elements); nothing)
pushReferences!(::Vector{IR.ComponentRef}, e::IR.Expression)::Nothing =
  throw(NotHandled("an algorithm output $(IR.toString(e))"))

function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.ASSERT_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  push!(out, IR.ASSERT_EQUATION(equationExpression(eq.condition, values, E), equationExpression(eq.message, values, E),
                                equationExpression(eq.level, values, E), eq.source))
  push!(origins, origin)
  return nothing
end

"""
A record equation, where the scalar passes follow (`E.passesFollow`; NotHandled otherwise): by its fields where its
right-hand side is not a call (`recordEquations`, as the frontend's scalarization writes `a = b` of two records),
each scalarized in turn; one of a call (its result assigned whole; the branch of an if-expression its iterators
select, `selectedParts`), or that has no fields to go by, a record equation of the scalarized sides. A constant
`Complex(re, im)` constructor call is the record value (`constantRecord`).
"""
function scalarEquations!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, eq::IR.RECORD_EQUATION,
                          origin::EquationOrigin, values::Dict{Symbol, Int}, E::Elements)::Nothing
  E.passesFollow || throw(NotHandled("a RECORD_EQUATION with arrays kept"))
  local lhs::IR.Expression = constantRecord(withIterators(eq.lhs, values))
  local rhs::IR.Expression = constantRecord(selectedParts(withIterators(eq.rhs, values)))
  if !(rhs isa IR.CALL)
    local fields::Vector{IR.Equation} = recordEquations(lhs, rhs, eq.source)
    if !(length(fields) == 1 && fields[1] isa IR.RECORD_EQUATION)
      foreach(f -> scalarEquations!(out, origins, f, origin, NO_ITERATORS, E), fields)
      return nothing
    end
  end
  push!(out, IR.RECORD_EQUATION(equationExpression(lhs, NO_ITERATORS, E), equationExpression(rhs, NO_ITERATORS, E),
                                eq.ty, eq.size, eq.source, unlinked(eq.attributes)))
  push!(origins, origin)
  return nothing
end

scalarEquations!(::Vector{IR.Equation}, ::Vector{EquationOrigin}, eq::IR.Equation, ::EquationOrigin, ::Dict{Symbol, Int},
                 ::Elements)::Nothing = throw(NotHandled("a $(nameof(typeof(eq))) with arrays kept"))

"""
    independentLoop(statements) -> Union{Nothing, IR.FOR_STATEMENT}

The for-statement an algorithm consists of, where its iterations are independent of each other: the algorithm is
then one algorithm per iteration (with arrays kept the frontend writes the algorithm section of a component array
as a loop over the components; scalarized it has one algorithm per component). Independent: every variable the
body assigns or reinitializes is subscripted by the loop's iterator in one of its dimensions, the same in every
assignment and in every reference of the body, so that an iteration reads and writes its own elements only.
`nothing` for another algorithm (several statements, a target that is not a reference, a variable assigned whole).
"""
function independentLoop(statements::Vector{IR.Statement})::Union{Nothing, IR.FOR_STATEMENT}
  (length(statements) == 1 && statements[1] isa IR.FOR_STATEMENT) || return nothing
  local loop::IR.FOR_STATEMENT = statements[1]
  local name::Symbol = loop.iterator.name
  local targets::Vector{IR.ComponentRef} = IR.ComponentRef[]
  collectTargets!(targets, loop.body) || return nothing
  local at::Dict{Symbol, Int} = Dict{Symbol, Int}()   # an assigned array => the dimension the iterator subscripts
  for target in targets
    local dimension::Union{Nothing, Int} = iteratorDimension(target, name)
    dimension === nothing && return nothing
    get!(at, unsubscriptedName(target), dimension) == dimension || return nothing
  end
  isempty(at) && return nothing
  local independent::Base.RefValue{Bool} = Ref(true)
  for s in loop.body
    IR.foreachExp(s) do x::IR.Expression
      x isa IR.CREF || return nothing
      local array::Symbol = IR.hasSubscripts(x.cref) ? unsubscriptedName(x.cref) : x.cref.name
      local dimension::Union{Nothing, Int} = get(at, array, nothing)
      dimension === nothing && return nothing
      iteratorDimension(x.cref, name) == dimension || (independent[] = false)
      return nothing
    end
  end
  return independent[] ? loop : nothing
end

"The first of the dimensions of `cref` (`allSubscripts`) subscripted by the iterator `name`; `nothing` without one."
function iteratorDimension(cref::IR.ComponentRef, name::Symbol)::Union{Nothing, Int}
  for (d, s) in enumerate(allSubscripts(cref))
    local index::Union{Nothing, IR.Expression} = s isa IR.INDEX ? s.exp : nothing
    (index isa IR.CREF && index.cref.name === name && !IR.hasSubscripts(index.cref)) && return d
  end
  return nothing
end

"""
    collectTargets!(out, statements) -> Bool

The references `statements` assign or reinitialize, pushed onto `out`; false where a target is not a reference
(or a tuple of references and discarded outputs).
"""
collectTargets!(out::Vector{IR.ComponentRef}, statements::Vector{IR.Statement})::Bool =
  all(s -> collectTargets!(out, s), statements)
function collectTargets!(out::Vector{IR.ComponentRef}, s::IR.ASSIGNMENT)::Bool
  for target in (s.lhs isa IR.TUPLE ? s.lhs.elements : IR.Expression[s.lhs])
    target isa IR.WILD && continue
    target isa IR.CREF || return false
    push!(out, target.cref)
  end
  return true
end
collectTargets!(out::Vector{IR.ComponentRef}, s::IR.REINIT)::Bool = (push!(out, s.state); true)
collectTargets!(out::Vector{IR.ComponentRef}, s::IR.IF_STATEMENT)::Bool =
  all(b -> collectTargets!(out, b.body), s.branches) && collectTargets!(out, s.elseBody)
collectTargets!(out::Vector{IR.ComponentRef}, s::IR.WHEN_STATEMENT)::Bool =
  all(b -> collectTargets!(out, b.body), s.branches)
collectTargets!(out::Vector{IR.ComponentRef}, s::Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT})::Bool =
  collectTargets!(out, s.body)
collectTargets!(::Vector{IR.ComponentRef}, ::IR.Statement)::Bool = true

"`cref` with the iterators of `values` replaced by their values, its subscripts folded."
withIteratorCref(cref::IR.ComponentRef, values::Dict{Symbol, Int})::IR.ComponentRef =
  withIterators(IR.CREF(cref, IR.T_UNKNOWN()), values).cref

"""
    scalarStatements(body, values, E) -> Vector{Statement}

Statements with their root expressions scalarized (`scalarExpression`; a loop's `x[i]` kept), a `reinit`'s state
by its element variable. In a for-statement's body its iterator is bound (`bound`): `for i in 1:3 loop s := s + i`
in a model with an array `i` read the array (`s := s + {i[1], i[2], i[3]}`, the model refused).
"""
function scalarStatements(body::Vector{IR.Statement}, values::Dict{Symbol, Int}, E::Elements)::Vector{IR.Statement}
  return IR.Statement[elementTriggers(scalarReinit(s, values, E)) for s in rootsScalarized(body, values, E, NO_BOUND_NAMES)]
end

"""
`body` with the root expressions of its statements scalarized (`scalarExpression`, as `mapRoots` applies it), also in
nested statements; in a for-statement's body with its iterator among the names `bound`.
"""
function rootsScalarized(body::Vector{IR.Statement}, values::Dict{Symbol, Int}, E::Elements,
                         bound::Set{Symbol})::Vector{IR.Statement}
  #= a tuple as a root expression is the targets of an assignment =#
  local g::Function = (e::IR.Expression) -> withoutEmptyTargets(scalarExpression(e, values, E; bound))
  return IR.Statement[rootsScalarized(g, s, values, E, bound) for s in body]
end
#= the body without a value of an enclosing iterator of the same name (an unrolled loop's `i` around `for i`) =#
rootsScalarized(g::Function, s::IR.FOR_STATEMENT, values::Dict{Symbol, Int}, E::Elements, bound::Set{Symbol})::IR.Statement =
  IR.FOR_STATEMENT(IR.Iterator(s.iterator.name, g(s.iterator.range)),
                   rootsScalarized(s.body, haskey(values, s.iterator.name) ? delete!(copy(values), s.iterator.name) : values,
                                   E, union(bound, (s.iterator.name,))), s.source)
rootsScalarized(g::Function, s::IR.IF_STATEMENT, values::Dict{Symbol, Int}, E::Elements, bound::Set{Symbol})::IR.Statement =
  IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(g(b.condition), rootsScalarized(b.body, values, E, bound))
                                     for b in s.branches],
                  rootsScalarized(s.elseBody, values, E, bound), s.source)
rootsScalarized(g::Function, s::IR.WHILE_STATEMENT, values::Dict{Symbol, Int}, E::Elements, bound::Set{Symbol})::IR.Statement =
  IR.WHILE_STATEMENT(g(s.condition), rootsScalarized(s.body, values, E, bound), s.source)
rootsScalarized(g::Function, s::IR.WHEN_STATEMENT, values::Dict{Symbol, Int}, E::Elements, bound::Set{Symbol})::IR.Statement =
  IR.WHEN_STATEMENT(IR.WhenBranch[IR.WhenBranch(IR.Expression[g(t) for t in b.triggers], b.atInitial, b.atTerminal,
                                                rootsScalarized(b.body, values, E, bound)) for b in s.branches],
                    s.source)
rootsScalarized(g::Function, s::IR.Statement, ::Dict{Symbol, Int}, ::Elements, ::Set{Symbol})::IR.Statement = mapRoots(g, s)

"""
    elementTriggers(triggers) -> Vector{Expression}

The triggers of a scalarized when-branch with each trigger that is an array (`when b`, `b` a Boolean array: `{b[1],
b[2]}` scalarized) as its elements, each a trigger: the when fires at each element's rising edge (MLS 8.3.5.1), as the
lowering splits a vector condition (`whenBranch`) and the frontend's scalarization writes it. Kept as one trigger, a
one-element array `{pre_reset[1]}` (MSL RadioButtonSource's `when pre_reset`) was no Boolean the MTK route's events
read: the event iteration did not settle at the initialization.
"""
function elementTriggers(triggers::Vector{IR.Expression})::Vector{IR.Expression}
  local out::Vector{IR.Expression} = IR.Expression[]
  foreach(t -> elementTriggers!(out, t), triggers)
  return out
end
elementTriggers!(out::Vector{IR.Expression}, t::IR.ARRAY)::Nothing = (foreach(e -> elementTriggers!(out, e), t.elements); nothing)
elementTriggers!(out::Vector{IR.Expression}, @nospecialize(t::IR.Expression))::Nothing = (push!(out, t); nothing)
"A when-statement with its branches' triggers as `elementTriggers`; another statement as it is."
elementTriggers(s::IR.WHEN_STATEMENT)::IR.Statement =
  IR.WHEN_STATEMENT(IR.WhenBranch[IR.WhenBranch(elementTriggers(b.triggers), b.atInitial, b.atTerminal, b.body)
                                  for b in s.branches], s.source)
elementTriggers(s::IR.Statement)::IR.Statement = s

"""
    elementAssignments(body, E) -> Vector{Statement}

The statements of a when-equation with each assignment of an array (`d = 2 * pre(d)`, arrays kept: `{d[1], d[2]} :=
2 * pre({d[1], d[2]})` in the scalarized model) as one assignment per element (`pickElement` of both sides), as the
frontend's scalarization writes the equation; in the branches of an if too. An array of records and a tuple of
targets stay. Not for an algorithm's statements: those run in order, and an array's assignment there reads its whole
right-hand side before an element is assigned (`wholeTargets`).
"""
function elementAssignments(body::Vector{IR.Statement}, E::Elements)::Vector{IR.Statement}
  local out::Vector{IR.Statement} = IR.Statement[]
  foreach(s -> elementAssignments!(out, s, E), body)
  return out
end
function elementAssignments!(out::Vector{IR.Statement}, s::IR.ASSIGNMENT, E::Elements)::Nothing
  local ty::IR.ModelicaType = s.lhs isa IR.ARRAY ? IR.typeOf(s.lhs) : IR.T_UNKNOWN()
  local element::IR.ModelicaType = ty isa IR.T_ARRAY ? IR.elementType(ty) : ty
  if !(ty isa IR.T_ARRAY) || element isa IR.T_RECORD
    push!(out, s)
    return nothing
  end
  for index in rowMajor(knownSizes(ty, "an array assigned in a when-equation"))
    local subscripts::Vector{IR.Subscript} = integerSubscripts(index)
    push!(out, IR.ASSIGNMENT(pickElement(s.lhs, subscripts, element, E), pickElement(s.rhs, subscripts, element, E),
                             s.source))
  end
  return nothing
end
function elementAssignments!(out::Vector{IR.Statement}, s::IR.IF_STATEMENT, E::Elements)::Nothing
  local branches::Vector{IR.StatementBranch} =
    IR.StatementBranch[IR.StatementBranch(b.condition, elementAssignments(b.body, E)) for b in s.branches]
  push!(out, IR.IF_STATEMENT(branches, elementAssignments(s.elseBody, E), s.source))
  return nothing
end
elementAssignments!(out::Vector{IR.Statement}, s::IR.Statement, ::Elements)::Nothing = (push!(out, s); nothing)

"""
    wholeTargets(original, scalar, values) -> Statement

The statement `scalar` of an algorithm (`scalarStatements` of `original`) with each target that is an array as a
whole as the reference it was (`s`, not `{s[1], s[2]}`; a loop's iterators at their values), also in a tuple of
targets and in nested statements: the form the frontend's scalarization gives an algorithm, which the passes on
algorithms take (`Passes.tupleAssignElements`: a target that is not a variable is not supported; MSL realFFT's
`(info, Ai, ...) := realFFT(...)`, Xorshift64star's `(r, state) := random(pre(state))`).
"""
function wholeTargets(original::IR.ASSIGNMENT, scalar::IR.ASSIGNMENT, values::Dict{Symbol, Int})::IR.Statement
  local lhs::IR.Expression = scalar.lhs
  if original.lhs isa IR.TUPLE && lhs isa IR.TUPLE && length(original.lhs.elements) == length(lhs.elements)
    lhs = IR.TUPLE(IR.Expression[wholeTarget(o, x, values) for (o, x) in zip(original.lhs.elements, lhs.elements)],
                   lhs.ty)
  else
    lhs = wholeTarget(original.lhs, lhs, values)
  end
  return IR.ASSIGNMENT(lhs, scalar.rhs, scalar.source)
end
"The target `scalar` of `original`: the reference `original` where its scalarized form is its array of elements."
wholeTarget(original::IR.Expression, scalar::IR.Expression, values::Dict{Symbol, Int})::IR.Expression =
  (original isa IR.CREF && scalar isa IR.ARRAY) ? withIterators(original, values) : scalar
wholeTargets(original::IR.IF_STATEMENT, scalar::IR.IF_STATEMENT, values::Dict{Symbol, Int})::IR.Statement =
  IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(x.condition, wholeTargets(o.body, x.body, values))
                                     for (o, x) in zip(original.branches, scalar.branches)],
                  wholeTargets(original.elseBody, scalar.elseBody, values), scalar.source)
wholeTargets(original::IR.FOR_STATEMENT, scalar::IR.FOR_STATEMENT, values::Dict{Symbol, Int})::IR.Statement =
  IR.FOR_STATEMENT(scalar.iterator, wholeTargets(original.body, scalar.body, values), scalar.source)
wholeTargets(original::IR.WHILE_STATEMENT, scalar::IR.WHILE_STATEMENT, values::Dict{Symbol, Int})::IR.Statement =
  IR.WHILE_STATEMENT(scalar.condition, wholeTargets(original.body, scalar.body, values), scalar.source)
wholeTargets(original::IR.WHEN_STATEMENT, scalar::IR.WHEN_STATEMENT, values::Dict{Symbol, Int})::IR.Statement =
  IR.WHEN_STATEMENT(IR.WhenBranch[IR.WhenBranch(x.triggers, x.atInitial, x.atTerminal,
                                                wholeTargets(o.body, x.body, values))
                                  for (o, x) in zip(original.branches, scalar.branches)], scalar.source)
wholeTargets(::IR.Statement, scalar::IR.Statement, ::Dict{Symbol, Int})::IR.Statement = scalar
wholeTargets(original::Vector{IR.Statement}, scalar::Vector{IR.Statement},
             values::Dict{Symbol, Int})::Vector{IR.Statement} =
  IR.Statement[wholeTargets(o, x, values) for (o, x) in zip(original, scalar)]

"A `reinit`'s state by its element variable; another statement (its nested ones too) as it is."
function scalarReinit(s::IR.REINIT, values::Dict{Symbol, Int}, E::Elements)::IR.Statement
  local state = elementReference(IR.CREF(withIteratorCref(s.state, values), IR.T_REAL()), E)
  state isa IR.CREF || throw(NotHandled("a reinit of a whole array ($(s.state.name))"))
  return IR.REINIT(state.cref, s.value, s.source)
end
scalarReinit(s::IR.IF_STATEMENT, values::Dict{Symbol, Int}, E::Elements)::IR.Statement =
  IR.IF_STATEMENT(IR.StatementBranch[IR.StatementBranch(b.condition, IR.Statement[scalarReinit(x, values, E) for x in b.body]) for b in s.branches],
                  IR.Statement[scalarReinit(x, values, E) for x in s.elseBody], s.source)
scalarReinit(s::IR.Statement, ::Dict{Symbol, Int}, ::Elements)::IR.Statement = s

"""
The element equations of equations of the array form and their origins (relative to the equation's own index), by
the equation (its identity), for the next element view of the same model (`scalarizeArrays(model; cache)`): an
entry holds while the arrays its equation reads keep their elements. Splitting arrays (`splitArrays!`) replaces the
equations that read them and keeps the others, whose element equations are then the same (MSL EngineV6 split its
arrays in 28 rounds, each view of 18321 element equations scalarized again: 7.4 s of its 11.6 s solve).
"""
const ScalarCache = IdDict{IR.Equation, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}}

"""
    scalarizeArrays(model; passesFollow = false, cache = nothing) -> Scalarized

`model` with its arrays as their elements (`Scalarized`): its variables (`scalarVariables`), the equations and
initial equations of its continuous partition (`scalarEquations!`). The model is not changed. NotHandled for a
model with several continuous partitions, clocked partitions or structural modes, and for what
`scalarEquations!` does not handle. `passesFollow`: `model` is as lowered and the scalar passes follow (`Elements`).
`cache`: the element equations of earlier views of the model taken and kept (`ScalarCache`); the views share them.
`rows`: a shape table; with it the element equations of a for-equation's regular body are not written (`Scalarized`).
`shared`: the elements and element variables of earlier views of the model in one reduction (`ElementCache`).
"""
function scalarizeArrays(model::IR.Model; passesFollow::Bool = false,
                         cache::Union{Nothing, ScalarCache} = nothing,
                         rows::Union{Nothing, EquationShapes} = nothing,
                         shared::Union{Nothing, ElementCache} = nothing)::Scalarized
  (length(model.continuous) == 1 && isempty(model.clocked) && isempty(model.modes)) ||
    throw(NotHandled("arrays in a model of several partitions or structural modes"))
  local E::Elements = elements(model.variables; passesFollow, rows, shared)
  local (partition::IR.Partition, origins::Vector{EquationOrigin}, starts::Vector{Int}) = scalarPartition(model.continuous[1], E, cache)
  local scalar::IR.Model = IR.Model(model.name, scalarVariables(model.variables, E), IR.Partition[partition], model.clocked,
                                    model.baseClocks, model.functions, model.initialMode, model.modes, model.transitions,
                                    model.frontendModel)
  return scalarized(scalar, origins, E, copy(model.continuous[1].equations), starts, cache)
end

"""
    scalarPartition(p, E, cache) -> (partition, origins, starts)

The partition `p` with its equations and initial equations as their elements (`scalarEquationsOf!`) and its array
unknowns as their elements (`E`), the origins of its element equations, and the place of the first element equation
of each of its equations.
"""
function scalarPartition(p::IR.Partition, E::Elements,
                         cache::Union{Nothing, ScalarCache})::Tuple{IR.Partition, Vector{EquationOrigin}, Vector{Int}}
  local equations::Vector{IR.Equation} = IR.Equation[]
  local origins::Vector{EquationOrigin} = EquationOrigin[]
  local starts::Vector{Int} = Vector{Int}(undef, length(p.equations))
  #= room for the rows (`rowsHint`) =#
  local rows::Int = 0
  for eq in p.equations
    local known::Union{Nothing, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}} = cache === nothing ? nothing : get(cache, eq, nothing)
    rows += known === nothing ? rowsHint(eq, E) : length(known[1])
  end
  sizehint!(equations, rows)
  sizehint!(origins, rows)
  for (i, eq) in enumerate(p.equations)
    starts[i] = length(equations) + 1
    scalarEquationsOf!(equations, origins, eq, i, E, cache)
  end
  local initialEquations::Vector{IR.Equation} = IR.Equation[]
  local initialOrigins::Vector{EquationOrigin} = EquationOrigin[]
  local W::Elements = written(E)
  for (i, eq) in enumerate(p.initialEquations)
    scalarEquationsOf!(initialEquations, initialOrigins, eq, i, W, cache)
  end
  local unknowns::Vector{Symbol} = Symbol[]
  sizehint!(unknowns, length(p.unknowns))
  for n::Symbol in p.unknowns
    local own::Union{Nothing, Vector{Symbol}} = get(E.elements, n, nothing)
    own === nothing ? push!(unknowns, n) : append!(unknowns, own)
  end
  return (IR.Partition(p.index, p.association, unknowns, equations, initialEquations), origins, starts)
end

"""
    scalarizeModel(model) -> IR.Model

`model` as lowered with its arrays as their elements, for the scalar passes (`scalarizeArrays` with `passesFollow`)
in every part of it: its continuous and clocked partitions, and each structural mode with its own variables. The
backend's scalarization (`backendScalarizedModel`) of a model the array form does not take. The model is not
changed.
"""
function scalarizeModel(model::IR.Model)::IR.Model
  local E::Elements = elements(model.variables; passesFollow = true)
  return IR.Model(model.name, scalarVariables(model.variables, E),
                  IR.Partition[first(scalarPartition(p, E, nothing)) for p in model.continuous],
                  IR.Partition[first(scalarPartition(p, E, nothing)) for p in model.clocked], model.baseClocks,
                  model.functions, model.initialMode, IR.StructuralMode[scalarMode(m) for m in model.modes],
                  model.transitions, model.frontendModel)
end

"""
    scalarizeModes(model) -> IR.Model

`model` with each structural mode's variables and system as their elements (`scalarMode`), its other parts as they
are: the frontend's scalarization (the ModelingToolkit route, `omjlirModel`) leaves a mode's variables arrays and
their equations the elements' (`der(a.x[2]) = -a.x[2]` of `Real a.x[2]`), which the scalar code read as undefined
names. The model is not changed.
"""
scalarizeModes(model::IR.Model)::IR.Model =
  IR.Model(model.name, model.variables, model.continuous, model.clocked, model.baseClocks, model.functions,
           model.initialMode, IR.StructuralMode[scalarMode(m) for m in model.modes], model.transitions, model.frontendModel)

"The structural mode `m` with its variables and its system as their elements (`scalarizeModel`)."
function scalarMode(m::IR.StructuralMode)::IR.StructuralMode
  local E::Elements = elements(m.variables; passesFollow = true)
  return IR.StructuralMode(m.name, scalarVariables(m.variables, E), first(scalarPartition(m.system, E, nothing)))
end

"""
    scalarEquationsOf!(out, origins, eq, i, E, cache)

The element equations of the `i`-th equation `eq` (`scalarEquations!`) onto `out` and their origins onto `origins`;
taken from `cache` where it has them (`ScalarCache`), else put there.
"""
function scalarEquationsOf!(out::Vector{IR.Equation}, origins::Vector{EquationOrigin}, @nospecialize(eq::IR.Equation), i::Int, E::Elements,
                            cache::Union{Nothing, ScalarCache})::Nothing
  if cache === nothing
    scalarEquations!(out, origins, eq, EquationOrigin(i), NO_ITERATORS, E)
    return nothing
  end
  local entry::Union{Nothing, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}} = get(cache, eq, nothing)
  #= a view that writes every row (no `E.rows`) takes no kept rows another view left unwritten: its readers have no
     shape table to read them by (MSL Spice3's Oscillator: the view after `dropFunctionZeroTerms!` is written, a split
     then took the first view's rows from the cache, and `functionDefinedValues` met an unwritten one) =#
  if entry !== nothing && E.rows === nothing && !allWritten(entry[1])
    scalarEquations!(out, origins, eq, EquationOrigin(i), NO_ITERATORS, E)
    return nothing
  end
  if entry === nothing
    local mine::Vector{IR.Equation} = IR.Equation[]
    local where::Vector{EquationOrigin} = EquationOrigin[]
    local hint::Int = rowsHint(eq, E)
    sizehint!(mine, hint)
    sizehint!(where, hint)
    scalarEquations!(mine, where, eq, EquationOrigin(i), NO_ITERATORS, E)
    entry = cache[eq] = (mine, where)
  end
  append!(out, entry[1])
  #= the origins as kept where the equation is the `i`-th as it was then (no object a row a view) =#
  local own::Vector{EquationOrigin} = entry[2]
  local n::Int = length(origins)
  resize!(origins, n + length(own))
  for (k::Int, o::EquationOrigin) in enumerate(own)
    origins[n + k] = o.equation == i ? o : EquationOrigin(i, o.path, o.iteration, o.element)
  end
  return nothing
end

"""
The number of element equations of `eq` as far as it is told without unrolling it, for size hints: a for-equation
over a range known outside it (`iterationRange`) by its bodies', another equation 1.
"""
function rowsHint(@nospecialize(eq::IR.Equation), E::Elements)::Int
  eq isa IR.FOR_EQUATION || return 1
  local range::Union{Nothing, StepRange{Int, Int}} = iterationRange(eq.iterator.range, NO_ITERATORS, E)
  local inner::Int = 0
  for body::IR.Equation in eq.body
    inner += rowsHint(body, E)
  end
  return (range === nothing ? 1 : length(range)) * inner
end

#= Rows not written: the element equations of a for-equation's regular body =#

"""
    lazyBody(eq, values, E) -> Union{Nothing, LazyBody}

The body `eq` of a for-equation (at the iterators of `values`) as one whose element equations need not be written
(`LazyBody`), kept in `E.lazy`: a scalar Real equation of plain sides (`isPlain`) whose references are each the same at
every iteration (no subscript, or literal ones, and one element variable: its name `fixed`) or into an array of `E` by
as many index subscripts as it has dimensions. `nothing` for another (an iterator read as a value, a whole array or a
record, a slice).
"""
function lazyBody(eq::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, LazyBody}
  #= asked at every iteration: one lookup for a body that is one =#
  local known::Union{Nothing, LazyBody} = get(E.lazy, eq, nothing)
  (known !== nothing || haskey(E.lazy, eq)) && return known
  local made::Union{Nothing, LazyBody} = regularBody(eq, values, E)
  made === nothing && (made = renamedBody(eq, values, E))
  E.lazy[eq] = made
  return made
end

"""
    renamedBody(eq, values, E) -> Union{Nothing, LazyBody}

The body `eq` of a for-equation that is not regular as one whose iterations are one another renamed (`RenamedRows`):
a scalar Real equation with naming iterators (`namingIterators`). `nothing` for another.
"""
function renamedBody(eq::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, LazyBody}
  (eq.ty isa IR.T_REAL && !(eq.lhs isa IR.TUPLE) && !E.passesFollow) || return nothing
  local naming::Vector{Symbol} = namingIterators(eq, values)
  isempty(naming) && return nothing
  local others::Vector{Symbol} = sort!(Symbol[n for n in keys(values) if !(n in naming)])
  return LazyBody(eq, (eq.ty, eq.source, unlinked(eq.attributes)), Symbol[], Symbol[], Vector{Int}[], Vector{IR.Expression}[],
                  Dict{Vector{Int}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}(), nothing, false, naming, others,
                  Dict{Vector{Int}, Union{Nothing, RenamedRows}}(), Dict{Vector{Int}, RowLearning}(), true)
end

"""
    namingIterators(eq, values) -> Vector{Symbol}

The iterators (of `values`) that the equation `eq` reads only as the subscript of a reference, alone (`x[i]`,
`c[i].r`; not `x[i + 1]`, not as a value): they name elements, and the scalarization of `eq` at two of their values
is the same up to those names. Sorted.
"""
function namingIterators(eq::IR.SCALAR_EQUATION, values::Dict{Symbol, Int})::Vector{Symbol}
  local read::Dict{Symbol, Int} = Dict{Symbol, Int}()
  local alone::Dict{Symbol, Int} = Dict{Symbol, Int}()
  local iterator::Function = (@nospecialize(x::IR.Expression)) ->
    (x isa IR.CREF && length(x.cref.parts) == 1 && !IR.hasSubscripts(x.cref) && haskey(values, x.cref.name)) ? x.cref.name : nothing
  local visit::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return nothing
    local own::Union{Nothing, Symbol} = iterator(x)
    own === nothing || (read[own] = get(read, own, 0) + 1)
    for p::IR.CrefPart in x.cref.parts, sub::IR.Subscript in p.subscripts
      sub isa IR.INDEX || continue
      local by::Union{Nothing, Symbol} = iterator(sub.exp)
      by === nothing || (alone[by] = get(alone, by, 0) + 1)
    end
    return nothing
  end
  IR.foreachExp(visit, eq.lhs)
  IR.foreachExp(visit, eq.rhs)
  return sort!(Symbol[n for (n, k) in alone if get(read, n, 0) == k])
end

"`lazyBody` of `eq`, made."
function regularBody(eq::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, LazyBody}
  (eq.ty isa IR.T_REAL && !(eq.lhs isa IR.TUPLE) && !E.passesFollow && plainSides(eq, E) == (true, true)) || return nothing
  local fixed::Vector{Symbol} = Symbol[]
  local arrays::Vector{Symbol} = Symbol[]
  local sizes::Vector{Vector{Int}} = Vector{Int}[]
  local subscripts::Vector{Vector{IR.Expression}} = Vector{IR.Expression}[]
  local regular::Base.RefValue{Bool} = Ref(true)
  #= a reference the same at every iteration: its element variable's name =#
  local same = (x::IR.CREF) -> begin
    local mapped::IR.Expression = elementReference(x, E)
    mapped isa IR.CREF ? push!(fixed, mapped.cref.name) : (regular[] = false)
    nothing
  end
  local reference = (x::IR.Expression) -> begin
    x isa IR.CREF || return (x, true)
    regular[] || return (x, false)
    local subs::Vector{IR.Subscript} = allSubscripts(x.cref)
    if isempty(subs)
      (length(x.cref.parts) == 1 && haskey(values, x.cref.name)) ? (regular[] = false) : same(x)
      return (x, false)
    end
    local array::Symbol = arrayNameOf(x.cref, E)
    local dims::Union{Nothing, Vector{Int}} = get(E.sizes, array, nothing)
    if dims === nothing
      IR.literalIndices(subs) === nothing ? (regular[] = false) : same(x)
    elseif length(subs) == length(dims) && all(s::IR.Subscript -> s isa IR.INDEX, subs)
      push!(arrays, array)
      push!(sizes, dims)
      push!(subscripts, IR.Expression[(s::IR.INDEX).exp for s in subs])
    else
      regular[] = false
    end
    return (x, false)
  end
  IR.mapExpTopDown(reference, eq.lhs)
  IR.mapExpTopDown(reference, eq.rhs)
  regular[] || return nothing
  return LazyBody(eq, (eq.ty, eq.source, unlinked(eq.attributes)), fixed, arrays, sizes, subscripts,
                  Dict{Vector{Int}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}(), nothing,
                  true, Symbol[], Symbol[], Dict{Vector{Int}, Union{Nothing, RenamedRows}}(), Dict{Vector{Int}, RowLearning}(), false)
end

"The position (row-major, from 1) of the element the `t`-th array reference of `lazy` reads at `values`; 0 where a subscript has no value there or is outside its dimension."
function lazyElement(lazy::LazyBody, t::Int, values::IteratorValues)::Int
  local dims::Vector{Int} = lazy.sizes[t]
  local k::Int = 0
  for (d::Int, e::IR.Expression) in enumerate(lazy.subscripts[t])
    local i::Union{Nothing, Int} = iteratorIndex(e, values)
    (i === nothing || !(1 <= i <= dims[d])) && return 0
    k = k * dims[d] + (i - 1)
  end
  return k + 1
end

"Whether every array reference of `lazy` reads an element at `values` (`lazyElement`): the row can stay unwritten."
function lazyResolves(lazy::LazyBody, values::IteratorValues)::Bool
  for t::Int in eachindex(lazy.arrays)
    lazyElement(lazy, t, values) == 0 && return false
  end
  return true
end

"The names of the references of `lazy` at `values`: the fixed ones, then each array reference's element."
function lazyNames(lazy::LazyBody, values::IteratorValues, E::Elements)::Vector{Symbol}
  local n::Int = length(lazy.fixed)
  local names::Vector{Symbol} = Vector{Symbol}(undef, n + length(lazy.arrays))
  copyto!(names, lazy.fixed)
  for t::Int in eachindex(lazy.arrays)
    names[n + t] = E.elements[lazy.arrays[t]][lazyElement(lazy, t, values)]
  end
  return names
end

"""
    knownPattern(classes, names) -> Union{Nothing, Vector{Int}}

The key of `classes` (`LazyBody.classes`) that is the pattern of equal names among `names` (each name's first
position), without making it: `nothing` where none is.
"""
function knownPattern(classes::Dict{Vector{Int}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}},
                      names::Vector{Symbol})::Union{Nothing, Vector{Int}}
  for pattern::Vector{Int} in keys(classes)
    isPatternOf(pattern, names) && return pattern
  end
  return nothing
end

"Whether `pattern` gives the first position of each name of `names` among them."
function isPatternOf(pattern::Vector{Int}, names::Vector{Symbol})::Bool
  length(pattern) == length(names) || return false
  for k::Int in eachindex(names)
    local first::Int = k
    for m::Int in 1:(k - 1)
      names[m] === names[k] && (first = m; break)
    end
    pattern[k] == first || return false
  end
  return true
end

"Whether `positions` is `1:length(positions)`."
function isIdentity(positions::Vector{Int})::Bool
  for k::Int in eachindex(positions)
    positions[k] == k || return false
  end
  return true
end

"The values of the iterators `names` at `values`."
iteratorValues(names::Vector{Symbol}, values::IteratorValues)::Vector{Int} = Int[iteratorValue(values, n)::Int for n in names]

"""
    renamedPosition(rows, p, values, E) -> Int

The position (row-major, from 1) in its array of the `p`-th reference of `rows` at the naming iterators' `values`:
its indices at the first iteration with each naming iterator's dimensions at its value; 0 where one is outside its
dimension.
"""
function renamedPosition(rows::RenamedRows, p::Int, values::Vector{Int}, E::Elements)::Int
  local sizes::Vector{Int} = E.sizes[rows.arrays[p]]
  local index::Vector{Int} = rows.indices[p]
  local k::Int = 0
  for d::Int in eachindex(index)
    local i::Int = index[d]
    for (c::Int, v::Int) in enumerate(values)
      d in rows.dims[c][p] && (i = v)
    end
    (1 <= i <= sizes[d]) || return 0
    k = k * sizes[d] + (i - 1)
  end
  return k + 1
end

"The array of no reference: one that is the same at every iteration (`RenamedRows.arrays`)."
const NO_ARRAY = Symbol("")

"Whether the iteration `values` of the body `lazy` (not regular) is one written before, renamed: its place can stay unwritten."
function renamedResolves(lazy::LazyBody, values::IteratorValues, E::Elements)::Bool
  local rows::Union{Nothing, RenamedRows} = get(lazy.renamed, iteratorValues(lazy.others, values), nothing)
  rows === nothing && return false
  local at::Vector{Int} = iteratorValues(lazy.naming, values)
  for p::Int in eachindex(rows.names)
    rows.arrays[p] === NO_ARRAY && continue
    renamedPosition(rows, p, at, E) == 0 && return false
  end
  return true
end

"The references of the iteration `values` of the body `lazy` (not regular), of its `RenamedRows`."
function renamedNames(lazy::LazyBody, values::IteratorValues, E::Elements)::Tuple{RenamedRows, Vector{Symbol}}
  local rows::RenamedRows = lazy.renamed[iteratorValues(lazy.others, values)]::RenamedRows
  local at::Vector{Int} = iteratorValues(lazy.naming, values)
  local names::Vector{Symbol} = Vector{Symbol}(undef, length(rows.names))
  for p::Int in eachindex(names)
    if rows.arrays[p] !== NO_ARRAY
      names[p] = E.elements[rows.arrays[p]][renamedPosition(rows, p, at, E)]
    elseif rows.crefs[p] !== nothing && any(c::Int -> !isempty(rows.parts[c][p]) && at[c] != rows.values[c], eachindex(at))
      names[p] = renamedReference(rows.crefs[p]::IR.ComponentRef, Vector{Tuple{Int, Int}}[rows.parts[c][p] for c in eachindex(at)], at).name
    else
      names[p] = rows.names[p]
    end
  end
  return (rows, names)
end

"""
    renamedReference(cref, parts, values) -> IR.ComponentRef

The reference `cref` with, per naming iterator, the parts of it that iterator names (`parts`: a part and a subscript's
place, 0 for the member of rolled components the part is) at the iterator's value of `values`.
"""
function renamedReference(cref::IR.ComponentRef, parts::Vector{Vector{Tuple{Int, Int}}}, values::Vector{Int})::IR.ComponentRef
  local made::Vector{IR.CrefPart} = copy(cref.parts)
  for (c::Int, v::Int) in enumerate(values), (k::Int, m::Int) in parts[c]
    local part::IR.CrefPart = made[k]
    if m == 0
      local member::IR.T_MEMBER = part.ty::IR.T_MEMBER
      made[k] = IR.CrefPart(member.group, IR.Subscript[IR.INDEX(IR.INTEGER(v))], member.components)
    else
      local subscripts::Vector{IR.Subscript} = copy(part.subscripts)
      subscripts[m] = integerSubscript(v)
      made[k] = IR.CrefPart(part.name, subscripts, part.ty)
    end
  end
  return IR.ComponentRef(made)
end

"""
    namedParts(a, b, from, to) -> Union{Nothing, Vector{Tuple{Int, Int}}}

The parts by which the reference `b` differs from `a`, where they differ only in what an iterator at `from` (in `a`)
and `to` (in `b`) names: a part that is the member `from` of rolled components in `a` and the member `to` in `b`
(the part, 0), a literal subscript `from` in `a` and `to` in `b` (the part, its place). `nothing` for another
difference.
"""
function namedParts(a::IR.ComponentRef, b::IR.ComponentRef, from::Int, to::Int)::Union{Nothing, Vector{Tuple{Int, Int}}}
  length(a.parts) == length(b.parts) || return nothing
  local changes::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[]
  for (k::Int, (p::IR.CrefPart, q::IR.CrefPart)) in enumerate(zip(a.parts, b.parts))
    sameCrefPart(p, q) && continue
    local (pt::IR.ModelicaType, qt::IR.ModelicaType) = (p.ty, q.ty)
    if pt isa IR.T_MEMBER && qt isa IR.T_MEMBER
      (pt.group === qt.group && pt.components == qt.components && pt.index == from && qt.index == to &&
       isempty(p.subscripts) && isempty(q.subscripts)) || return nothing
      push!(changes, (k, 0))
    elseif p.name === q.name && pt == qt && length(p.subscripts) == length(q.subscripts)
      for (m::Int, (x::IR.Subscript, y::IR.Subscript)) in enumerate(zip(p.subscripts, q.subscripts))
        x == y && continue
        (IR.literalIndex(x) == from && IR.literalIndex(y) == to) || return nothing
        push!(changes, (k, m))
      end
    else
      return nothing
    end
  end
  return changes
end

"""
    learnRenaming!(lazy, made, values, E) -> Nothing

The element equation `made` of the body `lazy` (not regular) at the iteration `values`, just written, taken for its
`RenamedRows`: the first of the iterations with the other iterators' values there; or one that differs from that in
one naming iterator alone, which tells the dimensions that iterator indexes (the same shape, each reference in the
same array, its indices changed from the first's value to this one's and nowhere else). With every naming iterator
told, the later iterations stay unwritten; where one does not fit, they are all written.
"""
function learnRenaming!(lazy::LazyBody, made::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, E::Elements)::Nothing
  local key::Vector{Int} = iteratorValues(lazy.others, values)
  haskey(lazy.renamed, key) && return nothing
  local shape::Union{Nothing, EquationShape} = shapeOf!(E.rows::EquationShapes, made)
  if shape === nothing
    lazy.renamed[key] = nothing
    return nothing
  end
  local at::Vector{Int} = iteratorValues(lazy.naming, values)
  local learning::Union{Nothing, RowLearning} = get(lazy.learning, key, nothing)
  if learning === nothing
    local arrays::Vector{Symbol} = Symbol[first(get(E.array, n, (NO_ARRAY, 0))) for n in shape.names]
    local indices::Vector{Vector{Int}} = Vector{Int}[haskey(E.array, n) ? elementIndexOf(E, n) : Int[] for n in shape.names]
    #= the references that are no elements, by their nodes in the equation (one node each, else not told) =#
    local nodes::Union{Nothing, Vector{IR.Expression}} = ownReferences(made, shape.names)
    local crefs::Vector{Union{Nothing, IR.ComponentRef}} =
      Union{Nothing, IR.ComponentRef}[(nodes === nothing || arrays[p] !== NO_ARRAY) ? nothing : (nodes[p]::IR.CREF).cref
                                      for p in eachindex(shape.names)]
    lazy.learning[key] = RowLearning(shape, at, arrays, indices, Vector{Vector{Int}}[Vector{Int}[] for _ in lazy.naming],
                                     crefs, Vector{Vector{Tuple{Int, Int}}}[Vector{Tuple{Int, Int}}[] for _ in lazy.naming],
                                     falses(length(lazy.naming)))
    return nothing
  end
  #= an iteration that differs from the first in one naming iterator alone, not told yet =#
  local differing::Vector{Int} = Int[c for c in eachindex(at) if at[c] != learning.values[c]]
  (length(differing) == 1 && !learning.sampled[differing[1]]) || return nothing
  local c::Int = differing[1]
  local fits::Bool = shape.class === learning.shape.class && length(shape.names) == length(learning.shape.names)
  local dims::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, length(shape.names))
  local parts::Vector{Vector{Tuple{Int, Int}}} = Vector{Vector{Tuple{Int, Int}}}(undef, length(shape.names))
  local sampleNodes::Union{Nothing, Vector{IR.Expression}} = fits ? ownReferences(made, shape.names) : nothing
  if fits
    for (p::Int, n::Symbol) in enumerate(shape.names)
      parts[p] = Tuple{Int, Int}[]
      if learning.arrays[p] === NO_ARRAY
        dims[p] = Int[]
        if n !== learning.shape.names[p]
          #= a reference that is no element, named by the iterator in its parts =#
          local templateCref::Union{Nothing, IR.ComponentRef} = learning.crefs[p]
          local changes::Union{Nothing, Vector{Tuple{Int, Int}}} =
            (templateCref === nothing || sampleNodes === nothing) ? nothing :
            namedParts(templateCref, (sampleNodes[p]::IR.CREF).cref, learning.values[c], at[c])
          fits = changes !== nothing && !isempty(changes)
          fits && (parts[p] = changes::Vector{Tuple{Int, Int}})
        end
      else
        local index::Vector{Int} = learning.indices[p]
        local (array::Symbol, j::Int) = get(E.array, n, (NO_ARRAY, 0))
        local mine::Vector{Int} = j == 0 ? Int[] : E.arrays[array].indices[j]
        fits = array === learning.arrays[p] && length(mine) == length(index)
        local changed::Vector{Int} = fits ? Int[d for d in eachindex(index) if mine[d] != index[d]] : Int[]
        fits = fits && all(d::Int -> index[d] == learning.values[c] && mine[d] == at[c], changed)
        dims[p] = changed
      end
      fits || break
    end
  end
  if !fits
    lazy.renamed[key] = nothing
    delete!(lazy.learning, key)
    return nothing
  end
  learning.dims[c] = dims
  learning.parts[c] = parts
  learning.sampled[c] = true
  if all(learning.sampled)
    lazy.renamed[key] = RenamedRows(learning.shape.class, learning.shape.names, learning.values, learning.arrays,
                                    learning.indices, learning.dims, learning.crefs, learning.parts)
    delete!(lazy.learning, key)
    #= the iteration told from must come out as written: else the rows are written =#
    local (_, again::Vector{Symbol}) = renamedNames(lazy, values, E)
    again == shape.names || (lazy.renamed[key] = nothing)
  end
  return nothing
end

"""
    specializedRenaming(lazy, values, E) -> Union{Nothing, RenamedRows}

The renaming (`RenamedRows`) of the iterations of the body of `lazy` (not regular) with the other iterators' values of
`values`, from the body alone: the body with only those values put in (`scalarExpression`) is a regular body
(`regularBody`) whose array references are subscripted by the naming iterators, each alone or not at all; its row at
`values` gives the class and names (`bodyClass!`), each array reference's subscripts the dimensions each naming
iterator indexes. What `learnRenaming!` finds from written rows, none written. `nothing` where the specialized body is
not regular (a record passed whole, a reference of rolled components a folding subscripts further), or two of its
references are into one array: those learned. `crefs` and `parts` empty: no reference that is no element is renamed.
"""
function specializedRenaming(lazy::LazyBody, values::Dict{Symbol, Int}, E::Elements)::Union{Nothing, RenamedRows}
  local others::Dict{Symbol, Int} = Dict{Symbol, Int}(n => values[n] for n in lazy.others)
  local b::IR.SCALAR_EQUATION = lazy.body
  local specialized::IR.SCALAR_EQUATION =
    IR.SCALAR_EQUATION(scalarExpression(b.lhs, others, E), scalarExpression(b.rhs, others, E), b.ty, b.source, b.attributes)
  local regular::Union{Nothing, LazyBody} = regularBody(specialized, values, E)
  (regular === nothing || !lazyResolves(regular, values)) && return nothing
  local names::Vector{Symbol} = lazyNames(regular, values, E)
  local found::Union{Nothing, Tuple{ShapeClass, Vector{Int}}} = bodyClass!(E.rows::EquationShapes, regular, values, names, E)
  found === nothing && return nothing
  local (class::ShapeClass, slots::Vector{Int}) = found
  local m::Int = length(class.names)
  local own::Vector{Symbol} = Vector{Symbol}(undef, m)
  #= each place assigned where its class position is met (`seen`), none read before; all met, or none kept =#
  local arrays::Vector{Symbol} = Vector{Symbol}(undef, m)
  local indices::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, m)
  local dims::Vector{Vector{Vector{Int}}} = Vector{Vector{Int}}[Vector{Vector{Int}}(undef, m) for _ in lazy.naming]
  local crefs::Vector{Union{Nothing, IR.ComponentRef}} = Vector{Union{Nothing, IR.ComponentRef}}(nothing, m)
  local parts::Vector{Vector{Vector{Tuple{Int, Int}}}} =
    Vector{Vector{Tuple{Int, Int}}}[Vector{Tuple{Int, Int}}[Tuple{Int, Int}[] for _ in 1:m] for _ in lazy.naming]
  local nFixed::Int = length(regular.fixed)
  #= two references into one array (one fixed) may name one element at some iteration and not at another: learned =#
  for (t::Int, a::Symbol) in enumerate(regular.arrays)
    any(u::Int -> regular.arrays[u] === a, (t + 1):length(regular.arrays)) && return nothing
    any(n::Symbol -> haskey(E.array, n) && E.array[n][1] === a, regular.fixed) && return nothing
  end
  #= each class position by the first reference at it; another at the same position must name it the same way =#
  local seen::BitVector = falses(m)
  for (k::Int, p::Int) in enumerate(slots)
    local n::Symbol = names[k]
    local (array::Symbol, j::Int) = get(E.array, n, (NO_ARRAY, 0))
    local index::Vector{Int} = j == 0 ? Int[] : E.arrays[array].indices[j]
    local named::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in lazy.naming]
    if k > nFixed
      local subscripts::Vector{IR.Expression} = regular.subscripts[k - nFixed]
      for (c::Int, it::Symbol) in enumerate(lazy.naming), (d::Int, e::IR.Expression) in enumerate(subscripts)
        (e isa IR.CREF && length(e.cref.parts) == 1 && !IR.hasSubscripts(e.cref) && e.cref.name === it) && push!(named[c], d)
      end
    end
    if seen[p]
      (arrays[p] === array && all(c::Int -> dims[c][p] == named[c], eachindex(named))) || return nothing
      continue
    end
    seen[p] = true
    own[p] = n
    arrays[p] = array
    indices[p] = index
    for c::Int in eachindex(named)
      dims[c][p] = named[c]
    end
  end
  all(seen) || return nothing
  return RenamedRows(class, own, iteratorValues(lazy.naming, values), arrays, indices, dims, crefs, parts)
end

"Whether the `j`-th element equation of `view` is not written (`Elements.rows`)."
isLazyRow(view::Scalarized, j::Int)::Bool = !isassigned(view.model.continuous[1].equations, j)

"The body the unwritten `j`-th element equation of `view` is of, and its iteration's values."
function lazyRow(view::Scalarized, j::Int)::Tuple{LazyBody, IterationValues}
  local origin::EquationOrigin = view.origins[j]
  local body::IR.Equation = bodyAlong(view.sources[origin.equation]::IR.FOR_EQUATION, origin.path)
  #= a view made of another's element equations (`ScalarCache`) has not met the body yet =#
  local known::Union{Nothing, LazyBody} = get(view.elements.lazy, body, nothing)
  if known === nothing || known.iterators === nothing
    local iterators::Vector{Symbol} = last(bodyAt(view.sources[origin.equation]::IR.FOR_EQUATION, origin.path))
    known === nothing &&
      (known = lazyBody(body::IR.SCALAR_EQUATION, Dict{Symbol, Int}(zip(iterators, origin.iteration)), view.elements)::LazyBody)
    known.iterators === nothing && (known.iterators = iterators)
  end
  local lazy::LazyBody = known::LazyBody
  return (lazy, IterationValues(lazy.iterators::Vector{Symbol}, origin.iteration))
end

"The body equation of `eq` at `path` (in nested for-equations), as `bodyAt` finds it, without its iterators."
function bodyAlong(eq::IR.FOR_EQUATION, path::Vector{Int})::IR.Equation
  local current::IR.Equation = eq.body[path[1]]
  for k::Int in 2:length(path)
    current isa IR.FOR_EQUATION || throw(NotHandled("an equation path through a $(nameof(typeof(current)))"))
    current = (current::IR.FOR_EQUATION).body[path[k]]
  end
  return current
end

"""
    elementEquation!(view, j) -> IR.Equation

The `j`-th element equation of `view`; one not written yet (`isLazyRow`) is written, as `scalarEquations!` writes it
(`elementEquation`), and kept.
"""
function elementEquation!(view::Scalarized, j::Int)::IR.Equation
  local equations::Vector{IR.Equation} = view.model.continuous[1].equations
  isassigned(equations, j) && return equations[j]
  #= the one another view of the same element equations wrote (`ScalarCache`), else made and kept there too =#
  local i::Int = view.origins[j].equation
  local shared::Union{Nothing, Tuple{Vector{IR.Equation}, Vector{EquationOrigin}}} =
    view.cache === nothing ? nothing : get(view.cache, view.sources[i], nothing)
  local k::Int = j - view.starts[i] + 1
  if shared !== nothing && isassigned(shared[1], k)
    equations[j] = shared[1][k]
    return equations[j]
  end
  local made::IR.SCALAR_EQUATION = elementEquation(view, j)
  equations[j] = made
  shared === nothing || (shared[1][k] = made)
  return made
end

"The `j`-th of `equations`, an unwritten one of `view`, written and kept: the view's own shared with the views of its element equations (`elementEquation!`)."
function keptRow!(shapes::EquationShapes, view::Scalarized, equations::Vector{IR.Equation}, j::Int)::IR.Equation
  equations === view.model.continuous[1].equations && return elementEquation!(view, j)
  equations[j] = writtenRow(shapes, view, j)
  return equations[j]
end

"The unwritten `j`-th element equation of `view`, made of its body at its iteration: a new equation."
function elementEquation(view::Scalarized, j::Int)::IR.SCALAR_EQUATION
  local (lazy::LazyBody, at::IterationValues) = lazyRow(view, j)
  return bodyRow(lazy.body, Dict{Symbol, Int}(zip(at.names, at.values)), view.elements)
end

"The element equation of the for-equation body `eq` at the iterators' `values`, as `scalarEquations!` writes it."
function bodyRow(eq::IR.SCALAR_EQUATION, values::Dict{Symbol, Int}, E::Elements)::IR.SCALAR_EQUATION
  local (plainLhs::Bool, plainRhs::Bool) = plainSides(eq, E)
  local lhs::IR.Expression = withoutEmptyTargets(equationExpression(eq.lhs, values, E; plain = plainLhs))
  return IR.SCALAR_EQUATION(lhs, equationExpression(eq.rhs, values, E; plain = plainRhs), eq.ty, eq.source, unlinked(eq.attributes))
end

"""
    rowOfBody(eq, origin, E) -> SCALAR_EQUATION

The element equation of the for-equation `eq` at `origin` (its body's path and iteration), an unwritten one: its body
at its iteration (`bodyRow`).
"""
function rowOfBody(eq::IR.FOR_EQUATION, origin::EquationOrigin, E::Elements)::IR.SCALAR_EQUATION
  local (body::IR.Equation, iterators::Vector{Symbol}) = bodyAt(eq, origin.path)
  return bodyRow(body::IR.SCALAR_EQUATION, Dict{Symbol, Int}(zip(iterators, origin.iteration)), E)
end

"`view` with every element equation written (`elementEquation!`): as a view without a shape table (`Elements.rows`)."
function materialize!(view::Scalarized)::Scalarized
  for j::Int in eachindex(view.model.continuous[1].equations)
    elementEquation!(view, j)
  end
  return view
end

"""
    rowShape!(shapes, view, j) -> Union{Nothing, EquationShape}

The shape of the `j`-th element equation of `view` (`shapeOf!`: `nothing` for a written one without), of an unwritten one without writing it, kept
(`Scalarized.rowShapes`): its body's references at its iteration (`lazyNames`) give the pattern of equal names among
them; the first row of a pattern is written and its shape taken, with each reference's position among the shape's
names; another row of the pattern is that equation with its references renamed, so it has the shape's class and its
own names at those positions (its `lhs`, `rhs` the class's first equation's: it has none of its own). A pattern
whose written equation does not name exactly the body's references writes its rows.
"""
function rowShape!(shapes::EquationShapes, view::Scalarized, j::Int)::Union{Nothing, EquationShape}
  isLazyRow(view, j) || return shapeOf!(shapes, view.model.continuous[1].equations[j])
  isassigned(view.rowShapes, j) && return view.rowShapes[j]
  local (lazy::LazyBody, at::IterationValues) = lazyRow(view, j)
  if !lazy.regular
    #= an iteration written before, renamed (`RenamedRows`) =#
    local (rows::RenamedRows, renamed::Vector{Symbol}) = renamedNames(lazy, at, view.elements)
    view.rowShapes[j] = EquationShape(rows.class, renamed, rows.class.lhs, rows.class.rhs)
    return view.rowShapes[j]
  end
  local names::Vector{Symbol} = lazyNames(lazy, at, view.elements)
  #= the pattern met before, found without making its key (a key a row) =#
  local pattern::Union{Nothing, Vector{Int}} = knownPattern(lazy.classes, names)
  if pattern === nothing
    pattern = Int[something(findfirst(==(n), names)) for n in names]
    lazy.classes[pattern] = bodyClass!(shapes, lazy, Dict{Symbol, Int}(zip(at.names, at.values)), names, view.elements)
  end
  local found::Union{Nothing, Tuple{ShapeClass, Vector{Int}}} = lazy.classes[pattern]
  found === nothing && return shapeOf!(shapes, elementEquation!(view, j))::EquationShape
  local (class::ShapeClass, positions::Vector{Int}) = found
  #= the names in the class's order: those of the row where its references are the class's, in order =#
  local own::Vector{Symbol} = names
  if !(length(positions) == length(class.names) && isIdentity(positions))
    own = Vector{Symbol}(undef, length(class.names))
    for (k::Int, n::Symbol) in enumerate(names)
      own[positions[k]] = n
    end
  end
  local shape::EquationShape = EquationShape(class, own, class.lhs, class.rhs)
  view.rowShapes[j] = shape
  return shape
end

"""
    bodyClass!(shapes, lazy, values, names, E) -> Union{Nothing, Tuple{ShapeClass, Vector{Int}}}

The class of the rows of the regular body of `lazy` of the pattern of its references' names `names` at the
iterators' `values` (`lazyNames`), and each reference's position among the class's names: found without the row
(`IR.mappedShapeHash`, `IR.mappedSameShape` with the body's references mapped, `BodyReferences`); a new class made of
the row's sides (`bodyRow`), the row not kept. `nothing` where the row's names are not exactly the body's references:
its rows written.
"""
function bodyClass!(shapes::EquationShapes, lazy::LazyBody, values::Dict{Symbol, Int}, names::Vector{Symbol},
                    E::Elements)::Union{Nothing, Tuple{ShapeClass, Vector{Int}}}
  local map::BodyReferences = BodyReferences(values, E)
  local body::IR.SCALAR_EQUATION = lazy.body
  local rowNames::Vector{Symbol} = Symbol[]
  local h::UInt = IR.mappedShapeHash(body.rhs, IR.mappedShapeHash(body.lhs, zero(UInt), rowNames, map), rowNames, map)
  map.hashed = true
  local slots::Vector{Int} = Int[IR.shapePosition(rowNames, n) for n in names]
  (all(>(0), slots) && length(unique(slots)) == length(rowNames)) || return nothing
  local classes::Vector{ShapeClass} = get!(() -> ShapeClass[], shapes.byHash, h)
  for c::ShapeClass in classes
    map.next = 0
    IR.mappedSameShape(c.lhs, body.lhs, c.names, rowNames, map) || continue
    IR.mappedSameShape(c.rhs, body.rhs, c.names, rowNames, map) && return (c, slots)
  end
  local row::IR.SCALAR_EQUATION = bodyRow(body, values, E)
  local class::ShapeClass = ShapeClass(row.lhs, row.rhs, rowNames)
  push!(classes, class)
  return (class, slots)
end

"The `j`-th element equation of `view` as a new equation (`Evaluation.writtenRow`): an unwritten one made of its body, a written one's sides shared."
function writtenRow(::EquationShapes, view::Scalarized, j::Int)::IR.SCALAR_EQUATION
  local equations::Vector{IR.Equation} = view.model.continuous[1].equations
  if isassigned(equations, j)
    local eq::IR.SCALAR_EQUATION = equations[j]::IR.SCALAR_EQUATION
    return IR.SCALAR_EQUATION(eq.lhs, eq.rhs, eq.ty, eq.source, eq.attributes)
  end
  return elementEquation(view, j)
end

function rowHead(view::Scalarized, j::Int)::Tuple{IR.ModelicaType, IR.Source, IR.EquationAttributes}
  local equations::Vector{IR.Equation} = view.model.continuous[1].equations
  if isassigned(equations, j)
    local eq::IR.SCALAR_EQUATION = equations[j]::IR.SCALAR_EQUATION
    return (eq.ty, eq.source, eq.attributes)
  end
  return first(lazyRow(view, j)).head
end

"Whether `model` has a continuous-time array variable (not a parameter's or a constant's)."
hasContinuousArrays(model::IR.Model)::Bool = any(isContinuousArray, model.variables)

"""
    hasArrayEquations(model) -> Bool

Whether a continuous partition of `model` has a for-equation or an array equation reading a continuous array: what
the array form keeps (a model without one reduces as its scalarized form).
"""
function hasArrayEquations(model::IR.Model)::Bool
  local found = Ref(false)
  for p in model.continuous, eq in p.equations
    eq isa Union{IR.FOR_EQUATION, IR.ARRAY_EQUATION} || continue
    IR.foreachRootExp(e -> (found[] || (found[] = readsContinuousArray(e, model.variables)); nothing), eq)
    found[] && return true
  end
  return false
end

"""
    bindingEquation(v, variables) -> Union{Nothing, FOR_EQUATION}

The declaration binding of the continuous Real array `v` (arrays kept) as a for-equation over its elements
(`nestedFor`): `for \$i1 in 1:3 loop c[\$i1].b = 2 * c[\$i1].a; end for` of `Real b = 2 * a` in `C c[3]`. The
frontend keeps the binding of a field of a component array as the class has it, its references typed without the
components' dimensions (`c.a` typed `Real`): those are the fields of the element's component (`componentCref`). An
array value of the field's own dimensions gives its element (`elementAt`). `nothing` where a dimension has no
literal size, or the value's dimensions are not the variable's trailing ones.
"""
function bindingEquation(v::IR.Variable, variables::IR.VariableSet)::Union{Nothing, IR.FOR_EQUATION}
  local binding::Union{Nothing, IR.Expression} = v.binding
  (binding === nothing || !(v.ty isa IR.T_ARRAY)) && return nothing
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(IR.dimensions(v.ty))
  sizes === nothing && return nothing
  local ty::IR.ModelicaType = IR.typeOf(binding)
  local own::Int = ty isa IR.T_ARRAY ? length(IR.dimensions(ty)) : 0
  local lead::Int = length(sizes) - own
  lead >= 0 || return nothing
  local subscripts::Vector{IR.Subscript} = iteratorSubscripts(sizes)
  local named::IR.Expression = IR.mapExp(binding) do @nospecialize(x::IR.Expression)
    x isa IR.CREF || return x
    local missing::Int = missingComponentDimensions(x, variables)
    missing > 0 || return x
    return IR.CREF(componentCref(x.cref, v.cref, subscripts, missing), x.ty)
  end
  local element::IR.ModelicaType = IR.elementType(v.ty)
  local value::IR.Expression = own == 0 ? named : elementAt(named, subscripts[lead + 1:end], element, variables)
  local lhs::IR.Expression = IR.CREF(distributedCref(v, subscripts), element)
  return nestedFor(IR.Equation[IR.SCALAR_EQUATION(lhs, value, element, v.source, IR.DEFAULT_ATTRIBUTES)], sizes)
end

"""
    discreteBindingEquations(v, variables) -> Vector{Equation}

The declaration binding of the Boolean, Integer or enumeration array `v` (arrays kept: a field of an array of
records, `states.phase` of `ThermodynamicState states[1] = {medium.state}`) as one equation per element,
`v[k] = e[k]` (`bindingEquation` with its iterations written out, an element of an array literal picked): the
passes of discrete equations take scalar ones. Empty where `bindingEquation` gives none. Without them the elements
were discrete unknowns no equation gives (MSL Fluid PumpingSystem: 314 equations for 316 unknowns).
"""
function discreteBindingEquations(v::IR.Variable, variables::IR.VariableSet)::Vector{IR.Equation}
  local rolled::Union{Nothing, IR.FOR_EQUATION} = bindingEquation(v, variables)
  rolled === nothing && return IR.Equation[]
  local iterators::Set{Symbol} = Set{Symbol}()
  local loop::IR.Equation = rolled
  while loop isa IR.FOR_EQUATION
    push!(iterators, loop.iterator.name)
    loop = loop.body[1]
  end
  local picked = (@nospecialize(x::IR.Expression)) ->
    x isa IR.SUBSCRIPTED ? subscriptedReference(foldTree(selectElement(x.exp, x.subscripts, x.ty))) : x
  return IR.Equation[eq isa IR.SCALAR_EQUATION ?
                       IR.SCALAR_EQUATION(eq.lhs, IR.mapExp(picked, eq.rhs), eq.ty, eq.source, eq.attributes) : eq
                     for eq in unrollIterators(rolled, iterators)]
end

"""
`componentDimensions` of the reference `x` in a model with its arrays kept: the leading dimensions of the array
variable it names that its type does not have and its subscripts do not index; 0 for a reference to no array.
"""
function missingComponentDimensions(x::IR.CREF, variables::IR.VariableSet)::Int
  local name::Symbol = IR.hasSubscripts(x.cref) ? unsubscriptedName(x.cref) : x.cref.name
  local v::Union{Nothing, IR.Variable} = get(variables, name, nothing)
  #= a record is no variable: its dimensions are its first Real field's (`c.V_m` of a component array of Complex
     values: `c.V_m.re`) =#
  local ty::IR.ModelicaType = IR.elementType(x.ty)
  while v === nothing && ty isa IR.T_RECORD && !isempty(ty.fields)
    name = Symbol(name, ".", ty.fields[1].name)
    v = get(variables, name, nothing)
    ty = IR.elementType(ty.fields[1].ty)
  end
  (v === nothing || !(v.ty isa IR.T_ARRAY)) && return 0
  return length(IR.dimensions(v.ty)) - count(s -> s isa IR.INDEX, allSubscripts(x.cref)) - length(IR.dimensions(x.ty))
end

"""
    rollArrayEquations!(model) -> Model

The array equations of `model`'s continuous partitions (arrays kept) that read a continuous array as for-equations
over their elements (`nestedFor`), before `expandEquations` would split them into one equation per element:
`phi2 = phi1` is `for \$i1 in 1:n loop phi2[\$i1] = phi1[\$i1]; end for`, a side that is no variable subscripted
(`(2 * der(w))[\$i1]`). Array equations of unknown dimensions and those of no continuous array stay.
"""
function rollArrayEquations!(model::IR.Model)::IR.Model
  for p in model.continuous
    local equations::Vector{IR.Equation} = IR.Equation[]
    sizehint!(equations, length(p.equations))
    for eq in p.equations
      local rolled::IR.Equation = rolledEquation(eq, model.variables)
      local elements::Union{Nothing, Vector{IR.Equation}} =
        rolled === eq && eq isa IR.ARRAY_EQUATION ? recordElementEquations(eq, model.variables) : nothing
      elements === nothing ? push!(equations, rolled) : append!(equations, elements)
    end
    p.equations = equations
  end
  return model
end

"""
The element of the array of records `e` at `subscripts`: of a reference the reference subscripted (an array of
records is no variable, `elementAt` reads a variable's dimensions; its fields' arrays are), of another expression
`elementAt`.
"""
function recordElementAt(e::IR.Expression, subscripts::Vector{IR.Subscript}, element::IR.ModelicaType,
                         variables::IR.VariableSet)::IR.Expression
  e isa IR.CREF && return IR.CREF(sliceElementCref(e.cref, subscripts), element)
  return elementAt(e, subscripts, element, variables)
end

"""
    sliceElementCref(cref, subscripts) -> ComponentRef

The element `subscripts` of the array the reference `cref` names, where its parts select whole dimensions or ranges
of them: each subscript in place of the reference's next slice, in order (`mediums[:].state` at i is
`mediums[i].state`; `statesFM[2:3]` at i is `statesFM[1 + i]`, the range's member: `sliceMember`), those left after
its last part's own (`IR.appendSubscripts`). MSL Fluid's pipes, `mediums[:].state = statesFM[2:3]`: with the
subscript appended the body read `mediums[:].state[i].p` ("of more subscripts than its array's dimensions").
"""
function sliceElementCref(cref::IR.ComponentRef, subscripts::Vector{IR.Subscript})::IR.ComponentRef
  local next::Int = 0
  local parts::Vector{IR.CrefPart} = Vector{IR.CrefPart}(undef, length(cref.parts))
  for (j::Int, p::IR.CrefPart) in enumerate(cref.parts)
    local own::Vector{IR.Subscript} = Vector{IR.Subscript}(undef, length(p.subscripts))
    for (k::Int, s::IR.Subscript) in enumerate(p.subscripts)
      local slice::Bool = s isa Union{IR.WHOLE, IR.SLICE} && next < length(subscripts)
      own[k] = slice ? sliceMember(s, subscripts[next += 1]) : s
    end
    parts[j] = own == p.subscripts ? p : IR.CrefPart(p.name, own, p.ty)
  end
  local resolved::IR.ComponentRef = IR.ComponentRef(parts)
  return next == length(subscripts) ? resolved : IR.appendSubscripts(resolved, subscripts[(next + 1):end])
end

"The member `at` of the dimension a slice subscript selects: of the whole dimension `at` itself."
sliceMember(::IR.WHOLE, at::IR.Subscript)::IR.Subscript = at

"""
Of a range of Integer literals its member: `first + (at - 1) * step`, a literal for a literal `at` (`2:3` at 2 is 3,
at `i` it is `1 + i`), and of an array of evenly spaced Integer literals (`evenIndices`). NotHandled for another slice.
"""
function sliceMember(s::IR.SLICE, at::IR.Subscript)::IR.Subscript
  local slice::IR.Expression = foldTree(s.exp)
  local range::Union{Nothing, StepRange{Int, Int}} = something(literalRange(slice), Some(evenIndices(slice)))
  (range === nothing || !(at isa IR.INDEX)) && throw(NotHandled("an element of a slice that is no range of literals"))
  local k::Union{Nothing, Int} = IR.literalIndex(at)
  k === nothing || return IR.INDEX(IR.INTEGER(range[k]))
  local offset::Int = first(range) - step(range)
  local scaled::IR.Expression =
    step(range) == 1 ? at.exp : IR.BINARY(IR.INTEGER(step(range)), IR.MUL, at.exp, IR.T_INTEGER())
  return IR.INDEX(offset == 0 ? scaled : IR.BINARY(IR.INTEGER(offset), IR.ADD, scaled, IR.T_INTEGER()))
end

"""
The array `e` of evenly spaced Integer literals as their range (`{1}` as `1:1`, `{2, 4, 6}` as `2:2:6`); `nothing` for
another expression. omc writes MSL Media's `X[1:nXi] = Xi` as `X[{1}] = Xi`.
"""
function evenIndices(@nospecialize(e::IR.Expression))::Union{Nothing, StepRange{Int, Int}}
  (e isa IR.ARRAY && !isempty(e.elements) && all((x::IR.Expression) -> x isa IR.INTEGER, e.elements)) || return nothing
  local values::Vector{Int} = Int[(x::IR.INTEGER).value for x in e.elements]
  local step::Int = length(values) == 1 ? 1 : values[2] - values[1]
  step == 0 && return nothing
  local range::StepRange{Int, Int} = values[1]:step:values[end]
  return range == values ? range : nothing
end

"""
    recordElementEquations(eq, variables) -> Union{Nothing, Vector{Equation}}

The array equation `eq` of records that is no for-equation over its elements (`elementLoop`: a side is the array of
its elements' values written out, `{i_p[1] + i_n[1], i_p[2] + i_n[2], ...}`, which has no element by an iterator)
as the equations of each element's fields (`bodyRecordEquations`); `nothing` for another equation, an unknown size,
or where a record equation is left. `expandEquations` wrote one equation of a record per element, one row for its
two unknowns (MSL QuasiStatic Polyphase: 18 unknowns over the rows).
"""
function recordElementEquations(eq::IR.ARRAY_EQUATION, variables::IR.VariableSet)::Union{Nothing, Vector{IR.Equation}}
  local element::IR.ModelicaType = IR.elementType(eq.ty)
  element isa IR.T_RECORD || return nothing
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(eq.ty.dimensions)
  sizes === nothing && return nothing
  local out::Vector{IR.Equation} = IR.Equation[]
  for index in rowMajor(sizes)
    local subscripts::Vector{IR.Subscript} = integerSubscripts(index)
    local elements::IR.RECORD_EQUATION =
      IR.RECORD_EQUATION(recordElementAt(eq.lhs, subscripts, element, variables),
                         recordElementAt(eq.rhs, subscripts, element, variables), element, length(element.fields),
                         eq.source, eq.attributes)
    local fields::Vector{IR.Equation} = bodyRecordEquations(IR.Equation[elements])
    any(f -> f isa IR.RECORD_EQUATION, fields) && return nothing
    append!(out, fields)
  end
  return out
end

rolledEquation(eq::IR.Equation, ::IR.VariableSet, ::Int = 0)::IR.Equation = eq

"""
The array equations in the body of a for-equation rolled likewise (`for \$i1 loop {a[\$i1], b[\$i1]} = c[\$i1].w`,
an array field of a component array), by iterators after the enclosing ones (`used`, `iteratorIndex`).
"""
function rolledEquation(eq::IR.FOR_EQUATION, variables::IR.VariableSet, used::Int = 0)::IR.Equation
  local inner::Int = max(used, iteratorIndex(eq.iterator.name))
  local body::Vector{IR.Equation} = IR.Equation[rolledEquation(b, variables, inner) for b in eq.body]
  all(k -> body[k] === eq.body[k], eachindex(body)) && return eq
  return IR.FOR_EQUATION(eq.iterator, body, eq.source, eq.attributes)
end

function rolledEquation(eq::IR.ARRAY_EQUATION, variables::IR.VariableSet, used::Int = 0)::IR.Equation
  #= an array of records has no variable of its own (its fields' arrays are the variables) =#
  (IR.elementType(eq.ty) isa IR.T_RECORD || readsContinuousArray(eq.lhs, variables) ||
   readsContinuousArray(eq.rhs, variables)) || return eq
  return elementLoop(eq, variables, used)
end

"""
    elementLoop(eq, variables, used) -> Equation

The array equation `eq` as a for-equation over its elements (`nestedFor`, `lhs[\$i1] = rhs[\$i1]` by `elementAt`),
by iterators after the enclosing ones (`used`); of an unknown size as it is. Of records: the elements' record
equation by its fields in the body (`bodyRecordEquations`: a Complex one by its parts, `i_p[\$i1].re + i_n[\$i1].re
= 0.0`), as it is where that leaves a record equation (a function's record result).
"""
function elementLoop(eq::IR.ARRAY_EQUATION, variables::IR.VariableSet, used::Int = 0)::IR.Equation
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(eq.ty.dimensions)
  sizes === nothing && return eq
  local subscripts::Vector{IR.Subscript} = iteratorSubscripts(sizes, used)
  local element::IR.ModelicaType = IR.elementType(eq.ty)
  if element isa IR.T_RECORD
    local elements::IR.RECORD_EQUATION =
      IR.RECORD_EQUATION(recordElementAt(eq.lhs, subscripts, element, variables),
                         recordElementAt(eq.rhs, subscripts, element, variables), element, length(element.fields),
                         eq.source, eq.attributes)
    local fields::Vector{IR.Equation} = bodyRecordEquations(IR.Equation[elements])
    any(f -> f isa IR.RECORD_EQUATION, fields) && return eq
    return nestedFor(fields, sizes, used)
  end
  local body::IR.SCALAR_EQUATION =
    IR.SCALAR_EQUATION(elementAt(eq.lhs, subscripts, element, variables),
                       elementAt(eq.rhs, subscripts, element, variables), element, eq.source, eq.attributes)
  return nestedFor(IR.Equation[body], sizes, used)
end

"""
An if-equation whose branches all hold array equations of one size (an array-valued if-expression lifted to its
variable, `liftIfExpressions!`: `if c then tmp = a else tmp = b`) as a for-equation over the elements with the
if-equation of their elements in its body: `for i in 1:n loop if c then tmp[i] = a[i] else ... end for`.
"""
function rolledEquation(eq::IR.IF_EQUATION, variables::IR.VariableSet, used::Int = 0)::IR.Equation
  local bodies::Vector{Vector{IR.Equation}} =
    Vector{IR.Equation}[[b.equations for b in eq.branches]; [eq.elseEquations]]
  local lead::Union{Nothing, IR.Equation} = isempty(bodies[1]) ? nothing : bodies[1][1]
  lead isa IR.ARRAY_EQUATION || return eq
  local sizes::Union{Nothing, Vector{Int}} = literalSizes(lead.ty.dimensions)
  sizes === nothing && return eq
  local alike = (b::IR.Equation) -> b isa IR.ARRAY_EQUATION && b.ty.dimensions == lead.ty.dimensions
  all(body -> !isempty(body) && all(alike, body), bodies) || return eq
  local subscripts::Vector{IR.Subscript} = iteratorSubscripts(sizes, used)
  local element::IR.ModelicaType = IR.elementType(lead.ty)
  local elements = (body::Vector{IR.Equation}) ->
    IR.Equation[IR.SCALAR_EQUATION(elementAt(b.lhs, subscripts, element, variables),
                                   elementAt(b.rhs, subscripts, element, variables), element, b.source, b.attributes)
                for b in body]
  local rolled::IR.IF_EQUATION =
    IR.IF_EQUATION(IR.EquationBranch[IR.EquationBranch(b.condition, elements(b.equations)) for b in eq.branches],
                   elements(eq.elseEquations), eq.source, eq.attributes)
  return nestedFor(IR.Equation[rolled], sizes, used)
end

"""
    splitStaticIfs!(model) -> Model

The for-equations of `model`'s continuous partitions (arrays kept) with an if-equation in their body on the iterator
alone (its conditions fold to literals at each of its values: `if i == 1 then ... else ... end if`): that if-equation
as for-equations over the runs of values that take one branch, each with the branch's equations (`for i in 1:1`,
`for i in 2:n`); the body's other equations stay in the for-equation. Index reduction and the derivatives' solve in
array form read them as any for-equation's body.
"""
function splitStaticIfs!(model::IR.Model)::IR.Model
  for p in model.continuous
    local equations::Vector{IR.Equation} = IR.Equation[]
    sizehint!(equations, length(p.equations))
    for eq::IR.Equation in p.equations
      eq isa IR.FOR_EQUATION ? append!(equations, staticIfsSplit(eq)) : push!(equations, eq)
    end
    p.equations = equations
  end
  return model
end

"The equation `eq` with its static if-equations split (`splitStaticIfs!`): itself, or the for-equations it becomes."
function staticIfsSplit(eq::IR.Equation)::Vector{IR.Equation}
  eq isa IR.FOR_EQUATION || return IR.Equation[eq]
  local range::Union{Nothing, StepRange{Int, Int}} = literalRange(foldTree(eq.iterator.range))
  range === nothing && return IR.Equation[eq]
  local kept::Vector{IR.Equation} = IR.Equation[]
  local split::Vector{IR.Equation} = IR.Equation[]
  for b in eq.body
    local taken::Union{Nothing, Vector{Int}} = b isa IR.IF_EQUATION ? staticBranches(b, eq.iterator.name, range) : nothing
    if taken === nothing
      push!(kept, b)
      continue
    end
    local ifEq::IR.IF_EQUATION = b
    for k in sort!(unique(taken))
      local equations::Vector{IR.Equation} = k == 0 ? ifEq.elseEquations : ifEq.branches[k].equations
      isempty(equations) && continue
      for run in valueRuns(Int[v for (v, t) in zip(range, taken) if t == k])
        local runRange::IR.RANGE = IR.RANGE(IR.INTEGER(first(run)), nothing, IR.INTEGER(last(run)),
                                            IR.T_ARRAY(IR.T_INTEGER(), IR.Dimension[IR.DIM_SIZE(length(run))]))
        push!(split, IR.FOR_EQUATION(IR.Iterator(eq.iterator.name, runRange), IR.Equation[IR.copyEquation(x) for x in equations], eq.source, eq.attributes))
      end
    end
  end
  isempty(split) && return IR.Equation[eq]
  isempty(kept) || pushfirst!(split, IR.FOR_EQUATION(eq.iterator, kept, eq.source, eq.attributes))
  return split
end

"""
The branch an if-equation takes at each value of the iterator `name` in `range` (its position; 0: the else), where its
conditions are of literals there (`literalCondition`); `nothing` where one is not.
"""
function staticBranches(eq::IR.IF_EQUATION, name::Symbol, range::StepRange{Int, Int})::Union{Nothing, Vector{Int}}
  local taken::Vector{Int} = Vector{Int}(undef, length(range))
  for (j::Int, v::Int) in enumerate(range)
    local branch::Int = 0
    for (k, b) in enumerate(eq.branches)
      local c::Union{Nothing, Bool} = literalCondition(foldTree(withIterator(b.condition, name, v)))
      c === nothing && return nothing
      if c
        branch = k
        break
      end
    end
    taken[j] = branch
  end
  return taken
end

"The ascending `values` as runs of consecutive integers (`[1, 2, 3, 5]`: `1:3`, `5:5`)."
function valueRuns(values::Vector{Int})::Vector{UnitRange{Int}}
  local runs::Vector{UnitRange{Int}} = UnitRange{Int}[]
  for v in values
    (!isempty(runs) && last(runs[end]) == v - 1) ? (runs[end] = first(runs[end]):v) : push!(runs, v:v)
  end
  return runs
end

"Whether `e` reads a continuous array variable (a state, a derivative, an algebraic array), whole or by an element."
readsContinuousArray(e::IR.Expression, variables::IR.VariableSet)::Bool =
  IR.anyExp(x -> x isa IR.CREF && isContinuousArray(get(variables, unsubscriptedName(x.cref), nothing)), e)

isContinuousArray(::Nothing)::Bool = false
isContinuousArray(v::IR.Variable)::Bool = v.ty isa IR.T_ARRAY && v.kind isa IR.ContinuousKind

"""
    elementAt(e, subscripts, element, variables) -> Expression

The element of the array expression `e` at `subscripts` (the iterators of a rolled array equation), distributed over
element-wise arithmetic (`selectElement`): a whole array variable's element reference (`distributedCref`), an array
constructor's body at the iterators (`constructorAt`: `{sin(time) * i for i in 1:n}` is `sin(time) * \$i1`),
another expression subscripted. A scalar is its own element, as `pickElement`'s (omc's `time = mean.t0` of a
`Real[3] mean.t0`: MSL PolyphaseTwoLevel_R's "unknown variable time").
"""
function elementAt(@nospecialize(e::IR.Expression), subscripts::Vector{IR.Subscript},
                   @nospecialize(element::IR.ModelicaType),
                   variables::IR.VariableSet)::IR.Expression
  isScalarValue(e) && return componentElement(e, subscripts, variables)
  return IR.mapExp(selectElement(e, subscripts, element)) do @nospecialize(x::IR.Expression)
    (x isa IR.SUBSCRIPTED && x.subscripts == subscripts) || return x
    if x.exp isa IR.CREF && !IR.hasSubscripts(x.exp.cref)
      local v = get(variables, x.exp.cref.name, nothing)
      (v !== nothing && v.ty isa IR.T_ARRAY && length(IR.dimensions(v.ty)) == length(subscripts)) &&
        return IR.CREF(distributedCref(v, subscripts), x.ty)
    elseif x.exp isa IR.CREF
      #= an array field of an element of a component array (`c[\$i1].w`, in a for-equation over the components); an
         element of the field of every component (`generator.T_s_b[1]`, `[:, 1]`: `allSubscripts`) with the iterators
         in its whole dimensions first (`generator[\$i1].T_s_b[1]`) =#
      local own::Vector{IR.Subscript} = copy(allSubscripts(x.exp.cref))
      local filled::Int = 0
      for k in eachindex(own)
        (own[k] isa IR.WHOLE && filled < length(subscripts)) || continue
        filled += 1
        own[k] = subscripts[filled]
      end
      local rest::Vector{IR.Subscript} = subscripts[(filled + 1):end]
      local w = get(variables, unsubscriptedName(x.exp.cref), nothing)
      (w !== nothing && w.ty isa IR.T_ARRAY && all(s -> s isa IR.INDEX, own) &&
       length(IR.dimensions(w.ty)) == length(own) + length(rest)) &&
        return IR.CREF(distributedCref(w, vcat(own, rest)), x.ty)
    elseif x.exp isa IR.ARRAY_CONSTRUCTOR
      local body::Union{Nothing, IR.Expression} = constructorAt(x.exp, subscripts)
      body === nothing || return body
    end
    return x
  end
end

"""
The scalar `e` of one component of an array of components at `subscripts`: each reference to a variable of the array
that its type and its parts' types name as one component's (`missingComponentDimensions`; OMFrontend's
`revolute.fixed.phi0 = revolute.fixed.flange.phi` of `revolute[2]`, Real by type) with the first of `subscripts` in
those dimensions; `e` itself where it has none (`time`). Left as it was, the for-equation read the arrays whole.
"""
componentElement(@nospecialize(e::IR.Expression), subscripts::Vector{IR.Subscript}, variables::IR.VariableSet)::IR.Expression =
  IR.mapExp(e) do @nospecialize(x::IR.Expression)
    x isa IR.CREF || return x
    local missing::Int = missingComponentDimensions(x, variables)
    0 < missing <= length(subscripts) || return x
    local v::Union{Nothing, IR.Variable} = get(variables, IR.hasSubscripts(x.cref) ? unsubscriptedName(x.cref) : x.cref.name, nothing)
    v === nothing && return x
    local named::Union{Nothing, IR.ComponentRef} = withComponentSubscripts(x.cref, v.cref, subscripts[1:missing])
    return named === nothing ? x : IR.CREF(named, x.ty)
  end

"""
`cref` with `subscripts` in the dimensions of its parts before the last that it does not subscript, in order, by the
types of the parts of the variable's reference `own` (`j.c[1].phi` of `j[2].c[2].phi` at i: `j[i].c[1].phi`);
`nothing` where these dimensions are not as many as `subscripts`.
"""
function withComponentSubscripts(cref::IR.ComponentRef, own::IR.ComponentRef,
                                 subscripts::Vector{IR.Subscript})::Union{Nothing, IR.ComponentRef}
  length(cref.parts) == length(own.parts) || return nothing
  local parts::Vector{IR.CrefPart} = copy(cref.parts)
  local next::Int = 0
  for k::Int in 1:(length(parts) - 1)
    local n::Int = length(IR.dimensions(own.parts[k].ty))
    (n > 0 && isempty(parts[k].subscripts)) || continue
    next + n <= length(subscripts) || return nothing
    parts[k] = IR.CrefPart(parts[k].name, subscripts[(next + 1):(next + n)], own.parts[k].ty)
    next += n
  end
  return next == length(subscripts) ? IR.ComponentRef(parts) : nothing
end

"""
Whether `e` is a scalar: by its type, and reading no array (a reference to a variable of an array of components has
the variable's type, `resistor.resistor.p.i` of `resistor.resistor[3]` is a Real by it).
"""
isScalarValue(@nospecialize(e::IR.Expression))::Bool =
  !isArrayValued(e) && IR.typeOf(e) isa IR.ScalarType && !IR.anyExp(x -> x isa IR.CREF && readsWholeDimensions(x.cref), e)

"Whether a part of `cref` is an array by its type with fewer subscripts than dimensions, or with a slice."
readsWholeDimensions(cref::IR.ComponentRef)::Bool =
  any(p::IR.CrefPart -> (p.ty isa IR.T_ARRAY && length(p.subscripts) < length(p.ty.dimensions)) ||
                        any(s::IR.Subscript -> !(s isa IR.INDEX), p.subscripts), cref.parts)

"""
    constructorAt(e, subscripts) -> Union{Nothing, Expression}

The element of an array constructor over literal ranges (`{f(i) for i in a:b}`) at `subscripts` (the iterators of a
rolled equation), one per iterator: its body, each iterator by its value there (`a + s - 1`). The last iterator is the
first dimension (MLS 10.4.1.2): `{c[i, j].y for j in 1:2, i in 1:3}` at `[\$i1, \$i2]` is `c[\$i1, \$i2].y`. `nothing`
for another constructor.
"""
function constructorAt(e::IR.ARRAY_CONSTRUCTOR, subscripts::Vector{IR.Subscript})::Union{Nothing, IR.Expression}
  length(e.iterators) == length(subscripts) || return nothing
  local values::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  for (iterator::IR.Iterator, s::IR.Subscript) in zip(Iterators.reverse(e.iterators), subscripts)
    s isa IR.INDEX || return nothing
    local range::Union{Nothing, StepRange{Int, Int}} = literalRange(iterator.range)
    range === nothing && return nothing
    values[iterator.name] = (first(range) == 1 && step(range) == 1) ? s.exp :
      IR.BINARY(IR.INTEGER(first(range) - step(range)), IR.ADD,
                IR.BINARY(IR.INTEGER(step(range)), IR.MUL, s.exp, IR.T_INTEGER()), IR.T_INTEGER())
  end
  #= not where a constructor or reduction in it binds the name again: `{i * sum(x[i] for i in 1:3) for i in 1:2}` =#
  return withIteratorExpressions(e.body, values)
end
