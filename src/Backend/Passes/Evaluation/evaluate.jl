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

#= Numeric evaluation of scalar OMJLIR expressions at the start values: the Jacobians state
   selection pivots on. Best effort: `nothing` where a value is not known here. =#

"""
    StartValues(variables, functions; parametersOnly = false, generic = false, equations = Equation[], rows = Equation[],
                shapes = nothing)

A variable's value at the start (`values(name)`): a parameter's or constant's binding (or, of
one without, the equation of `equations` that defines it or the record it is a field of,
`R0 = planarFrame(a)`: a binding that reads a parameter becomes an initial equation; or its start), a continuous variable's start attribute, 0 where none is
given (Modelica's default start); each evaluated once, recursively, a call of a function that
does not fold into one expression by running its algorithm (`interpretScalar`). With
`parametersOnly`, only the values known before the simulation: a parameter's or constant's
binding, through other such bindings; not a tunable parameter's, not one of `fixed = false`.
With `generic`, each unknown's start moved by its `genericOffset`: a point where the entries a
special start makes vanish (currents and fluxes all 0: MSL SMEE_Generator's `psi × i`) are not 0.
`rows`: equations read before `equations`, some not written (`shapes`, an element view's): an unwritten one that
defines a parameter is written when its value is asked for (`definitionOf!`).
"""
struct StartValues
  variables::IR.VariableSet
  functions::Dict{Symbol, IR.ModelicaFunction}
  cache::Dict{Symbol, Union{Nothing, Float64}}
  parametersOnly::Bool
  generic::Bool
  "The right-hand sides of the equations that define parameters (or records of them) by name."
  defined::Dict{Symbol, IR.Expression}
  "Pure function calls interpreted so far: (function, arguments) to their outputs (`callValue`)."
  calls::Dict{Tuple{Symbol, Vector{FlatValue}}, Union{Nothing, Vector{FlatValue}}}
  "The unwritten equations of `rows` that define parameters by name: the position of each (`definitionOf!`)."
  pending::Dict{Symbol, Int}
  rows::Vector{IR.Equation}
  shapes::Union{Nothing, EquationShapes}
end

function StartValues(variables::IR.VariableSet, functions::Vector{IR.ModelicaFunction}; parametersOnly::Bool = false,
                     generic::Bool = false, equations::Vector{IR.Equation} = IR.Equation[],
                     rows::Vector{IR.Equation} = IR.Equation[], shapes::Union{Nothing, EquationShapes} = nothing)
  local defined::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  local pending::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for j::Int in eachindex(rows)
    if isassigned(rows, j)
      define!(defined, pending, variables, rows[j])
      continue
    end
    local shape::EquationShape = shapeAt!(shapes::EquationShapes, rows, j)::EquationShape
    if isassigned(rows, j)
      define!(defined, pending, variables, rows[j])
      continue
    end
    local left::IR.Expression = shape.class.lhs
    left isa IR.CREF || continue
    local name::Symbol = shape.names[IR.shapePosition(shape.class.names, left.cref.name)]
    if definesParameter(variables, name)
      pending[name] = j
      delete!(defined, name)
    end
  end
  for eq::IR.Equation in equations
    define!(defined, pending, variables, eq)
  end
  return StartValues(variables, Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions),
                     Dict{Symbol, Union{Nothing, Float64}}(), parametersOnly, generic, defined,
                     Dict{Tuple{Symbol, Vector{FlatValue}}, Union{Nothing, Vector{FlatValue}}}(), pending, rows, shapes)
end

"Whether an equation with `name` on its left defines it for `StartValues`: a parameter, a constant or a name no variable has."
function definesParameter(variables::IR.VariableSet, name::Symbol)::Bool
  local v::Union{Nothing, IR.Variable} = get(variables, name, nothing)
  return v === nothing || v.kind isa Union{IR.PARAMETER, IR.CONSTANT}
end

"The right side of `eq` as the definition of its left side's name (`StartValues`), where it is one."
function define!(defined::Dict{Symbol, IR.Expression}, pending::Dict{Symbol, Int}, variables::IR.VariableSet,
                 @nospecialize(eq::IR.Equation))::Nothing
  (eq isa IR.SCALAR_EQUATION && eq.lhs isa IR.CREF) || return nothing
  local name::Symbol = eq.lhs.cref.name
  definesParameter(variables, name) || return nothing
  defined[name] = eq.rhs
  delete!(pending, name)
  return nothing
end

"""
    definitionOf!(values, name) -> Union{Nothing, IR.Expression}

The right side of the equation that defines `name` (`StartValues`); of an unwritten one, written first and kept.
"""
function definitionOf!(values::StartValues, name::Symbol)::Union{Nothing, IR.Expression}
  local own::Union{Nothing, IR.Expression} = get(values.defined, name, nothing)
  own === nothing || return own
  local j::Int = get(values.pending, name, 0)
  j == 0 && return nothing
  local eq::IR.SCALAR_EQUATION = equationAt!(values.shapes::EquationShapes, values.rows, j)::IR.SCALAR_EQUATION
  delete!(values.pending, name)
  values.defined[name] = eq.rhs
  return eq.rhs
end

"`values` at a generic point (`StartValues`' `generic`), a cache of its own (the pure calls' shared: their outputs depend on their arguments only)."
genericValues(values::StartValues)::StartValues =
  StartValues(values.variables, values.functions, Dict{Symbol, Union{Nothing, Float64}}(), values.parametersOnly, true,
              values.defined, values.calls, values.pending, values.rows, values.shapes)

"`values` with a cache of its own (the pure calls' shared): a point whose values a caller sets (`propagatedValues`)."
ownValues(values::StartValues)::StartValues =
  StartValues(values.variables, values.functions, Dict{Symbol, Union{Nothing, Float64}}(), values.parametersOnly,
              values.generic, values.defined, values.calls, values.pending, values.rows, values.shapes)

"""
    definedValue(values, name) -> Union{Nothing, Float64}

The value of the parameter `name` by the equation that defines it, or the record or array it is a
part of (`R0 = planarFrame(a)` for `R0.T[1,2]`: the wholes of its reference, the longest first, `wholesOf`);
`nothing` where none does or it does not evaluate.
"""
function definedValue(values::StartValues, name::Symbol)::Union{Nothing, Float64}
  (isempty(values.defined) && isempty(values.pending)) && return nothing
  local own::Union{Nothing, IR.Expression} = definitionOf!(values, name)
  own === nothing || return evaluate(own, values)
  local variable::Union{Nothing, IR.Variable} = get(values.variables, name, nothing)
  variable === nothing && return nothing
  for (whole::Symbol, path::Path) in wholesOf(variable.cref)
    local definition::Union{Nothing, IR.Expression} = definitionOf!(values, whole)
    definition === nothing && continue
    local v::Union{Nothing, FlatValue} = valueOf(definition, Interpretation(values))
    return v === nothing ? nothing : get(v, path, nothing)
  end
  return nothing
end

"""
    wholesOf(ref) -> Vector{Tuple{Symbol, Path}}

The records and arrays the reference `ref` is a part of, the longest first, each with the path from it to `ref`
(`R0.T` and `[[1, 2]]`, `R0` and `[:T, [1, 2]]` of `R0.T[1,2]`): by its parts, a part's literal subscripts an
element's step; a part subscripted otherwise ends the wholes.
"""
function wholesOf(ref::IR.ComponentRef)::Vector{Tuple{Symbol, Path}}
  local out::Vector{Tuple{Symbol, Path}} = Tuple{Symbol, Path}[]
  local rest::Path = Path()
  for k in length(ref.parts):-1:1
    local p::IR.CrefPart = ref.parts[k]
    if !isempty(p.subscripts)
      local index::Union{Nothing, Vector{Int}} = IR.literalIndices(p.subscripts)
      index === nothing && return out
      rest = vcat(Step[index], rest)
      push!(out, (IR.ComponentRef(IR.CrefPart[ref.parts[1:k - 1]; IR.unsubscriptedPart(p)]).name, rest))
    end
    k > 1 || break
    rest = vcat(Step[p.name], rest)
    push!(out, (IR.ComponentRef(ref.parts[1:k - 1]).name, rest))
  end
  return out
end

"""
    genericOffset(name) -> Float64

A fixed offset in (0.1, 0.9) for the unknown `name`, from its name (the same in every run): its
start moved by it is a generic point.
"""
function genericOffset(name::Symbol)::Float64
  local h = UInt64(7)
  for c in String(name)
    h = (h * 31 + UInt64(c)) % 1000003
  end
  return 0.1 + 0.8 * h / 1000003
end

function (sv::StartValues)(name::Symbol)::Union{Nothing, Float64}
  local cached = get(sv.cache, name, missing)
  cached === missing || return cached
  sv.cache[name] = nothing             # a cycle of bindings: unknown
  local v = get(sv.variables, name, nothing)
  local value = if v === nothing
    nothing
  elseif sv.parametersOnly
    isKnownParameter(v) ? evaluate(v.binding, sv) : nothing
  elseif v.kind isa Union{IR.PARAMETER, IR.CONSTANT}
    local d = v.binding === nothing ? definedValue(sv, name) : nothing
    local b = v.binding !== nothing ? v.binding : v.attributes.start
    d !== nothing ? d : b === nothing ? 0.0 : evaluate(b, sv)
  else
    local start = v.attributes.start === nothing ? 0.0 : evaluate(v.attributes.start, sv)
    (sv.generic && start !== nothing) ? start + genericOffset(name) : start
  end
  sv.cache[name] = value
  return value
end

"Whether `v` is a parameter or constant whose value its binding gives before the simulation."
isKnownParameter(v::IR.Variable)::Bool =
  v.kind isa Union{IR.PARAMETER, IR.CONSTANT} && v.binding !== nothing && !isTunableParameter(String(v.name)) &&
  !(v.attributes.fixed isa IR.BOOLEAN && !v.attributes.fixed.value)

"""
    withKnownValues(model, partition) -> Partition

A copy of `partition` with the values known before the simulation as literals, its scalar
arithmetic folded, so index reduction reads the structure the code generators see (they
substitute these values and Symbolics drops the zero terms): each parameter whose binding
evaluates (`StartValues` with `parametersOnly`: `revolute.e = {0, 0, 1}`, the revolute's
`R_rel.w[1] = e[1] * w` then reads no `w`), and each algebraic variable an equation sets to a
literal (`world.frame_b.R.w[1] = 0.0`), through the equations that then set another
(`bar1.frame_a.R.w[1] = world.frame_b.R.w[1]`), in every equation but the one that sets it (its
row). `known`: more variables' values (SimCode's), taken for a variable a function call defines
(`v = f(...)` or `(c, v) = f(...)`, the only equation with v on its left: a record function's output
SimCode's interpretation finds constant, which this folding cannot evaluate, MSL Spice3's clamp diodes'
`(cc, m_dCap) = diodeNoBypassCode(...)` without a junction capacitance; not the values SimCode infers
from the unreduced, singular system), kept in that equation. The equations are copies, the indices the partition's.
"""
withKnownValues(model::IR.Model, partition::IR.Partition;
                known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}())::IR.Partition =
  first(withKnownValuesAndConstants(model, partition; known))

"""
    withKnownValuesAndConstants(model, partition; known) -> Tuple{Partition, Set{Symbol}}

`withKnownValues` and the variables it took as constant (each substituted in the equations but its own): their time
derivatives are zero, as the folded equations read them (an index reduction made on them gives them no derivative
variable; MSL SMPM_CurrentSource's `dqToThreePhase.rotator.u[1]`, a gain of the constant d-current reference).
`shapes`: the equations' shapes (`EquationShapes`), which the copies keep. An equation of a shape that folding leaves
as it is (`foldsAlone!`), none of whose references is a parameter or a constant, is copied as it is, its references
taken from its shape: the two walks of each equation are made once per shape (a heated rod of 3200 cells: 34 MiB a
fold, 5 KB an equation). `keep`: the fold is kept in `shapes` for the next fold of these equations (`KeptFold`), which
takes it where it has no values from elsewhere either; the fold kept is the caller's to read, not to change.
"""
function withKnownValuesAndConstants(model::IR.Model, partition::IR.Partition;
                                     known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
                                     shapes::Union{Nothing, EquationShapes} = nothing,
                                     keep::Bool = false)::Tuple{IR.Partition, Set{Symbol}}
  #= the values known from elsewhere (SimCode's folding: `knownValues`) of variables a function call defines (what
     this folding cannot evaluate: a record function's output), each kept in its defining equation =#
  local constants = functionDefinedValues(partition, known; shapes)
  if shapes !== nothing && isempty(constants)
    local kept::Union{Nothing, KeptFold} = pop!(shapes.folded, partition.equations, nothing)
    (kept !== nothing && kept[1] === model.variables) && return (kept[2], kept[3])
  end
  local values = StartValues(model.variables, model.functions; parametersOnly = true)
  local substitute = (e::IR.Expression, i::Int) -> begin
    if e isa IR.CREF
      local c = get(constants, e.cref.name, nothing)
      c === nothing || return c[2] == i ? e : c[1]
      return parameterLiteral(e, model.variables, values)
    end
    return foldScalar(e)
  end
  local equations::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(partition.equations))
  local readers = Dict{Symbol, Vector{Int}}()
  #= a reference the substitution replaces: a parameter or a constant (by its value where known), a variable taken
     as constant =#
  local replaced = (name::Symbol) -> begin
    haskey(constants, name) && return true
    local v::Union{Nothing, IR.Variable} = get(model.variables, name, nothing)
    return v !== nothing && v.kind isa Union{IR.PARAMETER, IR.CONSTANT}
  end
  local readsOf = (eq::IR.Equation, i::Int) -> IR.foreachRootExp(eq) do root
    IR.foreachExp((@nospecialize(x::IR.Expression)) ->
                    (x isa IR.CREF && push!(get!(Vector{Int}, readers, x.cref.name), i); nothing),
                 root)
  end
  #= the equations of `partition` that are not written (`RowSource`): folded by shape, not written where the fold of
     the first of their shape and their parameters' values says what they become (`FoldTemplates`) =#
  local source::Union{Nothing, RowSource} = rowSource(shapes, partition.equations)
  local folds::Union{Nothing, DerivedRows} =
    source === nothing ? nothing : DerivedRows(source, Vector{EquationShape}(undef, length(equations)), model.variables)
  local templates::FoldTemplates = FoldTemplates()
  for i::Int in eachindex(partition.equations)
    if !isassigned(partition.equations, i)
      local row::EquationShape = rowShape!(shapes::EquationShapes, source::RowSource, i)
      #= still not written (the first of a kind is: `rowShape!`) =#
      if !isassigned(partition.equations, i)
        local foldedRow::Union{Nothing, EquationShape} = row
        if !(foldsAlone!(row.class) && !any(replaced, row.names))
          foldedRow = any(n::Symbol -> haskey(constants, n), row.names) ? nothing :
                      foldedShape!(templates, row, model.variables, values)
        end
        if foldedRow !== nothing
          (folds::DerivedRows).shapes[i] = foldedRow
          for name::Symbol in foldedRow.names
            push!(get!(Vector{Int}, readers, name), i)
          end
          continue
        end
        local made::IR.SCALAR_EQUATION = writtenRow(shapes::EquationShapes, source::RowSource, i)
        equations[i] = made
        IR.mapEquation!((@nospecialize(e::IR.Expression)) -> substitute(e, i), made)
        readsOf(made, i)
        any(n::Symbol -> haskey(constants, n), row.names) ||
          keepFold!(templates, row, shapeOf!(shapes::EquationShapes, made), model.variables, values)
        continue
      end
    end
    local original::IR.Equation = partition.equations[i]
    local shape::Union{Nothing, EquationShape} = shapes === nothing ? nothing : shapeOf!(shapes, original)
    if shape !== nothing && foldsAlone!(shape.class) && !any(replaced, shape.names)
      local same::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION((original::IR.SCALAR_EQUATION).lhs, original.rhs, original.ty,
                                                          original.source, original.attributes)
      equations[i] = same
      keepShape!(shapes::EquationShapes, same, shape)
      for name::Symbol in shape.names
        push!(get!(Vector{Int}, readers, name), i)
      end
      continue
    end
    if original isa IR.WHEN_EQUATION
      #= a when-equation as written (a copy): the structure reads its targets only (`discreteTargets`), and no plan
         its expressions; its values are the simulation's to fold. MSL Rectifier12pulseFFT's realFFT at terminal(),
         802 element assignments of its 4000 samples each (6.4 M nodes): 1.1 s a fold, 4 folds a reduction =#
      equations[i] = IR.copyEquation(original)
      continue
    end
    local eq::IR.Equation = IR.copyEquation(original)
    equations[i] = eq
    IR.mapEquation!((@nospecialize(e::IR.Expression)) -> substitute(e, i), eq)
    readsOf(eq, i)
  end
  #= the unwritten rows stand in `equations` by their folded shapes =#
  (folds !== nothing && !allWritten(equations)) && rowsOf!(shapes::EquationShapes, equations, folds)
  local literalForms::IdDict{ShapeClass, Union{Nothing, Tuple{Int, IR.Expression}}} =
    IdDict{ShapeClass, Union{Nothing, Tuple{Int, IR.Expression}}}()
  local queue = collect(eachindex(equations))
  while !isempty(queue)
    local i = pop!(queue)
    local set::Union{Nothing, Tuple{Symbol, IR.Expression}} =
      isassigned(equations, i) ? setsConstant(equations[i], model.variables) :
      setsConstant((folds::DerivedRows).shapes[i], model.variables, literalForms)
    (set === nothing || haskey(constants, first(set))) && continue
    constants[first(set)] = (last(set), i)
    for j in get(Vector{Int}, readers, first(set))
      j == i && continue
      IR.mapEquation!((@nospecialize(e::IR.Expression)) -> substitute(e, j), equationAt!(shapes, equations, j))
      push!(queue, j)
    end
  end
  local folded::IR.Partition =
    IR.Partition(partition.index, partition.association, partition.unknowns, equations, partition.initialEquations)
  local taken::Set{Symbol} = Set{Symbol}(keys(constants))
  (keep && shapes !== nothing) && (shapes.folded[partition.equations] = (model.variables, folded, taken))
  return (folded, taken)
end

"""
    FoldTemplates()

What the fold of `withKnownValuesAndConstants` makes of the equations of a shape, by the shape's class and what its
references are replaced by (`foldKey`: a parameter's known value, or nothing): the class of the folded equation and,
for each of its references, the position of that name among the unfolded equation's. The fold reads an equation's
names only for those values, so two equations of one class and one key fold to the same equation renamed. `nothing`
for a fold whose result names another reference.
"""
const FoldTemplates = IdDict{ShapeClass, Dict{Vector{Tuple{UInt8, Float64}}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}}

"What the fold replaces each of `names` by: `knownParameter`."
foldKey(names::Vector{Symbol}, variables::IR.VariableSet, values::StartValues)::Vector{Tuple{UInt8, Float64}} =
  Tuple{UInt8, Float64}[knownParameter(n, variables, values) for n in names]

"The folded shape of an unwritten equation of the shape `row` from the templates; `nothing` where there is none yet, or none to use."
function foldedShape!(templates::FoldTemplates, row::EquationShape, variables::IR.VariableSet,
                      values::StartValues)::Union{Nothing, EquationShape}
  local byKey::Union{Nothing, Dict{Vector{Tuple{UInt8, Float64}}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}} =
    get(templates, row.class, nothing)
  byKey === nothing && return nothing
  local found::Union{Nothing, Tuple{ShapeClass, Vector{Int}}} = get(byKey, foldKey(row.names, variables, values), nothing)
  found === nothing && return nothing
  local (class::ShapeClass, positions::Vector{Int}) = found
  return EquationShape(class, Symbol[row.names[k] for k in positions], class.lhs, class.rhs)
end

"The fold of an equation of the shape `row` gave one of the shape `folded`: kept as the template of its class and key (`FoldTemplates`)."
function keepFold!(templates::FoldTemplates, row::EquationShape, folded::Union{Nothing, EquationShape},
                   variables::IR.VariableSet, values::StartValues)::Nothing
  local byKey::Dict{Vector{Tuple{UInt8, Float64}}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}} =
    get!(() -> Dict{Vector{Tuple{UInt8, Float64}}, Union{Nothing, Tuple{ShapeClass, Vector{Int}}}}(), templates, row.class)
  local key::Vector{Tuple{UInt8, Float64}} = foldKey(row.names, variables, values)
  haskey(byKey, key) && return nothing
  if folded === nothing
    byKey[key] = nothing
    return nothing
  end
  local positions::Vector{Int} = Int[IR.shapePosition(row.names, n) for n in folded.names]
  byKey[key] = all(>(0), positions) ? (folded.class, positions) : nothing
  return nothing
end

"""
    functionDefinedValues(partition, known) -> Dict{Symbol, Tuple{Expression, Int}}

The values of `known` (SimCode's: `knownValues`) of the variables a function call defines, each with the index of
its defining equation: `v = f(...)` or `(c, v) = f(...)`, the only equation of `partition` with v on its left (of
two, a connector's `f = 0` and a body's `f = m * resolve2(...)`, the function's is the equation of motion, not the
variable's definition).
"""
function functionDefinedValues(partition::IR.Partition, known::Dict{Symbol, IR.Expression};
                               shapes::Union{Nothing, EquationShapes} = nothing)::Dict{Symbol, Tuple{IR.Expression, Int}}
  local out = Dict{Symbol, Tuple{IR.Expression, Int}}()
  isempty(known) && return out
  local lefts = Dict{Symbol, Vector{Int}}()
  local equations::Vector{IR.Equation} = partition.equations
  for i::Int in eachindex(equations)
    if !isassigned(equations, i)
      #= an equation not written: one reference on its left where its shape's first equation has =#
      local shape::EquationShape = shapeAt!(shapes::EquationShapes, equations, i)::EquationShape
      local left::IR.Expression = shape.class.lhs
      if left isa IR.CREF
        local name::Symbol = shape.names[IR.shapePosition(shape.class.names, left.cref.name)]
        haskey(known, name) && push!(get!(Vector{Int}, lefts, name), i)
      end
      continue
    end
    local eq::IR.Equation = equations[i]
    eq isa IR.SCALAR_EQUATION || continue
    if eq.lhs isa IR.TUPLE
      for target::IR.Expression in (eq.lhs::IR.TUPLE).elements
        noteLeft!(lefts, known, target, i)
      end
    else
      noteLeft!(lefts, known, eq.lhs, i)
    end
  end
  for (name, is) in lefts
    length(is) == 1 || continue
    local i::Int = only(is)
    local rhs::IR.Expression = isassigned(equations, i) ? equations[i].rhs :
                               (shapeAt!(shapes::EquationShapes, equations, i)::EquationShape).class.rhs
    callsFunction(rhs) || continue
    out[name] = (known[name], i)
  end
  return out
end

"The equation `i` among those with `target` on their left (`lefts`), where `known` has a value of it."
function noteLeft!(lefts::Dict{Symbol, Vector{Int}}, known::Dict{Symbol, IR.Expression},
                   @nospecialize(target::IR.Expression), i::Int)::Nothing
  (target isa IR.CREF && haskey(known, target.cref.name)) && push!(get!(Vector{Int}, lefts, target.cref.name), i)
  return nothing
end

"Whether `e` calls a function that is no built-in."
function callsFunction(e::IR.Expression)::Bool
  return IR.anyExp((x::IR.Expression) -> x isa IR.CALL && !x.attributes.builtin, e)
end

"""
    knownParameter(name, variables, values) -> Tuple{UInt8, Float64}

What the fold reads the reference `name` as: a parameter or constant whose value `values` knows as a literal of its
type, (1, x) Real, (2, x) Integer, (3, x) Boolean (x 1 for true); (0, 0) for another name, which stays.
"""
function knownParameter(name::Symbol, variables::IR.VariableSet, values::StartValues)::Tuple{UInt8, Float64}
  local v = get(variables, name, nothing)
  (v === nothing || !(v.kind isa Union{IR.PARAMETER, IR.CONSTANT})) && return (0x00, 0.0)
  local x = values(name)
  x === nothing && return (0x00, 0.0)
  v.ty isa IR.T_REAL && return (0x01, x)
  (v.ty isa IR.T_INTEGER && isinteger(x)) && return (0x02, x)
  v.ty isa IR.T_BOOLEAN && return (0x03, x != 0 ? 1.0 : 0.0)
  return (0x00, 0.0)
end

"A parameter's reference as its literal where `values` knows its value (`knownParameter`); `e` else."
function parameterLiteral(e::IR.CREF, variables::IR.VariableSet, values::StartValues)::IR.Expression
  local (kind::UInt8, x::Float64) = knownParameter(e.cref.name, variables, values)
  kind == 0x01 && return IR.REAL(x)
  kind == 0x02 && return IR.INTEGER(Int(x))
  kind == 0x03 && return IR.BOOLEAN(x != 0)
  return e
end

"""
    setsConstant(eq, variables) -> Union{Nothing, Tuple{Symbol, Expression}}

The algebraic Real variable a scalar equation sets to a literal (`x = 0.0`, `1.0 = x`) and the
literal; `nothing` for another equation.
"""
function setsConstant(eq::IR.Equation, variables::IR.VariableSet)::Union{Nothing, Tuple{Symbol, IR.Expression}}
  eq isa IR.SCALAR_EQUATION || return nothing
  local (x, c) = isLiteral(eq.rhs) ? (eq.lhs, eq.rhs) : isLiteral(eq.lhs) ? (eq.rhs, eq.lhs) : (nothing, nothing)
  x isa IR.CREF || return nothing
  local v = get(variables, x.cref.name, nothing)
  (v !== nothing && v.kind isa Union{IR.ALGEBRAIC, IR.ALGEBRAIC_DER} && v.ty isa IR.T_REAL) || return nothing
  return (x.cref.name, c)
end

"""
    setsConstant(shape, variables, forms) -> Union{Nothing, Tuple{Symbol, Expression}}

`setsConstant` of an equation of the shape `shape` that is not written: its form (a reference on one side, a literal
on the other) is its class's, found once (`forms`: the position of the reference's name and the literal).
"""
function setsConstant(shape::EquationShape, variables::IR.VariableSet,
                      forms::IdDict{ShapeClass, Union{Nothing, Tuple{Int, IR.Expression}}})::Union{Nothing, Tuple{Symbol, IR.Expression}}
  local class::ShapeClass = shape.class
  local found = get(forms, class, missing)
  local form::Union{Nothing, Tuple{Int, IR.Expression}} = found === missing ? (forms[class] = literalForm(class)) : found
  form === nothing && return nothing
  local name::Symbol = shape.names[form[1]]
  local v = get(variables, name, nothing)
  (v !== nothing && v.kind isa Union{IR.ALGEBRAIC, IR.ALGEBRAIC_DER} && v.ty isa IR.T_REAL) || return nothing
  return (name, form[2])
end

"The position of the name `class` sets to a literal, and the literal (`setsConstant`); `nothing` where it sets none."
function literalForm(class::ShapeClass)::Union{Nothing, Tuple{Int, IR.Expression}}
  local (x, c) = isLiteral(class.rhs) ? (class.lhs, class.rhs) : isLiteral(class.lhs) ? (class.rhs, class.lhs) : (nothing, nothing)
  return x isa IR.CREF ? (IR.shapePosition(class.names, x.cref.name), c::IR.Expression) : nothing
end

"""
    evaluate(e, values) -> Union{Nothing, Float64}

The value of the scalar expression `e`, its references by `values(name)` (`time` is 0);
`nothing` where it does not evaluate here (an array, an unknown function, an unknown value). A Boolean one (a literal,
a relation, a logical expression: `evaluateCondition`) as 1 or 0: a Boolean parameter's binding (Buildings Movers'
`haveWMot_nominal = WMot_nominal > eps`, which had no value and was computed at each start).
"""
function evaluate(@nospecialize(e::IR.Expression), values::StartValues)::Union{Nothing, Float64}
  e isa IR.REAL && return e.value
  e isa IR.INTEGER && return Float64(e.value)
  e isa IR.BOOLEAN && return e.value ? 1.0 : 0.0
  if e isa Union{IR.RELATION, IR.LBINARY, IR.LUNARY}
    local holds::Union{Nothing, Bool} = evaluateCondition(e, values)
    return holds === nothing ? nothing : holds ? 1.0 : 0.0
  end
  e isa IR.ENUM_LITERAL && return Float64(e.index)
  if e isa IR.CREF
    e.cref.name === :time && return 0.0
    return values(e.cref.name)
  end
  if e isa IR.BINARY
    local a = evaluate(e.exp1, values)
    local b = evaluate(e.exp2, values)
    (a === nothing || b === nothing) && return nothing
    e.op in (IR.ADD, IR.ADD_EW) && return a + b
    e.op in (IR.SUB, IR.SUB_EW) && return a - b
    e.op in (IR.MUL, IR.MUL_EW) && return a * b
    e.op in (IR.DIV, IR.DIV_EW) && return b == 0 ? nothing : a / b
    e.op in (IR.POW, IR.POW_EW) && return (a < 0 && !isinteger(b)) ? nothing : a ^ b
    return nothing
  end
  if e isa IR.UNARY
    local a = evaluate(e.exp, values)
    return (a === nothing || e.op !== IR.UMINUS) ? nothing : -a
  end
  if e isa IR.IF_EXPRESSION
    local c = evaluateCondition(e.condition, values)
    c === nothing && return nothing
    return evaluate(c ? e.thenExp : e.elseExp, values)
  end
  e isa IR.CAST && return evaluate(e.exp, values)
  e isa IR.CALL && return evaluateCall(e, values)
  if e isa IR.SUBSCRIPTED
    local picked = selectElement(e.exp, e.subscripts, e.ty)
    return picked isa IR.SUBSCRIPTED ? interpretScalar(e, values) : evaluate(picked, values)
  end
  if e isa IR.RECORD_ELEMENT
    local record = asRecord(e.exp)
    return record === nothing ? interpretScalar(e, values) : evaluate(record.elements[e.index], values)
  end
  e isa IR.TUPLE_ELEMENT && return interpretScalar(e, values)
  #= a reduction over elements by an iterator, `sum(opa.lay[i].R for i in 1:3)` (Buildings' MultiLayer: its R, the
     layers' start temperatures from it; Case600FF's rolled conExt elements): run (`reductionValue`) =#
  e isa IR.REDUCTION && return interpretScalar(e, values)
  return nothing
end

const UNARY_MATH = Dict{Symbol, Function}(:sin => sin, :cos => cos, :tan => tan, :asin => asin, :acos => acos,
  :atan => atan, :sinh => sinh, :cosh => cosh, :tanh => tanh, :exp => exp, :log => log, :log10 => log10,
  :sqrt => sqrt, :abs => abs, :sign => sign, :integer => floor, :floor => floor, :ceil => ceil)

"""
    evaluateCall(e, values) -> Union{Nothing, Float64}

A call's value at the start values: a user function by its body where that runs into one
expression (`inlineBody`), a built-in by its Julia counterpart; `nothing` for another call or an
argument without a value (a math function outside its domain).
"""
function evaluateCall(e::IR.CALL, values::StartValues)::Union{Nothing, Float64}
  if !e.attributes.builtin
    local f = get(values.functions, e.name, nothing)
    local body = f === nothing ? nothing : inlineBody(f, e)
    return body === nothing ? interpretScalar(e, values) : evaluate(body, values)
  end
  local n = e.name
  local args = e.arguments
  local math::Union{Nothing, Function} = length(args) == 1 ? get(UNARY_MATH, n, nothing) : nothing
  if math !== nothing
    local a = evaluate(args[1], values)
    a === nothing && return nothing
    return try
      math(a)
    catch err
      #= outside the function's domain at the start values (sqrt of a negative) =#
      err isa DomainError || rethrow()
      nothing
    end
  end
  n in (:noEvent, :homotopy) && return evaluate(args[1], values)
  n === :smooth && return evaluate(args[2], values)
  #= a reduction of an array literal (`each start = sum(m)` on the element view: `sum({m[1], m[2], m[3]})`) =#
  if n in (:sum, :product, :min, :max) && length(args) == 1 && args[1] isa IR.ARRAY && !isempty(args[1].elements)
    local elements::Vector{IR.Expression} = (args[1]::IR.ARRAY).elements
    local terms::Vector{Float64} = Vector{Float64}(undef, length(elements))
    for (k::Int, x::IR.Expression) in enumerate(elements)
      local v::Union{Nothing, Float64} = evaluate(x, values)
      v === nothing && return nothing
      terms[k] = v
    end
    return n === :sum ? sum(terms) : n === :product ? prod(terms) : n === :min ? minimum(terms) : maximum(terms)
  end
  if n in (:min, :max, :atan2, :div, :mod, :rem) && length(args) == 2
    local (a, b) = (evaluate(args[1], values), evaluate(args[2], values))
    (a === nothing || b === nothing) && return nothing
    n === :min && return min(a, b)
    n === :max && return max(a, b)
    n === :atan2 && return atan(a, b)
    b == 0 && return nothing
    n === :div && return trunc(a / b)
    n === :mod && return a - floor(a / b) * b
    return a - trunc(a / b) * b
  end
  return nothing
end

"The value of a Boolean condition at the start; `nothing` where it does not evaluate."
function evaluateCondition(@nospecialize(e::IR.Expression), values::StartValues)::Union{Nothing, Bool}
  e isa IR.BOOLEAN && return e.value
  if e isa IR.RELATION
    local (a, b) = (evaluate(e.exp1, values), evaluate(e.exp2, values))
    (a === nothing || b === nothing) && return nothing
    e.op === IR.LESS && return a < b
    e.op === IR.LESSEQ && return a <= b
    e.op === IR.GREATER && return a > b
    e.op === IR.GREATEREQ && return a >= b
    e.op === IR.EQUAL && return a == b
    e.op === IR.NEQUAL && return a != b
    return nothing
  end
  if e isa IR.LBINARY
    local (a, b) = (evaluateCondition(e.exp1, values), evaluateCondition(e.exp2, values))
    (a === nothing || b === nothing) && return nothing
    return e.op === IR.AND ? (a && b) : (a || b)
  end
  e isa IR.LUNARY && e.op === IR.NOT && (local a = evaluateCondition(e.exp, values); return a === nothing ? nothing : !a)
  e isa IR.CALL && e.attributes.builtin && e.name === :noEvent && return evaluateCondition(e.arguments[1], values)
  if e isa IR.CREF
    local v = evaluate(e, values)
    return v === nothing ? nothing : v != 0
  end
  return nothing
end
