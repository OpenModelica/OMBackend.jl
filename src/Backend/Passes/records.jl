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

"""
    decomposeRecordEquations!(model)

The record equations of the continuous-time partitions (and the structural modes), equations
and initial equations, as the equations of their fields (the previous backend's
decomposeComplexEquation), in place: `lhs = rhs` of a record type is one equation per field,
an array field an array equation, a record field decomposed in turn. A record equation whose
right-hand side is a call stays one (the call's result is assigned whole), as one whose left-hand
side is neither a reference nor a record value. A constant `Complex(re, im)` constructor call is
the record value (`constantRecord`). Those in a for-equation's body and an if-equation's branches:
`bodyRecordEquations`.
"""
function decomposeRecordEquations!(model::IR.Model)::IR.Model
  for p in Iterators.flatten((model.continuous, (m.system for m in model.modes)))
    p.equations = decomposeRecordEquations(p.equations)
    p.initialEquations = decomposeRecordEquations(bindRecordParameters!(model, p.initialEquations))
  end
  return model
end

function decomposeRecordEquations(equations::Vector{IR.Equation})::Vector{IR.Equation}
  any(eq -> eq isa Union{IR.RECORD_EQUATION, IR.FOR_EQUATION, IR.IF_EQUATION} || isRecordArrayEquation(eq), equations) ||
    return equations
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(equations))
  for eq in equations
    #= an equation of two arrays of records is lowered as a record equation (of the array type): an array equation =#
    (eq isa IR.RECORD_EQUATION && eq.ty isa IR.T_ARRAY && IR.elementType(eq.ty) isa IR.T_RECORD) &&
      (eq = IR.ARRAY_EQUATION(eq.lhs, eq.rhs, eq.ty, eq.source, eq.attributes))
    if eq isa IR.RECORD_EQUATION
      local (lhs, rhs) = (constantRecord(recordElement(eq.lhs)), constantRecord(recordElement(eq.rhs)))
      if lhs !== eq.lhs || rhs !== eq.rhs
        eq = IR.RECORD_EQUATION(lhs, rhs, eq.ty, eq.size, eq.source, eq.attributes)
      end
      if !(rhs isa IR.CALL)
        append!(out, recordEquations(lhs, rhs, eq.source))
        continue
      end
    elseif eq isa IR.FOR_EQUATION
      local bindings::Union{Nothing, Vector{IR.Equation}} = unrolledElementBindings(eq)
      if bindings !== nothing
        append!(out, decomposeRecordEquations(bindings))
        continue
      end
      push!(out, IR.FOR_EQUATION(eq.iterator, bodyRecordEquations(eq.body), eq.source, eq.attributes))
      continue
    elseif eq isa IR.IF_EQUATION
      #= its branches as a for-equation's body: nothing splits a record equation in them later =#
      append!(out, bodyRecordEquations(IR.Equation[eq]))
      continue
    elseif eq isa IR.ARRAY_EQUATION
      local paired::Union{Nothing, Vector{IR.Equation}} = pairedElementEquations(eq)
      if paired !== nothing
        append!(out, decomposeRecordEquations(paired))
        continue
      end
      local fields::Union{Nothing, Vector{IR.Equation}} = recordArrayEquations(eq)
      if fields !== nothing
        append!(out, fields)
        continue
      end
    end
    push!(out, eq)
  end
  return out
end

"""
`x[i]` of an array of records `x` as the reference to its element, whose fields are variables' elements (`x.p[i]`), where
the frontend writes it as a subscripted expression; another expression itself. MSL RoomCO2's `states[1] =
setState_phX(...)`: `expandEquations` took the record for an array of its three fields, and left the mass fractions out.
"""
function recordElement(e::IR.Expression)::IR.Expression
  (e isa IR.SUBSCRIPTED && e.exp isa IR.CREF && e.exp.ty isa IR.T_ARRAY) || return e
  local record::IR.ModelicaType = IR.elementType(e.exp.ty)
  local part::IR.CrefPart = e.exp.cref.parts[end]
  #= the dimensions are the last part's own, not a component array's before it =#
  (record isa IR.T_RECORD && isempty(IR.partSubscripts(part)) && part.ty isa IR.T_ARRAY &&
   length(e.subscripts) == length(part.ty.dimensions) == length(e.exp.ty.dimensions)) || return e
  return IR.CREF(IR.withLastSubscripts(e.exp.cref, e.subscripts), record)
end

"Whether `eq` is an array equation of records (arrays kept: `c.Phi = c.port_p.Phi` of a component array)."
isRecordArrayEquation(eq::IR.Equation)::Bool = eq isa IR.ARRAY_EQUATION && IR.elementType(eq.ty) isa IR.T_RECORD

"""
    recordArrayEquations(eq) -> Union{Nothing, Vector{Equation}}

The equation `eq` of two arrays of records, both references, as the array equations of their fields (`c.Phi.re =
c.port_p.Phi.re`: the variables of an array of records are its fields' arrays); `nothing` for another equation, or a
record with an array or record field. Left whole, `expandEquations` wrote one equation of a record per element,
which the structure reads as one row for the two unknowns (MSL FundamentalWave: 12 unknowns over the rows).
"""
function recordArrayEquations(eq::IR.ARRAY_EQUATION)::Union{Nothing, Vector{IR.Equation}}
  local element::IR.ModelicaType = IR.elementType(eq.ty)
  (element isa IR.T_RECORD && eq.lhs isa IR.CREF && eq.rhs isa IR.CREF) || return nothing
  any(f -> f.ty isa Union{IR.T_RECORD, IR.T_ARRAY}, element.fields) && return nothing
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(element.fields))
  for (k::Int, field::IR.Field) in enumerate(element.fields)
    local ty::IR.ModelicaType = IR.T_ARRAY(field.ty, eq.ty.dimensions)
    out[k] = IR.ARRAY_EQUATION(fieldExpression(eq.lhs, field.name, ty), fieldExpression(eq.rhs, field.name, ty), ty,
                               eq.source, eq.attributes)
  end
  return out
end

"""
    bindRecordParameters!(model, initial) -> Vector{Equation}

The initial equations that are a Complex parameter's binding as omc writes it with the arrays kept, made that binding
again; the other initial equations are returned. Of a parameter, `Z = Complex(R, X)`, `Z.re` and `Z.im` with fixed =
false (OpenIPSL's machines: starts from a chain of such parameters); of a parameter array a for-equation
(`unrolledElementBindings`: `for i in 1:n loop c[i].N = {a, b}; end for`, the parts `c.N.re` and `c.N.im` parameters
with fixed = false), the parts' arrays bound, `c.N.re = {a.re, b.re}`. Where the values are of Complex operations (`complexParts`) of parameters the translation
knows (none with fixed = false). omc scalarizing writes the same bindings (`N.im = 0.0`). With the values known the
translation sees the elements that are zero: MSL FundamentalWave's converter, `N[1].im` at the orientation 0, by
which the flux's derivative is not solved (as an initial equation's unknown the divisor was 0 at the start: the
derivative NaN, the solver's DtNaN).
"""
function bindRecordParameters!(model::IR.Model, initial::Vector{IR.Equation})::Vector{IR.Equation}
  any(eq -> eq isa Union{IR.FOR_EQUATION, IR.RECORD_EQUATION}, initial) || return initial
  local left::Vector{IR.Equation} = initial
  #= one may read another that a later equation binds: until none is bound =#
  while true
    local kept::Vector{IR.Equation} = IR.Equation[eq for eq in left if !boundRecordParameter!(model, eq)]
    length(kept) == length(left) && return kept
    left = kept
  end
end

"Whether the initial equation `eq` was made the bindings of a Complex parameter's, or parameter array's, parts (`bindRecordParameters!`)."
boundRecordParameter!(::IR.Model, ::IR.Equation)::Bool = false

function boundRecordParameter!(model::IR.Model, eq::IR.RECORD_EQUATION)::Bool
  local lhs::IR.Expression = eq.lhs
  (lhs isa IR.CREF && isComplexType(lhs.ty)) || return false
  local fields::Vector{IR.Variable} = freeComplexParts(model, lhs.cref)
  (length(fields) == 2 && all(v::IR.Variable -> v.ty isa IR.T_REAL, fields)) || return false
  local value::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(constantRecord(eq.rhs))
  value === nothing && return false
  all(part::IR.Expression -> isOfKnownParameters(model, part), value) || return false
  foreach(bindParameter!, fields, value)
  return true
end

function boundRecordParameter!(model::IR.Model, eq::IR.FOR_EQUATION)::Bool
  local elements::Union{Nothing, Vector{IR.Equation}} = unrolledElementBindings(eq)
  elements === nothing && return false
  local n::Int = length(elements)
  local parts::Vector{NTuple{2, IR.Expression}} = Vector{NTuple{2, IR.Expression}}(undef, n)
  local whole::Union{Nothing, IR.ComponentRef} = nothing
  for (k, element) in enumerate(elements)
    local lhs::IR.Expression = (element::IR.RECORD_EQUATION).lhs
    (lhs isa IR.CREF && isComplexType(lhs.ty)) || return false
    #= `c[k].N`: one subscript, the iteration's =#
    local subscripts::Vector{IR.Subscript} = IR.Subscript[s for part in lhs.cref.parts for s in part.subscripts]
    (length(subscripts) == 1 && IR.literalIndex(subscripts[1]) == k) || return false
    local array::IR.ComponentRef = IR.withoutSubscripts(lhs.cref)
    (whole === nothing || whole.name === array.name) || return false
    whole = array
    local value::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(constantRecord(element.rhs))
    (value !== nothing && all(part::IR.Expression -> isOfKnownParameters(model, part), value)) || return false
    parts[k] = value
  end
  whole === nothing && return false
  local fields::Vector{IR.Variable} = freeComplexParts(model, whole)
  length(fields) == 2 || return false
  for v in fields
    local ty::IR.ModelicaType = v.ty
    (ty isa IR.T_ARRAY && length(ty.dimensions) == 1 && IR.dimensionSize(ty.dimensions[1]) == n) || return false
  end
  for (j, v) in enumerate(fields)
    bindParameter!(v, IR.ARRAY(IR.Expression[parts[k][j] for k in 1:n], v.ty::IR.T_ARRAY))
  end
  return true
end

"The parameters `c.re` and `c.im`, both without a binding and with fixed = false; none where one is another variable."
function freeComplexParts(model::IR.Model, c::IR.ComponentRef)::Vector{IR.Variable}
  local fields::Vector{IR.Variable} = IR.Variable[]
  for field in (:re, :im)
    local name::Symbol = IR.withField(c, field, IR.T_REAL()).name
    local v::Union{Nothing, IR.Variable} = get(model.variables, name, nothing)
    (v !== nothing && v.kind isa IR.PARAMETER && v.binding === nothing) || return IR.Variable[]
    local fixed::Union{Nothing, IR.Expression} = v.attributes.fixed
    (fixed isa IR.BOOLEAN && !fixed.value) || return IR.Variable[]
    push!(fields, v)
  end
  return fields
end

"Whether `value` reads parameters the translation knows and nothing else: none with fixed = false, also in their bindings."
function isOfKnownParameters(model::IR.Model, value::IR.Expression)::Bool
  local other::Bool = IR.anyExp(value) do x::IR.Expression
    x isa IR.CREF || return false
    return !all(v::Union{Nothing, IR.Variable} -> v !== nothing && v.kind isa IR.PARAMETER, referencedVariables(model, x))
  end
  return !other && !IndexReduction.readsFreeParameter(value, model.variables, Set{Symbol}())
end

"The variables of the reference `x`: its own, a component array's for an element of it, or a Complex one's two parts."
function referencedVariables(model::IR.Model, x::IR.CREF)::Vector{Union{Nothing, IR.Variable}}
  local v::Union{Nothing, IR.Variable} = get(model.variables, x.cref.name, nothing)
  (v === nothing && IR.hasSubscripts(x.cref)) && (v = get(model.variables, IR.withoutSubscripts(x.cref).name, nothing))
  (v === nothing && isComplexType(x.ty)) || return Union{Nothing, IR.Variable}[v]
  local parts::NTuple{2, IR.Expression} = complexParts(x)::NTuple{2, IR.Expression}
  return Union{Nothing, IR.Variable}[get(model.variables, (part::IR.CREF).cref.name, nothing) for part in parts]
end

"The parameter `v` bound to `value`, fixed."
function bindParameter!(v::IR.Variable, value::IR.Expression)::Nothing
  v.binding = value
  local a::IR.VariableAttributes = v.attributes
  v.attributes = IR.VariableAttributes(a.start, nothing, a.nominal, a.min, a.max, a.unit, a.displayUnit, a.quantity,
                                       a.stateSelect)
  return nothing
end

"""
    pairedIndices(c, n) -> Union{Nothing, Tuple{Int, Int, Vector{Int}}}

Of a reference `c.plug.pin[{1, 2, 3}].v` to the elements of the component array `c[n]`: the part of the array (not
subscripted, of the one dimension `n`), the later part subscripted by a vector of `n` Integer literals, and the
vector; nothing for another reference.
"""
function pairedIndices(c::IR.ComponentRef, n::Int)::Union{Nothing, Tuple{Int, Int, Vector{Int}}}
  local (array::Int, sliced::Int) = (0, 0)
  local indices::Vector{Int} = Int[]
  for (k, part) in enumerate(c.parts)
    if isempty(part.subscripts)
      (sliced == 0 && part.ty isa IR.T_ARRAY) || continue
      (array == 0 && length(part.ty.dimensions) == 1 && IR.dimensionSize(part.ty.dimensions[1]) == n) || return nothing
      array = k
    else
      local sub::IR.Subscript = part.subscripts[1]
      (sliced == 0 && array != 0 && length(part.subscripts) == 1 && sub isa IR.SLICE) || return nothing
      local values::IR.Expression = sub.exp
      (values isa IR.ARRAY && length(values.elements) == n && all(x -> x isa IR.INTEGER, values.elements)) ||
        return nothing
      indices = Int[(x::IR.INTEGER).value for x in values.elements]
      sliced = k
    end
  end
  return sliced == 0 ? nothing : (array, sliced, indices)
end

"""
    pairedElementEquations(eq) -> Union{Nothing, Vector{Equation}}

An array equation of the one dimension of a component array `c[n]`, a side of which refers to `c` whole and to a later
part by a vector of `n` literal indices (`pairedIndices`): one equation per element, `c[i].plug.pin[k[i]].v =
c[i].pin_p.v`; nothing for another. With the arrays kept omc writes the equation `pin_p.v = plug.pin[k].v` of the
components `c[i]` so, the parameter `k` as the vector of its values (`c.plug.pin[{1, 2, 3}].v = c.pin_p.v`: MSL
QuasiStatic's PlugToPins). The equation's type has one dimension, so the vector pairs with the components; as a slice
the reference had two.
"""
function pairedElementEquations(eq::IR.ARRAY_EQUATION)::Union{Nothing, Vector{IR.Equation}}
  length(eq.ty.dimensions) == 1 || return nothing
  local n::Union{Nothing, Int} = IR.dimensionSize(eq.ty.dimensions[1])
  n === nothing && return nothing
  local (lhs::IR.Expression, rhs::IR.Expression) = (eq.lhs, eq.rhs)
  local l = lhs isa IR.CREF ? pairedIndices(lhs.cref, n) : nothing
  local r = rhs isa IR.CREF ? pairedIndices(rhs.cref, n) : nothing
  (l === nothing && r === nothing) && return nothing
  local element::IR.ModelicaType = IR.elementType(eq.ty)
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, n)
  for i in 1:n
    local a::IR.Expression = l === nothing ? elementOf(lhs, Int[i]) : pairedElement(lhs::IR.CREF, l, i, element)
    local b::IR.Expression = r === nothing ? elementOf(rhs, Int[i]) : pairedElement(rhs::IR.CREF, r, i, element)
    out[i] = element isa IR.T_RECORD ?
             IR.RECORD_EQUATION(a, b, element, length(element.fields), eq.source, eq.attributes) :
             IR.SCALAR_EQUATION(a, b, element, eq.source, eq.attributes)
  end
  return out
end

"The element `i` of a reference of `pairedIndices` `at`: `c[i].plug.pin[k[i]].v`, of the type `ty`."
function pairedElement(e::IR.CREF, at::Tuple{Int, Int, Vector{Int}}, i::Int, ty::IR.ModelicaType)::IR.CREF
  local parts::Vector{IR.CrefPart} = copy(e.cref.parts)
  local (array::Int, sliced::Int, indices::Vector{Int}) = at
  parts[array] = IR.CrefPart(parts[array].name, IR.Subscript[IR.INDEX(IR.INTEGER(i))], parts[array].ty)
  parts[sliced] = IR.CrefPart(parts[sliced].name, IR.Subscript[IR.INDEX(IR.INTEGER(indices[i]))], parts[sliced].ty)
  return IR.CREF(IR.ComponentRef(parts), ty)
end

"""
    unrolledElementBindings(eq) -> Union{Nothing, Vector{Equation}}

A for-equation of one record equation whose left side is a record and whose right side is an array value with one
record per iteration: one record equation per iteration, `c[k].N = <element k>`; nothing for another. With the arrays
kept omc writes the binding of a component array's record parameter so, the value not subscripted by the iterator
(`for i in 1:3 loop c[i].N = {a, b, c}; end for`: MSL FundamentalWave's SinglePhaseElectroMagneticConverter, `N` with
`fixed = false`); a record against an array of records has no other reading.
"""
function unrolledElementBindings(eq::IR.FOR_EQUATION)::Union{Nothing, Vector{IR.Equation}}
  length(eq.body) == 1 || return nothing
  local body::IR.Equation = eq.body[1]
  body isa IR.RECORD_EQUATION || return nothing
  local (lhs::IR.Expression, rhs::IR.Expression) = (body.lhs, body.rhs)
  (IR.typeOf(lhs) isa IR.T_RECORD && rhs isa IR.ARRAY) || return nothing
  all((x::IR.Expression) -> IR.typeOf(x) isa IR.T_RECORD, rhs.elements) || return nothing
  local range::IR.Expression = eq.iterator.range
  range isa IR.RANGE || return nothing
  local values::Union{Nothing, Vector{Int}} = rangeValues(range)
  (values !== nothing && values == 1:length(rhs.elements)) || return nothing
  local out::Vector{IR.Equation} = Vector{IR.Equation}(undef, length(values))
  local at::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for k in values
    at[eq.iterator.name] = k
    out[k] = IR.RECORD_EQUATION(substituteIterators(lhs, at), substituteIterators(rhs.elements[k], at), body.ty,
                                body.size, body.source, body.attributes)
  end
  return out
end

"""
    bodyRecordEquations(body) -> Vector{Equation}

The equations of a for-equation's body (arrays kept: a source loop, a component array's equations) with its record
equations as the equations of their fields, in nested for- and if-equations too: a Complex one by its real and
imaginary parts (`complexEquations`), another whose right-hand side is a reference or a record value by
`recordEquations`; one of another value (a call's result) stays. At the top level a record equation of a call
stays whole for `expandEquations`, which writes `r.f = call[k]`; in a body nothing splits it later, and the array
form of index reduction has no record equations (MSL QuasiStatic and FundamentalWave: `i[j] = if j == k then
-pin_p.i else Complex(0)`, `V_m = (2.0/pi)*N*i`).
"""
function bodyRecordEquations(body::Vector{IR.Equation})::Vector{IR.Equation}
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(body))
  for eq in body
    if eq isa IR.RECORD_EQUATION
      local parts::Union{Nothing, Vector{IR.Equation}} = complexEquations(eq)
      local (lhs::IR.Expression, rhs::IR.Expression) = (constantRecord(eq.lhs), constantRecord(eq.rhs))
      if parts !== nothing
        append!(out, parts)
      elseif rhs isa Union{IR.CREF, IR.RECORD}
        append!(out, recordEquations(lhs, rhs, eq.source))
      else
        #= of another value with a record reference on a side (a call's result: a component array's
           `ele[i].sta_start = Medium.setState_pTX(...)`): by the reference's fields, `r.f = call[k]`, as
           `expandEquations` writes one at the top level (`fieldEquations`); nothing splits it later =#
        local byField::Union{Nothing, Vector{IR.Equation}} = fieldEquations(eq)
        byField === nothing ? push!(out, eq) : append!(out, byField)
      end
    elseif eq isa IR.FOR_EQUATION
      local bindings::Union{Nothing, Vector{IR.Equation}} = unrolledElementBindings(eq)
      bindings === nothing ?
        push!(out, IR.FOR_EQUATION(eq.iterator, bodyRecordEquations(eq.body), eq.source, eq.attributes)) :
        append!(out, bodyRecordEquations(bindings))
    elseif eq isa IR.IF_EQUATION
      local branches::Vector{IR.EquationBranch} =
        IR.EquationBranch[IR.EquationBranch(b.condition, bodyRecordEquations(b.equations)) for b in eq.branches]
      push!(out, IR.IF_EQUATION(branches, bodyRecordEquations(eq.elseEquations), eq.source, eq.attributes))
    elseif eq isa IR.ARRAY_EQUATION
      local fields::Union{Nothing, Vector{IR.Equation}} = recordArrayEquations(eq)
      fields === nothing ? push!(out, eq) : append!(out, fields)
    else
      push!(out, eq)
    end
  end
  return out
end

"""
The Complex equation `eq` as the equations of its real and imaginary parts; `nothing` where a side has no parts
(`complexParts`).
"""
function complexEquations(eq::IR.RECORD_EQUATION)::Union{Nothing, Vector{IR.Equation}}
  local l::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(eq.lhs)
  l === nothing && return nothing
  local r::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(eq.rhs)
  r === nothing && return nothing
  return IR.Equation[IR.SCALAR_EQUATION(l[1], r[1], IR.T_REAL(), eq.source, eq.attributes),
                     IR.SCALAR_EQUATION(l[2], r[2], IR.T_REAL(), eq.source, eq.attributes)]
end

"A record type of the fields `re` and `im`: Complex, or a type that extends it."
isComplexType(ty::IR.ModelicaType)::Bool =
  ty isa IR.T_RECORD && length(ty.fields) == 2 && ty.fields[1].name === :re && ty.fields[2].name === :im

"""
Whether the call `e` is an operation of Complex values the parts of whose result `complexParts` writes: a function of
Complex or of Modelica.ComplexMath, or an operator of a type that extends Complex, with a Complex result.
"""
function isComplexOperation(e::IR.CALL)::Bool
  isComplexType(e.ty) || return false
  local name::String = String(e.name)
  return name == "Complex" || startswith(name, "Complex.") || startswith(name, "Complex_") ||
         startswith(name, "Modelica.ComplexMath.") ||
         startswith(name, "Modelica_ComplexMath_") || occursin(r"'(\*|\+|-|/|constructor)'", name)
end

"""
The operation of an operator record's function: the last part of its name (`Complex.'*'.multiply`: `multiply`;
`Complex.'+'`: `'+'`).
"""
function complexOperation(name::Symbol)::String
  local s::String = String(name)
  local k::Union{Nothing, Int} = findlast(c::Char -> c === '.' || c === '_', s)
  return k === nothing ? s : s[k + 1:end]
end

"""
    lowerComplexProjections!(model) -> Model

The Real projections of Complex values in the equations of `model`'s continuous partitions, and in its variables'
bindings and starts, as arithmetic on the parts (`complexProjection`), for a model with its arrays kept: the array code has no Complex values, and a
projection's argument is a reference to a record (`abs_V_m = Modelica.ComplexMath.'abs'(V_m)`: "unknown variable
converter_s[1].V_m"). The scalarized model's are lowered on its simulation code
(`SimCode.lowerComplexOperatorRecords`).
"""
function lowerComplexProjections!(model::IR.Model)::IR.Model
  for p in model.continuous
    foreach(eq -> mapRoots!(withComplexProjections, eq), p.equations)
    foreach(eq -> mapRoots!(withComplexProjections, eq), p.initialEquations)
  end
  for v::IR.Variable in model.variables
    v.binding === nothing || (v.binding = withComplexProjections(v.binding))
    local a::IR.VariableAttributes = v.attributes
    a.start === nothing && continue
    local start::IR.Expression = withComplexProjections(a.start)
    start === a.start || (v.attributes = IR.VariableAttributes(start, a.fixed, a.nominal, a.min, a.max, a.unit,
                                                               a.displayUnit, a.quantity, a.stateSelect))
  end
  return model
end

"`e` with its projections of Complex values lowered (`complexProjection`), top-down."
function withComplexProjections(@nospecialize(e::IR.Expression))::IR.Expression
  local p::Union{Nothing, IR.Expression} = complexProjection(e)
  return IR.mapChildren(withComplexProjections, p === nothing ? e : p)
end

"""
    complexProjection(e) -> Union{Nothing, Expression}

The Real value of a projection of a Complex value by its parts (`complexParts`): a field `re` or `im` of an
operation's result; `Modelica.ComplexMath.real` and `imag`; the absolute value (`'abs'`, `abs`:
`(re^2 + im^2)^0.5`, as MSL); the argument (`arg(c)`, `arg(c, phi0)` in `(phi0 - pi, phi0 + pi]`: MSL's
`atan3`). `nothing` for another expression.
"""
function complexProjection(@nospecialize(e::IR.Expression))::Union{Nothing, IR.Expression}
  if e isa IR.RECORD_ELEMENT
    (e.field in (:re, :im) && e.exp isa Union{IR.CALL, IR.IF_EXPRESSION, IR.RECORD}) || return nothing
    local parts::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.exp)
    return parts === nothing ? nothing : e.field === :re ? parts[1] : parts[2]
  elseif e isa Union{IR.TUPLE_ELEMENT, IR.SUBSCRIPTED}
    #= a Complex operation's result by position, the form the record equations give `y = a * b` of Complex values
       (`y.re = Complex.'*'.multiply(a, b)[1]`). Not a function of a library whose body decides its value (the scalar
       product of Complex vectors conjugates its first argument in MSL 4, not in MSL 3): the array code calls it =#
    (e.exp isa IR.CALL && isComplexOperation(e.exp)) || return nothing
    local position::Union{Nothing, Int} = e isa IR.TUPLE_ELEMENT ? e.index :
      length(e.subscripts) == 1 ? IR.literalIndex(e.subscripts[1]) : nothing
    (position === nothing || !(position in (1, 2))) && return nothing
    local byPosition::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.exp)
    return byPosition === nothing ? nothing : byPosition[position]
  end
  (e isa IR.CALL && !isempty(e.arguments) && !isComplexType(e.ty)) || return nothing
  local name::String = String(e.name)
  (startswith(name, "Modelica.ComplexMath.") || startswith(name, "Modelica_ComplexMath_")) || return nothing
  local op::String = complexOperation(e.name)
  op in ("'abs'", "abs", "arg", "real", "imag") || return nothing
  local c::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.arguments[1])
  c === nothing && return nothing
  op == "real" && return c[1]
  op == "imag" && return c[2]
  if op != "arg"
    local squares::IR.Expression = realBinary(realBinary(c[1], IR.POW, IR.REAL(2.0)), IR.ADD,
                                              realBinary(c[2], IR.POW, IR.REAL(2.0)))
    return realBinary(squares, IR.POW, IR.REAL(0.5))
  end
  local w::IR.Expression = IR.CALL(:atan2, IR.Expression[c[2], c[1]], IR.T_REAL(), IR.BUILTIN_CALL)
  local phi0::Union{Nothing, IR.Expression} = length(e.arguments) >= 2 ? e.arguments[2] : nothing
  (phi0 === nothing || (phi0 isa Union{IR.REAL, IR.INTEGER} && iszero(phi0.value))) && return w
  #= MSL Math.atan3: w + 2pi * integer((pi + phi0 - w) / (2pi)) =#
  local turns::IR.Expression =
    IR.CALL(:integer, IR.Expression[realBinary(realBinary(IR.REAL(Float64(pi)), IR.ADD, realBinary(phi0, IR.SUB, w)),
                                               IR.DIV, IR.REAL(2pi))], IR.T_INTEGER(), IR.BUILTIN_CALL)
  return realBinary(w, IR.ADD, realBinary(IR.REAL(2pi), IR.MUL, turns))
end

realNegation(v::IR.Expression)::IR.Expression = IR.UNARY(IR.UMINUS, v, IR.T_REAL())
realBinary(l::IR.Expression, op::IR.Op, r::IR.Expression)::IR.Expression = IR.BINARY(l, op, r, IR.T_REAL())

"""
    complexParts(e) -> Union{Nothing, Tuple{Expression, Expression}}

The real and imaginary parts of the Complex value `e`: of a reference its fields, of a record value its elements, of
an if-expression those of its branches, of an operator record's call (`fromReal`, `fromPolar`, `conj`, negation, `+`,
`-`, `*`, `/`, `exp`) Real arithmetic on its operands' parts, as SimCode's `complexParts` writes them for the scalarized
model; `nothing` for another expression (a function's Complex result).
"""
function complexParts(e::IR.Expression)::Union{Nothing, NTuple{2, IR.Expression}}
  local real::IR.ModelicaType = IR.T_REAL()
  if e isa IR.CREF
    isComplexType(IR.typeOf(e)) || return nothing
    return (fieldExpression(e, :re, real), fieldExpression(e, :im, real))
  elseif e isa IR.RECORD
    (isComplexType(e.ty) && length(e.elements) == 2) || return nothing
    return (e.elements[1], e.elements[2])
  elseif e isa IR.IF_EXPRESSION
    local a::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.thenExp)
    a === nothing && return nothing
    local b::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.elseExp)
    b === nothing && return nothing
    return (IR.IF_EXPRESSION(e.condition, a[1], b[1], real), IR.IF_EXPRESSION(e.condition, a[2], b[2], real))
  end
  #= the constructor of a record type that extends Complex, `Modelica.Units.SI.ComplexVoltage(re, im)` =#
  (e isa IR.CALL && isComplexType(e.ty) && length(e.arguments) == 2 && e.name === (e.ty::IR.T_RECORD).name) &&
    return (e.arguments[1], e.arguments[2])
  (e isa IR.CALL && isComplexOperation(e)) || return nothing
  local op::String = complexOperation(e.name)
  local n::Int = length(e.arguments)
  (op == "fromReal" && 1 <= n <= 2) && return (e.arguments[1], n == 2 ? e.arguments[2] : IR.REAL(0.0))
  #= the record's constructor, `Complex(re, im)` =#
  (e.name === :Complex && n == 2) && return (e.arguments[1], e.arguments[2])
  if op == "fromPolar" && n == 2
    #= of the length and the angle: Real arguments =#
    local (len::IR.Expression, phi::IR.Expression) = (e.arguments[1], e.arguments[2])
    return (realBinary(len, IR.MUL, IR.CALL(:cos, IR.Expression[phi], real, IR.BUILTIN_CALL)),
            realBinary(len, IR.MUL, IR.CALL(:sin, IR.Expression[phi], real, IR.BUILTIN_CALL)))
  end
  (1 <= n <= 2) || return nothing
  local x::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.arguments[1])
  x === nothing && return nothing
  if n == 1
    op == "conj" && return (x[1], realNegation(x[2]))
    op in ("negate", "'-'") && return (realNegation(x[1]), realNegation(x[2]))
    if op == "exp"
      local magnitude::IR.Expression = IR.CALL(:exp, IR.Expression[x[1]], real, IR.BUILTIN_CALL)
      return (realBinary(magnitude, IR.MUL, IR.CALL(:cos, IR.Expression[x[2]], real, IR.BUILTIN_CALL)),
              realBinary(magnitude, IR.MUL, IR.CALL(:sin, IR.Expression[x[2]], real, IR.BUILTIN_CALL)))
    end
    return nothing
  end
  local y::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e.arguments[2])
  y === nothing && return nothing
  op in ("add", "'+'") && return (realBinary(x[1], IR.ADD, y[1]), realBinary(x[2], IR.ADD, y[2]))
  op in ("subtract", "'-'") && return (realBinary(x[1], IR.SUB, y[1]), realBinary(x[2], IR.SUB, y[2]))
  op in ("multiply", "'*'") &&
    return (realBinary(realBinary(x[1], IR.MUL, y[1]), IR.SUB, realBinary(x[2], IR.MUL, y[2])),
            realBinary(realBinary(x[1], IR.MUL, y[2]), IR.ADD, realBinary(x[2], IR.MUL, y[1])))
  if op in ("divide", "'/'")
    local den::IR.Expression = realBinary(realBinary(y[1], IR.MUL, y[1]), IR.ADD, realBinary(y[2], IR.MUL, y[2]))
    return (realBinary(realBinary(realBinary(x[1], IR.MUL, y[1]), IR.ADD, realBinary(x[2], IR.MUL, y[2])), IR.DIV, den),
            realBinary(realBinary(realBinary(x[2], IR.MUL, y[1]), IR.SUB, realBinary(x[1], IR.MUL, y[2])), IR.DIV, den))
  end
  return nothing
end

"""
    recordEquations(lhs, rhs, source)

`lhs = rhs` of a record type as the equations of its fields. The record type is the
left-hand side's or the right-hand side's (of a reference, a call, a record value); without
one, or with a left-hand side that is not a reference or a record value, the record equation
itself.
"""
function recordEquations(lhs::IR.Expression, rhs::IR.Expression, source::IR.Source)::Vector{IR.Equation}
  local ty = something(recordTypeOf(lhs), recordTypeOf(rhs), Some(nothing))
  ty === nothing && return IR.Equation[IR.RECORD_EQUATION(lhs, rhs, IR.typeOf(lhs), 1, source, IR.DEFAULT_ATTRIBUTES)]
  (lhs isa IR.CREF || lhs isa IR.RECORD) ||
    return IR.Equation[IR.RECORD_EQUATION(lhs, rhs, ty, length(ty.fields), source, IR.DEFAULT_ATTRIBUTES)]
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(ty.fields))
  for field in ty.fields
    local l = fieldExpression(lhs, field.name, field.ty)
    local r = fieldExpression(rhs, field.name, field.ty)
    if field.ty isa IR.T_ARRAY
      push!(out, IR.ARRAY_EQUATION(l, r, field.ty, source, IR.DEFAULT_ATTRIBUTES))
    elseif field.ty isa IR.T_RECORD
      append!(out, recordEquations(l, r, source))
    else
      push!(out, IR.SCALAR_EQUATION(l, r, field.ty, source, IR.DEFAULT_ATTRIBUTES))
    end
  end
  return out
end

"The record type of a reference, a call or a record value; `nothing` for another expression."
function recordTypeOf(e::IR.Expression)::Union{Nothing, IR.T_RECORD}
  (e isa IR.CREF || e isa IR.CALL || e isa IR.RECORD) || return nothing
  local ty = IR.typeOf(e)
  return ty isa IR.T_RECORD ? ty : nothing
end

const COMPLEX_CONJ = (Symbol("Modelica.ComplexMath.conj"), :Modelica_ComplexMath_conj)
const COMPLEX_FROM_REAL = (Symbol("Complex.'constructor'.fromReal"), Symbol("Complex_'constructor'_fromReal"),
                           :Complex_constructor_fromReal)

"""
    constantRecord(e)

A call of Complex's constructor with literal arguments as the record value `Complex(re, im)`, as the frontend's
constant evaluation writes it where it scalarizes; any other expression itself.
"""
function constantRecord(e::IR.Expression)::IR.Expression
  (e isa IR.CALL && e.name in COMPLEX_FROM_REAL && e.ty isa IR.T_RECORD && length(e.ty.fields) == 2) || return e
  (1 <= length(e.arguments) <= 2 && all(a -> a isa IR.REAL || a isa IR.INTEGER, e.arguments)) || return e
  local re::IR.Expression = IR.REAL(Float64(e.arguments[1].value))
  local im::IR.Expression = length(e.arguments) == 2 ? IR.REAL(Float64(e.arguments[2].value)) : IR.REAL(0.0)
  return IR.RECORD(IR.Expression[re, im], e.ty)
end

"""
    fieldExpression(e, name, ty)

The field `name` (of type `ty`) of the record expression `e`: of a reference, the reference
with the field as a part; of a record value, its element; of an if-expression, the field of
each branch; of `Modelica.ComplexMath.conj(c)`, `c.re` and `-c.im`; of an inlined
`Complex(re, im)` (its constructor `fromReal`), the argument; of another operation of Complex values, its part
(`complexParts`).
"""
function fieldExpression(e::IR.Expression, name::Symbol, ty::IR.ModelicaType)::IR.Expression
  if e isa IR.CREF
    return IR.CREF(IR.withField(e.cref, name, ty), ty)
  elseif e isa IR.RECORD
    local k = findfirst(f -> f.name === name, e.ty.fields)
    k === nothing && unsupported("a record value without the field $(name)", IR.toString(e))
    return e.elements[k]
  elseif e isa IR.IF_EXPRESSION
    return IR.IF_EXPRESSION(e.condition, fieldExpression(e.thenExp, name, ty), fieldExpression(e.elseExp, name, ty), ty)
  elseif e isa IR.CALL && e.name in COMPLEX_CONJ && !isempty(e.arguments)
    name === :re && return fieldExpression(e.arguments[1], :re, ty)
    name === :im && return IR.UNARY(IR.UMINUS, fieldExpression(e.arguments[1], :im, ty), ty)
    unsupported("the field $(name) of conj(), not re or im", IR.toString(e))
  elseif e isa IR.CALL && e.name in COMPLEX_FROM_REAL
    name === :re && return isempty(e.arguments) ? e : e.arguments[1]
    name === :im && return length(e.arguments) >= 2 ? e.arguments[2] : IR.REAL(0.0)
    unsupported("the field $(name) of Complex(), not re or im", IR.toString(e))
  elseif e isa IR.CALL && name in (:re, :im)
    #= of another Complex operation, its part (`(-i0).re` in a branch of an if-expression) =#
    local parts::Union{Nothing, NTuple{2, IR.Expression}} = complexParts(e)
    parts === nothing || return name === :re ? parts[1] : parts[2]
  end
  #= of a call of a record-valued function (Buildings' Movers: `powEu = Euler.power(per.peak, pCur1)`, its V_flow):
     the record element of the call =#
  if e isa IR.CALL
    local rty::IR.ModelicaType = IR.typeOf(e)
    local k::Union{Nothing, Int} = rty isa IR.T_RECORD ? findfirst(f -> f.name === name, rty.fields) : nothing
    k === nothing || return IR.RECORD_ELEMENT(e, k, name, ty)
  end
  unsupported("the field $(name) of this record expression ($(nameof(typeof(e))))", IR.toString(e))
end
