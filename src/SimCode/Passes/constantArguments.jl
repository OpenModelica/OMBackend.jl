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

#= The constant part of a Modelica function, for the calls that give it constant arguments.

   MSL's PumpCharacteristics.quadraticFlow(V_flow, V_flow_nominal, head_nominal) gets its nominal points as
   constants. Its protected variables are bound to them: the squares of the flows, their least and largest, and the
   curve's coefficients `c`, the solution of a 3 x 3 system (Matrices.solve, LAPACK dgesv). The generated function
   computed all of that at each call: 216 ns and 35 allocations, 16 calls in each right-hand side of
   Fluid.Examples.AST_BatchPlant (24.6 kB of its 52 kB).

   A call with constant arguments is of a variant of the function (`withConstantArguments`): the constant inputs are
   protected variables bound to the arguments, and they and the protected variables whose defaults read only them
   are its `constantLocals`, which the generated function computes once, when its module is evaluated
   (AlgorithmicCodeGeneration). The rest of the body runs at each call, as before.

   What a constant argument is (`constantArgument`): a literal, an array of literals, a constant of the model. A
   parameter of the model is one only where the model is not simulated again with other parameters
   (`parametersConstant`; OMBackend.withFixedParameters): a parameter of the array code can be set at each run. =#

"The most variants of a model's functions made for their calls' constant arguments (`specializeConstantArguments`): each is one more function to compile."
const CONSTANT_ARGUMENT_VARIANTS = 8

"The most inputs of a function a variant is made of: its constant inputs are a bit set."
const CONSTANT_ARGUMENT_INPUTS = 64

"""
    isConstantExpression(e) -> Bool

Whether `e` is a constant by itself: a literal, the negative of one, an array of them, one converted to another type.
"""
function isConstantExpression(@nospecialize(e::Exp))::Bool
  e isa Union{NumberLiteral, SCONST, ENUM_LITERAL} && return true
  e isa UNARY && return e.op === OP_UMINUS && isConstantExpression(e.exp)
  e isa CAST && return isConstantExpression(e.exp)
  e isa ARRAY_EXP && return all(isConstantExpression, e.elements)
  return false
end

"""
    constantArgument(a, variables, parametersConstant) -> Union{Nothing, Exp}

The value of a call's argument `a` where it is constant, `nothing` otherwise: `a` itself where it is a constant by
itself (`isConstantExpression`); the value of a constant of the model (`constantVariable`), of an element of one
(`ys[1]`), of an array of such (`{ys[1], ys[2]}`, as a frontend writes an array given whole), of the negative of one;
with `parametersConstant`, of a parameter of the model too.
"""
function constantArgument(@nospecialize(a::Exp), variables::OrderedDict{String, Tuple{Int, SIMVAR}},
                          parametersConstant::Bool)::Union{Nothing, Exp}
  isConstantExpression(a) && return a
  if a isa EXP_CREF
    local value::Union{Nothing, Exp} = constantVariable(a.cref, variables, parametersConstant)
    return value === nothing ? nothing : constantElement(value, a.cref.subs)
  elseif a isa ASUB
    local base::Exp = a.exp
    (base isa EXP_CREF && isempty(base.cref.subs) && all((@nospecialize(x::Exp)) -> x isa ICONST, a.subs)) || return nothing
    local whole::Union{Nothing, Exp} = constantVariable(base.cref, variables, parametersConstant)
    return whole === nothing ? nothing : constantElement(whole, Int[(x::ICONST).value for x in a.subs])
  elseif a isa ARRAY_EXP
    local elements::Vector{Exp} = Vector{Exp}(undef, length(a.elements))
    for (k::Int, x::Exp) in enumerate(a.elements)
      local element::Union{Nothing, Exp} = constantArgument(x, variables, parametersConstant)
      element === nothing && return nothing
      elements[k] = element
    end
    return ARRAY_EXP(a.ty, a.scalar, elements)
  elseif a isa UNARY && a.op === OP_UMINUS
    local negated::Union{Nothing, Exp} = constantArgument(a.exp, variables, parametersConstant)
    return negated === nothing ? nothing : UNARY(a.op, negated)
  end
  return nothing
end

"""
    constantVariable(c, variables, parametersConstant) -> Union{Nothing, Exp}

The value of the model's variable `c` names (without its subscripts) where it is a constant: one of the model
(`SIMVAR.irKind` an `IR.CONSTANT`) with a value that is constant by itself (`PARAMETER.value`); with
`parametersConstant` a parameter of the model so too. `nothing` for another variable.
"""
function constantVariable(c::SimCref, variables::OrderedDict{String, Tuple{Int, SIMVAR}},
                          parametersConstant::Bool)::Union{Nothing, Exp}
  local entry::Union{Nothing, Tuple{Int, SIMVAR}} = get(variables, String(c.sym), nothing)
  entry === nothing && return nothing
  local v::SIMVAR = entry[2]
  local kind::SimVarType = v.varKind
  kind isa PARAMETER || return nothing
  local value::Union{Nothing, Exp} = kind.value
  (value !== nothing && isConstantExpression(value)) || return nothing
  (v.irKind isa IR.CONSTANT || (parametersConstant && v.irKind isa IR.PARAMETER)) || return nothing
  return value
end

"The element of the constant `value` at the subscripts `subs` (`value` itself for none); `nothing` where it has none there."
function constantElement(value::Exp, subs::Vector{Int})::Union{Nothing, Exp}
  local e::Exp = value
  for k::Int in subs
    (e isa ARRAY_EXP && 1 <= k <= length(e.elements)) || return nothing
    e = e.elements[k]
  end
  return e
end

"Whether the type `t` is a number's or an array of numbers' (a variable `constantLocals` may take)."
isNumberType(t::SType)::Bool =
  t isa Union{TYPE_REAL, TYPE_INTEGER, TYPE_BOOL} || (t isa TYPE_ARRAY && t.elementType isa Union{TYPE_REAL, TYPE_INTEGER, TYPE_BOOL})

"Whether `e` calls an impure function or takes a function as a value."
callsImpure(@nospecialize(e::Exp))::Bool =
  anyExp((@nospecialize(x::Exp)) -> x isa CALL && (x.kind === CALL_IMPURE_FUNCTION || x.kind === CALL_FUNCTION_VALUE), e)

"Whether `e` calls a function of the model (not a built-in one): what makes a constant default worth computing once."
callsFunction(@nospecialize(e::Exp))::Bool = anyExp((@nospecialize(x::Exp)) -> x isa CALL && x.kind === CALL_FUNCTION, e)

"""
    readsOnly(e, constant) -> Bool

Whether every variable `e` reads is one of `constant`, by name (a function's variables: an array's elements by the
array). A reduction's iterator is none of them: false.
"""
function readsOnly(@nospecialize(e::Exp), constant::Set{String})::Bool
  local only::Base.RefValue{Bool} = Ref(true)
  foreachRead(e) do c::SimCref, _, _
    String(c.sym) in constant || (only[] = false)
    nothing
  end
  return only[]
end

"The names of the variables the statements `body` assign (nested statements' too): every variable read in a target."
function assignedNames(body::Vector{Statement})::Set{String}
  local names::Set{String} = Set{String}()
  local target = (c::SimCref, _, _) -> (push!(names, String(c.sym)); nothing)
  local statement = (s::Statement) -> begin
    s isa ASSIGN && foreachRead(target, s.left)
    s isa FOR && push!(names, String(s.iterator.name))
    nothing
  end
  foreachStatementExp((@nospecialize(_::Exp)) -> nothing, body, statement)
  return names
end

"""
    constantLocalsOf(f, constantInputs) -> Vector{String}

The protected variables of `f` whose defaults (and dimensions) read only its inputs `constantInputs` and each other,
in an order in which each reads those before it. Only numbers and arrays of numbers the algorithm does not assign,
whose defaults call no impure function. Empty where none of them calls a function of the model (`callsFunction`):
the rest is arithmetic the call does as fast.
"""
function constantLocalsOf(f::MODELICA_FUNCTION, constantInputs::Set{String})::Vector{String}
  local found::Vector{String} = String[]
  isempty(f.locals) && return found
  local assigned::Set{String} = assignedNames(f.statements)
  local constant::Set{String} = copy(constantInputs)
  local worth::Bool = false
  local changed::Bool = true
  while changed
    changed = false
    for v::FunctionVariable in f.locals
      local default::Union{Nothing, Exp} = v.default
      (default === nothing || v.name in constant || v.name in assigned || !isempty(v.fieldDefaults) || !isNumberType(v.ty)) && continue
      (readsOnly(default, constant) && all((@nospecialize(d::Exp)) -> readsOnly(d, constant), v.dimensions) &&
       !callsImpure(default)) || continue
      push!(constant, v.name)
      push!(found, v.name)
      worth |= callsFunction(default)
      changed = true
    end
  end
  worth || empty!(found)
  return found
end

"""
    withConstantArguments(f, name, values, lifted) -> MODELICA_FUNCTION

The variant `name` of `f` for a call whose arguments are constant where `values` has their value (`nothing` for the
others, which stay its inputs): each constant input a protected variable bound to its value, and those and the
protected variables `lifted` (`constantLocalsOf`) its `constantLocals`. No derivative or inverse annotation: the
calls it is made for are those of the equations after index reduction.
"""
function withConstantArguments(f::MODELICA_FUNCTION, name::String, values::Vector{Union{Nothing, Exp}},
                               lifted::Vector{String})::MODELICA_FUNCTION
  local inputs::Vector{FunctionVariable} = FunctionVariable[]
  local bound::Vector{FunctionVariable} = FunctionVariable[]
  for (v::FunctionVariable, value::Union{Nothing, Exp}) in zip(f.inputs, values)
    value === nothing ? push!(inputs, v) :
      push!(bound, FunctionVariable(v.name, v.ty, v.dimensions, value, v.fieldDefaults, v.cref))
  end
  return MODELICA_FUNCTION(name, inputs, f.outputs, vcat(bound, f.locals), f.statements, nothing, FunctionInverse[],
                           vcat(String[v.name for v in bound], lifted))
end

"The constant expression `e` (`isConstantExpression`) written exactly: a Real by its bits."
function writeConstant(io::IO, @nospecialize(e::Exp))::Nothing
  if e isa RCONST
    print(io, 'r', reinterpret(UInt64, e.value))
  elseif e isa ICONST
    print(io, 'i', e.value)
  elseif e isa BCONST
    print(io, e.value ? 't' : 'f')
  elseif e isa SCONST
    print(io, 's', length(e.value), ':', e.value)
  elseif e isa ENUM_LITERAL
    print(io, 'e', e.name, '#', e.index)
  elseif e isa UNARY
    print(io, '-'); writeConstant(io, e.exp)
  elseif e isa CAST
    print(io, 'c'); writeConstant(io, e.exp)
  elseif e isa ARRAY_EXP
    print(io, '[')
    for x::Exp in e.elements
      writeConstant(io, x); print(io, ',')
    end
    print(io, ']')
  end
  return nothing
end

"""
    ConstantArguments(simCode, parametersConstant)

The state of `specializeConstantArguments` for one model: its functions with an algorithm by name, those of them with
a protected variable whose default calls a function (`candidates`: the others have no variant), the model's variables,
whether its parameters are constants, the protected variables to compute once by function and constant inputs
(`lifted`; the inputs as a bit set), the variants made by the function and the constant arguments' values
(`variants`), the variants (`made`) and how many each function has.
"""
struct ConstantArguments
  functions::Dict{String, MODELICA_FUNCTION}
  candidates::Set{String}
  variables::OrderedDict{String, Tuple{Int, SIMVAR}}
  parametersConstant::Bool
  lifted::Dict{Tuple{String, UInt64}, Vector{String}}
  variants::Dict{String, String}
  made::Vector{ModelicaFunction}
  perFunction::Dict{String, Int}
end

function ConstantArguments(simCode::SIM_CODE, parametersConstant::Bool)::ConstantArguments
  local functions::Dict{String, MODELICA_FUNCTION} = Dict{String, MODELICA_FUNCTION}()
  local candidates::Set{String} = Set{String}()
  for f::ModelicaFunction in simCode.functions
    f isa MODELICA_FUNCTION || continue
    functions[f.name] = f
    (1 < length(f.inputs) <= CONSTANT_ARGUMENT_INPUTS &&
     any((v::FunctionVariable) -> v.default !== nothing && callsFunction(v.default::Exp), f.locals)) && push!(candidates, f.name)
  end
  return ConstantArguments(functions, candidates, simCode.stringToSimVarHT, parametersConstant,
                           Dict{Tuple{String, UInt64}, Vector{String}}(), Dict{String, String}(), ModelicaFunction[],
                           Dict{String, Int}())
end

"""
    variantCall(e, s) -> Exp

The call `e` of a function with constant and other arguments as the call of its variant for those constants
(`withConstantArguments`), made where there is none yet and fewer than `CONSTANT_ARGUMENT_VARIANTS` are; `e` itself
for another expression, a function without a constant part for these arguments, or a call with records (the
function's inputs are their fields).
"""
variantCall(@nospecialize(e::Exp), s::ConstantArguments)::Exp = e isa CALL ? variantOfCall(e, s) : e

"`variantCall` of a call."
function variantOfCall(e::CALL, s::ConstantArguments)::Exp
  e.kind === CALL_FUNCTION || return e
  local name::String = String(e.name)
  name in s.candidates || return e
  local f::MODELICA_FUNCTION = s.functions[name]
  length(e.args) == length(f.inputs) || return e
  local values::Vector{Union{Nothing, Exp}} = Vector{Union{Nothing, Exp}}(undef, length(e.args))
  local mask::UInt64 = UInt64(0)
  for (k::Int, a::Exp) in enumerate(e.args)
    values[k] = constantArgument(a, s.variables, s.parametersConstant)
    values[k] === nothing || (mask |= UInt64(1) << (k - 1))
  end
  (mask != 0 && count_ones(mask) < length(values)) || return e
  local lifted::Vector{String} = get!(s.lifted, (name, mask)) do
    constantLocalsOf(f, Set{String}(v.name for (k, v) in enumerate(f.inputs) if values[k] !== nothing))
  end
  isempty(lifted) && return e
  local io::IOBuffer = IOBuffer()
  print(io, name, '|', mask, '|')
  for value::Union{Nothing, Exp} in values
    value === nothing || writeConstant(io, value)
    print(io, ';')
  end
  local key::String = String(take!(io))
  local variant::String = get(s.variants, key, "")
  if isempty(variant)
    length(s.made) < CONSTANT_ARGUMENT_VARIANTS || return e
    local n::Int = get(s.perFunction, name, 0) + 1
    s.perFunction[name] = n
    variant = string(name, "__k", n)
    s.variants[key] = variant
    push!(s.made, withConstantArguments(f, variant, values, lifted))
  end
  return CALL(Symbol(variant), Exp[a for (k, a) in enumerate(e.args) if values[k] === nothing], e.ty, e.kind)
end

"""
    specializeConstantArguments(simCode; parametersConstant = false) -> SIM_CODE

The simulation code of a model with its arrays kept (`lowerArraySystem`) with the calls, in its equations and initial
equations, of functions that have a constant part for the calls' constant arguments as calls of their variants
(`variantCall`), the variants added to its functions. `parametersConstant`: the model's parameters are constants
too (it is not simulated again with other parameters). The same simulation code where no function has such a part.
"""
function specializeConstantArguments(simCode::SIM_CODE; parametersConstant::Bool = false)::SIM_CODE
  local s::ConstantArguments = ConstantArguments(simCode, parametersConstant)
  isempty(s.candidates) && return simCode
  local variant = (@nospecialize(e::Exp)) -> variantCall(e, s)
  local equations::Vector{Equation} = Equation[mapEquation(variant, eq) for eq in simCode.arrayEquations]
  local initialEquations::Vector{Equation} = Equation[mapEquation(variant, eq) for eq in simCode.arrayInitialEquations]
  isempty(s.made) && return simCode
  @debug "[SIMCODE: $(simCode.name): specializeConstantArguments] $(length(s.made)) variants"
  return update(simCode; functions = vcat(simCode.functions, s.made), arrayEquations = equations,
                arrayInitialEquations = initialEquations)
end
