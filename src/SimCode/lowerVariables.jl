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

#= The lowering of OMJLIR's variables to simulation variables, and their indices. =#

"The simulation variables by name, each with its index."
const HT = OrderedDict{String, Tuple{Int, SIMVAR}}

"""
    simKind(k, variables, names) -> IR.VariableKind

The OMJLIR kind `k` of a variable as the simulation code keeps it (`SIMVAR.irKind`): the variables it names (a
state's derivative, a derivative's state, a dummy's counterpart, a clocked state's previous value) by their keys
(of a model's variables their IR names; `codeView` renames them with the rest).
"""
function simKind(k::IR.VariableKind, variables::IR.VariableSet, names::Names)::IR.VariableKind
  return IR.mapKindNames((x::Symbol) -> simKindName(x, variables, names), k)
end

"The key of the variable `x` as a Symbol (`simKind`); `x` itself where `variables` has none of that name."
function simKindName(x::Symbol, variables::IR.VariableSet, names::Names)::Symbol
  local v::Union{Nothing, IR.Variable} = get(variables, x, nothing)
  v === nothing && return x
  return simSymbol(names, v.cref)
end

"""
    simVarKind(v, names)

The category of the variable `v` in the simulation code:

- a state; a Real algebraic variable;
- a record, a class or an external object parameter (and an external object variable), a
  constant: a module-level binding (DATA_STRUCTURE);
- a Real, Integer, Boolean or enumeration parameter; a String parameter or variable;
- an Integer, Boolean or enumeration variable, a discrete one: discrete;
- an array parameter or constant (of any element type): a parameter, with its binding.

An array variable's category is its elements' (`SIMVAR.dims` its shape).
"""
function simVarKind(v::IR.Variable, names::Names)::SimVarType
  local (k, ty) = (v.kind, IR.elementType(v.ty))
  local known = k isa Union{IR.PARAMETER, IR.CONSTANT}
  (v.ty isa IR.T_ARRAY && known) && return PARAMETER(optionalExp(names, v.binding))
  k isa IR.STATE && return STATE()
  (k isa Union{IR.ALGEBRAIC, IR.ALGEBRAIC_DER} && ty isa IR.T_REAL) && return ALG_VARIABLE(0)
  #= index reduction's dummy states and dummy derivatives (OMBACKEND_INDEX_REDUCTION) are algebraic =#
  (k isa Union{IR.DUMMY_STATE, IR.DUMMY_DER} && ty isa IR.T_REAL) && return ALG_VARIABLE(0)
  (known && ty isa Union{IR.T_RECORD, IR.T_CLASS, IR.T_EXTERNAL_OBJECT}) &&
    return DATA_STRUCTURE(optionalExp(names, v.binding))
  ty isa IR.T_EXTERNAL_OBJECT && return DATA_STRUCTURE(optionalExp(names, v.binding))
  ty isa IR.ScalarType && known &&
    return k isa IR.PARAMETER ? PARAMETER(optionalExp(names, v.binding)) : DATA_STRUCTURE(optionalExp(names, v.binding))
  (known && ty isa IR.T_STRING) && return STRING(optionalExp(names, v.binding))
  ty isa IR.T_INTEGER && return DISCRETE()
  k isa Union{IR.DISCRETE, IR.CLOCKED_STATE} && return DISCRETE()
  (k isa IR.ALGEBRAIC && ty isa IR.T_STRING) && return STRING(optionalExp(names, v.binding))
  (k isa IR.ALGEBRAIC && ty isa Union{IR.T_BOOLEAN, IR.T_ENUMERATION}) && return DISCRETE()
  unsupported("a variable of this kind and type in the simulation code", "$(v.name): $(nameof(typeof(k))) $(IR.toString(ty))")
end

"The sizes of an array variable's dimensions (`SIMVAR.dims`); none for a scalar."
function arrayDimensions(v::IR.Variable)::Vector{Int}
  local ty::IR.ModelicaType = v.ty
  ty isa IR.T_ARRAY || return Int[]
  local sizes::Vector{Int} = Vector{Int}(undef, length(ty.dimensions))
  for (k, d) in enumerate(ty.dimensions)
    local n::Union{Nothing, Int} = IR.dimensionSize(d)
    n === nothing && unsupported("an array variable of a dimension of unknown size", v.name)
    sizes[k] = n
  end
  return sizes
end

const STATE_SELECT_NAMES = Dict(IR.NEVER => :never, IR.AVOID => :avoid, IR.DEFAULT => :default,
                                IR.PREFER => :prefer, IR.ALWAYS => :always)

"The attributes of the variable `v` in the simulation code."
function simVarAttributes(v::IR.Variable, names::Names)::SimVarAttributes
  local a::IR.VariableAttributes = v.attributes
  return SimVarAttributes(optionalExp(names, a.start), optionalExp(names, a.fixed), optionalExp(names, a.nominal),
                          optionalExp(names, a.min), optionalExp(names, a.max), optionalExp(names, a.unit),
                          optionalExp(names, a.displayUnit), optionalExp(names, a.quantity),
                          a.stateSelect === nothing ? nothing : STATE_SELECT_NAMES[a.stateSelect], v.isProtected)
end

"`simExp` of an expression that may not be given (an attribute, a binding): `nothing` for `nothing`."
optionalExp(names::Names, @nospecialize(x::Union{Nothing, IR.Expression}))::Union{Nothing, Exp} =
  x === nothing ? nothing : simExp(names, x)

"""
    createIndices(simVars, derivativeRefs = Dict())

The table of the simulation variables by name, each with its index (1-based, per category):
the states from 1, each followed by its derivative `der(x)` (the state's index; its reference
`derivativeRefs[x]`, `lowerSystem`'s `derivativeReferences`); the
parameters and the module-level bindings from 1, in the variables' order with the states; then
the array parameters; the discrete variables (and the Strings) after the states; the algebraic
and array variables after the discretes, the algebraic ones with their sort index (after the
states) for the structural analysis.
"""
function createIndices(simVars::Vector{SIMVAR}, derivativeRefs::Dict{String, IR.ComponentRef} = Dict{String, IR.ComponentRef}())::OrderedDict{String, Tuple{Int, SIMVAR}}
  local ht = OrderedDict{String, Tuple{Int, SIMVAR}}()
  local (stateCounter, parameterCounter) = (0, 0)
  sizehint!(ht, length(simVars))
  for v in simVars
    local k = v.varKind
    if k isa STATE
      stateCounter += 1
      local state = withIndex(v, stateCounter)
      ht[v.name] = (stateCounter, state)
      local derivative::Union{Nothing, IR.ComponentRef} = get(derivativeRefs, v.name, nothing)
      #= keyed by the derivative's reference; without one (a test's variables) as `der(x)` =#
      ht[derivative === nothing ? "der($(v.name))" : refKey(derivative)] =
        (stateCounter, withCref(withIndex(v, stateCounter, STATE_DERIVATIVE(v.name)), derivative))
    elseif k isa Union{PARAMETER, DATA_STRUCTURE} && !isArrayParameter(v)
      parameterCounter += 1
      ht[v.name] = (parameterCounter, v)
    end
  end
  local counter = parameterCounter
  for v in simVars
    isArrayParameter(v) || continue
    counter += 1
    ht[v.name] = (counter, withIndex(v, counter))
  end
  local discreteCounter = stateCounter
  for v in simVars
    v.varKind isa Union{DISCRETE, STRING} || continue
    discreteCounter += 1
    ht[v.name] = (discreteCounter, v)
  end
  local (index, sortIndex) = (discreteCounter, stateCounter)
  for v in simVars
    v.varKind isa ALG_VARIABLE || continue
    index += 1
    sortIndex += 1
    ht[v.name] = (index, withIndex(v, index, ALG_VARIABLE(sortIndex)))
  end
  return ht
end
