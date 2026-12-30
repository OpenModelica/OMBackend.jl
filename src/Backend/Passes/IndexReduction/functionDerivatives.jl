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

#= The derivative of a Modelica function from its algorithm (forward mode), for a function without a derivative
   annotation whose body does not run into one expression (a loop, an early return, several outputs): what
   `smoothOrder` leaves to the tool (MLS 12.7.1). MSL Fluid's regRoot2 and regSquare2 with a prescribed slope at 0,
   Math.Vectors.interpolate. =#

"""
    algorithmDerivative(f, functions) -> Union{Nothing, ModelicaFunction}

The derivative of `f` as a function of its inputs and a derivative for each Real one (an array's of its size), named
`f__der`: each assignment preceded by that of its derivative, by the rules of `differentiate` with a derivative
variable for each Real variable (`x__der` of `x`), under the same conditions and in the same loops. Its outputs are in
the places of `f`'s: a Real one's derivative, another one's value. The asserts are `f`'s own. NotHandled where a
right-hand side has no derivative; `nothing` for an external function, one of records, or one with another statement.
"""
function algorithmDerivative(f::IR.ModelicaFunction, functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.ModelicaFunction}
  (f.external === nothing && !f.impure) || return nothing
  local variables::Vector{IR.FunctionVariable} = IR.FunctionVariable[f.inputs; f.outputs; f.locals]
  #= the derivative variables as `differentiate` names an array's (`\$DER.x[i]`), renamed at the end =#
  local derivatives::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  for v::IR.FunctionVariable in variables
    IR.elementType(v.ty) isa Union{IR.T_RECORD, IR.T_FUNCTION} && return nothing
    isRealVariable(v) && (derivatives[v.name] = IR.CREF(IR.derivativeCref(v.cref), v.ty))
  end
  local suffix::String = derivativeSuffix(variables)
  local seeds::Seeds{ArrayVariables} = Seeds(ArrayVariables(DerivativesByName(derivatives)), 0.0, functions, Symbol[f.name], false, true)
  local body::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(f.body, derivatives, seeds, suffix)
  body === nothing && return nothing
  return IR.ModelicaFunction(Symbol(f.name, "__der"), inputsWithDerivatives(f.inputs, suffix), outputDerivatives(f.outputs, seeds, suffix),
                             localsWithDerivatives(f, seeds, suffix), body, nothing, IR.FunctionDerivative[], false, false, f.source)
end

"The derivative references of a function's Real variables by name, the `variable` of its seeds (`algorithmDerivative`)."
struct DerivativesByName <: Function
  references::Dict{Symbol, IR.Expression}
end

(d::DerivativesByName)(name::Symbol)::Union{Nothing, IR.Expression} = get(d.references, name, nothing)

"Whether `v` is a Real or an array of them."
isRealVariable(v::IR.FunctionVariable)::Bool = IR.elementType(v.ty) isa IR.T_REAL

"What the names of the derivative variables end with: `__der`, with a 2 where a variable has such a name (a derivative's own)."
function derivativeSuffix(variables::Vector{IR.FunctionVariable})::String
  local names::Set{Symbol} = Set{Symbol}()
  sizehint!(names, length(variables))
  for v::IR.FunctionVariable in variables
    push!(names, v.name)
  end
  local suffix::String = "__der"
  while nameTaken(variables, suffix, names)
    suffix = string(suffix, "2")
  end
  return suffix
end

"Whether the name of one of `variables` with `suffix` is among `names`."
function nameTaken(variables::Vector{IR.FunctionVariable}, suffix::String, names::Set{Symbol})::Bool
  for v::IR.FunctionVariable in variables
    Symbol(v.name, suffix) in names && return true
  end
  return false
end

"The derivative variable of `v`, bound to `binding`."
derivativeVariable(v::IR.FunctionVariable, binding::Union{Nothing, IR.Expression}, suffix::String)::IR.FunctionVariable =
  IR.FunctionVariable(Symbol(v.name, suffix), v.ty, binding, Pair{Symbol, IR.Expression}[])

"The derivative variable of `v`, bound to the derivative of its binding."
derivativeVariable(v::IR.FunctionVariable, seeds::Seeds{ArrayVariables}, suffix::String)::IR.FunctionVariable =
  derivativeVariable(v, v.binding === nothing ? nothing : derivativesRenamed(differentiate(v.binding, seeds), suffix), suffix)

"The inputs, then a derivative for each Real one."
function inputsWithDerivatives(inputs::Vector{IR.FunctionVariable}, suffix::String)::Vector{IR.FunctionVariable}
  local n::Int = length(inputs)
  local out::Vector{IR.FunctionVariable} = Vector{IR.FunctionVariable}(undef, 2 * n)
  copyto!(out, inputs)
  for v::IR.FunctionVariable in inputs
    isRealVariable(v) && (out[n += 1] = derivativeVariable(v, nothing, suffix))
  end
  return resize!(out, n)
end

"The outputs, each Real one's derivative in its place."
function outputDerivatives(outputs::Vector{IR.FunctionVariable}, seeds::Seeds{ArrayVariables}, suffix::String)::Vector{IR.FunctionVariable}
  local out::Vector{IR.FunctionVariable} = Vector{IR.FunctionVariable}(undef, length(outputs))
  for (k::Int, v::IR.FunctionVariable) in enumerate(outputs)
    out[k] = isRealVariable(v) ? derivativeVariable(v, seeds, suffix) : v
  end
  return out
end

"""
The locals of the derivative of `f`: `f`'s Real outputs and its locals, each Real local's derivative after it (a binding reads
the variables before it).
"""
function localsWithDerivatives(f::IR.ModelicaFunction, seeds::Seeds{ArrayVariables}, suffix::String)::Vector{IR.FunctionVariable}
  local out::Vector{IR.FunctionVariable} = Vector{IR.FunctionVariable}(undef, length(f.outputs) + 2 * length(f.locals))
  local n::Int = 0
  for v::IR.FunctionVariable in f.outputs
    isRealVariable(v) && (out[n += 1] = v)
  end
  for v::IR.FunctionVariable in f.locals
    out[n += 1] = v
    isRealVariable(v) && (out[n += 1] = derivativeVariable(v, seeds, suffix))
  end
  return resize!(out, n)
end

"The references to the derivative variables of `algorithmDerivative` (`\$DER.x[i]`) by their names in the function (`x__der[i]`, `suffix`)."
derivativesRenamed(e::IR.Expression, suffix::String)::IR.Expression = IR.mapExp(e) do @nospecialize(x::IR.Expression)
  (x isa IR.CREF && IR.isDerivativeCref(x.cref)) || return x
  local last::IR.CrefPart = x.cref.parts[end]
  return IR.CREF(IR.ComponentRef(IR.CrefPart[IR.CrefPart(Symbol(last.name, suffix), last.subscripts, last.ty)]), x.ty)
end

"""
The statements of a function's body with the derivatives of its Real variables (`derivatives`; `algorithmDerivative`):
each assignment after that of its derivative, which reads the values before it. `nothing` for a statement without one
(a tuple's assignment, a when-statement, a call for its effect).
"""
function statementDerivatives(statements::Vector{IR.Statement}, derivatives::Dict{Symbol, IR.Expression},
                              seeds::Seeds{ArrayVariables}, suffix::String)::Union{Nothing, Vector{IR.Statement}}
  #= two for an assignment, one or none for another =#
  local out::Vector{IR.Statement} = Vector{IR.Statement}(undef, 2 * length(statements))
  local n::Int = 0
  for s::IR.Statement in statements
    if s isa IR.ASSIGNMENT
      s.lhs isa IR.CREF || return nothing
      haskey(derivatives, s.lhs.cref.parts[1].name) && (out[n += 1] = assignmentDerivative(s, seeds, suffix))
      out[n += 1] = s
    elseif s isa Union{IR.RETURN, IR.BREAK}
      out[n += 1] = s
    elseif !(s isa IR.ASSERT)
      local derivative::Union{Nothing, IR.Statement} = statementDerivative(s, derivatives, seeds, suffix)
      derivative === nothing && return nothing
      out[n += 1] = derivative
    end
  end
  return resize!(out, n)
end

"The assignment of the derivative of what `s` assigns."
assignmentDerivative(s::IR.ASSIGNMENT, seeds::Seeds{ArrayVariables}, suffix::String)::IR.ASSIGNMENT =
  IR.ASSIGNMENT(derivativesRenamed(differentiate(s.lhs, seeds), suffix),
                derivativesRenamed(foldTree(differentiate(s.rhs, seeds)), suffix), s.source)

"An if-statement, a for- or a while-loop with its statements' derivatives (`statementDerivatives`); `nothing` for another statement."
statementDerivative(::IR.Statement, ::Dict{Symbol, IR.Expression}, ::Seeds{ArrayVariables}, ::String)::Nothing = nothing

function statementDerivative(s::IR.IF_STATEMENT, derivatives::Dict{Symbol, IR.Expression}, seeds::Seeds{ArrayVariables},
                             suffix::String)::Union{Nothing, IR.IF_STATEMENT}
  local branches::Vector{IR.StatementBranch} = Vector{IR.StatementBranch}(undef, length(s.branches))
  for (k::Int, b::IR.StatementBranch) in enumerate(s.branches)
    local taken::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(b.body, derivatives, seeds, suffix)
    taken === nothing && return nothing
    branches[k] = IR.StatementBranch(b.condition, taken)
  end
  local otherwise::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(s.elseBody, derivatives, seeds, suffix)
  return otherwise === nothing ? nothing : IR.IF_STATEMENT(branches, otherwise, s.source)
end

"An iterator over Reals (`for r in x`) would need a derivative of its own; one that hides a Real variable reads as it: `nothing`."
function statementDerivative(s::IR.FOR_STATEMENT, derivatives::Dict{Symbol, IR.Expression}, seeds::Seeds{ArrayVariables},
                             suffix::String)::Union{Nothing, IR.FOR_STATEMENT}
  (IR.elementType(IR.typeOf(s.iterator.range)) isa IR.T_REAL || haskey(derivatives, s.iterator.name)) && return nothing
  local body::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(s.body, derivatives, seeds, suffix)
  return body === nothing ? nothing : IR.FOR_STATEMENT(s.iterator, body, s.source)
end

function statementDerivative(s::IR.WHILE_STATEMENT, derivatives::Dict{Symbol, IR.Expression}, seeds::Seeds{ArrayVariables},
                             suffix::String)::Union{Nothing, IR.WHILE_STATEMENT}
  local body::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(s.body, derivatives, seeds, suffix)
  return body === nothing ? nothing : IR.WHILE_STATEMENT(s.condition, body, s.source)
end

"""
    withAlgorithmDerivatives!(model, names) -> Model

`model` with the derivatives of the functions `names` (`algorithmDerivative`), each named by the function's annotation
of order 1, a called function's that one needs made before it; a function that has an annotation of its own keeps it (its
tuple equations are split only, `splitTupleEquations!`). NotHandled where one has none.
"""
function withAlgorithmDerivatives!(model::IR.Model, names::Vector{Symbol})::IR.Model
  for name::Symbol in names
    addAlgorithmDerivative!(model, name, Symbol[])
  end
  return model
end

"The position of the function `name` in `functions`, 0 where it is none of them."
function functionPosition(functions::Vector{IR.ModelicaFunction}, name::Symbol)::Int
  for (k::Int, f::IR.ModelicaFunction) in enumerate(functions)
    f.name === name && return k
  end
  return 0
end

"The derivative of the function `name` added to `model` (`withAlgorithmDerivatives!`); `active`: the functions that wait for it."
function addAlgorithmDerivative!(model::IR.Model, name::Symbol, active::Vector{Symbol})::Nothing
  local k::Int = functionPosition(model.functions, name)
  k == 0 && throw(NotHandled("the derivative of $(name) (a function not in the model)"))
  local f::IR.ModelicaFunction = model.functions[k]
  annotationOfOrder(f, 1) > 0 && return nothing
  push!(active, name)
  local derivative::Union{Nothing, IR.ModelicaFunction} = nothing
  while true
    local byName::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(g.name => g for g in model.functions)
    try
      derivative = algorithmDerivative(f, byName)
      break
    catch err
      (err isa NotHandled && err.underived !== nothing && !(err.underived in active)) || rethrow()
      addAlgorithmDerivative!(model, err.underived, active)
    end
  end
  pop!(active)
  derivative === nothing &&
    throw(NotHandled("the derivative of $(name): no derivative annotation, and a body without a derivative"))
  model.functions[k] = IR.ModelicaFunction(f.name, f.inputs, f.outputs, f.locals, f.body, f.external,
                                           IR.FunctionDerivative[f.derivatives; IR.FunctionDerivative(derivative.name, 1, Int[])],
                                           f.impure, f.inline, f.source, f.inverses)
  push!(model.functions, derivative)
  return nothing
end
