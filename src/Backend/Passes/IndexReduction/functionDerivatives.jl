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
  any(v::IR.FunctionVariable -> IR.elementType(v.ty) isa Union{IR.T_RECORD, IR.T_FUNCTION}, variables) && return nothing
  local isReal::Function = (v::IR.FunctionVariable) -> IR.elementType(v.ty) isa IR.T_REAL
  #= the derivative variables as `differentiate` names an array's (`\$DER.x[i]`), renamed at the end =#
  local derivatives::Dict{Symbol, IR.Expression} =
    Dict{Symbol, IR.Expression}(v.name => IR.CREF(IR.derivativeCref(v.cref), v.ty) for v in variables if isReal(v))
  #= the derivative of a derivative has variables of that name already =#
  local names::Set{Symbol} = Set{Symbol}(v.name for v in variables)
  local suffix::String = "__der"
  while any(v::IR.FunctionVariable -> Symbol(v.name, suffix) in names, variables)
    suffix *= "2"
  end
  local seeds::Seeds = Seeds(ArrayVariables((n::Symbol) -> get(derivatives, n, nothing)), 0.0, functions, Symbol[f.name], false, true)
  local derivativeVariable::Function = (v::IR.FunctionVariable, binding::Union{Nothing, IR.Expression}) ->
    IR.FunctionVariable(Symbol(v.name, suffix), v.ty, binding, Pair{Symbol, IR.Expression}[])
  local bindingDerivative::Function = (v::IR.FunctionVariable) ->
    v.binding === nothing ? nothing : derivativesRenamed(differentiate(v.binding, seeds), suffix)
  local body::Union{Nothing, Vector{IR.Statement}} = statementDerivatives(f.body, derivatives, seeds, suffix)
  body === nothing && return nothing
  local locals::Vector{IR.FunctionVariable} = IR.FunctionVariable[]
  #= a binding reads the variables before it: each derivative after its variable =#
  for v::IR.FunctionVariable in Iterators.flatten((Iterators.filter(isReal, f.outputs), f.locals))
    push!(locals, v)
    isReal(v) && !(v in f.outputs) && push!(locals, derivativeVariable(v, bindingDerivative(v)))
  end
  return IR.ModelicaFunction(Symbol(f.name, "__der"),
                             IR.FunctionVariable[f.inputs; [derivativeVariable(v, nothing) for v in f.inputs if isReal(v)]],
                             IR.FunctionVariable[isReal(v) ? derivativeVariable(v, bindingDerivative(v)) : v for v in f.outputs],
                             locals, body, nothing, IR.FunctionDerivative[], false, false, f.source)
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
                              seeds::Seeds, suffix::String)::Union{Nothing, Vector{IR.Statement}}
  local out::Vector{IR.Statement} = IR.Statement[]
  local inner::Function = (body::Vector{IR.Statement}) -> statementDerivatives(body, derivatives, seeds, suffix)
  for s::IR.Statement in statements
    if s isa IR.ASSIGNMENT
      s.lhs isa IR.CREF || return nothing
      if haskey(derivatives, s.lhs.cref.parts[1].name)
        push!(out, IR.ASSIGNMENT(derivativesRenamed(differentiate(s.lhs, seeds), suffix),
                                 derivativesRenamed(foldTree(differentiate(s.rhs, seeds)), suffix), s.source))
      end
      push!(out, s)
    elseif s isa IR.IF_STATEMENT
      local branches::Vector{IR.StatementBranch} = IR.StatementBranch[]
      for b::IR.StatementBranch in s.branches
        local taken::Union{Nothing, Vector{IR.Statement}} = inner(b.body)
        taken === nothing && return nothing
        push!(branches, IR.StatementBranch(b.condition, taken))
      end
      local otherwise::Union{Nothing, Vector{IR.Statement}} = inner(s.elseBody)
      otherwise === nothing && return nothing
      push!(out, IR.IF_STATEMENT(branches, otherwise, s.source))
    elseif s isa Union{IR.FOR_STATEMENT, IR.WHILE_STATEMENT}
      #= an iterator over Reals (`for r in x`) would need a derivative of its own; one that hides a Real variable reads as it =#
      if s isa IR.FOR_STATEMENT &&
         (IR.elementType(IR.typeOf(s.iterator.range)) isa IR.T_REAL || haskey(derivatives, s.iterator.name))
        return nothing
      end
      local body::Union{Nothing, Vector{IR.Statement}} = inner(s.body)
      body === nothing && return nothing
      push!(out, s isa IR.FOR_STATEMENT ? IR.FOR_STATEMENT(s.iterator, body, s.source) :
                                          IR.WHILE_STATEMENT(s.condition, body, s.source))
    elseif s isa Union{IR.RETURN, IR.BREAK}
      push!(out, s)
    elseif !(s isa IR.ASSERT)
      return nothing
    end
  end
  return out
end

"""
    withAlgorithmDerivatives!(model, names) -> Model

`model` with the derivatives of the functions `names` (`algorithmDerivative`), each named by the function's annotation
of order 1, a called function's that one needs made before it; a function that has an annotation of its own keeps it (its
tuple equations are split only, `splitTupleEquations!`). NotHandled where one has none.
"""
function withAlgorithmDerivatives!(model::IR.Model, names::Vector{Symbol})::IR.Model
  foreach((name::Symbol) -> addAlgorithmDerivative!(model, name, Symbol[]), names)
  return model
end

"The derivative of the function `name` added to `model` (`withAlgorithmDerivatives!`); `active`: the functions that wait for it."
function addAlgorithmDerivative!(model::IR.Model, name::Symbol, active::Vector{Symbol})::Nothing
  local k::Union{Nothing, Int} = findfirst((f::IR.ModelicaFunction) -> f.name === name, model.functions)
  k === nothing && throw(NotHandled("the derivative of $(name) (a function not in the model)"))
  local f::IR.ModelicaFunction = model.functions[k]
  any((d::IR.FunctionDerivative) -> d.order == 1, f.derivatives) && return nothing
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
