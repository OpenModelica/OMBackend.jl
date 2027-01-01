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

#= Equations solved by the inverse annotations of their functions (MLS 12.8) on the scalar path. =#

"An equation `y = f(..., u, ...)` and the same equation solved for `u` by an inverse annotation of `f`."
struct InverseCandidate
  unknown::Symbol
  solved::IR.SCALAR_EQUATION
end

"Whether each of `vs` is a scalar Real, Integer or Boolean."
scalarFunctionVariables(vs::Vector{IR.FunctionVariable})::Bool =
  all((v::IR.FunctionVariable) -> v.ty isa Union{IR.T_REAL, IR.T_INTEGER, IR.T_BOOLEAN}, vs)

"How many times `e` reads the variable `name`."
function readCount(@nospecialize(e::IR.Expression), name::Symbol)::Int
  local n::Base.RefValue{Int} = Ref(0)
  IR.foreachExp((@nospecialize(x::IR.Expression)) -> (x isa IR.CREF && x.cref.name === name && (n[] += 1); nothing), e)
  return n[]
end

"""
    inverseCandidate(eq, functions, variables, discretes) -> Union{Nothing, InverseCandidate}

`eq` as `u = g(...)` where it is `y = f(..., u, ...)` (either side; `f(...)` also as `homotopy`'s actual argument), `u`
a continuous variable that `eq` reads once, at an input of `f` that an inverse annotation gives as `g`'s call. Under
`homotopy(f(...), s)`: `u = homotopy(g(...), v)`, `v` the solution of `y = s` for `u`, `s` affine in it (as the array
path, `Domains._solveFor`). `nothing` for another equation, and for one index reduction differentiated (its derivative
is that of `f`'s form).
"""
function inverseCandidate(eq::IR.SCALAR_EQUATION, functions::Dict{Symbol, IR.ModelicaFunction}, variables::IR.VariableSet,
                          discretes::Set{Symbol})::Union{Nothing, InverseCandidate}
  eq.attributes.derivative === nothing || return nothing
  for (side::IR.Expression, other::IR.Expression) in ((eq.rhs, eq.lhs), (eq.lhs, eq.rhs))
    local continued::Bool = side isa IR.CALL && side.name === :homotopy && length(side.arguments) == 2
    local actual::IR.Expression = continued ? side.arguments[1] : side
    local simplified::Union{Nothing, IR.Expression} = continued ? side.arguments[2] : nothing
    actual isa IR.CALL || continue
    local f::Union{Nothing, IR.ModelicaFunction} = get(functions, actual.name, nothing)
    (f === nothing || isempty(f.inverses)) && continue
    (length(f.outputs) == 1 && length(actual.arguments) == length(f.inputs) && scalarFunctionVariables(f.inputs) &&
     scalarFunctionVariables(f.outputs)) || continue
    for inverse::IR.FunctionInverse in f.inverses
      local g::Union{Nothing, IR.ModelicaFunction} = get(functions, inverse.inverse, nothing)
      (g !== nothing && length(g.outputs) == 1 && length(g.inputs) == length(inverse.arguments) &&
       scalarFunctionVariables(g.inputs) && scalarFunctionVariables(g.outputs)) || continue
      (1 <= inverse.input <= length(actual.arguments) && all(k -> 0 <= k <= length(actual.arguments), inverse.arguments)) ||
        continue
      local a::IR.Expression = actual.arguments[inverse.input]
      a isa IR.CREF || continue
      local u::Symbol = a.cref.name
      local unknown::Union{Nothing, IR.Variable} = get(variables, u, nothing)
      (unknown !== nothing && isContinuousVariable(unknown, discretes)) || continue
      (readCount(actual, u) == 1 && readCount(other, u) == 0) || continue
      local call = IR.CALL(inverse.inverse, IR.Expression[k == 0 ? other : actual.arguments[k] for k in inverse.arguments],
                           g.outputs[1].ty, IR.CallAttributes(false, g.impure, g.inline))
      local value::Union{Nothing, IR.Expression} = call
      if simplified !== nothing
        local v::Union{Nothing, IR.Expression} = affineSolution(other, simplified, u, functions)
        v === nothing && continue
        value = IR.CALL(:homotopy, IR.Expression[call, v], IR.T_REAL(), IR.BUILTIN_CALL)
      end
      return InverseCandidate(u, IR.SCALAR_EQUATION(a, value, eq.ty, eq.source, eq.attributes))
    end
  end
  return nothing
end

"""
    affineSolution(y, s, u, functions) -> Union{Nothing, Expression}

`y = s` solved for `u` where `s` is affine in it (its coefficient free of `u`, not zero); `nothing` otherwise.
"""
function affineSolution(@nospecialize(y::IR.Expression), @nospecialize(s::IR.Expression), u::Symbol,
                        functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.Expression}
  local eq = IR.SCALAR_EQUATION(y, s, IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)
  local c::Union{Nothing, IR.Expression} = partialDerivative(eq, u, functions)
  (c === nothing || readCount(c, u) > 0 || isZeroConstant(c)) && return nothing
  return solvedValue(eq, u, foldTree(c))
end

"""
    solveByInverses!(model) -> Model

The equations `y = f(..., u, ...)` of the first partition (`inverseCandidate`) that a matching of the continuous
system gives `u`, written `u = g(...)` by `f`'s inverse annotation, as omc solves them: `f` and `g` need not be exact
inverses (Buildings' basicFlowFunction_m_flow and basicFlowFunction_dp differ by up to 40% below the turbulent flow).
The matching gives those equations their `u` first. A model without such an equation as it is.
"""
function solveByInverses!(model::IR.Model)::IR.Model
  (isempty(model.continuous) || !any((f::IR.ModelicaFunction) -> !isempty(f.inverses), model.functions)) && return model
  local functions = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  local partition::IR.Partition = model.continuous[1]
  local discretes::Set{Symbol} = discreteTargets(partition)
  local candidates = Dict{Int, InverseCandidate}()
  for i in eachindex(partition.equations)
    isassigned(partition.equations, i) || continue
    local eq::IR.Equation = partition.equations[i]
    eq isa IR.SCALAR_EQUATION || continue
    local c = inverseCandidate(eq, functions, model.variables, discretes)
    c === nothing || (candidates[i] = c)
  end
  isempty(candidates) && return model
  #= a structure the reads do not give (der() of an expression: index reduction left to MTK): as it is =#
  local s::Structure = try
    Structure(model.variables, partition, model.functions)
  catch err
    err isa NotHandled || rethrow()
    @info "[index reduction] $(model.name): equations not solved by inverse annotations ($(sprint(showerror, err)))"
    return model
  end
  local m = PantelidesMatching(zeros(Int, length(s.variables)), zeros(Int, length(s.rows)))
  for (r::Int, row::Row) in enumerate(s.rows)
    local c = get(candidates, row.equation, nothing)
    c === nothing && continue
    local v::Int = get(s.index, c.unknown, 0)
    (v != 0 && isHighest(s, v) && m.variableRow[v] == 0 && v in s.incidence[r]) || continue
    m.variableRow[v] = r
    m.rowVariable[r] = v
  end
  local search::Search = growMarks!(Search(), length(s.rows), length(s.variables))
  for r in eachindex(s.rows)
    m.rowVariable[r] == 0 && augmentingPath!(s, m, search, r)
  end
  for (r::Int, row::Row) in enumerate(s.rows)
    local c = get(candidates, row.equation, nothing)
    (c !== nothing && m.rowVariable[r] != 0 && s.variables[m.rowVariable[r]] === c.unknown) || continue
    partition.equations[row.equation] = c.solved
  end
  return model
end
