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

#= A solver clock's partition whose equations are no assignments (an inverse plant model: a nonlinear plant with its
   output given, solved for its input; MSL Clocked's ControlledMixingUnit) as one whose are: the partition is a
   continuous-time system (MLS 16.8.2 discretizes that), so its index is reduced as the model's own continuous
   partition's (`IndexReduction.reduceIndex!`), and its equations are solved one after another for their unknowns. The
   result is again a continuous partition, `der(x) = ...` for the states index reduction selected and an equation
   `v = ...` for every other variable, which `discretizedPartition` takes. =#

"The operators whose value at a tick is an input of the partition's continuous-time system."
const CLOCK_INPUT_OPERATORS = (:sample, :previous, :interval, :firstTick, :hold, :subSample, :superSample, :shiftSample,
                               :backSample, :noClock)

"Whether the equation calls a clock operator (`CLOCK_INPUT_OPERATORS`)."
isClockInput(eq::IR.Equation)::Bool = any(o::Symbol -> usesOperator(eq, o), CLOCK_INPUT_OPERATORS)

"The variable `x` of a side `der(x)`; `nothing` for another expression."
derivedCref(@nospecialize(e::IR.Expression))::Union{Nothing, IR.ComponentRef} =
  (IR.isBuiltinCall(e, :der) && e.arguments[1] isa IR.CREF) ? (e.arguments[1]::IR.CREF).cref : nothing

"""
    needsExplicitForm(p, variables) -> Bool

Whether the partition `p` is a solver clock's with equations that `partitionStatements` could not write each for a
variable of its own: `y = x` of two states (`der(x)`, `der(y)`: the integration assigns them), an equation with its
unknown inside an expression.
"""
function needsExplicitForm(p::IR.Partition, variables::IR.VariableSet)::Bool
  p.association.subClock.solverMethod === nothing && return false
  local equations::Vector{IR.Equation} = unrolledLoops(p.equations)
  local states::Set{Symbol} = Set{Symbol}()
  foreach(equations) do eq
    IR.foreachExp(eq) do e
      local x::Union{Nothing, IR.ComponentRef} = derivedCref(e)
      x === nothing || union!(states, elementKeys(x.name, variables))
    end
  end
  local candidates::Vector{Vector{Symbol}} = Vector{Symbol}[]
  for eq in equations
    eq isa Union{IR.SCALAR_EQUATION, IR.ARRAY_EQUATION} || continue
    (eq.lhs isa IR.TUPLE || eq.rhs isa IR.TUPLE) && continue
    local names::Vector{Symbol} = Symbol[]
    for side in (eq.lhs, eq.rhs)
      local x::Union{Nothing, IR.ComponentRef} = derivedCref(side)
      x === nothing || (push!(names, IR.auxiliaryDerivativeCref(x).name); continue)
      local n::Union{Nothing, Symbol} = nameOf(side)
      n === nothing || any(in(states), elementKeys(n, variables)) || push!(names, n)
    end
    push!(candidates, names)
  end
  return any(isnothing, matchAssignments(candidates))
end

"""
    explicitPartition!(model, p) -> Partition

The clocked partition `p` of `model` (its arrays as their elements) with its index reduced and its equations solved
for one unknown each. What a clock operator gives is an input, held between the ticks. The derivatives index
reduction made unknowns are added to the model's variables. Refused: an equation that is not of scalars, a system that
no order of single equations solves (an algebraic loop at the tick).
"""
function explicitPartition!(model::IR.Model, p::IR.Partition)::IR.Partition
  local inputs::Vector{IR.Equation} = filter(isClockInput, p.equations)
  local given::Set{Symbol} = Set{Symbol}(partitionInput(eq) for eq in inputs)
  local system::IR.Model = continuousSystem(model, p, given)
  for pass in (moveSubscriptsIntoDer!, lowerHigherOrderDerivatives!, introduceDerivatives!, expandEquations!, IndexReduction.reduceIndex!)
    system = pass(system)
  end
  local unknowns::Set{Symbol} = setdiff(Set{Symbol}(system.continuous[1].unknowns), given)
  local derivativeOf::Dict{Symbol, IR.ComponentRef} = Dict{Symbol, IR.ComponentRef}()
  for v in system.variables
    #= a new variable: a derivative =#
    haskey(model.variables, v.name) || push!(unknowns, v.name)
    v.kind isa IR.STATE || continue
    delete!(unknowns, v.name)
    derivativeOf[(v.kind::IR.STATE).derivative::Symbol] = v.cref
  end
  local solved::Vector{IR.Equation} =
    solvedInOrder(system.continuous[1].equations, unknowns, derivativeOf, system)
  local made::Vector{Symbol} = Symbol[]
  for v in system.variables
    #= a parameter whose value the reduced equations hold (`markFoldedParameters!`) =#
    (v.kind isa IR.PARAMETER && v.kind.structural) && (model.variables[v.name].kind = v.kind)
    (haskey(model.variables, v.name) || haskey(derivativeOf, v.name)) && continue
    v.kind = IR.ALGEBRAIC()
    push!(model.variables, v)
    push!(made, v.name)
  end
  return IR.Partition(p.index, p.association, vcat(p.unknowns, made), vcat(inputs, solved), p.initialEquations)
end

"The variable the equation `eq` with a clock operator assigns; refused where it is none."
function partitionInput(eq::IR.Equation)::Symbol
  if eq isa IR.SCALAR_EQUATION
    for (side, other) in ((eq.lhs, eq.rhs), (eq.rhs, eq.lhs))
      side isa IR.CREF && !(other isa IR.CREF) && return side.cref.name
    end
  end
  unsupported("a clock operator inside an equation of a clocked partition whose index is reduced", eq)
end

"The equations of `p` without its `given` variables' as a model of one continuous partition, on copies; those discrete."
function continuousSystem(model::IR.Model, p::IR.Partition, given::Set{Symbol})::IR.Model
  local variables::IR.VariableSet = sizehint!(IR.VariableSet(), length(model.variables))
  for v in model.variables
    local own::IR.Variable = IR.Variable(v.cref, v.ty, v.kind, v.binding, v.attributes, v.direction, v.isProtected,
                                         v.connector, v.source, v.origin)
    own.name in given && (own.kind = IR.DISCRETE())
    push!(variables, own)
  end
  local equations::Vector{IR.Equation} = IR.Equation[deepcopy(eq) for eq in p.equations if !isClockInput(eq)]
  local partition::IR.Partition = IR.Partition(1, IR.CONTINUOUS_PARTITION(), Symbol[n for n in p.unknowns if !(n in given)],
                                               equations, IR.Equation[])
  return IR.Model(model.name, variables, [partition], IR.Partition[], IR.ClockKind[], model.functions, nothing,
                  IR.StructuralMode[], IR.StructuralTransition[], nothing)
end

"""
    solvedInOrder(equations, unknowns, derivativeOf, system) -> Vector{Equation}

Each of the equations of `system` solved for the one of `unknowns` it reads that the equations before it do not give (`solvedFor`), in
that order: `v = value`, `der(x) = value` for a state's derivative (`derivativeOf`).
"""
function solvedInOrder(equations::Vector{IR.Equation}, unknowns::Set{Symbol}, derivativeOf::Dict{Symbol, IR.ComponentRef},
                       system::IR.Model)::Vector{IR.Equation}
  local byName::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in system.functions)
  local open::Set{Symbol} = copy(unknowns)
  local left::Vector{IR.Equation} = copy(equations)
  local out::Vector{IR.Equation} = IR.Equation[]
  while !isempty(left)
    local before::Int = length(left)
    filter!(left) do eq
      eq isa IR.SCALAR_EQUATION || unsupported("an equation of this kind in a clocked partition whose index is reduced", eq)
      local read::Vector{Symbol} = unique!(Symbol[n for e in (eq.lhs, eq.rhs) for n in namesReadOutsidePre(e) if n in open])
      length(read) == 1 || return true
      local value::Union{Nothing, IR.Expression} = solvedFor(eq, read[1], byName)
      value === nothing && return true
      delete!(open, read[1])
      local x::Union{Nothing, IR.ComponentRef} = get(derivativeOf, read[1], nothing)
      local target::IR.Expression = x === nothing ? IR.CREF(system.variables[read[1]].cref, IR.T_REAL()) :
                                                    builtinCall(:der, IR.Expression[IR.CREF(x, IR.T_REAL())], IR.T_REAL())
      push!(out, IR.SCALAR_EQUATION(target, value, IR.T_REAL(), eq.source, IR.DEFAULT_ATTRIBUTES))
      return false
    end
    length(left) == before && unsupported("an algebraic loop in a clocked partition (its equations at a tick)", left)
  end
  return out
end

"The equation `eq` solved for `name`: its other side where `name` is one, else where `eq` is affine in it; `nothing` otherwise."
function solvedFor(eq::IR.SCALAR_EQUATION, name::Symbol,
                   functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.Expression}
  for (side, other) in ((eq.lhs, eq.rhs), (eq.rhs, eq.lhs))
    (side isa IR.CREF && side.cref.name === name && !(name in namesReadOutsidePre(other))) && return other
  end
  return IndexReduction.affineSolution(eq.lhs, eq.rhs, name, functions)
end
