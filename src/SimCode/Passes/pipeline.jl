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

#= The passes of the simulation code, in the order the code generators take it. =#

"Run the named passes in order (each followed by the trivial-residual cleanup)."
function runPasses(simCode::SIM_CODE, passes::Vector{<:Pair{String}})::SIM_CODE
  for (name, pass) in passes
    simCode = runSimCodePass(name, simCode, pass)
  end
  return simCode
end

"The SimCode passes `simulationCode` runs first, in order (before the right-hand-side equivalence's fixed point)."
const FIRST_PASSES = Pair{String, Function}[
  "resolveIfExpInBindings" => resolveIfExpInBindings!,
  "pruneConstantConditions" => pruneConstantConditions,
  "foldParameterClosure" => foldParameterClosure,
  "inlinePreOfConstantParameters" => inlinePreOfConstantParameters,
  "propagateConstants" => propagateConstants,
  "demoteDeadStates" => demoteDeadStates,
  "lowerComplexOperatorRecords" => lowerComplexOperatorRecords,
  "eliminateAliasVariables" => eliminateAliasVariables,
  "eliminateRHSEquivalentEquations" => eliminateRHSEquivalentEquations,
  "simplifySemiLinear" => simplifySemiLinear,
  "removeRedundantEquations" => removeRedundantEquations,
  "eliminateConstantParameters" => eliminateConstantParameters,
  "dropObservationOnlyVariables" => dropObservationOnlyVariables,
  "eliminateDeadParameters" => eliminateDeadParameters,
  "evaluateConstantFunctionOutputs" => evaluateConstantFunctionOutputs,
  "eliminateFrozenStates" => eliminateFrozenStates,
  "demoteDeadStates" => demoteDeadStates,
  "orientReciprocalEquations" => orientReciprocalEquations,
  "foldExplicitSingleAssign" => foldExplicitSingleAssign,
  "eliminateAliasVariables" => eliminateAliasVariables,
  "simplifySemiLinear" => simplifySemiLinear]

"""
    simulationCodeThroughFunctionOutputs(model) -> SIM_CODE

The simulation code of `model` through its first passes up to the evaluation of constant function
outputs (`evaluateConstantFunctionOutputs`): the constants of the parameters' values and of
functions' outputs (MSL Spice3's capacitances), not those of the frozen states and later folds.
What index reduction plans with (`OMBackend.knownValues`).
"""
function simulationCodeThroughFunctionOutputs(model::IR.Model)::SIM_CODE
  local simCode = runSimCodePass("flattenRecordCallSites", fromOMJLIR(model), flattenRecordCallSites)
  local k = findfirst(p -> first(p) == "evaluateConstantFunctionOutputs", FIRST_PASSES)
  return runPasses(simCode, FIRST_PASSES[1:k])
end

"""
    FUNCTION_OUTPUT_PASSES

The first passes that tell which function outputs are constant from the calls alone (`simulationCodeOfFunctionOutputs`):
those that make a call's arguments literals from the parameters and from the constants the equations set, and the
evaluation of constant function outputs. Not the passes that read the whole system (alias elimination, equal
right-hand sides, redundant residuals, dead states, observation-only variables, dead parameters).
"""
const FUNCTION_OUTPUT_PASSES = String["resolveIfExpInBindings", "pruneConstantConditions", "foldParameterClosure",
                                      "inlinePreOfConstantParameters", "propagateConstants", "lowerComplexOperatorRecords",
                                      "eliminateConstantParameters", "evaluateConstantFunctionOutputs"]

"""
    simulationCodeOfFunctionOutputs(model) -> SIM_CODE

The simulation code of `model` through `FUNCTION_OUTPUT_PASSES`: for a model of the equations that call a function
and those that set a variable to a literal (index reduction's `simulationValues`), where the full first passes
(`simulationCodeThroughFunctionOutputs`) lowered and folded every equation to tell the same constants (MSL EngineV6:
709 MiB of its index reduction for 11185 scalar equations, none of them a constant function output).
"""
function simulationCodeOfFunctionOutputs(model::IR.Model)::SIM_CODE
  local simCode = runSimCodePass("flattenRecordCallSites", fromOMJLIR(model), flattenRecordCallSites)
  return runPasses(simCode, Pair{String, Function}[p for p in FIRST_PASSES if first(p) in FUNCTION_OUTPUT_PASSES])
end

"""
    simulationCode(model; observedFilter = nothing, eliminateNonDynamic = nothing)

The simulation code the MTK and IMTK code generators take, of the OMJLIR model `model` (after
its passes): lowered (`fromOMJLIR`), its record call sites flattened, through the SimCode
passes: the parameters' if-bindings and constant conditions resolved, parameter closures
folded, constants propagated (after `pre()` of parameters inlined), the states without der()
demoted, Complex operator records lowered, aliases and equations of equal right-hand sides
eliminated, semiLinear chains simplified, redundant residuals removed, constant and dead
parameters and observation-only variables dropped, constant function outputs evaluated, frozen
states eliminated (the states without der() then demoted again: a frozen factor drops
`0 * der(x)`), reciprocal equations oriented and explicit assignments folded, aliases eliminated again (the folds join
flow sums), the right-hand-side equivalence to a fixed point (at most 6 rounds), the discretes
of when-equations classified, the output-only variables eliminated (`eliminateNonDynamic`),
the alias observations filtered (`observedFilter`, else the user-visible names: no `[`), the
initial values propagated.
"""
function simulationCode(model::IR.Model; observedFilter::Union{Nothing, Vector{String}} = nothing,
                        eliminateNonDynamic::EliminationSetting = nothing)::SIM_CODE
  local simCode = runSimCodePass("flattenRecordCallSites", fromOMJLIR(model), flattenRecordCallSites)
  observedFilter === nothing || (simCode = update(simCode; observedFilter))
  simCode = runPasses(simCode, FIRST_PASSES)
  #= the second alias elimination can make two residuals read one der(s): to a fixed point =#
  local previous = -1
  for _ in 1:6
    simCode = runSimCodePass("eliminateRHSEquivalentEquations", simCode, eliminateRHSEquivalentEquations)
    length(simCode.residualEquations) == previous && break
    previous = length(simCode.residualEquations)
  end
  simCode = runPasses(simCode, ["classifyAdditionalDiscretes" => classifyAdditionalDiscretes,
                                "pruneConstantConditions" => pruneConstantConditions])
  #= after OMBackend's index reduction: der() of the dummy states the aliases left in initial equations, negated left-hand sides =#
  simCode.indexReduced && (simCode = runPasses(simCode, ["derivativesOfDummyStates" => derivativesOfDummyStates,
                                                         "unnegatedInitialEquations" => unnegatedInitialEquations]))
  local options = eliminateNonDynamic === true ? EliminationOptions() :
    eliminateNonDynamic isa EliminationOptions ? eliminateNonDynamic : nothing
  options === nothing || (simCode = runSimCodePass("eliminateNonDynamic", simCode, sc -> eliminateOutputOnlyVariables(sc, options)))
  simCode = runSimCodePass("observedFilter", simCode, filterAliasObservations)
  simCode = runPasses(simCode, ["propagateInitialValues" => propagateInitialValues])
  return indexOverconstraintDiagnostic(simCode)
end

"""
    filterAliasObservations(simCode)

The alias observations the code generators emit as observed equations, of those whose
representative is still a variable (an eliminated one, a frozen state's, would leave the
observation unbound): those the observed filter's patterns match; without a filter, those of a
user-visible eliminated variable (not a scalarized array's element, by its reference:
MultiBody's hundreds of internals).
"""
function filterAliasObservations(simCode::SIM_CODE)::SIM_CODE
  isempty(simCode.aliasMap) && return simCode
  local observed::Union{Nothing, Vector{String}} = simCode.observedFilter
  observed === nothing &&
    return update(simCode; aliasMap = filter(e::AliasEntry -> isVisibleAlias(simCode, e), simCode.aliasMap))
  local patterns::Vector{Regex} = Regex[Regex(p) for p in observed]
  return update(simCode; aliasMap = filter(e::AliasEntry -> matchesObservedFilter(simCode, patterns, e), simCode.aliasMap))
end

"Whether the alias `e` is observed without a filter: its variable no array's element, its representative still a variable."
isVisibleAlias(simCode::SIM_CODE, e::AliasEntry)::Bool =
  elementArray(simCode, e.eliminatedName) === nothing && haskey(simCode.stringToSimVarHT, e.representativeName)

"Whether the alias `e` is observed by the filter's `patterns`: its representative still a variable, one in its code name."
function matchesObservedFilter(simCode::SIM_CODE, patterns::Vector{Regex}, e::AliasEntry)::Bool
  haskey(simCode.stringToSimVarHT, e.representativeName) || return false
  local name::String = codeName(simCode, e.eliminatedName)
  for p::Regex in patterns
    occursin(p, name) && return true
  end
  return false
end

