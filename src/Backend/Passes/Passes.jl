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
    Passes

The backend's passes on OMJLIR, between the lowering of the flat model (LowerFlatModel, OMBackendOMFrontendExt) and the
lowering to SimCode. Each is a function of the model, documented with what it does and why;
`PIPELINE` runs them in order.
"""
module Passes

import ..OMJLIR
import ..unsupported, .._fallback, ..UnsupportedLowering
import ..isTunableParameter, ..envSwitch
const IR = OMJLIR

include("util.jl")
include("records.jl")
include("algorithms.jl")
include("algorithmFunctions.jl")
include("equations.jl")
include("discrete.jl")
include("clocks.jl")
include("clockedLowering.jl")
include("clockedInverse.jl")
include("derivatives.jl")
include("causalize.jl")
include("Evaluation/Evaluation.jl")
include("constantConditions.jl")
include("componentArrays.jl")
include("IndexReduction/IndexReduction.jl")
include("arrayCodeForm.jl")
include("structuralModes.jl")

"""
The passes, in order: name => pass. The first group is the previous backend's BDAECreate (the
lowering's transformations), then clock partitioning and the clocked lowering, then its
Causalize passes (the derivative variables in the place of its detection of the states).
"""
const PIPELINE = Pair{String, Base.Function}[
  "removeEmptyEquations" => removeEmptyEquations!,
  "elementsOfComponentArrays" => elementsOfComponentArrays!,
  "removeSmooth" => removeSmooth!,
  "decomposeRecordEquations" => decomposeRecordEquations!,
  "liftAlgorithms" => liftAlgorithms!,
  "deduplicateEquations" => deduplicateEquations!,
  "addBindingEquations" => addBindingEquations!,
  "foldConstantConditions" => foldConstantConditions!,
  "dropVanishingDerivatives" => dropVanishingDerivatives!,
  "booleanizeWhenConditions" => booleanizeWhenConditions!,
  "liftDiscreteEquations" => liftDiscreteEquations!,
  "hoistIfEquationAsserts" => hoistIfEquationAsserts!,
  "partitionClocks" => partitionClocks!,
  "lowerClockedPartitions" => lowerClockedPartitions!,
  "liftEventFunctions" => liftEventFunctions!,
  "resolveIntegerVariables" => resolveIntegerVariables!,
  "moveSubscriptsIntoDer" => moveSubscriptsIntoDer!,
  "lowerHigherOrderDerivatives" => lowerHigherOrderDerivatives!,
  "introduceDerivatives" => introduceDerivatives!,
  "chooseRuntimeIndices" => chooseRuntimeIndices!,
  "resolveBindingReferences" => resolveBindingReferences!,
  "liftIfExpressions" => liftIfExpressions!,
  "expandRecordFieldArrays" => expandRecordFieldArrays!,
  "expandEquations" => expandEquations!,
  "unrollConstantReductions" => unrollConstantReductions!,
]

"""
    runPasses!(model; through = nothing)

`model` through the passes of `PIPELINE`, in order; with `through`, up to and including the
pass of that name (the model as that pass leaves it: `through = "partitionClocks"`, its
clocked partitions).
"""
function runPasses!(model::IR.Model; through::Union{Nothing, String} = nothing)::IR.Model
  (through === nothing || any(p -> p.first == through, PIPELINE)) || throw(ArgumentError("no pass named $(through)"))
  for (name, pass) in PIPELINE
    model = pass(model)::IR.Model
    name == through && break
  end
  #= OMBackend's own index reduction (OMBACKEND_INDEX_REDUCTION off: MTK's structural_simplify reduces the index) =#
  (through === nothing && envSwitch("OMBACKEND_INDEX_REDUCTION")) && (model = IndexReduction.reduceIndex!(model))
  return model
end

"""
    runPassesKeepingArrays!(model) -> Model

`model`, lowered with its arrays kept, through the passes before index reduction (`PIPELINE`; a binding that
references another parameter kept: the array code's parameters can all be overridden), its array
equations of continuous arrays kept as for-equations over their elements (`IndexReduction.rollArrayEquations!`,
before `expandEquations`, which splits the others), its for-equations' if-equations on the iterator alone split by
the values taking each branch (`IndexReduction.splitStaticIfs!`): what the array form of index reduction takes.
"""
function runPassesKeepingArrays!(model::IR.Model)::IR.Model
  #= a Complex parameter's binding, an initial equation from omc: a binding again, before the next asks which are not =#
  local main::IR.Partition = model.continuous[1]
  main.initialEquations = bindRecordParameters!(model, main.initialEquations)
  #= a parameter bound to one with fixed = false: computed by the initialization too =#
  model = freeDependentParameters!(model)
  model = splitTupleEquations!(model)
  for (name, pass) in PIPELINE
    #= every parameter of the array code can be overridden (its parameterValues): a binding that references another
       parameter keeps the reference, as a tunable one's does (an override of the referenced one reached nothing) =#
    name == "resolveBindingReferences" && continue
    #= the array code makes the events of integer(), floor() etc. itself =#
    name == "liftEventFunctions" && continue
    name == "expandEquations" && (model = IndexReduction.rollArrayEquations!(model))
    #= actualStream of a flow whose min or max gives its direction: that branch; of another flow without events, as
       OpenModelica: the array code's flows are computed from the states =#
    name == "removeSmooth" && (model = streamsWithoutEvents!(streamsOfKnownDirection!(model)))
    model = pass === lowerClockedPartitions! ? lowerClockedPartitions!(model; startTicks = true) :
            pass === liftAlgorithms! ? liftAlgorithms!(whenPulsesAsEquations!(whenBodiesAsFunctions!(model)); starts = true) :
            pass === liftIfExpressions! ? liftIfExpressions!(model; logical = true) : pass(model)::IR.Model
  end
  #= the array form has Real values only: what is left of Complex ones is their projections =#
  model = lowerComplexProjections!(model)
  return IndexReduction.splitStaticIfs!(model)
end

end # module Passes
