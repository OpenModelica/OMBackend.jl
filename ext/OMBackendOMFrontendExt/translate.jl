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

#= The backend's entry points on OMFrontend's flat model: lowered (`LowerFlatModel`), through the passes, to the
   target code; the array-preserving route first where the arrays are kept. Methods of the functions OMBackend
   declares (frontendInterface.jl); the steps on OMJLIR alone are OMBackend's. =#

"The keyword arguments of `translate` its routes pass on."
const TranslateOptions = NamedTuple{(:functionList, :mode, :warnMissingStartValues, :eliminateNonDynamic,
                                     :observedFilter, :checkSimCode)}

"""
    translate(fm; functionList = nothing, mode = DEFAULT_BACKEND_MODE[], scalarize = true,
              warnMissingStartValues = nothing, eliminateNonDynamic = nothing, observedFilter = nothing,
              checkSimCode = true) -> Union{Nothing, Tuple{String, Expr}}

The target code of the flat model `fm` and its functions (the frontend's function list, `functionList`), for the
backend mode `mode` (a [`BackendMode`](@ref)): the model name and the generated module.

`scalarize = true` (`fm` flattened with its arrays scalarized): `fm` lowered to OMJLIR and through its passes
(`omjlirModel`), to the simulation code and its passes (SimCode.simulationCode), checked (`checkSimCode`), and the
code generated for `mode`.

`scalarize = false` (`fm` flattened with its arrays kept): its index reduced in array form (`reducedArrayModel`), to
the array code (`generateReducedArrayPreserveDETargetCode`), else (OMBACKEND_SCALARIZED_REDUCED_MODEL on) the reduced
model scalarized (`scalarizedReducedModel`); where the array form does not take it, or what it made does not translate or build, the
model scalarized by the backend before the scalar passes (`backendScalarizedModel`, recorded in
BACKEND_SCALARIZED_MODELS). `nothing` where none of these takes the model; [`scalarizedFallbackReason`](@ref) gives
the reasons (OM's translate then throws `ARRAY_PRESERVING_CODEGEN_NOT_SUPPORTED`).
"""
function translate(fm::F.FLAT_MODEL;
                   functionList::Union{Nothing, FunctionList} = nothing,
                   mode::OMBackend.BackendMode = DEFAULT_BACKEND_MODE[],
                   scalarize::Bool = true,
                   warnMissingStartValues::Union{Nothing, Bool} = nothing,
                   eliminateNonDynamic::SimCode.EliminationSetting = nothing,
                   observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                   checkSimCode::Bool = true)::Union{Nothing, Tuple{String, Expr}}
  local options::TranslateOptions = (; functionList, mode, warnMissingStartValues, eliminateNonDynamic, observedFilter,
                                     checkSimCode)
  return scalarize ? _translateScalar(fm; options...) : _translateArraysKept(fm; options...)
end

"""
    translate(fm::OMFrontend.FlatModelica; mode = DEFAULT_BACKEND_MODE[], scalarize = true,
              warnMissingStartValues = nothing, eliminateNonDynamic = nothing, observedFilter = nothing,
              checkSimCode = true) -> Union{Nothing, Tuple{String, Expr}}

`translate` of what `OMFrontend.instantiate` returns: its flat model with the functions it carries (no `functionList`
here). `scalarize` as `instantiate`'s: `false` for a model instantiated with its arrays kept.

```julia
fm = OMFrontend.instantiate(file = "HelloWorld.mo")
OMBackend.translate(fm)
sol = OMBackend.simulate("HelloWorld"; tspan = (0.0, 1.0))
```
"""
function translate(fm::OMFrontend.FlatModelica;
                   mode::OMBackend.BackendMode = DEFAULT_BACKEND_MODE[],
                   scalarize::Bool = true,
                   warnMissingStartValues::Union{Nothing, Bool} = nothing,
                   eliminateNonDynamic::SimCode.EliminationSetting = nothing,
                   observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                   checkSimCode::Bool = true)::Union{Nothing, Tuple{String, Expr}}
  local functionList::FunctionList = OMFrontend.cacheToFunctionList(fm.functions)
  return translate(fm.model; functionList, mode, scalarize, warnMissingStartValues, eliminateNonDynamic,
                   observedFilter, checkSimCode)
end

"""
`translate` of the scalar flat model `fm`: lowered to OMJLIR and through its passes (`omjlirModel`), to the code for
`mode` (`OMBackend._translateModel`).
"""
function _translateScalar(fm::F.FLAT_MODEL;
                          functionList::Union{Nothing, FunctionList},
                          mode::OMBackend.BackendMode,
                          warnMissingStartValues::Union{Nothing, Bool},
                          eliminateNonDynamic::SimCode.EliminationSetting,
                          observedFilter::Union{Nothing, Vector{String}, Vector{Regex}},
                          checkSimCode::Bool)::Tuple{String, Expr}
  return _translateModel(string(fm.name); frontendLog = () -> _logFlatModel(fm, functionList), mode, warnMissingStartValues,
                         eliminateNonDynamic, observedFilter, checkSimCode) do
    @BACKEND_PERFLOG "[backendAPI] lower" omjlirModel(fm; functionList)
  end
end

"The flat model with its functions as it arrives from the frontend, in the translation's log run (a debug log)."
function _logFlatModel(fm::F.FLAT_MODEL, functionList::Union{Nothing, FunctionList})::Nothing
  @BACKEND_LOGGING debugWrite(logPath("backend/simCode", "frontend_initialModel.log"),
    replace(F.toFlatString(fm, functionList === nothing ? MetaModelica.nil : functionList), "\\n" => "\n"))
  return nothing
end

function explainIndexReduction(fm::F.FLAT_MODEL;
                               functionList::Union{Nothing, FunctionList} = nothing)::Passes.IndexReduction.Explanation
  local model = lowerFlatModel(fm; functions = something(functionList, MetaModelica.nil))
  #= the passes but index reduction (it runs after the last one) =#
  model = Passes.runPasses!(model; through = first(last(Passes.PIPELINE)))
  return Passes.IndexReduction.explain(model)
end

function omjlirModel(fm::F.FLAT_MODEL; functionList::Union{Nothing, FunctionList} = nothing)::OMJLIR.Model
  local model::OMJLIR.Model = lowerFlatModel(fm; functions = something(functionList, MetaModelica.nil))
  #= the frontend scalarizes the top level, not the variables of a structural mode: the modes' elements =#
  isempty(model.modes) || (model = Passes.IndexReduction.scalarizeModes(model))
  return Passes.runPasses!(model)
end

function reducedArrayModel(fm::F.FLAT_MODEL;
                           functionList::Union{Nothing, FunctionList} = nothing)::Union{Nothing, OMJLIR.Model}
  return reducedArrayModel(canonicalName(fm.name)) do
    lowerFlatModel(fm; functions = something(functionList, MetaModelica.nil))
  end
end

function backendScalarizedModel(fm::F.FLAT_MODEL;
                                functionList::Union{Nothing, FunctionList} = nothing)::Union{Nothing, OMJLIR.Model}
  return backendScalarizedModel(canonicalName(fm.name)) do
    lowerFlatModel(fm; functions = something(functionList, MetaModelica.nil))
  end
end

"""
Whether the flat model `fm` changes its structure during a simulation (OMJL): structural modes (`structuralmode`), or
a recompilation (the frontend keeps the SCode class of such a model, `scodeProgram`).
"""
_isStructural(fm::F.FLAT_MODEL)::Bool = !isempty(fm.structuralSubmodels) || fm.scodeProgram !== nothing

"""
`translate(fm; scalarize = false)`: the routes with the arrays kept, in order; `nothing` where none takes `fm`. A
variable structure system's modes first (`structuralArrayTargetCode`: OMJL's structural modes, the frontend's alone);
then OMBackend's routes on OMJLIR (`OMBackend.arraysKeptTargetCode`), `fm` lowered by `lowerFlatModel`.
"""
function _translateArraysKept(fm::F.FLAT_MODEL;
                              functionList::Union{Nothing, FunctionList},
                              mode::OMBackend.BackendMode,
                              warnMissingStartValues::Union{Nothing, Bool},
                              eliminateNonDynamic::SimCode.EliminationSetting,
                              observedFilter::Union{Nothing, Vector{String}, Vector{Regex}},
                              checkSimCode::Bool)::Union{Nothing, Tuple{String, Expr}}
  local name::String = canonicalName(fm.name)
  forgetArrayRoutes!(name)
  local lower::Function = () -> lowerFlatModel(fm; functions = something(functionList, MetaModelica.nil))
  local structural::Bool = _isStructural(fm)
  if structural
    #= a variable structure system: an array module per mode (OMJL's structural modes, the modes recompilations give)
       or, where the array form does not take a mode, the model scalarized by the backend =#
    local result::Union{Nothing, Tuple{String, Expr}} =
      @BACKEND_PERFLOG "[backendAPI] structuralArrayTargetCode" structuralArrayTargetCode(lower, name)
    result === nothing || return result
  end
  return arraysKeptTargetCode(lower, name; arrayForm = !structural, frontendLog = () -> _logFlatModel(fm, functionList),
                              mode, warnMissingStartValues, eliminateNonDynamic, observedFilter, checkSimCode)
end
