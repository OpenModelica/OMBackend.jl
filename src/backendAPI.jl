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

using ExportAll
#= For interactive evaluation. =#
using ModelingToolkit
using SymbolicUtils
using DifferentialEquations
using OrdinaryDiffEq
import ADTypes
import OrdinaryDiffEqBDF

"""
    defaultSolver()

The solver used when none is given: Rodas5P, with central finite-difference
Jacobians. Rodas5's embedded error estimate misses a right-hand side that
depends on time explicitly: on x' = cos(39t) it took 10 steps at reltol 1e-8
and ended far from the solution, where Rodas5P is right (SciML recommends
Rodas5P over Rodas5). A mass-matrix system of a shape that Rosenbrock methods
handle badly switches to [`daeFallbackSolver`](@ref).

A Rosenbrock method (not a W-method) needs an accurate Jacobian for its order
and its error estimate. Where the model has no symbolic one, forward
differences were not accurate enough: MSL HeatingRectifier accepted a step
across a diode's conduction onset with 25 times the tolerance in its error
(Capacitor1.v 2.5 % off), where central differences, like ForwardDiff, give
the reference. Finite differences, not ForwardDiff: external C functions
take no dual numbers.
"""
defaultSolver() = Rodas5P(autodiff = ADTypes.AutoFiniteDiff(fdtype = Val(:central)))

"""
    daeFallbackSolver()

FBDF with finite-difference Jacobians: what the generated
`simulateFromBuild` uses instead of a Rosenbrock method for purely algebraic
systems and for algebraic rows of generated discrete variables.
"""
daeFallbackSolver() = FBDF(autodiff = ADTypes.AutoFiniteDiff())

import .CodeGeneration
import .Runtime
import .OMJLIR
import .Passes
import .SimCode

#= Settings =#
const WARN_MISSING_START_VALUES = Ref(false)

#= The formatter of the generated code: JuliaFormatter's format_text once JuliaFormatter is loaded (the extension
   OMBackendJuliaFormatterExt sets it), else the text as it is. =#
const FORMAT_TEXT = Ref{Function}((text::String; kwargs...) -> text)

"""
    formatText(text::String; kwargs...)::String

The Julia source `text` formatted with JuliaFormatter's `format_text` (the keywords are its), or `text` itself
when JuliaFormatter is not loaded. JuliaFormatter is a weak dependency: `using JuliaFormatter` loads the extension
that provides it (`OM` loads it).
"""
formatText(text::String; kwargs...)::String = FORMAT_TEXT[](text; kwargs...)

"""
Toggle direct RHS generation, bypassing MTK's ODEProblem constructor.
When enabled, the RHS function is built directly from symbolic equations
with each call computed once, resulting in much faster
compilation for large models.

Toggle with: `OMBackend.DIRECT_RHS_GENERATION[] = false` to disable.
"""
const DIRECT_RHS_GENERATION = Ref{Bool}(true)

"""
Toggle symbolic sparse Jacobian generation for direct-RHS problems.
When enabled, the Jacobian is built from the symbolic equations and attached
to the ODEFunction, so implicit solvers do not finite-difference one RHS
column per state every step. Falls back to finite differences automatically
for systems with non-differentiable (opaque) calls.

Toggle with: `OMBackend.DIRECT_JAC_GENERATION[] = false` to disable.
"""
const DIRECT_JAC_GENERATION = Ref{Bool}(true)

"""
The symbolic Jacobian (`DIRECT_JAC_GENERATION`) differentiates the RHS as a
DAG (`_dagSparseJacobian`). Where that has no rule, Symbolics'
sparsejacobian differentiates each equation as a tree instead, a shared
subexpression once per use, and does so only when no RHS equation has more
expression-tree nodes than this; otherwise the solver finite-differences. MSL
EngineV6_analytic's 17 equations are 1,943 DAG nodes but 14.6 million tree
nodes: its 17x17 Jacobian took Symbolics 48 s and 15 GB. Of the measured MSL
examples only EngineV6_analytic, Engine1b_analytic and RobotR3.oneAxis have
equations of more than 20,000 tree nodes (at least 45k); the others stay
below 7,500 in total.
"""
const DIRECT_JAC_TREE_NODE_LIMIT = Ref{Int}(20_000)

"""
The generated code of the symbolic Jacobian's nonzeros (`_nonzeroFunctions`) as functions of at most this many Expr
nodes each: one function compiles in time and memory far beyond linear in its size. MSL
Spice3BenchmarkFourBitBinaryAdder's 5706 nonzeros (275k nodes) took 149 s and 5.8 GB as one function, past the
coverage's 8.5 GB per model with the model's 6.7 GB; of its parts 45k nodes compiled in 3.2 s, 63k in 4.3 s, 156k in
10.6 s.
"""
const DIRECT_JAC_FUNCTION_NODE_LIMIT = Ref{Int}(60_000)

"""
Toggle type erasure of direct-RHS problems via `FunctionWrapperSpecialize`.
The generated RHS (and symbolic Jacobian) are runtime-generated functions
whose type is unique per model, so the resulting `ODEProblem` type differs
per model and `solve` re-specializes its whole stepping/Newton/linear-solve
machinery for every distinct model. Wrapping the inner functions in
`FunctionWrappers` makes the problem type constant across models, so that
machinery compiles once and is reused. Correctness is preserved: the mass
matrix, sparse Jacobian and initialization are attached to the `ODEFunction`
we build ourselves, not dropped by the wrapper.

Toggle with: `OMBackend.DIRECT_RHS_TYPE_ERASE[] = false` to disable.

This also governs event-callback erasure: when on, `_eraseContinuousCallbacks`
collapses the OM-generated continuous callbacks into a single, model-independent
`VectorContinuousCallback` (MTK `process_events` callbacks are left unchanged), and
`_eraseCallbackSet` hands the solve the whole set as vectors, so models with any
callbacks share the integrator type.
"""
const DIRECT_RHS_TYPE_ERASE = Ref{Bool}(true)

const OSMC_COPYRIGHT_HEADER = """
#=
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
* This file was generated automatically by OMJL.
=#
"""

"""
  Toggle warnings for implicit default start values in MTK code generation.
"""
function warnMissingStartValues(enabled::Bool)
  WARN_MISSING_START_VALUES[] = enabled
end

"""
    BackendMode

The type of the keyword `mode` of [`translate`](@ref), [`simulate`](@ref) and [`resimulate`](@ref). Its one value,
[`MTK_MODE`](@ref), is how a scalarized model is built; the keyword is kept for existing callers and changes nothing.
A model translated with its arrays kept runs its own generated code.
"""
@enum BackendMode begin
  MTK_MODE = 3
end

"""
    MTK_MODE

The [`BackendMode`](@ref), the default: the backend builds the ModelingToolkit system, simplifies it and builds the
problem at translate time, and caches the build (CodeGeneration/IMTKGen.jl). A simulate remakes the cached problem.
Tunable parameters: [`withTunableParameters`](@ref), and `parameters` of [`simulate`](@ref) and [`resimulate`](@ref).
"""
MTK_MODE

"""
    IMTK_MODE

Deprecated: use [`MTK_MODE`](@ref). Before 2.1 it selected the cached build, which `MTK_MODE` now does.
"""
const IMTK_MODE = MTK_MODE

"The backend mode `OM.translate` / `OM.simulate` and `OMBackend.translate` / `OMBackend.simulate` take when not given."
const DEFAULT_BACKEND_MODE = Ref{BackendMode}(MTK_MODE)

"""
  MTK Models that have been compiled one time.
TODO: Optimally we should keep the frontend structure
in memory as well s.t we only recompile if the structure of the source file changes
(Unless retranslation is forced).
"""
const COMPILED_MODELS_MTK = Dict{String, Tuple{Expr, Bool, UInt64}}()


"""
The arrayPreserveDE modules translated (CodeGeneration.ArrayPreserveDE): model => (its code, whether it changed since
it was evaluated, the hash of its code).
"""
const COMPILED_MODELS_ARRAY_PRESERVE_DE = Dict{String, Tuple{Expr, Bool, UInt64}}()

"How many times each model's code was dumped in this process (`dumpGeneratedCode`)."
const CODE_DUMP_COUNT = Dict{String, Int}()
const CODE_DUMP_LOCK = ReentrantLock()

"""
    dumpGeneratedCode(modelName, code)

With `OMBACKEND_CODE_DUMP_DIR` set, write the generated module to
`<dir>/<modelName>-<n>.jl`, `n` counting the translations of the model in this
process: the reference corpus for comparing the code generation before and after
a backend change.
"""
function dumpGeneratedCode(modelName::String, code::Expr)::Nothing
  local dir = get(ENV, "OMBACKEND_CODE_DUMP_DIR", "")
  isempty(dir) && return nothing
  lock(CODE_DUMP_LOCK) do
    local n = CODE_DUMP_COUNT[modelName] = get(CODE_DUMP_COUNT, modelName, 0) + 1
    mkpath(dir)
    write(joinpath(dir, "$(modelName)-$(n).jl"), string(code))
  end
  return nothing
end

"""
arrayPreserveDE, the array-preserving code generation for flat models translated with `scalarize = false`: the
OMJLIR model lowered with its arrays kept (`reducedArrayModel`) gets a DifferentialEquations.jl module that keeps the
loops (CodeGeneration.ArrayPreserveDE); other models are scalarized and go the ModelingToolkit route. Toggle with
`OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = false`.
"""
const ARRAY_PRESERVE_DE_GENERATION = Ref{Bool}(true)

"""
`true` (the default): the array-preserving code generation also takes models with events (relations,
when, sample, initial()), asserts and initial equations. `false`: those go the ModelingToolkit path.
"""
const ARRAY_PATH_FULL = CodeGeneration.ArrayPreserveDE.FULL

"The models whose current translation is an arrayPreserveDE module."
const ARRAY_PRESERVE_DE_MODELS = Set{String}()

"""
The array ODE modules evaluated (model => (the module, the hash of its code)): a translate of the model whose code is
the same keeps the module instead of evaluating it again (`_keptArrayModule`).
"""
const ARRAY_MODULES = Dict{String, Tuple{Module, UInt64}}()

"""
The models (canonical names) the last translate lowered with their arrays kept until the simulation code
(`reducedArrayModel`: the index reduced in array form where above one; OMBACKEND_ARRAY_INDEX_REDUCTION).
"""
const ARRAY_REDUCED_MODELS = Set{String}()

"""
The models (canonical names) whose last translate took the flat model with arrays kept and scalarized it in the
backend (`backendScalarizedModel`; OMBACKEND_BACKEND_SCALARIZATION): the array form did not take them, and the
frontend did not flatten them a second time.
"""
const BACKEND_SCALARIZED_MODELS = Set{String}()

"""
Why the arrays-kept paths did not take a model at its last translate (canonical name => path => reason): what OM's
translate reports in its error where none takes the model (`scalarizedFallbackReason`, OM's
`ARRAY_PRESERVING_CODEGEN_NOT_SUPPORTED`).
"""
const ARRAY_PATH_REASONS = Dict{String, Dict{String, String}}()

"""
The arrays-kept paths, in the order a translate tries them (`declineArrayPath!`, `scalarizedFallbackReason`); a
variable structure system's first (`structuralArrayTargetCode`), its modes through the array index reduction.
"""
const ARRAY_PATHS = ("array code of the structural modes", "array index reduction", "array code after index reduction",
                     "backend scalarization")

"The arrays-kept path `path` (one of ARRAY_PATHS) did not take the model `name`, for `reason`."
function declineArrayPath!(name::String, path::String, reason::String)::Nothing
  get!(Dict{String, String}, ARRAY_PATH_REASONS, name)[path] = reason
  return nothing
end

"""
    scalarizedFallbackReason(name) -> String

Why no arrays-kept path took the model `name` (either name form): the reasons the arrays-kept paths gave at its last
translate (array index reduction, the array code after it, the backend's scalarization). OM's translate throws them
(`ARRAY_PRESERVING_CODEGEN_NOT_SUPPORTED`); it no longer flattens a second time with scalarization (JKRT 2026-11-15).
"""
function scalarizedFallbackReason(name::String)::String
  local reasons = get(ARRAY_PATH_REASONS, canonicalName(name), Dict{String, String}())
  local parts::Vector{String} = String["$(path): $(reasons[path])" for path in ARRAY_PATHS if haskey(reasons, path)]
  return isempty(parts) ? "no reason recorded" : join(parts, "; ")
end

# Per-model log-run directory captured at translate (`lower`) time. Looked up
# at simulate time by `simulate` so any dumps emitted during the
# post-MTK / `buildDirectRHSProblem` / `_solveDAEInitialization!` codegen
# paths land in the same per-model run directory as the OMJLIR/simCode logs,
# not the session root. Keyed by canonical model name.
const MODEL_RUN_DIRS = Dict{String, String}()

"""
    clearCaches!(; models=true, implementations=true, wrappers=true, extractors=true)

Clear persistent caches. By default all caches are cleared.
Use keyword arguments to selectively clear individual caches.

- `models`: compiled MTK model ASTs, the cached builds and their external objects (tables),
  which their destructors free, and the modes compiled at structural changes (`Runtime.RECOMPILED_MODES`)
- `implementations`: Modelica function implementations
- `wrappers`: RTG wrapper functions for symbolic dispatch
- `extractors`: per-element array extractor functions
"""
function clearCaches!(; models::Bool=true,
                        implementations::Bool=true,
                        wrappers::Bool=true,
                        extractors::Bool=true)
  cleared = String[]
  models          && (CodeGeneration.freeAllExternalObjects!();
                      empty!(COMPILED_MODELS_MTK);
                      empty!(IMTKGen.BUILT); empty!(IMTKGen.BUILT_AT_SIMULATE); empty!(IMTKGen.BUILT_HASH);
                      empty!(IMTKGen.REDUCED_SYSTEMS); empty!(IMTKGen.PRISTINE_P);
                      empty!(IMTKGen.TUNABLE_SETS); empty!(IMTKGen.BUILD_ERRORS);
                      empty!(CodeGeneration.DAE_REINIT);
                      empty!(Runtime.RECOMPILED_MODES);
                      empty!(ARRAY_MODULES);
                      CodeGeneration.ArrayPreserveDE.dropStart!();
                      Cache.clear!();
                      push!(cleared, "models"))
  implementations && (empty!(CodeGeneration.MODELICA_FUNCTION_IMPLS); empty!(CodeGeneration.MODELICA_FUNCTION_OWNERS);
                      empty!(CodeGeneration.MODEL_FUNCTIONS); empty!(CodeGeneration.COMPILED_CODE_SIZES);
                      empty!(CodeGeneration.COMPILED_BODIES);
                      #= the calling task's memo of the calls (another task's goes with it) and the
                         failed eager evaluations =#
                      delete!(task_local_storage(), :ombackendCallMemo);
                      @lock(CodeGeneration.EAGER_FAILURES_LOCK, empty!(CodeGeneration.EAGER_FAILURES));
                      push!(cleared, "implementations"))
  wrappers        && (empty!(CodeGeneration.MODELICA_FUNCTION_WRAPPERS); push!(cleared, "wrappers"))
  extractors      && (empty!(CodeGeneration.ELEM_FUNC_CACHE); empty!(CodeGeneration.TUPLE_ELEM_FUNC_CACHE);
                      empty!(CodeGeneration.EXTRACTOR_INFO); empty!(CodeGeneration.CALL_RGFS); push!(cleared, "extractors"))
  return cleared
end

"""
    forgetModel(modelName::String) -> Nothing

Drops the cached build of one model and frees its external objects (tables) by their
destructors, with its generated code and its run directory. For a long
run over many models (a coverage worker): without it every model's build, tables and code stay
for the whole session. A solution of the model that reads one of its tables afterwards throws;
simulate the model again for a new one (a translate).
"""
function forgetModel(modelName::String)::Nothing
  local cname = canonicalName(modelName)
  IMTKGen.forgetBuild(cname)
  Cache.remove!(cname)
  Runtime.forgetRecompiledModes!(cname)
  CodeGeneration.ArrayPreserveDE.dropStart!(Symbol(cname))
  for name in unique((modelName, cname))
    delete!(COMPILED_MODELS_MTK, name)
    delete!(COMPILED_MODELS_ARRAY_PRESERVE_DE, name)
    delete!(ARRAY_MODULES, name)
    #= else a simulate by name took it for a translated array model and found no code (MSL SignConvention after
       a coverage worker forgot it: "... model ... is not compiled") =#
    delete!(ARRAY_PRESERVE_DE_MODELS, name)
    delete!(ARRAY_REDUCED_MODELS, name)
    delete!(MODEL_RUN_DIRS, name)
  end
  return nothing
end


"""
    translate(model::OMJLIR.Model; mode = DEFAULT_BACKEND_MODE[], warnMissingStartValues = nothing,
              eliminateNonDynamic = nothing, observedFilter = nothing, checkSimCode = true)

The target code of a model another frontend lowered to OMJLIR and through its passes
(`OMBackend.Passes.runPasses!`).
"""
function translate(model::OMJLIR.Model;
                   mode::OMBackend.BackendMode = DEFAULT_BACKEND_MODE[],
                   warnMissingStartValues::Union{Nothing, Bool} = nothing,
                   eliminateNonDynamic::SimCode.EliminationSetting = nothing,
                   observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                   checkSimCode::Bool = true)
  return _translateModel(() -> model, model.name; mode, warnMissingStartValues, eliminateNonDynamic, observedFilter,
                         checkSimCode)
end

"""
    translate(lower::Function, name::String; scalarize = true, mode = DEFAULT_BACKEND_MODE[],
              warnMissingStartValues = nothing, eliminateNonDynamic = nothing, observedFilter = nothing,
              checkSimCode = true) -> Union{Nothing, Tuple{String, Expr}}

The target code of the model `name` of another frontend, as `translate` of OMFrontend's flat model: `lower()` gives
the model lowered to OMJLIR, before the passes (`OMBackend.Passes.runPasses!`), a new one at each call. It is called
for each route that reads the model as lowered, and again where a route starts over: several times with
`scalarize = false`. The lowered model's name is `name` (either name form): an `ArgumentError` otherwise, the model
is kept and simulated under it.

`scalarize = true` (the frontend scalarized the arrays): through the passes to the code for `mode`.

`scalarize = false` (the arrays kept; a scalarized model is taken too, its repeated components rolled into arrays):
the routes with the arrays kept, in order. Its index reduced in array form, to the array code
([`exportModel`](@ref)'s `Executable` is made from it); else (OMBACKEND_SCALARIZED_REDUCED_MODEL on) the reduced
model scalarized; where the array form does not take the model, or what it made does not translate or build, the
model scalarized by the backend, to the code for `mode`. `nothing` where none of these takes the model;
[`scalarizedFallbackReason`](@ref) gives the reasons. A model translated in [`withTunableParameters`](@ref) gets no
array code. A variable structure system (structural modes, a recompilation) has no array code of its modes on this
method: that route is OMFrontend's.

```julia
OMBackend.translate(() -> lowerMyModel(m), "M"; scalarize = false)
sol = OMBackend.simulate("M"; tspan = (0.0, 1.0))
```
"""
function translate(lower::Function, name::String;
                   scalarize::Bool = true,
                   mode::OMBackend.BackendMode = DEFAULT_BACKEND_MODE[],
                   warnMissingStartValues::Union{Nothing, Bool} = nothing,
                   eliminateNonDynamic::SimCode.EliminationSetting = nothing,
                   observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                   checkSimCode::Bool = true)::Union{Nothing, Tuple{String, Expr}}
  local cname::String = canonicalName(name)
  #= the code is generated, built and kept under the lowered model's name: the records here are under `name` =#
  local otherName::Base.RefValue{Union{Nothing, String}} = Ref{Union{Nothing, String}}(nothing)
  local mismatch::Function = () ->
    ArgumentError("translate: lower() gives the model $(otherName[]), not $(name): the model is kept under its lowered name")
  local named::Function = () -> begin
    local model::OMJLIR.Model = lower()
    canonicalName(model.name) == cname || (otherName[] = model.name; throw(mismatch()))
    model
  end
  if scalarize
    return _translateModel(() -> throughScalarPasses(named()), name; mode, warnMissingStartValues, eliminateNonDynamic,
                           observedFilter, checkSimCode)
  end
  forgetArrayRoutes!(cname)
  local result::Union{Nothing, Tuple{String, Expr}} =
    arraysKeptTargetCode(named, cname; mode, warnMissingStartValues, eliminateNonDynamic, observedFilter, checkSimCode)
  #= a route takes an error of the lowering for a model it declines =#
  otherName[] === nothing || throw(mismatch())
  return result
end

"""
The OMJLIR model `model`, as a frontend lowered its scalarized flat model, through the scalar passes
(`Passes.runPasses!`); the elements of its structural modes first (a frontend scalarizes the top level, not the
variables of a structural mode: `Passes.IndexReduction.scalarizeModes`).
"""
function throughScalarPasses(model::OMJLIR.Model)::OMJLIR.Model
  isempty(model.modes) || (model = Passes.IndexReduction.scalarizeModes(model))
  return Passes.runPasses!(model)
end

"""
The target code of the OMJLIR model `build()` gives (through its passes; made in the translation's log run) of the
model `name` (either name form), for `mode`. `keptRoute`: the model is what a route with the arrays kept made of it
(`_translateKept`): the routes' records stay (ARRAY_REDUCED_MODELS, BACKEND_SCALARIZED_MODELS). `frontendLog`: run in
the log run before `build()` (a frontend's debug log of its flat model).
"""
function _translateModel(build::Function, name::String;
                         keptRoute::Bool = false,
                         frontendLog::Union{Nothing, Function} = nothing,
                         mode::OMBackend.BackendMode,
                         warnMissingStartValues::Union{Nothing, Bool},
                         eliminateNonDynamic::SimCode.EliminationSetting,
                         observedFilter::Union{Nothing, Vector{String}, Vector{Regex}},
                         checkSimCode::Bool)::Tuple{String, Expr}
  local previousWarnSetting::Bool = WARN_MISSING_START_VALUES[]
  local cname::String = canonicalName(name)
  local runId = createLogRunId(name)
  MODEL_RUN_DIRS[cname] = runId
  resetFallbacks!()
  warnMissingStartValues === nothing || (WARN_MISSING_START_VALUES[] = warnMissingStartValues)
  try
    delete!(ARRAY_PRESERVE_DE_MODELS, cname)
    keptRoute || delete!(ARRAY_REDUCED_MODELS, cname)
    keptRoute || delete!(BACKEND_SCALARIZED_MODELS, cname)
    return withLogRunDir(runId) do
      frontendLog === nothing || frontendLog()
      local model::OMJLIR.Model = build()
      generateTargetCode(model; mode, eliminateNonDynamic, observedFilter, checkSimCode)
    end
  finally
    WARN_MISSING_START_VALUES[] = previousWarnSetting
  end
end

"The records of the routes with the arrays kept of the model `name` (canonical), forgotten before it is translated again."
function forgetArrayRoutes!(name::String)::Nothing
  delete!(ARRAY_PRESERVE_DE_MODELS, name)
  delete!(ARRAY_PATH_REASONS, name)
  delete!(BACKEND_SCALARIZED_MODELS, name)
  return nothing
end

"""
    arraysKeptTargetCode(lower, name; arrayForm = true, frontendLog = nothing, mode, ...) -> Union{Nothing, Tuple{String, Expr}}

The routes of `translate` with the arrays kept, in order, of the model `name` (canonical) that `lower()` lowers to
OMJLIR (`translate(lower, name; scalarize = false)`, and OMFrontend's flat model through its extension): array index
reduction (`reducedArrayModel`) and the array code (`generateReducedArrayPreserveDETargetCode`); else the array code of the
model's elements (`elementsArrayTargetCode`), the refusal of its arrays left in ARRAY_PATH_REASONS; else
(OMBACKEND_SCALARIZED_REDUCED_MODEL on) the reduced model scalarized (`scalarizedReducedModel`); else the model
scalarized by the backend before the scalar passes (`backendScalarizedModel`, recorded in BACKEND_SCALARIZED_MODELS),
so that the frontend does not flatten again. `nothing` where none takes the model, the reasons recorded
(`scalarizedFallbackReason`). `arrayForm = false`: the backend's scalarization alone (a variable structure system,
whose modes the array form did not take: `structuralArrayTargetCode`). `frontendLog`: `_translateModel`'s.
"""
function arraysKeptTargetCode(lower::Function, name::String;
                              arrayForm::Bool = true,
                              frontendLog::Union{Nothing, Function} = nothing,
                              mode::OMBackend.BackendMode,
                              warnMissingStartValues::Union{Nothing, Bool},
                              eliminateNonDynamic::SimCode.EliminationSetting,
                              observedFilter::Union{Nothing, Vector{String}, Vector{Regex}},
                              checkSimCode::Bool)::Union{Nothing, Tuple{String, Expr}}
  local options = (; frontendLog, mode, warnMissingStartValues, eliminateNonDynamic, observedFilter, checkSimCode)
  local result::Union{Nothing, Tuple{String, Expr}}
  local reduced::Union{Nothing, OMJLIR.Model} = !arrayForm ? nothing :
    @BACKEND_PERFLOG "[backendAPI] reducedArrayModel" reducedArrayModel(lower, name)
  if reduced !== nothing
    result = @BACKEND_PERFLOG "[backendAPI] generateReducedArrayPreserveDECode" generateReducedArrayPreserveDETargetCode(name,
                                                                                                           reduced; observedFilter)
    result === nothing || return result
    #= off (the default): the array code's reason is the decline's; the backend's scalarization next =#
    local scalarized::Bool = envSwitch("OMBACKEND_SCALARIZED_REDUCED_MODEL")
    local model::Union{Nothing, OMJLIR.Model} = scalarized ? scalarizedReducedModel(name, reduced) : nothing
    model === nothing || (result = _translateKept(name, model, "array index reduction", "the reduced model"; options...))
    result === nothing || return result
  end
  #= the array form does not take the model's arrays: the array code of its elements, scalars as arrays of no
     dimensions (what differs between an array's elements splits none then) =#
  if arrayForm && ARRAY_PRESERVE_DE_GENERATION[] && isempty(TUNABLE_PARAMETERS[]) && envSwitch("OMBACKEND_BACKEND_SCALARIZATION")
    result = elementsArrayTargetCode(lower, name; observedFilter)
    result === nothing || return result
  end
  #= the array form does not take the model, or what it made does not translate: the kept arrays scalarized by the
     backend before the scalar passes, so the frontend does not flatten again =#
  local scalar::Union{Nothing, OMJLIR.Model} =
    @BACKEND_PERFLOG "[backendAPI] backendScalarizedModel" backendScalarizedModel(lower, name)
  scalar === nothing && return nothing
  result = _translateKept(name, scalar, "backend scalarization", "the model scalarized by the backend"; options...)
  result === nothing || push!(BACKEND_SCALARIZED_MODELS, name)
  return result
end

"""
    elementsArrayTargetCode(lower, name; observedFilter) -> Union{Nothing, Tuple{String, Expr}}

The array code of the model `name` (canonical) that `lower()` lowers with its arrays kept, made of its arrays' elements
(`Passes.IndexReduction.scalarizeModel`), for a model whose arrays the array form does not take: MSL
MixingUnitWithContinuousControl, one element of whose filter is no state. `nothing` where the array form or code does
not take it either, or its model does not start; the reasons of the arrays kept stand then. Nor for a model without
arrays, whose elements it is already.
"""
function elementsArrayTargetCode(lower::Function, name::String;
                                 observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing)::Union{Nothing, Tuple{String, Expr}}
  local reasons::Dict{String, String} = copy(get(ARRAY_PATH_REASONS, name, Dict{String, String}()))
  local lowerElements::Function = function ()
    local lowered::OMJLIR.Model = lower()
    local names::Vector{Symbol} = Symbol[v.name for v in lowered.variables]
    local elements::OMJLIR.Model = Passes.IndexReduction.scalarizeModel(Passes.elementsOfComponentArrays!(lowered))
    names == Symbol[v.name for v in elements.variables] &&
      throw(Passes.IndexReduction.NotHandled("the elements of a model without arrays"))
    return elements
  end
  local reduced::Union{Nothing, OMJLIR.Model} = @BACKEND_PERFLOG "[backendAPI] reducedArrayModel (elements)" reducedArrayModel(lowerElements, name)
  local result::Union{Nothing, Tuple{String, Expr}} = reduced === nothing ? nothing :
    generateReducedArrayPreserveDETargetCode(name, reduced; observedFilter, alwaysStart = true)
  result === nothing && (ARRAY_PATH_REASONS[name] = reasons)
  return result
end

"""
`translate` of the model `name` (canonical) with its arrays kept from `model`, the OMJLIR model a route with the
arrays kept made of it (`path`, one of ARRAY_PATHS; `subject`: what `model` is, for the reason). Taken only where it
translates and builds: otherwise `nothing`, the reason recorded under `path`, its build forgotten, and the caller
goes on with the next route. Coverage 21 (the array form's first): a lifted if-expression left a for-equation's
iterator free (UndefVarError), a build failed (BoundsError) and the tables it had allocated were freed under the
problem that read them (Rotational Friction, CoupledClutches, Translational Brake).
"""
function _translateKept(name::String, model::OMJLIR.Model, path::String, subject::String;
                        frontendLog::Union{Nothing, Function},
                        mode::OMBackend.BackendMode,
                        warnMissingStartValues::Union{Nothing, Bool},
                        eliminateNonDynamic::SimCode.EliminationSetting,
                        observedFilter::Union{Nothing, Vector{String}, Vector{Regex}},
                        checkSimCode::Bool)::Union{Nothing, Tuple{String, Expr}}
  local reason::String
  try
    local result::Tuple{String, Expr} =
      _translateModel(() -> model, model.name; keptRoute = true, frontendLog, mode, warnMissingStartValues,
                      eliminateNonDynamic, observedFilter, checkSimCode)
    (!haskey(IMTKGen.BUILT, name) && !(name in IMTKGen.BUILT_AT_SIMULATE)) || return result
    reason = "does not build"
  catch err
    isFatal(err) && rethrow()
    reason = "does not translate ($(first(sprint(showerror, err), 200)))"
  end
  @info "[index reduction] $(name): arrays kept, $(subject) $(reason)"
  declineArrayPath!(name, path, "$(subject) $(reason)")
  IMTKGen.forgetBuild(name)
  delete!(COMPILED_MODELS_MTK, name)
  delete!(ARRAY_REDUCED_MODELS, name)
  return nothing
end

"The target code of the OMJLIR model `model` for the backend mode `mode`."
function generateTargetCode(model::OMJLIR.Model; mode::BackendMode,
                            eliminateNonDynamic::SimCode.EliminationSetting,
                            observedFilter::Union{Nothing, Vector{String}, Vector{Regex}}, checkSimCode::Bool)
  envSwitch("OMBACKEND_SOLVE_BY_INVERSES") &&
    @BACKEND_PERFLOG "[backendAPI] solveByInverses" Passes.IndexReduction.solveByInverses!(model)
  local simCode = mtkSimCode(model; eliminateNonDynamic, observedFilter)
  _checkSimCodeBeforeCodegen(simCode, checkSimCode)
  return _translationResult(@BACKEND_PERFLOG "[backendAPI] generateIMTKTargetCode" generateIMTKTargetCode(simCode))
end

"""
    knownValues(model) -> Dict{Symbol, OMJLIR.Expression}

The algebraic variables of `model` the simulation code's first passes fold to a literal (a
residual `v - c`, eliminated or not yet; a record function's output its interpretation finds constant), by
their OMJLIR names: what index reduction plans with (`Passes.IndexReduction.KNOWN_VALUES`).
SimCode of the model through the evaluation of constant function outputs
(`SimCode.simulationCodeThroughFunctionOutputs`); empty where that fails. The model is not changed: the lowering
(`SimCode.fromOMJLIR`) reads it into a representation of its own, which the passes work on (a deep copy of it was
made before: 0.11 GiB and 0.19 s of MSL EngineV6's element view, 18985 variables and 11185 equations).
"""
function knownValues(model::OMJLIR.Model)::Dict{Symbol, OMJLIR.Expression}
  local sc = try
    redirect_stdout(devnull) do
      SimCode.simulationCodeThroughFunctionOutputs(model)
    end
  catch err
    _fallback(err, :knownValues)
    return Dict{Symbol, OMJLIR.Expression}()
  end
  return _literalValues(sc, model)
end

"""
    functionOutputValues(model) -> Dict{Symbol, OMJLIR.Expression}

`knownValues` of a model of the equations that call a function and those that set a variable to a literal
(`Passes.IndexReduction.simulationValues` makes it of the equations as index reduction folds them): the simulation
code through the passes that read the calls alone (`SimCode.simulationCodeOfFunctionOutputs`). What index reduction
plans with (`Passes.IndexReduction.KNOWN_VALUES`): it reads the values of the variables a function call defines only.
`nothing` where the simulation code fails (the caller gives it the model with all its variables then).
"""
function functionOutputValues(model::OMJLIR.Model)::Union{Nothing, Dict{Symbol, OMJLIR.Expression}}
  local sc = try
    redirect_stdout(devnull) do
      SimCode.simulationCodeOfFunctionOutputs(model)
    end
  catch err
    _fallback(err, :functionOutputValues)
    return nothing
  end
  return _literalValues(sc, model)
end

"The algebraic variables of `model` the simulation code `sc` has as a literal (`v - c`: eliminated, or a residual a later pass would eliminate), by their OMJLIR names."
function _literalValues(sc::SimCode.SIM_CODE, model::OMJLIR.Model)::Dict{Symbol, OMJLIR.Expression}
  local out = Dict{Symbol, OMJLIR.Expression}()
  #= OMJLIR's names by SimCode's keys (the references' flat names: the same) =#
  local byName::Dict{String, Symbol} = Dict{String, Symbol}()
  for v in model.variables
    v.kind isa Union{OMJLIR.ALGEBRAIC, OMJLIR.ALGEBRAIC_DER} && (byName[String(v.name)] = v.name)
  end
  for eq in Iterators.flatten((sc.eliminatedEquations, sc.residualEquations))
    local e = eq.exp
    (e isa SimCode.BINARY && e.op === SimCode.OP_SUB && e.exp1 isa SimCode.EXP_CREF && e.exp2 isa SimCode.RCONST) || continue
    local n::String = SimCode.crefName(e.exp1.cref)
    local name::Union{Nothing, Symbol} = get(byName, n, nothing)
    name === nothing && continue
    out[name] = OMJLIR.REAL(e.exp2.value)
  end
  return out
end

Passes.IndexReduction.KNOWN_VALUES[] = functionOutputValues





"""
    reducedArrayModel(lower::Function, name::String) -> Union{Nothing, OMJLIR.Model}

`reducedArrayModel` of the model `name` (canonical) that `lower()` lowers to OMJLIR (a frontend's lowering, run inside
the step so that what it does not support declines the array form): through the passes keeping its arrays, its index
reduced or its states committed in array form; `nothing` where the array form does not take it, the reason recorded.
"""
function reducedArrayModel(lower::Function, name::String)::Union{Nothing, OMJLIR.Model}
  delete!(ARRAY_REDUCED_MODELS, name)
  local decline::Function = (reason::String) -> declineArrayPath!(name, "array index reduction", reason)
  if !(envSwitch("OMBACKEND_ARRAY_INDEX_REDUCTION") && envSwitch("OMBACKEND_INDEX_REDUCTION"))
    decline("switched off (OMBACKEND_ARRAY_INDEX_REDUCTION, OMBACKEND_INDEX_REDUCTION)")
    return nothing
  end
  return _arrayReductionStep(name, decline) do
    #= the functions index reduction differentiates that have no derivative: once more with theirs from their
       algorithms (`Passes.IndexReduction.withAlgorithmDerivatives!`), a derivative's own after it =#
    local underived::Vector{Symbol} = Symbol[]
    while true
      try
        return _reducedArrayModel(name) do
          local model::OMJLIR.Model = lower()
          isempty(underived) ? model :
            Passes.splitTupleEquations!(Passes.IndexReduction.withAlgorithmDerivatives!(model, underived), underived)
        end
      catch err
        (err isa Passes.IndexReduction.NotHandled && err.underived !== nothing && !(err.underived in underived)) || rethrow()
        @debug "[index reduction] $(name): the derivative of $(err.underived) from its algorithm"
        push!(underived, err.underived)
      end
    end
  end
end

"`reducedArrayModel` of the model `lower()` gives, once: NotHandled where the array form does not take it."
function _reducedArrayModel(lower::Function, name::String)::OMJLIR.Model
  local reduction::Module = Passes.IndexReduction
  local lowered::OMJLIR.Model = @BACKEND_PERFLOG "[backendAPI] lowered (arrays kept)" lower()
  #= arrays to keep: for-equations or array equations over continuous arrays, or separately declared components
     rolled into arrays (OMBACKEND_ROLL_COMPONENTS) =#
  local roll::Bool = envSwitch("OMBACKEND_ROLL_COMPONENTS") && !isempty(reduction.componentGroups(lowered.variables))
  local own::Bool = reduction.hasContinuousArrays(lowered) && reduction.hasArrayEquations(lowered)
  #= the passes lower clocked partitions to when-equations on sample() (`lowerClockedPartitions!`): nothing of a
     clock is left for the array code, which takes them as any when-equation (a tick at the start, a when body's
     assignments in their order) =#
  local model::OMJLIR.Model = @BACKEND_PERFLOG "[backendAPI] passes keeping arrays" Passes.runPassesKeepingArrays!(lowered)
  local rolled::Bool = roll && (@BACKEND_PERFLOG "[backendAPI] rollComponents!" reduction.rollComponents!(model)) > 0
  if rolled
    #= the rolled instances' elements treated differently by the plan (a gear between rolled inertias, one of them
       no state: slicing that splits most of the rolled arrays), or another form the rolled arrays do not take:
       the components as declared (rolling only saves equations); the model is lowered again, the reduction's
       splits changed it =#
    try
      @BACKEND_PERFLOG "[backendAPI] reduceIndexArrays! (rolled)" reduction.reduceIndexArrays!(model)
    catch err
      err isa reduction.NotHandled || rethrow()
      @debug "[index reduction] $(name): rolled components not taken ($(sprint(showerror, err))), as declared"
      model = Passes.runPassesKeepingArrays!(lower())
      reduction.reduceIndexArrays!(model; arrays = own)
    end
  elseif own
    @BACKEND_PERFLOG "[backendAPI] reduceIndexArrays!" reduction.reduceIndexArrays!(model)
  else
    #= none to keep: its index reduced, or its states committed, in the array form all the same (the array code
       takes a model of scalars as arrays of no dimensions) =#
    reduction.reduceIndexArrays!(model; arrays = false)
  end
  return model
end

"""
    scalarizedReducedModel(name, reduced) -> Union{Nothing, OMJLIR.Model}

The model reduced in array form (`reducedArrayModel`; not changed) scalarized for the scalar
simulation code (`scalarizeArrays`), its derivative unknowns solved for (`solveDerivatives!`,
OMBACKEND_SOLVE_DERIVATIVES); recorded in ARRAY_REDUCED_MODELS. `nothing` where that fails (the
reason recorded as `reducedArrayModel`'s), and for a model of index 1 (its states committed for the array code only):
the frontend scalarizes it as before.
"""
function scalarizedReducedModel(name::String, reduced::OMJLIR.Model)::Union{Nothing, OMJLIR.Model}
  local decline::Function = (reason::String) -> declineArrayPath!(name, "array index reduction", reason)
  local reduction::Module = Passes.IndexReduction
  reduction.indexReduced(reduced) || return nothing
  #= if-expressions that read a for-equation's iterator, which the passes left inline (the array code reads them
     there): lifted once their for-equations are unrolled, as the scalar passes lift the others =#
  local inline::Set{Int} = Set{Int}(i for (i, eq) in enumerate(reduced.continuous[1].equations)
                                    if eq isa OMJLIR.FOR_EQUATION && Passes.ifReadsIterator(eq))
  local scalar::Union{Nothing, OMJLIR.Model} = _arrayReductionStep(name, decline) do
    local view::Passes.IndexReduction.Scalarized = reduction.scalarizeArrays(reduced)
    local s::OMJLIR.Model = view.model
    local selected = IdSet{OMJLIR.Equation}(s.continuous[1].equations[j] for (j, origin) in enumerate(view.origins)
                                             if origin.equation in inline)
    #= the discrete definitions of for-equations, which the arrays-kept passes left (`liftDiscreteEquations!` takes
       scalar equations): lifted once unrolled, before their if-expressions as in the scalar passes; left equations,
       their pre() read as the variable itself =#
    Passes.liftDiscreteEquations!(s)
    Passes.liftIfExpressions!(s, findall(eq -> eq in selected, s.continuous[1].equations))
    #= the parameter references as the scalar pipeline resolves them (the arrays-kept passes keep them for the array
       code, whose parameters can all be overridden) =#
    Passes.resolveBindingReferences!(s)
    envSwitch("OMBACKEND_SOLVE_DERIVATIVES") && reduction.solveDerivatives!(s, s.continuous[1])
    s
  end
  scalar === nothing || push!(ARRAY_REDUCED_MODELS, name)
  return scalar
end

"""
    backendScalarizedModel(lower::Function, name::String) -> Union{Nothing, OMJLIR.Model}

The model `name` (canonical) that `lower()` lowers to OMJLIR with its arrays kept, scalarized by the backend
(`Passes.IndexReduction.scalarizeModel`: its partitions and structural modes) and through the scalar
passes with index reduction (`Passes.runPasses!`): what the frontend's scalarizing flatten, lowered and through the
passes, gives, without flattening again. For the models the array form does not take (`reducedArrayModel`).
`nothing` where the element view does not take the model (switched off, OMBACKEND_BACKEND_SCALARIZATION; what it
does not handle: logged; another error: a warning), the reason recorded (`declineArrayPath!`, "backend
scalarization"): OM's translate throws then (`ARRAY_PRESERVING_CODEGEN_NOT_SUPPORTED`).
"""
function backendScalarizedModel(lower::Function, name::String)::Union{Nothing, OMJLIR.Model}
  local decline::Function = (reason::String) -> declineArrayPath!(name, "backend scalarization", reason)
  if !envSwitch("OMBACKEND_BACKEND_SCALARIZATION")
    decline("switched off (OMBACKEND_BACKEND_SCALARIZATION)")
    return nothing
  end
  return _arrayReductionStep(name, decline; route = "the backend's scalarization") do
    Passes.runPasses!(Passes.IndexReduction.scalarizeModel(Passes.elementsOfComponentArrays!(lower())))
  end
end

"""
`f()`, a step of the route `route` of the model `name` (canonical) with its arrays kept: a model it does not handle
(NotHandled, UnsupportedLowering) logged and declined (`decline`), another error (the optional route fails where it
should refuse) a warning and declined; `nothing` then.
"""
function _arrayReductionStep(f::Function, name::String, decline::Function;
                             route::String = "the array form")::Union{Nothing, OMJLIR.Model}
  local reduction::Module = Passes.IndexReduction
  try
    return f()
  catch err
    isFatal(err) && rethrow()
    if err isa Union{reduction.NotHandled, UnsupportedLowering}
      @info "[index reduction] $(name): arrays kept, $(route) does not take it: $(sprint(showerror, err))"
      decline(sprint(showerror, err))
    else
      @warn "[index reduction] $(name): arrays kept, an error in $(route) ($(sprint(showerror, err)))"
      decline("an error: $(sprint(showerror, err))")
    end
    return nothing
  end
end

"""
    generateReducedArrayPreserveDETargetCode(name, reduced; observedFilter = nothing) -> Union{Nothing, Tuple{String, Expr}}

The array ODE module of the model `name` (canonical) whose index was reduced in array form (`reduced`,
`reducedArrayModel`; not changed): its derivative unknowns solved in array form
(`Passes.IndexReduction.solvedInArrays`), in the array code's form (`Passes.arrayCodeForm!`), lowered into its
simulation code (`SimCode.lowerArraySystem`), from which ArrayPreserveDE generates it; cached as an arrayPreserveDE
model (`_registerArrayPreserveDEModule!`), recorded in ARRAY_PRESERVE_DE_MODELS and ARRAY_REDUCED_MODELS.
`nothing` where it is outside the array code's scope (ARRAY_PRESERVE_DE_GENERATION off, tunable parameters,
an algebraic loop left, ...): the reason logged and recorded (`declineArrayPath!`, "array code after
index reduction"), and the caller goes on with the next route.
`observedFilter`: the translation's (a validation's reference signals), whose parameters the array code holds
(`SimCode.Domains.domainSystem`) as the scalar path does.
"""
function generateReducedArrayPreserveDETargetCode(name::String, reduced::OMJLIR.Model;
                                                 observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing,
                                                 alwaysStart::Bool = false)::Union{Nothing, Tuple{String, Expr}}
  local decline::Function = (reason::String) -> begin
    @info "[backendAPI] array code after index reduction not taken for $(name): $(reason)"
    declineArrayPath!(name, "array code after index reduction", reason)
    nothing
  end
  ARRAY_PRESERVE_DE_GENERATION[] || return decline("switched off (OMBackend.ARRAY_PRESERVE_DE_GENERATION)")
  isempty(TUNABLE_PARAMETERS[]) || return decline("withTunableParameters (the ModelingToolkit path's tunable sets)")
  local (modelName::Union{Nothing, String}, modelCode::Union{String, Expr}) = try
    _arrayModuleCode(reduced, name; observedFilter)
  catch err
    isFatal(err) && rethrow()
    return decline(_arrayCodeReason(name, err))
  end
  modelName === nothing && return decline(string(modelCode))
  return _registeredArrayModel(name, modelCode, decline; alwaysStart)
end

"""
    _arrayModuleCode(reduced, moduleName; owner = moduleName) -> Tuple{Union{Nothing, String}, Union{String, Expr}}

The array module `moduleName` of the model whose index was reduced in array form (`reduced`, `reducedArrayModel`; not
changed), as `generateArrayPreserveDECode` gives it: its derivative unknowns solved in array form
(`Passes.IndexReduction.solvedInArrays`), in the array code's form (`Passes.arrayCodeForm!`), lowered into its
simulation code (`SimCode.lowerArraySystem`). `owner`: the model whose build owns its external objects (a structural
mode's: the model of the modes).
"""
function _arrayModuleCode(reduced::OMJLIR.Model, moduleName::String;
                          owner::String = moduleName,
                          observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing)::Tuple{Union{Nothing, String}, Union{String, Expr}}
  #= what is solved unevenly is taken in the compact forms first (`Passes.IndexReduction.SolveForms`: arrays in
     pieces, for-equations over runs of their iterations, literal subscripts beside iterators). Where the array code
     does not take the result and such a form was used, once more without them (those arrays split, those
     for-equations unrolled, as before these forms): a body that stays inside a for-equation can be one the array code
     declines (a scalar product of one-element vectors: MSL 4.1.0's thyristor bridges with DC drives, which then went
     the scalarized route and stopped at MaxIters) =#
  local forms::Passes.IndexReduction.SolveForms = Passes.IndexReduction.SolveForms()
  local taken::Union{Nothing, Tuple{Union{Nothing, String}, Union{String, Expr}}} = try
    _arrayModuleCodeOf(reduced, moduleName, owner, forms, observedFilter)
  catch err
    (isFatal(err) || !forms.used[]) && rethrow()
    nothing
  end
  (taken !== nothing && (taken[1] !== nothing || !forms.used[])) && return taken
  return _arrayModuleCodeOf(reduced, moduleName, owner, Passes.IndexReduction.SolveForms(false, Ref(false)), observedFilter)
end

"`_arrayModuleCode` with what is solved unevenly taken in the forms `forms`."
function _arrayModuleCodeOf(reduced::OMJLIR.Model, moduleName::String, owner::String,
                            forms::Passes.IndexReduction.SolveForms,
                            observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing)::Tuple{Union{Nothing, String}, Union{String, Expr}}
  #= solvedInArrays splits arrays in place (splitArrays!), a split that throws part-way leaves its model half split:
     a copy, so the scalarized fallback reads `reduced` as reduced =#
  local working::OMJLIR.Model = Passes.IndexReduction.workingModel(reduced)
  #= the elements the reduction made (`REDUCED_ELEMENTS`), for the solve's first view =#
  local shared::Passes.IndexReduction.ElementCache = Passes.IndexReduction.takeReducedElements!(reduced, working)
  local (solved::OMJLIR.Model, _) = @BACKEND_PERFLOG "[backendAPI] solvedInArrays" Passes.IndexReduction.solvedInArrays(working; shared, forms)
  @BACKEND_PERFLOG "[backendAPI] arrayCodeForm!" Passes.arrayCodeForm!(solved)
  local sc::SimCode.SIM_CODE = @BACKEND_PERFLOG "[backendAPI] array simulation code" SimCode.lowerArraySystem(solved; shared)
  #= the functions' parts that read their calls' constant arguments only: computed once =#
  sc = @BACKEND_PERFLOG "[backendAPI] specializeConstantArguments" SimCode.specializeConstantArguments(sc; parametersConstant = FIXED_PARAMETERS[])
  #= the observed filter's parameters (a validation's reference signals) held by the array code (`domainSystem`) =#
  observedFilter === nothing || (sc = SimCode.update(sc; observedFilter = _observedFilterStrings(observedFilter)))
  return @BACKEND_PERFLOG "[backendAPI] array code (after index reduction)" CodeGeneration.ArrayPreserveDE.generateArrayPreserveDECode(sc, moduleName; owner)
end

"""
The reason the error `err` of the array code's generation of the model `name` (`_arrayModuleCode`) declines it: what
the array form does not handle (NotHandled, UnsupportedLowering), another error (also a warning).
"""
function _arrayCodeReason(name::String, err::Exception)::String
  err isa Passes.IndexReduction.NotHandled && return sprint(showerror, err)
  err isa UnsupportedLowering &&
    return err.construct === nothing ? err.what : string(err.what, ": ", SimCode.Domains._str(err.construct))
  @warn "[backendAPI] array code after index reduction for $(name): an error ($(first(sprint(showerror, err), 300)))"
  return string("an error: ", first(sprint(showerror, err), 300))
end

"""
The array module `modelCode` of the model `name` cached and recorded (`_registerArrayPreserveDEModule!`,
ARRAY_REDUCED_MODELS), `(name, modelCode)`; declined (`decline`, `nothing`) where it does not start
(`_arrayStartFailure`).
"""
function _registeredArrayModel(name::String, modelCode::Expr, decline::Function; alwaysStart::Bool = false)::Union{Nothing, Tuple{String, Expr}}
  _registerArrayPreserveDEModule!(name, modelCode)
  local failure::Union{Nothing, String} = @BACKEND_PERFLOG "[backendAPI] array model's start checked" _arrayStartFailure(name, modelCode; alwaysStart)
  if failure !== nothing
    delete!(ARRAY_PRESERVE_DE_MODELS, name)
    delete!(COMPILED_MODELS_ARRAY_PRESERVE_DE, name)
    return decline(failure)
  end
  push!(ARRAY_REDUCED_MODELS, name)
  return (name, modelCode)
end

"""
    structuralArrayTargetCode(lower, name) -> Union{Nothing, Tuple{String, Expr}}

The array model of the variable structure system `name` (canonical; OMJL's structural modes and recompilations,
`Passes.isStructural`) that `lower()` lowers to OMJLIR: a module of one array module per mode
(`ArrayPreserveDE.structuralModesModule`), each mode's model (`Passes.modeModels`; the model itself where it has no
modes) through the array form (`reducedArrayModel`) to its array code (`_arrayModuleCode`). The modes a recompilation
gives are compiled during the simulation (`recompiledArrayModules`). Cached and recorded as the arrayPreserveDE models
(`_registeredArrayModel`). `nothing` where the array form or code does not take a mode: the reason recorded
(`declineArrayPath!`, "array code of the structural modes", or reducedArrayModel's), and the caller scalarizes.
"""
function structuralArrayTargetCode(lower::Function, name::String)::Union{Nothing, Tuple{String, Expr}}
  local decline::Function = (reason::String) -> begin
    @info "[backendAPI] array code of the structural modes not taken for $(name): $(reason)"
    declineArrayPath!(name, "array code of the structural modes", reason)
    nothing
  end
  ARRAY_PRESERVE_DE_GENERATION[] || return decline("switched off (OMBackend.ARRAY_PRESERVE_DE_GENERATION)")
  isempty(TUNABLE_PARAMETERS[]) || return decline("withTunableParameters (the ModelingToolkit path's tunable sets)")
  local modes::Vector{Tuple{String, Expr}} = Tuple{String, Expr}[]
  local initialMode::String = name
  local frontendModel::Any = nothing
  try
    local lowered::OMJLIR.Model = @BACKEND_PERFLOG "[backendAPI] lowered (arrays kept)" lower()
    frontendModel = lowered.frontendModel
    if isempty(lowered.modes)
      #= a model that recompiles: its first mode is the model; lowered again where the array form needs it again =#
      local fresh::Base.RefValue{Bool} = Base.RefValue{Bool}(true)
      local again::Function = () -> fresh[] ? (fresh[] = false; lowered) : lower()
      local reduced::Union{Nothing, OMJLIR.Model} = reducedArrayModel(again, name)
      reduced === nothing && return nothing
      local (moduleName::Union{Nothing, String}, code::Union{String, Expr}) = _arrayModuleCode(reduced, "Mode_1"; owner = name)
      moduleName === nothing && return decline(string(code))
      push!(modes, (name, code))
    else
      initialMode = something(lowered.initialMode, first(lowered.modes).name)
      local made::ModeModules = _modeModules(lowered, name, "Mode")
      made === nothing && return nothing
      made isa String && return decline(made)
      append!(modes, made)
    end
  catch err
    isFatal(err) && rethrow()
    return decline(_arrayCodeReason(name, err))
  end
  local modelCode::Expr = CodeGeneration.ArrayPreserveDE.structuralModesModule(name, modes, initialMode, frontendModel)
  return _registeredArrayModel(name, modelCode, decline)
end

"""
The array modules of a model's structural modes (`_modeModules`): each mode's name and module; the reason where a mode
has no array code; `nothing` where a mode is outside the array form.
"""
const ModeModules = Union{Nothing, String, Vector{Tuple{String, Expr}}}

"""
    _modeModules(lowered, name, prefix) -> ModeModules

The array modules of the structural modes of the lowered model `lowered` of the array model `name` (`Passes.modeModels`),
each its mode's name and module, named `<prefix>_<k>`: `nothing` where a mode is outside the array form
(`reducedArrayModel`), the reason where a mode has no array code.
"""
function _modeModules(lowered::OMJLIR.Model, name::String, prefix::String)::ModeModules
  local modes::Vector{Tuple{String, Expr}} = Tuple{String, Expr}[]
  for (k::Int, model::OMJLIR.Model) in enumerate(Passes.modeModels(lowered))
    local modeName::String = lowered.modes[k].name
    local reduced::Union{Nothing, OMJLIR.Model} = reducedArrayModel(() -> deepcopy(model), name)
    reduced === nothing && return nothing
    local (moduleName::Union{Nothing, String}, code::Union{String, Expr}) =
      _arrayModuleCode(reduced, string(prefix, "_", k); owner = name)
    moduleName === nothing && return string("the mode ", modeName, ": ", code)
    push!(modes, (modeName, code::Expr))
  end
  return modes
end

"""
    recompiledArrayModules(name, frontendModel, element, value, moduleName) -> Tuple{Vector{Tuple{String, Expr}}, Any}

The array modules of the array model `name` (`structuralArrayTargetCode`) recompiled at a structural change, each its
mode's name and module, and their frontend model: the frontend's model `frontendModel` with the element `element` set
to `value`, instantiated again with its arrays kept (`Runtime.recompiledArrayModel`), through the array form and code
as the model's modes at its translate. A model without structural modes is one, named `moduleName` (its mode's name
`name`); a model with modes has one per mode, `<moduleName>_<k>`. An error where they do not take it.
"""
function recompiledArrayModules(name::String, @nospecialize(frontendModel), element::String,
                                value::Union{Bool, Int, Float64}, moduleName::String)::Tuple{Vector{Tuple{String, Expr}}, Any}
  local change::String = string(element, " = ", value)
  local lowered::OMJLIR.Model = Runtime.recompiledArrayModel(frontendModel, name, element, value)
  #= the translate's record of the model kept (reducedArrayModel drops it at its start) =#
  local recorded::Bool = name in ARRAY_REDUCED_MODELS
  try
    if !isempty(lowered.modes)
      local made::ModeModules = _modeModules(lowered, name, moduleName)
      made === nothing && error(string("array model ", name, ": a mode recompiled with ", change,
                                       " is outside the array form (", scalarizedFallbackReason(name), ")"))
      made isa String && error(string("array model ", name, ": recompiled with ", change, ", ", made))
      return (made, lowered.frontendModel)
    end
    #= lowered again where the array form needs it again =#
    local fresh::Base.RefValue{Bool} = Base.RefValue{Bool}(true)
    local lower::Function = () -> fresh[] ? (fresh[] = false; lowered) :
      Runtime.recompiledArrayModel(frontendModel, name, element, value)
    local reduced::Union{Nothing, OMJLIR.Model} = reducedArrayModel(lower, name)
    reduced === nothing &&
      error(string("array model ", name, ": the mode recompiled with ", change, " is outside the array form (",
                   scalarizedFallbackReason(name), ")"))
    local (modelName::Union{Nothing, String}, code::Union{String, Expr}) = _arrayModuleCode(reduced, moduleName; owner = name)
    modelName === nothing &&
      error(string("array model ", name, ": the mode recompiled with ", change, " has no array code (", code, ")"))
    return (Tuple{String, Expr}[(name, code::Expr)], reduced.frontendModel)
  finally
    recorded && push!(ARRAY_REDUCED_MODELS, name)
  end
end

"""
    _arrayStartFailure(name, modelCode; alwaysStart = false) -> Union{Nothing, String}

Why the array model `name` does not start, `nothing` where it does: a model with an algebraic loop (a large one,
`ArrayPreserveDE.blockSolve!`, or a family solved by a generated Newton) has its problem built once at the translate, as
the ModelingToolkit routes are taken only where they build (`_translateKept`). Its loops are solved by Newton from
the start values, and a kinematic loop's Jacobian is singular there (MSL MultiBody Fourbar1: rank 2 of 12 with the
rotation matrices at their zero starts): the simulation ended in "the initial system: the algebraic loop ... has no
solution", with no route left to take. Not while a package image is generated (no module is evaluated then), nor
for a model without a loop, unless `alwaysStart` (a model that has another route: `elementsArrayTargetCode`).
"""
function _arrayStartFailure(name::String, modelCode::Expr; alwaysStart::Bool = false)::Union{Nothing, String}
  (alwaysStart || _calls(modelCode, CodeGeneration.ArrayPreserveDE.blockSolve!) || _calls(modelCode, CodeGeneration.ArrayPreserveDE.loopFamilySolve!)) ||
    return nothing
  ccall(:jl_generating_output, Cint, ()) == 1 && return nothing
  try
    local mod::Module = _evaluatedModel(name)
    if Base.invokelatest(isdefined, mod, :ENTRY)
      #= kept for the first simulation, which starts where most do; from another time it solves its own =#
      Base.invokelatest(() -> CodeGeneration.ArrayPreserveDE.keepStart!(mod.ENTRY, 0.0))
    else
      getMTKProblem(name)
    end
    return nothing
  catch err
    isFatal(err) && rethrow()
    return string("the array model does not start: ", first(replace(sprint(showerror, err), r"\s+" => " "), 300))
  end
end

"Whether the code `ex` calls the function `f` (a function object in the head of a call)."
_calls(ex::Expr, f::Function)::Bool =
  (ex.head === :call && !isempty(ex.args) && ex.args[1] === f) || any(a -> a isa Expr && _calls(a, f), ex.args)


"""
    mtkSimCode(model; eliminateNonDynamic = nothing, observedFilter = nothing) -> SimCode.SIM_CODE

The simulation code MTK mode generates code from: the OMJLIR model `model` through
the SimCode passes (SimCode.simulationCode), renamed to the generated code's identifiers
(SimCode.codeView). A translate's, and that of a model recompiled during its simulation
(Runtime.translateToSimCode).
"""
mtkSimCode(model::OMJLIR.Model; eliminateNonDynamic::SimCode.EliminationSetting = nothing,
           observedFilter::Union{Nothing, Vector{String}, Vector{Regex}} = nothing)::SimCode.SIM_CODE =
  SimCode.codeView(SimCode.simulationCode(model; eliminateNonDynamic,
                                          observedFilter = observedFilter === nothing ? nothing : _observedFilterStrings(observedFilter)))

function _translationResult(result::Tuple{String, Expr})::Tuple{String, Expr}
  dumpGeneratedCode(result[1], result[2])
  return result
end

"""
The simulation code checked before the code generation (SimCode.check): a reference that
resolves to no variable, eliminated variable or builtin (the code generation would otherwise
throw a bare UndefVarError deep in MTK), and a variable or reference without its IR reference or
with structure in a part's name (`checkReferences`: the passes would answer structural questions
on it wrongly), abort it with the located reasons; the other violations are reported.
"""
function _checkSimCodeBeforeCodegen(simCode::SimCode.SIM_CODE, checkSimCode::Bool)::Nothing
  checkSimCode || return nothing
  local result = SimCode.check(simCode)
  local blocking = filter(v -> v.severity === :error && v.rule in (:cref_resolution, :references), result.violations)
  if !isempty(blocking)
    local details = join([string("  - ", v.rule, " @ ", v.where, ": ", v.detail) for v in blocking], "\n")
    throw(SimCode.SimCodeCheckError(
      string("Code generation aborted for ", simCode.name, ": ", length(blocking),
             " violation(s) of the simulation code's references: a component reference that resolves ",
             "to no simulation variable, eliminated variable or builtin (code generation would raise an ",
             "undefined-variable error), or one without its IR reference.\n", details)))
  end
  SimCode.report(stderr, result; modelName = simCode.name)
  return nothing
end

#= Final SimCode of the most recent codegen, for interactive inspection. =#
const LAST_SIM_CODE = Ref{Any}(nothing)

"""
`generateIMTKTargetCode(simCode)`: the ModelingToolkit code of `simCode` (`IMTKGen.generateIMTKCode`), its system
built and structurally simplified in the backend and the build cached. Caches the code into `COMPILED_MODELS_MTK`.
"""
function generateIMTKTargetCode(simCode::SimCode.SIM_CODE)::Tuple{String, Expr}
  LAST_SIM_CODE[] = simCode
  #= IMTKGen.generateIMTKCode evals the (current) module while building, so the
     loaded module is already fresh: record changeDetected = false so a later
     simulate on this model does not needlessly re-eval the module. A
     structural model's module is evaluated at its first simulate (simulateIMTK):
     changed until then. So is the module of a failed build (its external objects
     freed by forgetBuild); its simulate throws the build's error (BUILD_ERRORS). =#
  (modelName::String, modelCode::Expr) = IMTKGen.generateIMTKCode(simCode)
  local codeHash = hash(modelCode)
  @debug "[IMTK GEN] generated target code" model=modelName codeHash=codeHash
  local cname = canonicalName(modelName)
  local structural::Bool = SimCode.hasStructuralTransitions(simCode) || SimCode.hasSubModels(simCode)
  COMPILED_MODELS_MTK[modelName] = (modelCode, structural || !haskey(IMTKGen.BUILT, cname), codeHash)
  Cache.store!(cname, () -> (modelCode, get(IMTKGen.BUILT, cname, nothing), get(IMTKGen.PRISTINE_P, cname, nothing)))
  return (modelName, modelCode)
end

function getCompiledModel(modelName::String)::Expr
  haskey(COMPILED_MODELS_MTK, modelName) ||
    error("Model $(modelName) is not compiled (OMBackend.translate first). Translated: $(join(availableModels(), ", "))")
  return COMPILED_MODELS_MTK[modelName][1]
end

"The arrayPreserveDE module `modelCode` of the model `modelName` cached, recorded in ARRAY_PRESERVE_DE_MODELS."
function _registerArrayPreserveDEModule!(modelName::String, modelCode::Expr)::Nothing
  dumpGeneratedCode(modelName, modelCode)
  local codeHash::UInt64 = hash(modelCode)
  #= evaluated again at the next simulate, unless the module evaluated from the same code is the one defined (a
     module of this name may be another path's) =#
  COMPILED_MODELS_ARRAY_PRESERVE_DE[modelName] = (modelCode, !_keptArrayModule(modelName, modelCode, codeHash), codeHash)
  Cache.store!(modelName, () -> modelCode)
  #= and the ModelingToolkit path's build goes: its module is replaced, and its code (the same
     for a model without arrays) would reuse the build at its next translate =#
  IMTKGen.forgetBuild(modelName)
  push!(ARRAY_PRESERVE_DE_MODELS, modelName)
  return nothing
end

"""
    _keptArrayModule(modelName, modelCode, codeHash) -> Bool

Whether the array module evaluated last for `modelName` (ARRAY_MODULES) is kept for the code `modelCode` (hash
`codeHash`): the same code, and that module still the one defined (no other path's replaced it). A translate of an
unchanged model (a model of a file simulated again) then does not compile its module again. Not for code that makes
external objects (tables): `_registerArrayPreserveDEModule!` frees the model's objects (`forgetBuild`), and the module makes
them at its evaluation.
"""
function _keptArrayModule(modelName::String, modelCode::Expr, codeHash::UInt64)::Bool
  local previous::Union{Nothing, Tuple{Module, UInt64}} = get(ARRAY_MODULES, modelName, nothing)
  (previous === nothing || previous[2] != codeHash) && return false
  local sym::Symbol = Symbol(modelName)
  (_modelDefined(sym) && _modelModule(sym) === previous[1]) || return false
  return !_calls(modelCode, CodeGeneration._externalObjectRef)
end

"""
  Returns true if the model was compiled again
"""
function modelWasCompiledAgain(modelName)
  return COMPILED_MODELS_MTK[modelName][2]
end

"""
    modelEvaluated!(modelName::String) -> Nothing

The module of `modelName` was evaluated from its latest code: `modelWasCompiledAgain` is false
until a translate changes the code.
"""
function modelEvaluated!(modelName::String)::Nothing
  local (code, _, h) = COMPILED_MODELS_MTK[modelName]
  COMPILED_MODELS_MTK[modelName] = (code, false, h)
  return nothing
end

"The code of the arrayPreserveDE module of `modelName`."
function getCompiledModelArrayPreserveDE(modelName::String)::Expr
  haskey(COMPILED_MODELS_ARRAY_PRESERVE_DE, modelName) ||
    error("arrayPreserveDE model $(modelName) is not compiled. Available arrayPreserveDE models: " *
          join(keys(COMPILED_MODELS_ARRAY_PRESERVE_DE), ", "))
  return COMPILED_MODELS_ARRAY_PRESERVE_DE[modelName][1]
end

"Whether the arrayPreserveDE code of `modelName` changed since its module was evaluated."
modelWasCompiledAgainArrayPreserveDE(modelName::String)::Bool = COMPILED_MODELS_ARRAY_PRESERVE_DE[modelName][2]

"""
The arrayPreserveDE module of `modelName` evaluated (`moduleToEvaluate`): later calls reuse it until it changes.
"""
function _evalModelArrayPreserveDE(modelName::String, modelCode::Expr)::Nothing
  @BACKEND_PERFLOG "[backendAPI] evaluate the arrayPreserveDE module" (@eval $(CodeGeneration.ArrayPreserveDE.moduleToEvaluate(modelCode)))
  local (code::Expr, _, h::UInt64) = COMPILED_MODELS_ARRAY_PRESERVE_DE[modelName]
  COMPILED_MODELS_ARRAY_PRESERVE_DE[modelName] = (code, false, h)
  ARRAY_MODULES[modelName] = (_modelModule(Symbol(modelName)), h)
  return nothing
end

"""
    availableModels() -> Vector{String}

The names of the translated models (the names [`translate`](@ref) recorded, either route), sorted.
"""
function availableModels()::Vector{String}
  return sort!(collect(union(keys(COMPILED_MODELS_MTK), keys(COMPILED_MODELS_ARRAY_PRESERVE_DE))))
end

"""
    simulate(modelName::String; mode = DEFAULT_BACKEND_MODE[], tspan = (0.0, 1.0), solver = defaultSolver(),
             overwriteCache = false, kwargs...) -> ODESolution

Simulate the translated model `modelName` (either name form, [`canonicalName`](@ref)) over `tspan` with `solver`
(an OrdinaryDiffEq algorithm, `Tsit5()`; [`defaultSolver`](@ref)). `mode` is a [`BackendMode`](@ref).
`overwriteCache` rebuilds the problem. A run from another start time than the build's (`translate` builds at 0)
builds at `tspan[1]` once; the next run from there reuses that build. `parameters` (name => value) sets parameters for this run: any parameter of a
model the arrays-kept path translated, the parameters kept tunable at translate time ([`withTunableParameters`](@ref))
of another. A build that failed at translate throws its error; it is not built again. The other keyword arguments go to `solve`. A violated
`assert` throws [`ModelicaAssertionError`](@ref).

```julia
OMBackend.simulate("HelloWorld"; tspan = (0.0, 2.0), reltol = 1e-6)
```
"""
function simulate(modelName::String;
                  mode::BackendMode = DEFAULT_BACKEND_MODE[],
                  tspan = (0.0, 1.0),
                  solver = defaultSolver(),
                  overwriteCache::Bool = false,
                  kwargs...)
  modelName = canonicalName(modelName)
  #= A model translated by arrayPreserveDE runs its own module. =#
  modelName in ARRAY_PRESERVE_DE_MODELS && return _simulateArrayPreserveDE(modelName, tspan, solver, overwriteCache; kwargs...)
  #= overwriteCache forces a fresh build: bypass the codeHash reuse check so the cached problem is rebuilt (not just
     remade) before simulate, at the run's start time (no second build there). A failed rebuild is the simulate's
     error (simulateIMTK). =#
  if overwriteCache
    IMTKGen.withBuildStart(tspan[1]) do
      IMTKGen._buildAndCache(modelName, getCompiledModel(modelName); overwriteCache = true)
    end
  end
  #= the build cached at translate time (no structural_simplify re-run) =#
  local _runDir = get(MODEL_RUN_DIRS, modelName, nothing)
  local _doSim = () -> IMTKGen.simulateIMTK(modelName, tspan, solver; kwargs...)
  try
    return _runDir === nothing ? _doSim() : withLogRunDir(_doSim, _runDir)
  catch err
    #= A violated assert is the model's result, not a failure of the tool. =#
    err isa CodeGeneration.ModelicaAssertionError ||
      @error "MTK simulate failed" exception_type=typeof(err) mode=mode model=modelName
    rethrow(err)
  end
end

"""
    _simulateArrayPreserveDE(modelName, tspan, solver, overwriteCache; kwargs...)

`simulate` of a model translated by arrayPreserveDE: its module evaluated where it is not yet or its code
changed (or `overwriteCache`), then its own `simulate`.
"""
function _simulateArrayPreserveDE(modelName::String, tspan, solver, overwriteCache::Bool; kwargs...)
  local modelCode::Expr = getCompiledModelArrayPreserveDE(modelName)
  try
    local needsEval::Bool = overwriteCache || !_modelDefined(Symbol(modelName)) ||
      modelWasCompiledAgainArrayPreserveDE(modelName)
    needsEval && _evalModelArrayPreserveDE(modelName, modelCode)
    #= the first simulate of a module compiles its functions =#
    return @BACKEND_PERFLOG "[backendAPI] arrayPreserveDE simulate" Base.invokelatest() do
      local mod::Module = getfield(OMBackend, Symbol(modelName))
      #= the method common to every model; a model with modes has its own =#
      isdefined(mod, :ENTRY) ? CodeGeneration.ArrayPreserveDE.simulateEntry(mod.ENTRY, tspan, solver; kwargs...) : mod.simulate(tspan, solver; kwargs...)
    end
  catch err
    err isa CodeGeneration.ModelicaAssertionError ||
      @error "Interactive evaluation failed" exception_type=typeof(err) model=modelName
    rethrow(err)
  end
end

"""
The module of the translated model `modelName` (canonical), evaluated where it is not or was translated again (or with
`overwriteCache`); the replaced module's build and external objects go with it.
"""
function _evaluatedModel(modelName::String; overwriteCache::Bool = false)::Module
  local arrayModel::Bool = modelName in ARRAY_PRESERVE_DE_MODELS
  local modelCode::Expr = arrayModel ? getCompiledModelArrayPreserveDE(modelName) : getCompiledModel(modelName)
  local needsEval::Bool = overwriteCache || !_modelDefined(Symbol(modelName)) ||
    (arrayModel ? modelWasCompiledAgainArrayPreserveDE(modelName) : modelWasCompiledAgain(modelName))
  if needsEval
    arrayModel || IMTKGen.forgetBuild(modelName; keepTunable = true)
    arrayModel ? _evalModelArrayPreserveDE(modelName, modelCode) : @eval($modelCode)
  elseif !arrayModel
    CodeGeneration.registerModelFunctions!(_modelModule(Symbol(modelName)))
  end
  return _modelModule(Symbol(modelName))
end

"""
    getMTKProblem(modelName; tspan=(0.0, 1.0), overwriteCache=false) -> Tuple

Build the problem of an already-translated model without solving it. Call
`OM.translate` first. Returns the tuple of the generated model function; its
first two elements are the `ODEProblem` and the model's event callbacks,
which a solve needs too. The problem is the one `simulate` solves: after the
runtime initial algorithm (the initial arms of when-equations: their parameter
assignments, their hard starts), and one that ends at its start where a
`terminate()` was reached at the initialization.

# Example
```julia
OM.translate("Modelica.Mechanics.MultiBody.Examples.Elementary.Pendulum")
prob, callbacks = OMBackend.getMTKProblem("Modelica.Mechanics.MultiBody.Examples.Elementary.Pendulum")
sol = solve(prob, Rodas5P(); callback = callbacks)
```
"""
function getMTKProblem(modelName::String;
                       tspan = (0.0, 1.0),
                       overwriteCache::Bool = false)
  modelName = canonicalName(modelName)
  local arrayModel = modelName in ARRAY_PRESERVE_DE_MODELS
  local mod::Module = _evaluatedModel(modelName; overwriteCache)
  Base.invokelatest() do
    local modelFn = getfield(mod, Symbol(string(modelName, "Model")))
    local built::Tuple = modelFn(tspan)
    (arrayModel || !isdefined(mod, :problemFromBuild)) && return built
    #= the ModelingToolkit route's runtime initial algorithm, as simulate runs it =#
    local prob::CodeGeneration.DiffEqBase.SciMLBase.AbstractODEProblem = first(mod.problemFromBuild(built, tspan))
    (isdefined(mod, :__TERMINATE_AT_START) && mod.__TERMINATE_AT_START[] !== nothing) &&
      (prob = CodeGeneration.DiffEqBase.remake(prob; tspan = (tspan[1], tspan[1])))
    return (prob, Base.tail(built)...)
  end
end

"""
    withTunableParameters(f, names)

Run `f()` (a `translate`, or a `simulate` that compiles) with the parameters
`names` kept as parameters of the generated model instead of being folded into
its equations as constants, so the compiled model can be simulated again with
other values of them. Parameters whose bindings depend on them are kept too.
Names as in Modelica (`body.m`) or flattened (`body_m`). An array parameter
(`nn.W1`, also a record field `r.T` or inside an array of components
`gs[1].g`) is kept element by element, unused elements included; its
elements are set one by one (`nn.W1[2][1]`), and uses of the whole array
(e.g. a function argument, which the frontend expands) follow them. A tunable
parameter read in an initial algorithm (evaluated at compile time) is an
error.

```julia
OMBackend.withTunableParameters(["alpha", "beta"]) do
  OM.translate("LotkaVolterra", "lv.mo")
end
```
"""
function withTunableParameters(f::Function, names)
  local canon = Set{String}(canonicalName(_elementSubscripts(String(n))) for n in names)
  return Base.ScopedValues.with(f, TUNABLE_PARAMETERS => canon)
end

"""
    withFixedParameters(f)

Run `f()` (a `translate`) for a model that is simulated with the parameters it has, not again with other values: a
test of a library's models, each translated and simulated once. The translation then takes a parameter as a constant
where it gains from one: the part of a function that reads only constant arguments of a call is computed once, when
the model's module is evaluated, also where an argument is a parameter. `parameters` of [`simulate`](@ref) for such
a parameter has no effect on what was computed from it. Off by default: without it only literals and constants are
taken so.

```julia
OMBackend.withFixedParameters() do
  OM.translate("PumpingSystem", "Modelica.Fluid.Examples")
end
```
"""
withFixedParameters(f::Function) = Base.ScopedValues.with(f, FIXED_PARAMETERS => true)

"""
    isTunable(modelName, names) -> Bool

Whether `simulate(...; parameters)` of the translated `modelName` can set all `names` without a new translation.
- A model the arrays-kept path translated: every parameter it has, by name or element (`k`, `k[2]`; Modelica's or
  canonical names), except structural ones (array sizes, subscripts, if-equation conditions, values in differentiated equations) and the parameters their
  bindings read. Of a model on the code of its elements (`elementsArrayTargetCode`) the elements only (`k[2]`, not `k`).
- Another: its cached build ([`MTK_MODE`](@ref)) was compiled with all `names` tunable
  ([`withTunableParameters`](@ref); an array as a whole) and has them as parameters. False without a cached build, or
  after the model was compiled again with other tunable parameters.
"""
function isTunable(modelName::String, names)::Bool
  local arrayModel::Union{Nothing, Module} = _arrayModelModule(canonicalName(modelName))
  arrayModel === nothing ||
    return Base.invokelatest(CodeGeneration.ArrayPreserveDE.areTunable, arrayModel, String[string(n) for n in names])
  local built = get(IMTKGen.BUILT, canonicalName(modelName), nothing)
  built === nothing && return false
  local prob = built[1]
  local tunable = get(IMTKGen.TUNABLE_SETS, canonicalName(modelName), Set{String}())
  local isp = s -> Runtime.ModelingToolkit.is_parameter(prob, Symbol(s))
  #= An array is a parameter through its elements (`nn_W1[1][1]`, any rank). =#
  return all(names) do n
    local s = canonicalName(_elementSubscripts(string(n)))
    isTunableParameter(s, tunable) && (isp(s) || any(d -> isp(s * "[1]"^d), 1:8))
  end
end

"""
    eventCallbacks(modelName) -> callbacks or nothing

The event callbacks of a translated model, as the second element of [`getMTKProblem`](@ref)'s result.
- A model the arrays-kept path translated: those of its problem over `(0, 1)` (it has no cached build: the problem,
  with its initialization, is built at each call). They include the run's bookkeeping callbacks (the start state, the
  first step).
- Another: those of its cached build ([`MTK_MODE`](@ref)), without building the problem again. The problem carries
  them as well (`prob.kwargs[:callback]`, after any events of the MTK system), and a solve uses the problem's.
  `nothing` without a cached build.
"""
function eventCallbacks(modelName::String)
  _arrayModelModule(canonicalName(modelName)) === nothing || return getMTKProblem(modelName)[2]
  local built = get(IMTKGen.BUILT, canonicalName(modelName), nothing)
  return built === nothing ? nothing : built[2]
end

"""
    pristineParameters(modelName) -> Union{Nothing, Vector}

The parameter values the simulations of a translated model start from, a copy.
- A model the arrays-kept path translated: the values (`p.values`, `Vector{Float64}`) of its problem over `(0, 1)`,
  after its initialization ([`getMTKProblem`](@ref) builds it at each call). Its problems' parameters are more than
  these values (the run state): a new problem is `getMTKProblem` or `simulate(...; parameters)`, not a `remake` with
  them.
- Another: the parameter vector of its cached build ([`MTK_MODE`](@ref), cached at translate time). A simulation's
  solved problem (`sol.prob.p`) carries the vector as the event callbacks left it (if-condition switches flipped), so
  solving that problem again must start from this one (`remake(sol.prob; p = pristineParameters(name))`). `nothing`
  without a cached build.
"""
function pristineParameters(modelName::String)
  _arrayModelModule(canonicalName(modelName)) === nothing || return copy(getMTKProblem(modelName)[1].p.values)
  local p = get(IMTKGen.PRISTINE_P, canonicalName(modelName), nothing)
  return p === nothing ? nothing : deepcopy(p)
end

"""
    buildId(modelName) -> UInt64

The identity of the current build of the translated model `modelName` (either name form, [`canonicalName`](@ref)):
the hash of the code [`translate`](@ref) generated for it. A translation that generates the same code keeps it; one
that replaces the model by other code under the same name (other equations, other settings) changes it. A caller
that keeps a build by name (a parametric model simulated by name) compares it with the identity of the build it made
and translates again when they differ. An `ArgumentError` for a model not translated ([`availableModels`](@ref)).
"""
function buildId(modelName::String)::UInt64
  local name::String = canonicalName(modelName)
  local builds::Dict{String, Tuple{Expr, Bool, UInt64}} =
    name in ARRAY_PRESERVE_DE_MODELS ? COMPILED_MODELS_ARRAY_PRESERVE_DE : COMPILED_MODELS_MTK
  haskey(builds, name) || throw(ArgumentError("$modelName is not translated (OMBackend.translate first)"))
  return builds[name][3]
end

"""
    _arrayModelModule(modelName) -> Union{Nothing, Module}

The module of the model `modelName` (canonical) the arrays-kept path translated, evaluated where it is not yet or
its code changed (as `getMTKProblem`); `nothing` for another model.
"""
function _arrayModelModule(modelName::String)::Union{Nothing, Module}
  modelName in ARRAY_PRESERVE_DE_MODELS || return nothing
  (!_modelDefined(Symbol(modelName)) || modelWasCompiledAgainArrayPreserveDE(modelName)) &&
    _evalModelArrayPreserveDE(modelName, getCompiledModelArrayPreserveDE(modelName))
  return _modelModule(Symbol(modelName))
end

"""
    _modelDefined(name::Symbol) -> Bool
    _modelModule(name::Symbol) -> Module

Whether the module of a compiled model (`OMBackend.<name>`) is defined, and that module, read in the
latest world. `translate` evaluates the module; a caller that translates and simulates in one function
runs in the world it started in, where the binding does not exist yet: Julia 1.12 warns ("access to
binding ... in a world prior to its definition world") and later versions error.
"""
_modelDefined(name::Symbol)::Bool = Base.invokelatest(isdefined, OMBackend, name)
_modelModule(name::Symbol)::Module = Base.invokelatest(getglobal, OMBackend, name)

"""
    resimulate(modelName; solver, mode, tspan, parameters = Dict(), kwargs...)

Simulate an already compiled model again, without recompiling. `parameters`
(name => value) sets the parameters [`isTunable`](@ref) names, as for [`simulate`](@ref); other keyword
arguments go to the solver.
"""
function resimulate(modelName::String;
                    solver = defaultSolver(),
                    mode::BackendMode = DEFAULT_BACKEND_MODE[],
                    tspan = (0.0, 1.0),
                    parameters::AbstractDict = Dict(),
                    kwargs...)
  return simulate(modelName; mode = mode, tspan = tspan, solver = solver,
                       (isempty(parameters) ? (;) : (; parameters = parameters))..., kwargs...)
end

"""
    plot(sol)

Plots a solution of OMBackend with Plots.jl: an `OMSolution` (all variables with their names), an `OMSolutions`
(its sub solutions on the same graph, keywords `legend`, `limX`, `limY`), a vector of solutions, or any solution
Plots can plot. The methods are added by the extension OMBackendPlotsExt, which Julia loads when Plots is loaded:
`using Plots` (on Windows before OMBackend is loaded, see the head of `src/OMBackend.jl`). `OM` loads Plots itself.
"""
function plot end

plot(args...; kwargs...) = throw(ArgumentError(
  "OMBackend.plot needs Plots.jl: run `using Plots` (on Windows before loading OMBackend), or use OM, which loads it"))

"""
    variableValues(sol::ODESolution, varName::String) -> Union{Nothing, Vector{Float64}}

The values of the variable `varName` (its Modelica name, or `"time"`) at the steps of `sol`, a solution of
[`simulate`](@ref). `nothing`, with a warning, where the model has no such variable.

```julia
OM.translate("HelloWorld", "./Models/HelloWorld.mo");
sol = OM.simulate("HelloWorld");

OMBackend.variableValues(sol, "x")
11-element Vector{Float64}:
 1.0
 0.7689684977240044
 0.555181390244627
 0.371869514552751
 0.23297802339017032
 0.13657983532457932
 0.07542877379860594
 0.039431995308782476
 0.019632381398183626
 0.009355999959425394
 0.006738051637508934
```
"""
function variableValues(sol::ODESolution, varName::String)
  if sol.prob.p isa CodeGeneration.ArrayPreserveDE.ArrayModelParameters
    local vals = CodeGeneration.ArrayPreserveDE.variableValues(sol, varName)
    vals === nothing && @warn "Did not locate a variable named '$(varName)' in the model"
    return vals
  end

  varAsJLSym = if varName != "time"
    canonicalSymbol(varName)
  else
    :t
  end
  try
    sol[varAsJLSym]
  catch e
    @warn "Did not locate a variable named '$(varName)' in the model" exception=(e, catch_backtrace())
    nothing
  end
end

"""
```
variableValues(sols::Vector, variables...)
```

Similar to variableValues, but for solutions that have went through one or more structural changes.
Here the same variable might have slightly different names depending on the context.

For instance it might be called M.A first and then M.B when the structure of the model is changed.
In the example above a pendulum goes through once such change.
Here you can specify the variables in order, they will be collected and merged into the final vector.

Example use:
```
julia> OMBackend.variableValues(sols, "bouncingBall_x", "pendulum_x")
vcat(OMBackend.variableValues(sols, "pendulum_y", "bouncingBall_y")...)
69-element Vector{Float64}:
  10.0
   ⋮
   8.71359663258124
   ⋮
 -11.346053750176466
     ⋮
  3.3856338791378615
```
"""
function variableValues(sols::Vector, variables...)
  local vals = Any[]
  for sol in sols
    for v in variables
      local vAsJLSym = if v != "time"
        canonicalSymbol(v)
      else
        :t
      end
      try
        push!(vals, sol[vAsJLSym])
      catch err
        #= A variable the solution does not keep is left out. =#
        _fallback(err, :variableValues; impact = :result)
      end
    end
  end
  return vcat(vals...)
end

"""
Wrapper function to MTK `observed`.
For models with states, the system is stored in `sol.prob.f.sys`.
For purely algebraic (0-unknown) models, MTK does not populate `sol.prob.f.sys`,
so we fall back to `LATEST_REDUCED_SYSTEM` stored as a module global in the
generated simulate function.
"""
function MTK_getObserved(sol, modelName=nothing)
  if sol.prob.f.sys !== nothing
    return ModelingToolkit.observed(sol.prob.f.sys)
  end
  if modelName !== nothing
    local modSym = canonicalSymbol(modelName)
    if _modelDefined(modSym)
      local mod = _modelModule(modSym)
      if isdefined(mod, :LATEST_REDUCED_SYSTEM)
        return ModelingToolkit.observed(mod.LATEST_REDUCED_SYSTEM)
      end
    end
  end
  return Symbolics.Equation[]
end

"""
Evaluate all observed equations at every time point in `sol.t`, resolving
inter-equation dependencies by processing equations in order and substituting
previously computed LHS values into later RHS expressions.
Returns a `Dict{String, Vector{Float64}}` mapping variable name to values, or `nothing`.
Used as fallback for purely algebraic (0-unknown) models where `sol[sym]` is unavailable.
"""
function MTK_evaluateAllObserved(sol, obs_eqs, modelName::String)
  local modSym = canonicalSymbol(modelName)
  if !_modelDefined(modSym)
    return nothing
  end
  local mod = _modelModule(modSym)
  if !isdefined(mod, :LATEST_REDUCED_SYSTEM)
    return nothing
  end
  local sys_t = ModelingToolkit.get_iv(mod.LATEST_REDUCED_SYSTEM)
  local result = Dict{String, Vector{Float64}}()
  local warnedUnresolved = OrderedSet{String}()
  local lhsNames::Vector{String} = String[string(eq.lhs) for eq in obs_eqs]
  for (i, ti) in enumerate(sol.t)
    local subst = Dict{Any,Any}(sys_t => ti)
    for (eq, lhsStr) in zip(obs_eqs, lhsNames)
      local substituted = Symbolics.substitute(eq.rhs, subst)
      local raw = Symbolics.value(substituted)
      if !(raw isa Number)
        if !(lhsStr in warnedUnresolved)
          push!(warnedUnresolved, lhsStr)
          @warn "MTK_evaluateAllObserved: observed equation for `$lhsStr` did not reduce to a numeric value after substitution; remaining expression: `$substituted`. This usually indicates the observed-equation list is not in topological order. Skipping this entry."
        end
        continue
      end
      local val = Float64(raw)
      subst[eq.lhs] = val
      local values::Union{Nothing, Vector{Float64}} = get(result, lhsStr, nothing)
      if values === nothing
        values = Vector{Float64}(undef, length(sol.t))
        result[lhsStr] = values
      end
      values[i] = val
    end
  end
  return result
end

"""
An observedFilter's patterns as strings.
"""
_observedFilterStrings(f::Vector{Regex})::Vector{String} = String[p.pattern for p in f]
_observedFilterStrings(f::Vector{String})::Vector{String} = f
