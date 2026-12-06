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

#= IMTKGen.jl: MTK mode (backendAPI.jl), the one backend mode of a scalar model. generateMTKCode's module is
   evaluated, its system built and structurally simplified at translate time, and the build cached; simulate remakes
   the cached problem for its tspan and solves it through the module's `simulate` (`cached_build`). =#
module IMTKGen

import ..CodeGeneration
import ..SimCode
const SC = SimCode

#= The build's start time: the initialization is solved at it, and simulateIMTK remakes the
   cached problem for a tspan from that start. A simulation from another start builds there
   once and caches that build (buildAt!). OM.simulate builds at its startTime at translate
   (withBuildStart); a model translated at 0 and simulated from another start (OMBackend.simulate,
   OMCompiler.simulate) builds twice, then reuses. The code generation evaluates what reads time
   before the simulation at it too (the same Ref, SimCode.BUILD_START_TIME). =#
const IMTK_BUILD_START = SC.BUILD_START_TIME
_buildTspan() = (IMTK_BUILD_START[], IMTK_BUILD_START[] + 1.0)

"""
    withBuildStart(f, t0)

Run `f()` with the iMTK builds at start time `t0`, restoring the previous start afterwards.
"""
function withBuildStart(f::Function, t0::Real)
  local previous = IMTK_BUILD_START[]
  IMTK_BUILD_START[] = Float64(t0)
  try
    return f()
  finally
    IMTK_BUILD_START[] = previous
  end
end

#= Optional: dump the post-simplify System to backend/imtk/ when enabled. =#
const DUMP_ENABLED = Ref(false)

#= Per-model in-backend artifacts. `BUILT[cname]` is the raw 9-tuple returned
   by the generated `<name>Model(tspan)`: (problem, callbacks, ivs, _ivs_all,
   reducedSystem, tspan, pars, vars, irreducibleSyms). =#
const BUILT           = Dict{String, Tuple}()
#= The models whose build is their module's own simulate (structural transitions, sub-models: `generateIMTKCode`
   skips the build at translate), so no `BUILT` entry: translated all the same. =#
const BUILT_AT_SIMULATE = Set{String}()
#= Hash of (modelCode, build-affecting flags) for each cached build. A repeat
   translate (e.g. overwriteCache) whose regenerated code and flags are
   unchanged reuses the live module + cached build instead of re-eval'ing, which
   would otherwise force redundant recompilation of the generated
   `simulateFromBuild` / `simulate` methods on the next solve. =#
const BUILT_HASH      = Dict{String, UInt64}()
const REDUCED_SYSTEMS = Dict{String, Any}()
const DUMP_PATHS      = Dict{String, String}()
#= The error of a build that failed at translate: the simulate's error, without a second build. =#
const BUILD_ERRORS    = Dict{String, Any}()
#= Pristine parameter snapshot per build: event affects mutate the problem's
   shared parameter vector in place, so cached re-solves must restore it. =#
const PRISTINE_P      = Dict{String, Any}()
#= Debug hook: when OMJL_STASH_MODELCODE is set, stash the generated model Expr
   and skip Core.eval. Lets a caller inspect a model that OOMs at eval/simplify. =#
const LAST_MODELCODE  = Ref{Any}(nothing)
#= The tunable parameters (canonical names, `TUNABLE_PARAMETERS` at translate
   time) each cached build was compiled with: only these can be set per run.
   Being a parameter of the problem is not enough: a parameter referenced by a
   start attribute stays one, but its value is compiled into the equations. =#
const TUNABLE_SETS    = Dict{String, Set{String}}()

"""
Forget a model's cached build (a failed or skipped build, its module evaluated again): an older build must not answer
for the current one. `keepTunable`: the tunable parameters its code was translated with stay, for its next build.
"""
function forgetBuild(cname::String; keepTunable::Bool = false)
  _forgetReinit(cname)
  for cache in (BUILT, BUILT_AT_SIMULATE, BUILT_HASH, REDUCED_SYSTEMS, PRISTINE_P, BUILD_ERRORS)
    delete!(cache, cname)
  end
  keepTunable || delete!(TUNABLE_SETS, cname)
  #= and its external objects (tables): kept, every translate of the model left its tables
     allocated for the rest of the session =#
  _OMBackend().CodeGeneration.freeExternalObjects!(cname)
  return nothing
end

"""
The re-initialization registered for a cached build's problem
(CodeGeneration.DAE_REINIT, keyed by its reduced system): its closure holds
the build's data, kept for the whole session when only the build was
forgotten.
"""
function _forgetReinit(cname::String)
  local built = get(BUILT, cname, nothing)
  (built isa Tuple && !isempty(built)) || return nothing
  delete!(_OMBackend().CodeGeneration.DAE_REINIT, built[1].f.sys)
  return nothing
end

@inline _OMBackend() = parentmodule(CodeGeneration)

"""
    generateIMTKCode(simCode) -> (modelName, modelCode::Expr)

Build the module via `generateMTKCode`, then construct the System and run
`structural_simplify` in the backend, caching the build for reuse at simulate.
"""
function generateIMTKCode(simCode::SC.SIM_CODE)
  local (modelName, modelCode) = CodeGeneration.generateMTKCode(simCode)
  local cname = _OMBackend().canonicalName(modelName)
  delete!(BUILD_ERRORS, cname)
  #= Only the standard PROGRAM_GENERATION path emits `simulateFromBuild` and
     returns the 9-tuple shape iMTK's cache assumes. Structural transitions
     and sub-models use MODEL_GENERATION's simpler simulate; skip _buildAndCache so iMTK falls through cleanly to the module
     `simulate` instead of warning loudly for every such model. Mirrors the
     condition in ODE_MODE_MTK (mtkCodeGeneration.jl:415). =#
  if _OMBackend().evaluationRejected(_OMBackend())
    #= OMJL's precompile workload: Core.eval'ing the model module into this
       closed backend module is rejected; skip the build+eval (codegen warmed). =#
  elseif !SC.hasStructuralTransitions(simCode) &&
         !SC.hasSubModels(simCode)
    TUNABLE_SETS[cname] = copy(_OMBackend().TUNABLE_PARAMETERS[])
    try
      _buildAndCache(modelName, modelCode)
    catch
      #= the code of a build that failed, too (OMBACKEND_CODE_DUMP_DIR): its error names a line of it =#
      #= a dump that fails (disk, permissions) does not replace the build's error =#
      try _OMBackend().dumpGeneratedCode(modelName, modelCode) catch end
      rethrow()
    end
  else
    forgetBuild(cname)
    push!(BUILT_AT_SIMULATE, cname)
    @info "[IMTK GEN] structural / sub-model path; built at simulate by the module's simulate" model = modelName
  end
  return (modelName, modelCode)
end

"""
Eval the module, invoke `<name>Model(_buildTspan())` (runs structural_simplify),
and cache the resulting 9-tuple. The post-simplify System (element 5) is also
stashed for the optional dump and external inspection via `reducedSystem`.
"""
function _buildAndCache(modelName::String, modelCode::Expr; overwriteCache::Bool = false)
  local OMB = _OMBackend()
  local cname = OMB.canonicalName(modelName)
  #= Reuse path: identical regenerated code + build flags, a live module and a
     cached build mean the compiled methods and the problem are still valid.
     Re-eval'ing identical code would only invalidate `simulateFromBuild` and
     friends, forcing a full recompile on the next solve. Flags read at build
     time (not codegen) and the start time are folded into the hash so a flag
     flip or another start still rebuilds.
     `overwriteCache` bypasses this reuse check to force a fresh rebuild. =#
  local buildHash::UInt64 = _buildHash(OMB, modelCode)
  #= this build's error, if any, replaces an earlier one =#
  delete!(BUILD_ERRORS, cname)
  if !overwriteCache && get(BUILT_HASH, cname, UInt64(0)) == buildHash &&
     haskey(BUILT, cname) && OMB._modelDefined(Symbol(cname))
    @info "[IMTK GEN] regenerated code unchanged; reusing compiled module + cached build" model = modelName
    #= this translate registered the functions in CodeGeneration =#
    OMB.CodeGeneration.registerModelFunctions!(OMB._modelModule(Symbol(cname)))
    return nothing
  end
  try
    if OMB.envSwitch("OMJL_STASH_MODELCODE")
      LAST_MODELCODE[] = modelCode
      forgetBuild(cname)
      @info "[IMTK GEN] modelCode stashed; skipping Core.eval (OMJL_STASH_MODELCODE)" model = modelName
      return
    end
    if OMB.envSwitch("OMJL_DUMP_IMTK_SRC")
      try
        write("/tmp/imtk_$(cname).jl", string(modelCode))
      catch _e
        OMB._fallback(_e, :imtkSourceDump)
      end
    end
    #= The previous build's re-initialization goes with it (a failed build
       forgets it as well, below), and the replaced module's external objects. =#
    _forgetReinit(cname)
    OMB.CodeGeneration.freeExternalObjects!(cname)
    Core.eval(OMB, modelCode)
    #= A structural model (overwriteCache) has no build to cache: its module's simulate builds
       the active mode's problem (no simulateFromBuild). Building it here as well cost a full
       build, and its problem failed to go into BUILT. =#
    if !Base.invokelatest(() -> isdefined(getglobal(OMB, Symbol(modelName)), :simulateFromBuild))
      haskey(OMB.COMPILED_MODELS_MTK, cname) && OMB.modelEvaluated!(cname)
      return nothing
    end
    _cacheBuild!(OMB, modelName, cname, buildHash)
  catch e
    #= an error of ours (or an interrupt) is thrown here; the model's is the simulate's error (simulateIMTK) =#
    OMB._fallback(e, :imtkBuild, impact = :result)
    #= No stale build: a previous build of this model (other tunable
       parameters, an older version of it) must not answer for this one. =#
    forgetBuild(cname)
    BUILD_ERRORS[cname] = e
    @warn "[IMTK GEN] in-backend build / structural_simplify failed" model = modelName exception = e
  end
  return nothing
end

"The hash of a build (`_buildAndCache`'s reuse check): the model code, the build's start time and the flags read at build time."
function _buildHash(OMB::Module, modelCode::Expr)::UInt64
  return hash((modelCode, IMTK_BUILD_START[], OMB.DIRECT_RHS_GENERATION[], OMB.DIRECT_JAC_GENERATION[],
               OMB.DIRECT_JAC_TREE_NODE_LIMIT[], OMB.DIRECT_JAC_FUNCTION_NODE_LIMIT[], OMB.DIRECT_RHS_TYPE_ERASE[]))
end

"The stack of a build's task (`_onLargeStack`): 256 MiB, reserved, not committed."
const BUILD_STACK_BYTES = 256 * 1024 * 1024

"""
    _onLargeStack(f)

`f()` on a task with a stack of `BUILD_STACK_BYTES`; its exception rethrown as raised, with the backtrace where it was
raised for `_fallback` (`rethrowFromTask`). Compiling a large model's build function overflowed the default stack in
the compiler: a StackOverflowError without Julia frames (Buildings' Borefields.Examples.Borefields and DHC Series*Flow:
a 14 MB model function, 4503 parameter statements; built on a 1 GiB stack in 52 s). The task shares the caller's
task-local storage (the call memo of a build, kept across its retry with numeric partials); an interrupt of the waiting
caller is passed to the task, so the build does not go on alone.
"""
function _onLargeStack(f::Function)
  task_local_storage()
  local t = Task(f, BUILD_STACK_BYTES)
  t.storage = current_task().storage
  schedule(t)
  try
    wait(t; throw = false)
  catch e
    istaskdone(t) || try schedule(t, e; error = true) catch end
    rethrow()
  end
  istaskfailed(t) && _OMBackend().rethrowFromTask(t)
  return fetch(t)
end

"""
    _cacheBuild!(OMB, modelName, cname, buildHash)

Invoke the evaluated module's `<name>Model(_buildTspan())` (runs structural_simplify) and cache the 9-tuple: `BUILT`,
`BUILT_HASH`, the post-simplify System in `REDUCED_SYSTEMS` and the pristine parameters. Throws when the build fails.
"""
function _cacheBuild!(OMB::Module, modelName::String, cname::String, buildHash::UInt64)::Nothing
  local build = () -> _onLargeStack() do
    Base.invokelatest() do
      local mod = getfield(OMB, Symbol(modelName))
      local modelFn = getfield(mod, Symbol(string(modelName, "Model")))
      modelFn(_buildTspan())
    end
  end
  #= A derivative of a call without a derivative annotation that the index reduction
     needs: once more with the numeric partials (CodeGeneration.NUMERIC_PARTIALS). By the
     error's type: its text is Markdown wrapped at 80 columns, and "Define a derivative"
     broke across lines after a long call (Buildings' DerivativeCheck examples). =#
  local res = try
    build()
  catch e
    e isa OMB.CodeGeneration.Symbolics.DerivativeNotDefinedError || rethrow()
    OMB.CodeGeneration.withNumericPartials(build)
  end
  BUILT[cname] = res
  BUILT_HASH[cname] = buildHash
  if res isa Tuple && length(res) >= 5
    REDUCED_SYSTEMS[cname] = res[5]
  end
  try
    PRISTINE_P[cname] = deepcopy(res[1].p)
  catch _e
    OMB._fallback(_e, :imtkPristineParameters, impact = :result)
    delete!(PRISTINE_P, cname)
  end
  @info "[IMTK GEN] structural_simplify ran in backend; build cached" model = modelName
  DUMP_ENABLED[] && _dumpReduced(OMB, modelName, cname)
  return nothing
end

"""
    buildAt!(cname, t0) -> Bool

Build the evaluated model `cname` again at the start time `t0` and cache that build in place of its cached build at
another start: a simulation from `t0`, which then reuses it (its module is not evaluated again). `false` when the
cached build is at `t0` or there is none. A failed build forgets the cached one and throws.
"""
function buildAt!(cname::String, t0::Float64)::Bool
  (haskey(BUILT, cname) && Float64(BUILT[cname][6][1]) != t0) || return false
  local OMB::Module = _OMBackend()
  withBuildStart(t0) do
    _forgetReinit(cname)
    try
      _cacheBuild!(OMB, cname, cname, _buildHash(OMB, OMB.getCompiledModel(cname)))
    catch
      forgetBuild(cname; keepTunable = true)
      rethrow()
    end
  end
  return true
end

function _dumpReduced(OMB, modelName::String, cname::String)
  haskey(REDUCED_SYSTEMS, cname) || return nothing
  try
    local path = OMB.logPath("backend/imtk", string(modelName, "_reducedSystem.txt"))
    write(path, sprint(show, MIME("text/plain"), REDUCED_SYSTEMS[cname]))
    DUMP_PATHS[cname] = path
    @info "[IMTK GEN] dumped post-simplify system" model = modelName path = path
  catch e
    OMB._fallback(e, :imtkReducedDump)
    @warn "[IMTK GEN] reduced-system dump failed" model = modelName exception = e
  end
  return nothing
end

"Return the in-backend post-simplify `System` for an iMTK-translated model."
function reducedSystem(modelName::String)
  local OMB = _OMBackend()
  local cname = OMB.canonicalName(modelName)
  haskey(REDUCED_SYSTEMS, cname) && return REDUCED_SYSTEMS[cname]
  error("No reduced system for $(modelName); translate it first.")
end

"""
    simulateIMTK(modelName, tspan, solver; kwargs...)

Reuse the build cached at translate time: remake the cached problem for `tspan` and solve it through the model
module's `simulate` (`cached_build`). A model whose module has no `simulateFromBuild` (structural transitions,
sub-models) is built by the module's `simulate`. A module evaluated again since its build (a new translate's code,
`getMTKProblem`) is built here once and cached. A build that failed at translate throws its error (`BUILD_ERRORS`);
a failed solve throws, after one retry with KLU for a changed sparsity pattern.

`parameters` (name => value pairs) sets tunable parameters
(`withTunableParameters`) for this run, on top of the pristine values.
"""
function simulateIMTK(modelName::String, tspan, solver; parameters = nothing, kwargs...)
  local OMB = _OMBackend()
  local cname = OMB.canonicalName(modelName)
  haskey(BUILD_ERRORS, cname) && throw(BUILD_ERRORS[cname])
  #= Structural/sub-model builds skip _buildAndCache and are not eval'd at translate; eval on the first simulate
     after the translate: the previous translate's module answered with its code, and its tables were freed. =#
  if !OMB._modelDefined(Symbol(cname)) || OMB.modelWasCompiledAgain(cname)
    #= the tunable parameters the code was translated with stay (the build at simulate below) =#
    forgetBuild(cname; keepTunable = true)
    Core.eval(OMB, OMB.getCompiledModel(cname))
    OMB.modelEvaluated!(cname)
  else
    OMB.CodeGeneration.registerModelFunctions!(OMB._modelModule(Symbol(cname)))
  end
  local buildsAtSimulate::Bool =
    !Base.invokelatest(() -> isdefined(getglobal(OMB, Symbol(cname)), :simulateFromBuild))
  if buildsAtSimulate
    parameters === nothing ||
      error("simulating $(modelName) with `parameters`: its module builds at each simulate (structural transitions, sub-models)")
    #= on a large stack: the module's simulate builds the model (`_onLargeStack`) =#
    return _onLargeStack() do
      Base.invokelatest() do
        getfield(OMB, Symbol(cname)).simulate(tspan, solver; kwargs...)
      end
    end
  end
  #= a module evaluated since its build: built here, at the run's start, once =#
  haskey(BUILT, cname) || withBuildStart(tspan[1]) do
    try
      _cacheBuild!(OMB, cname, cname, _buildHash(OMB, OMB.getCompiledModel(cname)))
    catch
      forgetBuild(cname; keepTunable = true)
      rethrow()
    end
  end
  #= The cached build is initialized at the build's start time: another start time
     builds again (a remake only moves tspan, and the simulation started from the initial
     state at 0: Buildings' DerivativeCheck examples from -1), once: the build at that start
     is cached (buildAt!), so the next run from it reuses it and `parameters` apply. =#
  buildAt!(cname, Float64(tspan[1]))
  try
    local cached = BUILT[cname]
    local prob   = OMB.Runtime.ModelingToolkit.SciMLBase.remake(cached[1]; tspan = tspan)
    #= Restore the build-time parameter values: a previous run's affects may
       have mutated the shared vector (ifCond toggles persist otherwise). =#
    if haskey(PRISTINE_P, cname)
      prob = OMB.Runtime.ModelingToolkit.SciMLBase.remake(prob; p = deepcopy(PRISTINE_P[cname]))
    end
    if parameters !== nothing
      prob = _setParameterValues(prob, parameters, modelName)
      #= A DAE's consistent initial state depends on the parameters: solve it
         again for these values (the build solved it for the compiled ones). =#
      local reinit = get(OMB.CodeGeneration.DAE_REINIT, prob.f.sys, nothing)
      #= In the latest world: the re-initialization calls functions of the
         model's eval (the RHS, the relation literals), which can be newer
         than a caller that translated in the same call. =#
      reinit === nothing || (prob = OMB.Runtime.ModelingToolkit.SciMLBase.remake(prob; u0 = Base.invokelatest(reinit, prob.p)))
    end
    #= Route through `mod.simulate(...; cached_build = rebuilt)` using the same
       closure form as the MTK path, so the body executes inside the model module
       and `global LATEST_REDUCED_SYSTEM = …` / `global LATEST_PROBLEM = …` are
       visible to subsequent introspection on the module.
       The callbacks erased HERE (`_eraseCallbackSet`), inside invokelatest (a settled
       world, the build call having returned), then remake: the FunctionWrappers built
       around the RGF-backed MTK callbacks now resolve to the live methods (build-time
       collapse captured a stale world -> wrong events). A model without callbacks too:
       the prob has the model-independent type whose `solve` compiles once per process.
       The prob an argument: captured, the reassigned prob is boxed. =#
    return Base.invokelatest(prob) do p
      local SB = OMB.Runtime.ModelingToolkit.SciMLBase
      if OMB.DIRECT_RHS_TYPE_ERASE[]
        p = SB.remake(p; callback = OMB.CodeGeneration._eraseCallbackSet(get(p.kwargs, :callback, nothing)))
      end
      local rebuilt = (p, cached[2], cached[3], cached[4], cached[5],
                       tspan, cached[7], cached[8], cached[9])
      getfield(OMB, Symbol(cname)).simulate(tspan, solver; cached_build = rebuilt, kwargs...)
    end
  catch e
    #= The default sparse LU refuses a Jacobian whose pattern changed ("snlu! requires the same sparsity
       pattern", after an event): once more with KLU, which checks the pattern (Buildings' Borefields). =#
    local klu = _isSparsityPatternError(e) ? _withKLU(solver) : nothing
    if klu !== nothing
      @info "[IMTK] the sparse LU refused a changed pattern; solving again with KLU" model = modelName
      return simulateIMTK(modelName, tspan, klu; parameters, kwargs...)
    end
    rethrow()
  end
end

"Whether `e` is the sparse LU's refusal of a matrix of another sparsity pattern than the one it analyzed."
_isSparsityPatternError(@nospecialize(e))::Bool =
  e isa ArgumentError && occursin("same sparsity pattern", e.msg)

"`solver` with KLU (its pattern checked at each factorization) as its linear solver; `nothing` for a solver without a
`linsolve` or with one chosen."
function _withKLU(@nospecialize(solver))
  (hasfield(typeof(solver), :linsolve) && solver.linsolve === nothing) || return nothing
  local klu = CodeGeneration.LinearSolve.KLUFactorization(; check_pattern = true)
  #= a solver Setfield cannot rebuild: no retry =#
  return _OMBackend()._tryOr(nothing, :imtkKLUSolver) do
    CodeGeneration.Setfield.set(solver, CodeGeneration.Setfield.PropertyLens{:linsolve}(), klu)
  end
end

"""
A copy of `prob` with the tunable parameters `parameters` (name => value;
Modelica or flattened names, array elements as `A[2][1]` or `A[2,1]`) set.
"""
function _setParameterValues(prob, parameters, modelName)
  local OMB = _OMBackend()
  local MTK = OMB.Runtime.ModelingToolkit
  local out = MTK.SciMLBase.remake(prob; p = copy(prob.p))
  local tunable = get(TUNABLE_SETS, OMB.canonicalName(modelName), Set{String}())
  for (name, value) in parameters
    local cn = OMB.canonicalName(OMB._elementSubscripts(string(name)))
    local sym = Symbol(cn)
    (OMB.isTunableParameter(cn, tunable) && MTK.is_parameter(out, sym)) ||
      throw(ArgumentError("$(name) is not a parameter of the compiled $(modelName); compile it inside " *
                          "OMBackend.withTunableParameters to change it without recompiling"))
    MTK.setp(out, sym)(out, value)
  end
  return out
end

end #= module IMTKGen =#
