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
*/ =#

#= Author John Tinnerholm & Andreas Heureman =#

#=
  OMBackend unit tests.

  These tests exercise the backend pipeline on the example models of
  examples/Examples.mo, flattened by OMFrontend (ExampleModels), and on
  hand-built OMJLIR and SimCode values.

  For full integration tests (frontend + backend + simulation), see
  the top-level OMJL test suite at /test/runtests.jl.
=#

#= OMBACKEND_TEST_GROUP:
   - "all" (the default): everything.
   - "platform": everything but the array path's models (arrayPathTests.jl, arrayPathRoutesTests.jl: two thirds of
     the suite's time), generated Julia code that runs the same on every platform. CI: macOS and Windows.
   - "first": the first part of "platform" (sections 0 to 20c).
   - "scalarized": the array path's models on the scalarizing route (arrayPathRoutesTests.jl).
   - "kept": the second part of "platform" (sections 20d to 21) and the array path's models on the arrays-kept route
     (arrayPathTests.jl, arrayPathRoutesTests.jl).
   "first", "scalarized" and "kept" together are "all": CI's three Linux shards. "first" and "scalarized" were one
   shard, whose process was terminated on the Linux runner after 25 min (OpenModelica/OMBackend.jl run 50309548008:
   sections 0 to 20c took 14 min, the array path's models were at their 74th after 10 more; the nightly runs of
   2026-12-13, -17 and -18 ended the same way). "kept" took 25 min of tests in that run. =#
const TEST_GROUP = get(ENV, "OMBACKEND_TEST_GROUP", "all")
TEST_GROUP in ("all", "platform", "first", "scalarized", "kept") || error("Unknown OMBACKEND_TEST_GROUP: $(TEST_GROUP)")

"The first part of the platform tests runs: sections 0 to 20c."
const PLATFORM_FIRST = TEST_GROUP in ("all", "platform", "first")
"The second part of the platform tests runs: sections 20d to 21."
const PLATFORM_SECOND = TEST_GROUP in ("all", "platform", "kept")

"The array path's models run (section 19)."
const ARRAY_MODELS = TEST_GROUP in ("all", "scalarized", "kept")

"The routes arrayPathRoutesTests.jl builds its models on: `true` the scalarizing route, `false` the arrays-kept one."
const ROUTES = TEST_GROUP == "scalarized" ? [true] : TEST_GROUP == "kept" ? [false] : [true, false]

# On Windows, a failed DLL load or a segfault in external Modelica C functions
# opens a modal Windows Error Reporting dialog. On a headless CI runner nothing
# clicks it away, so the test process hangs until the job timeout (a silent
# ~90 min stall). Disable those hard-error popups so such a failure crashes/errors
# visibly in the log instead of blocking. (SEM_FAILCRITICALERRORS |
# SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX = 0x8003.)
@static if Sys.iswindows()
    ccall((:SetErrorMode, "kernel32.dll"), UInt32, (UInt32,), 0x8003)
end

# Load Plots (and through it Glib's gettext runtime) FIRST in the test process,
# before OMBackend — which pulls in OMRuntimeExternalC and its bundled
# libintl-8.dll. On Windows, whichever libintl-8.dll loads first wins the name;
# if OMRuntimeExternalC's loads first, Glib's libgio-2.0-0.dll later fails with
# "the specified procedure could not be found". OMBackend does not import Plots
# itself (a weak dependency), so the order is the caller's: here.
import Plots
#= The formatter of the generated code: loads OMBackend's JuliaFormatter extension. =#
import JuliaFormatter

import OMFrontend
using OMBackend
using Test
using Dates
using DifferentialEquations: ReturnCode

include("../examples/ExampleModels.jl")
import .ExampleModels

@testset "OMBackend" begin

  #= ── Sections 0 to 18: the first part of the platform tests (PLATFORM_FIRST) ── =#
  if PLATFORM_FIRST
    function resetLogRunDirStack!()
      while OMBackend.hasActiveLogRunDir()
        OMBackend.popLogRunDir()
      end
    end

    #= ── 0. Logging helpers ──────────────────────────────────────── =#

    @testset "Log Scoping" begin
      local originalLogDir = get(ENV, "OMJL_LOG_DIR", nothing)
      resetLogRunDirStack!()
      try
        delete!(ENV, "OMJL_LOG_DIR")

        @test OMBackend.sanitizeLogRunName(" Modelica.Mechanics/Pendulum? ") == "Modelica_Mechanics_Pendulum"
        @test OMBackend.createLogRunId("Pendulum";
                                       timestamp = DateTime(2026, 4, 21, 14, 33, 8)) == "Pendulum_2026-04-21_14-33-08"

        local sessionRoot = joinpath(tempdir(), "OMJL", OMBackend.OMJL_SESSION_ID)
        @test OMBackend.logDir() == sessionRoot

        local firstRun = OMBackend.pushLogRunDir("Parent.Run")
        @test firstRun == "Parent_Run"
        @test OMBackend.logDir() == joinpath(sessionRoot, "Parent_Run")

        local nestedRun = OMBackend.pushLogRunDir("child/run")
        @test nestedRun == joinpath("Parent_Run", "child_run")
        @test OMBackend.logDir() == joinpath(sessionRoot, "Parent_Run", "child_run")

        @test OMBackend.popLogRunDir() == joinpath("Parent_Run", "child_run")
        @test OMBackend.logDir() == joinpath(sessionRoot, "Parent_Run")
        @test OMBackend.popLogRunDir() == "Parent_Run"
        @test OMBackend.logDir() == sessionRoot

        mktempdir() do tmp
          ENV["OMJL_LOG_DIR"] = tmp
          local runId = OMBackend.createLogRunId("Scoped.Model";
                                                 timestamp = DateTime(2026, 4, 21, 16, 2, 3))
          local path = OMBackend.withLogRunDir(runId) do
            OMBackend.logPath("backend/bdae", "x.log")
          end
          @test path == joinpath(tmp, runId, "backend/bdae", "x.log")
          @test isdir(dirname(path))

          OMBackend.pushLogRunDir(runId)
          local nestedPath = OMBackend.withLogRunDir("recompile pass") do
            OMBackend.logPath("backend/runtime", "y.log")
          end
          @test nestedPath == joinpath(tmp, runId, "recompile_pass", "backend/runtime", "y.log")
          @test OMBackend.popLogRunDir() == runId
        end

        mktempdir() do tmp
          local repoRoot = abspath(joinpath(@__DIR__, ".."))
          local script = """
          ENV["ENABLE_BACKEND_LOGGING"] = "true"
          ENV["OMJL_LOG_DIR"] = $(repr(tmp))
          cd($(repr(repoRoot)))
          include("src/OMBackend.jl")
          println("same_module=", OMBackend === OMBackend.CodeGeneration.OMBackend)
          model() = OMBackend.Passes.runPasses!(OMBackend._irDecay("Examples.HelloWorld"))
          OMBackend.translate(model(); mode = OMBackend.MTK_MODE)
          sleep(1)
          OMBackend.translate(model(); mode = OMBackend.MTK_MODE)
          runDirs = sort(filter(name -> startswith(name, "Examples_HelloWorld_"), readdir(ENV["OMJL_LOG_DIR"])))
          println("run_count=", length(runDirs))
          println("root_codegen=", isfile(joinpath(ENV["OMJL_LOG_DIR"], "backend", "codeGen", "equationFirstStageCodeGen.log")))
          println("run_codegen=", all(dir -> isfile(joinpath(ENV["OMJL_LOG_DIR"], dir, "backend", "codeGen", "equationFirstStageCodeGen.log")), runDirs))
          """
          #= OMBackend included from its source (the logging switch is read at load) has no package extensions, no
             OMFrontend lowering: the model is OMJLIR (`_irDecay`), translated by the core.
             The test environment, which has OMBackend's dependencies: the package's own
             project is not instantiated where its siblings are developed into a
             temporary environment (OMJL's ci/test-package.jl, since [sources] is gone). =#
          local output = read(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`, String)
          @test occursin("same_module=true", output)
          @test occursin("run_count=2", output)
          @test occursin("root_codegen=false", output)
          @test occursin("run_codegen=true", output)
        end
      finally
        resetLogRunDirStack!()
        if originalLogDir === nothing
          delete!(ENV, "OMJL_LOG_DIR")
        else
          ENV["OMJL_LOG_DIR"] = originalLogDir
        end
      end
    end

    @testset "Logging switches from the loading process's environment" begin
      #= read at load (`__init__`), not kept from the precompile cache: one precompiled with ENABLE_BACKEND_LOGGING=true
         logged in every later session (its printed models with the dump code, kindMetadataTests' parse failed) =#
      local saved::Tuple{Bool, Bool, Bool} =
        (OMBackend.BACKEND_LOGGING[], OMBackend.VSS_DEBUG[], OMBackend.BACKEND_PERFLOG[])
      try
        OMBackend.BACKEND_LOGGING[] = true
        withenv("ENABLE_BACKEND_LOGGING" => nothing, "ENABLE_VSS_DEBUG" => nothing, "ENABLE_BACKEND_PERFLOG" => "true") do
          OMBackend.readLoggingSwitches!()
        end
        @test (OMBackend.BACKEND_LOGGING[], OMBackend.VSS_DEBUG[], OMBackend.BACKEND_PERFLOG[]) == (false, false, true)
      finally
        (OMBackend.BACKEND_LOGGING[], OMBackend.VSS_DEBUG[], OMBackend.BACKEND_PERFLOG[]) = saved
      end
    end

    #= ── 1. Cache management ──────────────────────────────────────── =#

    @testset "clearCaches!" begin
      @testset "clears all caches" begin
        #= Populate each cache with dummy entries =#
        OMBackend.COMPILED_MODELS_MTK["TestModel"] = (Expr(:block, :nothing), false, UInt64(0))
        OMBackend.CodeGeneration.MODELICA_FUNCTION_IMPLS[:testFunc] = identity
        OMBackend.CodeGeneration.MODELICA_FUNCTION_WRAPPERS[:testFunc] = identity
        OMBackend.CodeGeneration.ELEM_FUNC_CACHE[(:testFunc, (1,), 1)] = identity
        @test !isempty(OMBackend.COMPILED_MODELS_MTK)
        @test !isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_IMPLS)
        @test !isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_WRAPPERS)
        @test !isempty(OMBackend.CodeGeneration.ELEM_FUNC_CACHE)

        cleared = OMBackend.clearCaches!()
        @test Set(cleared) == Set(["models", "implementations", "wrappers", "extractors"])
        @test isempty(OMBackend.COMPILED_MODELS_MTK)
        @test isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_IMPLS)
        @test isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_WRAPPERS)
        @test isempty(OMBackend.CodeGeneration.ELEM_FUNC_CACHE)
      end

      @testset "selective clearing" begin
        #= Populate all caches =#
        OMBackend.COMPILED_MODELS_MTK["TestModel"] = (Expr(:block, :nothing), false, UInt64(0))
        OMBackend.CodeGeneration.MODELICA_FUNCTION_IMPLS[:testFunc] = identity
        OMBackend.CodeGeneration.MODELICA_FUNCTION_WRAPPERS[:testFunc] = identity
        OMBackend.CodeGeneration.ELEM_FUNC_CACHE[(:testFunc, (1,), 1)] = identity

        #= Clear only models =#
        cleared = OMBackend.clearCaches!(models=true, implementations=false,
                                         wrappers=false, extractors=false)
        @test cleared == ["models"]
        @test isempty(OMBackend.COMPILED_MODELS_MTK)
        #= Others should still have entries =#
        @test !isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_IMPLS)
        @test !isempty(OMBackend.CodeGeneration.MODELICA_FUNCTION_WRAPPERS)
        @test !isempty(OMBackend.CodeGeneration.ELEM_FUNC_CACHE)

        #= Clean up =#
        OMBackend.clearCaches!()
      end
    end

    #= ── 2. Lowering (flat model -> OMJLIR) ─────────────────────────── =#

    #= The OMJLIR model of an example, through the passes; the flat model and functions. =#
    local lowered = name -> begin
      local (fm, functions) = ExampleModels.flatModel(name)
      OMBackend.omjlirModel(fm; functionList = functions)
    end

    @testset "Lowering" begin
      for (name, nEquations) in (("HelloWorld", 1), ("LotkaVolterra", 2), ("VanDerPol", 2),
                                 ("SimpleMechanicalSystem", 4), ("SimpleCircuit", 6))
        @testset "$name" begin
          local model = lowered(name)
          @test length(only(model.continuous).equations) >= nEquations
          @test length(model.variables) >= 1
        end
      end
    end

    #= ── 3. Translation (flat model -> MTK code) ─────────────────────── =#

    @testset "Translation" begin
      OMBackend.clearCaches!()
      for name in ("HelloWorld", "LotkaVolterra", "VanDerPol")
        @testset "$name translates" begin
          local (fm, functions) = ExampleModels.flatModel(name)
          local (modelName, code) = OMBackend.translate(fm; functionList = functions, mode = OMBackend.MTK_MODE)
          @test modelName == "Examples_" * name
          @test code isa Expr
        end
      end
    end

    #= ── 4. SimCode partition: when initial() → INITIAL_ALGORITHM ── =#

    @testset "extractInitialWhenAlgorithms" begin
      local IR = OMBackend.OMJLIR
      local SC = OMBackend.SimCode
      local trigger = IR.CREF(IR.ComponentRef(:trigger, IR.T_BOOLEAN()), IR.T_BOOLEAN())
      local body = () -> IR.Statement[IR.NORETCALL(IR.CALL(:print, IR.Expression[IR.STRING("x")], IR.T_NORETCALL(), IR.BUILTIN_CALL),
                                                   IR.NO_SOURCE)]
      #= a when-equation of one branch: its triggers, and whether initial() is among them =#
      local mkWhen = (triggers, atInitial) -> IR.WHEN_EQUATION([IR.WhenBranch(triggers, atInitial, false, body())],
                                                               IR.REGULAR_WHEN, IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)

      @testset "bare initial() condition is extracted" begin
        local (kept, inits) = SC.extractInitialWhenAlgorithms(IR.WHEN_EQUATION[mkWhen(IR.Expression[], true)])
        @test isempty(kept)
        @test length(inits) == 1
        @test length(inits[1]) == 1
        @test inits[1][1] isa IR.NORETCALL
      end

      @testset "non-initial when is kept" begin
        local (kept, inits) = SC.extractInitialWhenAlgorithms(IR.WHEN_EQUATION[mkWhen(IR.Expression[trigger], false)])
        @test length(kept) == 1
        @test isempty(inits)
      end

      @testset "array {initial(), other}: an initial algorithm and a when on the other" begin
        #= The when fires at the initialization and whenever `other` becomes true
           (MLS 8.3.5; the MSL ZeroOrderHold's `when {sampleTrigger, initial()}`). =#
        local (kept, inits) = SC.extractInitialWhenAlgorithms(IR.WHEN_EQUATION[mkWhen(IR.Expression[trigger], true)])
        @test length(inits) == 1
        @test length(kept) == 1
        @test kept[1].branches[1].triggers == IR.Expression[trigger]
        @test kept[1].alsoInitial
      end

      @testset "mixed input partitions correctly" begin
        local input = IR.WHEN_EQUATION[mkWhen(IR.Expression[], true), mkWhen(IR.Expression[trigger], false),
                                       mkWhen(IR.Expression[], true)]
        local (kept, inits) = SC.extractInitialWhenAlgorithms(input)
        @test length(kept) == 1
        @test length(inits) == 2
      end

      @testset "empty input gives empty outputs" begin
        local (kept, inits) = SC.extractInitialWhenAlgorithms(IR.WHEN_EQUATION[])
        @test isempty(kept)
        @test isempty(inits)
      end
    end

    #= ── 5. Simulation with result verification ───────────────────── =#

    @testset "Simulation" begin
      OMBackend.clearCaches!()
      local simulated = name -> begin
        local (fm, functions) = ExampleModels.flatModel(name)
        OMBackend.translate(fm; functionList = functions, mode = OMBackend.MTK_MODE)
        OMBackend.simulate("Examples_" * name; mode = OMBackend.MTK_MODE, tspan = (0.0, 1.0))
      end

      @testset "HelloWorld: der(x) = -a*x" begin
        local sol = simulated("HelloWorld")
        @test sol.retcode == ReturnCode.Success
        # Analytical: x(t) = exp(-t), so x(1) = exp(-1)
        @test isapprox(last(sol.u)[1], exp(-1.0); atol=1e-4)
      end

      @testset "LotkaVolterra simulates" begin
        @test simulated("LotkaVolterra").retcode == ReturnCode.Success
      end

      @testset "VanDerPol simulates" begin
        @test simulated("VanDerPol").retcode == ReturnCode.Success
      end
    end

    #= ── The public API: the names, documented, nothing exported ──── =#
    include("publicAPITests.jl")

    #= ── 6. SimCode Exp traversal + alias substitution ────────────── =#
    include("simCodeTraverseTests.jl")

    #= ── 7. Discrete-dummy demotion planning ──────────────────────── =#
    include("discreteDummyDemotionTests.jl")

    #= ── 8. One event callback per relation zero set ─────────────── =#
    include("relationZeroSetTests.jl")

    #= ── 9. Event iteration within one event ─────────────────────── =#
    include("eventIterationTests.jl")
    include("restartStepTests.jl")

    #= ── 10. Step control for algebraic unknowns ─────────────────── =#
    include("algebraicStepControlTests.jl")

    #= ── 11. The error policy of fallbacks ───────────────────────── =#
    include("errorPolicyTests.jl")
    #= error paths that read a name their module did not define =#
    include("undefinedNamesTests.jl")
    #= the Plots extension: several solutions on one plot =#
    include("plotsExtTests.jl")

    #= ── 12. The Modelica builtins of generated code ─────────────── =#
    include("modelicaBuiltinsTests.jl")

    #= ── 13. The names Modelica function statements read ──────────── =#
    include("functionBodyCrefsTests.jl")
    #= the partial evaluation of function calls, its environment by references =#
    include("functionEvaluationTests.jl")
    #= the code generators by references: record fields, a when body's writes, hvcats, small models =#
    include("referenceLookupTests.jl")

    #= ── 14. Protected variables keep their attributes ────────────── =#
    include("protectedAttributesTests.jl")

    #= ── 15. Calls of generated functions have the function's arity ─ =#
    include("functionArityTests.jl")

    #= ── 16. Generated functions hash the same in every process ───── =#
    include("deterministicHashTests.jl")

    #= ── 17. Merged continuous callbacks keep their re-initialization =#
    include("eventCallbackMergeTests.jl")

    #= ── 18. Solve keyword arguments with an abstol per unknown ────── =#
    include("solveKwargsTests.jl")
  end

  #= ── 19. Array-preserving code generation (no-scalarize models) ─ =#
  #= in every group: networkModelTests.jl (PLATFORM_SECOND) uses the helpers too =#
  include("arrayPathHelpers.jl")
  if ARRAY_MODELS
    TEST_GROUP in ("all", "kept") && include("arrayPathTests.jl")
    include("arrayPathRoutesTests.jl")
    #= a function's part that reads its calls' constant arguments only, computed once =#
    include("constantArgumentsTests.jl")
  end

  if PLATFORM_FIRST
    include("simCodeArraysTests.jl")

    #= ── 20. The initialization's one-unknown rows ──────────────────── =#
    include("initializationCausalRowsTests.jl")
    include("initGroupedDifferencesTests.jl")

    #= ── 20b. OMBackend's index reduction step by step ──────────────── =#
    include("indexReductionTests.jl")

    #= ── 20b'. References by their parts (slices, the algorithm lifter) ─ =#
    include("referencePartsTests.jl")

    #= ── 20c. Zero flow and zero speed (semiLinear chains, noEvent) ─── =#
    include("zeroFlowTests.jl")
  end

  #= ── Sections 20d to 21: the second part of the platform tests (PLATFORM_SECOND) ── =#
  if PLATFORM_SECOND
    #= ── 20d. The arrays-kept precompile workload takes its paths ──── =#
    include("precompileWorkloadTests.jl")

    #= ── 20d. Parameters an initial algorithm assigns ───────────────── =#
    include("initialAlgorithmParameterTests.jl")
    #= Parametric initial equations that call the model's functions =#
    include("parametricInitFunctionTests.jl")

    #= ── 20e. Impure calls on the array path ───────────────────────── =#
    include("impureCallTests.jl")

    #= ── 20e2. `+` of Strings in a function: Julia's `*` ───────────── =#
    include("stringConcatenationTests.jl")

    #= ── 20f. A function's arrays of records bound by calls ────────── =#
    include("recordArrayLocalTests.jl")

    #= ── 20f2. A function's work arrays by literal subscripts as scalars ── =#
    include("workArrayLocalTests.jl")

    #= ── 20g. The model's functions compiled ─────────────────────────── =#
    include("compiledFunctionTests.jl")

    #= ── 20h. Extractor calls hoisted: one call per function and arguments ── =#
    include("extractorHoistTests.jl")

    #= ── 20h2. The array code's calls of pure functions shared: one call per function and arguments ── =#
    include("sharedCallsTests.jl")
    include("aliasCopiesTests.jl")
    include("familySlotsTests.jl")
    include("whenConditionRowsTests.jl")
    include("erasedResidualsTests.jl")
    include("shapePartialsTests.jl")
    include("coincidentCrossingsTests.jl")

    #= ── 20i. Underdetermined initialization: states at their start values ── =#
    include("initFixStatesTests.jl")

    #= ── 20j. A relation that located its event takes the change ── =#
    include("relationLocatedTests.jl")

    #= ── 20k. Partials of a function's call terms (extractors, flat calls) ── =#
    include("callPartialTests.jl")

    #= ── 20l. Observed equations without a cycle ── =#
    include("observedCycleTests.jl")

    #= ── 20m. Parameters as a model's result; external String outputs ── =#
    include("parameterResultTests.jl")

    #= ── 20n. An if-expression's branch not taken is not evaluated ── =#
    include("lazyBranchTests.jl")

    #= ── 20o. Known values of a function's tuple output in index reduction ── =#
    include("tupleKnownValueTests.jl")

    #= ── 20p. Clocked discretized continuous-time partitions (solver clocks) ── =#
    include("solverClockTests.jl")
    #= ── 20p2. An override of a parameter a differentiated equation holds the value of ── =#
    include("foldedParameterTests.jl")
    #= ── 20p3. Constructs that fell back to the ModelingToolkit route ── =#
    include("arrayRouteTests.jl")
    #= ── 20p4. A loop with several solutions follows its branch ── =#
    include("loopBranchTests.jl")
    #= the cold functions by their tapes, against the compiled ones =#
    include("coldTapeTests.jl")
    #= the parts of a large loop's residuals that its unknowns do not change, once per solve =#
    include("fixedPartsTests.jl")
    #= power networks: Complex equations in branches, starts, a stiff row replaced at an event =#
    include("networkModelTests.jl")
    #= steady starts with slope 0, switches that cycle at the start =#
    include("consistentStartTests.jl")
    #= algorithm sections at each pass of an event's iteration =#
    include("sectionPassesTests.jl")

    #= ── 20q. sample() in a discrete cluster; an initial section after the initialization ── =#
    include("sampleClusterTests.jl")

    #= ── 20r. Aliases of held discretes: the held one the relay's representative ── =#
    include("discreteAliasTests.jl")

    #= ── 20s. Hidden linear constraints among the states; a table lookup's derivative ── =#
    include("hiddenConstraintTests.jl")

    #= ── 20t. The band's edge as crossed for if-equation relations that read time ── =#
    include("bandEdgeRuleTests.jl")

    #= ── 20u. A cluster relation exactly on its boundary; the step after an event ── =#
    include("exactZeroRelationTests.jl")
    include("heldInBandTests.jl")
    include("semiLinearChainTests.jl")
    include("periodicCounterTests.jl")
    include("eventOrderTests.jl")
    include("whenBodyCallTests.jl")

    #= ── 20u2. When conditions compiled: continuous whens, whens on a relation ── =#
    include("compiledConditionTests.jl")

    #= ── 20u3. Cluster bodies tiered, the event Newton's factors, assert crossings compiled, eager failures ── =#
    include("eventPerfTests.jl")

    #= ── 20u4. Build closures hoisted into functions of the model's module ── =#
    include("hoistBuildClosuresTests.jl")

    #= ── Parameters read by literal and by variable subscripts ── =#
    include("parameterEliminationTests.jl")

    #= ── 20v. The model cache within its memory limit ── =#
    include("cacheTests.jl")

    #= ── 20v1. The precompile workload's serialized models read ── =#
    include("precompileModelsTests.jl")

    #= ── 20v2. A simulation from another start than its build's: built there once and cached ── =#
    include("buildStartTests.jl")

    #= ── 20v3. The identity of a model's current build ── =#
    include("buildIdTests.jl")

    #= ── 20w. The initialization's parameters and pins by the variables' names ── =#
    include("initializationNamesTests.jl")

    #= ── 20w2. What the generated model's variables are (SimCodeKind, IfConditionParameter) ── =#
    include("kindMetadataTests.jl")

    #= ── 20w2b. A translated model exported as Julia source, loaded from its file and simulated ── =#
    include("exportModelTests.jl")
    #= an array model's executable: its package, its main run in this session =#
    include("exportExecutableTests.jl")

    #= ── 20w3. The initial value of a state from an alias equation ── =#
    include("aliasInitialValueTests.jl")

    #= ── 20w4. Held discretes keep their values where an event moves the integrator ── =#
    include("heldDiscreteTests.jl")

    #= ── 20w5. History reads by search; a discrete cluster that would grow per level stays equations ── =#
    include("historyIndexTests.jl")

    #= ── 20w6. Callbacks index the states by names quoted at the build ── =#
    include("lookupSymbolTests.jl")

    #= ── 20w7. A when on a vector of conditions: its rise test over the elements' range, not a nested `||` ── =#
    include("wideWhenTests.jl")

    #= ── 20w8. An array equal to a slice of another: each element read from the slice at once ── =#
    include("sliceElementTests.jl")
    #= ── 20w9. A sum of more than MAX_ELEMENT_TERMS elements on the array route ── =#
    include("wideReductionTests.jl")
    #= ── 20w10. The initial system's blocks of one level solved in lockstep ── =#
    include("initialLevelTests.jl")
    #= ── 20w10b. An event that settles once pre() is updated; a state past a range by rounding ── =#
    include("eventEdgeTests.jl")
    #= ── 20w11. A binding that reads a parameter with fixed = false: an initial equation ── =#
    include("freeBindingTests.jl")
    #= ── 20w12. A component array's field subscripted on its own dimensions ── =#
    include("componentFieldSubscriptTests.jl")
    #= ── 20w13. An initial unknown solved far from its zero start (Imax = 1e9) ── =#
    include("largeInitialValueTests.jl")
    #= ── 20w14. A when body's call statement once per firing (Streams.print) ── =#
    include("whenCallOnceTests.jl")
    #= ── 20w15. A product c * der(x) whose coefficient is 0; a coarse solve that is no root ── =#
    include("vanishingDerivativeTests.jl")
    #= ── 20w16. An array parameter bound to one with fixed = false: from the initialization ── =#
    include("freeArrayParameterTests.jl")
    #= ── 20w17. The small elements of a solved derivative array that is not small: kept ── =#
    include("mixedSmallElementsTests.jl")

    #= ── 20x. An observed filter and the observations injected after it ── =#
    include("observedFilterTests.jl")

    #= ── 20y. A failed re-solve within the event iteration (arcs at a Y-D switch) ── =#
    include("arcSwitchTests.jl")

    #= ── 20z. A failed build's simulate fails on the build's error ── =#
    include("failedBuildTests.jl")

    #= ── 20z2. Variable structure systems on the arrays-kept route: an array module per mode ── =#
    include("vssArrayCodeTests.jl")

    #= ── 20z3. If-equations of constant conditions resolved before index reduction ── =#
    include("constantConditionTests.jl")

    #= ── 20z4. The forms of omc's flat model of an array of components ── =#
    include("componentArrayTests.jl")
    include("secondDerivativeTests.jl")

    #= ── 20z5. Forms that left the arrays-kept route ── =#
    include("arrayRouteFormsTests.jl")

    #= ── 21. The backend reads the frontend's flat model only ──────── =#
    @testset "No DAE in the backend" begin
      #= The frontend's DAE, the previous backend's BDAE and its SimulationCode are gone: the
         backend lowers the flat model to OMJLIR. No source reads them (prose may name them). =#
      local src = normpath(joinpath(@__DIR__, "..", "src"))
      local reads = r"\bDAE\.[A-Za-z]|(import|using)\s+(\.\.)?(DAE|BDAE|SimulationCode|FrontendUtil)\b|\b(BDAE|SimulationCode|FrontendUtil)\.[A-Za-z]"
      local found = String[]
      for (root, _, files) in walkdir(src), f in files
        endswith(f, ".jl") || continue
        for (i, line) in enumerate(eachline(joinpath(root, f)))
          occursin(reads, line) && push!(found, string(relpath(joinpath(root, f), src), ":", i, ": ", strip(line)))
        end
      end
      @test isempty(found)
      isempty(found) || foreach(println, found)
    end
  end
end
