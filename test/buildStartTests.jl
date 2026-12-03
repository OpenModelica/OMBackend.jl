#= A simulation from another start time than its build's (translate builds at 0): built at that start once and cached,
   so the next run from it reuses the build and `parameters` apply (OMBackend.simulate after translate, OMCompiler.simulate;
   OM.simulate builds at its startTime at translate). der(x) = -k*x from x = 1 at t0: x(t0 + 1) = exp(-k). =#
using Test
import OMBackend
import OMFrontend

@testset "Build at the simulation's start" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    model BuildStart
      parameter Real k = 1;
      Real x(start = 1, fixed = true);
    equation
      der(x) = -k * x;
    end BuildStart;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("BuildStart", OMFrontend.translateToSCode(program))
  OMBackend.withTunableParameters(["k"]) do
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  end
  local BUILT = OMBackend.IMTKGen.BUILT
  local start(name::String)::Float64 = BUILT[name][6][1]
  local xEnd(sol)::Float64 = OMBackend.variableValues(sol, "x")[end]
  local tol::NamedTuple = (; reltol = 1e-10, abstol = 1e-12)
  @test start("BuildStart") == 0.0
  @test isapprox(xEnd(OMBackend.simulate("BuildStart"; tspan = (1.0, 2.0), tol...)), exp(-1.0); rtol = 1e-7)
  @test start("BuildStart") == 1.0
  #= the next run from 1 reuses that build; `parameters` from it (an error before) =#
  local built = BUILT["BuildStart"]
  @test isapprox(xEnd(OMBackend.simulate("BuildStart"; tspan = (1.0, 2.0), tol...)), exp(-1.0); rtol = 1e-7)
  @test BUILT["BuildStart"] === built
  @test isapprox(xEnd(OMBackend.simulate("BuildStart"; tspan = (1.0, 2.0), parameters = Dict("k" => 2.0), tol...)),
                 exp(-2.0); rtol = 1e-7)
  @test BUILT["BuildStart"] === built
  #= back to 0, and the compiled k after the run with k = 2 =#
  @test isapprox(xEnd(OMBackend.simulate("BuildStart"; tspan = (0.0, 1.0), tol...)), exp(-1.0); rtol = 1e-7)
  @test start("BuildStart") == 0.0
end

#= A parametric initial equation reading time (`t0 = time`, CDL TimeTable, MSL Mean) is solved at the code
   generation's start (OM.simulate translates inside withBuildStart at its startTime); was refused for any start
   other than 0. Another start than the generation's is still refused. =#
@testset "Parametric time read at the generation's start" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    model StartAtTime
      parameter Real t0(fixed = false);
      Real y;
    initial equation
      t0 = time;
    equation
      y = time - t0;
    end StartAtTime;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("StartAtTime", OMFrontend.translateToSCode(program))
  local sol = OMBackend.IMTKGen.withBuildStart(5.0) do
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
    OMBackend.simulate("StartAtTime"; tspan = (5.0, 6.0))
  end
  @test OMBackend.variableValues(sol, "y")[end] ≈ 1.0
  @test_throws OMBackend.UnsupportedLowering OMBackend.simulate("StartAtTime"; tspan = (0.0, 1.0))
  #= sample(0, 0.25) from 0.1: ticks at 0.25, 0.5, 0.75 (the phase counted from 0 gave 0.1, 0.35, ...) =#
  local sampled = OMFrontend.OpenModelicaParser.Modelica"""
    model SampleFromStart
      discrete Integer n(start = 0, fixed = true);
      discrete Real tLast(start = -1, fixed = true);
    equation
      when sample(0, 0.25) then
        n = pre(n) + 1;
        tLast = time;
      end when;
    end SampleFromStart;"""
  local (sfm, scache) = OMFrontend.instantiateSCodeToFM("SampleFromStart", OMFrontend.translateToSCode(sampled))
  local ssol = OMBackend.IMTKGen.withBuildStart(0.1) do
    OMBackend.translate(sfm; functionList = OMFrontend.cacheToFunctionList(scache))
    OMBackend.simulate("SampleFromStart"; tspan = (0.1, 0.9))
  end
  @test OMBackend.variableValues(ssol, "n")[end] == 3
  @test OMBackend.variableValues(ssol, "tLast")[end] ≈ 0.75
end

@testset "A build on a large stack; KLU once a sparse LU refuses a changed pattern" begin
  #= compiling a large model's build function overflowed the default stack without Julia frames (Buildings'
     Borefields.Examples.Borefields, a 14 MB model function): the build runs on a task of BUILD_STACK_BYTES =#
  local deep = (f, n) -> n == 0 ? 0 : 1 + f(f, n - 1)
  @test OMBackend.IMTKGen._onLargeStack(() -> deep(deep, 1_000_000)) == 1_000_000
  @test_throws ArgumentError OMBackend.IMTKGen._onLargeStack(() -> throw(ArgumentError("raised as it was")))
  #= an AssertionError of another package (MTK's in a build) falls back: classified where it was raised, not at the
     rethrow in our source (a bug, rethrown) =#
  local other = Module()
  Core.eval(other, :(fails() = throw(AssertionError("raised in another package"))))
  @test try
    OMBackend.IMTKGen._onLargeStack(() -> Base.invokelatest(other.fails))
    false
  catch e
    OMBackend._fallback(e, :buildStartTestsLargeStack)
    true
  end
  #= the caller's task-local storage (a build's call memo) =#
  @test task_local_storage(() -> OMBackend.IMTKGen._onLargeStack(() -> task_local_storage(:buildStartTests)), :buildStartTests, 7) == 7
  #= "snlu! requires the same sparsity pattern" after an event: solved again with KLU, once =#
  local klu = OMBackend.IMTKGen._withKLU(OMBackend.defaultSolver())
  @test klu.linsolve isa OMBackend.CodeGeneration.LinearSolve.KLUFactorization
  @test OMBackend.IMTKGen._withKLU(klu) === nothing
  @test OMBackend.IMTKGen._isSparsityPatternError(ArgumentError("snlu! requires the same sparsity pattern as the analyzed matrix"))
end
