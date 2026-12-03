#= With an observed filter, the observed closure (performStructuralSimplify) kept a variable ModelingToolkit made
   observed only for the filter's patterns and the system's reads, not for the alias and eliminated variables'
   observations injected after it, which a model with if-equation events adds after the structural simplification
   (Models/ObservedFilter.mo): an alias read an undefined name (MSL IMC_DCBraking's
   imc.is, SMPM_NoLoad's toSpacePhasor.y), nor for the events' conditions and affects (MSL FullRobot: its path
   planning relations read pathPlanning_path_sd_max_inv, and its build failed). =#
using Test
import OMBackend
import OMFrontend

@testset "An observed filter keeps what the injected observations read" begin
  local file::String = joinpath(@__DIR__, "Models", "ObservedFilter.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.AliasOfObserved",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), observedFilter = ["^u\$"])
  local sol = OMBackend.simulate(OMBackend.canonicalName("ObservedFilter.AliasOfObserved"); tspan = (0.0, 1.0))
  @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
  @test OMBackend.variableValues(sol, "u")[end] ≈ 2 * exp(-1.0) + sin(exp(-1.0)) atol = 1e-5
end

@testset "An observed filter keeps what the events read" begin
  local file::String = joinpath(@__DIR__, "Models", "ObservedFilter.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.RelationOfObserved",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), observedFilter = ["^y\$"])
  local sol = OMBackend.simulate(OMBackend.canonicalName("ObservedFilter.RelationOfObserved"); tspan = (0.0, 1.0))
  @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
  #= the crossing of time = 0.3 + 0.1 exp(-time), at 0.36913 =#
  local tEvent::Float64 = sol.t[findfirst(iszero, diff(sol.t))]
  @test tEvent ≈ 0.3 + 0.1 * exp(-tEvent) atol = 1e-6
  @test sol(0.2; idxs = :y) == 0
  @test sol(0.5; idxs = :y) == 1
end

#= What is bound to the problem once it is built (the discrete clusters, the relation refresh, the delay records, the
   asserts and whens by name) reads observed variables too: a variable only a discrete cluster read was dropped, and
   the cluster could not be bound ("the discretes on cannot be read from the problem"; 32 models of the MSL 4.1.0
   coverage run of 2026-11-10, which passes the reference's signals as the filter). =#
@testset "An observed filter keeps what the discrete clusters read" begin
  local file::String = joinpath(@__DIR__, "Models", "ObservedFilter.mo")
  local scode = OMFrontend.translateToSCode(OMFrontend.parseFile(file))
  local success = OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success

  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.ClusterOfObserved", scode)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), observedFilter = ["^y\$"])
  local sol = OMBackend.simulate(OMBackend.canonicalName("ObservedFilter.ClusterOfObserved"); tspan = (0.0, 1.0))
  @test sol.retcode == success
  #= x rises to reference + 0.1 at time 2/3, then falls: x = 4/3 - time until time 28/33 =#
  @test sol(0.5; idxs = :y) ≈ 1.0 atol = 1e-6
  @test sol(0.8; idxs = :y) ≈ 16 / 15 atol = 1e-5

  (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.ClusterOfConstantObserved", scode)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), observedFilter = ["^y\$"])
  sol = OMBackend.simulate(OMBackend.canonicalName("ObservedFilter.ClusterOfConstantObserved"); tspan = (0.0, 1.0))
  @test sol.retcode == success
  #= up at x = 0.3 (time 0.3), then der(x) = 2 =#
  @test sol(0.2; idxs = :y) ≈ 0.4 atol = 1e-6
  @test sol(0.8; idxs = :y) ≈ 2.6 atol = 1e-5
end

#= The array path held only the parameters its code reads: a parameter of the filter no equation reads had no value
   in the solution (Buildings HeatPumpDHWTank's heaPum.COP_nominal, its value taken into the binding that read it). =#
@testset "An observed filter keeps a parameter no equation reads, on the array path" begin
  local file::String = joinpath(@__DIR__, "Models", "ObservedFilter.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.UnreadParameterArray",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false, observedFilter = ["^k\$"])
  local name::String = OMBackend.canonicalName("ObservedFilter.UnreadParameterArray")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test sol(0.5; idxs = :k) == 2.3
end

#= An alias whose representative a later pass eliminated (a frozen state) is not observed through it, as without a filter:
   the observation read an undefined name (Buildings ControlVolumeCondensation, ControlVolumeEvaporation,
   BuildingWithETS: "heaFlo_port_a_T not defined"). =#
@testset "An observed filter drops an alias of an eliminated representative" begin
  local file::String = joinpath(@__DIR__, "Models", "ObservedFilter.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ObservedFilter.AliasOfFrozen",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), observedFilter = ["^Ts\$"])
  local sol = OMBackend.simulate(OMBackend.canonicalName("ObservedFilter.AliasOfFrozen"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "Ts")[end] == 300
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-0.01) atol = 1e-6
end

#= An equation affect (ModelingToolkit's AffectSystem: `m ~ Pre(m) + w`) reads the observed w: the observed filter keeps
   it (eventReadVariables). =#
@testset "The variables an equation affect reads" begin
  local MTK::Module = OMBackend.ModelingToolkit
  local t = MTK.t_nounits
  local (x, w) = OMBackend.ModelingToolkit.@variables x(t) w(t)
  local (m,) = OMBackend.ModelingToolkit.@discretes m(t) = 0.0
  local ev = MTK.SymbolicContinuousCallback([x ~ 0.5] => [m ~ MTK.Pre(m) + w]; discrete_parameters = [m])
  local sys = MTK.mtkcompile(MTK.System([MTK.D_nounits(x) ~ -x, w ~ 2x], t, [x, w], [m]; name = :s,
                                        continuous_events = [ev]))
  local CG::Module = OMBackend.CodeGeneration
  @test "w" in Set(CG.variableName(v) for v in CG.MTK_CodeGenerationUtil.eventReadVariables(sys))
end

