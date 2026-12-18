#= The public API (src/OMBackend.jl, docs/src/api.md): what holds for all of 1.x. A name added or removed here is an
   API change: a minor release adds one, only a major release removes one (but 1.3.0 removed printModel, modelToString
   and writeModelToFile, which exportModel replaces). =#

"The public names of OMBackend 1.x."
const PUBLIC_API_NAMES = Symbol[
  #= translate =#
  :translate, :BackendMode, :IMTK_MODE, :MTK_MODE, :EliminationOptions, :explainIndexReduction,
  :scalarizedFallbackReason, :canonicalName,
  #= simulate =#
  :simulate, :resimulate, :getMTKProblem, :defaultSolver, :daeFallbackSolver, :variableValues,
  :eventCallbacks, :isEventCallback, :isStepControl, :ModelicaAssertionError, :plot,
  #= tunable parameters (OMSurrogates) =#
  :withTunableParameters, :withFixedParameters, :isTunable, :pristineParameters, :buildId,
  #= inspect and export models =#
  :availableModels, :exportModel, :ExportFormat, :JuliaSource, :Executable,
  #= caches =#
  :clearCaches!, :forgetModel]

@testset "The public API" begin
  local public::Vector{Symbol} = filter(!=(:OMBackend), names(OMBackend))
  @test sort(public) == sort(PUBLIC_API_NAMES)
  @testset "$n is documented" for n in PUBLIC_API_NAMES
    @test Base.ispublic(OMBackend, n)
    @test Docs.hasdoc(OMBackend, n)
  end
  @test filter(n -> Base.isexported(OMBackend, n), names(OMBackend)) == [:OMBackend]
  #= CRLF on a Windows checkout =#
  local apiPage::String = replace(read(joinpath(@__DIR__, "..", "docs", "src", "api.md"), String), "\r\n" => "\n")
  @test all(n -> occursin("OMBackend.$n\n", apiPage), PUBLIC_API_NAMES)
end

#= The names of OMBackend 0.x that 1.0 renamed (deprecated through 1.x): removed in 2.0, with the keywords
   `BackendMode` and `scalarized` of `translate`. =#
@testset "Names removed in 2.0" begin
  @test all(n -> !isdefined(OMBackend, n),
            [:simulateModel, :resimulateModel, :getVariableValues, :translateReducedArrays, :_deprecatedKeyword])
  @test all(m -> isempty(intersect(Base.kwarg_decl(m), [:BackendMode, :scalarized])), methods(OMBackend.translate))
end

#= `OMFrontend.instantiate` returns a FlatModelica (the flat model with its functions): `translate` takes it, as it
   takes the flat model and the function list of `instantiateSCodeToFM`. =#
@testset "translate of OMFrontend.instantiate's result" begin
  local source::String = """
    package FromInstantiate
      function twice input Real u; output Real y; algorithm y := 2 * u; end twice;
      model Decay Real x(start = 1, fixed = true); equation der(x) = -twice(x); end Decay;
      model Cells parameter Integer n = 3; Real x[n](each start = 1, each fixed = true);
      equation for i in 1:n loop der(x[i]) = -i * x[i]; end for; end Cells;
    end FromInstantiate;"""
  local decay = OMFrontend.instantiate("FromInstantiate.Decay"; string = source)
  @test decay isa OMFrontend.FlatModelica
  @test OMBackend.translate(decay)[1] == OMBackend.canonicalName("FromInstantiate.Decay")
  local sol = OMBackend.simulate("FromInstantiate.Decay"; tspan = (0.0, 1.0))
  @test isapprox(OMBackend.variableValues(sol, "x")[end], exp(-2); rtol = 1e-4)
  #= the arrays kept: `scalarize` as instantiate's =#
  local cells = OMFrontend.instantiate("FromInstantiate.Cells"; string = source, scalarize = false)
  @test OMBackend.translate(cells; scalarize = false) !== nothing
  @test OMBackend.canonicalName("FromInstantiate.Cells") in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local solCells = OMBackend.simulate("FromInstantiate.Cells"; tspan = (0.0, 1.0))
  @test isapprox(OMBackend.variableValues(solCells, "x[3]")[end], exp(-3); rtol = 1e-4)
  @test !(:functionList in Base.kwarg_decl(only(methods(OMBackend.translate, (OMFrontend.FlatModelica,)))))
end

#= Another frontend: `translate` takes the function that lowers its model to OMJLIR and the model's name, with
   `scalarize` as of OMFrontend's flat model (2.2.0; OMCompiler.jl, omc's frontend). The model is `_irDecay`'s, OMJLIR
   built by hand: x' = -a x. =#
@testset "translate of another frontend's lowering" begin
  local model::String = "FromLowering.Decay"
  local name::String = OMBackend.canonicalName(model)
  local lowerings::Base.RefValue{Int} = Ref(0)
  local lower::Function = () -> (lowerings[] += 1; OMBackend._irDecay(model))
  local endValue::Function = () ->
    OMBackend.variableValues(OMBackend.simulate(model; tspan = (0.0, 1.0), reltol = 1e-8, abstol = 1e-10), "x")[end]
  #= scalarize = true, the default: the scalar code, as translate of the model through its passes =#
  @test OMBackend.translate(lower, model)[1] == name
  @test lowerings[] == 1 && !(name in OMBackend.ARRAY_PRESERVE_DE_MODELS)
  local scalar::Float64 = endValue()
  @test_throws "needs the array code" OMBackend.exportModel(joinpath(mktempdir(), "p"), model, OMBackend.Executable())
  #= scalarize = false: the array code (a scalar model is taken too), an Executable exported from it =#
  @test OMBackend.translate(lower, model; scalarize = false)[1] == name
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS && !(name in OMBackend.BACKEND_SCALARIZED_MODELS)
  @test isapprox(endValue(), scalar; rtol = 1e-6)
  local package::String = joinpath(mktempdir(), "DecayExecutable")
  @test OMBackend.exportModel(package, model, OMBackend.Executable()) == package
  #= with tunable parameters the array code declines: the backend's scalarization, the reason given =#
  @test OMBackend.withTunableParameters(() -> OMBackend.translate(lower, model; scalarize = false), ["a"])[1] == name
  @test name in OMBackend.BACKEND_SCALARIZED_MODELS && !(name in OMBackend.ARRAY_PRESERVE_DE_MODELS)
  #= the reasons by either name form =#
  @test occursin("withTunableParameters", OMBackend.scalarizedFallbackReason(model))
  @test OMBackend.scalarizedFallbackReason(model) == OMBackend.scalarizedFallbackReason(name)
  @test OMBackend.isTunable(model, ["a"])
  @test isapprox(endValue(), scalar; rtol = 1e-6)
  #= the scalar code again: the record of the backend's scalarization is gone, by this method and by translate of
     the model through its passes =#
  OMBackend.translate(lower, model)
  @test !(name in OMBackend.BACKEND_SCALARIZED_MODELS) && !(name in OMBackend.ARRAY_PRESERVE_DE_MODELS)
  OMBackend.withTunableParameters(() -> OMBackend.translate(lower, model; scalarize = false), ["a"])
  @test name in OMBackend.BACKEND_SCALARIZED_MODELS
  OMBackend.translate(OMBackend.Passes.runPasses!(lower()))
  @test !(name in OMBackend.BACKEND_SCALARIZED_MODELS)
  #= the lowered model's name is the name given (the code is kept under the lowered one): an ArgumentError on both
     routes, not a model translated under another name =#
  local other::Function = () -> OMBackend._irDecay("FromLowering.Other")
  @test_throws ArgumentError OMBackend.translate(other, model)
  @test_throws ArgumentError OMBackend.translate(other, model; scalarize = false)
  @test !(OMBackend.canonicalName("FromLowering.Other") in OMBackend.availableModels())
  #= no route with the arrays kept (the array form and the backend's scalarization switched off): nothing =#
  local declined = withenv("OMBACKEND_ARRAY_INDEX_REDUCTION" => "false", "OMBACKEND_BACKEND_SCALARIZATION" => "false") do
    OMBackend.translate(lower, model; scalarize = false)
  end
  @test declined === nothing
  @test occursin("switched off", OMBackend.scalarizedFallbackReason(name))
end
