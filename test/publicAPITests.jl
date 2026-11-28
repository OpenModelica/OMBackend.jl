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
  :withTunableParameters, :isTunable, :pristineParameters, :buildId,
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
