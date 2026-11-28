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
