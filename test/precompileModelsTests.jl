#= The serialized models of the precompile workload (src/precompileModels, `_precompileWarmupModels`): each file
   reads as an OMJLIR model. One that does not (OMJLIR's types changed) leaves the workload without it: write the files
   again (utilities/harvestPrecompileModels.jl). Their translation is the workload's. =#
@testset "Precompile workload: the serialized models read" begin
  local files::Vector{String} = OMBackend.precompileModelFiles()
  @test length(files) >= 10
  for path in files
    local model = try
      OMBackend.Serialization.deserialize(path)
    catch err
      err
    end
    @test model isa OMBackend.OMJLIR.Model
    model isa OMBackend.OMJLIR.Model && @test !isempty(model.name)
  end
end
