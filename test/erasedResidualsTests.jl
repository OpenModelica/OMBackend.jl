#= Author: John Tinnerholm

   The array code's algebraic loops' residual functions with one type for every model (ArrayPreserveDE:
   `ErasedLoopResidual`, `ErasedBlocks`, a function pointer on Float64 vectors): `loopFamilySolve!` and `blockSolve!`
   are specialized on their residual function's type and were compiled again for each model (MSL IMC_YD and
   HBridge_DC_Drive: 0.35 s of each first simulate; rebuild 1.08 -> 0.75 s). The same solution as with the model's own
   function (OMBACKEND_ERASED_RESIDUALS off), to the bit. =#
using Test
import OMBackend
import OMFrontend

@testset "Algebraic loops' residual functions: one type for every model" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package ErasedResiduals
      model M
        Real z(start = 1, fixed = true);
        Real y(start = 1) "implicit in its equation: a loop the right-hand side solves by Newton's method";
      equation
        der(z) = -z + y / 4;
        y = sin(y) / 2 + z;
      end M;
    end ErasedResiduals;"""
  local name::String = OMBackend.canonicalName("ErasedResiduals.M")
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local run = (on::Bool) -> withenv("OMBACKEND_ERASED_RESIDUALS" => string(on)) do
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("ErasedResiduals.M", OMFrontend.translateToSCode(program); scalarize = false)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
    try
      @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
      local sol = OMBackend.simulate(name; tspan = (0.0, 2.0), reltol = 1e-8, abstol = 1e-10, overwriteCache = true)
      #= the model has a loop family, and its residuals are passed erased only with the switch on =#
      local code::String = string(OMBackend.getCompiledModelArrayPreserveDE(name))
      @test occursin("function LOOPRES!(", code)
      @test occursin("const LOOP_RESIDUAL = ", code) == on
      #= its definition and its use in the solver's calls =#
      @test (length(findall("LOOP_RESIDUAL", code)) >= 2) == on
      local z::Vector{Float64} = OMBackend.variableValues(sol, "z")
      local y::Vector{Float64} = OMBackend.variableValues(sol, "y")
      @test maximum(abs.(y .- sin.(y) ./ 2 .- z)) < 1e-8
      (copy(sol.t), [copy(u) for u in sol.u], y)
    finally
      OMBackend.forgetModel(name)
    end
  end
  local (tOn, uOn, yOn) = run(true)
  local (tOff, uOff, yOff) = run(false)
  @test tOn == tOff
  @test uOn == uOff
  @test yOn == yOff
  #= erased only for a translate's parameters on Float64 vectors and a Float64 time, the pointer's signature; that
     call is the wrapper's method through the pointer =#
  local V = Vector{Float64}
  @test Base.return_types(APDE._erasedCall, (V, V, V, APDE.ErasedParameters, Float64)) == Any[Bool]
  @test hasmethod(APDE._erasedCall, (V, V, V, APDE.ErasedParameters, Float64))
  @test which(APDE._erasedCall, (V, V, V, APDE.ErasedParameters, Float64)) != which(APDE._erasedCall, (V, V, V, APDE.ErasedParameters, Int))
  @test !APDE._erasedCall(zeros(1), zeros(1), view(zeros(1), 1:1), nothing, 0.0)
  @test !APDE._erasedCall(zeros(1), zeros(1), zeros(1), nothing, 0.0)
  local exact = which(APDE.ErasedLoopResidual(identity), (Int, V, V, V, V, APDE.ErasedParameters, Float64, APDE.CrossingOut, Bool, Bool, Int))
  local other = which(APDE.ErasedLoopResidual(identity), (Int, V, V, V, V, Nothing, Float64, APDE.CrossingOut, Bool, Bool, Int))
  @test exact != other
  @test exact.sig.parameters[7] === APDE.ErasedParameters
  local exactBlocks = which(APDE.ErasedBlocks(identity), (Int, V, V, V, V, V, APDE.ErasedParameters, Float64, APDE.CrossingOut, Bool, Bool))
  @test exactBlocks.sig.parameters[8] === APDE.ErasedParameters
  #= the wrapper calls the function it holds: on other arguments by a dynamic call =#
  local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local f::Function = (k, r, du, a, u, p, t, z, mode, fire, m) -> (calls[] += 1; r[1] = u[1] + k + m; nothing)
  local e = APDE.ErasedLoopResidual(f)
  local r::Vector{Float64} = zeros(1)
  e(2, view(r, 1:1), zeros(1), zeros(1), [5.0], nothing, 0.0, APDE.NO_CROSSINGS, false, false, 3)
  @test (r[1], calls[]) == (10.0, 1)
end
