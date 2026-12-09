#= `+` of Strings in a function (Models/StringConcatenation.mo) is Julia's `*`. The generated code had `+`, which
   Julia does not define for two Strings: MetaModelica.jl does, so the code ran where OMFrontend.jl is loaded (this
   suite) and was a MethodError for a model of another frontend (OMCompiler.jl: MSL's readRealParameterModel,
   Fluid's PumpingSystem). So the test reads the generated code, not only the value. =#
using Test
import OMBackend
import OMFrontend

@testset "String concatenation" begin
  local SC = OMBackend.SimCode
  local s = SC.EXP_CREF(SC.SimCref(:s), SC.TYPE_STRING())
  local x = SC.EXP_CREF(SC.SimCref(:x), SC.TYPE_REAL())
  local add(a, b) = SC.BINARY(a, SC.OP_ADD, b)
  #= a sum of Strings: ladders of both nestings, a tree =#
  @test SC.isStringAddition(add(s, SC.SCONST("c")))
  @test SC.isStringAddition(add(add(s, SC.SCONST("c")), s)) && SC.isStringAddition(add(s, add(SC.SCONST("c"), s)))
  @test SC.isStringAddition(add(add(s, s), add(s, s)))
  @test !SC.isStringAddition(add(x, SC.RCONST(1.0))) && !SC.isStringAddition(add(add(x, x), x))
  @test !SC.isStringAddition(SC.BINARY(x, SC.OP_MUL, x)) && !SC.isStringAddition(add(x, SC.BINARY(x, SC.OP_MUL, x)))
  @test SC.typeOf(add(add(s, SC.SCONST("c")), s)) isa SC.TYPE_STRING && SC.typeOf(add(x, x)) isa SC.TYPE_REAL

  #= s = "ab" + "c" + "ab" and y = u for that value, else -u: der(x) = time =#
  local file = joinpath(@__DIR__, "Models", "StringConcatenation.mo")
  local name = OMBackend.canonicalName("StringConcatenation.M")
  @testset "scalarize = $scalarize" for scalarize::Bool in (false, true)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("StringConcatenation.M",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize)
    @test (name in OMBackend.ARRAY_PRESERVE_DE_MODELS) == !scalarize
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
    @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
    @test OMBackend.variableValues(sol, "x")[end] ≈ 0.5 rtol = 1e-6
  end
  #= the function's code of the scalar code (translated last): no `+` is left in it =#
  local code::String = string(OMBackend.CodeGeneration.COMPILED_BODIES[:StringConcatenation_tag].code)
  @test occursin("*", code) && !occursin("+", code)
end
