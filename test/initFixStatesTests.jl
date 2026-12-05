#= An underdetermined initialization completed as OpenModelica and Dymola complete it (DAEInitSolve, phase 1b,
   OMBACKEND_INIT_FIX_STATES): the unfixed states the equations leave free, chosen by a matching, at their start
   values, the remainder solved. The least-squares phase 2 moved every state (x + y = 5 from x = 1, y = 2 ended at
   x = 2, y = 3). Models/InitFixStates.mo; the values are OpenModelica 1.27.1's ("Assuming fixed start value for
   the following 1 variables: x"). =#
using Test
import OMBackend
import OMFrontend

@testset "Underdetermined initialization: states fixed at their start values" begin
  local CG = OMBackend.CodeGeneration
  #= the matching: the artificial rows take the first states; a row needing a state moves them on =#
  @test CG._initStatesToFix([[1, 2]], 2, [1, 2]) == [1]
  @test CG._initStatesToFix([[1]], 2, [1, 2]) == [2]
  @test CG._initStatesToFix([[1, 3]], 3, [1, 2]) == [1, 2]
  @test CG._initStatesToFix([[1, 2]], 3, [1, 2]) === nothing       # z read by no row: never fixed
  @test CG._initStatesToFix([[1], [2]], 2, [1, 2]) == Int[]
  @test CG._maximumMatching([[1, 2], [1], [2, 3]], 3) == [2, 1, 3]
  local file = joinpath(@__DIR__, "Models", "InitFixStates.mo")
  local scode = OMFrontend.translateToSCode(OMFrontend.parseFile(file))
  for (model, expected) in (("PartlyFixed", ("x" => 1.0, "y" => 4.0)), ("WithAlgebraic", ("x" => 1.0, "y" => 1.5, "z" => 4.0)))
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("InitFixStates." * model, scode)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
    local sol = OMBackend.simulate(OMBackend.canonicalName("InitFixStates." * model); tspan = (0.0, 1.0))
    @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
    for (name, value) in expected
      @test OMBackend.variableValues(sol, name)[1] ≈ value atol = 1e-8
    end
  end
end

#= A variable whose derivative MTK finds zero (a volume's mass fraction without flows) is observed as `x ~ x#0`, `x#0`
   a parameter. It was 0, not x's fixed start: a room's Xi = 0.01 could not hold, and the room fell back (Buildings
   OnlyExteriorWallWithWindow) or ran on dry air. =#
@testset "The parameter x#0 of a variable with a zero derivative: x's initial value" begin
  local CG = OMBackend.CodeGeneration
  local S = CG.Symbolics
  local v = (n::String) -> S.variable(Symbol(n))
  local par = (n::String) -> CG.ModelingToolkit.toparam(v(n))
  local p = [0.0, 5.0, 0.0, 0.0, -1.0]
  #= a fixed start over a start; one reading a parameter; a guess; one that cannot be evaluated left as it is =#
  CG._setStartValueParameters!(p, [v("Xi#0"), v("m"), v("y#0"), v("z#0"), v("w#0")],
                               [v("Xi") => 0.02, v("z") => par("k"), v("w") => par("u")], Dict(v("Xi") => 0.01),
                               Dict(v("y") => 2.5), Dict{String, Float64}("k" => 3.0))
  @test p == [0.01, 5.0, 2.5, 3.0, -1.0]
  #= only where x is x#0 itself: in `q ~ v#0 t + q#0` q#0 is q's value at t = 0 =#
  local q = [0.0, 0.0]
  CG._setStartValueParameters!(q, [v("Xi#0"), v("q#0")], [v("Xi") => 0.01, v("q") => 4.0], nothing, nothing,
                               Dict{String, Float64}();
                               observedEquations = [v("Xi") ~ v("Xi#0"), v("q") ~ v("v#0") * v("t") + v("q#0")])
  @test q == [0.01, 0.0]
end
