#= A pure alias of two held discretes, both read in when conditions (MSL RadioButtonSource's reset inputs): the demotion
   makes one algebraic, and the relay elimination does not keep that one as the representative when no other equation
   reads it (eliminateIfEqRelays' `avoid`). It kept it, it then had no equation, and `pre(shut.reset[2]) = false` read
   no variable of the system (MSL ControlledTanks, Fluid and StateGraph). omc 1.27.1's values.
   Models/DiscreteAliases.mo. =#
using Test
import OMBackend
import OMFrontend

@testset "Aliases of held discretes" begin
  local file = joinpath(@__DIR__, "Models", "DiscreteAliases.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("DiscreteAliases.Three", OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("DiscreteAliases.Three"); tspan = (0.0, 4.0))
  @test string(sol.retcode) == "Success"
  @test [sol(t; idxs = v) for (v, t) in ((:start_on, 1.5), (:start_on, 2.5), (:stop_on, 2.5), (:stop_on, 3.5), (:shut_on, 3.5), (:start_on, 3.5))] ==
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
  #= A component an equation pins to a constant (`0 ~ b - false`: MSL StateGraphRoot's suspend through its ports)
     takes its demoted member as representative, whatever preferKeep's order: a held one kept its dummy der equation,
     one equation too many (Buildings StageIndex with the arrays kept, ExtraEquationsSystemException). =#
  local CG = OMBackend.CodeGeneration
  local (_, alias) = CG.eliminateIfEqRelays(Expr[:(0 ~ b - a), :(0 ~ b - c), :(0 ~ b - false)];
                                            preferKeep = CG.OrderedSet([:a, :b, :c]), avoid = Set([:b]))
  @test alias == Dict(:a => :b, :c => :b)
end

#= Two alias equations of opposite signs, `a + b = 0` and `a = b`: both were removed as alias equations, one variable
   eliminated, so the system was one equation short (ExtraVariablesSystemException). The second says `2 b = 0`. =#
@testset "Aliases of opposite signs" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    model OppositeAliases
      Real x(start = 0.01, fixed = true);
      Real m(start = 2, fixed = true);
      Real a;
      Real b;
    equation
      a + b = 0;
      a = b;
      der(x) = a;
      der(m) = -50 * m * x;
    end OppositeAliases;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("OppositeAliases", OMFrontend.translateToSCode(program))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local name::String = OMBackend.canonicalName("OppositeAliases")
  try
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1.0e-8, abstol = 1.0e-10)
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "m")[end] ≈ 2 * exp(-0.5) rtol = 1.0e-6
    @test OMBackend.variableValues(sol, "a")[end] == 0.0
  finally
    OMBackend.forgetModel(name)
  end
  #= the signs through members not replaced (irreducible): x = y, y = -z, then x = -z holds, x = z contradicts =#
  local SC = OMBackend.SimCode
  local (parent, parity) = (Dict{String, String}(), Dict{String, Bool}())
  @test SC.join!(parent, parity, "x", "y", false) == (true, false)
  @test SC.join!(parent, parity, "y", "z", true) == (true, false)
  @test SC.join!(parent, parity, "x", "z", true) == (false, false)
  @test SC.join!(parent, parity, "x", "z", false) == (false, true)
end
