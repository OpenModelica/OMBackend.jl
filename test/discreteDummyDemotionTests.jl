#= Unit tests for DiscreteDummyDemotion.planDemotions.

   The demotion pass removes the synthetic `der(d) ~ 0` dummy of a discrete that
   a residual already defines. The heuristic excess-fill must never demote a
   discrete that is only an *input* to an equation (no residual defines it),
   because removing its dummy strands it with no equation (under-determination)
   — the failure mode behind the FlipFlop ExtraVariablesSystemException. =#
using Test
using DataStructures: OrderedSet

isdefined(@__MODULE__, :BackendTestMocks) || include(joinpath(@__DIR__, "BackendTestMocks.jl"))
using .BackendTestMocks

const _CG = OMBackend.CodeGeneration

@testset "DiscreteDummyDemotion.planDemotions" begin
  #= dDef is defined by a residual (`0 ~ dDef - 5`); dInput only appears as an
     input (`0 ~ algY - foo(dInput)`). With excess > 0 the heuristic fill runs;
     it may demote dDef but must leave dInput alone. =#
  local discreteVariables = ["dDef", "dInput"]
  local equations = Expr[ :(0 ~ dDef - 5), :(0 ~ algY - foo(dInput)) ]
  local ifEqComponents = _CG.IfEquationComponent[]
  local sc = BackendTestMocks.mockSimCode()

  local plan = _CG.planDemotions(sc, equations, ifEqComponents,
                                 discreteVariables, 0, 0)

  @testset "input-only discrete is not demoted" begin
    @test !("dInput" in plan.toDemote)
  end

  @testset "residual-defined discrete may be demoted" begin
    @test "dDef" in plan.toDemote
  end

  @testset "_residualDefinedDiscretes detects only defined discretes" begin
    local defined = _CG._residualDefinedDiscretes(equations,
                                                  OrderedSet{String}(discreteVariables))
    @test "dDef" in defined
    @test !("dInput" in defined)
  end

  @testset "a discrete set to a parameter is demoted" begin
    #= Buildings' LimPID with reset = None: `0 ~ con1_k - trigger`, `k` a parameter (DHC FlowDistributionPumpControl:
       its dummy over-determined the system by one per controller) =#
    local scp = BackendTestMocks.mockSimCode([BackendTestMocks.simVar("k", OMBackend.SimCode.PARAMETER(nothing))])
    #= counted balanced (one algebraic): the excess heuristic does not run, only the definitional match demotes =#
    local p = _CG.planDemotions(scp, Expr[:(0 ~ k - trig)], _CG.IfEquationComponent[], ["trig"], 0, 1)
    @test "trig" in p.toDemote
  end
end
