#= Author: John Tinnerholm

   The array code's event condition of a model with when-equations (ArrayPreserveDE: `crossings!` with the
   when-conditions, `ArrayModelCode.whenCrossings`): at each point of a step it computes the rows its relations,
   when-conditions and discrete values need (`_conditionRows`), not all the equations (MSL IMC_YD: 40000 evaluations
   of 634 algebraic values a run, 1.6 us each, now 0.1 us; its solve 294 -> 130 ms. BatchPlant_StandardWater's
   condition 296 -> 72 us). The events and the values are those of the condition from all the equations
   (OMBACKEND_WHEN_CONDITION_ROWS off). =#
using Test
import OMBackend
import OMFrontend

@testset "Event condition of a model with when-equations: the rows it needs" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package WhenConditionRows
      function slow
        input Real x;
        output Real y = x;
      algorithm
        for i in 1:3 loop
          y := y + sin(x) / 3;
        end for;
      end slow;
      model M
        Real x(start = 1, fixed = true);
        Real v "read by a when-condition";
        Real w "read by no condition";
        Boolean b "a discrete value of a relation";
        Boolean c "a discrete value without an event of its own";
        discrete Real n(start = 0, fixed = true);
        discrete Real m(start = 0, fixed = true);
        discrete Real tv(start = 0, fixed = true);
      equation
        der(x) = -x;
        v = 2 * x;
        w = slow(x);
        b = x < 0.25;
        c = noEvent(x < 0.75);
        when v < 1 then
          n = pre(n) + 1;
          tv = time;
        end when;
        when b then
          m = pre(m) + 2;
        end when;
      end M;
    end WhenConditionRows;"""
  local name::String = OMBackend.canonicalName("WhenConditionRows.M")
  #= the calls of `slow` in the generated function `fn` =#
  local slowCalls = (code::Expr, fn::Symbol) -> begin
    local n::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local walk!(x::Any, inside::Bool)::Nothing = begin
      x isa Expr || return nothing
      (x.head === :function && x.args[1] isa Expr && x.args[1].head === :call) && (inside = x.args[1].args[1] === fn)
      (inside && x.head === :call && x.args[1] === :WhenConditionRows_slow) && (n[] += 1)
      foreach(a::Any -> walk!(a, inside), x.args)
      return nothing
    end
    walk!(code, false)
    n[]
  end
  #= the assignments in the generated function `fn` to elements of `p.<field>` =#
  local writesOf = (code::Expr, fn::Symbol, field::Symbol) -> begin
    local n::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local walk!(x::Any, inside::Bool)::Nothing = begin
      x isa Expr || return nothing
      (x.head === :function && x.args[1] isa Expr && x.args[1].head === :call) && (inside = x.args[1].args[1] === fn)
      (inside && x.head === :(=) && x.args[1] isa Expr && x.args[1].head === :ref &&
       x.args[1].args[1] == :(p.$field)) && (n[] += 1)
      foreach(a::Any -> walk!(a, inside), x.args)
      return nothing
    end
    walk!(code, false)
    n[]
  end
  local run = (on::Bool) -> withenv("OMBACKEND_WHEN_CONDITION_ROWS" => string(on)) do
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("WhenConditionRows.M", OMFrontend.translateToSCode(program); scalarize = false)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
    try
      @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
      local code::Expr = OMBackend.getCompiledModelArrayPreserveDE(name)
      local sol = OMBackend.simulate(name; tspan = (0.0, 2.0), reltol = 1e-8, abstol = 1e-10, overwriteCache = true)
      @test sol.prob.p.code.whenCrossings == on
      @test !sol.prob.p.code.crossingsOnly
      #= w = slow(x) is in equations!, and in the condition only where that evaluates all the equations =#
      @test slowCalls(code, :equations!) == 1
      @test slowCalls(code, :crossings!) == 0
      #= crossings! with the when-conditions, as whens! has them (the two when-equations' and the lifted clusters'
         of b and c: six elements); none without =#
      @test writesOf(code, :whens!, :wnew) == 6
      @test writesOf(code, :crossings!, :wnew) == (on ? 6 : 0)
      #= the check after a step (`relationsChanged`, with crossings! too): a relation with another value than the
         stored one is found (x = 1 against x = 0.1: `x < 0.25` and `v < 1` differ), the discrete values stay =#
      local G::Module = OMBackend.CodeGeneration.ArrayPreserveDE
      local integ = G.DiffEqBase.init(sol.prob, OMBackend.defaultSolver())
      local discrete::Vector{Float64} = copy(integ.p.d)
      #= the model's module is newer than this function's world =#
      @test Base.invokelatest(G.relationsChanged, [1.0], 0.0, integ) != Base.invokelatest(G.relationsChanged, [0.1], 0.0, integ)
      @test integ.p.d == discrete
      (sol.t, [copy(u) for u in sol.u], [OMBackend.variableValues(sol, v)[end] for v in ("n", "m", "tv", "w", "v")])
    finally
      OMBackend.forgetModel(name)
    end
  end
  local (tOn, uOn, endOn) = run(true)
  local (tOff, uOff, endOff) = run(false)
  #= v < 1 at x = 0.5 (t = log 2), b at x = 0.25 (t = log 4) =#
  @test endOn[1] == 1.0 && endOn[2] == 2.0
  @test isapprox(endOn[3], log(2.0); atol = 1e-6)
  @test isapprox(endOn[4], exp(-2.0) + sin(exp(-2.0)); rtol = 1e-6)
  #= no algebraic loop in the model: the same steps and values to the bit =#
  @test tOn == tOff
  @test uOn == uOff
  @test endOn == endOff
end
