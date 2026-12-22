#= Author: John Tinnerholm

   An algebraic loop with several solutions, the run on one of them until it ends: a Schmitt trigger as in MSL's
   OpAmps.Multivibrator, whose output changes sign where its solution branch ends, at c = -7.499 and 7.499. A stage of a rejected
   step past the end left the loop's guess on the other branch, and the output changed at 6.3 to 7.3
   (`_rootsAfterRejection!`). The event search did the same with the step's end: a when on such an output fired up to a step
   away, or never (`_searchFrom!`, `_ontoCrossedBranch!`). =#
using Test
import OMBackend
import OMFrontend

const _LOOP_BRANCH_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package LoopBranches
    model Multivibrator
      parameter Real tau = 0.05 / log(3);
      parameter Real gain = 15000;
      Real c(start = 1, fixed = true);
      Real v(start = -15);
      Real out(start = -15);
    equation
      v = out / 2 - c;
      out = noEvent(if gain * v > 15 then 15 else if gain * v < -15 then -15 else gain * v);
      der(c) = (out - c) / tau;
    end Multivibrator;

    model Trigger "x = 10 sin(t); no derivative reads the trigger, a when does"
      parameter Real gain = 15000;
      Real x(start = 0, fixed = true);
      Real w(start = 10, fixed = true);
      Real v(start = -15);
      Real out(start = -15);
      discrete Real at(start = -1, fixed = true);
      Integer n(start = 0, fixed = true);
    equation
      der(x) = w;
      der(w) = -x;
      v = out / 2 - x;
      out = noEvent(if gain * v > 15 then 15 else if gain * v < -15 then -15 else gain * v);
      when {out > 0, out < 0} then
        at = time;
        n = pre(n) + 1;
      end when;
    end Trigger;
  end LoopBranches;"""

@testset "A loop's solution branch followed to its end" begin
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches.Multivibrator", OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("LoopBranches.Multivibrator")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local tau::Float64 = 0.05 / log(3)
  #= the output's sign changes: from c = 1 to -7.499 towards -15, then between 7.499 and -7.499 =#
  local first_::Float64 = tau * log(16 / 7.501)
  local period::Float64 = tau * log(22.499 / 7.501)
  for (solver, reltol) in ((nothing, 1e-6), (nothing, 1e-8), (OMBackend.CodeGeneration.ArrayPreserveDE.manyGroupsSolver(), 1e-6))
    local kw = solver === nothing ? (;) : (; solver)
    local sol = OMBackend.simulate(name; tspan = (0.0, 0.5), reltol, kw...)
    @test string(sol.retcode) == "Success"
    local (c, out) = (OMBackend.variableValues(sol, "c"), OMBackend.variableValues(sol, "out"))
    @test maximum(abs, c[2:end]) < 7.51
    local changes::Vector{Float64} = [sol.t[k] for k in 2:length(out) if sign(out[k]) != sign(out[k - 1])]
    @test length(changes) == 10
    @test changes ≈ [first_ + k * period for k in 0:9] atol = 1e-4
  end
end

@testset "An event where a loop's solution branch ends" begin
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches.Trigger", OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("LoopBranches.Trigger")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  #= the output rises where x falls through -7.499, and falls where it rises through 7.499 =#
  local edges::Vector{Float64} = [k * pi + asin(0.7499) for k in 1:3]
  for reltol in (1e-4, 1e-6, 1e-8)
    local sol = OMBackend.simulate(name; tspan = (0.0, 12.0), reltol)
    local (at, n) = (OMBackend.variableValues(sol, "at"), OMBackend.variableValues(sol, "n"))
    @test n[end] == 3
    @test unique(at)[2:end] ≈ edges atol = 1e-4
  end
end
