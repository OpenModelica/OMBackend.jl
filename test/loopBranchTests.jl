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

    model Checked "and an assert that reads the loop, and a reinit()"
      extends Relation;
      Real q(start = 0, fixed = true);
    equation
      der(q) = 1;
      when q > 0.003 then
        reinit(q, 0);
      end when;
      assert(out < 100, "the output is limited");
    end Checked;

    model OneBranch "one solution, from 0 to 9.7 without a jump"
      Real y;
      Real x(start = 0, fixed = true);
      Integer n(start = 0, fixed = true);
    equation
      y + y^3 / 10 = 100 * time;
      der(x) = y;
      when y > 5 then
        n = pre(n) + 1;
      end when;
    end OneBranch;

    model Trigger "x = 10 sin(t); no derivative reads the trigger, a when does"
      parameter Real gain = 15000;
      parameter Real limit = 15;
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
      out = noEvent(if gain * v > limit then limit else if gain * v < -limit then -limit else gain * v);
      when {out > 0, out < 0} then
        at = time;
        n = pre(n) + 1;
      end when;
    end Trigger;

    model SmallTrigger "a hundredth of its size, below the unknowns' nominal value 1"
      extends Trigger(limit = 0.15, w(start = 0.1), v(start = -0.15), out(start = -0.15));
    end SmallTrigger;

    model NearBranches "its branches 3e-4 of the output's size apart"
      parameter Real tau = 0.05 / log(3);
      parameter Real gain = 15000;
      parameter Real level = 1e5;
      Real c(start = 1, fixed = true);
      Real v(start = -15);
      Real raised(start = 1e5 - 15);
      Real out;
    equation
      out = raised - level;
      v = out / 2 - c;
      raised = level + noEvent(if gain * v > 15 then 15 else if gain * v < -15 then -15 else gain * v);
      der(c) = (out - c) / tau;
    end NearBranches;

    model Relation "the Multivibrator with a relation of its state and a time event, neither reading the loop"
      extends Multivibrator;
      Integer n(start = 0, fixed = true);
      Integer k(start = 0, fixed = true);
    equation
      when c > 5 then
        n = pre(n) + 1;
      end when;
      when time > 0.45 then
        k = 1;
      end when;
    end Relation;
  end LoopBranches;"""

@testset "A loop's solution branch followed to its end: $(model)" for model in ("Multivibrator", "NearBranches")
  #= NearBranches: the other branch taken for the run's own, moved a little (`SAME_ROOT`), its output changed up to 0.02 s early =#
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches." * model, OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("LoopBranches." * model)
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local tau::Float64 = 0.05 / log(3)
  #= the output's sign changes: from c = 1 to -7.499 towards -15, then between 7.499 and -7.499 =#
  local first_::Float64 = tau * log(16 / 7.501)
  local period::Float64 = tau * log(22.499 / 7.501)
  local runs::Vector{Tuple{Any, Float64}} = Tuple{Any, Float64}[(nothing, 1e-6), (nothing, 1e-8)]
  #= a BDF method goes on at another time than the run's roots, where a near branch is not told from the own one moved (`OTHER_ROOT`) =#
  model == "NearBranches" || push!(runs, (OMBackend.CodeGeneration.ArrayPreserveDE.manyGroupsSolver(), 1e-6))
  for (solver, reltol) in runs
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

@testset "Events that do not read a loop with several solutions" begin
  #= the search put the loop back on the branch of the step's start, and nothing after it solved the loop again: at the event of
     c > 5 the output stayed where its branch had ended, and the steps fell to the least. An assert's check solves it before the
     step's end does =#
  local size_ = OMBackend.SimCode.Domains.NEWTON_BLOCK_SIZE
  local before::Int = size_[]
  local tau::Float64 = 0.05 / log(3)
  local times::Vector{Float64} = [tau * log(16 / 7.501) + k * tau * log(22.499 / 7.501) for k in 0:9]
  for (model, blockSize) in (("Relation", before), ("Relation", 1), ("Checked", before)), reltol in (1e-4, 1e-8)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches." * model, OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                        scalarize = false)
    size_[] = blockSize
    try
      OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
      local name::String = OMBackend.canonicalName("LoopBranches." * model)
      @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
      local sol = OMBackend.simulate(name; tspan = (0.0, 0.5), reltol)
      #= the loop as a block of its own (`BlockSolver`), else in a family of loops =#
      @test length(sol.prob.p.blocks) == (blockSize == 1 ? 1 : 0)
      @test string(sol.retcode) == "Success"
      #= read at every step, those a branch ends in too =#
      local (out, n, k) = (OMBackend.variableValues(sol, v) for v in ("out", "n", "k"))
      @test [sol.t[i] for i in 2:length(out) if sign(out[i]) != sign(out[i - 1])] ≈ times atol = 1e-3
      #= c rises through 5 between each change to 15 and the next =#
      @test (n[end], k[end]) == (5, 1)
    finally
      size_[] = before
    end
    OMBackend.forgetModel("LoopBranches." * model)
  end
end

@testset "A loop that stays on its branch keeps no other root" begin
  #= a root of 0 or one twice the last: a step's change, not another branch. Each root kept costs evaluations at every event =#
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches.OneBranch", OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("LoopBranches.OneBranch")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "n")[end] == 1
  @test !isempty(sol.prob.p.loops)
  @test !OMBackend.CodeGeneration.ArrayPreserveDE._hasPastRoots(sol.prob.p)
end

@testset "An event where a loop's solution branch ends: $(model)" for model in ("Trigger", "SmallTrigger")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("LoopBranches." * model, OMFrontend.translateToSCode(_LOOP_BRANCH_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("LoopBranches." * model)
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
  #= the output rises where x falls through -7.499, and falls where it rises through 7.499 =#
  local edges::Vector{Float64} = [k * pi + asin(0.7499) for k in 1:3]
  for reltol in (1e-4, 1e-6, 1e-8)
    local sol = OMBackend.simulate(name; tspan = (0.0, 12.0), reltol)
    local (at, n) = (OMBackend.variableValues(sol, "at"), OMBackend.variableValues(sol, "n"))
    @test n[end] == 3
    @test unique(at)[2:end] ≈ edges atol = 1e-3
  end
end
