#= Author: John Tinnerholm

   Algorithm sections as a whole at each pass of an event's iteration (MLS 11.1.2), as PNlib's Petri nets need them: a
   variable a section assigns in a when-statement and outside it, two changes of an input in a row, a when's body with loops
   whose bounds are known at the run only; Boolean arrays combined element by element. The values are omc's. =#
using Test
import OMBackend
import OMFrontend

const _SECTION_PASSES_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package SectionPasses
    model Pulse "v and k have the when's values in the pass in which c rises"
      Boolean c = sin(20 * time) > 0;
      Boolean v;
      Boolean w;
      Integer k;
      Integer n(start = 0, fixed = true);
      Integer m(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    algorithm
      v := false;
      k := 0;
      when c then
        v := true;
        k := k + 3;
      end when;
      w := v;
    equation
      der(x) = n;
      when pre(k) > 0 then
        n = pre(n) + pre(k);
      end when;
      when w then
        m = pre(m) + 1;
      end when;
    end Pulse;

    model Transition "fires each second and starts itself again: its pulse rises and falls in one event"
      Boolean active;
      Boolean passed(start = false, fixed = true);
      discrete Real at(start = 0, fixed = true);
      Integer n(start = 0, fixed = true);
      Boolean v;
      Boolean w;
      Integer k;
      Real x(start = 0, fixed = true);
    algorithm
      v := false;
      when passed then
        v := true;
      end when;
      w := v;
    algorithm
      k := 0;
      if w then
        k := k + 1;
      end if;
    equation
      active = not pre(passed);
      when active then
        at = time + 1;
      end when;
      passed = active and time >= at;
      when pre(k) > 0 then
        n = pre(n) + pre(k);
      end when;
      der(x) = n;
    end Transition;

    model Chosen "the indices of the true entries, up to their number; the number and its use known at the run"
      parameter Integer weight[4] = {4, 3, 2, 1};
      Boolean on[4] = {time > 0.15, time > 0.45, true, time > 0.25};
      Boolean tick = sin(20 * time) > 0;
      Integer found[4](each start = 0, each fixed = true);
      Integer count(start = 0, fixed = true);
      Integer total(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    protected
      Integer j(start = 0, fixed = true);
    algorithm
      when tick then
        count := 0;
        found := fill(0, 4);
        for i in 1:4 loop
          if on[i] then
            count := count + 1;
            found[count] := i;
          end if;
        end for;
        total := pre(total);
        for i in 1:count loop
          total := total + weight[found[i]];
        end for;
        j := count;
        while j > 0 loop
          total := total + 10;
          j := j - 2;
        end while;
      end when;
    equation
      der(x) = total;
    end Chosen;

    function number
      input Boolean v[:];
      output Integer n;
    algorithm
      n := 0;
      for i in 1:size(v, 1) loop
        if v[i] then
          n := n + 1;
        end if;
      end for;
    end number;

    model Empty "a section of one assignment, its variable read by an equation"
      Integer none;
      Boolean some;
      Integer n(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    algorithm
      none := 0;
    equation
      some = pre(none) > 0;
      when sin(20 * time) > 0 then
        n = pre(n) + 1 - none;
      end when;
      der(x) = n;
    end Empty;
  end SectionPasses;
"""

"The model `name` of the package, its arrays kept, simulated to `stop`."
function _sectionRun(name::String, stop::Float64)
  local model::String = _translateProgram(_SECTION_PASSES_MODELS, "SectionPasses." * name; scalarized = false)
  @test _arrayPathTaken(model)
  local sol = OMBackend.simulate(model; tspan = (0.0, stop), reltol = 1e-8)
  @test string(sol.retcode) == "Success"
  return sol
end

@testset "A variable assigned in a when-statement and outside it" begin
  local sol = _sectionRun("Pulse", 1.0)
  @test _values(sol, ["n", "m", "k", "v"]) == [12, 4, 0, 0]
end

@testset "Two changes of an input in one event" begin
  local sol = _sectionRun("Transition", 5.5)
  @test _values(sol, ["n", "k", "w"]) == [5, 0, 0]
  #= 1 + 2 + 3 + 4 s and 5 for the last half =#
  @test _values(sol, ["x"])[1] ≈ 12.5 rtol = 1e-6
end

#= ticks after 0, pi/10, 2 pi/10, 3 pi/10: on {3}, {1, 3, 4}, {1, 2, 3, 4} twice: weights 2, 7, 10, 10 and 10 for each
   second entry =#
@testset "A when's body with bounds of its loops known at the run" begin
  local sol = _sectionRun("Chosen", 1.0)
  @test _values(sol, ["count", "total"]) == [4, (2 + 10) + (7 + 20) + 2 * (10 + 20)]
  @test _values(sol, ["found[1]", "found[2]", "found[3]", "found[4]"]) == [1, 2, 3, 4]
end

@testset "A section's one assignment is its variable's equation" begin
  local sol = _sectionRun("Empty", 1.0)
  @test _values(sol, ["n", "none", "some"]) == [4, 0, 0]
end

@testset "Logical operations of Boolean arrays" begin
  local I = OMBackend.OMJLIR
  local S = OMBackend.SimCode
  local B::I.ModelicaType = I.T_ARRAY(I.T_BOOLEAN(), I.Dimension[I.DIM_SIZE(2)])
  local a::I.Expression = I.CREF(I.ComponentRef(:a, B), B)
  @test I.typeOf(I.LUNARY(I.NOT, a)) === I.typeOf(a)
  @test I.typeOf(I.LBINARY(a, I.AND, I.LUNARY(I.NOT, a))) === I.typeOf(a)
  #= in a function's body: arrays of Bool, not BitArrays =#
  local ty::S.SType = S.TYPE_ARRAY(S.TYPE_BOOL(), Int[3])
  local vector(xs::Vector{Bool}) = S.ARRAY_EXP(ty, true, S.Exp[S.BCONST(x) for x in xs])
  local value(e::S.Exp) = Core.eval(Main, OMBackend.CodeGeneration.AlgorithmicCodeGeneration.expToJuliaExpAlg(e))
  local (p, q) = (vector([true, true, false]), vector([true, false, false]))
  @test value(S.LBINARY(p, S.OP_AND, S.LUNARY(S.OP_NOT, q)))::Vector{Bool} == [false, true, false]
  @test value(S.LBINARY(q, S.OP_OR, S.LUNARY(S.OP_NOT, p)))::Vector{Bool} == [true, false, true]
  @test I.typeOf(I.LBINARY(I.BOOLEAN(true), I.OR, I.BOOLEAN(false))) isa I.T_BOOLEAN
end
