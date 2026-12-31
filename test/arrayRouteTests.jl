#= Author: John Tinnerholm

   Constructs of the MSL models the array route left to the ModelingToolkit route (2026-12-22), each in a small model:
   on the array route now, with OpenModelica's or analytic values. =#
using Test
import OMBackend
import OMFrontend

const _ARRAY_ROUTE_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package ArrayRoute
    model DelayedLevel "delay() of an algebraic variable that events alone change"
      Integer x(start = 1, fixed = true);
      Real xr;
      Integer y;
      Real z(start = 0, fixed = true);
    equation
      when sample(0.1, 0.25) then
        x = pre(x) + 1;
      end when;
      xr = 2 * pre(x);
      y = integer(delay(xr, 0.01));
      der(z) = y;
    end DelayedLevel;

    model DelayedByTime "a pulse of 0.05 s from 1 on delayed by 1 + 0.5 time: from 4 to 4.1; as an algebraic and as a discrete value"
      Real u, y(start = 0, fixed = true), z(start = 0, fixed = true);
      discrete Real d(start = 0, fixed = true);
    equation
      u = if time > 1 and time < 1.05 then 1 else 0;
      when time > 1 then d = 1; elsewhen time > 1.05 then d = 0; end when;
      der(y) = delay(u, 1 + 0.5 * time, 20);
      der(z) = delay(d, 1 + 0.5 * time, 20);
    end DelayedByTime;

    function steps "an Integer of a Real, without an event"
      input Real u;
      output Integer i;
    algorithm
      i := if u > 0 then 1 else 0;
    end steps;

    model DelayedOfFunction "an Integer that changes without an event, 1 from 3 to 7: y(20) = 4"
      Integer i;
      Real u, y(start = 0, fixed = true), z(start = 0, fixed = true);
    equation
      i = steps((time - 3) * (7 - time));
      u = 2 * i;
      der(y) = delay(u, 0.5) / 2;
      der(z) = delay(i, 0.5);
    end DelayedOfFunction;

    model DelayedSmall "a step of 5e-7 at 1, delayed by 0.5"
      Real u, y(start = 0, fixed = true, nominal = 1e-6);
    equation
      u = if time > 1 then 5e-7 else 0;
      der(y) = delay(u, 0.5);
    end DelayedSmall;

    model CountedInOrder "s is halved after each comparison: n = 1 from s = 1 on (t = 0.46365), 2 from s = 2 on (0.68472)"
      Real s, x(start = 0, fixed = true);
      Integer n;
    algorithm
      s := 5 * sin(time)^2;
      n := 0;
      if s > 1 then s := s / 2; n := n + 1; end if;
      if s > 1 then s := s / 2; n := n + 1; end if;
    equation
      der(x) = n;
    end CountedInOrder;

    model ReadInOrder "a when statement, an if-statement, integer() and an assignment before the section's last value of s"
      Real s(start = 3), x(start = 0, fixed = true);
      discrete Real at(start = 0, fixed = true);
      Integer first, once(start = 0, fixed = true), k;
    algorithm
      first := if s > 2 then 7 else 1;
      s := 5 * sin(time)^2;
      when s > 1 then at := time; end when;
      if s > 1 then once := 1; end if;
      k := integer(s);
      s := s / 10;
    equation
      der(x) = once + 10 * k;
    end ReadInOrder;

    record Pair
      Real a;
      Integer k;
    end Pair;

    function pair
      input Real u;
      output Pair r;
    algorithm
      r.a := u;
      r.k := 2;
    end pair;

    model TicksShared "two ifs on one sample(), the second reads s before it is halved: a = 9, n = 1 x 4 + 10 x 5 at 0.95"
      Real s;
      Integer a(start = 0, fixed = true), n(start = 0, fixed = true);
    algorithm
      s := time;
      if sample(0.1, 0.1) then a := pre(a) + 1; end if;
      if sample(0.1, 0.1) then n := if s > 0.45 then pre(n) + 10 else pre(n) + 1; end if;
      s := s / 2;
    end TicksShared;

    model TickRead "m reads the variable of an if on a sample(): m = 18 at 0.95"
      Integer a(start = 0, fixed = true), m(start = 0, fixed = true);
    algorithm
      if sample(0.1, 0.1) then a := pre(a) + 1; end if;
      m := 2 * a;
    end TickRead;

    record Outer
      Coordinates q;
      Real c;
    end Outer;

    record Coordinates
      Real a;
      Real b;
    end Coordinates;

    model RecordAgain "a record assigned whole twice, then a part of it; y = 5 + 6"
      Outer w;
      Real y;
    algorithm
      w := Outer(Coordinates(1, 2), 3);
      w := Outer(Coordinates(2, 4), 6);
      w.q := Coordinates(5, 1);
      y := w.q.a + w.c;
    end RecordAgain;

    model MixedInOrder "a record with a discrete field, elements exchanged, a while loop, start values of elements; m := n before n := 0"
      Pair r;
      Real s(start = 3), v[2], w[2](start = {3, 4});
      Integer n, k, i, first, m(start = 0, fixed = true), late;
    algorithm
      first := if w[2] > 3.5 then 7 else 1;
      w[2] := time;
      w[1] := 0;
      s := 3 * time;
      r := pair(s);
      n := if s > 1 then 1 else 0;
      s := s / 10;
      v := {time, 2};
      v := {v[2], v[1]};
      k := if v[1] > 1 then 1 else 0;
      i := 0;
      while i < 3 loop
        i := i + 1;
        s := s + 1;
      end while;
      late := if time > 0.2 then 5 else 1;
      when time > 0.5 then m := late; end when;
      late := 0;
    end MixedInOrder;

    model LongInOrder "each value read before the next: s = i (i + 1) / 2 time at n[i]; h halved while above 1"
      parameter Integer N = 60;
      Real s, h, x(start = 0, fixed = true), y(start = 0, fixed = true);
      Integer n[N], k;
    algorithm
      s := 0;
      for i in 1:N loop
        s := s + i * time;
        n[i] := if s > 30 then 1 else 0;
      end for;
      h := 10000 * time;
      k := 0;
      for i in 1:20 loop
        if h > 1 then h := h / 2; k := k + 1; end if;
      end for;
    equation
      der(x) = sum(n);
      der(y) = k;
    end LongInOrder;

    function iterate "the values of LongContinuous in a function"
      input Real t;
      output Real s;
    algorithm
      s := t;
      for i in 1:20 loop
        s := s + 0.1 * sin(s);
      end for;
    end iterate;

    model LongContinuous "no discrete variable: each step reads the value before it twice"
      Real s, x(start = 0, fixed = true), y(start = 0, fixed = true);
    algorithm
      s := time;
      for i in 1:20 loop
        s := s + 0.1 * sin(s);
      end for;
    equation
      der(x) = s;
      der(y) = iterate(time);
    end LongContinuous;

    function sweep "the values of LongSweep in a function"
      input Real t;
      output Real y;
    protected
      Real v[30];
    algorithm
      for i in 1:30 loop
        v[i] := sin(i * t);
      end for;
      for k in 1:5, i in 2:30 loop
        v[i] := 0.5 * v[i] + 0.4 * v[i - 1] * cos(v[i]);
      end for;
      y := v[30];
    end sweep;

    model LongSweep "an array swept five times: the last sweep's elements read each other's last values"
      Real v[30], t, x(start = 0, fixed = true), y(start = 0, fixed = true);
    algorithm
      for i in 1:30 loop
        v[i] := sin(i * t);
      end for;
      for k in 1:5, i in 2:30 loop
        v[i] := 0.5 * v[i] + 0.4 * v[i - 1] * cos(v[i]);
      end for;
    equation
      t = time;
      der(x) = v[30];
      der(y) = sweep(time);
    end LongSweep;

    model LongInLoop "s is given, u solved through the section: its start picks the negative solution"
      Real s, u(start = -2), x(start = 0, fixed = true);
      Integer n;
    algorithm
      s := u;
      for i in 1:4 loop
        s := s + 0.1 * sin(s);
      end for;
      n := if s > 0 then 2 else 1;
      s := s * s + 0.1 * s;
    equation
      s = 4 + time;
      der(x) = u;
    end LongInLoop;

    model LongOfState "s is a state: its start stays 0; r is read before it is assigned; x := {f(x), g(x)}"
      Real s, r(start = 2), y, z, x[2], u = 1 + time;
      Integer n;
    algorithm
      y := r;
      r := u;
      for i in 1:12 loop
        r := r + 0.1 * sin(r);
      end for;
      z := r * r;
      x := {1, time};
      for i in 1:12 loop
        x := {x[2] + 0.1 * sin(x[1]), x[1] * cos(x[2])};
      end for;
      n := if x[1] > 5 then 2 else 1;
    equation
      der(s) = r - z / r + 1 - s;
    end LongOfState;

    model NestedConditions "each condition a Boolean if-expression of the one before: b = true at the end, x = 1"
      Real p(start = 1, fixed = true), x(start = 0, fixed = true);
      Boolean b;
    algorithm
      b := true;
      for i in 1:20 loop
        b := if b then p > -i else not p > -i;
      end for;
    equation
      der(p) = -0.1 * p;
      der(x) = if b then 1 else 0;
    end NestedConditions;

    model ElseIfOfOwn "an if-statement whose branches assign what its conditions read: x = 0.5 + 0.1 * 0.6 + 0.1 * 0.06"
      Real s, x(start = 0, fixed = true);
    algorithm
      s := time;
      if s > 0.4 then
        s := s + 0.1;
      elseif s > 0.2 then
        s := 1.1 * s;
      end if;
    equation
      der(x) = s;
    end ElseIfOfOwn;

    model LongAtEvents "earlier values that change at events: by the when's own d (y = 0.5), by ticks (m = 1 from 0.3), by k in level(r)"
      Real s, r, x(start = 0, fixed = true), z(start = 0, fixed = true);
      discrete Real y(start = 0, fixed = true), d(start = 0, fixed = true);
      Integer n(start = 0, fixed = true), m, k, l;
    algorithm
      s := 0;
      for i in 1:12 loop
        s := s + (time + d) / 12;
      end for;
      when time > 0.5 then
        y := s;
        d := 1;
      end when;
      if sample(0.1, 0.1) then n := pre(n) + 1; end if;
      s := n / 8 + n / 8 + n / 8 + n / 8 + n / 8 + n / 8 + n / 8 + n / 8;
      m := if s > 2.5 then 1 else 0;
      s := 0;
      k := if time > 0.4 then 1 else 0;
      r := 0;
      for i in 1:12 loop
        r := r + (k + 0 * i) / 12;
      end for;
      l := steps(r - 0.5);
      r := 0;
    equation
      der(x) = m;
      der(z) = l;
    end LongAtEvents;

    model SumOfDiscrete "a sum of more terms than are written out, of Integers and of products"
      parameter Integer N = 50;
      Integer n[N];
      Real v[N], x(start = 0, fixed = true), y(start = 0, fixed = true);
    equation
      for i in 1:N loop
        n[i] = if i * time > 25 then 1 else 0;
        v[i] = i * time;
      end for;
      der(x) = sum(n);
      der(y) = sum(v[i] * v[i] for i in 1:N);
    end SumOfDiscrete;

    model PreOfState "pre() at the start by a state, and by another discrete variable"
      Real x(start = 1, fixed = true);
      Boolean b, c, high;
      Integer n(start = 0, fixed = true);
    initial equation
      pre(b) = x > 0.5;
      pre(c) = high;
    equation
      der(x) = -1;
      high = x > 0.5;
      b = if pre(b) then x > 0.2 else x > 0.9 and time > 100;
      c = pre(c) and x > 0.2;
      when not b then n = pre(n) + 1; end when;
    end PreOfState;

    model ArrayByElement "taken by its elements: a derivative of k[i] * x[i]"
      parameter Real k[3] = {0, 2, 3};
      parameter Real c[3] = {1, 1, 1};
      Real x[3], y[3], z[3], q[3];
    equation
      for i in 1:3 loop
        x[i] = sin(i * time);
        y[i] = k[i] * x[i];
        z[i] = der(y[i]);
        q[i] = c[i] * time;
      end for;
    end ArrayByElement;

    model SharedStart "a loop, solved at the translate for the first simulation"
      Real x(start = 1, fixed = true), a, b;
    equation
      a + sin(b) = x;
      b + 0.5 * cos(a) = 2 * x;
      der(x) = -a;
    end SharedStart;

    model EventClocks "a clock whose condition is true at the start ticks there"
      Real x(start = 1, fixed = true);
      Clock early = Clock(x > 0.5 and x < 2 or x > 3);
      Clock late = Clock(x > 1.5);
      Real a, b;
      Integer na(start = 0), nb(start = 0);
    equation
      der(x) = 1;
      when early then
        a = sample(x);
        na = previous(na) + 1;
      end when;
      when late then
        b = sample(x);
        nb = previous(nb) + 1;
      end when;
    end EventClocks;

    model FixedStartClocks "pre() of the condition is true at the initialization: no tick at the start (nb, nc, ne)"
      parameter Boolean off(fixed = true) = true;
      Boolean b(start = true, fixed = true) = time < 0.5 or time > 1;
      Boolean c(start = false, fixed = true) = time > 0.5 and time < 1.5;
      Boolean d(start = false, fixed = true) = time < 0.5;
      Integer nb(start = 0), nc(start = 0), nd(start = 0), ne(start = 0), nf(start = 0);
    equation
      when Clock(b) then
        nb = previous(nb) + 1;
      end when;
      when Clock(not c) then
        nc = previous(nc) + 1;
      end when;
      when Clock(d) then
        nd = previous(nd) + 1;
      end when;
      when Clock(b and not c) then
        ne = previous(ne) + 1;
      end when;
      when Clock(not off or d) then
        nf = previous(nf) + 1;
      end when;
    end FixedStartClocks;

    block FlipFlop "a memory: q set by S, until R; pre(u) fixed by a parameter, under an alias of the definition's v"
      parameter Boolean u0 = true;
      Boolean S, R, q, u, v, y;
    initial equation
      pre(u) = u0;
    equation
      y = pre(u);
      q = not (y or R);
      v = not (S or q);
      v = u;
    end FlipFlop;

    block Ticked "true at the ticks of c"
      input Clock c;
      output Boolean y;
      Boolean s, h, i;
    initial equation
      pre(h) = false;
    equation
      when c then
        i = sample(h);
        s = not i;
      end when;
      h = hold(s);
      y = change(h);
    end Ticked;

    model BothTicked "a clock that ticks when two others have, one of them at the start"
      FlipFlop f[2];
      Ticked reset, t[2];
      Integer count(start = 0);
      Clock both;
    equation
      t[1].c = Clock(time > 0.3);
      t[2].c = Clock(time > -0.1);
      f.S = t.y;
      for i in 1:2 loop
        f[i].R = reset.y;
      end for;
      both = Clock(f[1].q and f[2].q);
      reset.c = both;
      when both then
        count = previous(count) + 1;
      end when;
    end BothTicked;

    function roots
      input Integer n;
      output Real r[1];
      output Real k;
    algorithm
      r[1] := -n;
      k := 2 * n;
    end roots;

    model Filter "elements of an array of which one is differentiated; free parameters from a tuple"
      parameter Real r[1](each fixed = false);
      parameter Real k(fixed = false);
      Real x[2](each start = 0, each fixed = true);
      Real uu[3];
      Real v, w;
    initial equation
      (r, k) = roots(1);
    equation
      uu[1] = 1;
      for i in 1:1 loop
        der(x[i]) = r[i] * (x[i] - uu[i]);
      end for;
      der(x[2]) = k * (uu[2] - x[2]);
      for i in 1:2 loop
        uu[i + 1] = x[i];
      end for;
      v = der(uu[3]);
      w = der(v);
    end Filter;

    model Redundant "four conditions for three states: the ones chosen do not determine y"
      Real x(start = 0);
      Real y(start = 0);
      Real m(start = 0.8, fixed = true);
      Real h1(start = 0, fixed = true);
      Real h2(start = 0, fixed = true);
    initial equation
      y = m + 1;
    equation
      der(x) = -x;
      der(y) = -y;
      der(m) = 0;
      h1 = x;
      h2 = x * (1 + y);
    end Redundant;

    model CrossingAtTimeEvent "a crossing and a time event at t = 1: the interval is 3 there, so no tick"
      Real a = 10 * sin(6.283185307179586 * time);
      Real interval = if time < 1 then 1 else 3;
      discrete Real offset(start = 0, fixed = true);
      Integer n(start = 0, fixed = true);
    equation
      when abs(a - pre(offset)) >= interval then
        offset = a;
        n = pre(n) + 1;
      end when;
    end CrossingAtTimeEvent;

    model PulseEdge "the pulse of MSL's Blocks.Sources: its width a variable of parameters"
      parameter Real period = 1;
      Real width;
      discrete Real start(start = 0, fixed = true);
      Integer count(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    equation
      width = period / 2;
      when time >= (pre(count) + 1) * period then
        count = pre(count) + 1;
        start = time;
      end when;
      der(x) = if time < start + width then 1 else 0;
    end PulseEdge;

    model TwoTimers "a time event a rounding of a million steps away from another"
      discrete Real next(start = 0.01, fixed = true);
      Integer n(start = 0, fixed = true);
      Integer k(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
      when time >= pre(next) then
        next = pre(next) + 0.01;
        k = pre(k) + 1;
      end when;
      when time >= 3 then
        n = pre(n) + 1;
      end when;
    end TwoTimers;

    model SmallTimes "two time events 5e-15 s apart"
      Integer n(start = 0, fixed = true);
      Integer k(start = 0, fixed = true);
      Real x(start = 0, fixed = true);
    equation
      der(x) = 1;
      when time >= 1e-12 then
        k = pre(k) + 1;
      end when;
      when time >= 1.005e-12 then
        n = pre(n) + 1;
      end when;
    end SmallTimes;

    model ShadowedIterator "the sum's iterator has the name of the array's"
      Real x[3] = {1, 2, 3} * (1 + time);
      Real y[2];
      Real z(start = 0, fixed = true);
    equation
      y = {i * sum(x[i] for i in 1:3) for i in 1:2};
      der(z) = y[2];
    end ShadowedIterator;

    model ParameterElements "elements of a matrix, an Integer and a Boolean parameter, in and out of loops"
      parameter Real A[2, 3] = {{1, 2, 3}, {4, 5, 6}};
      parameter Real B[3, 2] = {{1, 2}, {3, 4}, {5, 6}};
      parameter Integer k[3] = {3, 1, 2};
      parameter Boolean on[2] = {true, false};
      Real x[3](each start = 0, each fixed = true);
      Real y[2];
      Real c;
      Integer j(start = 1, fixed = true);
    equation
      for i in 1:3 loop
        der(x[i]) = A[1, i] + 10 * A[2, 4 - i] + 100 * B[i, 2] + 1000 * k[i];
      end for;
      y[1] = A[2, 3] * time + (if on[1] then B[3, 1] else 0);
      y[2] = A[1, 2] * time + (if on[2] then B[2, 1] else 0);
      c = A[2, j];
      when time > 0.5 then
        j = 3;
      end when;
    end ParameterElements;

    model FailedHomotopy "no solution of the simplified equation: q from its start value, not from where that solve ended"
      parameter Real q(start = 1, fixed = false);
      Real x(start = 0, fixed = true);
    initial equation
      homotopy(actual = q^2 - 4, simplified = q^2 + 1) = 0;
    equation
      der(x) = q;
    end FailedHomotopy;

    model Logistic "two steady states: the one the solve from the start value finds"
      Real x(start = 0.4);
    initial equation
      der(x) = 0;
    equation
      der(x) = x * (1 - x);
    end Logistic;
  end ArrayRoute;"""

"`ArrayRoute.name` translated with its arrays kept: its canonical name, whether it took the array route."
function _arrayRoute(name::String)::Tuple{String, Bool}
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ArrayRoute." * name, OMFrontend.translateToSCode(_ARRAY_ROUTE_MODELS);
                                                      scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local canonical::String = OMBackend.canonicalName("ArrayRoute." * name)
  return (canonical, canonical in OMBackend.ARRAY_PRESERVE_DE_MODELS)
end

"The values of `names` at the end of a run of `model` to `t`."
_endValues(model::String, names::Vector{String}, t::Float64)::Vector{Float64} =
  let sol = OMBackend.simulate(model; tspan = (0.0, t), reltol = 1e-8)
    Float64[OMBackend.variableValues(sol, n)[end] for n in names]
  end

@testset "Constructs on the array route" begin
  local e::Function = t -> exp(-t)
  #= model => the variables, their values at the times =#
  local cases::Vector{Tuple{String, Vector{String}, Vector{Pair{Float64, Vector{Float64}}}}} =
    [("EventClocks", ["na", "a", "nb", "b"], [0.2 => [1, 1, 0, 0], 1.5 => [1, 1, 1, 1.5], 2.5 => [2, 3, 1, 1.5]]),
     ("FixedStartClocks", ["nb", "nc", "nd", "ne", "nf"],
      [0.2 => [0, 0, 1, 0, 1], 1.2 => [1, 0, 1, 0, 1], 1.7 => [1, 1, 1, 1, 1]]),
     ("BothTicked", ["count"], [0.2 => [0], 0.5 => [1]]),
     #= x1 = 1 - e^-t, x2 = (1 - e^-t)^2 =#
     ("Filter", ["v", "w"], [0.5 => [2e(0.5) - 2e(1), -2e(0.5) + 4e(1)]]),
     ("Redundant", ["x", "y", "m"], [0.5 => [0, 1.8e(0.5), 0.8]]),
     ("CrossingAtTimeEvent", ["n"], [0.99 => [35], 1.01 => [35], 1.2 => [38]]),
     ("TwoTimers", ["n", "k"], [2.995 => [0, 299], 3.005 => [1, 300]]),
     ("SmallTimes", ["n", "k"], [0.5 => [1, 1]]),
     ("ShadowedIterator", ["y[1]", "y[2]", "z"], [1.0 => [12, 24, 18]]),
     #= der(x) = {1, 2, 3} + 10 {6, 5, 4} + 100 {2, 4, 6} + 1000 {3, 1, 2} =#
     ("ParameterElements", ["x[1]", "x[2]", "x[3]", "y[1]", "y[2]", "c"],
      [0.25 => [815.25, 363, 660.75, 6.5, 0.5, 4], 1.0 => [3261, 1452, 2643, 11, 2, 6]]),
     ("FailedHomotopy", ["x"], [0.5 => [1]]),
     ("Logistic", ["x"], [0.5 => [0]])]
  @testset "$(name)" for (name, variables, values) in cases
    local (model::String, arrays::Bool) = _arrayRoute(name)
    @test arrays
    arrays || continue
    for (t, expected) in values
      @test _endValues(model, variables, t) ≈ expected atol = 1e-5
    end
  end
end

@testset "Array parameters in the flat vector; the module as evaluated" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  local places = AG.ParameterPlaces(:P_A => (10, [2, 3]))
  local values::Vector{Float64} = collect(1.0:20.0)
  local A = reshape(view(values, 11:16), 2, 3)
  for i in 1:2, j in 1:3
    @test values[AG._flatParameters(:(P_A[$i, $j]), places).args[2]] == A[i, j]
  end
  @test string(AG._flatParameters(:(P_A[2, 1 + _k]), places)) == "p.values[12 + 2_k]"
  #= a subscript computed from values, or a whole array, through the local =#
  @test AG._flatParameters(:(P_A[1, round(Int, p.d[2])]), places) == :(P_A[1, round(Int, p.d[2])])
  @test AG._flatParameters(:(f(P_A)), places) == :(f(P_A))

  local (model::String, _) = _arrayRoute("ParameterElements")
  local kept::String = string(OMBackend.getCompiledModelArrayPreserveDE(model))
  @test occursin("p.values[", kept) && !occursin("_put!", kept)
  local evaluated::String = string(AG.moduleToEvaluate(OMBackend.getCompiledModelArrayPreserveDE(model)))
  @test occursin("_put!", evaluated) == (Base.JLOptions().check_bounds != 1)
  @test occursin("_coldTimeRel", evaluated) && !occursin("_coldTimeRel", kept)
  #= an element's value as `v[i]`, a slice, a tuple's targets and an update as they are =#
  local v::Vector{Float64} = [1.0, 2.0]
  @test AG._at(v, 2) == 2.0 && AG._put!(v, 3, 1) === 3 && v == [3.0, 2.0]
  @test AG._at(view(v, 1:2), 1) == 3.0
  for code in (:(a[2:3]), :((a[1], a[2]) = f(u)), :(a[1] += 1.0))
    @test AG._directAccess(code) == code
  end
end

@testset "A crossing and a time event at one instant, at each tolerance" begin
  local (model::String, _) = _arrayRoute("CrossingAtTimeEvent")
  for reltol in (1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
    @test OMBackend.variableValues(OMBackend.simulate(model; tspan = (0.0, 1.01), reltol), "n")[end] == 35
  end
end

@testset "A scalar abstol: the solver of the default, compiled once" begin
  local (model::String, _) = _arrayRoute("Logistic")
  local (default, scalar) = (OMBackend.simulate(model; tspan = (0.0, 0.1), kw...) for kw in ((;), (; abstol = 1e-7)))
  @test typeof(scalar) === typeof(default)
  @test typeof(scalar.prob.kwargs) === typeof(default.prob.kwargs)
end

@testset "A time event against a time-invariant variable" begin
  #= located with the hysteresis of a state event, the falling edges came reltol * 1e-4 * (1 + t) late: 1.5e-7 s here =#
  local (model::String, arrays::Bool) = _arrayRoute("PulseEdge")
  @test arrays
  local sol = OMBackend.simulate(model; tspan = (0.0, 1.8), reltol = 1e-3)
  for edge in (0.5, 1.0, 1.5)
    @test minimum(t -> abs(t - edge), sol.t) < 1e-13
  end
end

@testset "A steady start as the end of a transient" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  #= der(x) = atan(20 - x), y = x^2: Newton's method from 0 goes away from 20 =#
  local steady! = (r, z) -> (r[1] = atan(20 - z[1]); r[2] = z[2] - z[1]^2; nothing)
  local reads::Vector{Vector{Int}} = [[1], [1, 2]]
  @test !AG.leastNormNewton(steady!, [0.0, 0.0], ones(2), reads)[1]
  for r in (reads, nothing)
    local (ok::Bool, z::Vector{Float64}) = AG.pseudoTransientSolve(steady!, [0.0, 0.0], ones(2), r, [AG.SteadyRow(1, 1, 1.0)])
    @test ok
    @test z ≈ [20, 400]
  end
  #= as slow as it may be: its first steps change it little and are no arrival =#
  for T in (1e3, 1e5)
    local slow! = (r, z) -> (r[1] = atan(20 - z[1]) / T; nothing)
    local (ok::Bool, z::Vector{Float64}) = AG.pseudoTransientSolve(slow!, [0.0], ones(1), nothing, [AG.SteadyRow(1, 1, 1.0)])
    @test ok
    @test z ≈ [20]
  end
  #= one equation twice, but for round-off: one of its many solutions is no solution =#
  for start in ([0.3, 0.7], [0.31, 5.2], [1.0, 1.0])
    @test !AG.leastNormNewton((r, z) -> (r[1] = z[1] + z[2] - 3; r[2] = 0.1z[1] + 0.1z[2] - 0.3; nothing), start, ones(2))[1]
  end
  #= a regular one of 300 unknowns whose last pivot is 4e-6 of the first (MSL HeatExchangerSimulation) =#
  local regular! = (r, z) -> (r .= z .- 1; r[1] = z[1] + z[2] - 3; r[2] = z[1] + (1 + 8e-6) * z[2] - (3 + 8e-6); nothing)
  local (found::Bool, x::Vector{Float64}) = AG.leastNormNewton(regular!, zeros(300), ones(300))
  @test found
  @test x[1:3] ≈ [2, 1, 1] atol = 1e-6
  #= and one whose last pivot is below the round-off of forward differences (MSL ThreePhaseTransformerWithRectifier) =#
  @test AG.leastNormNewton((r, z) -> (r[1] = z[1] + z[2] - 3; r[2] = z[1] + (1 + 2e-8) * z[2] - (3 + 2e-8); nothing), [0.3, 0.7], ones(2))[1]
  #= no rows der(x) = 0: not taken =#
  @test !AG.pseudoTransientSolve(steady!, [0.0, 0.0], ones(2), reads, AG.SteadyRow[])[1]
end

@testset "delay() of a value constant between events takes no steps of its own" begin
  #= MSL Digital's TransportDelay: a step per delay time, 250000 in the FlipFlop example =#
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ArrayRoute.DelayedLevel", OMFrontend.translateToSCode(_ARRAY_ROUTE_MODELS); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local sol = OMBackend.simulate("ArrayRoute_DelayedLevel"; tspan = (0.0, 1.0), reltol = 1e-6)
  @test string(sol.retcode) == "Success"
  #= y = 2, 4, ..., 10 from 0.01 after each sample on =#
  @test sol.u[end][1] ≈ 2 * 0.11 + (4 + 6 + 8) * 0.25 + 10 * 0.14 atol = 1e-9
  @test length(sol.t) < 200
end

"The model `ArrayRoute.name` of the tests translated, its name for `simulate`."
function _arrayRouteModel(name::String)::String
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ArrayRoute." * name, OMFrontend.translateToSCode(_ARRAY_ROUTE_MODELS); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local canonical::String = "ArrayRoute_" * name
  @test canonical in OMBackend.ARRAY_PRESERVE_DE_MODELS
  return canonical
end

@testset "delay() of a value constant between events: a varying delay time, a small step" begin
  #= the jump comes out where the solver has no stop: MSL VariableDelay after a Pulse gave 0 =#
  local name::String = _arrayRouteModel("DelayedByTime")
  local sol = OMBackend.simulate(name; tspan = (0.0, 20.0), reltol = 1e-6)
  @test string(sol.retcode) == "Success"
  @test OMBackend.variableValues(sol, "y")[end] ≈ 0.1 atol = 1e-3
  @test OMBackend.variableValues(sol, "z")[end] ≈ 0.1 atol = 1e-3
  #= an Integer is not held for being discrete =#
  name = _arrayRouteModel("DelayedOfFunction")
  sol = OMBackend.simulate(name; tspan = (0.0, 20.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "y")[end] ≈ 4 atol = 0.05
  @test OMBackend.variableValues(sol, "z")[end] ≈ 4 atol = 0.05
  name = _arrayRouteModel("DelayedSmall")
  sol = OMBackend.simulate(name; tspan = (0.0, 20.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "y")[end] ≈ 18.5 * 5e-7 rtol = 1e-6
end

@testset "An algorithm's discrete assignments read a Real variable's value where they stand" begin
  local name::String = _arrayRouteModel("CountedInOrder")
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1e-6)
  local (t1, t2) = (asin(sqrt(1 / 5)), asin(sqrt(2 / 5)))
  #= read as the section's last value, n stayed 0 =#
  @test OMBackend.variableValues(sol, "n")[end] == 2
  @test OMBackend.variableValues(sol, "x")[end] ≈ (1 - t1) + (1 - t2) atol = 1e-6
  name = _arrayRouteModel("ReadInOrder")
  sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1e-6)
  local last = v -> OMBackend.variableValues(sol, v)[end]
  @test last("first") == 7 && last("once") == 1 && last("k") == 3
  @test last("at") ≈ t1 atol = 1e-6
  @test last("x") ≈ (1 - t1) + 10 * sum(1 - asin(sqrt(k / 5)) for k in 1:3) atol = 1e-5
  #= every tick of a sample() that an if of its own and one left in the section read =#
  sol = OMBackend.simulate(_arrayRouteModel("TicksShared"); tspan = (0.0, 0.95), reltol = 1e-6)
  @test last("a") == 9 && last("n") == 54
  sol = OMBackend.simulate(_arrayRouteModel("TickRead"); tspan = (0.0, 0.95), reltol = 1e-6)
  @test last("a") == 9 && last("m") == 18
  sol = OMBackend.simulate(_arrayRouteModel("RecordAgain"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test last("y") == 11
  #= on the array route: no temporary of the run is left a variable without an equation (`_arrayRouteModel`) =#
  sol = OMBackend.simulate(_arrayRouteModel("MixedInOrder"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test (last("n"), last("k"), last("i"), last("first"), last("m"), last("late"), last("r.k")) == (1, 1, 3, 7, 5, 0, 2)
  @test last("s") ≈ 3.3 && last("v[2]") ≈ 1.0
end

@testset "An algorithm's earlier values as variables" begin
  local sol = OMBackend.simulate(_arrayRouteModel("LongInOrder"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "x")[end] ≈ sum(max(0, 1 - 60 / (i * (i + 1))) for i in 1:60) atol = 1e-6
  @test OMBackend.variableValues(sol, "y")[end] ≈ sum(1 - 2^k / 10000 for k in 0:13) atol = 1e-6
  #= written out at each read the code grew with the square of the terms, and the halvings were past the limit =#
  @test OMBackend.variableValues(sol, "\$ALG_VAL_1") !== nothing
  for model in ("LongContinuous", "LongSweep")
    sol = OMBackend.simulate(_arrayRouteModel(model); tspan = (0.0, 1.0), reltol = 1e-8)
    @test OMBackend.variableValues(sol, "x")[end] ≈ OMBackend.variableValues(sol, "y")[end] atol = 1e-10
  end
  #= 1.81875 from 0 =#
  sol = OMBackend.simulate(_arrayRouteModel("LongInLoop"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "u")[end] ≈ -1.93798 atol = 1e-4
  #= the model's own variables keep their starts =#
  sol = OMBackend.simulate(_arrayRouteModel("LongOfState"); tspan = (0.0, 1.0), reltol = 1e-8)
  @test OMBackend.variableValues(sol, "s")[1] == 0
  @test OMBackend.variableValues(sol, "s")[end] ≈ 1 - exp(-1) atol = 1e-7
  @test OMBackend.variableValues(sol, "y")[1] == 2
  sol = OMBackend.simulate(_arrayRouteModel("LongAtEvents"); tspan = (0.0, 0.95), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "y")[end] ≈ 0.5 atol = 1e-6
  @test OMBackend.variableValues(sol, "x")[end] ≈ 0.65 atol = 1e-6
  @test OMBackend.variableValues(sol, "z")[end] ≈ 0.55 atol = 1e-6
end

@testset "A condition that is a Boolean if-expression" begin
  local sol = OMBackend.simulate(_arrayRouteModel("ElseIfOfOwn"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "x")[end] ≈ 0.566 atol = 1e-6
  sol = OMBackend.simulate(_arrayRouteModel("NestedConditions"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "x")[end] ≈ 1 atol = 1e-6
end

@testset "A sum kept as a loop: its terms are not shared before it" begin
  local sol = OMBackend.simulate(_arrayRouteModel("SumOfDiscrete"); tspan = (0.0, 1.0), reltol = 1e-6)
  @test OMBackend.variableValues(sol, "x")[end] ≈ sum(1 - 25 / i for i in 26:50) atol = 1e-6
  @test OMBackend.variableValues(sol, "y")[end] ≈ sum(i^2 for i in 1:50) / 3 rtol = 1e-6
end

@testset "pre() of a discrete variable at the start, by an initial equation of a state" begin
  local sol = OMBackend.simulate(_arrayRouteModel("PreOfState"); tspan = (0.0, 1.0), reltol = 1e-6)
  for v in ("b", "c")   #= true until x = 0.2; both started false =#
    local values = OMBackend.variableValues(sol, v)
    @test values[1] == 1 && values[findlast(<(0.79), sol.t)] == 1 && values[end] == 0
  end
  @test OMBackend.variableValues(sol, "n")[end] == 1
end

@testset "The array parameters of a model on the code of its elements: by element" begin
  local name::String = _arrayRouteModel("ArrayByElement")
  @test OMBackend.isTunable(name, ["c[2]"]) && !OMBackend.isTunable(name, ["c"])
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), parameters = Dict("c[2]" => 7.0))
  @test [OMBackend.variableValues(sol, "q[$i]")[end] for i in 1:3] ≈ [1.0, 7.0, 1.0]
  @test_throws "override c[1], ... instead" OMBackend.simulate(name; tspan = (0.0, 1.0), parameters = Dict("c" => [4.0, 5.0, 6.0]))
end

@testset "The start kept at the translate goes to one simulation" begin
  local APD::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  local name::String = _arrayRouteModel("SharedStart")
  local entry = Base.invokelatest(() -> OMBackend._modelModule(Symbol(name)).ENTRY)
  local take = () -> Base.invokelatest(APD.takeStart!, entry, (0.0, 1.0), Dict{String, Any}(), nothing)
  @test APD.KEPT_START[] !== nothing
  local takers::Vector{Task} = Task[]
  lock(APD.KEPT_START_LOCK) do
    append!(takers, Task[Threads.@spawn take() for _ in 1:8])
    #= none while another holds it =#
    @test timedwait(() -> any(istaskdone, takers), 0.2) === :timed_out
  end
  @test count(t -> fetch(t) !== nothing, takers) == 1
end

@testset "Forms the frontend or the inlining makes of MSL models" begin
  local IR::Module = OMBackend.OMJLIR
  local P::Module = OMBackend.Passes
  local real::IR.T_REAL = IR.T_REAL()
  local arrayOf = (ty, n) -> IR.T_ARRAY(ty, IR.Dimension[IR.DIM_SIZE(n)])
  local ref = (name, ty) -> IR.CREF(IR.ComponentRef(name, ty), ty)
  local first_ = IR.Subscript[IR.INDEX(IR.INTEGER(1))]

  #= `states[1] = f(x)` with the element as a subscripted expression (Fluid RoomCO2): the record's reference =#
  local state::IR.T_RECORD = IR.T_RECORD(:State, [IR.Field(:p, real), IR.Field(:X, arrayOf(real, 2))])
  local call::IR.CALL = IR.CALL(:stateOf, IR.Expression[ref(:x, real)], state, IR.CallAttributes(false, false, false))
  local element::IR.SUBSCRIPTED = IR.SUBSCRIPTED(ref(:states, arrayOf(state, 2)), first_, state)
  local eq::IR.RECORD_EQUATION = IR.RECORD_EQUATION(element, call, state, 3, IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)
  local made::IR.Equation = only(P.decomposeRecordEquations(IR.Equation[eq]))
  @test made.lhs isa IR.CREF
  @test IR.toString(made.lhs) == "states[1]"
  @test made.rhs === call

  #= the field of an element of an array of records written out (Media MixtureGases) =#
  local gas::IR.T_RECORD = IR.T_RECORD(:Gas, [IR.Field(:a, real), IR.Field(:b, real)])
  local gases::IR.ARRAY = IR.ARRAY(IR.Expression[IR.RECORD(IR.Expression[IR.REAL(a), IR.REAL(b)], gas) for (a, b) in ((1.0, 2.0), (3.0, 4.0))],
                                   arrayOf(gas, 2))
  local field = P.Evaluation.fieldOf(IR.SUBSCRIPTED(gases, IR.Subscript[IR.INDEX(IR.INTEGER(2))], gas), :a, real)
  @test field isa IR.REAL && field.value == 3.0

  #= the derivative of an if-equation (FluxTubes MovingCoilActuator): solved for as a scalar equation =#
  local branch = (name, value) -> IR.Equation[IR.SCALAR_EQUATION(ref(name, real), IR.REAL(value), real, IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)]
  local ifOf = (names...) -> IR.IF_EQUATION([IR.EquationBranch(ref(:c, IR.T_BOOLEAN()), branch(names[1], 1.0)),
                                             IR.EquationBranch(ref(:d, IR.T_BOOLEAN()), branch(names[2], 2.0))],
                                            branch(names[3], 3.0), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES)
  local scalar::IR.Equation = P.IndexReduction.asScalarEquation(ifOf(:y, :y, :y))
  @test scalar isa IR.SCALAR_EQUATION
  @test IR.toString(scalar) == "y = (if c then 1.0 else (if d then 2.0 else 3.0))"
  @test P.IndexReduction.asScalarEquation(ifOf(:y, :z, :y)) isa IR.IF_EQUATION
end
