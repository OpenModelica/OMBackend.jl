package WhenBodyCalls "A call a when body reads in several statements, evaluated once"
  function stats "The sum of u, and u times k"
    input Real u[:];
    input Real k;
    output Real s;
    output Real y[size(u, 1)];
  algorithm
    s := sum(u);
    y := k * u;
  end stats;

  model Sampled "As MSL's RealFFT: samples into buf, then a tuple call of buf in an if-statement"
    Real buf[4](each start = 0, each fixed = true);
    Integer n(start = 0, fixed = true);
    Real s(start = 0, fixed = true);
    Real y[4](each start = 0, each fixed = true);
    Real s2(start = 0, fixed = true);
    Real y2[4](each start = 0, each fixed = true);
  algorithm
    when sample(0.1, 0.1) then
      n := pre(n) + 1;
      if n <= 4 then
        buf[n] := n;
      end if;
    end when;
    when time > 0.55 then
      if n >= 4 then
        (s2, y2) := stats(buf, 3.0);
      end if;
    end when;
    when terminal() then
      if n < 4 then
        s := -1;
      else
        (s, y) := stats(buf, 2.0);
      end if;
    end when;
  end Sampled;

  model TwoBodies "Bodies that share a scope: two terminal bodies, a when's elsewhen arms"
    Real buf[4](each start = 0, each fixed = true);
    Integer n(start = 0, fixed = true);
    Real s(start = 0, fixed = true);
    Real y[4](each start = 0, each fixed = true);
    Real s3(start = 0, fixed = true);
    Real y3[4](each start = 0, each fixed = true);
    Real s4(start = 0, fixed = true);
    Real y4[4](each start = 0, each fixed = true);
    Real s5(start = 0, fixed = true);
    Real y5[4](each start = 0, each fixed = true);
  algorithm
    when sample(0.1, 0.1) then
      n := pre(n) + 1;
      if n <= 4 then
        buf[n] := n;
      end if;
    end when;
    when time > 0.55 then
      if n >= 4 then
        (s4, y4) := stats(buf, 4.0);
      end if;
    elsewhen time > 0.75 then
      if n >= 4 then
        (s5, y5) := stats(buf, 5.0);
      end if;
    end when;
    when terminal() then
      if n >= 4 then
        (s, y) := stats(buf, 2.0);
      end if;
    end when;
    when terminal() then
      if n >= 4 then
        (s3, y3) := stats(buf, 3.0);
      end if;
    end when;
  end TwoBodies;

  function note "No outputs: its call is a statement of its own"
    input Real x;
  algorithm
    assert(x >= 0, "note: a negative count");
  end note;

  model SampleTriggerCall "As Buildings' Printer: a call without outputs in a when-equation on a Boolean defined by sample()"
    Boolean sampleTrigger = sample(0.1, 0.25);
    Integer n(start = 0, fixed = true);
  equation
    when {sampleTrigger, initial()} then
      n = pre(n) + 1;
      note(n);
    end when;
  end SampleTriggerCall;

  function shift "The cells of a moved one to the right, and a count (Buildings' shiftAggregationCells)"
    input Real a[3];
    output Integer c;
    output Real s[3];
  algorithm
    s := {0, a[1], a[2]};
    c := 2;
  end shift;

  model TupleAfterAssign "As Buildings' GroundTemperatureResponse: three whens on one sample(); a tuple call reads the q the first assigns, the third reads s and its own d"
    discrete Real q[3](each start = 0, each fixed = true);
    discrete Real s[3](each start = 0, each fixed = true);
    discrete Integer c(start = 1, fixed = true);
    discrete Real d(start = 0, fixed = true);
    discrete Real e(start = 0, fixed = true);
    Real x(start = 1, fixed = true);
  equation
    der(x) = -x;
    when sample(0, 0.1) then
      q = cat(1, {1}, pre(s[2:end]));
    end when;
    when sample(0, 0.1) then
      (c, s) = shift(q);
    end when;
    when sample(0, 0.1) then
      d = s[2] + s[3];
      e = d + 1;
    end when;
  end TupleAfterAssign;
end WhenBodyCalls;
