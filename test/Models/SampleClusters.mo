package SampleClusters "sample() read by a discrete cluster (an RS flip-flop: MSL BooleanNetwork1), and an initial algorithm section reading a variable the initialization determines (MSL MathBoolean.OnDelay); values from omc 1.27.1"
  model FlipFlop "set at 0, 0.5, ...; reset at 0.3, 0.8, ... (MSL Logical.RSFlipFlop's two Nor gates and Pre)"
    Boolean set = sample(0, 0.5);
    Boolean reset = sample(0.3, 0.5);
    Boolean Q;
    Boolean QI;
    Boolean preQI(start = true, fixed = true);
  equation
    preQI = pre(QI);
    Q = not (reset or preQI);
    QI = not (set or Q);
  end FlipFlop;

  model LateSection "delaySignal from u at the initialization, u a relation the initialization evaluates"
    Boolean u = time >= 0;
    Boolean delaySignal(start = false, fixed = true);
    discrete Real t_next;
    Boolean y;
  algorithm
    when initial() then
      delaySignal := u;
      t_next := time - 1;
    elsewhen not u then
      delaySignal := false;
      t_next := time - 1;
    end when;
  equation
    y = if delaySignal then time >= t_next else false;
  end LateSection;

  model SampleStep "a sample()'s when at the instant a relation turns true reads it true (Buildings Occupants: occupancy a BooleanStep, sampled every 120 s): p = 1 from 0.5"
    Boolean occ = time >= 0.5;
    discrete Real p(start = 0, fixed = true);
  equation
    when sample(0, 0.25) then
      p = if occ then 1 else 0;
    end when;
  end SampleStep;

  model PulseStart "an initial algorithm that reads time sets the discrete the initial equations read (CDL Logical.Sources.Pulse, Derivative's x = u - T*y_start/k): x = u = 1 at the start"
    parameter Real t0(fixed = false);
    discrete Boolean y;
    Real u = if y then 1 else 0;
    Real x;
  initial algorithm
    t0 := integer(time / 0.25) * 0.25;
    y := time >= t0 and time < t0 + 0.125;
    assert(t0 <= time, "t0 after the start");
  initial equation
    x = u;
  equation
    der(x) = (u - x) / 0.1;
    when sample(t0, 0.25) then
      y = true;
    elsewhen sample(t0 + 0.125, 0.25) then
      y = false;
    end when;
  end PulseStart;
  model WhileIndex "a while loop bounded by a counter, its index an Integer through an if-expression of a sample()'s discrete (Buildings Templates TrueArrayConditional, uIdx from a CDL Integer Pulse): y1[1] from 0.25, y1[2] in its place from 0.5"
    discrete Integer u(start = 0, fixed = true);
    discrete Boolean p(start = false, fixed = true);
    Integer k = if p then 2 else 1;
    Integer idx[2] = {0, k};
    Boolean y1[2];
  protected
    Integer iTru;
    Integer iIdx;
  equation
    when sample(0.25, 10) then
      u = 1;
    end when;
    when sample(0.5, 10) then
      p = true;
    end when;
  algorithm
    iTru := 0;
    iIdx := 1;
    y1 := fill(false, 2);
    while iTru < u and iIdx <= 2 loop
      if idx[iIdx] >= 1 and idx[iIdx] <= 2 then
        y1[idx[iIdx]] := true;
        iTru := iTru + 1;
      end if;
      iIdx := iIdx + 1;
    end while;
  end WhileIndex;

  model InitialClear "a latch's clear held false by initial() at the initialization, its edge's input from a pulse's initial algorithm (Buildings Templates DisableDedicated): y = 1 until u falls at 0.7"
    parameter Real t0(fixed = false);
    discrete Boolean p;
    Boolean u = time < 0.7;
    Boolean a = not p;
    Boolean e;
    Boolean clr = if initial() then false else e;
    Boolean y;
  initial algorithm
    t0 := integer(time / 1) * 1 + 0.5;
    p := time >= t0 and time < t0 + 0.25;
  initial equation
    pre(a) = false;
    y = not clr and u;
  equation
    e = edge(a);
    when sample(t0, 1) then
      p = true;
    elsewhen sample(t0 + 0.25, 1) then
      p = false;
    end when;
    when {clr, u} then
      y = not clr and u;
    end when;
  end InitialClear;
  model LatchChain "two latches on one change, the second cleared by the first, which the change clears (Buildings Templates StageCompletion): yb true from 0.6"
    discrete Integer k(start = 0, fixed = true);
    Boolean c = change(k);
    Boolean ua = time > 0.1;
    Boolean ya(start = false, fixed = true);
    Boolean yb(start = false, fixed = true);
  equation
    when time >= 0.05 then
      k = 1;
    elsewhen time >= 0.6 then
      k = 0;
    end when;
    when {c, ua} then
      ya = not c and ua;
    end when;
    when {ya, c} then
      yb = not ya and c;
    end when;
  end LatchChain;

  model DelayAtStart "a time threshold the initialization sets, read by an elsewhen (CDL Logical.TrueDelay with delayOnInit): y from 0.4"
    parameter Real t_past(fixed = false);
    Boolean u = true;
    discrete Real t_next;
    Boolean y;
  initial equation
    t_past = time - 1000;
    pre(u) = false;
    pre(t_next) = time - 1000;
  equation
    when initial() then
      t_next = time + 0.4;
      y = false;
    elsewhen u then
      t_next = time + 0.4;
      y = false;
    elsewhen not u then
      t_next = t_past;
      y = false;
    elsewhen time >= pre(t_next) then
      t_next = t_past;
      y = u;
    end when;
  end DelayAtStart;
end SampleClusters;
