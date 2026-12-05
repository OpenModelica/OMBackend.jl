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
  model HoldRelease "CDL TrueFalseHold's equations: u true from 0.5 to 0.6, y held true until 0.8"
    parameter Real trueHoldDuration = 0.3;
    Boolean u = time >= 0.5 and time < 0.6;
    Boolean not_u = not u;
    Boolean y;
    Boolean not_y = not y;
    discrete Real entryTimeTrue;
    discrete Real entryTimeFalse;
  initial equation
    pre(entryTimeTrue) = -1E60;
    pre(entryTimeFalse) = -1E60;
    pre(u) = false;
    pre(not_u) = true;
    pre(y) = u;
    pre(not_y) = not u;
  equation
    when initial() then
      y = u;
      entryTimeTrue = if y then time else pre(entryTimeTrue);
      entryTimeFalse = if not y then time else pre(entryTimeFalse);
    elsewhen {edge(u), edge(not_u), time >= pre(entryTimeFalse) and time >= pre(entryTimeTrue) + trueHoldDuration} then
      y = if time >= pre(entryTimeFalse) and time >= pre(entryTimeTrue) + trueHoldDuration then u else pre(y);
      entryTimeTrue = if edge(y) then time else pre(entryTimeTrue);
      entryTimeFalse = if edge(not_y) then time else pre(entryTimeFalse);
    end when;
  end HoldRelease;

  model TickOrder "two whens on one clock, the second reading what the first changes at the tick: d = 10 * n, 20 at 0.15"
    discrete Integer n(start = 0, fixed = true);
    discrete Real d(start = 0, fixed = true);
    Real s = 10 * n;
  equation
    when sample(0, 0.1) then
      n = pre(n) + 1;
    end when;
    when sample(0, 0.1) then
      d = s;
    end when;
  end TickOrder;

  model TickLatch "G36 TrimAndRespond's hold loop: a CDL Latch on a SampleTrigger, cleared by the tick and-ed with a released hold; y true at the ticks of the hold (0.4, 0.5)"
    Boolean samTri_y;
    Boolean holU = time >= 0.32 and time < 0.36;
    Boolean notHolU = not holU;
    Boolean hol;
    Boolean notHol_y = not hol;
    discrete Real entryTimeTrue;
    discrete Real entryTimeFalse;
    Boolean notHolAndTic_y;
    Boolean lat_u;
    Boolean lat_clr;
    Boolean lat_y;
  initial equation
    pre(entryTimeTrue) = -1E60;
    pre(entryTimeFalse) = -1E60;
    pre(holU) = false;
    pre(notHolU) = true;
    lat_y = not lat_clr and lat_u;
  equation
    samTri_y = sample(0, 0.1);
    when initial() then
      hol = holU;
      entryTimeTrue = if hol then time else pre(entryTimeTrue);
      entryTimeFalse = if not hol then time else pre(entryTimeFalse);
    elsewhen {edge(holU), edge(notHolU), time >= pre(entryTimeFalse) and time >= pre(entryTimeTrue) + 0.25} then
      hol = if time >= pre(entryTimeFalse) and time >= pre(entryTimeTrue) + 0.25 then holU else pre(hol);
      entryTimeTrue = if edge(hol) then time else pre(entryTimeTrue);
      entryTimeFalse = if edge(notHol_y) then time else pre(entryTimeFalse);
    end when;
    notHolAndTic_y = notHol_y and samTri_y;
    lat_clr = notHolAndTic_y;
    lat_u = samTri_y;
    when {lat_clr, lat_u} then
      lat_y = not lat_clr and lat_u;
    end when;
  end TickLatch;
  model PreRelation "CDL Integers.Change: up = u > pre(u) of a piecewise u in one cluster with it; yi the time of the last rise (0.3, 0.7)"
    discrete Integer u;
    Boolean up = u > pre(u);
    discrete Real yi(start = 0, fixed = true);
  initial equation
    pre(u) = 0;
  equation
    u = if time < 0.3 then -1 elseif time < 0.5 then 1 elseif time < 0.7 then 0 else 1;
    when up then
      yi = time;
    end when;
  end PreRelation;

  model PreRelationTick "up = u > pre(u) of an Integer a sampled when counts: yi the time of the last rise (0.25, 0.5, 0.75)"
    discrete Integer u(start = 0, fixed = true);
    Boolean up = u > pre(u);
    discrete Real yi(start = 0, fixed = true);
  equation
    when sample(0.25, 0.25) then
      u = pre(u) + 1;
    end when;
    when up then
      yi = time;
    end when;
  end PreRelationTick;
  model HysteresisLatch "CDL GreaterThreshold with hysteresis (pre(gre) = false, u = 0.96 > 0.95 at the start) into a Latch: lat true from the start"
    Real u = 0.96 - 0.2 * time;
    Boolean gre;
    Boolean les;
    Boolean lat;
  initial equation
    pre(gre) = false;
    pre(les) = false;
    lat = not les and gre;
  equation
    gre = (not pre(gre) and u > 0.95 or pre(gre) and u > 0.95 - 0.05);
    les = (not pre(les) and u < 0.1 or pre(les) and u < 0.1 + 0.05);
    when {les, gre} then
      lat = not les and gre;
    end when;
  end HysteresisLatch;
  model SamplerFeedback "CDL VariablePulse's change detector: a TriggeredSampler (start 0) on trigger = pre(gre), gre = |ys - u| > 0.01; the iteration after the initialization samples u at t = 0"
    Real u = if time < 0.4 then 0.3 else 0.8;
    discrete Real ys;
    Boolean gre;
    Boolean ed;
    Boolean tr;
  initial equation
    ys = 0;
    pre(gre) = false;
  equation
    gre = abs(ys - u) > 0.01;
    ed = edge(gre);
    tr = pre(gre);
    when tr then
      ys = u;
    end when;
  end SamplerFeedback;
  model TrueDelayArm "CDL TrueDelay (delay 0.6): `time >= pre(t_next)` two elsewhen arms after the one that sets t_next; y true 0.6 after u (omc 1.4633)"
    Real x = 0.6 + 0.5 * sin(time);
    Boolean u;
    Boolean y;
    parameter Real t_past(fixed = false);
    Real t_next;
  initial equation
    t_past = time - 1000;
    pre(u) = false;
    pre(t_next) = time - 1000;
  equation
    u = x > 0.98;
    when initial() then
      t_next = t_past;
      y = u;
    elsewhen u then
      t_next = time + 0.6;
      y = false;
    elsewhen not u then
      t_next = t_past;
      y = false;
    elsewhen time >= pre(t_next) then
      t_next = t_past;
      y = u;
    end when;
  end TrueDelayArm;
  model LatchAfterWhen "A latch on c = s and z, z a when's output that turns false at the instant s turns true: c never true (CDL Proof)"
    Boolean s;
    Boolean m;
    Boolean z(start = true, fixed = true);
    Boolean c;
    Boolean lat(start = false, fixed = true);
  equation
    s = time >= 0.5;
    m = time >= 0.5;
    when m then
      z = false;
    end when;
    c = s and z;
    when c then
      lat = true;
    end when;
  end LatchAfterWhen;
  model LatchAfterSample "A latch on an edge of a relation of x - s, s sampled from x at the instant x steps: sub 0 there, no latch (CDL TuningMonitor)"
    Real x = if time >= 0.5 then 1.0 else 0.0;
    Boolean trig = x > 0.5;
    discrete Real s(start = 0, fixed = true);
    Real sub = x - s;
    Boolean inc = sub > 0.5;
    Boolean e = inc and not pre(inc);
    Boolean lat(start = false, fixed = true);
  equation
    when trig then
      s = x;
    end when;
    when e then
      lat = true;
    end when;
  end LatchAfterSample;
  model TimerAtTick "A timer from a time event at 0.2 ends at 1.0, a sample tick: the tick reads its end (omc h 1 at 1.0)"
    Boolean u = time >= 0.2;
    discrete Real entry(start = 0, fixed = true);
    Boolean passed;
    Real r = if passed then 1 else 0;
    discrete Real h(start = 0, fixed = true);
  equation
    when u then
      entry = time;
    end when;
    passed = u and time >= entry + 0.8;
    when sample(0, 0.25) then
      h = r;
    end when;
  end TimerAtTick;
  model TableRow "a row of a literal Integer matrix by an index a tick sets (CDL Integers TimeTable's `y[:] = val[idx, :]`): y {1, 0} from 0.5, {0, 1} from 1"
    parameter Integer val[3, 2] = [0, 0; 1, 0; 0, 1];
    discrete Integer y[2](each start = 0, each fixed = true);
    discrete Integer idx(start = 1, fixed = true);
  equation
    when sample(0.5, 0.5) then
      idx = min(pre(idx) + 1, 3);
      y = val[idx, :];
    end when;
  end TableRow;
  model InitialPre "pre(e) of an initial equation, read by the when initial() arm (CDL TrueFalseHold's entry times): e = -1e60 to 1"
    Boolean y = time > 1;
    discrete Real e;
  initial equation
    pre(e) = -1e60;
  equation
    when initial() then
      e = if y then time else pre(e);
    elsewhen y then
      e = time;
    end when;
  end InitialPre;
  block Timer "CDL Timer's when: passed t after u turned true"
    parameter Real t = 1;
    input Boolean u;
    output Boolean passed;
    discrete Real entryTime;
  initial equation
    pre(entryTime) = time;
    pre(passed) = t <= 0;
  equation
    when u then
      entryTime = time;
      passed = t <= 0;
    elsewhen (u and time >= t + pre(entryTime)) then
      passed = true;
      entryTime = pre(entryTime);
    elsewhen not u then
      passed = false;
      entryTime = pre(entryTime);
    end when;
  end Timer;
  model SimultaneousTimers "two timers reaching their thresholds at one instant: both pass at 2 and 6, neither on 4-6"
    Boolean u = time >= 1 and time < 4 or time >= 5;
    Timer tim[2](each t = 1);
  equation
    for i in 1:2 loop
      tim[i].u = u;
    end for;
  end SimultaneousTimers;

  model GuardedThreshold "elsewhen g and time >= thr fires at each rising edge of g past the threshold: n = 1 on 1-3, 2 after 3"
    Boolean reset = time >= 10;
    Boolean enable = time >= 1 and time < 2 or time >= 3;
    discrete Real t0(start = 0, fixed = true);
    Integer n(start = 0, fixed = true);
  equation
    when reset then
      t0 = time;
      n = pre(n);
    elsewhen enable and time >= pre(t0) + 0.5 then
      t0 = pre(t0);
      n = pre(n) + 1;
    end when;
  end GuardedThreshold;

  model NoisyTrigger "a when on a Boolean: its condition read at 4e-17 in the state vector (rounding of an algebraic solve) is false"
    Real x(start = 0, fixed = true);
    Boolean b = time >= 1;
    Integer k(start = 0, fixed = true);
  equation
    der(x) = 1;
    when b then
      reinit(x, 0);
    end when;
    when change(b) then
      k = pre(k) + 1;
    end when;
  end NoisyTrigger;
end SampleClusters;
