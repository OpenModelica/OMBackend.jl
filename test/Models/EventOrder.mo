package EventOrder
  model RadioButtons
    "Two of MSL Blocks.Sources.RadioButtonSource, each resetting the other, pressed at the same instant t = 1 (start's
     table toggles there, stop's too), and the step and transition of MSL StateGraph.Examples.ControlledTanks that
     read them: stop sets the step s2, the transition t4 from s2 fires on start. In the first event iteration at t = 1
     start and stop go on; in the second start is reset (pre(stop.on) rose) as s2 becomes active: t4 does not fire,
     s2 stays active (MLS 8.6: each iteration evaluates all equations with pre() of the previous one)."
    Boolean startTable = time >= 0.5 and time < 1 "start's BooleanTable: pressed at 0.5 and at 1";
    Boolean stopTable = time >= 1 "stop's BooleanTable: pressed at 1";
    Boolean startOn(start = false, fixed = true);
    Boolean stopOn(start = false, fixed = true);
    Boolean startPreReset;
    Boolean stopPreReset;
    Boolean s2Active "s2's localActive";
    Boolean s2New(start = false, fixed = true) "s2's newActive";
    Boolean t4 "t4 fires";
    Integer t4Fired(start = 0, fixed = true);
    Real x(start = 0, fixed = true);
  initial equation
    pre(startPreReset) = false;
    pre(stopPreReset) = false;
  algorithm
    startPreReset := pre(stopOn);
    when startPreReset then
      startOn := false;
    end when;
    when change(startTable) then
      startOn := true;
    end when;
  algorithm
    stopPreReset := pre(startOn);
    when stopPreReset then
      stopOn := false;
    end when;
    when change(stopTable) then
      stopOn := true;
    end when;
  equation
    s2Active = pre(s2New);
    t4 = startOn and s2Active;
    s2New = stopOn and not s2Active or s2Active and not t4;
    when t4 then
      t4Fired = pre(t4Fired) + 1;
    end when;
    der(x) = if s2Active then 1 else 0;
  end RadioButtons;

  model StepCount
    "The integer() of a Real count of active steps, as MSL StateGraph's PartialCompositeStep counts its inner steps
     (activeSteps = -integer(...activeSteps)): at t = 1 step b becomes active in the first event iteration and a
     inactive in the second, so the count reads 2 for one iteration (1, 2, 1). integer() changes with it (2, then 1
     again, MLS 3.7.4.2): n = 1 after t = 1, and y grows on. The steps read the count (q < 3, always true), as
     ControlledTanks' transitions read what the steps drive: their equations are solved with the algebraic unknowns,
     and q moves before n's when reads it."
    Boolean aNew(start = true, fixed = true);
    Boolean bNew(start = false, fixed = true);
    Boolean aActive "a's localActive";
    Boolean bActive "b's localActive";
    Real q "the count of active steps";
    Integer n;
    Real y(start = 0, fixed = true);
  equation
    aActive = pre(aNew);
    bActive = pre(bNew);
    aNew = aActive and not bActive and q < 3;
    bNew = bActive or time >= 1;
    q = (if aActive then 1.0 else 0.0) + (if bActive then 1.0 else 0.0);
    n = integer(q);
    der(y) = n;
  end StepCount;

  function anyTrue "MSL BooleanVectors.anyTrue"
    input Boolean b[:];
    output Boolean result;
  algorithm
    result := false;
    for i in 1:size(b, 1) loop
      result := result or b[i];
    end for;
  end anyTrue;

  model TimedTransition
    "Two steps of MSL StateGraph (StepWithSignal: newActive by anyTrue() of the transitions' set and reset, oldActive
     for a suspend) and two timed transitions (TransitionWithSignal, waitTime 0.2) between them, on c and not c, which
     samples set: c true from 0.5. Step 1's timer starts at 0.5 (`when enableFire then tStart = time`), it fires at 0.7,
     s2 is active from 0.7. The time event at 0.7 is iterated twice (before and after the discrete callbacks): the
     second goes on from the first's state, where enableFire is false; from the left limit again it was true, the
     timer started again at 0.7, 0.9, ... and the transition never fired (Buildings Templates' StatusEmulator)."
    Boolean suspend = false;
    Boolean resume = false;
    Boolean s1Active, s1New, s1Old, s1Set, s1Reset;
    Boolean s2Active, s2New, s2Old, s2Set, s2Reset;
    Boolean enable12, fire12, enable21, fire21;
    discrete Real tStart12, tStart21;
    discrete Boolean c(start = false, fixed = true);
  initial equation
    s1Active = true;
    pre(s1New) = pre(s1Active);
    pre(s1Old) = pre(s1Active);
    pre(tStart12) = time;
    pre(enable12) = false;
    s2Active = false;
    pre(s2New) = pre(s2Active);
    pre(s2Old) = pre(s2Active);
    pre(tStart21) = time;
    pre(enable21) = false;
  equation
    s1Active = pre(s1New);
    s1New = if resume then s1Old else (anyTrue({s1Set}) or s1Active and not anyTrue({s1Reset})) and not suspend;
    when suspend then
      s1Old = s1Active;
    end when;
    s2Active = pre(s2New);
    s2New = if resume then s2Old else (anyTrue({s2Set}) or s2Active and not anyTrue({s2Reset})) and not suspend;
    when suspend then
      s2Old = s2Active;
    end when;
    when enable12 then
      tStart12 = time;
    end when;
    fire12 = enable12 and time >= tStart12 + 0.2;
    enable12 = c and s1Active and not s2Active;
    s1Reset = fire12;
    s2Set = fire12;
    when enable21 then
      tStart21 = time;
    end when;
    fire21 = enable21 and time >= tStart21 + 0.2;
    enable21 = not c and s2Active and not s1Active;
    s2Reset = fire21;
    s1Set = fire21;
    when {sample(0, 3), sample(0.5, 3)} then
      c = time >= 0.5;
    end when;
  end TimedTransition;
  model EdgeAtTick
    "A when on a Boolean's edge or a sample, the body reading the sample (Buildings' occupant lighting: when {occ,
     sampleTrigger} then ... if sampleTrigger then ...). Ticks at 0, 0.25, ...; occ rises at 0.4 and, with a tick, at
     1.0: there the body runs once, as a tick. The time event at 1.0 is iterated before and after the tick's callback;
     the second fired the when again on the tick, with pre() of the first's state: nTick counted the tick twice."
    parameter Real t0(fixed = false);
    discrete Real tOcc(start = 0, fixed = true);
    Boolean occ = time >= 0.4 and time < 0.6 or time >= tOcc + 0.2 and time < tOcc + 0.3;
    Boolean sampleTrigger;
    Integer nTick(start = 0, fixed = true);
    Integer nOccAtTick(start = 0, fixed = true);
  initial equation
    t0 = time;
  equation
    when sample(0.3, 0.5) then
      tOcc = time;
    end when;
    sampleTrigger = sample(t0, 0.25);
    when {occ, sampleTrigger} then
      nTick = if sampleTrigger then pre(nTick) + 1 else pre(nTick);
      nOccAtTick = if sampleTrigger and occ then pre(nOccAtTick) + 1 else pre(nOccAtTick);
    end when;
  end EdgeAtTick;
end EventOrder;
