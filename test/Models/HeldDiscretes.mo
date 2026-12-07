package HeldDiscretes
  model NextEventBetweenCrossings
    "A discrete Real, next, written at t = k/3, and a relation that crosses 13 times in [0, 2]. next changes at its
     when only: 1/3 + k/3 by repeated addition, 7 values. y is an algebraic unknown (a singular mass matrix: each
     event re-initializes)."
    parameter Real step = 1/3;
    discrete Real next(start = 1/3, fixed = true);
    Real x(start = 0, fixed = true);
    Real y;
    Boolean up;
  equation
    der(x) = 1 - x;
    up = sin(40*time) > 0.3;
    y = if up then x else -x;
    when time >= pre(next) then
      next = pre(next) + step;
    end when;
  end NextEventBetweenCrossings;

  model NextEventBetweenWhens
    "Two discrete Reals written by two whens, no algebraic unknown (an ODE: no re-initialization at an event). Each
     changes at its own when only: next has 7 values in [0, 2], count 14 (0, then 0.1 added at each of the 13 rising
     crossings of sin(40*time) > 0.3)."
    parameter Real step = 1/3;
    discrete Real next(start = 1/3, fixed = true);
    discrete Real count(start = 0, fixed = true);
    Real x(start = 0, fixed = true);
  equation
    der(x) = 1 - x;
    when sin(40*time) > 0.3 then
      count = pre(count) + 0.1;
    end when;
    when time >= pre(next) then
      next = pre(next) + step;
    end when;
  end NextEventBetweenWhens;

  function smaller "The smaller of a and b and its position: a function's relation makes no event"
    input Real a;
    input Real b;
    output Real m;
    output Integer k;
  algorithm
    if a <= b then
      m := a; k := 1;
    else
      m := b; k := 2;
    end if;
  end smaller;

  model TupleCallInteger
    "An Integer output of a tuple call of Reals (CDL Reals.Sort's yIdx): computed between the events too, as omc and
     Dymola do. k is 1 until x = 0.5, 2 after."
    Real x(start = 0, fixed = true);
    Real m;
    Integer k;
  equation
    der(x) = 1;
    (m, k) = smaller(x, 0.5);
  end TupleCallInteger;
  model HysteresisDip "A hysteresis on a sine that dips below its lower limit for 0.014 s each second; no states (MSL Hysteresis of Buildings OnOff)"
    Real u = 0.5 + 0.5*sin(2*3.141592653589793*time);
    Boolean y(start = true, fixed = true);
  equation
    y = not pre(y) and u > 0.001 or pre(y) and u >= 0.0005;
  end HysteresisDip;
  model MovingAverageRamp "CDL MovingAverage of a ramp: y = time - 0.15 after 0.3 (Buildings ReliefFan's building pressure)"
    Real u = time;
    Real mu(start = 0, fixed = true);
    Real y;
  equation
    der(mu) = u;
    y = (mu - delay(mu, 0.3))/0.3;
  end MovingAverageRamp;
  model SpatialTransport "spatialDistribution of the time, x moving at 1: out1 = max(0, time - 1), w(2) = 0.5 (Buildings PlugFlowTransportDelay)"
    Real v = 1;
    Real x(start = 0, fixed = true);
    Real out0, out1;
    Real w(start = 0, fixed = true);
  equation
    der(x) = v;
    (out0, out1) = spatialDistribution(time, time, x, v >= 0, {0.0, 1.0}, {0.0, 0.0});
    der(w) = out1;
  end SpatialTransport;
  function nextSwitch "The switch at or before t, whether it is on, and the next one"
    input Real t;
    input Real per;
    output Real last;
    output Boolean on;
    output Real next;
  protected
    Real k;
  algorithm
    k := floor(t/per + 0.5);
    last := k*per;
    on := mod(k, 2) < 0.5;
    next := (k + 1)*per;
  end nextSwitch;
  model SelfSchedTuple "A self-scheduling time when whose body is a tuple equation (Buildings OccupancySchedule): on toggles each 0.75 s"
    discrete Real last;
    discrete Real next;
    Boolean on;
  initial equation
    (last, on, next) = nextSwitch(time, 0.75);
  equation
    when time >= pre(next) then
      (last, on, next) = nextSwitch(time, 0.75);
    end when;
  end SelfSchedTuple;
  function xorshift "MSL's Xorshift1024star.random: an external call, its array argument kept whole (pre({state[1], ...}))"
    input Integer stateIn[33];
    output Real result;
    output Integer stateOut[33];
  external "C" ModelicaRandom_xorshift1024star(stateIn, stateOut, result) annotation(Library = "ModelicaExternalC");
  end xorshift;
  model SelfSchedArrayPre "pre() of an array in a self-scheduling time when (Buildings Wang2005Occupancy's random state)"
    discrete Real r;
    discrete Real next;
    Integer state[33];
  initial equation
    state = {7919*i for i in 1:33};
    r = 0;
    next = 0.75;
  equation
    when time >= pre(next) then
      (r, state) = xorshift(pre(state));
      next = pre(next) + 0.75;
    end when;
  end SelfSchedArrayPre;
  function sort2 "The two values ascending, and their sum"
    input Real u[2];
    output Real y[2];
    output Real s;
  algorithm
    y := if u[1] <= u[2] then u else {u[2], u[1]};
    s := u[1] + u[2];
  end sort2;
  model TupleCallArray "An array output of a tuple call (CDL Reals.Sort's (y, yIdx) = Vectors.sort(u)): y = {0.5, x} after 0.5"
    Real x(start = 0, fixed = true);
    Real y[2];
    Real s;
  equation
    der(x) = 1;
    (y, s) = sort2({x, 0.5});
  end TupleCallArray;
end HeldDiscretes;
