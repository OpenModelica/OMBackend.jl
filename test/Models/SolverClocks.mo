package SolverClocks "clocked discretized continuous-time partitions (MLS 16.8.2): continuous equations on a solver clock, values from omc 1.27.1 (MSL Clocked ClockedWithDiscretizedContinuousController)"
  model ImplicitIntegrator "der(x) = u on a clock of 0.1 s with ImplicitEuler: x(ti) = x(ti-1) + 0.1 u(ti)"
    Real u = 1 + time;
    Real us;
    Real x(start = 0);
    Real y;
  equation
    us = sample(u, Clock(Clock(0.1), solverMethod = "ImplicitEuler"));
    der(x) = us;
    y = hold(x);
  end ImplicitIntegrator;

  model ExplicitDecay "der(x) = -x + u on a clock of 0.1 s with ExplicitEuler: x(ti) = x(ti-1) + 0.1 der(x)(ti-1)"
    Real u = 1;
    Real us;
    Real x(start = 2);
    Real y;
  equation
    us = sample(u, Clock(Clock(0.1), solverMethod = "ExplicitEuler"));
    der(x) = -x + us;
    y = hold(x);
  end ExplicitDecay;

  model InversePlant "the plant T*der(x) = u - x with its output given by the filter der(f) = r - f, solved for u = 2*r - x: 1 + 0.9^k; ExplicitEuler, 0.1 s"
    parameter Real T = 2;
    Real r = 1;
    Real rs;
    Real f[1](each start = 0);
    Real x(start = 0, fixed = true, stateSelect = StateSelect.always);
    Real u;
    Real y;
  equation
    rs = sample(r, Clock(Clock(0.1), solverMethod = "ExplicitEuler"));
    der(f[1]) = rs - f[1];
    T * der(x) = u - x;
    x = f[1];
    y = hold(u);
  end InversePlant;
end SolverClocks;
