package HeldInBand
  model Port
    "A level rising to a port, with Modelica.Fluid.Vessels' port logic: the blocked port's s and the level's
     relation cross zero together, s's hysteresis edge first. Held false in its band, regularFlow leaves no
     consistent inFlow mode (inflow: s = m < 0; blocked: s > 0). The level's band is 7 times the tolerance (its
     scale 1 + h), s's edge comes at a quarter of it. The level reaches h at t = 0.1, then rises at 0.5:
     level(1) = 6.45."
    parameter Real h = 6;
    Real level(start = 5.9, fixed = true);
    Real m "flow through the port into the vessel";
    Real s;
    Boolean regularFlow;
    Boolean inFlow;
  equation
    der(level) = 1 + m;
    regularFlow = level >= h;
    inFlow = not regularFlow and s > 0;
    if regularFlow then
      m = -0.5;
      s = level - h;
    elseif inFlow then
      m = -0.2;
      s = m;
    else
      m = 0;
      s = 2*(level - h);
    end if;
  end Port;

  model AtRest
    "A signal that rests on a relation's boundary, 3e-14 of rounding about it (MSL SimpleTriacCircuit's gate current at
     0.95*IGT): no event. Both branches integrate to 0.5 at t = 1."
    Real x(start = 0, fixed = true);
    Real y(start = 0, fixed = true);
    Real s "0.3";
  equation
    der(x) = 1;
    s = 100*(sin(x)^2 + cos(x)^2) - 99.7;
    der(y) = if s > 0.3 then x else 1 - x;
  end AtRest;
end HeldInBand;
