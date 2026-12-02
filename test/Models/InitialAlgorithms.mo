package InitialAlgorithms "Parameters an initial algorithm assigns"

  model AssignedParameter "MSL Fluid TraceSubstances' ind (its substance's index), DCPowerSupply's vLim, iLim, cp"
    parameter Integer ind(fixed = false);
    parameter Real k(fixed = false);
    Real x(start = 1, fixed = true);
    Real y(start = 1) "implicit: the initialization solves it, reading k";
  initial algorithm
    ind := 0;
    for i in 1:3 loop
      if i == 2 then
        ind := i;
      end if;
    end for;
    k := 2 * ind;
  equation
    der(x) = -k * x;
    y + y ^ 3 = k * x;
  end AssignedParameter;

  model AssignedParameterFollowers "Buildings TableData2DLoadDep: bindings that read a parameter an initial equation assigns"
    parameter Real PInt(fixed = false) "4, from y: no value before the simulation (Buildings: an external table's)";
    parameter Real scaFac = 4 / PInt "1 / 0 from PInt's start";
    parameter Real dp = 6000 * scaFac ^ 2;
    parameter Real dp_pos = abs(dp) "as Buildings' PartialResistance: abs(Inf) from the start, not finite";
    parameter Boolean computeFlowResistance = dp_pos > 1e-10;
    parameter Real k = if computeFlowResistance then 200 / sqrt(dp_pos) else 0;
    Real x(start = 1, fixed = true);
    Real y(start = 1) "implicit: y = 4";
  initial equation
    PInt = y;
  equation
    der(x) = -k * x;
    y + y ^ 3 = 68;
  end AssignedParameterFollowers;

end InitialAlgorithms;
