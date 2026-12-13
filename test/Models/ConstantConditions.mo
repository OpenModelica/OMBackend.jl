package ConstantConditions "If-equations whose conditions are constant: the branch taken before index reduction"
  model AlwaysRegular "MSL ClosedVolume's port: regular = fluidLevel >= portsData_height, always true; its branch x = y a constraint between two states"
    input Real level = 0;
    Real height;
    Boolean regular;
    Real x(start = 1, fixed = true, stateSelect = StateSelect.prefer);
    Real y(start = 1, stateSelect = StateSelect.prefer);
    Real m;
  equation
    height = 0;
    regular = level >= height;
    der(x) = -m;
    der(y) = m - y;
    if regular then
      x = y;
    else
      m = 0;
    end if;
  end AlwaysRegular;
  model RegularPorts "Two ports of a volume x as MSL ClosedVolume's (use_portsData = false: regular[i] = level >= height[i], height = zeros(n)); port 1 connected to a volume y, port 2 to a mass flow source: x = y"
    parameter Integer n = 2;
    input Real level = 0;
    Real height[n];
    Boolean regular[n];
    Real x(start = 1, fixed = true, stateSelect = StateSelect.prefer);
    Real y(start = 1, stateSelect = StateSelect.prefer);
    Real mp[n];
    Real pp[n];
  equation
    height = zeros(n);
    for i in 1:n loop
      regular[i] = level >= height[i];
      if regular[i] then
        pp[i] = x;
      else
        mp[i] = 0;
      end if;
    end for;
    der(x) = mp[1] + mp[2];
    der(y) = -mp[1] - y;
    pp[1] = y;
    mp[2] = -1;
  end RegularPorts;
  model VaryingLevel "AlwaysRegular with a level that changes: the if-equation stays"
    extends AlwaysRegular(level = time - 1);
  end VaryingLevel;
end ConstantConditions;
