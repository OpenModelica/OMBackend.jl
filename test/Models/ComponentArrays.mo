package ComponentArrays "Equations over an array of components: componentArrayTests.jl rewrites them into the forms of omc's flat model"
  model Cells "x[k] = exp(-t), q[k] = 2 x[k]"
    Real x[2](each start = 1, each fixed = true);
    Real q[2];
  equation
    for i in 1:2 loop
      der(x[i]) = -x[i];
    end for;
    for i in 1:2 loop
      q[i] = 2 * x[i];
    end for;
  end Cells;

  model Support "the binding of a flange to a parameter, as Rotational.Components.Fixed"
    parameter Real phi0 = 0;
    Real phi;
  equation
    phi0 = phi;
  end Support;

  model Joint
    parameter Real k = 1;
    Support fixed;
    Real phi;
    Real rel(start = 1, fixed = true);
    Real w(start = 0, fixed = true);
  equation
    rel = phi - fixed.phi;
    w = der(phi);
    der(w) = -k * rel;
  end Joint;

  model Joints "each joint's support differentiated: j.rel = {cos(t), cos(2 t)}"
    Joint j[2](k = {1, 4});
  end Joints;
end ComponentArrays;
