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
end ComponentArrays;
