package ReferenceLookups "Code generation that asks the references: a table by a discrete index, an assigned array, a record array's fields"

  model DynamicIndex "A parameter table read by a discrete index (CDL's Integer TimeTable): tab[idx], idx a discrete"
    parameter Real tab[3] = {10, 20, 30};
    discrete Integer idx(start = 1, fixed = true);
    Real y;
  algorithm
    when sample(0.1, 0.2) then
      idx := if pre(idx) < 3 then pre(idx) + 1 else 3;
    end when;
  equation
    y = tab[idx];
  end DynamicIndex;

  model InitialArray "An array an initial algorithm assigns as a whole: its element variables' starts"
    Real x[3];
  initial algorithm
    x := {1, 2, 3};
  equation
    der(x) = -x;
  end InitialArray;

  record R
    Real a;
    Real b;
  end R;

  function weighted "An array of records' fields read by element (`r[k].a`: the field array `r.a`, element k)"
    input R r[2];
    output Real y;
  algorithm
    y := r[1].a * r[1].b + r[2].a * r[2].b;
  end weighted;

  model RecordArrayFields
    Real y;
    Real x(start = 0, fixed = true);
  equation
    y = weighted({R(1, 2), R(3, 4)});
    der(x) = y;
  end RecordArrayFields;

  model DerivativeAuxiliaryName "der(der(x)) beside a variable named der_x: the auxiliary for der(x), der.x, is a variable of its own"
    Real x(start = 1, fixed = true);
    Real der_x;
  initial equation
    der(x) = 0;
  equation
    der(der(x)) = -x;
    der_x = 2 * x;
  end DerivativeAuxiliaryName;

  function slopes "Differences of y; the if keeps the frontend from folding it"
    input Real y[:];
    output Real d[size(y, 1)];
  algorithm
    for k in 1:size(y, 1) loop
      if k < size(y, 1) then
        d[k] := y[k + 1] - y[k];
      else
        d[k] := 0;
      end if;
    end for;
  end slopes;

  model AlgorithmIndex "Buildings' CubicHermite: yd[i], d[i + 1] in an algorithm, i set by its for loop (its relay a Real), d by the initial algorithm"
    parameter Real xd[4] = {0, 0.25, 0.5, 0.75};
    parameter Real yd[4] = {1, 2, 4, 8};
    parameter Real d[4](each fixed = false);
    Real y;
    Integer i;
  initial algorithm
    d := slopes(yd);
  algorithm
    i := 1;
    for j in 1:3 loop
      if time > xd[j] then
        i := j;
      end if;
    end for;
    y := yd[i] + d[i + 1];
  end AlgorithmIndex;

  model SumsByIterator "Buildings' Conduction.SingleLayer: sums of a parameter array up to an iterator, in a start value and an initial for-equation"
    parameter Integer n = 3;
    parameter Real r[n] = {1, 2, 3};
    Real T[n](start = {sum(r[k] for k in 1:i) for i in 1:n}, each fixed = true);
    Real U[n];
  initial equation
    U[1] = 0.5;
    for i in 2:n loop
      U[i] = sum(r[k] for k in 1:i - 1);
    end for;
  equation
    der(T) = -T;
    der(U) = -U;
  end SumsByIterator;

end ReferenceLookups;
