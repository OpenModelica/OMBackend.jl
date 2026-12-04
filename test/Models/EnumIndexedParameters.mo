package EnumIndexedParameters "Parameter arrays read by literal subscripts (an enumeration's, a Boolean's) and by a variable subscript"
  type E = enumeration(a, b, c);

  model Read "der(x) reads p[E.b] (2) and q[true] (10): x(1) = 12"
    parameter Real p[E] = {1, 2, 3};
    parameter Real q[Boolean] = {5, 10};
    Real x(start = 0, fixed = true);
  equation
    der(x) = p[E.b] + q[true];
  end Read;

  model Dynamic "der(y) reads r[i], i stepping from 1 to 3 at 0.5: y(1) = 0.5 * 1 + 0.5 * 3 = 2"
    parameter Real r[3] = {1, 2, 3};
    discrete Integer i(start = 1, fixed = true);
    Real y(start = 0, fixed = true);
  equation
    when time > 0.5 then
      i = 3;
    end when;
    der(y) = r[i];
  end Dynamic;

  function plusOne
    input Real a[:];
    output Real b[size(a, 1)];
  algorithm
    b := a .+ 1;
  end plusOne;

  model BindingChain "each binding reads the previous array twice: p16[1] = 3 * 2^16 - 2, x(1) = 196606"
    parameter Real p0[3] = {1, 2, 3};
    parameter Real p1[3] = plusOne(p0) + plusOne(p0);
    parameter Real p2[3] = plusOne(p1) + plusOne(p1);
    parameter Real p3[3] = plusOne(p2) + plusOne(p2);
    parameter Real p4[3] = plusOne(p3) + plusOne(p3);
    parameter Real p5[3] = plusOne(p4) + plusOne(p4);
    parameter Real p6[3] = plusOne(p5) + plusOne(p5);
    parameter Real p7[3] = plusOne(p6) + plusOne(p6);
    parameter Real p8[3] = plusOne(p7) + plusOne(p7);
    parameter Real p9[3] = plusOne(p8) + plusOne(p8);
    parameter Real p10[3] = plusOne(p9) + plusOne(p9);
    parameter Real p11[3] = plusOne(p10) + plusOne(p10);
    parameter Real p12[3] = plusOne(p11) + plusOne(p11);
    parameter Real p13[3] = plusOne(p12) + plusOne(p12);
    parameter Real p14[3] = plusOne(p13) + plusOne(p13);
    parameter Real p15[3] = plusOne(p14) + plusOne(p14);
    parameter Real p16[3] = plusOne(p15) + plusOne(p15);
    Real x(start = 0, fixed = true);
  equation
    der(x) = p16[1];
  end BindingChain;
end EnumIndexedParameters;
