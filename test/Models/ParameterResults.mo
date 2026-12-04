package ParameterResults "a model without continuous equations: its parameters are its result (MSL readRealParameterModel); one computed through an external C function's String output, a const char** (ModelicaStrings_scanIdentifier)"
  function scanIdent "the identifier of s from startIndex (MSL Strings.scanIdentifier)"
    input String s;
    input Integer startIndex;
    output Integer nextIndex;
    output String identifier;
  external "C" ModelicaStrings_scanIdentifier(s, startIndex, nextIndex, identifier) annotation(Library = "ModelicaExternalC");
  end scanIdent;

  function identEnd "the index after the identifier of s if it is myVar, else -1"
    input String s;
    output Real y;
  protected
    Integer next;
    String r;
  algorithm
    (next, r) := scanIdent(s, 1);
    y := if r == "myVar" then next else -1;
  end identEnd;

  model OnlyParameters "no equations: c and d are its result (from a String parameter, as readRealParameterModel's from its file)"
    parameter String s = "myVar = 42";
    parameter Real c = identEnd(s);
    parameter Real d = 2 * c;
  end OnlyParameters;

  model StringReadsBoolean "a String parameter's binding reads a Boolean that no equation reads (Buildings' Plotters' plotMode, connectPoints): the Boolean kept"
    parameter Boolean b = true;
    parameter String s = "mode: " + (if b then "lines" else "markers");
    Real x(start = 1, fixed = true);
  equation
    der(x) = -x;
  end StringReadsBoolean;
  function coordinates "the points (k d, 2 k d), k = 1..n, for d > 0 (Buildings' computeCoordinates); its if-statement keeps a symbolic d from evaluating it"
    input Integer n;
    input Real d;
    output Real c[n, 2];
  algorithm
    for k in 1:n loop
      if d > 0 then
        c[k, 1] := k * d;
        c[k, 2] := 2 * k * d;
      else
        c[k, 1] := 0;
        c[k, 2] := 0;
      end if;
    end for;
  end coordinates;
  model StringReadsComputed "a String parameter's binding reads parameters a function of a parameter computes (Buildings' borefield SHAgfun of its borehole coordinates): those at module level before it"
    parameter Real d = 2;
    parameter Real c[3, 2] = coordinates(3, d);
    parameter String s = "c: " + String(c[2, 1]);
    Real x(start = 1, fixed = true);
  equation
    der(x) = -x;
  end StringReadsComputed;
  model CallMatrixElement "a parameter bound to a matrix element of a call with a parameter argument (Buildings' borehole coordinates computeCoordinates(nBor, dxy)[i, j])"
    parameter Real d = 2;
    parameter Real c[3, 2] = coordinates(3, d);
    Real x(start = 1, fixed = true);
  equation
    der(x) = -c[1, 2] / 4 * x;
  end CallMatrixElement;
end ParameterResults;
