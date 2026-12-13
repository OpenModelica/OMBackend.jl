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

  function readLines "Modelica.Utilities.Streams.readFile: a String array the C function sets (a const char**)"
    input String fileName;
    input Integer n;
    output String stringVector[n];
  external "C" ModelicaInternal_readFile(fileName, stringVector, size(stringVector, 1)) annotation(Library = "ModelicaExternalC");
  end readLines;

  function getEnv "Modelica.Utilities.System.getEnvironmentVariable: two scalar outputs the C function sets"
    input String name;
    input Boolean convertToSlash = false;
    output String content;
    output Boolean exist;
  external "C" ModelicaInternal_getenv(name, convertToSlash, content, exist) annotation(Library = "ModelicaExternalC");
  end getEnv;

  function stringLength "Modelica.Utilities.Strings.length"
    input String s;
    output Integer n;
  external "C" n = ModelicaStrings_length(s) annotation(Library = "ModelicaExternalC");
  end stringLength;

  function lineLength "the length of line k of the file the environment variable `name` names; -1 where it is not set"
    input String name;
    input Integer k;
    output Real y;
  protected
    String file;
    Boolean exist;
    String lines[k];
  algorithm
    (file, exist) := getEnv(name);
    if exist then
      lines := readLines(file, k);
      y := stringLength(lines[k]);
    else
      y := -1;
    end if;
  end lineLength;

  model ExternalStrings "C functions not in OMRuntimeExternalC (ModelicaInternal_getenv, ModelicaInternal_readFile) with scalar outputs and a String array output: n the length of line 2 of the file OMBACKEND_TEST_LINES names; x = 1 + n t"
    parameter Real n = lineLength("OMBACKEND_TEST_LINES", 2);
    Real x(start = 1, fixed = true);
  equation
    der(x) = n;
  end ExternalStrings;
end ParameterResults;
