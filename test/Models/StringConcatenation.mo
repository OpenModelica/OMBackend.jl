package StringConcatenation
  "A function that concatenates Strings, called while the model runs: s is abcab and y = u"
  function tag
    input Real u;
    output Real y;
  protected
    String s = "ab";
  algorithm
    s := s + "c" + s;
    y := if s == "abcab" then u else -u;
    annotation(Inline = false);
  end tag;

  model M
    Real x(start = 0, fixed = true);
  equation
    der(x) = tag(time);
  end M;
end StringConcatenation;
