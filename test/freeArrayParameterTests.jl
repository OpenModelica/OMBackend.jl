#= An array parameter whose binding reads a parameter with fixed = false (MSL MultiBody's JointUSR in
   PlanarLoops_analytic: `final parameter Real e[3] = normalizeWithAssert(n)`, n bound to `n_b`, which an initial
   equation sets): computed by the initialization as the scalar ones are (`Passes.freeDependentParameters!`), its
   binding's value at the start values its guess. Before: e kept its binding, evaluated before the initialization with
   n = 0 ("Vector v={0,0,0} shall be normalized"); freed without a guess, e = 0 failed the joint's assert in the first
   evaluation of the initial system. =#
using Test
import OMBackend
import OMFrontend

@testset "An array parameter bound to one with fixed = false" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package FreeArrayParameter
      function unit "v / |v|; v must not be zero"
        input Real v[3];
        output Real u[3];
      algorithm
        assert(v * v > 1e-12, "a zero vector");
        u := v / sqrt(v * v);
      end unit;
      function along "the third component of a unit vector"
        input Real u[3];
        output Real y;
      algorithm
        assert(u * u > 0.5, "not a unit vector");
        y := u[3];
      end along;
      model Axis
        parameter Real n0[3](each fixed = false, start = {0, 1, 0});
        parameter Real n1 = n0[1] "as omc's scalarized JointUSR.n_b: scalars, no start of their own";
        parameter Real n2 = n0[2];
        parameter Real n3 = n0[3];
        parameter Real e[3] = unit({n1, n2, n3});
        Real x(start = 0, fixed = true);
      initial equation
        n0 = {0, 0, 2};
      equation
        der(x) = along(e);
      end Axis;
    end FreeArrayParameter;
  """
  local scode = OMFrontend.translateToSCode(program)
  #= e = {0, 0, 1}: der(x) = 1; e of n0's start, {0, 1, 0}, gave der(x) = 0 =#
  for scalar in (false, true)
    empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("FreeArrayParameter.Axis", scode; scalarize = scalar)
    @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
    local names = [k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Axis")]
    @test length(names) == 1
    local sol = OMBackend.simulate(only(names); tspan = (0.0, 1.0))
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "x")[end] ≈ 1.0 rtol = 1e-8
  end
end
