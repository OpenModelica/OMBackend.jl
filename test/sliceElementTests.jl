#= An array equal to a slice of another (`y = x[2:N]`): the frontend gives it as `y[i] = x[{2, ..., N}][i]` over the
   elements; scalarized, each element reads `x[i + 1]` straight from the slice (`slicedElement`), not by rebuilding
   the slice at each element (ScalableTestSuite SimpleAdvection: quadratic in N). =#
using Test
import OMBackend
import OMFrontend

const _IR = OMBackend.OMJLIR
const _IX = OMBackend.Passes.IndexReduction

@testset "An array equal to a slice of another" begin
  @testset "slicedElement" begin
    local xty = _IR.T_ARRAY(_IR.T_REAL(), _IR.Dimension[_IR.DIM_SIZE(5)])
    local values = Dict{Symbol, Int}(:i => 2)
    local at(slice) = _IR.SUBSCRIPTED(
      _IR.CREF(_IR.ComponentRef([_IR.CrefPart(:x, _IR.Subscript[_IR.SLICE(slice)], xty)]), xty),
      _IR.Subscript[_IR.INDEX(_IR.CREF(_IR.ComponentRef([_IR.CrefPart(:i, _IR.Subscript[], _IR.T_INTEGER())]), _IR.T_INTEGER()))],
      _IR.T_REAL())
    local index(c) = only(only(c.cref.parts).subscripts).exp.value
    local literal = _IR.ARRAY(_IR.Expression[_IR.INTEGER(k) for k in 2:5], xty)
    @test index(_IX.slicedElement(at(literal), values)) == 3
    local range = _IR.RANGE(_IR.INTEGER(5), _IR.INTEGER(-1), _IR.INTEGER(2), xty)
    @test index(_IX.slicedElement(at(range), values)) == 4
    #= out of the slice, or an index not known: left to the general path =#
    @test _IX.slicedElement(at(literal), Dict{Symbol, Int}(:i => 5)) === nothing
    @test _IX.slicedElement(at(literal), Dict{Symbol, Int}(:j => 1)) === nothing
  end

  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package SliceElement
      model Shifted
        parameter Integer N = 6;
        parameter Real x0[N] = {k for k in 1:N};
        Real x[N](start = x0, each fixed = true);
        Real y[N - 1](start = x0[2:N]);
      equation
        for i in 1:N loop
          der(x[i]) = -x[i];
        end for;
        y = x[2:N];
      end Shifted;
    end SliceElement;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("SliceElement.Shifted", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Shifted"))
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  #= y[i] = x[i + 1] = (i + 1) e^-t =#
  for i in 1:5
    @test OMBackend.variableValues(sol, "y[$i]")[end] ≈ (i + 1) * exp(-1.0) rtol = 1e-4
  end
end
