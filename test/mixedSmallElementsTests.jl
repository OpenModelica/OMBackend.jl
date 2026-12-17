#= The small elements of a solved derivative array that is not small (`IndexReduction.mixedSmallElements`): kept, so
   neither the element view nor the array form puts their values in. MSL PlanarLoops_analytic: of the derivative of
   JointUSR's `rRod_a = resolve2(R, rRod_0)` element 3 is small (`R.T[3, :] * der(rRod_0)`), elements 1 and 2 are not.
   The element view had element 3's value in `body1.z_a[1]`, the array form its reference; the check refused the array
   form ("index reduction does not handle derivatives solved in array form: body1.z_a[1] = ..."), and the model went
   to the backend's scalarization, whose MTK code stopped on JointUSR's assert. Rebuilding that matching in a small
   model failed (an array of different element expressions is solved in pieces, which were kept already): the rule
   is tested on its inputs, the model in the work report (2026-12-17). =#
using Test
import OMBackend

@testset "The small elements of a solved derivative array that is not small" begin
  local IR = OMBackend.OMJLIR
  local IRD = OMBackend.Passes.IndexReduction
  local x = IR.CREF(IR.ComponentRef(:x, IR.T_REAL()), IR.T_REAL())
  #= a value over SUBSTITUTED_VALUE_NODE_LIMIT nodes: x + x + ... + x =#
  local large::IR.Expression = x
  for _ in 1:IRD.SUBSTITUTED_VALUE_NODE_LIMIT
    large = IR.BINARY(large, IR.ADD, x, IR.T_REAL())
  end
  local short::IR.Expression = IR.BINARY(x, IR.MUL, IR.REAL(2.0), IR.T_REAL())
  @test IRD.valueIsLarge(large)
  @test !IRD.valueIsLarge(short)
  local name = (s::String) -> Symbol(s)
  local template = IRD.SolvedTemplate(x, Symbol[], x)
  #= a: elements 1, 2 large, 3 small; b: all small; c: element 2 kept already; p: a piece (its own rule) =#
  local templates = Dict{Symbol, IRD.SolvedTemplate}(name("\$DER.a") => template, name("\$DER.b") => template,
                                                     name("\$DER.c") => template, name("#piece \$DER.p 1 ") => template)
  local elements = Dict{Symbol, Vector{Symbol}}(
    name("\$DER.a") => [name("\$DER.a[1]"), name("\$DER.a[2]"), name("\$DER.a[3]")],
    name("\$DER.b") => [name("\$DER.b[1]"), name("\$DER.b[2]")],
    name("\$DER.c") => [name("\$DER.c[1]"), name("\$DER.c[2]")],
    name("\$DER.p") => [name("\$DER.p[1]"), name("\$DER.p[2]")])
  local namesOf = Dict{Symbol, Vector{Symbol}}(name("#piece \$DER.p 1 ") => [name("\$DER.p[1]")])
  local values = Dict{Symbol, IRD.DerivativeValue}(
    name("\$DER.a[1]") => large, name("\$DER.a[2]") => large, name("\$DER.a[3]") => short,
    name("\$DER.b[1]") => short, name("\$DER.b[2]") => short,
    name("\$DER.c[1]") => large, name("\$DER.c[2]") => short,
    name("\$DER.p[1]") => short)
  local solution = IRD.DerivativeSolution(values, Dict{Symbol, Int}(), Dict{Symbol, Set{Symbol}}(),
                                          Dict{Symbol, IRD.DerivativeValue}())
  local small = Set{Symbol}([name("\$DER.b"), name("#piece \$DER.p 1 ")])
  local kept = Set{Symbol}([name("\$DER.c[2]")])
  @test IRD.mixedSmallElements(templates, namesOf, kept, small, solution, elements) == [name("\$DER.a[3]")]
  #= nothing kept: c's small element too =#
  @test sort(IRD.mixedSmallElements(templates, namesOf, Set{Symbol}(), small, solution, elements)) ==
        sort([name("\$DER.a[3]"), name("\$DER.c[2]")])
end
