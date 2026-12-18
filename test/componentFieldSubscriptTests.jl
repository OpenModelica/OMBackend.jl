#= A field of a component array subscripted on its own dimensions, as OMCompiler's flat model writes a component
   array's equations (ScalableTestSuite PowerSystemStepLoad: `generator.p = generator.T_s_b[1]`,
   `generator.T_s = generator.T_s_b[{2, 3, 4, 5}]`, `generator[4]`, `T_s_b[5]`): the subscripts are the field's, each
   component's dimension whole. Before, `[1]` took the first component (`generator[1].T_s_b`) and the array route
   declined the model ("the element generator.T_s_b[5, 1] outside the array's dimensions [4, 5]"). =#
using Test
import OMBackend

@testset "A component array's field subscripted on its own dimensions" begin
  local IR = OMBackend.OMJLIR
  local P = OMBackend.Passes
  local realArray = (n::Int) -> IR.T_ARRAY(IR.T_REAL(), IR.Dimension[IR.DIM_SIZE(n)])
  local index = (k::Int) -> IR.INDEX(IR.INTEGER(k))
  local iterator = (s::String) -> IR.INDEX(IR.CREF(IR.ComponentRef(Symbol(s), IR.T_INTEGER()), IR.T_INTEGER()))
  local generator = IR.CrefPart(:generator, IR.Subscript[], realArray(4))
  #= generator.T_s_b[1]: [:, 1] =#
  local first = IR.ComponentRef(IR.CrefPart[generator, IR.CrefPart(:T_s_b, IR.Subscript[index(1)], realArray(5))])
  local subs = P.allSubscripts(first)
  @test length(subs) == 2 && subs[1] isa IR.WHOLE && subs[2] == index(1)
  #= the passes' field of a record array subscripted at its end (`c.p.T[2]`, T a scalar): in order, as before =#
  local field = IR.ComponentRef(IR.CrefPart[IR.CrefPart(:c, IR.Subscript[], realArray(3)),
                                            IR.CrefPart(:T, IR.Subscript[index(2)], IR.T_REAL())])
  @test P.allSubscripts(field) == IR.Subscript[index(2)]
  #= a component subscripted: in order =#
  local element = IR.ComponentRef(IR.CrefPart[IR.CrefPart(:generator, IR.Subscript[index(2)], realArray(4)),
                                              IR.CrefPart(:T_s_b, IR.Subscript[index(1)], realArray(5))])
  @test P.allSubscripts(element) == IR.Subscript[index(2), index(1)]
  #= a derivative's reference has its subscripts at the last part, the leading ones: $DER.c.x[$i] is der(c[$i].x)
     (c[2], x[3]), in order, not [:, $i] (OMCompiler's `for $i in 1:2 loop der(c[$i].x) = ...`: the element 3 of
     component 1 was $DER.c.x[3, 1], outside [2, 3]) =#
  local derivative = IR.derivativeCref(IR.ComponentRef(IR.CrefPart[IR.CrefPart(:c, IR.Subscript[], realArray(2)),
                                                                   IR.CrefPart(:x, IR.Subscript[iterator("\$i")], realArray(3))]))
  @test P.allSubscripts(derivative) == IR.Subscript[iterator("\$i")]
  #= the same reference without the derivative: the field's own subscript, each component whole =#
  local plain = P.allSubscripts(IR.ComponentRef(derivative.parts[2:end]))
  @test length(plain) == 2 && plain[1] isa IR.WHOLE && plain[2] == iterator("\$i")
  #= generator.T_s_b[{2, 3, 4, 5}][$i1, $i2] at $i1 = 3, $i2 = 2: generator[3].T_s_b[3] =#
  local slice = IR.SLICE(IR.ARRAY(IR.Expression[IR.INTEGER(k) for k in 2:5],
                                  IR.T_ARRAY(IR.T_INTEGER(), IR.Dimension[IR.DIM_SIZE(4)])))
  local sliced = IR.SUBSCRIPTED(IR.CREF(IR.ComponentRef(IR.CrefPart[generator, IR.CrefPart(:T_s_b, IR.Subscript[slice], realArray(5))]),
                                        realArray(4)),
                                IR.Subscript[iterator("\$i1"), iterator("\$i2")], IR.T_REAL())
  local at = P.IndexReduction.slicedElement(sliced, Dict(Symbol("\$i1") => 3, Symbol("\$i2") => 2))
  @test at !== nothing && string(at) == "generator[3].T_s_b[3]"
end
