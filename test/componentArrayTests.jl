#= The forms of omc's flat model of an array of components with its arrays kept (Passes.elementsOfComponentArrays!):
   an if-equation's condition as the array of all the components' values (MSL Fluid's `mediums`), a value filled with an
   expression of a component's iterator (IncompressibleFluidNetwork's T_degC), a subscript that reads all the components
   (Digital Counter). OMFrontend writes none of them: the equations of Models/ComponentArrays.mo are rewritten into them.
   Exact solution: x = exp(-t), q = 2 x. =#
using Test
import OMBackend
import OMFrontend

@testset "omc's arrays of components" begin
  local IR = OMBackend.OMJLIR
  local P = OMBackend.Passes
  local name = "ComponentArrays.Cells"
  local scode = OMFrontend.translateToSCode(OMFrontend.parseFile(joinpath(@__DIR__, "Models", "ComponentArrays.mo")))
  local lowered = () -> begin
    local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, scode; scalarize = false)
    OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache))
  end
  local ref = (parts...) -> IR.CREF(IR.ComponentRef(IR.CrefPart[parts...]), IR.T_REAL())
  local iteratorRef = (n::Symbol) -> IR.CREF(IR.ComponentRef(IR.CrefPart[IR.CrefPart(n, IR.Subscript[], IR.T_INTEGER())]), IR.T_INTEGER())
  local arrayType = (ty, sizes...) -> IR.T_ARRAY(ty, IR.Dimension[IR.DIM_SIZE(n) for n in sizes])
  local flags = (values...) -> IR.ARRAY(IR.Expression[IR.BOOLEAN(v) for v in values], arrayType(IR.T_BOOLEAN(), length(values)))
  #= the for-equation over `\$i1`, its body in an if-equation of `condition` =#
  local inIf = (eq, condition) -> begin
    local renamed = x -> (x isa IR.CREF && length(x.cref.parts) == 1 && x.cref.name === eq.iterator.name) ? iteratorRef(Symbol("\$i1")) : x
    local body = IR.Equation[IR.mapEquation!(renamed, IR.copyEquation(b)) for b in eq.body]
    IR.FOR_EQUATION(IR.Iterator(Symbol("\$i1"), eq.iterator.range),
                    IR.Equation[IR.IF_EQUATION(IR.EquationBranch[IR.EquationBranch(condition, body)], IR.Equation[], eq.source, eq.attributes)],
                    eq.source, eq.attributes)
  end
  local isLoop = eq -> eq isa IR.FOR_EQUATION
  local final = (lower, x) -> begin
    OMBackend.forgetModel(name)
    @test OMBackend.translate(lower, name; scalarize = false) !== nothing
    @test OMBackend.canonicalName(name) in OMBackend.ARRAY_PRESERVE_DE_MODELS
    OMBackend.variableValues(OMBackend.simulate(OMBackend.canonicalName(name); tspan = (0.0, 1.0)), x)[end]
  end

  @testset "a condition of all the components" begin
    local withIfs = () -> begin
      local m = lowered()
      local equations = m.continuous[1].equations
      map!(eq -> isLoop(eq) ? inIf(eq, flags(true, true)) : eq, equations, equations)
      m
    end
    local m = P.runPasses!(withIfs(); through = "foldConstantConditions")
    @test !any(eq -> isLoop(eq) && any(b -> b isa IR.IF_EQUATION, eq.body), m.continuous[1].equations)
    @test isapprox(final(withIfs, "q[2]"), 2 * exp(-1.0); rtol = 1e-4)
    #= values that differ: the component's element; an array of another size as it is =#
    local iterators = IR.Iterator[IR.Iterator(Symbol("\$i1"), IR.RANGE(IR.INTEGER(1), nothing, IR.INTEGER(2), arrayType(IR.T_INTEGER(), 2)))]
    @test P._conditionElement(flags(false, false), iterators) == IR.BOOLEAN(false)
    @test P._conditionElement(flags(true, false), iterators) isa IR.SUBSCRIPTED
    @test P._conditionElement(flags(true, true, true), iterators) isa IR.ARRAY
    @test P._constantValue(P._withIterators(P._conditionElement(flags(true, false), iterators), Dict(Symbol("\$i1") => 2)),
                           Dict{Symbol, IR.Expression}()) == IR.BOOLEAN(false)
  end

  @testset "a fill of a component's iterator" begin
    local filled = () -> begin
      local m = lowered()
      local k = findfirst(eq -> isLoop(eq) && occursin("q", IR.toString(eq)), m.continuous[1].equations)
      deleteat!(m.continuous[1].equations, k)
      local x = ref(IR.CrefPart(:x, IR.Subscript[IR.INDEX(iteratorRef(Symbol("\$c1")))], arrayType(IR.T_REAL(), 2)))
      m.variables[:q].binding = IR.CALL(:fill, IR.Expression[IR.BINARY(IR.REAL(2.0), IR.MUL, x, IR.T_REAL()), IR.INTEGER(2)],
                                        arrayType(IR.T_REAL(), 2), IR.BUILTIN_CALL)
      m
    end
    @test P.elementsOfComponentArrays!(filled()).variables[:q].binding isa IR.ARRAY_CONSTRUCTOR
    @test isapprox(final(filled, "q[2]"), 2 * exp(-1.0); rtol = 1e-4)
  end

  @testset "a subscript of all the components" begin
    local component = IR.CrefPart(:c, IR.Subscript[], arrayType(IR.T_REAL(), 2))
    local two = IR.Subscript[IR.INDEX(IR.INTEGER(2))]
    local element = IR.SUBSCRIPTED(ref(component, IR.CrefPart(:y, IR.Subscript[], IR.T_REAL())), two, IR.T_REAL())
    local table = IR.ARRAY(IR.Expression[IR.REAL(1.0), IR.REAL(2.0)], arrayType(IR.T_REAL(), 2))
    local pick = i -> IR.SUBSCRIPTED(table, IR.Subscript[IR.INDEX(i)], IR.T_REAL())
    @test P._isComponentElement(element)
    local own = P._subscriptsOfComponent(pick(ref(component, IR.CrefPart(:i, IR.Subscript[], IR.T_REAL()))), element)
    @test IR.toString(own) == "{1.0, 2.0}[c[2].i]"
    #= a variable of no component of c stays =#
    local other = pick(ref(IR.CrefPart(:n, IR.Subscript[], IR.T_REAL())))
    @test P._subscriptsOfComponent(other, element) === other
  end

  @testset "slices of literal indices, constructors of several iterators, negated fills" begin
    local R = P.IndexReduction
    local indices = (ks...) -> IR.ARRAY(IR.Expression[IR.INTEGER(k) for k in ks], arrayType(IR.T_INTEGER(), length(ks)))
    @test R.evenIndices(indices(1)) == 1:1
    @test R.evenIndices(indices(2, 4, 6)) == 2:2:6
    @test R.evenIndices(indices(1, 2, 4)) === nothing
    #= the last iterator is the first dimension =#
    local range = n -> IR.RANGE(IR.INTEGER(1), nothing, IR.INTEGER(n), arrayType(IR.T_INTEGER(), n))
    local body = IR.BINARY(IR.BINARY(IR.INTEGER(10), IR.MUL, iteratorRef(:i), IR.T_INTEGER()), IR.ADD, iteratorRef(:j), IR.T_INTEGER())
    local constructor = IR.ARRAY_CONSTRUCTOR(body, IR.Iterator[IR.Iterator(:j, range(2)), IR.Iterator(:i, range(3))], arrayType(IR.T_INTEGER(), 3, 2))
    local at = R.constructorAt(constructor, IR.Subscript[IR.INDEX(IR.INTEGER(3)), IR.INDEX(IR.INTEGER(1))])
    @test R.foldInteger(at) == 31
    local fill = IR.CALL(:fill, IR.Expression[IR.REAL(1.5), IR.INTEGER(2)], arrayType(IR.T_REAL(), 2), IR.BUILTIN_CALL)
    @test IR.toString(R.negatedStart(fill)) in ("fill(-1.5, 2)", "fill((-1.5), 2)")
  end

  @testset "a scalar in an equation of arrays, a derivative of a negated variable, loops of a clocked partition" begin
    local R = P.IndexReduction
    #= `time = mean.t0` of a Real[2] mean.t0: time at each element; a variable of an array of components, a Real by its
       type, is not a scalar =#
    @test R.isScalarValue(ref(IR.CrefPart(:time, IR.Subscript[], IR.T_REAL())))
    local component = IR.CrefPart(:c, IR.Subscript[], arrayType(IR.T_REAL(), 2))
    @test !R.isScalarValue(ref(component, IR.CrefPart(:y, IR.Subscript[], IR.T_REAL())))
    #= der(-x)[2] is -der(x)[2]; of a dummy state its derivative's variable =#
    local m = lowered()
    local x = IR.CREF(IR.ComponentRef(:x, arrayType(IR.T_REAL(), 2)), arrayType(IR.T_REAL(), 2))
    local der = e -> IR.CALL(:der, IR.Expression[e], arrayType(IR.T_REAL(), 2), IR.BUILTIN_CALL)
    local cx = P.ElementContext(m.variables, Set{Symbol}())
    local second = e -> IR.SUBSCRIPTED(e, IR.Subscript[IR.INDEX(IR.INTEGER(2))], IR.T_REAL())
    local negated = P.elementFormExp(second(der(IR.UNARY(IR.UMINUS, x, arrayType(IR.T_REAL(), 2)))), cx)
    @test negated isa IR.UNARY && !IR.anyExp(e -> e isa IR.UNARY, negated.exp)
    #= a for-equation of a clocked partition as its body at each value =#
    local loop = first(filter(isLoop, m.continuous[1].equations))
    local unrolled = P.unrolledLoops(IR.Equation[loop])
    @test length(unrolled) == 2 && all(eq -> eq isa IR.SCALAR_EQUATION, unrolled)
  end

  @testset "a torn loop does not divide by a round-off literal" begin
    #= N = Complex(7.5e-17, 1.22) of a phase: `V_m.re = 4.8e-17 * i` is not solved for i (MSL SMEE_DOL: 25.09 A for 26.68) =#
    local D = OMBackend.SimCode.Domains
    local solved = first(P.IndexReduction.solvedInArrays(OMBackend.reducedArrayModel(lowered, OMBackend.canonicalName(name))))
    P.arrayCodeForm!(solved)
    local g = D.domainSystem(OMBackend.SimCode.lowerArraySystem(solved)).g
    local divides = value -> D._nonzeroDivisors(g, D.IR[D.Lit(value)], g.classes[1], 1)
    @test !divides(4.8e-17)
    @test !divides(0.0)
    @test divides(1.0e-12)
  end

  @testset "external objects of an array of components" begin
    #= `c[2].table`, `c[2].id = Table.constructor(c[\$c1].name, c[\$c1].data)`: a variable per element (MSL CCCV_Stack) =#
    local m = lowered()
    local objectType = IR.T_EXTERNAL_OBJECT(:Table)
    local component = (field, at, ty) -> IR.CREF(IR.ComponentRef(IR.CrefPart[
      IR.CrefPart(:c, at, arrayType(IR.T_REAL(), 2)), IR.CrefPart(field, IR.Subscript[], ty)]), ty)
    local declare = (field, ty, element, binding) -> push!(m.variables, IR.Variable(component(field, IR.Subscript[], element).cref, ty,
      IR.PARAMETER(), binding, IR.NO_ATTRIBUTES, IR.NO_DIRECTION, false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :model))
    declare(:data, arrayType(IR.T_REAL(), 2, 3), arrayType(IR.T_REAL(), 3), nothing)
    declare(:name, arrayType(IR.T_STRING(), 2), IR.T_STRING(),
            IR.CALL(:fill, IR.Expression[IR.STRING("t"), IR.INTEGER(2)], arrayType(IR.T_STRING(), 2), IR.BUILTIN_CALL))
    local c1 = IR.Subscript[IR.INDEX(iteratorRef(Symbol("\$c1")))]
    local call = IR.CALL(Symbol("Table.constructor"), IR.Expression[component(:name, c1, IR.T_STRING()), component(:data, c1, arrayType(IR.T_REAL(), 3))],
                         objectType, IR.CallAttributes(false, false, false))
    local over = IR.Iterator[IR.Iterator(Symbol("\$c1"), IR.RANGE(IR.INTEGER(1), nothing, IR.INTEGER(2), arrayType(IR.T_INTEGER(), 2)))]
    declare(:id, arrayType(objectType, 2), objectType, IR.ARRAY_CONSTRUCTOR(call, over, arrayType(objectType, 2)))
    P.splitObjectArrays!(m)
    local objects = [v for v in m.variables if v.ty isa IR.T_EXTERNAL_OBJECT]
    @test length(objects) == 2
    local arguments = objects[2].binding.arguments
    @test arguments[1] isa IR.STRING && arguments[1].value == "t"
    @test arguments[2] isa IR.ARRAY && length(arguments[2].elements) == 3
    @test occursin("2", IR.toString(arguments[2].elements[3])) && occursin("3", IR.toString(arguments[2].elements[3]))
  end
end

#= OMFrontend's equation of a component of an array, `j.fixed.phi0 = j.fixed.phi`, whose references are Real by type (the
   variables are Real[2]): a for-equation over the components, each element's, not of the arrays whole. ScalableTestSuite's
   FlexibleBeamModelica and StringModelica (`revolute[N]`) were refused by 2.3.3. =#
@testset "an equation of every component of an array" begin
  local scode = OMFrontend.translateToSCode(OMFrontend.parseFile(joinpath(@__DIR__, "Models", "ComponentArrays.mo")))
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ComponentArrays.Joints", scode; scalarize = false)
  local lowered = () -> OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache))
  local equations = string.(OMBackend.Passes.runPassesKeepingArrays!(lowered()).continuous[1].equations)
  @test any(eq -> occursin("j[\$i1].fixed.phi = j[\$i1].fixed.phi0;", eq), equations)
  #= an element of a part it subscripts itself (`j.c[1].phi` of `j[2].c[2].phi`): the other part's dimension =#
  local IR = OMBackend.OMJLIR
  local of2 = IR.T_ARRAY(IR.T_REAL(), IR.Dimension[IR.DIM_SIZE(2)])
  local part = (n, at, ty) -> IR.CrefPart(n, IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in at], ty)
  local own = IR.ComponentRef(IR.CrefPart[part(:j, Int[], of2), part(:c, Int[], of2), part(:phi, Int[], IR.T_REAL())])
  local read = IR.ComponentRef(IR.CrefPart[part(:j, Int[], IR.T_REAL()), part(:c, [1], of2), part(:phi, Int[], IR.T_REAL())])
  local at = IR.Subscript[IR.INDEX(IR.INTEGER(2))]
  local named = OMBackend.Passes.IndexReduction.withComponentSubscripts(read, own, at)
  @test IR.toString(IR.CREF(named, IR.T_REAL())) == "j[2].c[1].phi"
  @test OMBackend.Passes.IndexReduction.withComponentSubscripts(read, own, IR.Subscript[at; at]) === nothing
  OMBackend.forgetModel("ComponentArrays.Joints")
  @test OMBackend.translate(lowered, "ComponentArrays.Joints"; scalarize = false) !== nothing
  local name = OMBackend.canonicalName("ComponentArrays.Joints")
  @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS && !haskey(OMBackend.ARRAY_PATH_REASONS, name)
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1.0e-8, abstol = 1.0e-8)
  @test isapprox([OMBackend.variableValues(sol, "j[$(k)].rel")[end] for k in 1:2], cos.([1.0, 2.0]); rtol = 1.0e-5)
end
