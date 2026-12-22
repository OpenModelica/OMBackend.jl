#= OMBackend's index reduction (Passes.IndexReduction) step by step on small models
   (Models/IndexReduction.mo): the plan's outcome, differentiations and states (explain), the
   choice of states, the folding of known values, symbolic partial derivatives, the commit to
   OMJLIR, the derivative unknowns solved for, a simulation, and MTK's path with the switch off. The OMJL suite checks such models'
   values against analytic solutions and OpenModelica's states. =#
const INDEX_REDUCTION_FILE = joinpath(@__DIR__, "Models", "IndexReduction.mo")
const _INDEX_REDUCTION_SCODE = Ref{Any}(nothing)
const _IRd = OMBackend.Passes.IndexReduction
const _Ev = OMBackend.Passes.Evaluation
const _IRM = OMBackend.OMJLIR

"The flat model of `IndexReduction.<name>` and its functions."
function _irFlat(name::String)::Tuple
  _INDEX_REDUCTION_SCODE[] === nothing &&
    (_INDEX_REDUCTION_SCODE[] = OMFrontend.translateToSCode(OMFrontend.parseFile(INDEX_REDUCTION_FILE)))
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("IndexReduction." * name, _INDEX_REDUCTION_SCODE[])
  return (fm, OMFrontend.cacheToFunctionList(cache))
end

"The OMJLIR model of `IndexReduction.<name>` before index reduction (the passes through the last)."
function _irUnreduced(name::String)::_IRM.Model
  local (fm, functions) = _irFlat(name)
  local model = OMBackend.lowerFlatModel(fm; functions = functions)
  return OMBackend.Passes.runPasses!(model; through = first(last(OMBackend.Passes.PIPELINE)))
end

"The flat model of `IndexReduction.<name>` with its arrays kept (`scalarize = false`) and its functions."
function _irArrayFlat(name::String)::Tuple
  _INDEX_REDUCTION_SCODE[] === nothing &&
    (_INDEX_REDUCTION_SCODE[] = OMFrontend.translateToSCode(OMFrontend.parseFile(INDEX_REDUCTION_FILE)))
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("IndexReduction." * name, _INDEX_REDUCTION_SCODE[]; scalarize = false)
  return (fm, OMFrontend.cacheToFunctionList(cache))
end

"The OMJLIR model of `IndexReduction.<name>` with its arrays kept, before index reduction (`runPassesKeepingArrays!`, as translate)."
function _irArrayUnreduced(name::String)::_IRM.Model
  local (fm, functions) = _irArrayFlat(name)
  local model = OMBackend.lowerFlatModel(fm; functions = functions)
  return OMBackend.Passes.runPassesKeepingArrays!(model)
end

"The values of `names` at the end of a simulation of `IndexReduction.<name>` to `stop`, scalarized or with its arrays kept."
function _irArraySimulate(name::String, names::Vector{String}, stop::Float64; kept::Bool)::Vector{Float64}
  local (fm, functions) = kept ? _irArrayFlat(name) : _irFlat(name)
  OMBackend.translate(fm; functionList = functions, scalarize = !kept)
  #= tight tolerances: the arrays-kept model may take another path (array code) than the scalarized one =#
  local sol::OMBackend.DifferentialEquations.SciMLBase.AbstractODESolution = OMBackend.simulate(OMBackend.canonicalName("IndexReduction." * name); tspan = (0.0, stop),
                                      reltol = 1e-10, abstol = 1e-10)
  @test sol.retcode == ReturnCode.Success
  return Float64[OMBackend.variableValues(sol, n)[end] for n in names]
end

#= A test's own models written beside it, `Modelica"""..."""` as in arrayPathTests.jl =#
const var"@Modelica_str" = OMFrontend.OpenModelicaParser.var"@Modelica_str"

"The OMJLIR model of the model `name` of the Modelica text `program` before index reduction (as `_irUnreduced`)."
function _irUnreducedOf(program, name::String)::_IRM.Model
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(program))
  local model = OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache))
  return OMBackend.Passes.runPasses!(model; through = first(last(OMBackend.Passes.PIPELINE)))
end

"The values of `names` at the end of a simulation of the model `name` of `program` to `stop`, scalarized or with its arrays kept."
function _irSimulateOf(program, name::String, names::Vector{String}, stop::Float64; kept::Bool)::Vector{Float64}
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(program); scalarize = !kept)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = !kept)
  local sol::OMBackend.DifferentialEquations.SciMLBase.AbstractODESolution =
    OMBackend.simulate(OMBackend.canonicalName(name); tspan = (0.0, stop), reltol = 1e-10, abstol = 1e-10)
  @test sol.retcode == ReturnCode.Success
  return Float64[OMBackend.variableValues(sol, n)[end] for n in names]
end

"explain of `IndexReduction.<name>`."
function _irExplain(name::String)::_IRd.Explanation
  local (fm, functions) = _irFlat(name)
  return OMBackend.explainIndexReduction(fm; functionList = functions)
end

_irStates(name::String)::Vector{String} = sort(String.(_irExplain(name).states))

"The scalar equation of `model`'s partition whose left-hand side is the variable `name`."
_irEquationOf(eqs::Vector{_IRM.Equation}, name::Symbol)::_IRM.SCALAR_EQUATION =
  only(filter(eq -> eq isa _IRM.SCALAR_EQUATION && eq.lhs isa _IRM.CREF && eq.lhs.cref.name === name, eqs))

"""
The derivative variables of `model` (by the kinds, `antiderivatives`) and the references to them or their elements
that do not have their derivative part first (`IR.isDerivativeCref`).
"""
function _irDerivativeRefViolations(model::_IRM.Model)::Vector{Symbol}
  local anti::Dict{Symbol, Symbol} = _IRd.antiderivatives(model.variables)
  local out::Vector{Symbol} = Symbol[v.name for v in model.variables if haskey(anti, v.name) && !_IRM.isDerivativeCref(v.cref)]
  for p in model.continuous, eq in Iterators.flatten((p.equations, p.initialEquations))
    _IRM.foreachExp(eq) do x::_IRM.Expression
      x isa _IRM.CREF || return nothing
      local name::Symbol = _IRM.hasSubscripts(x.cref) && !haskey(model.variables, x.cref.name) ?
        OMBackend.Passes.unsubscriptedName(x.cref) : x.cref.name
      (haskey(anti, name) && !_IRM.isDerivativeCref(x.cref)) && push!(out, x.cref.name)
      nothing
    end
  end
  return out
end

@testset "Index reduction" begin
  @testset "explain: outcome, differentiations, states" begin
    @test _irExplain("Index1").outcome === :index1
    #= as written (the aliases not substituted): phi1 = phi2 twice (positions to accelerations), the velocity
       definitions once =#
    local e = withenv(() -> _irExplain("RigidInertias"), "OMBACKEND_ALIAS_SUBSTITUTION" => "false")
    @test e.outcome === :reduced
    @test sort(last.(e.differentiated)) == [1, 1, 2]
    @test any(p -> occursin("phi1 = phi2", first(p)) && last(p) == 2, e.differentiated)
    @test sort(String.(e.states)) == ["phi1", "w1"]
    local report = sprint(show, MIME("text/plain"), e)
    @test occursin("index 3, 2 states", report)
    @test occursin("states: phi1, w1", report)
  end

  @testset "aliases read through one representative (OMBACKEND_ALIAS_SUBSTITUTION)" begin
    #= phi2 = phi1 substituted: der(phi1) = w2 with der(phi1) = w1, index 2 (the velocity definitions once); phi2
       algebraic, its equation kept; the same states =#
    local e = withenv(() -> _irExplain("RigidInertias"), "OMBACKEND_ALIAS_SUBSTITUTION" => "true")
    @test sort(last.(e.differentiated)) == [1, 1]
    @test sort(String.(e.states)) == ["phi1", "w1"]
    local (fm, functions) = _irFlat("RigidInertias")
    local model = withenv(() -> OMBackend.omjlirModel(fm; functionList = functions), "OMBACKEND_ALIAS_SUBSTITUTION" => "true")
    @test model.variables[:phi2].kind isa _IRM.ALGEBRAIC
    @test !haskey(model.variables, Symbol("\$DER.phi2"))
    @test any(eq -> eq isa _IRM.SCALAR_EQUATION && eq.lhs isa _IRM.CREF && eq.rhs isa _IRM.CREF &&
                    Set([eq.lhs.cref.name, eq.rhs.cref.name]) == Set([:phi1, :phi2]), only(model.continuous).equations)
    #= a capacitor loop whose only constraint is the alias v1 = v2: planned as written (index 1 once substituted) =#
    @test withenv(() -> _irStates("CapacitorLoop"), "OMBACKEND_ALIAS_SUBSTITUTION" => "true") == ["v1"]
    #= the model left as written where nothing is reduced =#
    local (fm1, functions1) = _irFlat("Index1")
    local index1 = OMBackend.omjlirModel(fm1; functionList = functions1)
    @test index1.variables[:x].kind isa _IRM.STATE
    #= derivative variables by their kinds, not their names: x, its derivative v (a state, second order), v's a =#
    local real = (name::Symbol, kind::_IRM.VariableKind) ->
      _IRM.Variable(name, _IRM.T_REAL(), kind, nothing, _IRM.NO_ATTRIBUTES, _IRM.NO_DIRECTION, false, _IRM.NOT_CONNECTOR,
                    _IRM.NO_SOURCE, :model)
    local chain = _IRM.VariableSet(_IRM.Variable[real(:x, _IRM.STATE(2, :v, true)), real(:v, _IRM.STATE(1, :a, true)),
                                                 real(:a, _IRM.STATE_DER(:v)), real(:y, _IRM.ALGEBRAIC())])
    local antiderivative::Dict{Symbol, Symbol} = _IRd.antiderivatives(chain)
    @test antiderivative == Dict(:v => :x, :a => :v)
    @test _IRd.baseVariable(antiderivative, :a) === :x && _IRd.baseVariable(antiderivative, :y) === :y
    @test _IRd.derivativeChain(chain, :x) == [:v, :a] && isempty(_IRd.derivativeChain(chain, :y))
  end

  @testset "an alias's fixed start merged onto its representative (omc's RemoveSimpleEquations)" begin
    #= y = x and w = -z, y and w fixed, x and z the states and representatives: they take the fixed starts (z
       negated), y and w no longer fixed (MSL ThreeSprings' body1.r_0, fixed and avoid, read through the state
       body1.frame_a.r_0); undoAliases! restores the attributes. Both routes start at x = 2, z = -3 =#
    local program = Modelica"""
      model FixedStartOnAlias "fixed starts on algebraic aliases of states"
        Real x;
        Real y(start = 2.0, fixed = true);
        Real z;
        Real w(start = 3.0, fixed = true);
      equation
        y = x;
        w = -z;
        der(x) = -x;
        der(z) = -z;
      end FixedStartOnAlias;
      """
    local model = _irUnreducedOf(program, "FixedStartOnAlias")
    local partition = only(model.continuous)
    local before = Dict{Symbol, _IRM.VariableAttributes}(n => model.variables[n].attributes for n in (:x, :y, :z, :w))
    local undo = _IRd.substituteAliases!(model, partition)
    @test _IRd.fixedStart(model.variables[:x]) && _IRd.fixedStart(model.variables[:z])
    @test !_IRd.fixedStart(model.variables[:y]) && !_IRd.fixedStart(model.variables[:w])
    @test model.variables[:x].attributes.start === before[:y].start
    @test model.variables[:z].attributes.start == _IRd.negatedStart(before[:w].start)
    _IRd.undoAliases!(model, partition, undo)
    @test all(n -> model.variables[n].attributes === before[n], (:x, :y, :z, :w))
    for kept in (false, true)
      @test _irSimulateOf(program, "FixedStartOnAlias", ["x", "z"], 1.0; kept = kept) ≈ [2.0, -3.0] ./ exp(1) atol = 1e-8
    end
  end

  @testset "the choice of states" begin
    #= StateSelect.always kept; one capacitor of a loop; the variable inside the nonlinear
       function (phi of x = L*sin(phi)); of two aliases the fixed one; an always variable the
       model does not differentiate made a state; a constraint through a function's derivative =#
    @test _irStates("RigidInertiasAlways") == ["phi2", "w2"]
    @test _irStates("CapacitorLoop") == ["v1"]
    @test _irStates("PendulumAngle") == ["phi", "phid"]
    @test _irStates("FixedAlias") == ["phi", "w"]
    @test _irStates("AlwaysUndifferentiated") == ["phi1", "w"]
    @test _irStates("FunctionConstraint") == ["x1"]
  end

  @testset "a generic point that keeps explicit relations: two angles of one rotor (MSL ActuatorWithNoise)" begin
    #= a current reference rotated by the controller's angle, back by the machine's: iR[1] = 0 only where the two
       agree, so a choice regular at a point that moves them apart (each variable's own offset) is singular on the
       trajectory; the propagated point solves each for its equation =#
    #= the rotor's angle, not the machine's (gamma = p * phi): its derivative the model's own equations read =#
    @test _irStates("RotatedCurrents") == ["iR[2]", "phi", "w"]
    local model = _irUnreduced("RotatedCurrents")
    local partition = model.continuous[1]
    local p = _IRd.plan(model, partition)
    local values = _Ev.StartValues(model.variables, model.functions)
    local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
    local point = _IRd.propagatedValues(p.structure, _Ev.withKnownValues(model, partition), p.differentiated, functions,
                                        values, _IRd.naturalDerivatives(p.structure))
    local derivative = (n::Symbol) -> Symbol("\$DER.", n)
    @test point(:gamma) == point(:gammaC) ≈ 2 * point(:phi)
    @test point(derivative(:gamma)) == point(derivative(:gammaC)) ≈ 2 * point(:w)
    @test abs(point(Symbol("iR[1]"))) < 1e-12
    @test point(Symbol("iR[2]")) ≈ point(:iqRef)
    local plain = _Ev.genericValues(values)
    @test !isapprox(plain(:gamma), plain(:gammaC))
  end

  @testset "start values through functions run on numbers, and parameters an equation defines" begin
    #= R0 = planarFrame(a) becomes initial equations (a binding that reads a parameter); Q0 = frameQuaternion(R0, guess)
       runs an algorithm of array locals, for and while loops and ifs, its sign flipped by the guess (as MSL
       Frames.to_Q for a body's Q_start, MSL GyroscopicEffects) =#
    local model = _irUnreduced("FunctionStart")
    local partition = model.continuous[1]
    local values = _Ev.StartValues(model.variables, model.functions;
                                    equations = vcat(partition.equations, partition.initialEquations))
    @test values(Symbol("R0.T[1,2]")) ≈ sin(0.6)
    @test values(Symbol("R0.T[2,1]")) ≈ -sin(0.6)
    @test values(Symbol("Q0[3]")) ≈ -sin(0.3)
    @test values(Symbol("Q0[4]")) ≈ -cos(0.3)
    @test values(:q) ≈ -sin(0.3)
    #= a function argument (function scaled(k = a + 1.4)), a reduction, an array constructor of two iterators, a
       column assigned by a slice and read by a slice and size, a record's field defaults, a tuple assignment =#
    @test values(:s1) ≈ 12
    @test values(:t1) ≈ 15.25
    #= without the equations, R0 reads its default 0: the quaternion of the zero matrix =#
    @test _Ev.StartValues(model.variables, model.functions)(Symbol("Q0[4]")) ≈ -0.5
    #= a Boolean value as 1 or 0: a relation, its negation (a Boolean parameter's binding; Buildings Movers'
       `haveWMot_nominal = WMot_nominal > eps` had no value, and the models left the array path) =#
    local above = _IRM.RELATION(_IRM.CREF(_IRM.ComponentRef(:s1, _IRM.T_REAL()), _IRM.T_REAL()), _IRM.GREATER, _IRM.REAL(1.0), 0)
    @test _Ev.evaluate(above, values) == 1.0 && _Ev.evaluate(_IRM.LUNARY(_IRM.NOT, above), values) == 0.0
    #= flat values: a matrix product, a record field, an element of an array of a call =#
    local run = _Ev.Interpretation(values)
    local real = (x::Float64) -> _IRM.REAL(x)
    local matrix = (rows::Vector{Vector{Float64}}) ->
      _IRM.ARRAY(_IRM.Expression[_IRM.ARRAY(_IRM.Expression[real(x) for x in r], _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(length(r))]))
                                 for r in rows], _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(length(rows)), _IRM.DIM_SIZE(length(rows[1]))]))
    local product = _IRM.BINARY(matrix([[1.0, 2.0], [3.0, 4.0]]), _IRM.MATRIX_PRODUCT, matrix([[0.0, 1.0], [1.0, 0.0]]),
                                _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(2), _IRM.DIM_SIZE(2)]))
    @test _Ev.toArray(_Ev.valueOf(product, run)) == [2.0 1.0; 4.0 3.0]
  end

  @testset "a constraint through a record a constructor function builds (field bindings, as MSL Complex)" begin
    #= makePhasor's output is defined by its field bindings alone (Complex's 'constructor'.fromReal), scalePhasor
       calls it in its body (Complex's '*'.multiply): both differentiated through their inlined bodies =#
    local e = _irExplain("ConstructorConstraint")
    @test e.outcome === :reduced
    @test sort(String.(e.states)) == ["x1"]
    local (fmC, functionsC) = _irFlat("ConstructorConstraint")
    OMBackend.translate(fmC; functionList = functionsC)
    local solC = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.ConstructorConstraint"); tspan = (0.0, 1.0),
                                         reltol = 1e-8, abstol = 1e-8)
    @test solC(1.0; idxs = :x1) ≈ sin(1) / 4 rtol = 1e-6
    @test solC(1.0; idxs = :x2) ≈ sin(1) / 4 rtol = 1e-6
  end

  @testset "an inlined function's derivative: a function, the record a call computes evaluated once (as IF97's rho_ph)" begin
    #= wrapped(x) := fromAux(x, auxOf(x, phase)), Inline = true; fromAux's derivative excludes the record: wrapped gets
       the derivative wrapped__inlineDer (LowerUtil.withInlineDerivatives), and the index reduction differentiates
       x2 = wrapped(x1) by it. Inlined, the derivative equation passed the call auxOf(x1, 0) to fromAuxDer, which the code
       generation evaluates once per field of the record (MSL MeasuringTemperature 5 times slower). =#
    local (fm, functions) = _irFlat("InlinedRecordDerivative")
    local irFunctions = OMBackend.lowerFunctions(functions)
    local w = only(filter(f -> f.name === Symbol("IndexReduction.wrapped"), irFunctions))
    @test [(a.derivative, a.order, a.excludedInputs) for a in w.derivatives] == [(Symbol("IndexReduction.wrapped__inlineDer"), 1, Int[])]
    local d = only(filter(f -> f.name === Symbol("IndexReduction.wrapped__inlineDer"), irFunctions))
    @test [v.name for v in d.inputs] == [:x, :phase, :x__der]
    @test _irStates("InlinedRecordDerivative") == ["x1"]
    #= the structure's inliner: an annotated function inlines where its inlined form reads no call without a derivative
       (cubic: MultiBody's resolve1 as well, whose calls kept made EngineV6's Jacobian entries nested derivative calls),
       and stays a call where it does (wrapped through auxOf, as IF97's rho_props_ph through waterBaseProp_ph) =#
    local inlinedRhs = name -> begin
      local m = _irUnreduced(name)
      local fs = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in m.functions)
      _IRd.inlineCalls(_irEquationOf(m.continuous[1].equations, :x2).rhs, fs)
    end
    @test !_IRM.anyExp(e -> e isa _IRM.CALL && !e.attributes.builtin, inlinedRhs("FunctionConstraint"))
    local kept = inlinedRhs("InlinedRecordDerivative")
    @test kept isa _IRM.CALL && kept.name === Symbol("IndexReduction.wrapped")
    #= after index reduction no derivative is taken of it any more (`differentiated`, Passes.inlineAfterIndexReduction!):
       it inlines too, the record's call the one call left (MSL IF97's rho_ph and T_ph of one point each computed
       waterBaseProp_ph again: BatchPlant_StandardWater's five loops 16 of them in their residuals, 7 inlined) =#
    local reduced = let m = _irUnreduced("InlinedRecordDerivative")
      _IRd.inlineCalls(_irEquationOf(m.continuous[1].equations, :x2).rhs,
                       Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in m.functions); differentiated = true)
    end
    local userCalls::Vector{Symbol} = Symbol[]
    _IRM.anyExp(e -> (e isa _IRM.CALL && !e.attributes.builtin && push!(userCalls, e.name); false), reduced)
    @test unique(userCalls) == [Symbol("IndexReduction.auxOf")]
    #= solving for derivative unknowns: a derivative function is linear in its derivative inputs, so its partial by
       one is the call with that input's derivative (`derivativeFunctionCall`; R134a's rho_ph_der by der(p)) =#
    local fs = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in _irUnreduced("InlinedRecordDerivative").functions)
    local cref = n -> _IRM.CREF(_IRM.ComponentRef(n), _IRM.T_REAL())
    local derCall = _IRM.CALL(Symbol("IndexReduction.wrapped__inlineDer"), _IRM.Expression[cref(:x1), _IRM.INTEGER(0), cref(:dx)],
                              _IRM.T_REAL(), _IRM.FUNCTION_CALL)
    local partial = _IRd.partialDerivative(_IRM.SCALAR_EQUATION(cref(:y), derCall, _IRM.T_REAL(), _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES),
                                           :dx, fs; derivativeCalls = true)
    @test partial isa _IRM.Expression && _IRM.anyExp(e -> e isa _IRM.CALL && e.name === Symbol("IndexReduction.wrapped__inlineDer"), partial)
    local eqs = OMBackend.omjlirModel(fm; functionList = functions).continuous[1].equations
    local calls = pred -> any(eq -> eq isa _IRM.SCALAR_EQUATION && (_IRM.anyExp(pred, eq.lhs) || _IRM.anyExp(pred, eq.rhs)), eqs)
    @test calls(x -> x isa _IRM.CALL && x.name === Symbol("IndexReduction.wrapped__inlineDer"))
    @test !calls(x -> x isa _IRM.CALL && x.name === Symbol("IndexReduction.fromAuxDer"))
    OMBackend.translate(fm; functionList = functions)
    local sol = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.InlinedRecordDerivative"); tspan = (0.0, 1.0),
                                        reltol = 1e-8, abstol = 1e-8)
    @test sol.retcode == ReturnCode.Success
    #= 2 x1 + x1^2 / 3 = t =#
    @test OMBackend.variableValues(sol, "x1")[end] ≈ 3 * (sqrt(4 / 3) - 1) rtol = 1e-6
  end

  @testset "StateSelect.prefer an artificial state (OMBACKEND_PREFER_STATES)" begin
    #= as OpenModelica (BackendDAECreate.lowerVarkind): x gets a derivative, Pantelides differentiates m = 2 x + x^3, and
       x (prefer) is the state; off, the model is of index 1 with m the state =#
    local on = withenv(() -> _irExplain("PreferredState"), "OMBACKEND_PREFER_STATES" => "true")
    @test on.outcome === :reduced
    @test sort(String.(on.states)) == ["x"]
    @test withenv(() -> _irExplain("PreferredState"), "OMBACKEND_PREFER_STATES" => "false").outcome === :index1
    local (fm, functions) = _irFlat("PreferredState")
    local sol = withenv("OMBACKEND_PREFER_STATES" => "true") do
      OMBackend.translate(fm; functionList = functions)
      OMBackend.simulate(OMBackend.canonicalName("IndexReduction.PreferredState"); tspan = (0.0, 1.0), reltol = 1e-8, abstol = 1e-8)
    end
    @test sol.retcode == ReturnCode.Success
    @test OMBackend.variableValues(sol, "m")[end] ≈ 2 * exp(-1) rtol = 1e-6
    @test OMBackend.variableValues(sol, "x")[end] ≈ 0.3469902420410083 rtol = 1e-6
  end

  @testset "a function without derivative annotation, its body run symbolically" begin
    #= signedSquare's local and if-statement: x2 = if x1 < 0 then -x1^2 else x1^2, differentiated =#
    @test _irStates("IfFunctionConstraint") == ["x1"]
    local (fm, functions) = _irFlat("IfFunctionConstraint")
    OMBackend.translate(fm; functionList = functions)
    local sol = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.IfFunctionConstraint"); tspan = (0.0, 1.0),
                                        reltol = 1e-8, abstol = 1e-8)
    @test sol.retcode == ReturnCode.Success
    #= x1 + x1^2 = t + 2 =#
    @test OMBackend.variableValues(sol, "x1")[end] ≈ (sqrt(13) - 1) / 2 rtol = 1e-6
  end

  @testset "known values folded" begin
    local model = _irUnreduced("KnownValues")
    local folded = _Ev.withKnownValues(model, model.continuous[1])
    local zero = e -> e isa Union{_IRM.REAL, _IRM.INTEGER} && e.value == 0
    #= k = 0: x = k * y is x = 0; c = 0 kept in its own equation; both propagate into z = c * y + x =#
    @test zero(_irEquationOf(folded.equations, :x).rhs)
    @test zero(_irEquationOf(folded.equations, :c).rhs)
    @test zero(_irEquationOf(folded.equations, :z).rhs)
    #= the model is not changed =#
    @test !zero(_irEquationOf(model.continuous[1].equations, :x).rhs)
    #= a when-equation kept as written: the structure reads its target only (`discreteTargets`), the fold of its
       expressions was the cost of large ones (MSL Rectifier12pulseFFT's realFFT at terminal(), 1.1 s a fold) =#
    local withWhen = _irUnreduced("KnownValuesWhen")
    local foldedWhen = _Ev.withKnownValues(withWhen, withWhen.continuous[1])
    local whenOf = (eqs::Vector) -> only(filter(e -> isassigned(eqs, e) && eqs[e] isa _IRM.WHEN_EQUATION, eachindex(eqs)))
    local w = whenOf(foldedWhen.equations)
    @test w == whenOf(withWhen.continuous[1].equations)
    @test string(foldedWhen.equations[w]) == string(withWhen.continuous[1].equations[w])
    @test occursin("k", string(foldedWhen.equations[w])) && zero(_irEquationOf(foldedWhen.equations, :x).rhs)
    #= and simulated: d = pre(d) * y at y > 0.5 (k * c = 0), y = time =#
    local (fmw, fw) = _irFlat("KnownValuesWhen")
    OMBackend.translate(fmw; functionList = fw)
    local solw = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.KnownValuesWhen"); tspan = (0.0, 1.0))
    @test solw.retcode == ReturnCode.Success && isapprox(OMBackend.variableValues(solw, "d")[end], 0.5; atol = 1e-3)
  end

  @testset "copyEquation: the copy mapped in place, the original kept" begin
    #= if c then x = y; else x = 2; end if: the folding maps a copy (`IR.copyEquation`, not `deepcopy`) =#
    local ref = (n::Symbol) -> _IRM.CREF(_IRM.ComponentRef(n), _IRM.T_REAL())
    local eq = (l::_IRM.Expression, r::_IRM.Expression) -> _IRM.SCALAR_EQUATION(l, r, _IRM.T_REAL(), _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES)
    local inner::_IRM.SCALAR_EQUATION = eq(ref(:x), ref(:y))
    local two::_IRM.REAL = _IRM.REAL(2.0)
    local original::_IRM.IF_EQUATION =
      _IRM.IF_EQUATION(_IRM.EquationBranch[_IRM.EquationBranch(ref(:c), _IRM.Equation[inner])], _IRM.Equation[eq(ref(:x), two)],
                       _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES)
    local copied::_IRM.Equation = _IRM.copyEquation(original)
    #= new equations, shared expressions =#
    @test copied !== original && copied.branches[1].equations[1] !== inner
    @test copied.branches[1].condition === original.branches[1].condition && copied.elseEquations[1].rhs === two
    #= y replaced by 1 in the copy only =#
    _IRM.mapEquation!((@nospecialize(e::_IRM.Expression)) -> (e isa _IRM.CREF && e.cref.name === :y) ? _IRM.REAL(1.0) : e, copied)
    @test copied.branches[1].equations[1].rhs == _IRM.REAL(1.0)
    @test inner.rhs isa _IRM.CREF && inner.rhs.cref.name === :y && original.branches[1].equations[1] === inner
    #= anyExp of an equation: the conditions and the nested equations' sides, as foreachExp; stops at the first hit =#
    local isName = (n::Symbol) -> ((@nospecialize(e::_IRM.Expression)) -> e isa _IRM.CREF && e.cref.name === n)
    @test _IRM.anyExp(isName(:c), original) && _IRM.anyExp(isName(:y), original) && !_IRM.anyExp(isName(:z), original)
    @test _IRM.anyExp((@nospecialize(e::_IRM.Expression)) -> e == two, original)
    local visited = Ref(0)
    @test _IRM.anyExp((@nospecialize(e::_IRM.Expression)) -> (visited[] += 1; e isa _IRM.CREF && e.cref.name === :c), original)
    @test visited[] == 1
  end

  @testset "an algorithm's record overwritten field: one equation per variable" begin
    #= p := initPair(k); p.b := p.a + 1: p.b's equation is the later assignment's only (two made the
       system structurally singular, MSL Spice3's Graetz) =#
    local eqs = _irUnreduced("AlgorithmRecordOverwrite").continuous[1].equations
    local lefts = [eq.lhs.cref.name for eq in eqs if eq isa _IRM.SCALAR_EQUATION && eq.lhs isa _IRM.CREF]
    @test count(==(Symbol("p.b")), lefts) == 1
    @test count(==(Symbol("p.a")), lefts) == 1
    @test occursin("p.a + 1", string(_irEquationOf(eqs, Symbol("p.b")).rhs))
  end

  @testset "symbolic partial derivatives" begin
    local model = _irUnreduced("Partials")
    local values = _Ev.StartValues(model.variables, model.functions)
    local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
    local partial = (name, by) -> _Ev.evaluate(_IRd.partialDerivative(_irEquationOf(model.continuous[1].equations, name), by, functions), values)
    #= the residual a - (sin(x) y + x^2 / y), b - (exp(x) log(y) + sqrt(y) x - cos(x y)), at x = 0.5, y = 2 =#
    @test partial(:a, :x) ≈ -(cos(0.5) * 2 + 2 * 0.5 / 2)
    @test partial(:b, :x) ≈ -(exp(0.5) * log(2.0) + sqrt(2.0) + sin(1.0) * 2)
    #= c - (atan2(x, y) + max(x, y) + semiLinear(x, 2, 3) + x / y + x^y): y > x, x >= 0 =#
    @test partial(:c, :x) ≈ -(2 / 4.25 + 0 + 2 + 1 / 2 + 2 * 0.5)
    @test partial(:c, :y) ≈ -(-0.5 / 4.25 + 1 + 0 - 0.5 / 4 + 0.25 * log(0.5))
    #= a - max({x, 2 x, y / 10}), as the array path's scalarized view gives it (the frontend folds a literal array;
       Buildings' borefield ETS): the maximum's derivative, 2 x at x = 0.5, y = 2 =#
    local ref = n -> _IRM.CREF(_IRM.ComponentRef(n), _IRM.T_REAL())
    local arr = _IRM.ARRAY(_IRM.Expression[ref(:x), _IRM.BINARY(_IRM.REAL(2.0), _IRM.MUL, ref(:x), _IRM.T_REAL()),
                                           _IRM.BINARY(ref(:y), _IRM.DIV, _IRM.REAL(10.0), _IRM.T_REAL())],
                           _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3)]))
    local maxEq = _IRM.SCALAR_EQUATION(ref(:a), _IRM.CALL(:max, _IRM.Expression[arr], _IRM.T_REAL(), _IRM.BUILTIN_CALL),
                                       _IRM.T_REAL(), _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES)
    @test _Ev.evaluate(_IRd.partialDerivative(maxEq, :x, functions), values) ≈ -2
    @test _Ev.evaluate(_IRd.partialDerivative(maxEq, :y, functions), values) ≈ 0
  end

  @testset "commit: OMJLIR's kinds and the state derivatives' link" begin
    local (fm, functions) = _irFlat("RigidInertias")
    local model = withenv(() -> OMBackend.omjlirModel(fm; functionList = functions), "OMBACKEND_ALIAS_SUBSTITUTION" => "false")
    local kind = name -> model.variables[name].kind
    @test kind(:phi1) isa _IRM.STATE && kind(:w1) isa _IRM.STATE
    @test kind(:phi2) isa _IRM.DUMMY_STATE && kind(:w2) isa _IRM.DUMMY_STATE
    #= each state's derivative an algebraic unknown (ALGEBRAIC_DER), linked by $STATEDER.x = $DER.x =#
    @test kind(:phi1).derivative === Symbol("\$STATEDER.phi1")
    @test kind(Symbol("\$DER.phi1")) == _IRM.ALGEBRAIC_DER(:phi1)
    @test kind(Symbol("\$DER.phi2")) == _IRM.DUMMY_DER(:phi2)
    #= the links marked as such (their attributes' derivativeLink), one per state; the model's own equations not =#
    local eqs::Vector{_IRM.Equation} = model.continuous[1].equations
    local isLink = (eq::_IRM.Equation) -> eq isa _IRM.SCALAR_EQUATION && eq.attributes.derivativeLink
    @test _IRd.isDerivativeLink(_irEquationOf(eqs, Symbol("\$STATEDER.phi1")))
    @test count(isLink, eqs) == 2 && _irEquationOf(eqs, Symbol("\$STATEDER.w1")).attributes.derivativeLink
    #= SimCode keeps the kinds, the variables keyed and named by their IR names; the code generators' view by their
       identifiers (codeView: a state's derivative der(x)) =#
    local simCode = OMBackend.SimCode.lowerStructuralModes(model)
    local irKind = (sc::OMBackend.SimCode.SIM_CODE, name::String) -> last(sc.stringToSimVarHT[name]).irKind
    @test irKind(simCode, "phi1") == _IRM.STATE(1, Symbol("\$STATEDER.phi1"), true)
    @test irKind(simCode, "\$DER.phi1") == _IRM.ALGEBRAIC_DER(:phi1)
    @test irKind(simCode, "phi2") == _IRM.DUMMY_STATE(Symbol("\$DER.phi2"))
    @test irKind(simCode, "\$DER.phi2") == _IRM.DUMMY_DER(:phi2)
    local view::OMBackend.SimCode.SIM_CODE = OMBackend.SimCode.codeView(simCode)
    @test irKind(view, "phi1") == _IRM.STATE(1, Symbol("der(phi1)"), true)
    @test irKind(view, "\$DER_phi1") == _IRM.ALGEBRAIC_DER(:phi1)
    @test irKind(view, "phi2") == _IRM.DUMMY_STATE(Symbol("\$DER_phi2"))
    @test irKind(view, "\$DER_phi2") == _IRM.DUMMY_DER(:phi2)
  end

  @testset "derivative references by their parts (IR.derivativeCref)" begin
    #= a derivative's reference: its derivative part before the parts of the reference it is the derivative of, its
       name the one it had as a name (`\$DER.` before the flat name); an element of a derivative array on its last part =#
    local c::_IRM.ComponentRef = _IRM.ComponentRef(_IRM.CrefPart[_IRM.CrefPart(:c, _IRM.Subscript[], _IRM.T_CLASS(:C)),
                                                                 _IRM.CrefPart(:T, _IRM.Subscript[], _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3)]))])
    local d::_IRM.ComponentRef = _IRM.derivativeCref(c)
    @test d.name === Symbol("\$DER.c.T") && _IRM.isDerivativeCref(d) && d.parts[1].ty isa _IRM.T_DER
    @test _IRM.operand(d) == c && _IRM.operand(c) === nothing && !_IRM.isDerivativeCref(c)
    @test _IRM.derivativeCref(d).name === Symbol("\$DER.\$DER.c.T") && _IRM.operand(_IRM.derivativeCref(d)) == d
    @test _IRM.stateDerivativeCref(c).name === Symbol("\$STATEDER.c.T") && _IRM.stateDerivativeCref(c).parts[1].ty isa _IRM.T_STATEDER
    local element::_IRM.ComponentRef = _IRM.withLastSubscripts(d, _IRM.Subscript[_IRM.INDEX(_IRM.INTEGER(2))])
    @test element.name === Symbol("\$DER.c.T[2]") && _IRM.variableName(element, n::Symbol -> n === d.name) === d.name
    #= every derivative variable and every reference to one by its parts: scalar states, state sets, the array form
       (its derivative arrays, the links' arrays, scalarized), rolled components =#
    local (fm, functions) = _irFlat("RigidInertias")
    local rigid::_IRM.Model = OMBackend.omjlirModel(fm; functionList = functions)
    @test _IRM.operand(rigid.variables[Symbol("\$DER.phi1")].cref) == rigid.variables[:phi1].cref
    @test rigid.variables[Symbol("\$STATEDER.phi1")].cref.parts[1].ty isa _IRM.T_STATEDER
    @test isempty(_irDerivativeRefViolations(rigid)) && isempty(_IRM.referenceProblems(rigid))
    withenv("OMBACKEND_DYNAMIC_STATE_SETS" => "true") do
      local (fs, fsFunctions) = _irFlat("PendulumCartesian")
      local sets::_IRM.Model = OMBackend.omjlirModel(fs; functionList = fsFunctions)
      @test _IRM.isDerivativeCref(sets.variables[Symbol("\$DER.\$STATESET1.x[1]")].cref)
      #= a state set's variables: the set's part before their own, subscripted (`\$STATESET1.x[1]`, not one part) =#
      local x1::_IRM.ComponentRef = sets.variables[Symbol("\$STATESET1.x[1]")].cref
      @test length(x1.parts) == 2 && x1.parts[2].name === :x && length(x1.parts[2].subscripts) == 1
      @test length(sets.variables[Symbol("\$STATESET1.A[1,1]")].cref.parts[2].subscripts) == 2
      @test isempty(_irDerivativeRefViolations(sets)) && isempty(_IRM.referenceProblems(sets))
    end
    for name in ("InertiaArray", "SeparateDampedPairs")
      local arrays::_IRM.Model = _irArrayUnreduced(name)
      name == "SeparateDampedPairs" && _IRd.rollComponents!(arrays)
      @test _IRd.reduceIndexArrays!(arrays)
      @test isempty(_irDerivativeRefViolations(arrays)) && isempty(_IRM.referenceProblems(arrays))
      local scalarized::_IRM.Model = _IRd.scalarizeArrays(arrays).model
      @test isempty(_irDerivativeRefViolations(scalarized)) && isempty(_IRM.referenceProblems(scalarized))
    end
  end

  @testset "derivative unknowns: a piecewise coefficient 0 in a branch is not solved through" begin
    #= MSL Media's smooth state transition (1 in one branch, 0 in the other) is not; R134a's rho_ph_der, one expression
       in the two-phase region and another outside, is (its volumes' der(p) jumped at the dew line otherwise) =#
    local x = _IRM.CREF(_IRM.ComponentRef(:x), _IRM.T_REAL())
    local cond = _IRM.CREF(_IRM.ComponentRef(:c), _IRM.T_BOOLEAN())
    @test _IRd.isPiecewise(_IRM.IF_EXPRESSION(cond, _IRM.REAL(1.0), _IRM.REAL(0.0), _IRM.T_REAL()))
    @test !_IRd.isPiecewise(_IRM.IF_EXPRESSION(cond, x, _IRM.REAL(2.0), _IRM.T_REAL()))
  end

  @testset "derivative unknowns solved for and substituted" begin
    #= (1 + v1^2) der(v1) = i1, (C2 + v2^2) der(v2) = i2, v1 = v2: der(v1) solved through the capacitance
       (the alias determines der(v2)), substituted into the state's link =#
    local (fm, functions) = _irFlat("NonlinearCapacitors")
    local reads = (e, name) -> any(c -> c.name === name, _IRM.crefsOf(e))
    local readsDerivative = e -> any(c -> startswith(String(c.name), "\$DER."), _IRM.crefsOf(e))
    local eqs = OMBackend.omjlirModel(fm; functionList = functions).continuous[1].equations
    local link = _irEquationOf(eqs, Symbol("\$STATEDER.v1"))
    @test !readsDerivative(link.rhs) && reads(link.rhs, :i1) && reads(link.rhs, :v1)
    @test !readsDerivative(_irEquationOf(eqs, Symbol("\$DER.v1")).rhs)
    local off = withenv("OMBACKEND_SOLVE_DERIVATIVES" => "false") do
      OMBackend.omjlirModel(fm; functionList = functions).continuous[1].equations
    end
    @test reads(_irEquationOf(off, Symbol("\$STATEDER.v1")).rhs, Symbol("\$DER.v1"))
    OMBackend.translate(fm; functionList = functions)
    local sol = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.NonlinearCapacitors"); tspan = (0.0, 2.0),
                                        reltol = 1e-8, abstol = 1e-8)
    @test sol.retcode == ReturnCode.Success
    #= (3 + 2 v^2) v' = sin(t): 3 v + 2/3 v^3 = 1 - cos(t) =#
    local v = OMBackend.variableValues(sol, "v1")[end]
    @test 3v + 2 / 3 * v^3 ≈ 1 - cos(2.0) rtol = 1e-6
  end

  @testset "the derivatives' matching: through unknown coefficients only outside coupled blocks" begin
    local c = _IRM.CREF(_IRM.ComponentRef(:x, _IRM.T_REAL()), _IRM.T_REAL())
    #= the graph of the unknowns `names` with the edges (equation, unknown, constant, the other unknowns its equation
       reads), in the order of their equations =#
    local graph = (names::Vector{Symbol}, specs, equations::Int) -> begin
      local ids = Dict{Symbol, Int}(n => k for (k, n) in enumerate(names))
      local reads = Int[]
      local made = _IRd.DerivativeEdge[]
      for (eq, u, constant, others) in specs
        local from = length(reads) + 1
        append!(reads, sort!(Int[ids[u]; Int[ids[o] for o in others]]))
        push!(made, _IRd.DerivativeEdge(eq, ids[u], c, constant, constant ? Inf : 1.0, from:length(reads)))
      end
      _IRd.DerivativeGraph(names, ids, made, reads, equations)
    end
    local equationOf = (g, m, n::Symbol) -> (local k = m.edgeOf[g.ids[n]]; k == 0 ? 0 : g.edges[k].equation)
    #= a and b in two equations, each through a coefficient that reads unknowns: a coupled block, not solved =#
    local coupled = graph([:a, :b], [(1, :a, false, [:b]), (1, :b, false, [:a]), (2, :a, false, [:b]), (2, :b, false, [:a])], 2)
    @test all(==(0), _IRd.matchDerivatives(coupled).edgeOf)
    #= b determined by a constant coefficient (equation 3): a through equation 1 =#
    local determined = graph([:a, :b], [(1, :a, false, [:b]), (1, :b, false, [:a]), (3, :b, true, Symbol[])], 3)
    local m = _IRd.matchDerivatives(determined)
    @test equationOf(determined, m, :b) == 3 && equationOf(determined, m, :a) == 1
    #= a through a coefficient that reads unknowns in two equations (which one is not 0 changes): not solved =#
    local moving = graph([:a], [(1, :a, false, Symbol[]), (2, :a, false, Symbol[])], 2)
    @test all(==(0), _IRd.matchDerivatives(moving).edgeOf)
    #= with a constant coefficient in a third: through that one =#
    local movingAndConstant = graph([:a], [(1, :a, false, Symbol[]), (2, :a, false, Symbol[]), (3, :a, true, Symbol[])], 3)
    @test equationOf(movingAndConstant, _IRd.matchDerivatives(movingAndConstant), :a) == 3
  end

  @testset "review regressions: if-equation positions, recursion, array locals, Integer inputs, zero pivots" begin
    #= an if-equation's Boolean position after its rows: the else-branch's derivative by its full count =#
    local (fm, functions) = _irFlat("IfEquationPositions")
    OMBackend.translate(fm; functionList = functions)
    local sol = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.IfEquationPositions"); tspan = (0.0, 1.0),
                                        reltol = 1e-8, abstol = 1e-8)
    @test sol.retcode == ReturnCode.Success
    @test OMBackend.variableValues(sol, "x1")[end] ≈ 1 / 6 + 1 / 8 rtol = 1e-6
    #= its row in the block of the choice: Jacobian entries by the branch the start values take, the numeric
       choice (an if-equation row sent it to the structural fallback: MSL SMEE_Generator's zero-sequence state) =#
    local mI = _irUnreduced("IfEquationPositions")
    local trace = _IRd.BlockTrace[]
    local plI = _IRd.plan(mI, mI.continuous[1]; trace)
    local block = only(trace)
    @test _IRd.numericChoice(plI.structure, block.rows, block.candidates, Dict{Int, Int}(c => 0 for c in block.candidates),
                             _Ev.withKnownValues(mI, mI.continuous[1]), plI.differentiated,
                             Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in mI.functions),
                             _Ev.StartValues(mI.variables, mI.functions)) !== nothing
    #= a recursive function is not inlined into itself: its derivative is NotHandled (MTK's), no stack overflow =#
    local recursive = _irExplain("RecursiveFunctionConstraint")
    @test recursive.outcome === :notHandled && occursin("recursive", recursive.reason)
    #= an array local has no value in the symbolic run: not inlined, not read as a model variable =#
    @test _irExplain("ArrayLocalConstraint").outcome === :notHandled
    #= no derivative argument for an Integer input: powerNDer(x1, 2, der(x1)) =#
    local (fmN, functionsN) = _irFlat("IntegerInputDerivative")
    OMBackend.translate(fmN; functionList = functionsN)
    local solN = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.IntegerInputDerivative"); tspan = (0.0, 1.0),
                                         reltol = 1e-8, abstol = 1e-8)
    @test solN.retcode == ReturnCode.Success
    @test OMBackend.variableValues(solN, "x1")[end] ≈ (sqrt(13) - 1) / 2 rtol = 1e-6
    #= v1 * der(v1) = i1 with v1 = 0 at the given start: der(v2) solved through (2 + v2^2), not through v1 =#
    local (fmZ, functionsZ) = _irFlat("ZeroStartCapacitance")
    local eqs = OMBackend.omjlirModel(fmZ; functionList = functionsZ).continuous[1].equations
    local link = _irEquationOf(eqs, Symbol("\$STATEDER.v1"))
    @test any(c -> c.name === :i2, _IRM.crefsOf(link.rhs)) && !any(c -> c.name === :i1, _IRM.crefsOf(link.rhs))
    #= der() of an expression by the chain rule: der(x1 + x2) reads both derivatives, x2 = 2 x1 differentiated =#
    local eDer = _irExplain("DerOfExpression")
    @test eDer.outcome === :reduced
    @test length(eDer.states) == 1
    local (fmD, functionsD) = _irFlat("DerOfExpression")
    OMBackend.translate(fmD; functionList = functionsD)
    local solDer = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.DerOfExpression"); tspan = (0.0, 1.0),
                                           reltol = 1e-8, abstol = 1e-8)
    @test solDer(1.0; idxs = :x1) ≈ exp(-1 / 3) rtol = 1e-6
  end

  @testset "a model left to MTK or of index 1 is not changed" begin
    for name in ("RecursiveFunctionConstraint", "Index1")
      local model = _irUnreduced(name)
      local before = (string.(model.continuous[1].equations), [string(v.name, nameof(typeof(v.kind))) for v in model.variables])
      _IRd.reduceIndex!(model)
      @test (string.(model.continuous[1].equations), [string(v.name, nameof(typeof(v.kind))) for v in model.variables]) == before
    end
  end

  @testset "an array constructor typed without its body's dimensions (omc's)" begin
    #= omc's start of m.i.x (Real[3, 2, 1]): {m[$m1].i[$i1].xs for $i1 in 1:2, $m1 in 1:3} typed Real[3, 2], xs a Real[1]
       (MSL ThyristorBridge2mPulse_DC_Drive's Filter): each element's start the element of xs, not an array of it =#
    local program = Modelica"""
      package Nested
        model Inner
          parameter Real xs[1] = {1};
          Real x[1](start = xs, each fixed = true);
        equation
          der(x) = -x;
        end Inner;
        model Mid
          Inner i[2];
        end Mid;
        model Top
          Mid m[3];
        end Top;
      end Nested;
    """
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("Nested.Top", OMFrontend.translateToSCode(program); scalarize = false)
    local model = OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache))
    local v = model.variables[Symbol("m.i.x")]
    local written = v.attributes.start::_IRM.CREF
    local ps = written.cref.parts
    local int = n -> _IRM.CREF(_IRM.ComponentRef(n, _IRM.T_INTEGER()), _IRM.T_INTEGER())
    local over = (n, k) -> _IRM.Iterator(n, _IRM.RANGE(_IRM.INTEGER(1), nothing, _IRM.INTEGER(k),
                                                       _IRM.T_ARRAY(_IRM.T_INTEGER(), _IRM.Dimension[_IRM.DIM_SIZE(k)])))
    local body = _IRM.CREF(_IRM.ComponentRef(_IRM.CrefPart[
      _IRM.CrefPart(ps[1].name, _IRM.Subscript[_IRM.INDEX(int(Symbol("\$m1")))], ps[1].ty),
      _IRM.CrefPart(ps[2].name, _IRM.Subscript[_IRM.INDEX(int(Symbol("\$i1")))], ps[2].ty), ps[3]]), written.ty)
    local omcStart = _IRM.ARRAY_CONSTRUCTOR(body, _IRM.Iterator[over(Symbol("\$i1"), 2), over(Symbol("\$m1"), 3)],
                                            _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3), _IRM.DIM_SIZE(2)]))
    local a = v.attributes
    local omcVariable = _IRM.Variable(v.cref, v.ty, v.kind, v.binding,
                                      _IRM.VariableAttributes(omcStart, a.fixed, a.nominal, a.min, a.max, a.unit, a.displayUnit,
                                                              a.quantity, a.stateSelect),
                                      v.direction, v.isProtected, v.connector, v.source, v.origin)
    local E = _IRd.elements(model.variables)
    @test [_IRM.toString(e.attributes.start) for e in _IRd.elementVariables(omcVariable, E)] ==
          ["m[$j].i[$k].xs[1]" for j in 1:3 for k in 1:2]
  end

  @testset "solved derivatives in a cycle stay unknowns; withIterator" begin
    local ref = n -> _IRM.CREF(_IRM.ComponentRef(n, _IRM.T_REAL()), _IRM.T_REAL())
    local sub = (a, b) -> _IRM.BINARY(a, _IRM.SUB, b, _IRM.T_REAL())
    #= a = f - b, b = a - g (a cycle), c = a + 1 (reads it), e = f: only e resolves =#
    local values = Dict{Symbol, _IRM.Expression}(:a => sub(ref(:f), ref(:b)), :b => sub(ref(:a), ref(:g)),
                                                 :c => _IRM.BINARY(ref(:a), _IRM.ADD, _IRM.REAL(1.0), _IRM.T_REAL()), :e => ref(:f))
    @test collect(keys(_IRd.resolvedValues(values))) == [:e]
    #= x[i] * i for i = 2: x[2] * 2; a nested constructor binding i again is left as it is =#
    local xi = _IRM.CREF(_IRM.ComponentRef(_IRM.CrefPart[_IRM.CrefPart(:x, _IRM.Subscript[_IRM.INDEX(ref(:i))], _IRM.T_REAL())]), _IRM.T_REAL())
    local body = _IRM.BINARY(xi, _IRM.MUL, ref(:i), _IRM.T_REAL())
    @test _IRM.toString(_IRd.withIterator(body, :i, 2)) == _IRM.toString(_IRM.BINARY(
      _IRM.CREF(_IRM.ComponentRef(_IRM.CrefPart[_IRM.CrefPart(:x, _IRM.Subscript[_IRM.INDEX(_IRM.INTEGER(2))], _IRM.T_REAL())]), _IRM.T_REAL()),
      _IRM.MUL, _IRM.INTEGER(2), _IRM.T_REAL()))
    local range = _IRM.RANGE(_IRM.INTEGER(1), nothing, _IRM.INTEGER(3), _IRM.T_ARRAY(_IRM.T_INTEGER(), _IRM.Dimension[_IRM.DIM_SIZE(3)]))
    local nested = _IRM.ARRAY_CONSTRUCTOR(ref(:i), _IRM.Iterator[_IRM.Iterator(:i, range)], _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3)]))
    @test _IRM.toString(_IRd.withIterator(nested, :i, 2)) == _IRM.toString(nested)
    #= x[i:3] for i = 2: x[2:3], the slice's iterator replaced as well (`{sum(x[i:3]) for i in 1:3}`, Buildings' DHC
       FlowDistribution: the element view left `i` free) =#
    local slice = n -> _IRM.CREF(_IRM.ComponentRef(_IRM.CrefPart[_IRM.CrefPart(:x, _IRM.Subscript[_IRM.SLICE(_IRM.RANGE(n, nothing,
      _IRM.INTEGER(3), _IRM.T_ARRAY(_IRM.T_INTEGER(), _IRM.Dimension[_IRM.DIM_UNKNOWN()])))], _IRM.T_REAL())]), _IRM.T_REAL())
    @test _IRM.toString(_IRd.withIterator(slice(ref(:i)), :i, 2)) == _IRM.toString(slice(_IRM.INTEGER(2)))
  end

  @testset "dynamic state sets (OMBACKEND_DYNAMIC_STATE_SETS)" begin
    withenv("OMBACKEND_DYNAMIC_STATE_SETS" => "true") do
      #= the pendulum: one set of its positions with its velocities linked (der(x) = vx: one selection for both);
         the quaternion: 3 of 4. All candidates' variables dummy states, the states the sets' =#
      local e = _irExplain("PendulumCartesian")
      @test isempty(e.states)
      @test only(e.sets) == [:y, :x, :vy, :vx]
      @test e.setStates == [Symbol("\$STATESET1.x[1]"), Symbol("\$STATESET1.dx[1]")]
      @test occursin("index 3, 2 states", sprint(show, MIME("text/plain"), e))
      @test sort(String.(only(_irExplain("QuaternionAttitude").sets))) == ["Q[1]", "Q[2]", "Q[3]", "Q[4]"]
      #= the set's Jacobian, once the dummies of constant pivots are eliminated (der(\$DER.x) by der(\$DER.x) = der(vx)):
         2 y, 2 x up to a factor; the start values make x the dummy (|x| > |y|) =#
      local model = _irUnreduced("PendulumCartesian")
      local p = _IRd.plan(model, model.continuous[1])
      local set = only(p.sets)
      local s = p.structure
      @test [s.variables[s.antiderivative[c]] for c in set.candidates] == [:y, :x]
      @test [s.variables[s.antiderivative[c]] for c in only(set.linked)] == [:vy, :vx]
      @test s.variables[s.antiderivative[only(set.chosen)]] === :x
      local values = _Ev.StartValues(model.variables, model.functions)
      local J = Float64[_Ev.evaluate(x, values) for x in vec(set.jacobian)]
      @test J[1] / J[2] ≈ -sin(pi / 6) / cos(pi / 6)
      #= the commit: x = A * {y, x}, dx = A * {vy, vx}, A the start's selection (y) =#
      local (fm, functions) = _irFlat("PendulumCartesian")
      local reduced = OMBackend.omjlirModel(fm; functionList = functions)
      local kind = name -> reduced.variables[Symbol(name)].kind
      @test all(v -> kind(v) isa _IRM.DUMMY_STATE, ("x", "y", "vx", "vy"))
      @test kind("\$STATESET1.x[1]") isa _IRM.STATE && kind("\$STATESET1.dx[1]") isa _IRM.STATE
      @test kind("\$STATESET1.A[1,1]") isa _IRM.DISCRETE
      @test [reduced.variables[Symbol("\$STATESET1.A[1,$(i)]")].attributes.start.value for i in 1:2] == [1, 0]
      #= the ranking: a variable only index reduction differentiates and without a StateSelect is never; an implicit
         alias no higher than its set's StateSelect =#
      @test _irStates("AlgebraicNever") == ["x"]
      @test _irStates("ImplicitAlias") == ["q"]
      #= dummies of two classes left once those of constant pivots are eliminated: the pendulum's (x or y) and z's
         (StateSelect.avoid, its pivot 2 + x). The pendulum's row reads no z, so its pivot alone decides: the set
         {y, x}. Without it y stays the state and the pendulum stops at x = 0 (0.835 s: Unstable scalarized, energy
         lost with the arrays kept). MSL UniversalConstraint: a body's angles by the rotation constraint, its
         positions by the translations'. x(1) of the pendulum in polar coordinates, phi'' = -g sin(phi). =#
      local follower = Modelica"""
      model PendulumFollower "a Cartesian pendulum and a mass z held on a curve that reads the pendulum's x and y"
        parameter Real L = 1;
        parameter Real m = 1;
        parameter Real g = 9.81;
        Real x(start = cos(0.5235987755982988), fixed = true);
        Real y(start = -sin(0.5235987755982988));
        Real vx(start = 0, fixed = true);
        Real vy;
        Real F;
        Real z(stateSelect = StateSelect.avoid);
        Real vz(stateSelect = StateSelect.avoid);
        Real Fz;
      equation
        der(x) = vx;
        der(y) = vy;
        m * der(vx) = -x / L * F;
        m * der(vy) = -y / L * F - m * g;
        x ^ 2 + y ^ 2 = L ^ 2;
        der(z) = vz;
        der(vz) = Fz - z;
        (2 + x) * z = sin(y);
      end PendulumFollower;
      """
      local (fm, cache) = OMFrontend.instantiateSCodeToFM("PendulumFollower", OMFrontend.translateToSCode(follower))
      local e::_IRd.Explanation = OMBackend.explainIndexReduction(fm; functionList = OMFrontend.cacheToFunctionList(cache))
      @test only(e.sets) == [:y, :x, :vy, :vx] && isempty(e.states)
      for kept in (false, true)
        local (x, y, vx, vy, z) = _irSimulateOf(follower, "PendulumFollower", ["x", "y", "vx", "vy", "z"], 1.0; kept = kept)
        @test x ≈ -0.8533817035864134 atol = 1e-8
        @test 0.5 * (vx ^ 2 + vy ^ 2) + 9.81 * y ≈ -9.81 / 2 atol = 1e-6
        @test (2 + x) * z ≈ sin(y) atol = 1e-10
      end
    end
    #= switch off: the choice at the start values, the ranking as before =#
    withenv("OMBACKEND_DYNAMIC_STATE_SETS" => "false") do
      @test _irStates("PendulumCartesian") == ["vy", "y"]
      @test _irStates("AlgebraicNever") == ["s"]
      @test _irStates("ImplicitAlias") == ["p"]
    end
  end

  @testset "the simulation code's values only where a function call defines a variable (simulationValues)" begin
    #= a plan reads them through functionDefinedValues alone: a model whose equations call no Modelica function has
       none to read, and the simulation code is not run for it (a = 2 is known to it; nothing reads that) =#
    local plain = Modelica"""
    model NoCalls
      Real a;
      Real x(start = 1, fixed = true);
    equation
      a = 2;
      der(x) = -a * x;
    end NoCalls;
    """
    local m::_IRM.Model = _irUnreducedOf(plain, "NoCalls")
    @test !isempty(OMBackend.knownValues(m)) && isempty(_IRd.simulationValues(m))
    @test isempty(_Ev.functionDefinedValues(m.continuous[1], OMBackend.knownValues(m)))
    local file::String = joinpath(@__DIR__, "Models", "TupleKnownValues.mo")
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("TupleKnownValues.Clamp", OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
    local clamp::_IRM.Model = OMBackend.Passes.runPasses!(OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache));
                                                        through = "unrollConstantReductions")
    @test haskey(_IRd.simulationValues(clamp), :c)
    local defined = (m::_IRM.Model, known::Dict{Symbol, _IRM.Expression}) -> _Ev.functionDefinedValues(m.continuous[1], known)
    @test defined(clamp, _IRd.simulationValues(clamp)) == defined(clamp, OMBackend.knownValues(clamp))
    #= the simulation code of the equations with calls and those that set a literal only (`functionCallModel`), not
       of every equation: the values of the variables a function defines that the full first passes give, for every
       model of Models/IndexReduction.mo; and one more where those passes had dropped the variable before they looked
       (AlgorithmRecordOverwrite: `p.a = initPair(3.0)[1]`, 3, nothing but observed). The clamp diode's model: 1 of
       its 3 equations =#
    @test length(first(_IRd.functionCallModel(clamp, nothing)).continuous[1].equations) == 1 && length(clamp.continuous[1].equations) == 3
    local same::Int = 0
    local more::Vector{String} = String[]
    for name in String[String(x.captures[1]) for x in eachmatch(r"^  model (\w+)"m, read(INDEX_REDUCTION_FILE, String))]
      local unreduced::_IRM.Model = _irUnreduced(name)
      local (narrowed, full) = (defined(unreduced, _IRd.simulationValues(unreduced)), defined(unreduced, OMBackend.knownValues(unreduced)))
      @test all(k -> haskey(narrowed, k) && narrowed[k] == full[k], keys(full))
      narrowed == full ? (same += 1) : push!(more, name)
    end
    @test same >= 55 && more == ["AlgorithmRecordOverwrite"]
    local overwrite::_IRM.Model = _irUnreduced("AlgorithmRecordOverwrite")
    @test _IRd.simulationValues(overwrite)[Symbol("p.a")] == _IRM.REAL(3.0)
    #= one equation of each call shape goes to the simulation code, with the variables it reads; the others of the
       shape take its value: the same values as with every defining equation and every variable, for every model =#
    for name in String[String(x.captures[1]) for x in eachmatch(r"^  model (\w+)"m, read(INDEX_REDUCTION_FILE, String))]
      local unreduced::_IRM.Model = _irUnreduced(name)
      local every = OMBackend.functionOutputValues(first(_IRd.functionCallModel(unreduced, nothing; representatives = false)))
      @test defined(unreduced, _IRd.simulationValues(unreduced)) == defined(unreduced, every)
    end
    local gains = Modelica"""
      model Gains
        function gain
          input Real k;
          input Real u;
          output Real y;
        protected
          Real t;
        algorithm
          t := 0 * u;
          if k > 0 then
            y := k + t;
          else
            y := -k + t;
          end if;
        end gain;
        parameter Real k1 = 2;
        parameter Real k2 = 2;
        parameter Real k3 = 3;
        Real x(start = 1, fixed = true);
        Real a;
        Real b;
        Real c;
      equation
        a = gain(k1, x);
        b = gain(k2, x);
        c = gain(k3, x);
        der(x) = -(a + b + c);
      end Gains;
      """
    local gainsModel::_IRM.Model = _irUnreducedOf(gains, "Gains")
    local (callModel, alike) = _IRd.functionCallModel(gainsModel, nothing)
    #= `a` and `b` are one shape with the same literal, `c` another: two equations, and the variables they read =#
    @test length(callModel.continuous[1].equations) == 2 && Dict(alike) == Dict(:b => [:a], :c => Symbol[])
    @test length(callModel.variables) < length(gainsModel.variables)
    local gainValues = _IRd.simulationValues(gainsModel)
    @test gainValues[:a] == _IRM.REAL(2.0) && gainValues[:b] == _IRM.REAL(2.0) && gainValues[:c] == _IRM.REAL(3.0)
    #= the fold of `functionCallModel` is kept for the next fold of the same equations (`KeptFold`): not for one with
       values from elsewhere (the calls' outputs), taken once by one without =#
    local foldShapes::_Ev.EquationShapes = _Ev.EquationShapes()
    _IRd.functionCallModel(gainsModel, foldShapes)
    local keptFold::_Ev.KeptFold = foldShapes.folded[gainsModel.continuous[1].equations]
    @test first(_Ev.withKnownValuesAndConstants(gainsModel, gainsModel.continuous[1]; known = gainValues, shapes = foldShapes)) !== keptFold[2]
    @test first(_Ev.withKnownValuesAndConstants(gainsModel, gainsModel.continuous[1]; shapes = foldShapes)) === keptFold[2]
    @test isempty(foldShapes.folded)
    for kept in (false, true)
      @test _irSimulateOf(gains, "Gains", ["x"], 1.0; kept = kept) ≈ [1.0 - 7.0] atol = 1e-7
    end
  end

  @testset "equations by shape: the fold, the der()s and the reads once per shape (EquationShapes)" begin
    #= the same shape: one is the other with its references renamed one to one =#
    local ref = (name::Symbol) -> _IRM.CREF(_IRM.ComponentRef(name), _IRM.T_REAL())
    local minus = (a::_IRM.Expression, b::_IRM.Expression) -> _IRM.BINARY(a, _IRM.SUB, b, _IRM.T_REAL())
    local shape = (e::_IRM.Expression) -> (local names::Vector{Symbol} = Symbol[]; (_IRM.shapeHash(e, zero(UInt), names), names))
    local (hxx, nxx) = shape(minus(ref(:x), ref(:x)))
    local (hyy, nyy) = shape(minus(ref(:y), ref(:y)))
    local (hxy, nxy) = shape(minus(ref(:x), ref(:y)))
    @test hxx == hyy && nxx == [:x] && nyy == [:y] && nxy == [:x, :y]
    @test _IRM.sameShape(minus(ref(:x), ref(:x)), minus(ref(:y), ref(:y)), nxx, nyy)
    @test hxx != hxy && !_IRM.sameShape(minus(ref(:x), ref(:x)), minus(ref(:x), ref(:y)), nxx, nxy)
    local times = (k::Float64) -> _IRM.BINARY(_IRM.REAL(k), _IRM.MUL, ref(:x), _IRM.T_REAL())
    @test !_IRM.sameShape(times(2.0), times(3.0), [:x], [:x]) && _IRM.sameShape(times(2.0), times(2.0), [:x], [:x])
    @test !_IRM.sameShape(ref(:x), _IRM.REAL(1.0), [:x], Symbol[])
    #= a name asked for, by the reference it is named after: itself, a field or an element of it; not after none
       (`x[2,3]` of `x[2]`) nor after two =#
    @test _IRd.referencesByName([:a, Symbol("f.R.T[1,2]"), Symbol("f.R")], [:a, Symbol("f.R")]) == [(1, ""), (2, ".T[1,2]"), (2, "")]
    @test _IRd.referencesByName([Symbol("x[2,3]")], [Symbol("x[2]")]) === nothing
    @test _IRd.referencesByName([Symbol("f.R.T")], [:f, Symbol("f.R")]) === nothing
    @test _IRd.referencesByName([Symbol("fR.T")], [:f]) === nothing
    #= every model of Models/IndexReduction.mo, scalarized and as the element view of its arrays kept: the structure
       with the reads shared is the one read equation by equation (rows, reads in their order, derivative links) =#
    local names::Vector{String} = String[String(m.captures[1]) for m in eachmatch(r"^  model (\w+)"m, read(INDEX_REDUCTION_FILE, String))]
    #= one by one: the fold, the der()s and the reads of every equation; by shape: one table (`EquationShapes`)
       through the three, as a plan has it, a second fold and structure of the same equations with the table filled =#
    local oneByOne = (model::_IRM.Model) -> begin
      local (folded, constants) = _Ev.withKnownValuesAndConstants(model, model.continuous[1])
      local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
      local derived = _IRd.expandDerivatives!(folded.equations, _IRd.continuousNames(model.variables, folded), model.variables, functions)
      (_IRd.Structure(model.variables, folded, model.functions; derived, shared = false), folded, constants, derived)
    end
    local byShape = (model::_IRM.Model, shapes::_Ev.EquationShapes) -> begin
      local (folded, constants) = _Ev.withKnownValuesAndConstants(model, model.continuous[1]; shapes)
      local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
      local derived = _IRd.expandDerivatives!(folded.equations, _IRd.continuousNames(model.variables, folded), model.variables, functions; shapes)
      (_IRd.Structure(model.variables, folded, model.functions; derived, shapes), folded, constants, derived)
    end
    local same = (a, b) -> a[1].variables == b[1].variables && a[1].rows == b[1].rows && a[1].incidence == b[1].incidence &&
                           a[1].derivative == b[1].derivative && a[1].antiderivative == b[1].antiderivative &&
                           string.(a[2].equations) == string.(b[2].equations) && a[3] == b[3] && a[4] == b[4]
    local built::Int = 0
    local sharedShapes::Int = 0
    local fieldShapes::Int = 0
    local copied::Int = 0
    for name in names, kept in (false, true)
      local model::Union{Nothing, _IRM.Model} = try
        kept ? _IRd.scalarizeArrays(_irArrayUnreduced(name)).model : _irUnreduced(name)
      catch err
        err isa Union{_IRd.NotHandled, OMBackend.UnsupportedLowering} || rethrow()
        nothing
      end
      model === nothing && continue
      local one = oneByOne(model)
      local shapes::_Ev.EquationShapes = _Ev.EquationShapes()
      local first = byShape(model, shapes)
      local second = byShape(model, shapes)
      built += 1
      @test same(first, one) && same(second, one)
      local classes::Vector{_Ev.ShapeClass} = _Ev.classesOf(shapes)
      #= the model's scalar equations and their shapes (the table has the folded equations' too) =#
      local own::Vector{_Ev.EquationShape} = _Ev.EquationShape[x for x in (_Ev.shapeOf!(shapes, eq) for eq in model.continuous[1].equations)
                                                               if x !== nothing]
      length(own) > length(Set{UInt}(objectid(x.class) for x in own)) && (sharedShapes += 1)
      any(c -> c.reads !== nothing && any(t -> !isempty(t[2]), c.reads), classes) && (fieldShapes += 1)
      #= an equation the fold copies as it is shares its sides with the model's =#
      copied += count(((a, b),) -> a isa _IRM.SCALAR_EQUATION && a !== b && a.lhs === b.lhs && a.rhs === b.rhs,
                      zip(first[2].equations, model.continuous[1].equations))
    end
    #= most models repeat a shape; a record passed to a function is read by its fields (RecordsArray) =#
    @test built >= 100 && sharedShapes >= 60 && fieldShapes >= 1 && copied >= 200
    #= a shape: asked again, the one kept; of an equation changed in place, taken again; a subscript that is no
       literal is part of the shape (`x[n]` and `x[m]` alike, not `x[n]` and `x[2]`) =#
    local table::_Ev.EquationShapes = _Ev.EquationShapes()
    local equation = (l::_IRM.Expression, r::_IRM.Expression) -> _IRM.SCALAR_EQUATION(l, r, _IRM.T_REAL(), _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES)
    local (e1, e2, e3) = (equation(ref(:a), minus(ref(:x), ref(:y))), equation(ref(:b), minus(ref(:u), ref(:v))), equation(ref(:a), minus(ref(:x), ref(:x))))
    local (s1, s2, s3) = (_Ev.shapeOf!(table, e1), _Ev.shapeOf!(table, e2), _Ev.shapeOf!(table, e3))
    @test s1.class === s2.class && s1.class !== s3.class && s2.names == [:b, :u, :v] && _Ev.shapeOf!(table, e1) === s1
    e1.rhs = minus(ref(:x), ref(:x))
    @test _Ev.shapeOf!(table, e1).class === s3.class
    local zeroTimes::_IRM.SCALAR_EQUATION = equation(ref(:a), _IRM.BINARY(_IRM.REAL(0.0), _IRM.MUL, ref(:x), _IRM.T_REAL()))
    @test _Ev.foldsAlone!(s1.class) && !_Ev.foldsAlone!(_Ev.shapeOf!(table, zeroTimes).class) && !_Ev.hasDerivative!(s1.class)
    @test _Ev.shapeOf!(table, _IRM.ARRAY_EQUATION(ref(:a), ref(:b), _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(2)]), _IRM.NO_SOURCE, _IRM.DEFAULT_ATTRIBUTES)) === nothing
    local indexed = (array::Symbol, index::_IRM.Expression) ->
      _IRM.CREF(_IRM.ComponentRef(_IRM.CrefPart[_IRM.CrefPart(array, _IRM.Subscript[_IRM.INDEX(index)], _IRM.T_REAL())]), _IRM.T_REAL())
    local (hn, nn) = shape(indexed(:x, ref(:n)))
    local (hm, nm) = shape(indexed(:y, ref(:m)))
    local (h2, n2) = shape(indexed(:x, _IRM.INTEGER(2)))
    @test hn == hm && length(nn) == 2 && _IRM.sameShape(indexed(:x, ref(:n)), indexed(:y, ref(:m)), nn, nm)
    @test length(n2) == 1 && !_IRM.sameShape(indexed(:x, ref(:n)), indexed(:x, _IRM.INTEGER(2)), nn, n2)
  end

  @testset "equations not written: the element view by shape (RowSource)" begin
    #= every model of Models/IndexReduction.mo with its arrays kept: the element view that leaves the equations of
       regular for-equation bodies unwritten against the one that writes them all. A row's shape without its equation
       (`rowShape!`: the same names, the classes one to one), the rows once written (`materialize!`), and the passes
       that read shapes: the fold, the der()s and the structure of a plan, the linear constraints, the derivatives
       the zeros take out =#
    local names::Vector{String} = String[String(m.captures[1]) for m in eachmatch(r"^  model (\w+)"m, read(INDEX_REDUCTION_FILE, String))]
    local pipeline = (model::_IRM.Model, shapes::_Ev.EquationShapes) -> begin
      local (folded, constants) = _Ev.withKnownValuesAndConstants(model, model.continuous[1]; shapes)
      local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
      local derived = _IRd.expandDerivatives!(folded.equations, _IRd.continuousNames(model.variables, folded), model.variables, functions; shapes)
      local s = _IRd.Structure(model.variables, folded, model.functions; derived, shapes)
      local roots = _IRd.aliasRoots(s, folded; shapes)
      local unwritten::Int = count(j -> !isassigned(folded.equations, j), eachindex(folded.equations))
      (s, _Ev.writeRows!(shapes, folded.equations), constants, derived, roots, unwritten)
    end
    local same = (a, b) -> a[1].variables == b[1].variables && a[1].rows == b[1].rows && a[1].incidence == b[1].incidence &&
                           a[1].derivative == b[1].derivative && a[1].antiderivative == b[1].antiderivative &&
                           string.(a[2]) == string.(b[2]) && a[3] == b[3] && a[4] == b[4] && a[5] == b[5]
    local (views::Int, withUnwritten::Int, neverWritten::Int) = (0, 0, 0)
    for name in names
      local made = () -> begin
        local m::_IRM.Model = _irArrayUnreduced(name)
        _IRd.rollComponents!(m)
        m
      end
      local written::Union{Nothing, _IRd.Scalarized} = try
        _IRd.scalarizeArrays(made())
      catch err
        err isa Union{_IRd.NotHandled, OMBackend.UnsupportedLowering} || rethrow()
        nothing
      end
      written === nothing && continue
      views += 1
      local writtenRows::Vector{_IRM.Equation} = written.model.continuous[1].equations
      #= shapes without the equations =#
      local shapes::_Ev.EquationShapes = _Ev.EquationShapes()
      local view::_IRd.Scalarized = _IRd.scalarizeArrays(made(); rows = shapes)
      local rows::Vector{_IRM.Equation} = view.model.continuous[1].equations
      @test length(rows) == length(writtenRows)
      local unwritten::Int = count(j -> _IRd.isLazyRow(view, j), eachindex(rows))
      unwritten > 0 && (withUnwritten += 1)
      local reference::_Ev.EquationShapes = _Ev.EquationShapes()
      local classOf::IdDict{_Ev.ShapeClass, _Ev.ShapeClass} = IdDict{_Ev.ShapeClass, _Ev.ShapeClass}()
      local alike::Bool = true
      for j in eachindex(rows)
        local (a, b) = (_Ev.shapeAt!(shapes, rows, j), _Ev.shapeOf!(reference, writtenRows[j]))
        alike &= (a === nothing) == (b === nothing)
        (a === nothing || b === nothing) && continue
        alike &= a.names == b.names && get!(classOf, a.class, b.class) === b.class
      end
      @test alike && length(Set{UInt}(objectid(c) for c in values(classOf))) == length(classOf)
      #= the plan's passes on shapes, and what they leave unwritten =#
      local planned = pipeline(view.model, shapes)
      @test same(planned, pipeline(written.model, _Ev.EquationShapes()))
      planned[6] > 0 && (neverWritten += 1)
      #= the linear constraints and the zeroed derivatives =#
      local lazy::_IRd.Scalarized = _IRd.scalarizeArrays(made(); rows = _Ev.EquationShapes())
      local constraints = (v::_IRd.Scalarized) ->
        [(i, string(eq)) for (i, eq) in _IRd.linearConstraints(v.model, v.model.continuous[1]; shapes = v.elements.rows)]
      @test constraints(lazy) == constraints(written)
      local zeroed = (v::_IRd.Scalarized, m::_IRM.Model) ->
        _IRd.derivativesZeroedInArrays(m, v, _Ev.StartValues(v.model.variables, v.model.functions; parametersOnly = true))
      local again::_IRM.Model = made()
      @test zeroed(_IRd.scalarizeArrays(again; rows = _Ev.EquationShapes()), again) == zeroed(_IRd.scalarizeArrays(again), again)
      #= written at last: the view that writes them all =#
      _IRd.materialize!(view)
      @test string.(rows) == string.(writtenRows) && all(j -> !_IRd.isLazyRow(view, j), eachindex(rows))
      @test [(o.equation, o.path, o.iteration, o.element) for o in view.origins] ==
            [(o.equation, o.path, o.iteration, o.element) for o in written.origins]
    end
    @test views >= 40 && withUnwritten >= 20 && neverWritten >= 20
    #= a for-equation over N cells (a heated rod, of index 1): its plan writes a few equations per shape, not one per
       cell, and gives the structure of the written view; the same reduced model at N = 3 as every cell written =#
    local rod = (n::Int) -> OMFrontend.OpenModelicaParser.parseString("""
      model HeatedRod
        parameter Integer N = $n;
        parameter Real k = 2;
        parameter Real c[N] = fill(0.5, N);
        Real T[N](each start = 0, each fixed = true);
        Real q[N + 1];
      equation
        q[1] = sin(time);
        q[N + 1] = 0;
        for i in 2:N loop
          q[i] = k * (T[i - 1] - T[i]);
        end for;
        for i in 1:N loop
          c[i] * der(T[i]) = q[i] - q[i + 1];
        end for;
      end HeatedRod;
      """)
    local rodModel = (n::Int) -> begin
      local (fm, cache) = OMFrontend.instantiateSCodeToFM("HeatedRod", OMFrontend.translateToSCode(rod(n)); scalarize = false)
      OMBackend.Passes.runPassesKeepingArrays!(OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache)))
    end
    local table::_Ev.EquationShapes = _Ev.EquationShapes()
    local cells::_IRd.Scalarized = _IRd.scalarizeArrays(rodModel(40); rows = table)
    local cellRows::Vector{_IRM.Equation} = cells.model.continuous[1].equations
    @test length(cellRows) == 81 && count(j -> _IRd.isLazyRow(cells, j), eachindex(cellRows)) == 79
    @test isempty(_IRd.linearConstraints(cells.model, cells.model.continuous[1]; shapes = table))
    @test !_IRd.differentiates(cells.model, cells.model.continuous[1]; initialDerivatives = true, shapes = table)
    local planOfCells::_IRd.Plan = _IRd.plan(cells.model, cells.model.continuous[1]; indexOne = true, initialDerivatives = true, shapes = table)
    @test count(j -> _IRd.isLazyRow(cells, j), eachindex(cellRows)) >= 70
    local allWritten::_IRd.Scalarized = _IRd.scalarizeArrays(rodModel(40))
    local planOfWritten::_IRd.Plan = _IRd.plan(allWritten.model, allWritten.model.continuous[1]; indexOne = true, initialDerivatives = true)
    @test planOfCells.structure.variables == planOfWritten.structure.variables &&
          planOfCells.structure.incidence == planOfWritten.structure.incidence &&
          planOfCells.structure.derivative == planOfWritten.structure.derivative && planOfCells.constants == planOfWritten.constants
    local three::_IRM.Model = rodModel(3)
    @test !_IRd.reduceIndexArrays!(three)
    @test string.(three.continuous[1].equations) ==
          ["for i in 1:3 loop\n  (c[i] * \$DER.T[i]) = (q[i] - q[(i + 1)]);\nend for",
           "for i in 2:3 loop\n  q[i] = (k * (T[(i - 1)] - T[i]));\nend for", "q[4] = 0.0", "q[1] = sin(time)",
           "for \$i1 in 1:3 loop\n  \$STATEDER.T[\$i1] = \$DER.T[\$i1];\nend for"]
    @test three.variables[:T].kind isa _IRM.STATE && three.variables[:q].kind isa _IRM.ALGEBRAIC
    #= a body that is not regular (a scalar product of a slice), its iterator read as a subscript alone: the first
       two iterations are written (the second tells which indices the iterator names), the others are those renamed
       (`RenamedRows`); written at last they are the view's that writes them all, and the model simulates as scalarized =#
    local slices = Modelica"""
      model SliceRows
        parameter Integer N = 5;
        Real x[N](each start = 1, each fixed = true);
        Real y[N];
        Real A[N, 2];
      equation
        for i in 1:N loop
          A[i, 1] = x[i];
          A[i, 2] = 2 * x[i];
          y[i] = A[i, :] * {1.0, 0.5};
          der(x[i]) = -y[i];
        end for;
      end SliceRows;
      """
    local sliceModel = () -> begin
      local (fm, cache) = OMFrontend.instantiateSCodeToFM("SliceRows", OMFrontend.translateToSCode(slices); scalarize = false)
      OMBackend.Passes.runPassesKeepingArrays!(OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache)))
    end
    local sliceTable::_Ev.EquationShapes = _Ev.EquationShapes()
    local sliceView::_IRd.Scalarized = _IRd.scalarizeArrays(sliceModel(); rows = sliceTable)
    local sliceWritten::_IRd.Scalarized = _IRd.scalarizeArrays(sliceModel())
    local renamedBodies = [l for l in values(sliceView.elements.lazy) if l !== nothing && !l.regular]
    @test length(renamedBodies) == 1 && only(renamedBodies).naming == [:i] && only(values(only(renamedBodies).renamed)) !== nothing
    local sliceRows::Vector{_IRM.Equation} = sliceView.model.continuous[1].equations
    #= of the 20 rows the 15 of the regular bodies and the last 3 of the product's are not written =#
    @test length(sliceRows) == 20 && count(j -> _IRd.isLazyRow(sliceView, j), eachindex(sliceRows)) == 18
    local product = (j::Int) -> occursin("A[", string(sliceWritten.model.continuous[1].equations[j])) &&
                                occursin("y[", string(sliceWritten.model.continuous[1].equations[j]))
    local productRows::Vector{Int} = Int[j for j in eachindex(sliceRows) if product(j)]
    @test length(productRows) == 5 && count(j -> _IRd.isLazyRow(sliceView, j), productRows) == 3
    @test all(j -> _Ev.shapeAt!(sliceTable, sliceRows, j).names ==
                   _Ev.shapeOf!(_Ev.EquationShapes(), sliceWritten.model.continuous[1].equations[j]).names, productRows)
    _IRd.materialize!(sliceView)
    @test string.(sliceRows) == string.(sliceWritten.model.continuous[1].equations)
    for kept in (false, true)
      @test _irSimulateOf(slices, "SliceRows", ["x[1]", "x[5]"], 1.0; kept = kept) ≈ [exp(-2), exp(-2)] atol = 1e-7
    end
  end

  @testset "inlining by shape: a class's first equation inlined, each equation's own references (inlinedByShape)" begin
    #= every scalar equation of the models of Models/IndexReduction.mo, scalarized and as the element view: inlined
       by shape it is the equation inlined itself, node for node (its text, each reference's parts and types) =#
    local names::Vector{String} = String[String(m.captures[1]) for m in eachmatch(r"^  model (\w+)"m, read(INDEX_REDUCTION_FILE, String))]
    local signature = (eq::_IRM.Equation) -> begin
      local io::IOBuffer = IOBuffer()
      print(io, eq)
      _IRM.foreachExp(eq) do x
        x isa _IRM.CREF && print(io, "#", x.cref.name, "|", x.ty, "|",
                                 join((string(p.name, ":", p.ty, ":", length(p.subscripts)) for p in x.cref.parts), ","))
        nothing
      end
      String(take!(io))
    end
    local (renamed::Int, asItIs::Int, different::Int) = (0, 0, 0)
    for name in names, kept in (false, true)
      local model::Union{Nothing, _IRM.Model} = try
        kept ? _IRd.scalarizeArrays(_irArrayUnreduced(name)).model : _irUnreduced(name)
      catch err
        err isa Union{_IRd.NotHandled, OMBackend.UnsupportedLowering} || rethrow()
        nothing
      end
      model === nothing && continue
      local shapes::_Ev.EquationShapes = _Ev.EquationShapes()
      local functions = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in model.functions)
      for eq in model.continuous[1].equations
        local byShape::Union{Nothing, _IRM.Equation} = _IRd.inlinedByShape(shapes, eq, functions)
        byShape === nothing && continue
        byShape === eq ? (asItIs += 1) : (renamed += 1)
        signature(byShape) == signature(_IRd.inlineEquation(eq, functions)) || (different += 1)
      end
    end
    @test different == 0
    @test renamed >= 10 && asItIs >= 500
    #= kept with the structure: asked twice, the same equation =#
    local pendulum::_IRM.Model = _irUnreduced("Pendulum")
    local s::_IRd.Structure = _IRd.Structure(pendulum.variables, pendulum.continuous[1], pendulum.functions)
    local fs = Dict{Symbol, _IRM.ModelicaFunction}(f.name => f for f in pendulum.functions)
    @test _IRd.inlinedEquation!(s, 1, pendulum.continuous[1], fs) === _IRd.inlinedEquation!(s, 1, pendulum.continuous[1], fs)
  end

  @testset "element view: an element at known subscripts straight from the table (directElement)" begin
    #= a for-equation's reference at an iteration (`x[i - 1]` at i = 3) is the element variable's reference of the
       table, with no reference `x[2]` built between; a subscript outside its dimension, or not known at the
       iterators' values, goes the general way (`withIterators`, `elementReference`), which refuses the first as
       before. Every side at every iteration gives what the general way gives. =#
    local program = Modelica"""
    model ElementsDirect
      model M
        Real v;
      end M;
      parameter Integer n = 4;
      Real x[n](each start = 1, each fixed = true);
      Real y[n, 2];
      M m[3];
    equation
      der(x[1]) = -x[1];
      for i in 2:n loop
        der(x[i]) = x[i - 1] - x[i];
      end for;
      for i in 1:n loop
        for j in 1:2 loop
          y[i, j] = j * x[i];
        end for;
      end for;
      for i in 1:3 loop
        m[i].v = 2 * x[i + 1];
      end for;
    end ElementsDirect;
    """
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("ElementsDirect", OMFrontend.translateToSCode(program); scalarize = false)
    local model::_IRM.Model = OMBackend.Passes.runPassesKeepingArrays!(OMBackend.lowerFlatModel(fm; functions = OMFrontend.cacheToFunctionList(cache)))
    local equations::Vector{_IRM.Equation} = model.continuous[1].equations
    local E::_IRd.Elements = _IRd.elements(model.variables)
    local byName::Dict{String, _IRM.CREF} = Dict{String, _IRM.CREF}()
    foreach(eq -> _IRM.foreachExp(x -> ((x isa _IRM.CREF && _IRM.hasSubscripts(x.cref)) && (byName[string(x.cref.name)] = x); nothing), eq), equations)
    local before::_IRM.CREF = byName["x[(i - 1)]"]
    @test _IRd.directElement(before, Dict(:i => 3), E).cref === _IRd.elementCrefOf(E, Symbol("x[2]"))
    @test _IRd.directElement(before, Dict(:i => 1), E) === nothing        # x[0]
    @test _IRd.directElement(before, Dict(:k => 1), E) === nothing        # i not known
    @test_throws _IRd.NotHandled _IRd.equationExpression(before, Dict(:i => 1), E)
    @test _IRd.directElement(byName["y[i,j]"], Dict(:i => 2, :j => 2), E).cref === _IRd.elementCrefOf(E, Symbol("y[2,2]"))
    @test _IRd.directElement(byName["y[i,j]"], Dict(:i => 2), E) === nothing
    @test _IRd.iteratorIndex(before.cref.parts[1].subscripts[1].exp, Dict(:i => 3)) == 2
    @test _IRd.iteratorIndex(_IRM.REAL(1.0), Dict(:i => 3)) === nothing
    #= a reference of several parts: its array's name made once, kept by its parts =#
    local field::_IRM.CREF = byName["m[i].v"]
    @test _IRd.arrayNameOf(field.cref, E) === Symbol("m.v") && length(E.arrayNames) == 1
    @test _IRd.directElement(field, Dict(:i => 3), E).cref === _IRd.elementCrefOf(E, Symbol("m[3].v"))
    @test length(E.arrayNames) == 1
    local general = (e::_IRM.Expression, values::Dict{Symbol, Int}) ->
      _IRM.mapExp(x -> x isa _IRM.CREF ? _IRd.elementReference(x, E) : x, _IRd.selectedParts(_IRd.withIterators(e, values)))
    local sides::Vector{Tuple{_IRM.Expression, Dict{Symbol, Int}}} = Tuple{_IRM.Expression, Dict{Symbol, Int}}[]
    local collect! = nothing
    collect! = (eq::_IRM.Equation, values::Dict{Symbol, Int}) -> begin
      if eq isa _IRM.FOR_EQUATION
        for k in _IRd.iterationRange(eq.iterator.range, values, E), b in eq.body
          collect!(b, merge(values, Dict(eq.iterator.name => k)))
        end
      else
        push!(sides, (eq.lhs, values)); push!(sides, (eq.rhs, values))
      end
      nothing
    end
    foreach(eq -> collect!(eq, Dict{Symbol, Int}()), equations)
    @test length(sides) == 30
    @test all(((e, values),) -> string(_IRd.scalarExpression(e, values, E)) == string(general(e, values)), sides)
    @test string(_IRd.scalarExpression(byName["x[(i - 1)]"], Dict(:i => 3), E)) == "x[2]"
    #= a plain side (nothing to select or expand: the mapping of its references alone) in one walk gives the same;
       a subscript outside its dimension is refused as before; a scalar product is not plain =#
    @test count(((e, _),) -> _IRd.isPlain(e), sides) >= 20
    @test all(((e, values),) -> !_IRd.isPlain(e) ||
                                string(_IRd.equationExpression(e, values, E; plain = true)) == string(general(e, values)), sides)
    @test _IRd.plainScalarExpression(before, Dict(:i => 3), E)[2] && !_IRd.plainScalarExpression(before, Dict(:k => 3), E)[2]
    @test_throws _IRd.NotHandled _IRd.equationExpression(before, Dict(:i => 1), E; plain = true)
    @test !_IRd.isPlain(_IRM.BINARY(before, _IRM.SCALAR_PRODUCT, before, _IRM.T_REAL()))
    local first::_IRM.SCALAR_EQUATION = only(filter(eq -> eq isa _IRM.SCALAR_EQUATION, equations))
    @test _IRd.plainSides(first, E) == (true, true) && haskey(E.plain, first)
  end

  @testset "a view that writes every row takes no unwritten rows from the cache" begin
    #= the rows a view with a shape table leaves unwritten are kept (`ScalarCache`); a later view without one (every
       row written: the reduction's view after `dropFunctionZeroTerms!`) writes them itself. It took them unwritten,
       and its readers had no shape table for them (MSL Spice3's Oscillator: a TypeError in the array form) =#
    local m::_IRM.Model = _irArrayUnreduced("InertiaArray")
    local cache::_IRd.ScalarCache = _IRd.ScalarCache()
    local lazy::_IRd.Scalarized = _IRd.scalarizeArrays(m; cache, rows = _Ev.EquationShapes())
    @test !_Ev.allWritten(lazy.model.continuous[1].equations)
    local written::_IRd.Scalarized = _IRd.scalarizeArrays(m; cache)
    @test _Ev.allWritten(written.model.continuous[1].equations)
    @test string.(written.model.continuous[1].equations) == string.(_IRd.scalarizeArrays(m).model.continuous[1].equations)
  end

  @testset "element view after a split: made from the view before (splitView)" begin
    #= splitArrays! returns the split model's view: the view it split on, without the split arrays (their elements
       variables of their own, in the arrays' places: the element variables kept), the equations taken again. What
       scalarizeArrays gives for the split model: a vector with its derivative (the family), pendulums in a
       for-equation (unrolled), a grid =#
    for (name, array) in (("InertiaArray", :phi1), ("PendulumArray", :x), ("PendulumGrid", :x))
      local m::_IRM.Model = _irArrayUnreduced(name)
      local view::_IRd.Scalarized = _IRd.scalarizeArrays(m)
      local after::_IRd.Scalarized = _IRd.splitArrays!(m, view, Symbol[array], Int[])
      local new::_IRd.Scalarized = _IRd.scalarizeArrays(m)
      @test !haskey(after.elements.elements, array) && !isempty(after.elements.elements)
      @test after.model.variables === view.model.variables
      @test [v.name for v in after.model.variables] == [v.name for v in new.model.variables]
      @test string.(after.model.continuous[1].equations) == string.(new.model.continuous[1].equations)
      @test [(o.equation, o.path, o.iteration, o.element) for o in after.origins] ==
            [(o.equation, o.path, o.iteration, o.element) for o in new.origins]
      @test after.elements.elements == new.elements.elements && after.elements.sizes == new.elements.sizes &&
            after.elements.array == new.elements.array && keys(after.elements.arrays) == keys(new.elements.arrays)
      @test after.model.continuous[1].unknowns == new.model.continuous[1].unknowns
    end
  end

  @testset "derivative values by class: a row's value its class's with its names, not written (ShapedValue)" begin
    #= the derivative solve of an element view with unwritten rows: a matched row's value is its class's value and the
       row's names; what the solve asks of it (its size, what it reads, its folded form) is answered without writing
       it, as of the expression written =#
    local shaped::Int = 0
    for name in ("InertiaArray", "PendulumArray", "ComponentPendulums", "PendulumGrid")
      local m::_IRM.Model = _irArrayUnreduced(name)
      _IRd.reduceIndexArrays!(m)
      local view::_IRd.Scalarized = _IRd.scalarizeArrays(_IRd.workingModel(m); cache = _IRd.ScalarCache(), rows = _Ev.EquationShapes())
      local solution::_IRd.DerivativeSolution =
        _IRd.derivativeSolution(view.model, view.model.continuous[1]; literalCoefficients = false, shapes = view.elements.rows)
      local unknowns::Set{Symbol} = Set{Symbol}(v.name for v in view.model.variables if _IRd.isDerivativeUnknown(v))
      for values in (solution.solved, solution.resolved), (d, v) in values
        v isa _IRd.ShapedValue || continue
        shaped += 1
        local written::_IRM.Expression = _IRd.valueExpression(v)
        local reads::Set{Symbol} = Set{Symbol}()
        _IRM.foreachExp(x -> (x isa _IRM.CREF && x.cref.name in unknowns && push!(reads, x.cref.name); nothing), written)
        @test _IRd.shapedNodes(v, typemax(Int) - 1) == OMBackend.Passes.nodesUpTo(written, typemax(Int) - 1, 0)
        @test _IRd.valueIsLarge(v) == OMBackend.Passes.expressionLargerThan(written, _IRd.SUBSTITUTED_VALUE_NODE_LIMIT)
        @test _IRd.readsAmong(v, unknowns) == reads
        @test _IRd.foldTree(written) == _IRd.valueExpression(_IRd.foldedValue(v))
      end
    end
    @test shaped >= 20
  end

  @testset "derivative arrays solved in pieces: a piece's value put in, one-element pieces rolled (rolledTemplate!)" begin
    #= a chain of 4 masses on rigid rods: the rods' flange derivatives are solved one element per connection equation
       (`\$DER.r.a.s[k] = m[k].v`), a piece each, and read by for-equations at another piece per iteration. Rods in
       order: the pieces' values are one value over the element's index, put in there (no derivative array left as
       an unknown of the torn block). Rods permuted (r[3] between m[2] and m[3]): no such value, the arrays stay
       defined by their equations. Both: x = 1 + 0.5 cos(sqrt(100 / 4) t) =#
    local chains = Modelica"""
      connector Flange Real s; flow Real f; end Flange;
      model Mass parameter Real m = 1; Real s, v; Flange a, b;
      equation a.s = s; b.s = s; der(s) = v; m * der(v) = a.f + b.f; end Mass;
      model Rod parameter Real L = 1; Flange a, b; equation b.s = a.s + L; a.f + b.f = 0; end Rod;
      model Spring parameter Real c = 100; Flange a, b; Real f;
      equation f = c * (b.s - a.s - 1); a.f = -f; b.f = f; end Spring;
      model Fixed Flange a; equation a.s = 0; end Fixed;
      partial model Chain
        parameter Integer N = 4;
        Mass m[N](s(start = {i + 0.5 for i in 1:N}), v(each start = 0));
        Rod r[N - 1]; Spring sp; Fixed fx;
      equation
        connect(fx.a, sp.a); connect(sp.b, m[1].a);
      end Chain;
      model RodsInOrder extends Chain;
      equation
        for i in 1:N - 1 loop connect(m[i].b, r[i].a); connect(r[i].b, m[i + 1].a); end for;
      end RodsInOrder;
      model RodsPermuted extends Chain;
      equation
        connect(m[1].b, r[1].a); connect(r[1].b, m[2].a);
        connect(m[2].b, r[3].a); connect(r[3].b, m[3].a);
        connect(m[3].b, r[2].a); connect(r[2].b, m[4].a);
      end RodsPermuted;
      """
    local solvedLines = (name::String) -> begin
      local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(chains); scalarize = false)
      local reduced::_IRM.Model = OMBackend.reducedArrayModel(fm; functionList = OMFrontend.cacheToFunctionList(cache))
      String[replace(string(eq), r"\s+" => " ") for eq in first(_IRd.solvedInArrays(_IRd.workingModel(reduced))).continuous[1].equations]
    end
    #= the lines that read a name on their right side =#
    local readers = (lines::Vector{String}, name::String) -> count(l::String -> occursin(name, last(split(l, " = "; limit = 2))), lines)
    local inOrder::Vector{String} = solvedLines("RodsInOrder")
    @test "for \$i1 in 1:3 loop \$DER.r.b.s[\$i1] = m[\$i1].v; end for" in inOrder
    @test "for \$i1 in 2:3 loop \$DER.\$DER.r.a.s[\$i1] = ((m[(1 + \$i1)].a.f + m[(1 + \$i1)].b.f) / m[(1 + \$i1)].m); end for" in inOrder
    @test readers(inOrder, "\$DER.r.a.s") == 0 && readers(inOrder, "\$DER.\$DER.r.b.s") == 0
    @test "\$DER.m[3].v = ((m[3].a.f + m[3].b.f) / m[3].m)" in inOrder
    local permuted::Vector{String} = solvedLines("RodsPermuted")
    @test "for \$i1 in 1:3 loop \$DER.r.b.s[\$i1] = \$DER.r.a.s[\$i1]; end for" in permuted
    @test "\$DER.m[3].v = \$DER.\$DER.r.b.s[3]" in permuted && readers(permuted, "\$DER.r.a.s") == 1
    #= without the compact forms (`SolveForms`: what the array code's caller asks for where it does not take their
       result): an array solved from several bodies is split into its elements, no piece left; with them, their use
       is recorded =#
    local solvedWith = (name::String, forms::_IRd.SolveForms) -> begin
      local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(chains); scalarize = false)
      local reduced::_IRM.Model = OMBackend.reducedArrayModel(fm; functionList = OMFrontend.cacheToFunctionList(cache))
      first(_IRd.solvedInArrays(_IRd.workingModel(reduced); forms))
    end
    local compact::_IRd.SolveForms = _IRd.SolveForms()
    solvedWith("RodsPermuted", compact)
    @test compact.used[]
    local plain::_IRd.SolveForms = _IRd.SolveForms(false, Ref(false))
    local unpieced::_IRM.Model = solvedWith("RodsPermuted", plain)
    @test !plain.used[]
    @test !haskey(unpieced.variables, Symbol("\$DER.r.a.s")) && haskey(unpieced.variables, Symbol("\$DER.r[1].a.s"))
    @test readers(String[replace(string(eq), r"\s+" => " ") for eq in unpieced.continuous[1].equations], "\$DER.r") == 0
    local x::Float64 = 1 + 0.5 * cos(sqrt(100 / 4))
    for name in ("RodsInOrder", "RodsPermuted")
      @test _irSimulateOf(chains, name, ["m[1].s", "m[4].s", "sp.f"], 1.0; kept = true) ≈ [x, x + 3, 100 * (x - 1)] rtol = 1e-8
      @test OMBackend.canonicalName(name) in OMBackend.ARRAY_PRESERVE_DE_MODELS
    end
  end

  @testset "arrays kept: reduced in array form (OMBACKEND_ARRAY_INDEX_REDUCTION)" begin
    #= rigid pairs as array equations: the arrays phi1 and w1 states (omc's), phi2 read through phi1 (its array alias,
       `arrayAliasPlan`: phi1 = phi2), w2 a dummy state, the derivatives of the derivatives whole arrays, the states'
       derivatives an array linked by a for-equation =#
    local m = _irArrayUnreduced("InertiaArray")
    @test _IRd.reduceIndexArrays!(m)
    local kind = name -> m.variables[Symbol(name)].kind
    @test kind("phi1") isa _IRM.STATE && kind("w1") isa _IRM.STATE && m.variables[:phi1].ty isa _IRM.T_ARRAY
    @test kind("phi2") isa _IRM.ALGEBRAIC && kind("w2") isa _IRM.DUMMY_STATE
    @test !haskey(m.variables, Symbol("\$DER.phi2"))
    @test m.variables[Symbol("\$DER.\$DER.phi1")].ty isa _IRM.T_ARRAY
    @test kind("\$STATEDER.phi1") isa _IRM.STATE_DER
    #= the for-equation's body marked as the link, its elements too once scalarized =#
    local linkBodies::Vector{_IRM.Equation} = _IRM.Equation[eq.body[1] for eq in m.continuous[1].equations
                                                            if eq isa _IRM.FOR_EQUATION && length(eq.body) == 1 &&
                                                               _IRd.isDerivativeLink(eq.body[1])]
    @test length(linkBodies) == 2 && all(b -> occursin("\$STATEDER.", string(b.lhs)), linkBodies)
    local scalarLinks::Vector{String} = String[string(eq.lhs) for eq in _IRd.scalarizeArrays(m).model.continuous[1].equations
                                                if _IRd.isDerivativeLink(eq)]
    @test length(scalarLinks) == 2 * _IRM.dimensionSize(m.variables[:phi1].ty.dimensions[1])
    #= pendulums in a for-equation: the constraint differentiated twice in array form, the iterator kept; the dynamic
       state sets of the elements one family over them (its selection matrix A[i, j, c], its when-equation in the
       for-equation); the start values choose differently per element (x the dummy of the first, y of the others) =#
    m = _irArrayUnreduced("PendulumArray")
    @test withenv(() -> _IRd.reduceIndexArrays!(m), "OMBACKEND_DYNAMIC_STATE_SETS" => "true")
    local fors = filter(eq -> eq isa _IRM.FOR_EQUATION, m.continuous[1].equations)
    @test length(fors) == 4
    @test any(eq -> occursin("\$DER.\$DER.x[i]", string(eq)), fors)
    @test count(eq -> any(b -> b isa _IRM.WHEN_EQUATION, eq.body), fors) == 1
    @test m.variables[Symbol("\$STATESET1.A")].ty == _IRM.T_ARRAY(_IRM.T_INTEGER(), _IRM.Dimension[_IRM.DIM_SIZE(3), _IRM.DIM_SIZE(1), _IRM.DIM_SIZE(2)])
    @test all(v -> m.variables[v].kind isa _IRM.DUMMY_STATE, (:x, :y, :vx, :vy))
    #= its scalarized form: the sets' states and selections per element =#
    local scalar = _IRd.scalarizeArrays(m).model
    @test scalar.variables[Symbol("\$STATESET1.x[2,1]")].kind isa _IRM.STATE
    local aStart = (i, c) -> scalar.variables[Symbol("\$STATESET1.A[$(i),1,$(c)]")].attributes.start.value
    @test [aStart(i, 1) for i in 1:3] == [1, 0, 0]
    #= an array alias of a state (ra = r): read through r (`arrayAliasPlan`), r and v the states, as omc's; s = |r|
       the dummy, no state set =#
    m = _irArrayUnreduced("StartOnAlias")
    @test withenv(() -> _IRd.reduceIndexArrays!(m), "OMBACKEND_DYNAMIC_STATE_SETS" => "true")
    @test m.variables[:r].kind isa _IRM.STATE && m.variables[:v].kind isa _IRM.STATE && m.variables[:s].kind isa _IRM.DUMMY_STATE
    @test !any(v -> startswith(string(v.name), "\$STATESET"), m.variables)
    #= the alias kept as written (its pass off): a start declared on an alias of the set's candidates (ra = r, an array
       equation the arrays-kept model keeps): at the declared starts ra = 0, the distance guarded and its gradient zero;
       the starts carried through the explicit relations (`propagatedValues`, generic = false) give the gradient (-1, 0):
       r[1] the dummy, the set starts on r[2] (MSL SpringDamperSystem: the generic point chose the element across the
       damper, Unstable) =#
    m = _irArrayUnreduced("StartOnAlias")
    @test withenv(() -> _IRd.reduceIndexArrays!(m), "OMBACKEND_DYNAMIC_STATE_SETS" => "true", "OMBACKEND_ALIAS_SUBSTITUTION" => "false")
    @test [m.variables[Symbol("\$STATESET1.A[1,$(c)]")].attributes.start.value for c in 1:2] == [0, 1]
    @test m.variables[:s].kind isa _IRM.STATE && m.variables[:r].kind isa _IRM.DUMMY_STATE
    #= a state without a start takes the start carried through the relations as its guess (`carriedStarts`:
       s = length = |ra| = 0.5), not fixed; ra the start of its alias r, which the model gives; length, an estimate
       of an algebraic variable, stays without one (a start reads as declared) =#
    @test m.variables[:s].attributes.start == _IRM.REAL(0.5) && m.variables[:s].attributes.fixed === nothing
    @test string(m.variables[:ra].attributes.start) == "{-0.5, 0.0}" && m.variables[:ra].attributes.fixed === nothing
    @test m.variables[:length].attributes.start === nothing
    #= an if-expression that reads its for-equation's iterator: inline in the reduced arrays-kept model (the array
       code reads it there); on the scalarized form of the reduced model lifted per element, the equations of the
       other for-equations left (`liftIfExpressions!(model, selected)`, as `scalarizedReducedModel`) =#
    m = _irArrayUnreduced("DampedArray")
    @test _IRd.reduceIndexArrays!(m)
    local inline::Vector{Int} = findall(eq -> eq isa _IRM.FOR_EQUATION && OMBackend.Passes.ifReadsIterator(eq),
                                        m.continuous[1].equations)
    @test length(inline) == 1
    local dampedView::_IRd.Scalarized = _IRd.scalarizeArrays(m)
    local before::Int = length(dampedView.model.continuous[1].equations)
    OMBackend.Passes.liftIfExpressions!(dampedView.model, findall(o -> o.equation in inline, dampedView.origins))
    local lifted::Vector{_IRM.Equation} = dampedView.model.continuous[1].equations[(before + 1):end]
    @test length(lifted) == 3 && all(eq -> eq isa _IRM.IF_EQUATION, lifted)
    @test [v.name for v in dampedView.model.variables if v.origin === :liftIfExpressions] ==
          [:ifEq_tmp0, :ifEq_tmp1, :ifEq_tmp2]
    @test occursin("w1[2] > (0.2 * ", string(lifted[2])) && !any(eq -> occursin("\$i", string(eq)), lifted)
    #= a solved body's coefficient that is one literal at every iteration, by terms that are zero only there (a
       product rule on a matrix read by the iterator, MSL FreeMotion's quaternion relation differentiated): that
       literal, so the value is the element view's form (`rowLiteral`); one that differs per iteration, or reads a
       variable at one, stays =#
    let E::_IRd.Elements = _IRd.scalarizeArrays(_irArrayUnreduced("InertiaArray")).elements
      local it::_IRM.CREF = _IRM.CREF(_IRM.ComponentRef(Symbol("\$i1"), _IRM.T_INTEGER()), _IRM.T_INTEGER())
      local reals = (n::Int) -> _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(n)])
      local vector = (xs::Vector{Float64}) -> _IRM.ARRAY(_IRM.Expression[_IRM.REAL(x) for x in xs], reals(length(xs)))
      local at = (a::_IRM.Expression) -> _IRM.SUBSCRIPTED(a, _IRM.Subscript[_IRM.INDEX(it)], _IRM.T_REAL())
      local phi::_IRM.Expression = at(_IRM.CREF(_IRM.ComponentRef(:phi1, reals(4)), reals(4)))
      local rows::Vector{Pair{Int, Symbol}} = Pair{Int, Symbol}[1 => :a, 2 => :b, 3 => :c]
      local valuesAt = (r::Int) -> Dict{Symbol, Int}(Symbol("\$i1") => r)
      local zeroTerms::_IRM.Expression =
        _IRd.minus(_IRd.times(_IRM.REAL(2.0), _IRd.times(at(vector([0.0, 0.0, 0.0])), phi)), _IRM.REAL(1.0))
      @test _IRd.rowLiteral(zeroTerms, rows, valuesAt, E) == _IRM.REAL(-1.0)
      local perRow::_IRM.Expression = _IRd.minus(at(vector([1.0, 2.0, 3.0])), _IRM.REAL(1.0))
      @test _IRd.rowLiteral(perRow, rows, valuesAt, E) === perRow
      local oneReads::_IRM.Expression = _IRd.minus(_IRd.times(at(vector([0.0, 0.0, 1.0])), phi), _IRM.REAL(1.0))
      @test _IRd.rowLiteral(oneReads, rows, valuesAt, E) === oneReads
    end
    #= a differentiated body that reads a parameter: in array form the parameter stays symbolic =#
    m = _irArrayUnreduced("AngleArray")
    @test _IRd.reduceIndexArrays!(m)
    @test any(eq -> occursin("\$DER.x[i] = (L * (cos(phi[i]) * \$DER.phi[i]))", string(eq)), m.continuous[1].equations)
    #= a boundary element differs: x split into its elements (slicing); its only array, so refused: most of the arrays
       split =#
    m = _irArrayUnreduced("BoundaryArray")
    local refusal::Union{Nothing, _IRd.NotHandled} = try
      _IRd.reduceIndexArrays!(m)
      nothing
    catch err
      err
    end
    @test refusal isa _IRd.NotHandled && occursin("splits most of the arrays", refusal.reason)
    #= beside an array that stays one: x split, the plan committed, y's for-equation kept =#
    m = _irArrayUnreduced("BoundaryWithArray")
    @test _IRd.reduceIndexArrays!(m)
    @test all(n -> haskey(m.variables, Symbol(n)), ("x[1]", "x[2]", "x[3]")) && !haskey(m.variables, :x)
    @test m.variables[:y].ty isa _IRM.T_ARRAY && any(eq -> eq isa _IRM.FOR_EQUATION, m.continuous[1].equations)
    @test m.variables[Symbol("x[2]")].kind isa _IRM.DUMMY_STATE
    #= component rolling (rollComponents!): the instances' variables arrays over them on a part of rolled components,
       their elements keeping their names; the instances' equations for-equations over them =#
    m = _irArrayUnreduced("SeparatePairs")
    local unrolledNames::Set{Symbol} = Set{Symbol}(v.name for v in _IRd.scalarizeArrays(m).model.variables)
    @test _IRd.rollComponents!(m) == 1
    @test m.variables[Symbol("a|b|c.phi1")].ty == _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3)])
    @test m.variables[Symbol("a|b|c.phi1")].cref.parts[1].ty == _IRM.T_COMPONENTS(Symbol("IndexReduction.RigidPair"), [:a, :b, :c])
    @test Set{Symbol}(v.name for v in _IRd.scalarizeArrays(m).model.variables) == unrolledNames
    @test count(eq -> eq isa _IRM.FOR_EQUATION, m.continuous[1].equations) == 5
    #= an if-expression's auxiliary per instance (ifEq_tmp<k>: one part, no derivative by the kinds) rolled into one
       array; a rolled derivative the derivative part before its base's rolled reference, read as a rolled array =#
    m = _irArrayUnreduced("SeparateDampedPairs")
    @test _IRd.rollComponents!(m) == 1
    local auxiliary::_IRM.Variable = only(filter(v -> v.origin === :liftIfExpressions, collect(m.variables)))
    @test auxiliary.cref.parts[1].ty isa _IRM.T_COMPONENTS && auxiliary.ty == _IRM.T_ARRAY(_IRM.T_REAL(), _IRM.Dimension[_IRM.DIM_SIZE(3)])
    local rolledDerivative::_IRM.ComponentRef = m.variables[Symbol("\$DER.a|b|c.w1")].cref
    @test rolledDerivative.parts[1].ty isa _IRM.T_DER && rolledDerivative.parts[2].ty isa _IRM.T_COMPONENTS
    @test _IRM.operand(rolledDerivative) == m.variables[Symbol("a|b|c.w1")].cref
    @test _IRd.isRolledReference(rolledDerivative)
    @test !_IRd.isRolledReference(_IRM.derivativeCref(_IRM.ComponentRef(:x)))
    #= the derivative unknowns solved in array form (solvedInArrays): each for-equation's body once, its iterator kept;
       the model with its arrays not changed (the scalarized path's) =#
    m = _irArrayUnreduced("InertiaArray")
    _IRd.reduceIndexArrays!(m)
    local beforeSolve::Vector{String} = string.(m.continuous[1].equations)
    #= the solve of a copy (`workingModel`) with the reduction's elements (`takeReducedElements!`, taken once) as without =#
    local copied::_IRM.Model = _IRd.workingModel(m)
    @test all(((a, b),) -> a !== b && string(a) == string(b), zip(m.continuous[1].equations, copied.continuous[1].equations))
    @test haskey(_IRd.REDUCED_ELEMENTS, m.continuous[1])
    local reducedElements::_IRd.ElementCache = _IRd.takeReducedElements!(m, copied)
    @test !isempty(reducedElements.arrays) && !haskey(_IRd.REDUCED_ELEMENTS, m.continuous[1])
    @test all(v::_IRM.Variable -> any(w::_IRM.Variable -> w === v, collect(copied.variables)), collect(keys(reducedElements.arrays)))
    local withElements::Vector{String} = string.(first(_IRd.solvedInArrays(copied; shared = reducedElements)).continuous[1].equations)
    @test string.(m.continuous[1].equations) == beforeSolve
    local (solved::_IRM.Model, solvedNames::Vector{Symbol}) = _IRd.solvedInArrays(m)
    @test string.(solved.continuous[1].equations) == withElements
    @test Symbol("\$DER.w1") in solvedNames && Symbol("\$DER.\$DER.phi1") in solvedNames
    local lines::Vector{String} = string.(solved.continuous[1].equations)
    @test all(eq::_IRM.Equation -> eq isa _IRM.FOR_EQUATION, solved.continuous[1].equations)
    @test any(l::String -> occursin("\$STATEDER.w1[\$i1] = ((sin(time) * /*Real*/ \$i1) - tau[\$i1])", l), lines)
    @test string.(m.continuous[1].equations) == beforeSolve
    #= a solved derivative array read as a whole (`R * \$DER.r`): the array its value reads by the template's own
       subscripts (`v[\$i1]`: `v`), else the array literal of its elements' values (`wholeArray`) =#
    let I = _IRM
      local vec3 = I.T_ARRAY(I.T_REAL(), I.Dimension[I.DIM_SIZE(3)])
      local it = I.CREF(I.ComponentRef(I.CrefPart[I.CrefPart(Symbol("\$i1"), I.Subscript[], I.T_INTEGER())]), I.T_INTEGER())
      local ref = (name::Symbol, subs::Vector{I.Subscript}) ->
        I.CREF(I.ComponentRef(I.CrefPart[I.CrefPart(name, subs, vec3)]), isempty(subs) ? vec3 : I.T_REAL())
      local template = _IRd.SolvedTemplate(ref(Symbol("\$DER.x"), I.Subscript[I.INDEX(it)]), Symbol[Symbol("\$i1")],
                                           ref(:v, I.Subscript[I.INDEX(it)]))
      local whole = ref(Symbol("\$DER.x"), I.Subscript[])
      @test string(_IRd.instantiated(template, whole, template.value)) == "v"
      local shifted = I.BINARY(template.value, I.ADD, I.REAL(1.0), I.T_REAL())
      local literal = _IRd.instantiated(template, whole, shifted)
      @test literal isa I.ARRAY && length(literal.elements) == 3
      @test string(literal.elements[2]) == string(I.BINARY(ref(:v, I.Subscript[I.INDEX(I.INTEGER(2))]), I.ADD, I.REAL(1.0), I.T_REAL()))
      #= the scalarized model's when-triggers: `when b` on a Boolean vector is one trigger per element (MLS 8.3.5.1),
         as the lowering splits them; the array was one trigger (MSL RadioButtonSource's `when reset`) =#
      local bvec2 = I.T_ARRAY(I.T_BOOLEAN(), I.Dimension[I.DIM_SIZE(2)])
      local bref = (k::Int) -> I.CREF(I.ComponentRef(I.CrefPart[I.CrefPart(:b, I.Subscript[I.INDEX(I.INTEGER(k))], I.T_BOOLEAN())]), I.T_BOOLEAN())
      local whenStatement = I.WHEN_STATEMENT(I.WhenBranch[I.WhenBranch(I.Expression[I.ARRAY(I.Expression[bref(1), bref(2)], bvec2), bref(1)],
                                                                    false, false, I.Statement[])], I.NO_SOURCE)
      @test string.(_IRd.elementTriggers(whenStatement).branches[1].triggers) == string.([bref(1), bref(2), bref(1)])
      #= a for-statement's iterator shadows a variable of its name (MLS 11.2.2.1): a reference to it, one part without
         subscripts, stays the iterator's =#
      local iref = I.CREF(I.ComponentRef(I.CrefPart[I.CrefPart(:i, I.Subscript[], I.T_INTEGER())]), I.T_INTEGER())
      @test _IRd.isBoundIterator(iref, Set{Symbol}([:i])) && !_IRd.isBoundIterator(iref, _IRd.NO_BOUND_NAMES)
      @test !_IRd.isBoundIterator(ref(:v, I.Subscript[I.INDEX(it)]), Set{Symbol}([:v]))
    end
    #= translated with the arrays kept: the results of the scalarized model =#
    withenv("OMBACKEND_ARRAY_INDEX_REDUCTION" => "true") do
      #= InertiaArray, AngleArray: states; the pendulums: a family of dynamic state sets, over a vector (PendulumArray),
         a matrix (PendulumGrid), component arrays (ComponentPendulums: p[i].x), with pivots that read a parameter
         array (EllipseArray: a table by element), beside a set of scalars (MixedPendulums) =#
      for (name, names, stop) in (("InertiaArray", ["phi1[1]", "phi2[4]", "w2[3]", "tau[2]"], 2.0),
                                  ("AngleArray", ["phi[1]", "x[2]", "vx[3]"], 3.0),
                                  ("PendulumArray", ["x[1]", "y[2]", "vx[3]", "F[1]"], 3.0),
                                  ("PendulumGrid", ["x[1][2]", "y[2][1]", "F[2][2]"], 3.0),
                                  ("ComponentPendulums", ["p[1].x", "p[2].y", "p[3].F"], 3.0),
                                  ("EllipseArray", ["x[1]", "y[2]", "F[3]"], 3.0),
                                  ("MixedPendulums", ["single.x", "x[1]", "y[2]"], 3.0),
                                  #= a set across the subscripts of one array (r[1], r[2]): a scalar set that reads
                                     the array, its state guessed by the start of the element it selects (r[2] = -0.6,
                                     not the constraint's other root) =#
                                  ("PendulumVector", ["r[1]", "r[2]", "v[1]", "F"], 3.0),
                                  #= a start on an alias: the guesses of s and of the set's state carried from it
                                     (from 0 the initial system's residuals are not finite) =#
                                  ("StartOnAlias", ["r[1]", "r[2]", "s", "v[2]"], 2.0),
                                  #= a quaternion's set of 3 of 4 beside the body's angular velocity, the states: a
                                     nonlinear loop for Q, the differentiated w relation's der(der(Q)) the solver's =#
                                  ("QuaternionFreeRotation", ["wb[1]", "wb[2]", "wb[3]", "Q[1]", "Q[3]"], 3.0))
        local scalarized = _irArraySimulate(name, names, stop; kept = false)
        #= the array code names a matrix element as Modelica writes it (x[1,2]), the scalar code x[1][2] =#
        local kept = _irArraySimulate(name, String[replace(n, "][" => ",") for n in names], stop; kept = true)
        local cn::String = OMBackend.canonicalName("IndexReduction." * name)
        @test cn in OMBackend.ARRAY_REDUCED_MODELS
        @test isapprox(kept, scalarized; atol = 1e-8, rtol = 1e-8)
        #= explicit once its derivatives are solved: array code (ArrayPreserveDE), the pendulums' dynamic state sets too
           (a set's switch: the selection and the states at once) =#
        @test cn in OMBackend.ARRAY_PRESERVE_DE_MODELS
      end
      #= a loop with two roots read after the run: Q solved from the set's states and Q * Q = 1 (Q[4] = +-sqrt). The
         run ends at Q[4] < 0; a read at t = 0 starts its Newton from the roots logged there (`_rootsAt`), not from
         the run's last ones: Q[4](0) = 1, continuous over the saved points, the set's switch (an event) included =#
      let (fm, functions) = _irArrayFlat("QuaternionFreeRotation")
        OMBackend.translate(fm; functionList = functions, scalarize = false)
        local sol::OMBackend.DifferentialEquations.SciMLBase.AbstractODESolution =
          OMBackend.simulate(OMBackend.canonicalName("IndexReduction.QuaternionFreeRotation"); tspan = (0.0, 3.0),
                                  reltol = 1e-8, abstol = 1e-8)
        local Q::Vector{Vector{Float64}} = Vector{Float64}[OMBackend.variableValues(sol, "Q[$(k)]") for k in 1:4]
        @test Q[4][1] == 1.0 && Q[4][end] < 0
        @test maximum(abs.(diff(Q[4]))) < 0.1
        @test maximum(abs(sum(Q[k][i]^2 for k in 1:4) - 1) for i in eachindex(sol.t)) < 1e-10
        @test sol(0.0; idxs = Symbol("Q[4]")) == 1.0
        @test any(i -> sol.t[i] == sol.t[i - 1] && sol.t[i] > 0, 2:length(sol.t))
      end
      #= `each start = sum(m)`: every element's start the sum, not m's elements (on the element view: sum of an
         array literal) =#
      @test _irArraySimulate("EachStartArray", ["phi1[1]", "phi1[3]", "phi2[2]"], 1.0; kept = true) ≈ fill(0.6, 3)
      @test OMBackend.canonicalName("IndexReduction.EachStartArray") in OMBackend.ARRAY_REDUCED_MODELS
      @test OMBackend.canonicalName("IndexReduction.EachStartArray") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      #= rolled components with their auxiliaries: the results of the scalarized model =#
      local damped::Vector{String} = ["a.phi1", "b.w1", "c.w1", "c.damping"]
      local dampedScalarized::Vector{Float64} = _irArraySimulate("SeparateDampedPairs", damped, 3.0; kept = false)
      @test isapprox(_irArraySimulate("SeparateDampedPairs", damped, 3.0; kept = true), dampedScalarized; atol = 1e-8, rtol = 1e-8)
      @test dampedScalarized[4] > 0.01
      @test OMBackend.canonicalName("IndexReduction.SeparateDampedPairs") in OMBackend.ARRAY_REDUCED_MODELS
      #= a derivative array solved from different bodies: solvedInArrays splits it in place, so the array code solves
         a copy and the model it was given stays as reduced (the scalarized form of the reduced model reads it) =#
      let (fm, functions) = _irArrayFlat("PendulumsFirstForceLaw")
        local reduced::_IRM.Model = OMBackend.reducedArrayModel(fm; functionList = functions)
        local names::Vector{Symbol} = Symbol[v.name for v in reduced.variables]
        @test OMBackend.generateReducedArrayPreserveDETargetCode(OMBackend.canonicalName(fm.name), reduced) !== nothing
        @test Symbol[v.name for v in reduced.variables] == names
      end
      #= no arrays to keep, of index above one: reduced in the array form all the same, for the array code (a
         scalar is an array of no dimensions); the backend's scalarization and its switch: arrayPathTests =#
      let (fm, functions) = _irArrayFlat("RigidInertias")
        local rigid::String = OMBackend.canonicalName(fm.name)
        @test OMBackend.translate(fm; scalarize = false, functionList = functions) !== nothing
        @test rigid in OMBackend.ARRAY_PRESERVE_DE_MODELS
        local inertias::Vector{String} = ["phi1", "w1", "phi2", "tau"]
        @test isapprox(_irArraySimulate("RigidInertias", inertias, 2.0; kept = true),
                       _irArraySimulate("RigidInertias", inertias, 2.0; kept = false); atol = 1e-8, rtol = 1e-8)
      end
      local firstLaw::Vector{String} = ["x[1]", "y[1]", "x[2]", "F[1]", "F[3]"]
      local firstLawScalarized::Vector{Float64} = _irArraySimulate("PendulumsFirstForceLaw", firstLaw, 1.0; kept = false)
      @test isapprox(_irArraySimulate("PendulumsFirstForceLaw", firstLaw, 1.0; kept = true), firstLawScalarized;
                     atol = 1e-8, rtol = 1e-8)
      @test OMBackend.canonicalName("IndexReduction.PendulumsFirstForceLaw") in OMBackend.ARRAY_REDUCED_MODELS
      #= the array code off: the reduced model scalarized (OMBACKEND_SCALARIZED_REDUCED_MODEL on), by default the model
         scalarized by the backend; the same results =#
      local inertia::Vector{String} = ["phi1[1]", "phi2[4]", "w2[3]", "tau[2]"]
      local arrayCode::Vector{Float64} = _irArraySimulate("InertiaArray", inertia, 2.0; kept = true)
      local inertiaName::String = OMBackend.canonicalName("IndexReduction.InertiaArray")
      OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = false
      try
        for reducedScalarized in (true, false)
          local values::Vector{Float64} =
            withenv(() -> _irArraySimulate("InertiaArray", inertia, 2.0; kept = true),
                    "OMBACKEND_SCALARIZED_REDUCED_MODEL" => reducedScalarized ? "true" : nothing)
          @test isapprox(values, arrayCode; atol = 1e-8, rtol = 1e-8)
          @test !(inertiaName in OMBackend.ARRAY_PRESERVE_DE_MODELS)
          @test (inertiaName in OMBackend.BACKEND_SCALARIZED_MODELS) == !reducedScalarized
        end
      finally
        OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = true
      end
      #= a hysteresis in a for-equation, the array code off: lifted on the scalarized reduced model (left an equation,
         its pre() read as itself, it stayed off; OMBACKEND_SCALARIZED_REDUCED_MODEL on), and by default scalarized by
         the backend; on above sin(t) = 0.9, held down to sin(t) = 0.3 =#
      local hysName::String = OMBackend.canonicalName("IndexReduction.HysteresisArray")
      for reducedScalarized in (true, false)
        OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = false
        try
          local (hysFm, hysFunctions) = _irArrayFlat("HysteresisArray")
          withenv(() -> @test(OMBackend.translate(hysFm; functionList = hysFunctions, scalarize = false) !== nothing),
                  "OMBACKEND_SCALARIZED_REDUCED_MODEL" => reducedScalarized ? "true" : nothing)
        finally
          OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = true
        end
        @test (hysName in OMBackend.ARRAY_REDUCED_MODELS) == reducedScalarized
        @test (hysName in OMBackend.BACKEND_SCALARIZED_MODELS) == !reducedScalarized
        local hys = OMBackend.simulate(hysName; tspan = (0.0, 3.5))
        for n in ("on[1]", "on[2]")
          local on::Vector{Float64} = OMBackend.variableValues(hys, n)
          @test [on[findlast(<=(t), hys.t)] for t in (1.0, 2.0, 2.5, 3.0, 3.5)] == [0.0, 1.0, 1.0, 0.0, 0.0]
        end
      end
      #= rigid pairs: phi1[i] = i (t - sin t) / 3 =#
      @test arrayCode[1] ≈ (2.0 - sin(2.0)) / 3 rtol = 1e-8
      #= x and vx the states (StateSelect.prefer): y, the root of x^2 + y^2 = 1 near its start, solved per element by
         Newton in the array code =#
      local prefer::Vector{String} = ["x[1]", "y[2]", "vx[3]", "F[1]"]
      local preferKept::Vector{Float64} = _irArraySimulate("PendulumsPrefer", prefer, 2.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.PendulumsPrefer") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      @test isapprox(preferKept, _irArraySimulate("PendulumsPrefer", prefer, 2.0; kept = false); atol = 1e-8, rtol = 1e-8)
      local kept = _irArraySimulate("BoundaryArray", ["x[1]", "x[3]"], 1.0; kept = true)
      #= x split, y kept: array code, the values of x as BoundaryArray's, y[j] = exp(-j t) =#
      local withArray::Vector{Float64} = _irArraySimulate("BoundaryWithArray", ["x[1]", "x[3]", "y[2]", "y[4]"], 1.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.BoundaryWithArray") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      @test withArray ≈ [exp(-1), 0.5 * exp(-1), exp(-2), exp(-4)] rtol = 1e-6
      #= its arrays split: the array code of its elements (elementsArrayTargetCode) =#
      @test OMBackend.canonicalName("IndexReduction.BoundaryArray") in OMBackend.ARRAY_REDUCED_MODELS
      @test kept ≈ [exp(-1), 0.5 * exp(-1)] rtol = 1e-4
      #= records and arrays through functions, a record result, a fixed = false parameter, an if-equation on time, a
         literal indexed by the iterator, a record variable's array field: array code, as the scalarized path and
         w1[i]' = drive[i] / 3, drive[i] = i (2 sin(t) + 1) before 0.5, 3 i after =#
      local recordNames::Vector{String} = ["phi1[1]", "w1[3]", "tau[2]", "drive[2]", "sum1", "weighted[2]"]
      local records::Vector{Float64} = _irArraySimulate("RecordsArray", recordNames, 1.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.RecordsArray") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      @test isapprox(records, _irArraySimulate("RecordsArray", recordNames, 1.0; kept = false); atol = 1e-8, rtol = 1e-8)
      #= separately declared components rolled (OMBACKEND_ROLL_COMPONENTS, on by default): array code, the elements
         under their own names, as scalarized; phi1 = k (t - sin(t)) / 3 =#
      local pairNames::Vector{String} = ["a.phi1", "b.phi1", "c.phi1", "c.tau", "total"]
      local rolledPairs::Vector{Float64} = _irArraySimulate("SeparatePairs", pairNames, 1.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.SeparatePairs") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      @test isapprox(rolledPairs, _irArraySimulate("SeparatePairs", pairNames, 1.0; kept = false); atol = 1e-8, rtol = 1e-8)
      @test rolledPairs[[1, 2, 3, 5]] ≈ (1 - sin(1)) / 3 .* [1, 2, 3, 6] rtol = 1e-7
      #= a semiLinear chain through a rolled pipe into an ambient (MSL DryAir2), the flow 0 at the start: MLS 3.7.2.5's
         rule per element, the chain's middle enthalpy not solved through the flow (NaN); h1 = 1 - exp(-t^2/2),
         h2 = 1 - (1 + t^2/2) exp(-t^2/2), the ambient's port at h2 =#
      local chainValues::Vector{Float64} = _irArraySimulate("SemiLinearChain", ["v1.h", "v2.h", "amb.port.h"], 1.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.SemiLinearChain") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      @test chainValues ≈ [1 - exp(-0.5), 1 - 1.5 * exp(-0.5), 1 - 1.5 * exp(-0.5)] rtol = 1e-7
      #= a when-equation in rolled components: in the array code after index reduction (the OMJLIR front half), over
         the instances; each crossing at k (t - sin(t)) / 3 = 0.01, counted once =#
      local timedNames::Vector{String} = ["a.tCross", "b.tCross", "c.tCross", "a.crossings", "c.crossings"]
      local timed::Vector{Float64} = _irArraySimulate("SeparateTimedPairs", timedNames, 1.0; kept = true)
      @test OMBackend.canonicalName("IndexReduction.SeparateTimedPairs") in OMBackend.ARRAY_PRESERVE_DE_MODELS
      local crossing::Function = (k::Int) -> begin
        local (lo::Float64, hi::Float64) = (0.01, 1.0)
        for _ in 1:60
          local mid::Float64 = (lo + hi) / 2
          k * (mid - sin(mid)) / 3 > 0.01 ? (hi = mid) : (lo = mid)
        end
        (lo + hi) / 2
      end
      @test timed[1:3] ≈ [crossing(1), crossing(2), crossing(3)] rtol = 1e-8
      @test timed[4:5] == [1.0, 1.0]
      local w05::Float64 = (2 * (1 - cos(0.5)) + 0.5) / 3
      local phi05::Float64 = (2 * (0.5 - sin(0.5)) + 0.125) / 3
      local phiEnd::Float64 = phi05 + 0.5 * w05 + 0.125
      @test records ≈ [phiEnd, 3 * w05 + 1.5, 4.0, 6.0, w05 + 0.5 + phiEnd, 0.5 * (2 * w05 + 1.0)] rtol = 1e-7
    end
    #= switch off: the frontend scalarizes =#
    withenv(() -> _irArraySimulate("InertiaArray", ["phi1[1]"], 1.0; kept = true), "OMBACKEND_ARRAY_INDEX_REDUCTION" => "false")
    @test !(OMBackend.canonicalName("IndexReduction.InertiaArray") in OMBackend.ARRAY_REDUCED_MODELS)
  end

  @testset "simulation" begin
    local (fm, functions) = _irFlat("RigidInertias")
    OMBackend.translate(fm; functionList = functions)
    local sol = OMBackend.simulate(OMBackend.canonicalName("IndexReduction.RigidInertias"); tspan = (0.0, 5.0))
    @test sol.retcode == ReturnCode.Success
    #= (J1 + J2) phi'' = sin(t): phi = (t - sin(t)) / 3 =#
    @test isapprox(OMBackend.variableValues(sol, "phi1")[end], (5 - sin(5)) / 3; rtol = 1e-3)
  end

  @testset "switch off: MTK's index reduction" begin
    local (fm, functions) = _irFlat("RigidInertias")
    local model = withenv("OMBACKEND_INDEX_REDUCTION" => "false") do
      OMBackend.omjlirModel(fm; functionList = functions)
    end
    @test model.variables[:phi2].kind isa _IRM.STATE
  end
end
