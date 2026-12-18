#= The constant part of a function, for the calls that give it constant arguments (SimCode constantArguments,
   AlgorithmicCodeGeneration `_overConstants`): MSL's PumpCharacteristics.quadraticFlow solved a 3 x 3 system of its
   constant nominal points at each call (Fluid.Examples.AST_BatchPlant: 216 ns and 35 allocations a call, 16 calls a
   right-hand side). A variant of the function has those arguments as protected variables, and they and the
   protected variables that read only them are computed once. A parameter is a constant only where the model is
   not simulated again with other parameters (`OMBackend.withFixedParameters`). =#
using Test
import OMBackend

@testset "A function's part that reads constant arguments only" begin
  local SC = OMBackend.SimCode
  local IR = OMBackend.OMJLIR
  local src = SC.NO_SOURCE
  local arrayTy = SC.TYPE_ARRAY(SC.TYPE_REAL(), [2])
  local var = (n::Symbol, ty::SC.SType = SC.TYPE_REAL()) -> SC.EXP_CREF(SC.SimCref(n, Int[], IR.ComponentRef(n)), ty)
  local element = (n::Symbol, k::Int) -> SC.ASUB(var(n, arrayTy), SC.Exp[SC.ICONST(k)])
  local fv = (n::Symbol, ty::SC.SType = SC.TYPE_REAL(), default::Union{Nothing, SC.Exp} = nothing) ->
    SC.FunctionVariable(String(n), ty, SC.Exp[], default, Pair{String, SC.Exp}[], IR.ComponentRef(n))
  local binary = (a::SC.Exp, op::SC.OpKind, b::SC.Exp) -> SC.BINARY(a, op, b)
  local line = (k::SC.Exp) -> SC.CALL(:line, SC.Exp[k], SC.TYPE_REAL(), SC.CALL_FUNCTION)
  local literal = SC.ARRAY_EXP(arrayTy, true, SC.Exp[SC.RCONST(1.0), SC.RCONST(3.0)])

  #= function curve(x, k[2]): s = line(k); t = s + k[1]; u = 2 x; w = line(k), assigned by the algorithm
     algorithm w := x; y := s x + t + u + w =#
  local locals = SC.FunctionVariable[fv(:t, SC.TYPE_REAL(), binary(var(:s), SC.OP_ADD, element(:k, 1))),
                                     fv(:s, SC.TYPE_REAL(), line(var(:k, arrayTy))),
                                     fv(:u, SC.TYPE_REAL(), binary(SC.RCONST(2.0), SC.OP_MUL, var(:x))),
                                     fv(:w, SC.TYPE_REAL(), line(var(:k, arrayTy)))]
  local body = SC.Statement[SC.ASSIGN(var(:w), var(:x), src),
                            SC.ASSIGN(var(:y), binary(binary(binary(var(:s), SC.OP_MUL, var(:x)), SC.OP_ADD, var(:t)), SC.OP_ADD,
                                                      binary(var(:u), SC.OP_ADD, var(:w))), src)]
  local curve = SC.MODELICA_FUNCTION("curve", SC.FunctionVariable[fv(:x), fv(:k, arrayTy)], SC.FunctionVariable[fv(:y)], locals, body, nothing)
  @test isempty(curve.constantLocals)

  #= the protected variables that read only k, each after the ones it reads; not the one the algorithm assigns, nor
     the one that reads x =#
  @test SC.constantLocalsOf(curve, Set{String}(["k"])) == ["s", "t"]
  @test isempty(SC.constantLocalsOf(curve, Set{String}(["x"])))
  #= none where no default calls a function of the model: arithmetic stays in the call =#
  local plain = SC.MODELICA_FUNCTION("plain", curve.inputs, curve.outputs,
                                     SC.FunctionVariable[fv(:s, SC.TYPE_REAL(), binary(element(:k, 1), SC.OP_MUL, SC.RCONST(2.0)))],
                                     SC.Statement[SC.ASSIGN(var(:y), binary(var(:s), SC.OP_MUL, var(:x)), src)], nothing)
  @test isempty(SC.constantLocalsOf(plain, Set{String}(["k"])))

  #= the variant: k a protected variable bound to the argument, x its input =#
  local variant = SC.withConstantArguments(curve, "curve__k1", Union{Nothing, SC.Exp}[nothing, literal], ["s", "t"])
  @test [v.name for v in variant.inputs] == ["x"]
  @test variant.locals[1].name == "k" && variant.locals[1].default === literal
  @test variant.constantLocals == ["k", "s", "t"]
  @test variant.statements === curve.statements && variant.derivative === nothing

  #= what a constant argument is: a literal, an array of them, a constant of the model; a parameter only where the
     parameters are fixed; no other variable =#
  local simvar = (n::String, kind::SC.SimVarType, irKind::IR.VariableKind) ->
    SC.SIMVAR(n, nothing, kind, SC.NO_ATTRIBUTES, SC.TYPE_REAL(), Int[2], irKind, nothing, IR.ComponentRef(Symbol(n)))
  local variables = SC.OrderedDict{String, Tuple{Int, SC.SIMVAR}}(
    "kc" => (1, simvar("kc", SC.PARAMETER(nothing, literal), IR.CONSTANT())),
    "kp" => (2, simvar("kp", SC.PARAMETER(nothing, literal), IR.PARAMETER())),
    "kq" => (3, simvar("kq", SC.PARAMETER(nothing, nothing), IR.PARAMETER())),
    "ka" => (4, simvar("ka", SC.ALG_VARIABLE(0), IR.ALGEBRAIC())))
  @test SC.constantArgument(literal, variables, false) === literal
  @test SC.constantArgument(SC.UNARY(SC.OP_UMINUS, SC.RCONST(2.0)), variables, false) !== nothing
  @test SC.constantArgument(var(:kc, arrayTy), variables, false) === literal
  @test SC.constantArgument(var(:kp, arrayTy), variables, false) === nothing
  @test SC.constantArgument(var(:kp, arrayTy), variables, true) === literal
  @test SC.constantArgument(var(:kq, arrayTy), variables, true) === nothing
  @test SC.constantArgument(var(:ka, arrayTy), variables, true) === nothing
  @test SC.constantArgument(binary(SC.RCONST(1.0), SC.OP_ADD, SC.RCONST(2.0)), variables, true) === nothing
  #= an array given by its elements (`{kp[1], kp[2]}`, as OMFrontend writes an array parameter given whole): the
     elements' values =#
  local byElements = (n::Symbol) -> SC.ARRAY_EXP(arrayTy, true, SC.Exp[element(n, 1), element(n, 2)])
  @test SC.constantArgument(element(:kc, 2), variables, false) == SC.RCONST(3.0)
  @test SC.constantArgument(byElements(:kc), variables, false) == literal
  @test SC.constantArgument(byElements(:kp), variables, false) === nothing
  @test SC.constantArgument(byElements(:kp), variables, true) == literal
  @test SC.constantArgument(element(:kc, 3), variables, false) === nothing
  @test SC.constantArgument(SC.EXP_CREF(SC.SimCref(:kp, Int[1], IR.elementCref(IR.ComponentRef(:kp), Int[1])), SC.TYPE_REAL()), variables, true) == SC.RCONST(1.0)

  #= the calls: one variant for equal constants, another for others; a parameter's only with the parameters fixed;
     at most CONSTANT_ARGUMENT_VARIANTS of a model =#
  local state = (fixed::Bool) -> SC.ConstantArguments(Dict{String, SC.MODELICA_FUNCTION}("curve" => curve, "plain" => plain), Set{String}(["curve"]),
                                                      variables, fixed, Dict{Tuple{String, UInt64}, Vector{String}}(), Dict{String, String}(),
                                                      SC.ModelicaFunction[], Dict{String, Int}())
  local call = (k::SC.Exp, f::Symbol = :curve) -> SC.CALL(f, SC.Exp[var(:ka), k], SC.TYPE_REAL(), SC.CALL_FUNCTION)
  local s = state(false)
  local first = SC.variantCall(call(literal), s)
  @test first isa SC.CALL && first.name === :curve__k1 && length(first.args) == 1 && first.args[1] == var(:ka)
  @test SC.variantCall(call(var(:kc, arrayTy)), s).name === :curve__k1
  local other = SC.ARRAY_EXP(arrayTy, true, SC.Exp[SC.RCONST(1.0), SC.RCONST(3.5)])
  @test SC.variantCall(call(other), s).name === :curve__k2
  @test length(s.made) == 2 && s.made[2].locals[1].default === other
  local unchanged = call(var(:kp, arrayTy))
  @test SC.variantCall(unchanged, s) === unchanged
  @test SC.variantCall(call(literal, :plain), s).name === :plain
  local allConstant = SC.CALL(:curve, SC.Exp[SC.RCONST(1.0), literal], SC.TYPE_REAL(), SC.CALL_FUNCTION)
  @test SC.variantCall(allConstant, s) === allConstant
  @test SC.variantCall(unchanged, state(true)).name === :curve__k1
  local many = state(false)
  for j in 1:(SC.CONSTANT_ARGUMENT_VARIANTS + 2)
    SC.variantCall(call(SC.ARRAY_EXP(arrayTy, true, SC.Exp[SC.RCONST(Float64(j)), SC.RCONST(3.0)])), many)
  end
  @test length(many.made) == SC.CONSTANT_ARGUMENT_VARIANTS

  #= the code: the constant locals computed once, in a closure's captured tuple; the body takes them from it =#
  local AG = OMBackend.CodeGeneration.AlgorithmicCodeGeneration
  local code = string(AG._functionCode(variant, false).lambda)
  @test occursin("let _CONSTANT_LOCALS", code) && occursin("local s = _CONSTANT_LOCALS[2]", code)
  @test !occursin("_CONSTANT_LOCALS", string(AG._functionCode(curve, false).lambda))
  #= evaluated: line(k) = k[2] - k[1] = 2 called once for s where the function is defined, and at each call for w (which
     the algorithm assigns); y = s x + t + u + w = 2 x + 3 + 2 x + x =#
  local M = Module()
  Core.eval(M, :(import OMBackend; const CALLS = Ref(0); line(k) = (CALLS[] += 1; k[2] - k[1])))
  local compiled = Core.eval(M, AG._functionCode(variant, false).lambda)
  @test M.CALLS[] == 1
  @test Base.invokelatest(compiled, 2.0) == 13.0 && Base.invokelatest(compiled, 0.0) == 3.0
  @test M.CALLS[] == 3
  local original = Core.eval(M, AG._functionCode(curve, false).lambda)
  @test Base.invokelatest(original, 2.0, [1.0, 3.0]) == 13.0 && M.CALLS[] == 5
end

@testset "Constant arguments on the array path" begin
  #= curve(v, xs, ys): the line through two points, its coefficients a protected variable bound to a function of the
     points. der(x) = -curve(x, {0, 1}, {1, 3}) = -(1 + 2 x), x(0) = 0: x(1) = (exp(-2) - 1) / 2. The points constants:
     a variant; the ordinates a parameter: a variant only with the parameters fixed =#
  local program = Modelica"""
    package ConstantArguments
      function line "the intercept and slope of the line through two points"
        input Real xs[2];
        input Real ys[2];
        output Real c[2];
      algorithm
        c[2] := (ys[2] - ys[1]) / (xs[2] - xs[1]);
        c[1] := ys[1] - c[2] * xs[1];
        annotation(Inline = false);
      end line;
      function curve
        input Real v;
        input Real xs[2];
        input Real ys[2];
        output Real y;
      protected
        Real c[2] = line(xs, ys);
      algorithm
        y := c[1] + c[2] * v;
        annotation(Inline = false);
      end curve;
      model Constants
        constant Real xs[2] = {0, 1};
        constant Real ys[2] = {1, 3};
        Real x(start = 0, fixed = true);
        Real z[2](each start = 0, each fixed = true);
      equation
        der(x) = -curve(x, xs, ys);
        for i in 1:2 loop
          der(z[i]) = -curve(z[i], xs, ys);
        end for;
      end Constants;
      model Parameters
        constant Real xs[2] = {0, 1};
        parameter Real ys[2] = {1, 3};
        Real x(start = 0, fixed = true);
        Real z[2](each start = 0, each fixed = true);
      equation
        der(x) = -curve(x, xs, ys);
        for i in 1:2 loop
          der(z[i]) = -curve(z[i], xs, ys);
        end for;
      end Parameters;
    end ConstantArguments;"""
  local exact = (exp(-2.0) - 1) / 2
  local codeOf = (name::String) -> string(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE[name][1])
  local constants = _translateProgram(program, "ConstantArguments.Constants"; scalarized = false)
  @test _arrayPathTaken(constants)
  @test occursin("ConstantArguments_curve__k1", codeOf(constants)) && !occursin("ConstantArguments_curve__k2", codeOf(constants))
  @test _values(OMBackend.simulate(constants; tspan = (0.0, 1.0), reltol = 1e-8), ["x", "z[2]"]) ≈ [exact, exact] rtol = 1e-6
  local parameters = _translateProgram(program, "ConstantArguments.Parameters"; scalarized = false)
  @test _arrayPathTaken(parameters) && !occursin("__k1", codeOf(parameters))
  @test _values(OMBackend.simulate(parameters; tspan = (0.0, 1.0), reltol = 1e-8), ["x", "z[2]"]) ≈ [exact, exact] rtol = 1e-6
  #= another value of the parameter at a run: der(x) = -(2 + 2 x), x(1) = exp(-2) - 1 =#
  local moved = OMBackend.simulate(parameters; tspan = (0.0, 1.0), reltol = 1e-8, parameters = Dict("ys[1]" => 2.0, "ys[2]" => 4.0))
  @test _values(moved, ["x"]) ≈ [exp(-2.0) - 1] rtol = 1e-6
  #= the parameters fixed: the parameter's value as a constant =#
  OMBackend.withFixedParameters() do
    _translateProgram(program, "ConstantArguments.Parameters"; scalarized = false)
  end
  @test _arrayPathTaken(parameters) && occursin("ConstantArguments_curve__k1", codeOf(parameters))
  @test _values(OMBackend.simulate(parameters; tspan = (0.0, 1.0), reltol = 1e-8), ["x", "z[2]"]) ≈ [exact, exact] rtol = 1e-6
end
