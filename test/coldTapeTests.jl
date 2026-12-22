#= Author: John Tinnerholm

   An array model's cold functions (equations!, crossings!, assertRows!, invariants!) run by a tape of operations (`ColdFunction`) give the
   bits of the functions compiled as written. =#
using Test
import OMBackend
import OMFrontend

const _COLD_TAPE_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package ColdTapes
    function pair
      input Real x;
      output Real y[2];
    algorithm
      y := {x, 2 * x};
      annotation(Inline = false);
    end pair;

    function total
      input Real v[2];
      output Real s;
    algorithm
      s := v[1] + v[2];
      annotation(Inline = false);
    end total;

    function step
      input Real x;
      output Integer n;
    algorithm
      n := if x > 0.5 then 1 else 0;
      annotation(Inline = false);
    end step;

    model Calls "a function's vector as another's argument, the zero of an Integer function without a sign"
      Real x(start = 1, fixed = true);
      Real y; Real z; Real w; Real c;
    equation
      der(x) = -x;
      y = -step(x);
      z = total(pair(x));
      w = total({x, 2 * x});
      c = -(if x > 0.7 then step(x) else x);
    end Calls;

    model Operations "powers, min and max, conditions evaluated in part"
      parameter Real k = 2.5;
      Real x(start = 1, fixed = true);
      Real a; Real b; Real c; Real d; Real e; Real f;
    equation
      der(x) = -x;
      a = x^2 + x^3 + x^5 + x^(-2);
      b = x^k;
      c = max(x, 0.5) + min(x, 0.2);
      d = atan2(x, 0.3);
      e = if x > 0.5 and not x > 0.9 or x < 0.3 then sin(x) else -x;
      f = if noEvent(x > 0.4) then sqrt(x - 0.4) else 0;
    end Operations;

    model Loops "nested loops, matrices, events"
      parameter Integer n = 4;
      parameter Real A[4, 3] = {{11, 21, 31}, {12, 22, 32}, {13, 23, 33}, {14, 24, 34}};
      Real x[n](each start = 1, each fixed = true);
      Real y[n, 3];
      Real s[n];
      Integer k(start = 0, fixed = true);
    equation
      for i in 1:n loop
        der(x[i]) = -i * x[i];
        s[i] = y[i, 1] + y[i, 2] + y[i, 3];
        for j in 1:3 loop
          y[i, j] = A[i, j] * x[i] + x[n + 1 - i];
        end for;
      end for;
      when {x[1] < 0.5, x[2] < 0.5, time > 1} then
        k = pre(k) + 1;
      end when;
    end Loops;
  end ColdTapes;"""

const _TAPE_CODE = OMBackend.CodeGeneration.ArrayPreserveDE

"`ColdTapes.model` simulated with its cold functions on their tapes, or compiled: the solution and its module."
function _coldRun(model::String, tapes::Bool)
  local before::Bool = _TAPE_CODE.TAPES[]
  local name::String = "ColdTapes." * model
  _TAPE_CODE.TAPES[] = tapes
  try
    OMBackend.forgetModel(name)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(_COLD_TAPE_MODELS); scalarize = false)
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
    @test OMBackend.canonicalName(name) in OMBackend.ARRAY_PRESERVE_DE_MODELS
    local sol = OMBackend.simulate(name; tspan = (0.0, 2.0), reltol = 1e-6)
    return (sol, OMBackend._modelModule(Symbol(OMBackend.canonicalName(name))))
  finally
    _TAPE_CODE.TAPES[] = before
  end
end

"The algebraic and discrete values at each point of the solution."
_pointsOf(sol, model::Module) =
  Base.invokelatest(() -> [model.pointValues(sol.u[k], sol.prob.p, sol.t[k], true) for k in eachindex(sol.t)])

@testset "A cold function by its tape: the bits of the compiled one ($(model))" for model in ("Calls", "Operations", "Loops")
  local (compiled, compiledModel::Module) = _coldRun(model, false)
  local expected = _pointsOf(compiled, compiledModel)
  local (sol, tapeModel::Module) = _coldRun(model, true)
  @test Base.invokelatest(() -> tapeModel.ColdCode.equations! isa _TAPE_CODE.ColdFunction)
  @test isequal(sol.t, compiled.t) && isequal(sol.u, compiled.u)
  @test isequal(_pointsOf(sol, tapeModel), expected)
  local equations::Function = Base.invokelatest(() -> tapeModel.ColdCode.equations!)
  @test equations.compiled === nothing

  #= one solution read from several threads, whose points share the state =#
  local read = [Threads.@spawn _pointsOf($sol, $tapeModel) for _ in 1:8]
  @test all(r -> isequal(fetch(r), expected), read)

  #= past the limit: compiled as written =#
  @atomic equations.ran = _TAPE_CODE.tapeLimit(equations.tape) + 1
  @test isequal(_pointsOf(sol, tapeModel), expected)
  @test equations.compiled !== nothing
end

@testset "A tape's operations" begin
  local none = s -> nothing
  local own = s -> error("a statement of its own")
  local run = (stmts::Vector{Any}, a::Vector{Float64}) -> begin
    local tape = _TAPE_CODE.coldTape(stmts, Dict{Symbol, Any}(), own, none)
    local buffers = Vector{Float64}[a, [0.5], [0.0], [2.0], [3.0], [0.0], [0.0], [0.0], [1.0]]
    #= the operations alone: no parameters are read =#
    (tape, buffers)
  end
  #= a loop's executed operations: its body by its passes =#
  local (tape, _) = run(Any[:(for _k = 0:9; a[1 + _k] = 2.0 * a[1 + _k]; end)], zeros(10))
  @test tape.executed > 30 && length(tape.code) == 5
  #= a table picks the elements: written out =#
  local (table, _) = run(Any[:(for _c = 1:2; local s1 = $([3 1])[1, _c]; a[s1] = 1.0; end)], zeros(3))
  @test all(i -> i.op !== _TAPE_CODE.T_LOOP, table.code)
  #= what it refuses is the model's own, with the statements around that share a local =#
  local taken = Vector{Any}[]
  _TAPE_CODE.coldTape(Any[:(a[1] = 1.0), :(local _e = unknown(a[1])), :(a[2] = 2.0), :(a[3] = _e), :(a[4] = 4.0)], Dict{Symbol, Any}(),
                      s -> (push!(taken, s); sin), none)
  @test length(taken) == 1 && length(taken[1]) == 3
end
