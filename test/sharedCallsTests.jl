#= Author: John Tinnerholm

   The array code's calls of the model's pure functions with the same arguments made once in a generated function
   (ArrayPreserveDE._shareCalls): a record-valued call is one call per field read. MSL BatchPlant_StandardWater's
   right-hand side made 988 calls of IF97's waterBaseProp_ph with 10 different arguments (solve 2.08 -> 1.40 s,
   rebuild 11.0 -> 7.8 s, results bit-identical). A write of what a call reads, or a mutating call, ends its share;
   a call in a branch only stays there; an impure function's calls are all kept. A loop over literal columns shares
   in its body, each pass on its own (one statement of a two-instance class read 67 fields of one waterBaseProp_ph
   call: the right-hand side 143 -> 77 us). =#
using Test
import OMBackend
import OMFrontend

"""
The statements `stmts` run as a function of `a`, `u`, `p`, `f` and `g!`: the buffer `a` after them and the number of
calls of `f`.
"""
function _runStatements(stmts::Vector{Any})::Tuple{Vector{Float64}, Int}
  local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local f::Function = (x::Float64) -> (calls[] += 1; x^2 + 1)
  local g!::Function = (a::Vector{Float64}) -> (a[6] = 7.0; nothing)
  local fn::Function = Core.eval(Main, :((a, u, p, f, g!) -> begin
                                           $(stmts...)
                                           a
                                         end))
  local a::Vector{Float64} = Base.invokelatest(fn, zeros(6), [1.0, 2.0], (d = [3.0], values = [4.0], cols = [2, 1]), f, g!)
  return (a, calls[])
end

@testset "Shared calls of pure functions (array code)" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local stmts::Vector{Any} = Any[
    :(a[1] = f(u[1]) + f(u[1])),                 #= shared from here =#
    :(a[2] = if u[1] > 0; f(u[2]) else 0.0 end), #= in a branch only: stays =#
    :(a[3] = f(u[2]) * f(p.d[1])),               #= both shared from here =#
    :(p.d[1] = 2.0),                             #= a write of what f(p.d[1]) reads: evaluated again after it =#
    :(a[4] = f(p.d[1]) + f(u[1])),
    :(g!(a)),                                    #= a mutating call: every share ends =#
    :(a[5] = f(u[1]))]
  local shared::Vector{Any} = APDE._shareCalls(stmts, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  @test shared[3] == stmts[2]
  local (plainA::Vector{Float64}, plainCalls::Int) = _runStatements(stmts)
  local (sharedA::Vector{Float64}, sharedCalls::Int) = _runStatements(shared)
  @test sharedA == plainA
  @test (plainCalls, sharedCalls) == (8, 6)
  #= f impure (not among the pure functions): every call kept =#
  @test APDE._shareCalls(stmts, Set{Symbol}(), Base.RefValue{Int}(0)) == stmts
  #= a nested call, a `let` that binds an argument's name, a statement that leaves early, a write of `p.values` =#
  local more::Vector{Any} = Any[
    :(a[1] = f(f(u[1])) + f(f(u[1]))),       #= f(u[1]) once, then f(_call1) once =#
    :(a[2] = let u = [5.0]; f(u[1]) end),    #= its own u: stays; a binding of a buffer's name ends every share =#
    :(if f(u[2]) > 100.0; return a; end),    #= leaves early: shares none of its own =#
    :(a[3] = f(u[2]) + f(u[2]) + f(u[1])),   #= both shared from here =#
    :(a[4] = f(p.values[1])),                #= shared from here =#
    :(p.values[1] = 5.0),                    #= a write of what f(p.values[1]) reads: evaluated again after it =#
    :(a[5] = f(p.values[1]) + f(p.values[1]))]
  local sharedMore::Vector{Any} = APDE._shareCalls(more, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  @test more[2] in sharedMore && more[3] in sharedMore
  local (plainMoreA::Vector{Float64}, plainMoreCalls::Int) = _runStatements(more)
  local (sharedMoreA::Vector{Float64}, sharedMoreCalls::Int) = _runStatements(sharedMore)
  @test sharedMoreA == plainMoreA
  @test (plainMoreCalls, sharedMoreCalls) == (12, 8)

  #= loops over literal columns: the calls at subscripts in the loop's counter shared in each pass =#
  local loops::Vector{Any} = Any[
    :(for _k = 0:1
        a[1 + _k] = f(u[1 + _k]) + f(u[1 + _k]) * f(u[1 + _k])   #= one call a pass =#
        a[3 + _k] = f(u[1 + _k]) + 1.0                            #= the first statement's =#
      end),
    :(for _k = 0:1
        a[5 + _k] = if u[1] > 100.0; f(u[1 + _k]) + f(u[1 + _k]) else f(u[2 - _k]) end   #= in branches only: stay =#
      end),
    :(for _k = 0:1
        u[1 + _k] = f(u[1 + _k]) + f(u[1 + _k])                   #= writes the buffer it reads: none shared =#
      end),
    :(for _k = 0:1
        a[1 + _k] += f(u[1]) + f(u[1]) + f(u[1 + _k])             #= f(u[1]) once, before the loop (no pass writes u) =#
      end),
    :(for _k = 1:length(u)
        a[_k] += f(u[_k]) + f(u[_k])                              #= a range that is no literal: stays =#
      end)]
  local sharedLoops::Vector{Any} = APDE._shareCalls(loops, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  @test sharedLoops[2] == loops[2] && sharedLoops[3] == loops[3] && sharedLoops[6] == loops[5]
  @test sharedLoops[4] isa Expr && sharedLoops[4].head === :local
  local (plainLoopA::Vector{Float64}, plainLoopCalls::Int) = _runStatements(loops)
  local (sharedLoopA::Vector{Float64}, sharedLoopCalls::Int) = _runStatements(sharedLoops)
  @test sharedLoopA == plainLoopA
  #= 8 + 2 + 4 + 6 + 4 calls; shared 2 + 2 + 4 + (1 + 2) + 4 =#
  @test (plainLoopCalls, sharedLoopCalls) == (24, 15)
  #= a loop inside a loop with the same counter, and a `let` that binds the counter: the outer pass's value is not theirs =#
  local nested::Vector{Any} = Any[
    :(for _k = 0:1
        a[1 + _k] = f(u[1 + _k]) + f(u[1 + _k])
        for _k = 0:1
          a[3 + _k] = f(u[1 + _k]) + f(u[2 - _k])
        end
        a[5 + _k] = let _k = 1 - _k; f(u[1 + _k]) end
        for _k = 0:(length(u) - 1)                #= a range that is no literal binds the counter too =#
          a[5 + _k] += f(u[1 + _k]) / 2
        end
      end)]
  local sharedNested::Vector{Any} = APDE._shareCalls(nested, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  local (plainNestedA::Vector{Float64}, plainNestedCalls::Int) = _runStatements(nested)
  local (sharedNestedA::Vector{Float64}, sharedNestedCalls::Int) = _runStatements(sharedNested)
  @test sharedNestedA == plainNestedA
  @test (plainNestedCalls, sharedNestedCalls) == (18, 16)

  #= a loop over a class's columns: the calls at subscripts in the slot it declares (`local s1 = table[1, _c]`) shared
     in each pass; not those in a slot the body binds again (an assignment, one in a tuple, a loop inside that
     declares it too), nor in a slot that is no element of a table of integers =#
  local table::Matrix{Int} = [2 1; 2 1]
  local slot::Expr = Expr(:local, Expr(:(=), :s1, Expr(:ref, table, 1, :_c)))
  local slots::Vector{Any} = Any[
    Expr(:for, :(_c = 1:2), Expr(:block, slot,
      :(a[s1] = f(u[s1]) + f(u[s1]) * f(u[s1])),
      :(a[2 + s1] = f(u[s1]) + f(u[3 - s1])))),
    Expr(:for, :(_c = 1:2), Expr(:block, copy(slot),
      :(a[4 + s1] = f(u[s1]) + f(u[s1])),
      :(s1 = 3 - s1),
      :(a[4 + s1] += f(u[s1]) + f(u[s1])))),
    :(for _c = 1:2
        local s1 = length(u) + 1 - _c
        a[s1] += f(u[s1]) - f(u[s1])
      end),
    Expr(:for, :(_c = 1:2), Expr(:block, copy(slot),
      :(a[s1] += f(u[s1]) / 4),
      :((s1, _y) = (3 - s1, 0.0)),
      :(a[s1] += f(u[s1]) / 8))),
    Expr(:for, :(_c = 1:2), Expr(:block, copy(slot),
      :(a[2 + s1] += f(u[s1]) / 16),
      Expr(:for, :(_d = 1:1), Expr(:block, Expr(:local, Expr(:(=), :s1, Expr(:ref, table, 1, :(3 - _c)))),
        :(a[2 + s1] += f(u[s1]) / 32))))),
    :(for _c = 1:2
        local s1 = p.cols[_c]
        a[4 + s1] += f(u[s1]) - f(u[s1]) / 2
      end)]
  local sharedSlots::Vector{Any} = APDE._shareCalls(slots, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  @test all(k::Int -> sharedSlots[k] == slots[k], 2:6)
  @test APDE._bindings(slots[1], :s1) == 1 && APDE._bindings(slots[2], :s1) == 2 && APDE._bindings(slots[4], :s1) == 2 &&
        APDE._bindings(slots[5], :s1) == 2
  @test APDE._bindings(:(g = s1 -> s1 + 1), :s1) == 1 && APDE._bindings(:(local s1), :s1) == 1 &&
        APDE._bindings(:(s1::Int = 2), :s1) == 1 && APDE._bindings(:(a[s1] = 2.0), :s1) == 0
  local (plainSlotA::Vector{Float64}, plainSlotCalls::Int) = _runStatements(slots)
  local (sharedSlotA::Vector{Float64}, sharedSlotCalls::Int) = _runStatements(sharedSlots)
  @test sharedSlotA == plainSlotA
  #= 2 x (5 + 4 + 2 + 2 + 2 + 2) calls; the first loop's 2 x 2 =#
  @test (plainSlotCalls, sharedSlotCalls) == (34, 28)
  #= a run rolled with a table: the calls at subscripts read from it by the counter shared in each pass =#
  local columns::Vector{Int} = [2, 1]
  local tabled::Vector{Any} = Any[
    Expr(:for, :(_run = 0:1), Expr(:block,
      Expr(:(=), :(a[1 + _run]), Expr(:call, :+, Expr(:call, :f, Expr(:ref, :u, Expr(:ref, columns, :(_run + 1)))),
                                      Expr(:call, :f, Expr(:ref, :u, Expr(:ref, columns, :(_run + 1))))))))]
  local sharedTabled::Vector{Any} = APDE._shareCalls(tabled, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  local (plainTabledA::Vector{Float64}, plainTabledCalls::Int) = _runStatements(tabled)
  local (sharedTabledA::Vector{Float64}, sharedTabledCalls::Int) = _runStatements(sharedTabled)
  @test sharedTabledA == plainTabledA
  @test (plainTabledCalls, sharedTabledCalls) == (4, 2)
  #= rolled runs of a record's fields (MSL Spice3BenchmarkFourBitBinaryAdder: `bjtNoBypassCode(..., [a[i], ...])[1 + _run]`,
     the BJT model once per field): an array argument of plain elements is plain; the call the same in every pass made
     once before the loop; a period's call in each pass once, its writes at other elements of the pass; not before a
     loop one of whose passes writes what it reads =#
  local runH = (ss::Vector{Any}) -> begin
    local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local h::Function = (x::Vector{Float64}) -> (calls[] += 1; [x[1] + x[2], x[1] * x[2], x[1] - x[2]])
    local fn::Function = Core.eval(Main, :((a, u, h) -> begin $(ss...); a end))
    (Base.invokelatest(fn, zeros(8), [1.0, 2.0], h), calls[])
  end
  local runs::Vector{Any} = Any[
    :(for _run = 0:2
        a[1 + _run] = h([u[1], u[2]])[1 + _run]              #= one call, before the loop =#
      end),
    :(for _run = 0:1
        a[4 + -2 * _run] = h([u[1 + _run], u[2]])[1]          #= a period of two: one call a pass =#
        a[5 + -2 * _run] = h([u[1 + _run], u[2]])[2]
      end),
    :(for _run = 0:1
        a[6 + _run] = h([a[7], u[1]])[1 + _run]               #= its second pass writes a[7], which it reads: stays =#
      end)]
  local sharedRuns::Vector{Any} = APDE._shareCalls(runs, Set{Symbol}([:h]), Base.RefValue{Int}(0))
  @test sharedRuns[end] == runs[3]
  local (plainRunA::Vector{Float64}, plainRunCalls::Int) = runH(runs)
  local (sharedRunA::Vector{Float64}, sharedRunCalls::Int) = runH(sharedRuns)
  @test sharedRunA == plainRunA
  #= 3 + 4 + 2 calls; shared 1 + 2 + 2 =#
  @test (plainRunCalls, sharedRunCalls) == (9, 5)
  #= the same with a parameter of a component array's instance (`P_vds[2]`, MSL Spice3 InvertersApartRecord's MOSFETs:
     mosCalcNoBypassCode once per field read, the right-hand side 1481 -> 706 ns); a write through a parameter view
     writes anything =#
  local runP = (ss::Vector{Any}) -> begin
    local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local h::Function = (x::Vector{Float64}) -> (calls[] += 1; [x[1] + x[2], x[1] * x[2], x[1] - x[2]])
    local fn::Function = Core.eval(Main, :((a, u, h, P_vds) -> begin $(ss...); a end))
    (Base.invokelatest(fn, zeros(8), [1.0, 2.0], h, [3.0, 4.0]), calls[])
  end
  local paramRuns::Vector{Any} = Any[
    :(for _run = 0:2
        a[1 + _run] = h([u[1], P_vds[2]])[1 + _run]          #= one call, before the loop =#
      end),
    :(P_vds[2] = 5.0),
    :(for _run = 0:1
        a[4 + _run] = h([u[1], P_vds[2]])[1 + _run]          #= after the write: one call of its own =#
      end)]
  local sharedParamRuns::Vector{Any} = APDE._shareCalls(paramRuns, Set{Symbol}([:h]), Base.RefValue{Int}(0))
  local (plainParamA::Vector{Float64}, plainParamCalls::Int) = runP(paramRuns)
  local (sharedParamA::Vector{Float64}, sharedParamCalls::Int) = runP(sharedParamRuns)
  @test sharedParamA == plainParamA
  @test (plainParamCalls, sharedParamCalls) == (5, 2)
  #= the elementary functions (`_PURE_MATH`) shared as the model's pure functions: sin(u[1]) once (MSL DoublePendulum's
     right-hand side 260 -> 204 ns) =#
  local math::Vector{Any} = Any[:(a[1] = sin(u[1]) + cos(u[1])), :(a[2] = sin(u[1]) * cos(u[1])), :(a[3] = sin(u[2]))]
  local sharedMath::Vector{Any} = APDE._shareCalls(math, APDE._PURE_MATH, Base.RefValue{Int}(0))
  @test count(st -> occursin("sin(u[1])", string(st)), sharedMath) == 1
  @test count(st -> occursin("cos(u[1])", string(st)), sharedMath) == 1
  @test _runStatements(sharedMath)[1] == _runStatements(math)[1]
  #= a call of a shared call's value (MSL RoomCO2WithControls' `spliceFunction(_call1, _call2, u[21] - 273.16, 1.0)`):
     plain in the round after its argument's call was shared; after the write of u[1] each anew =#
  local rounds::Vector{Any} = Any[:(a[1] = f(f(u[1]) - 1.0)), :(a[2] = f(f(u[1]) - 1.0) * 2.0), :(u[1] = 3.0),
                                  :(a[3] = f(f(u[1]) - 1.0))]
  local sharedRounds::Vector{Any} = APDE._shareCalls(rounds, Set{Symbol}([:f]), Base.RefValue{Int}(0))
  @test _runStatements(sharedRounds)[1] == _runStatements(rounds)[1]
  @test (_runStatements(rounds)[2], _runStatements(sharedRounds)[2]) == (6, 4)
  #= a call with a closure of a pure function (MSL RoomCO2WithControls' `solveOneNonlinearEquation(x -> T_phX_f_nonlinear(x,
     u[1], a[584], [u[2]]), ...)` in two statements): once; with a closure of an impure function (`g!`) every call kept =#
  local solve::Function = (h::Function, y::Float64) -> h(y) + h(2 * y)
  local runSolve(st::Vector{Any})::Tuple{Vector{Float64}, Int} = begin
    local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local f::Function = (x::Float64, v::Vector{Float64}) -> (calls[] += 1; x * v[1])
    local fn::Function = Core.eval(Main, :((a, u, f, solve) -> begin $(st...); a end))
    (Base.invokelatest(fn, zeros(2), [1.0, 2.0], f, solve), calls[])
  end
  local closures::Vector{Any} = Any[:(a[1] = solve((x,) -> f(x, [u[2]]), 1.0)), :(a[2] = solve((x,) -> f(x, [u[2]]), 1.0) + u[1])]
  local sharedClosures::Vector{Any} = APDE._shareCalls(closures, Set{Symbol}([:f, :solve]), Base.RefValue{Int}(0))
  @test runSolve(sharedClosures)[1] == runSolve(closures)[1]
  @test (runSolve(closures)[2], runSolve(sharedClosures)[2]) == (4, 2)
  @test APDE._shareCalls(closures, Set{Symbol}([:solve]), Base.RefValue{Int}(0)) == closures
  #= a loop family's residuals (`_loopResidualFunction`): a call at literal subscripts once for its rows, one at an
     instance's column (`_col`) in each row =#
  local residuals::Expr = APDE._loopResidualFunction(1, Expr(:block,
    :(let _col = COLS[1, _m]
        _rv[1] = f(u[1]) * a[1] - f(u[1]) + f(u[_col])
      end),
    :(let _col = COLS[2, _m]
        _rv[2] = a[2] - f(u[1]) * f(u[_col])
      end)), Any[], Set{Symbol}([:f]))
  local residualText::String = string(residuals)
  @test length(collect(eachmatch(r"f\(u\[1\]\)", residualText))) == 1
  @test length(collect(eachmatch(r"f\(u\[_col\]\)", residualText))) == 2

  #= a model: a record bound by a call, read by its fields, and a function called in several equations =#
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package SharedCalls
      record R
        Real a; Real b; Real c;
      end R;
      function props
        input Real x;
        output R r;
      protected
        Real s = 0;
      algorithm
        for i in 1:3 loop
          s := s + x / 3;
        end for;
        r := R(s, 2 * s, s ^ 2);
      end props;
      function sq
        input Real x;
        output Real y = 0;
      algorithm
        for i in 1:2 loop
          y := y + x ^ 2 / 2;
        end for;
      end sq;
      model M
        Real x(start = 1, fixed = true);
        R r = props(x);
        Real y;
        Real w;
      equation
        der(x) = -r.a + sq(x) - sq(x);
        y = r.b + r.c + sq(x);
        w = if time > 0.5 then sq(2 * x) else sq(x);
      end M;
    end SharedCalls;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("SharedCalls.M", OMFrontend.translateToSCode(program); scalarize = false)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  local name::String = OMBackend.canonicalName("SharedCalls.M")
  try
    @test name in OMBackend.ARRAY_PRESERVE_DE_MODELS
    #= the calls of each generated function by callee =#
    local calls::Dict{Tuple{Symbol, Symbol}, Int} = Dict{Tuple{Symbol, Symbol}, Int}()
    local walk!(x::Any, fn::Symbol)::Nothing = begin
      x isa Expr || return nothing
      if x.head === :function && x.args[1] isa Expr && x.args[1].args[1] isa Symbol
        fn = x.args[1].args[1]
      elseif x.head === :call && x.args[1] in (:SharedCalls_props, :SharedCalls_sq)
        calls[(fn, x.args[1])] = get(calls, (fn, x.args[1]), 0) + 1
      end
      foreach(a::Any -> walk!(a, fn), x.args)
      return nothing
    end
    walk!(OMBackend.getCompiledModelArrayPreserveDE(name), :module)
    #= RHS!: sq(x) - sq(x) one call; equations!: props(x) once for r.a, r.b, r.c, sq(x) once for der(x) and y, and in
       w's branches sq(2 x) and sq(x) =#
    @test calls[(:RHS!, :SharedCalls_sq)] == 1
    @test calls[(:equations!, :SharedCalls_props)] == 1
    @test calls[(:equations!, :SharedCalls_sq)] == 3
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1e-10, abstol = 1e-12)
    local x1::Float64 = exp(-1.0)
    @test isapprox(OMBackend.variableValues(sol, "x")[end], x1; rtol = 1e-9)
    @test isapprox(OMBackend.variableValues(sol, "y")[end], 2 * x1 + 2 * x1^2; rtol = 1e-9)
    @test isapprox(OMBackend.variableValues(sol, "w")[end], 4 * x1^2; rtol = 1e-9)
  finally
    OMBackend.forgetModel(name)
  end
end

@testset "Shared calls of parameter bindings (model function)" begin
  #= an array parameter bound by a call of a parameter: each element's binding indexed the call, written and evaluated
     once per element (Buildings' window glass data: a 22 MB model function, 198 s to lower); now one call =#
  #= an assignment of an argument ends the share (the assignments are not in the order of their dependencies); a call
     in a branch stays there =#
  local stmts::Vector{Expr} = Expr[:(p1 = f(p2)[1]), :(p2 = 3.0), :(p3 = f(p2)[2]), :(p4 = f(p2)[1]),
                                   :(q = if p1 > 0; f(p2)[1] else 0.0 end)]
  local shared::Vector{Expr} = OMBackend.CodeGeneration._shareIndexedCalls(stmts, "s#")
  local runStatements = (ss::Vector{Expr}) ->
    Base.invokelatest(Core.eval(Main, :((f, p2) -> begin $(ss...); (p1, p3, p4, q) end)), x -> [x, 2x], 1.0)
  @test runStatements(shared) == runStatements(stmts) == (1.0, 6.0, 3.0, 3.0)
  @test count(s -> s.head === :(=) && startswith(string(s.args[1]), "s#"), shared) == 2
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package SharedParameterCalls
      function g
        input Real k;
        input Integer n;
        input Real b[:, 2];
        output Real y[n, 2, 2];
      algorithm
        for i in 1:n loop
          for j in 1:2 loop
            y[i, j, 1] := k * i + b[j, 1];
            y[i, j, 2] := k + j * b[j, 2];
          end for;
        end for;
      end g;
      model M
        parameter Real k = 2;
        parameter Real b[2, 2] = [k, 1; 2, k];
        parameter Real a[3, 2, 2] = g(k, 3, b);
        Real w(start = 0, fixed = true);
      equation
        der(w) = sum(a);
      end M;
    end SharedParameterCalls;"""
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("SharedParameterCalls.M", OMFrontend.translateToSCode(program))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local name::String = OMBackend.canonicalName("SharedParameterCalls.M")
  try
    #= the calls of g in the assignments of the model function (not in the parameters' start values, `pars`) =#
    local calls::Base.RefValue{Int} = Base.RefValue{Int}(0)
    local walk!(x::Any)::Nothing = begin
      x isa Expr || return nothing
      (x.head === :(=) && x.args[1] === :pars) && return nothing
      x.head === :call && endswith(string(x.args[1]), "SharedParameterCalls_g") && (calls[] += 1)
      foreach(walk!, x.args)
      return nothing
    end
    walk!(OMBackend.getCompiledModel(name))
    @test calls[] == 1
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
    @test isapprox(OMBackend.variableValues(sol, "w")[end], 63.0; rtol = 1e-9)
  finally
    OMBackend.forgetModel(name)
  end
end

@testset "Literal arrays of model function calls as module constants (array code)" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  #= MSL EngineV6's `resolveDyade1([0.0 1.0 0.0; ...], ...)` in every right-hand side: one constant per distinct array;
     the model's functions, their specializations (`f__c1`) and calls of other functions are not rewritten =#
  local code::Expr = Expr(:block,
    :(function f(a, b) a[1] + b end),
    :(function f__c1(b) f([0.0, 1.0], b) end),
    :(function rhs!(du, u)
        du[1] = f([0.0, 1.0], u[1]) + f([0.0, 1.0], 2.0)
        du[2] = f([1.0 2.0; 3.0 4.0], u[2]) + sum([0.0, 1.0])
        return du
      end))
  local out::Expr = APDE._literalArrayConstants(copy(code), Set{Symbol}([:f]))
  local constants::Vector{Any} = filter(x -> x isa Expr && x.head === :const, out.args)
  @test [c.args[1].args[1] for c in constants] == [:_LIT1, :_LIT2]
  @test out.args[length(constants) + 1] == code.args[1] && out.args[length(constants) + 2] == code.args[2]
  local rhs::String = string(out.args[end])
  @test occursin("f(_LIT1, u[1]) + f(_LIT1, 2.0)", rhs) && occursin("f(_LIT2, u[2]) + sum([0.0, 1.0])", rhs)
  local m::Module = Module()
  Core.eval(m, code)
  local plain::Vector{Float64} = Base.invokelatest(m.rhs!, zeros(2), [1.0, 2.0])
  local m2::Module = Module()
  Core.eval(m2, out)
  @test Base.invokelatest(m2.rhs!, zeros(2), [1.0, 2.0]) == plain
  #= no literal array in a model function call: the code as it was =#
  local none::Expr = Expr(:block, :(function g!(du, u) du[1] = f(u[1], 2.0) end))
  @test APDE._literalArrayConstants(copy(none), Set{Symbol}([:f])) == none
end

@testset "Constant locals not copied, scalar products written out (array code)" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  #= MSL Media's `saturationPressureLiquid`: `local a = Base.copy([-7.85951783, ...])` only read: the array itself; a
     local written into, returned or passed to another function: copied as before =#
  local table::Vector{Float64} = [1.0, 2.0]
  local fn::Expr = :(const g = ((x,) -> begin
      local a = Base.copy($(table))
      local b = Base.copy([3.0, 4.0])
      local c = Base.copy([5.0, 6.0])
      local d = Base.copy([7.0, 8.0])
      b[1] = x
      local e = push!(d, 1.0)
      return (a[1] * x + f(a, x) + b[1] + length(a) + f(c, 1.0) + e[1], c)
    end))
  local code::Expr = Expr(:block, :(f(v, y) = v[2] * y), fn)
  local out::Expr = APDE._literalArrayConstants(copy(code), Set{Symbol}([:f, :g]))
  local body::String = string(out)
  @test occursin("local a = $(table)", body) && !occursin("Base.copy($(table))", body)
  @test occursin("Base.copy([3.0, 4.0])", body) && occursin("Base.copy([5.0, 6.0])", body) &&
        occursin("Base.copy([7.0, 8.0])", body)
  local m::Module = Module()
  Core.eval(m, code)
  local m2::Module = Module()
  Core.eval(m2, out)
  @test Base.invokelatest(m2.g, 2.0) == Base.invokelatest(m.g, 2.0)
  @test table == [1.0, 2.0]
  #= read at literal indices only (`saturationPressureLiquid`'s `r1 ^ n[2]`): the values, the local unused; at another
     index or bound again: the array =#
  local powers::Vector{Float64} = [1.0, 1.5]
  local fn2::Expr = :(const h = ((r, k) -> begin
      local n = Base.copy($(powers))
      local q = Base.copy([2.0, 3.0])
      local w = Base.copy([4.0, 5.0])
      w = [6.0]
      return r ^ n[1] + r ^ n[2] + q[k] + q[2] + w[1]
    end))
  local out2::Expr = APDE._literalArrayConstants(Expr(:block, copy(fn2)), Set{Symbol}([:h]))
  local body2::String = string(out2)
  @test occursin("r ^ 1.0 + r ^ 1.5", body2) && occursin("local n = nothing", body2)
  @test occursin("q[k] + 3.0", body2) && occursin("w[1]", body2)
  local m3::Module = Module()
  Core.eval(m3, fn2)
  local m4::Module = Module()
  Core.eval(m4, out2)
  @test Base.invokelatest(m4.h, 0.7, 1) === Base.invokelatest(m3.h, 0.7, 1)
  #= `vectorDot([a, b], [c, d])` as `a * c + b * d`: the same value to the bit; 16 elements and more as they were =#
  local dot2::Expr = :(OMBackend.CodeGeneration.vectorDot([x, y], [0.1, 0.7]))
  @test APDE._expandedVectorDots(Expr(:block, dot2)).args[1] == :(x * 0.1 + y * 0.7)
  local xs::Vector{Float64} = [0.1 * k + 1 / 3 for k in 1:15]
  local long::Expr = Expr(:call, :(OMBackend.CodeGeneration.vectorDot), Expr(:vect, xs...), Expr(:vect, reverse(xs)...))
  local expanded::Any = APDE._expandedVectorDots(Expr(:block, long)).args[1]
  @test expanded.args[1] === :+ && eval(expanded) === OMBackend.CodeGeneration.vectorDot(xs, reverse(xs))
  local sixteen::Expr = Expr(:call, :(OMBackend.CodeGeneration.vectorDot), Expr(:vect, ones(16)...), Expr(:vect, ones(16)...))
  @test APDE._expandedVectorDots(Expr(:block, sixteen)).args[1] == sixteen
end

@testset "Divisions by a power of two and integer powers written cheaper (array code)" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  #= `a / 2.0` as `a * 0.5`, `b ^ 3.0` as `float(b) ^ 3`, also in a model function; `/ 3.0`, `^ 0.5`, `^ 9.0` as
     they were =#
  local code::Expr = Expr(:block, :(const f = ((x, n) -> begin
      return x / 2.0 + x / -4.0 + n / 8 + x / 1.0 + x / 3.0 + x ^ 3.0 + x ^ -2.0 + abs(x) ^ 0.5 + x ^ 9.0 + n ^ 2.0
    end)))
  local out::Expr = APDE._cheaperLiteralArithmetic!(copy(code))
  local body::String = string(out)
  @test occursin("x * 0.5 + x * -0.25 + n * 0.125 + x * 1.0 + x / 3.0", body)
  @test occursin("float(x) ^ 3 + float(x) ^ -2 + abs(x) ^ 0.5 + x ^ 9.0 + float(n) ^ 2", body)
  @test !APDE._powerOfTwo(3.0) && !APDE._powerOfTwo(0) && !APDE._powerOfTwo(2.0^-1030) && APDE._powerOfTwo(-2)
  local m::Module = Module()
  Core.eval(m, code)
  local m2::Module = Module()
  Core.eval(m2, out)
  for x in (0.7, -1.3e-5, 3.0e200, -0.0, 5.0e-324)
    @test Base.invokelatest(m2.f, x, 3) === Base.invokelatest(m.f, x, 3)
  end
end
