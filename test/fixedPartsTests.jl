#= Author: John Tinnerholm

   The parts of a large algebraic loop's residuals that do not depend on its unknowns, evaluated once per solve
   (`_hoistFixed`, arrayFixedParts.jl): the residuals are the same to the bit. =#
using Test
import OMBackend
import OMFrontend

#= The two functions of one residual function's statements: as they are, and in the two parts, over the same buffers. =#
module FixedParts
  import OMBackend
  const APD = OMBackend.CodeGeneration.ArrayPreserveDE
  struct Run
    d::Vector{Float64}
    dpre::Vector{Float64}
    values::Vector{Float64}
  end
  const PLACED = APD.StateRead[(:a, 1), (:a, 2)]
  placing() = :(for _j in 1:2
                  local _id::Int = $(Int[1, 2])[_j]
                  a[_id] = y[_j]
                end)

  "The statements `stmts` after the unknowns' placing: (the fixed ones, the rest, the number of fixed values)."
  parts(stmts) = APD._hoistFixed(Any[placing(); stmts...], PLACED, Dict(:P_k => :real, :P_n => :other), Set{Symbol}([:f, :g, :v]),
                                 Dict(:f => [true], :g => [true, false], :v => [false]), Dict(:a => 40, :u => 5, :du => 5))

  define(name, stmts) = @eval function $name(res, y, a, u, p, t, _fixed)
    local P_k = p.values[1]
    local P_n = round(Int, p.values[2])
    @inbounds begin $(stmts...) end
    return nothing
  end
  f(x) = x^2
  g(x) = (x + 1, 3)
  v(x) = [x, 2x]

  "Whether the statements in two parts give the same bits as whole, at three iterates of one solve; the parts."
  function same(stmts; d = [0.0, 1.0], u = [0.3, 1.7, -2.0, 0.1, 5.0])
    local (fixed, rest, n) = parts(stmts)
    define(:whole, Any[placing(); stmts...]); define(:once, fixed); define(:each, rest)
    local p = Run(d, [1.0, 2.0], [0.7, 3.0])
    local start = Float64[sin(3.0 * k) for k in 1:40]
    local (a1, a2, w) = (copy(start), copy(start), fill(NaN, n))
    local (r1, r2) = (zeros(4), zeros(4))
    local ok = true
    Base.invokelatest() do
      once(r2, [NaN, NaN], a2, u, p, 0.25, w)
      for y in ([1.0, 2.0], [-0.3, 1e-9], [1e5, -7.0])
        whole(r1, y, a1, u, p, 0.25, w); each(r2, y, a2, u, p, 0.25, w)
        ok &= isequal(a1, a2) && isequal(r1, r2)
      end
    end
    return (ok, string(Expr(:block, fixed...)), string(Expr(:block, rest...)))
  end
end

@testset "Fixed parts: the same bits, a statement's kinds" begin
  local filler = [:(a[3] = sin(u[1]) * cos(u[2]) + a[1])]   #= enough work for a loop to have fixed parts =#
  #= a product of values beside the unknown; a parameter; the time =#
  local (ok, once, each) = FixedParts.same([filler; :(res[1] = (P_k * u[1] + a[10] / 3.0) * a[2] + exp(t) * a[3])])
  @test ok && occursin("exp", once) && !occursin("exp", each) && !occursin("P_k", each)
  #= an unknown of the loop that is fixed itself, and one that reads it =#
  (ok, once, each) = FixedParts.same([filler; :(a[4] = cos(u[1]) * u[2]); :(a[5] = a[4] * u[1] * u[2] + a[1]); :(res[1] = a[5] + a[4])])
  @test ok && occursin("a[4] =", once) && !occursin("a[4] =", each)
  #= an element written twice is not =#
  (ok, once, each) = FixedParts.same([filler; :(a[4] = cos(u[1]) * u[2]); :(res[1] = a[4] * 2.0 + a[1]); :(a[4] = a[1] * 2.0); :(res[2] = a[4])])
  @test ok && !occursin("a[4] =", once)
  #= nothing fixed is worth a call =#
  @test isempty(FixedParts.parts([:(res[1] = u[1] * u[2] * u[3] + a[1])])[1])
  #= one read before its write either: that is the value of before the solve =#
  (ok, once, each) = FixedParts.same([filler; :(res[1] = a[4] * a[1]); :(a[4] = exp(u[1]) * u[2])])
  @test ok && !occursin("a[4] =", once) && occursin("a[4] =", each)
  #= arithmetic on a function's array is no Float64 =#
  @test first(FixedParts.same([filler; :(res[1] = sum(v(u[1]) * 2.0) * a[1])]))
  #= a write the code does not tell the place of =#
  @test !occursin("exp", string(FixedParts.parts([filler; :(a[round(Int, u[1])] = 2.0); :(res[1] = exp(a[7]) * a[1])])[1]))
end

@testset "Fixed parts: loops and index slots" begin
  local filler = [:(a[3] = sin(u[1]) * cos(u[2]) + a[1])]
  local table = [3 1 2; 1 3 2]
  local (ok, once, each) = FixedParts.same([filler;
    :(for _run in 0:1
        for _c in 1:3
          local s1 = $table[1, _c]
          local s2 = $table[2, _c]
          a[10 + 3 * _run + s1] = a[20 + s2] * u[1 + _run] * 2.0 + a[1] * a[30 + s1]
        end
      end);
    :(for _run in 0:2
        a[16 + _run] = sqrt(u[1] + _run) * a[2] + a[10 + _run]
      end);
    :(res[1] = a[12] + a[15] + a[18])])
  @test ok && occursin("sqrt", once) && !occursin("sqrt", each) && !occursin("s2", each)
  #= the same code in two scopes with slots of their own: two parts =#
  local scoped(k) = Expr(:let, Expr(:block), Expr(:block, :(local s1 = $k), :(res[$(k - 10)] = a[s1] * u[1] * u[2] + a[1])))
  @test first(FixedParts.same([filler; scoped(11); scoped(12)]))
  #= an element past the buffer's end behind a condition is not read =#
  local behind = FixedParts.parts([filler; :(for _k in 0:2
    res[1 + _k] = a[1] > 0.0 ? 0.0 : a[39 + _k] * u[1] * u[2]
  end)])
  @test !occursin("39", string(behind[1]))
end

@testset "Fixed parts: conditions" begin
  local filler = [:(a[3] = sin(u[1]) * cos(u[2]) + a[1])]
  #= what would throw where the code does not come (u[3] = -2): under its condition where that is fixed, else left =#
  local (ok, once, each) = FixedParts.same([filler; :(res[1] = p.d[1] != 0.0 ? sqrt(u[3]) * a[1] : a[1] * 2.0);
                                            :(res[2] = p.d[2] != 0.0 ? a[1] : a[1] - sqrt(u[3]) * u[1])])
  @test ok && occursin("sqrt", once) && !occursin("sqrt", each)
  (ok, once, each) = FixedParts.same([filler; :(res[1] = a[1] < 1e300 ? u[1] * u[2] * a[1] : sqrt(u[3]) * a[1])])
  @test ok && !occursin("sqrt", once) && occursin("sqrt", each)
  #= a model's function: one Real, a field of a record; its Integer field stays a call's =#
  (ok, once, each) = FixedParts.same([filler; :(res[1] = f(u[1]) * a[1]); :(res[2] = a[1] + g(u[2])[1]); :(res[3] = a[1]^g(u[2])[2])])
  @test ok && !occursin("f(", each) && !occursin("(g(u[2]))[1]", each) && occursin("(g(u[2]))[2]", each)
  #= behind many conditions such a part is left: each would be written again with every part =#
  local chain = foldr((k, rest) -> Expr(:if, :(p.d[1] == $(Float64(k))), :(sqrt(u[1] + $k) * a[1]), rest), 1:60; init = :(a[1]))
  (ok, once, each) = FixedParts.same([filler; :(res[1] = $chain)])
  @test ok && length(once) < 3000
  #= an Integer parameter as an exponent is no Float64 =#
  (ok, once, each) = FixedParts.same([filler; :(res[1] = a[1]^(P_n + 1 - 2) * u[1])])
  @test ok && occursin("P_n", each)
end

const _FIXED_PARTS_MODELS = OMFrontend.OpenModelicaParser.Modelica"""
  package FixedPartsModels
    model Pair "two accelerations, their matrix and forces from the states"
      Real s(start = 0.2, fixed = true);
      Real v(start = 0, fixed = true);
      Real a1;
      Real a2;
    equation
      der(s) = v;
      der(v) = a1;
      a1 * (2 + cos(s) ^ 2) + a2 * sin(s) * cos(s) = sqrt(1 + s ^ 2) * sin(time) - v * abs(v);
      a1 * sin(s) * cos(s) - a2 * (3 + sin(s) ^ 2) = cos(s) * v ^ 2 + exp(-s ^ 2) - s;
    end Pair;
    model Root "a force whose root ends at s = 0.5"
      Real s(start = 0.2, fixed = true);
      Real v(start = 1, fixed = true);
      Real a1;
      Real a2;
    equation
      der(s) = v;
      der(v) = a1;
      a1 * (2 + cos(s) ^ 2) + a2 * sin(s) * cos(s) = sqrt(0.5 - s) * cos(time) - 0.01 * v * abs(v);
      a1 * sin(s) * cos(s) - a2 * (3 + sin(s) ^ 2) = cos(s) * v ^ 2 + exp(-s ^ 2) - s;
    end Root;

    model Switching "a relation of the loop's unknown"
      Real s(start = 0.2, fixed = true);
      Real v(start = 0, fixed = true);
      Real a1;
      Real a2;
      Integer n(start = 0, fixed = true);
    equation
      der(s) = v;
      der(v) = a1;
      a1 * (2 + cos(s) ^ 2) + a2 * sin(s) * cos(s) = cos(3 * time) * sqrt(1 + s ^ 2) - (if a1 > 0.1 then 0.2 * (a1 - 0.1) else 0);
      a1 * sin(s) * cos(s) - a2 * (3 + sin(s) ^ 2) = cos(s) * v ^ 2 + exp(-s ^ 2) - s;
      when a1 > 0.1 then
        n = pre(n) + 1;
      end when;
    end Switching;
  end FixedPartsModels;
"""

"The model `name` with its loop as a block of its own (`blockSize` 1) or in a family of loops, its functions in parts of `chunk` nodes."
function _fixedPartsModel(name::String, blockSize::Int, chunk::Int = OMBackend.CodeGeneration.ArrayPreserveDE.CHUNK_NODES[])::String
  local (size_, nodes) = (OMBackend.SimCode.Domains.NEWTON_BLOCK_SIZE, OMBackend.CodeGeneration.ArrayPreserveDE.CHUNK_NODES)
  local before = (size_[], nodes[])
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("FixedPartsModels." * name, OMFrontend.translateToSCode(_FIXED_PARTS_MODELS);
                                                      scalarize = false)
  (size_[], nodes[]) = (blockSize, chunk)
  try
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = false)
  finally
    (size_[], nodes[]) = before
  end
  local canonical::String = OMBackend.canonicalName("FixedPartsModels." * name)
  @test canonical in OMBackend.ARRAY_PRESERVE_DE_MODELS
  return canonical
end

@testset "Fixed parts of a block in a run" begin
  local size_::Int = OMBackend.SimCode.Domains.NEWTON_BLOCK_SIZE[]
  local last_ = Vector{Float64}[]
  #= the functions in parts (`_splitStatements`) too =#
  for (blockSize, chunk) in ((1, 10_000), (1, 20), (size_, 10_000))
    local sol = OMBackend.simulate(_fixedPartsModel("Pair", blockSize, chunk); tspan = (0.0, 3.0), reltol = 1e-9)
    @test string(sol.retcode) == "Success"
    push!(last_, copy(sol.u[end]))
    if blockSize == 1
      local b = only(sol.prob.p.blocks)
      @test !isempty(b.fixed) && all(isfinite, b.fixed)
      #= outside a solve they are evaluated each time =#
      @test !b.hasFixed && !b.solving
      #= the acceleration at a point satisfies its equations =#
      local (s, v, a1, a2) = (OMBackend.variableValues(sol, n) for n in ("s", "v", "a1", "a2"))
      @test maximum(abs.(a1 .* (2 .+ cos.(s) .^ 2) .+ a2 .* sin.(s) .* cos.(s) .- sqrt.(1 .+ s .^ 2) .* sin.(sol.t) .+ v .* abs.(v))) < 1e-9
    else
      @test isempty(sol.prob.p.blocks)
    end
  end
  @test last_[1] == last_[2]
  @test last_[1] ≈ last_[3] rtol = 1e-7
end

@testset "A fixed part that throws, a loop's relation" begin
  local size_::Int = OMBackend.SimCode.Domains.NEWTON_BLOCK_SIZE[]
  #= the root of a negative number: the loop has no solution past s = 0.5, the run does not go on from old values =#
  local root = try
    OMBackend.simulate(_fixedPartsModel("Root", 1); tspan = (0.0, 3.0), reltol = 1e-8)
  catch err
    err
  end
  @test root isa Exception || (string(root.retcode) != "Success" && root.u[end][1] <= 0.5 + 1e-6)
  local ends = map((1, size_)) do blockSize
    local sol = OMBackend.simulate(_fixedPartsModel("Switching", blockSize); tspan = (0.0, 5.0), reltol = 1e-9)
    @test string(sol.retcode) == "Success"
    (copy(sol.u[end]), OMBackend.variableValues(sol, "n")[end])
  end
  @test ends[1][2] == ends[2][2] > 1
  @test ends[1][1] ≈ ends[2][1] rtol = 1e-6
end
