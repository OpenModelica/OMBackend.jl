#= A sum of more than MAX_ELEMENT_TERMS (1000) elements on the array route: a reduction's terms grow with the model,
   up to MAX_REDUCTION_TERMS (ScalableTestSuite's heat exchangers, `QtotA = sum(QA)` of 1279 elements, went the scalar
   route). The value's repeated subexpressions are found in one pass (`_SubexpressionTable`): over the fold of 1100
   nested `+` they were quadratic. The terms are folded as a balanced tree (`Passes.balancedFold`). =#
using Test
import OMBackend
import OMFrontend

"The nesting depth of `+` calls in `e`."
_plusDepth(e::Any)::Int = e isa Expr ? 1 + maximum(_plusDepth, e.args[2:end]) : 0

@testset "A reduction's terms folded as a balanced tree (balancedFold)" begin
  local plus = (a::Any, b::Any) -> :($a + $b)
  local terms(n::Int)::Vector{Any} = Any[Symbol(:t, k) for k in 1:n]
  local chain::Int = OMBackend.Passes.FOLD_CHAIN
  @test OMBackend.Passes.balancedFold(plus, terms(1)) == :t1
  #= up to FOLD_CHAIN terms: as foldl =#
  @test OMBackend.Passes.balancedFold(plus, terms(chain)) == foldl(plus, terms(chain))
  #= beyond: chains of FOLD_CHAIN, as a tree =#
  local (c1::Any, c2::Any) = (foldl(plus, terms(2chain)[1:chain]), foldl(plus, terms(2chain)[chain+1:2chain]))
  @test OMBackend.Passes.balancedFold(plus, terms(2chain + 1)) == :(($c1 + $c2) + $(Symbol(:t, 2chain + 1)))
  #= a chain and log2 of the chains deep, not n: the chain of 4096 additions was the reduction's limit (the passes'
     recursion) and its time =#
  local n::Int = OMBackend.Passes.MAX_REDUCTION_TERMS
  @test _plusDepth(OMBackend.Passes.balancedFold(plus, terms(n))) == chain - 1 + ceil(Int, log2(n / chain))
  #= the terms in their order =#
  local letters::Vector{String} = String[string(Char(96 + k % 26 + 1)) for k in 1:100]
  @test OMBackend.Passes.balancedFold((a::String, b::String) -> a * b, letters) == join(letters)
end

@testset "A sum of more than MAX_ELEMENT_TERMS elements" begin
  @test OMBackend.Passes.MAX_ELEMENT_TERMS < 1100 <= OMBackend.Passes.MAX_REDUCTION_TERMS
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package WideSum
      model Sums
        parameter Integer N = 1100;
        Real x[N](start = {k / N for k in 1:N}, each fixed = true);
        Real y;
        Real z;
      equation
        der(x) = -x;
        y = sum(x);
        z = sum(x[k] * k for k in 1:N);
      end Sums;
    end WideSum;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("WideSum.Sums", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  #= the array route =#
  local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Sums"))
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  #= x[k] = k / N e^-t: y = (N + 1) / 2 e^-t, z = (N + 1)(2N + 1) / 6 e^-t =#
  local N::Int = 1100
  @test OMBackend.variableValues(sol, "y")[end] ≈ (N + 1) / 2 * exp(-1.0) rtol = 1e-5
  @test OMBackend.variableValues(sol, "z")[end] ≈ (N + 1) * (2N + 1) / 6 * exp(-1.0) rtol = 1e-5
end

#= A reduction of more than FOLD_CHAIN terms of a variable's elements (`sum(x)`, `sum(P[j, :])`, `sum(x[k] * k for k in
   1:N)`) kept as one loop (`Passes.keptReduction`, Domains `_keptReductionIRx`): its terms not written out, so more
   than MAX_REDUCTION_TERMS of them stay on the array route; one whose element is solved for (`sum(i) = 0`) written out
   for the solve (`_writtenOutReading`). =#
@testset "A reduction of more than FOLD_CHAIN terms kept as a loop" begin
  local N::Int = 5000
  local M::Int = 40
  @test N > OMBackend.Passes.MAX_REDUCTION_TERMS && M > OMBackend.Passes.FOLD_CHAIN
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package KeptSum
      model Sums
        parameter Integer N = 5000;
        parameter Integer M = 40;
        Real x[N](start = {k / N for k in 1:N}, each fixed = true);
        Real z(start = 0, fixed = true);
        Real y;
        Real w;
        Real P[3, N];
        Real s[3];
        Real q[N];
        Real i[M];
        Real v;
        Real pr;
        Real mn;
        Real mx;
      equation
        der(x) = -x;
        der(z) = -sum(x);
        y = sum(x);
        w = sum(x[k] * k for k in 1:N);
        for j in 1:3 loop
          for k in 1:N loop
            P[j, k] = j * x[k];
          end for;
          s[j] = sum(P[j, :]);
        end for;
        for k in 1:N loop
          q[k] = 1 + 1e-4 * x[k];
        end for;
        for k in 1:M loop
          i[k] = v - k + x[k];
        end for;
        sum(i) = 0;
        pr = product(q);
        mn = min(x);
        mx = max(x);
      end Sums;
    end KeptSum;
  """
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("KeptSum.Sums", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
  @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
  #= the array route, the reductions as loops =#
  local name = only(k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Sums"))
  @test occursin("for t1000000", string(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE[name][1]))
  local sol = OMBackend.simulate(name; tspan = (0.0, 1.0))
  @test string(sol.retcode) == "Success"
  local value = (v::String) -> OMBackend.variableValues(sol, v)[end]
  #= x[k] = k / N e^-t =#
  local e::Float64 = exp(-1.0)
  @test value("y") ≈ (N + 1) / 2 * e rtol = 1e-6
  @test value("z") ≈ -(N + 1) / 2 * (1 - e) rtol = 1e-6
  @test value("w") ≈ (N + 1) * (2N + 1) / 6 * e rtol = 1e-6
  @test value("s[3]") ≈ 3 * (N + 1) / 2 * e rtol = 1e-6
  @test value("v") ≈ (M * (M + 1) / 2 - M * (M + 1) / (2N) * e) / M rtol = 1e-6
  @test value("pr") ≈ prod(1 + 1e-4 * k / N * e for k in 1:N) rtol = 1e-6
  @test value("mn") ≈ e / N rtol = 1e-6
  @test value("mx") ≈ e rtol = 1e-6
end
