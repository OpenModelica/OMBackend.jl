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
