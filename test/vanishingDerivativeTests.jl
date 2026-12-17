#= MSL Electrical HeatingNPN_NORGate and HeatingPNP_NORGate (their capacitances 0: `CapVal = 0`, Evaluate = true):
   1. `cbc = 0.0 / (NR * vt_t) * exlin2(...) + Capcjc` with `Capcjc = 0.0` is 0, but `cbc * der(vbc)` made vbc a
      state; two transistors in parallel then have a constraint among these states the structure called singular
      (`Passes.dropVanishingDerivatives!`).
   2. A block solve's Newton with differences over the unknowns' size converged to no root: those secants across an
      exponential are far steeper than its slope, the steps shrink while the residuals stay (`_localRoot!`). =#
using Test
import OMBackend
import OMFrontend

@testset "A product c * der(x) whose coefficient is 0" begin
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    package Vanishing
      model Cap "a leaky capacitor whose capacitance is 0 by its equations"
        Real v;
        Real i;
        Real c;
        Real c0;
      equation
        c0 = 0.0;
        c = 0.0 / (1.0 + v^2) * exp(v) + c0;
        i = c * der(v) + v / 10.0;
      end Cap;
      model Parallel "two of them in parallel, fed through a resistance of 1 from sin(time)"
        Cap a;
        Cap b;
        Real y(start = 0, fixed = true);
      equation
        a.v = b.v;
        a.i + b.i = sin(time) - a.v;
        der(y) = a.v;
      end Parallel;
    end Vanishing;
  """
  local scode = OMFrontend.translateToSCode(program)
  #= v = sin(t) / 1.2, y its integral; before: a.v and b.v states, "structurally singular: no unknown left for
     a|b.v[1] = a|b.v[2]", then the MTK route's DtNaN =#
  for scalar in (false, true)
    empty!(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE)
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("Vanishing.Parallel", scode; scalarize = scalar)
    @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
    local names = [k for k in keys(OMBackend.COMPILED_MODELS_ARRAY_PRESERVE_DE) if endswith(k, "Parallel")]
    @test length(names) == 1
    local sol = OMBackend.simulate(only(names); tspan = (0.0, 1.0))
    @test string(sol.retcode) == "Success"
    @test OMBackend.variableValues(sol, "a.v")[end] ≈ sin(1.0) / 1.2 rtol = 1e-8
    @test OMBackend.variableValues(sol, "y")[end] ≈ (1.0 - cos(1.0)) / 1.2 rtol = 1e-6
  end
end

@testset "A coarse block solve that is no root" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  local SA::Module = OMBackend.CodeGeneration.Symbolics.SparseArrays
  local S::SA.SparseMatrixCSC{Float64, Int} = SA.sparse(ones(1, 1))
  local s::AG.BlockSolver = AG.BlockSolver(S, AG.columnColors(S), [0.5])
  local residual!(r, y, du, a, u, p, t, z, mode, fire) = (a .= y; r[1] = exp(20.0 * y[1]) - 1.0; nothing)
  local (du::Vector{Float64}, a::Vector{Float64}) = (zeros(1), zeros(1))
  local args = (du, a, Float64[], nothing, 0.0, AG.NO_CROSSINGS, false, false)
  #= from 0.5: the secant over 0.5 is 1e13, the slope 4e5; the steps stop at 0.5, the residual 2.2e4 =#
  s.x .= 0.5
  @test AG._blockAttempt!(s, residual!, args, :coarse)
  @test abs(s.x[1] - 0.5) < 1.0e-6
  @test !AG._localRoot!(s, residual!, args)
  #= the last evaluation at the iterate =#
  @test a == s.x
  #= at the root =#
  s.x .= 1.0e-14
  residual!(s.r, s.x, args...)
  @test AG._localRoot!(s, residual!, args)
end
