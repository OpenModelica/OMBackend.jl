#= The wrapper of a generated Modelica function (createModelicaFunctionWrapper) has
   the function's arity. Its body as a RuntimeGeneratedFunction bound the arguments
   unchecked: a call with fewer read past the argument tuple and crashed the process
   (MSL Water IF97, a record argument passed whole, 2026-09-30). =#
using Test
import OMBackend

@testset "Modelica function wrappers have the function's arity" begin
  local CG = OMBackend.CodeGeneration
  local SU = CG.SymbolicUtils
  local w = CG.ModelicaFunctionWrapper{2}(:omjlWrapperArityTest, args -> args[1] + 2 * args[2])
  @test w(1.0, 2.0) == 5.0
  @test_throws MethodError w(1.0)
  @test_throws MethodError w(1.0, 2.0, 3.0)
  @test nameof(w) === :omjlWrapperArityTest
  #= As an RGF: the operation of an opaque symbolic call keeps a Real scalar
     type when MTK rebuilds the term (`-(::SymReal, ::SymReal)` failed with Any). =#
  @test SU._promote_symtype(w, Any[1.0, 2.0]) === Real
  @test SU.promote_shape(w, SU.ShapeVecT(), SU.ShapeVecT()) == SU.ShapeVecT()
end

#= The generated functions' wrappers are one type (their body a ModelicaFunctionCall): as a
   RuntimeGeneratedFunction each, every wrapper was compiled for each argument types it met (MSL
   BatchPlant: 349 instances, 1.6 s). A call runs the function's implementation. =#
@testset "Generated function wrappers share one type" begin
  local CG = OMBackend.CodeGeneration
  CG.createModelicaFunctionWrapper(:omjlWrapperTypeA, 2)
  CG.createModelicaFunctionWrapper(:omjlWrapperTypeB, 2)
  local a = CG.MODELICA_FUNCTION_WRAPPERS[:omjlWrapperTypeA]
  @test typeof(a) === typeof(CG.MODELICA_FUNCTION_WRAPPERS[:omjlWrapperTypeB])
  CG.MODELICA_FUNCTION_IMPLS[:omjlWrapperTypeA] = (x, y) -> x + 2 * y
  @test a(1.0, 2.0) == 5.0
  @test_throws MethodError a(1.0)
  for n in (:omjlWrapperTypeA, :omjlWrapperTypeB)
    delete!(CG.MODELICA_FUNCTION_WRAPPERS, n)
    delete!(CG.MODELICA_FUNCTION_IMPLS, n)
  end
end

#= The element extractors of a record- or tuple-valued call (one term per field) call the
   function through `_memoizedCall`: equal plain arguments give the kept result (MSL Spice3
   Nor: each MOSFET's model ran once per field of its result); a new implementation (a new
   build) is called again; an array argument, whose contents could change, always calls. =#
@testset "Element extractors: equal arguments call a function once" begin
  local CG = OMBackend.CodeGeneration
  local calls = Ref(0)
  local impl = (a, b) -> (calls[] += 1; (a + b, a * b))
  @test CG._memoizedCall(:omjlMemoTest, impl, 1.0, 2.0) == (3.0, 2.0)
  @test CG._memoizedCall(:omjlMemoTest, impl, 1.0, 2.0) == (3.0, 2.0)
  @test calls[] == 1
  @test CG._memoizedCall(:omjlMemoTest, impl, 1.0, 3.0) == (4.0, 3.0) && calls[] == 2
  local other = (a, b) -> (calls[] += 1; (a - b, a / b))
  @test CG._memoizedCall(:omjlMemoTest, other, 1.0, 2.0) == (-1.0, 0.5) && calls[] == 3
  local v = [1.0, 2.0]
  local sumOf = x -> (calls[] += 1; sum(x))
  @test CG._memoizedCall(:omjlMemoArray, sumOf, v) == 3.0
  v[2] = 5.0
  @test CG._memoizedCall(:omjlMemoArray, sumOf, v) == 6.0 && calls[] == 5
  #= a flat extractor's key: its scalars, the array built from them =#
  @test CG._memoizedCallBy(:omjlMemoFlat, sumOf, (1.0, 2.0), [1.0, 2.0]) == 3.0
  @test CG._memoizedCallBy(:omjlMemoFlat, sumOf, (1.0, 2.0), [1.0, 2.0]) == 3.0 && calls[] == 6
end

#= An Integer input arrives as a Float64 (a discrete in the state vector); at an event the integrator
   located inside a step the state is interpolated there, a constant to 5.000000000000001 (MSL TimeTable's
   `last` at HBridge_DC_Drive's duty-cycle event, 4.1.0: "invalid index"). Within rounding it is the
   integer; another value stays as it is. =#
@testset "Integer inputs within rounding of an integer" begin
  local Alg = OMBackend.CodeGeneration.AlgorithmicCodeGeneration
  @test Alg._integerInput(5.0) === 5
  @test Alg._integerInput(5.000000000000001) === 5
  @test Alg._integerInput(2.9999999999999996) === 3
  @test Alg._integerInput(2.5) === 2.5
  @test Alg._integerInput(NaN) === NaN
  @test Alg._integerInput([1.0, 2.0000000000000004]) == [1, 2] && eltype(Alg._integerInput([1.0, 2.0000000000000004])) == Int
  @test Alg._integerInput([1.0, 2.5]) == [1.0, 2.5]
  @test Alg._integerInput(3) === 3
end

#= An opaque call's array arguments flattened to scalars (`_flattenSymArgs`) and rebuilt by its extractor
   (`_reassembleArgs`): an array of three or more dimensions passed whole as a scalar and makeSymbolicTerm refused it
   (Buildings window glass data, `getGlassTR(...)` of a 5-D array: 36 models did not build), and a matrix as nested
   vectors was flattened by rows but rebuilt by columns (transposed). =#
@testset "An opaque call's array arguments rebuilt as they were" begin
  local CG = OMBackend.CodeGeneration
  local a3 = reshape(collect(1.0:8.0), 2, 2, 2)
  local nested = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  local (flat, shapes) = CG._flattenSymArgs(Any[a3, nested, 7.0])
  @test shapes == ((2, 2, 2), (2, 3), ())
  @test length(flat) == 15
  local back = CG._reassembleArgs(Tuple(flat), Val(shapes))
  @test back[1] == a3
  @test back[2] == [1.0 2.0 3.0; 4.0 5.0 6.0]
  @test back[3] == 7.0
end

#= A function of a three-dimensional array, with a three-dimensional result, called opaquely (an if-statement on time; `a` parameters; its size an input): its
   result was a vector of the elements, and `y[1, 2, 1]` of it a BoundsError (Buildings window functions). =#
@testset "An opaque call with a three-dimensional argument and result" begin
  import OMFrontend
  local program = OMFrontend.OpenModelicaParser.Modelica"""
    model ThreeDimCall
      function scaled
        input Integer n;
        input Real a[n, 2, 2];
        input Real x;
        output Real y[n, 2, 2];
      algorithm
        for i in 1:n loop
          for j in 1:2 loop
            for k in 1:2 loop
              if x > 0.5 then
                y[i, j, k] := a[i, j, k] * x;
              else
                y[i, j, k] := a[i, j, k];
              end if;
            end for;
          end for;
        end for;
      end scaled;
      parameter Integer n = 2;
      parameter Real k = 1;
      parameter Real a[n, 2, 2] = k * {{{1, 5}, {3, 7}}, {{2, 6}, {4, 8}}};
      Real y[n, 2, 2] = scaled(n, a, time);
      Real w(start = 0, fixed = true);
      Real v(start = 0, fixed = true);
    equation
      der(w) = y[1, 2, 1];
      der(v) = y[2, 1, 2];
    end ThreeDimCall;"""
  #= the arrays kept by the frontend and scalarized by the backend (the array code off), as the Buildings models =#
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ThreeDimCall", OMFrontend.translateToSCode(program);
                                                      scalarize = false)
  local name::String = OMBackend.canonicalName("ThreeDimCall")
  OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = false
  try
    @test OMBackend.translate(fm; scalarize = false, functionList = OMFrontend.cacheToFunctionList(cache)) !== nothing
    @test name in OMBackend.BACKEND_SCALARIZED_MODELS
    local sol = OMBackend.simulate(name; tspan = (0.0, 1.0), reltol = 1.0e-8)
    @test string(sol.retcode) == "Success"
    #= w: 3 to 0.5, then 3t; v: 6, then 6t =#
    @test sol(1.0; idxs = :w) ≈ 2.625 rtol = 1.0e-5
    @test sol(1.0; idxs = :v) ≈ 5.25 rtol = 1.0e-5
  finally
    OMBackend.ARRAY_PRESERVE_DE_GENERATION[] = true
    OMBackend.forgetModel(name)
  end
end
