#= Reads of a run's histories found by search, not by scans per read: spatialDistribution()'s entries after the flow
   fell (`_fallingEntry`), the discrete log's entry of a time (`_dlogIndex` of the log), the loops' roots (`RootLog`);
   and a discrete cluster whose inlined members would double per level (`MAX_INLINED_CLUSTER`). =#
using Test
import OMBackend
import OMFrontend

const _HI_CG = OMBackend.CodeGeneration
const _HI_AP = OMBackend.CodeGeneration.ArrayPreserveDE

"The latest step of `d`'s points `1:n` with an entry of `label`, scanned (the definition `_fallingEntry` searches)."
function _scannedEntry(d, n::Int, label::Float64)
  for k in (n - 1):-1:1
    local v = _HI_CG._spatialEntry(d.x[k], d.in0[k], d.in1[k], d.x[k + 1], d.in0[k + 1], d.in1[k + 1], label)
    v === nothing || return v
  end
  return nothing
end

@testset "History reads by search" begin
  @testset "spatialDistribution: the latest entry after the flow fell" begin
    #= x up to 10, down to 4, flat (no flow), up to 6: the inputs are the step's number, so an entry tells its step =#
    local d = _HI_CG.SpatialDistribution([0.0, 1.0], [-1.0, -2.0], 0.0, Float64[], Float64[], Float64[], Float64[], true)
    local xs = vcat(0.0:0.5:10.0, 9.5:-0.5:4.0, fill(4.0, 40), 4.25:0.25:6.0)
    for (k, x) in enumerate(xs)
      _HI_CG.recordSpatial!(d, Float64(k), x, Float64(k), Float64(k))
    end
    @test !d.rising
    local n = length(d.x)
    for label in (-0.5, 0.0, 1.0, 3.75, 4.0, 4.1, 5.0, 5.25, 6.0, 7.3, 9.5, 10.0, 12.0)
      @test _HI_CG._fallingEntry(d, n, label) === _scannedEntry(d, n, label)
    end
    #= the particle at the outlet (label 5.0) entered at the inlet on the last rise (x = 5.0 at step 77), the one at
       label 3.5 at the outlet while x fell through 4.5 (step 32) =#
    @test _HI_CG._fallingEntry(d, n, 5.0) == 77.0
    @test _HI_CG._fallingEntry(d, n, 3.5) == 32.0
    #= never entered: the initial distribution =#
    @test _HI_CG._fallingEntry(d, n, 11.0) === nothing
    @test _HI_CG.spatialValue(d, Float64(n), 6.0, 0.0, 0.0, 1.0) == 77.0
  end

  @testset "the discrete log's entry of a time" begin
    local times = [0.0, 0.0, 0.5, 1.0, 1.0, 2.0]
    local log = Tuple{Float64, Vector{Float64}}[(s, [s]) for s in times]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), right in (false, true)
      @test _HI_AP._dlogIndex(log, t, 2.0, right) == _HI_AP._dlogIndex(times, t, 2.0, right)
    end
  end

  @testset "the loops' roots: flat, an unchanged entry not logged" begin
    local log = _HI_AP.RootLog()
    local G = [1.0 2.0; 3.0 4.0]
    local blocks = [(y = [5.0],)]
    _HI_AP._logRoots!(log, [G], blocks, 0.0)
    _HI_AP._logRoots!(log, [G], blocks, 1.0)     #= the same roots =#
    G[1, 1] = -1.0
    _HI_AP._logRoots!(log, [G], blocks, 2.0)
    @test log.times == [0.0, 2.0]
    @test length(log.data) == 10
    blocks[1].y[1] = 0.0
    @test _HI_AP._rootsAt(log, [G], blocks, 1.5, false) == [[1.0 2.0; 3.0 4.0]]
    @test blocks[1].y == [5.0]
    @test _HI_AP._rootsAt(log, [G], blocks, 2.0, false) == [[1.0 2.0; 3.0 4.0]]
    @test _HI_AP._rootsAt(log, [G], blocks, 2.0, true) == [[-1.0 2.0; 3.0 4.0]]
    _HI_AP._truncateRootLog!(log, 1)
    @test log.times == [0.0] && length(log.data) == 5
    @test _HI_AP._rootsAt(log, [G], blocks, 5.0, true) == [[1.0 2.0; 3.0 4.0]]
  end

  @testset "a discrete cluster whose inlined members double per level stays equations" begin
    #= b[i] reads b[i - 1] twice: inlined, b[25] would have about 2^25 nodes. b[i] = x > 0.5 for every i. =#
    local program = OMFrontend.OpenModelicaParser.Modelica"""
      model ClusterGrowth
        Real x(start = 0, fixed = true);
        Boolean b[25];
      equation
        der(x) = 1;
        b[1] = x > 0.5;
        for i in 2:25 loop
          b[i] = (b[i - 1] and x > 0.25) or (not b[i - 1] and x > 0.75);
        end for;
      end ClusterGrowth;
    """
    local (fm, cache) = OMFrontend.instantiateSCodeToFM("ClusterGrowth", OMFrontend.translateToSCode(program); scalarize = true)
    @test_logs (:warn, r"left unlifted") match_mode = :any OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = true)
    for (stop, value) in ((0.4, false), (1.0, true))
      local sol = OMBackend.simulate("ClusterGrowth"; tspan = (0.0, stop))
      @test string(sol.retcode) == "Success"
      @test OMBackend.variableValues(sol, "b[25]")[end] == value
    end
  end
end
