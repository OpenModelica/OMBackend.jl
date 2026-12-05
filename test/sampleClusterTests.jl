#= sample() read by a discrete cluster: true at its ticks (_affectCall), which run the event iteration (_withTicks);
   it was refused in the cluster's body (MSL BooleanNetwork1's RSFlipFlop, reset by a SampleTrigger). An initial
   algorithm section of assignments reading a variable the initialization determines runs after the initialization
   (_lateSections); the early pass refused it (MSL MathBoolean.OnDelay). omc 1.27.1's values.
   Models/SampleClusters.mo. =#
using Test
import OMBackend
import OMFrontend

function _sampleClusterSolution(name::String, stop::Float64; scalarized::Bool = true)
  local file = joinpath(@__DIR__, "Models", "SampleClusters.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(name, OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize = scalarized)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = scalarized)
  return OMBackend.simulate(OMBackend.canonicalName(name); tspan = (0.0, stop))
end

@testset "sample() in a discrete cluster; a late initial section" begin
  local flipFlop = _sampleClusterSolution("SampleClusters.FlipFlop", 1.2)
  @test string(flipFlop.retcode) == "Success"
  @test [flipFlop(t; idxs = :Q) for t in (0.1, 0.35, 0.6, 0.9, 1.1)] == [1.0, 0.0, 1.0, 0.0, 1.0]
  local late = _sampleClusterSolution("SampleClusters.LateSection", 1.0)
  @test string(late.retcode) == "Success"
  @test late(0.5; idxs = :delaySignal) == 1.0
  @test late(0.5; idxs = :t_next) == -1.0
  @test late(0.5; idxs = :y) == 1.0
  #= the array code: its initial arms in the order of what they read (the section ran first and read u's start) =#
  local lateA = _sampleClusterSolution("SampleClusters.LateSection", 1.0; scalarized = false)
  @test OMBackend.canonicalName("SampleClusters.LateSection") in OMBackend.ARRAY_PRESERVE_DE_MODELS
  @test [OMBackend.variableValues(lateA, v)[end] for v in ("delaySignal", "t_next", "y")] == [1.0, -1.0, 1.0]
end

#= omc master: SampleStep p = 1 from 0.5 (the scalar path read occ false at the tick: 0 until 0.75); PulseStart
   x(0) = 1 (the array path ran the pulse's initial algorithm after the initial system: 0). =#
@testset "sample() ticks: the relations first, a pulse's start" begin
  local step = _sampleClusterSolution("SampleClusters.SampleStep", 1.0)
  @test step(0.55; idxs = :p) == 1.0
  local pulse = _sampleClusterSolution("SampleClusters.PulseStart", 0.3; scalarized = false)
  @test OMBackend.variableValues(pulse, "x")[1] == 1.0
end

#= omc master: WhileIndex y1 = {1, 0} at 0.4, {0, 1} at 0.8 (the while loop was dropped, and change(idx[2]) of the
   if-expression's temporary a zero crossing it never made: false throughout); InitialClear y = 1 at 0 (the array path
   read initial() false in the initialization: clr the edge, y = 0). =#
@testset "algorithms: a while loop bounded by a counter; initial() in the array path's initialization" begin
  for scalarized in (true, false)
    local w = _sampleClusterSolution("SampleClusters.WhileIndex", 1.0; scalarized = scalarized)
    @test [w(t; idxs = Symbol(v)) for t in (0.4, 0.8) for v in ("y1[1]", "y1[2]")] == [1.0, 0.0, 0.0, 1.0]
  end
  local c = _sampleClusterSolution("SampleClusters.InitialClear", 1.0; scalarized = false)
  @test [OMBackend.variableValues(c, "y")[findlast(<=(t), c.t)] for t in (0.0, 0.4, 0.8)] == [1.0, 1.0, 0.0]
end

#= omc master: LatchChain yb = 1, 0, 1 at 0.08, 0.3, 0.7 (the scalar path's pass ran the cluster of c once, before
   both whens: the second read the first's old ya and stayed 0 from 0.6); DelayAtStart y = 1 from 0.4 (the scalar
   path switched at the stop time: the threshold the initialization set was not scheduled). =#
@testset "events: a when's body with the instant's values; a time threshold from the initialization" begin
  local chain = _sampleClusterSolution("SampleClusters.LatchChain", 1.0)
  @test [chain(t; idxs = :yb) for t in (0.08, 0.3, 0.7)] == [1.0, 0.0, 1.0]
  local delay = _sampleClusterSolution("SampleClusters.DelayAtStart", 1.0)
  @test [delay(t; idxs = :y) for t in (0.3, 0.5)] == [0.0, 1.0]
end

#= omc master: HoldRelease y = 1, 1, 0 at 0.55, 0.7, 0.85 (edge(y) in the body read false: y = 0 from 0.6; the hold's
   end was no time event and edge() of the time relation compared it with itself: y = 1 to the end); TickOrder d = 20
   at 0.15 (d = s read s before n's tick of the same instant: 10); TickLatch lat_y = 0, 1, 1, 0 at 0.35, 0.45, 0.55,
   0.65 (the latch's trigger and its clear reach the sample() through an alias and an and: 0 throughout). =#
@testset "events: edge() in a body, a hold's time event, ticks of one instant, a latch on a trigger" begin
  local hold = _sampleClusterSolution("SampleClusters.HoldRelease", 1.0)
  @test [hold(t; idxs = :y) for t in (0.55, 0.7, 0.85)] == [1.0, 1.0, 0.0]
  local ticks = _sampleClusterSolution("SampleClusters.TickOrder", 0.3)
  @test ticks(0.15; idxs = :d) == 20.0
  local latch = _sampleClusterSolution("SampleClusters.TickLatch", 1.0)
  @test [latch(t; idxs = :lat_y) for t in (0.35, 0.45, 0.55, 0.65)] == [0.0, 1.0, 1.0, 0.0]
end

#= omc master: yi = 0.3, 0.3, 0.7 at 0.4, 0.6, 0.8 (PreRelation: the cluster's mixed solve read pre(u) as the u it had
   just written, up false before `when up` read it: 0 throughout); yi = 0.25, 0.5, 0.75 at 0.3, 0.6, 0.8
   (PreRelationTick: `up = u > pre(u)` was left an equation, pre(u) read as u: 0 throughout). =#
@testset "events: a relation on pre() (CDL Integers.Change)" begin
  local inCluster = _sampleClusterSolution("SampleClusters.PreRelation", 1.0)
  @test [inCluster(t; idxs = :yi) for t in (0.4, 0.6, 0.8)] == [0.3, 0.3, 0.7]
  local ticked = _sampleClusterSolution("SampleClusters.PreRelationTick", 1.0)
  @test [ticked(t; idxs = :yi) for t in (0.3, 0.6, 0.8)] == [0.25, 0.5, 0.75]
end

#= omc master: lat = 1 at 0 and 0.5 (the array path's `pre(gre) = false` also set gre, which its hysteresis computes,
   over the true it computed at the start: lat = 0). =#
@testset "initial pre() of a hysteresis' output (array path)" begin
  local s = _sampleClusterSolution("SampleClusters.HysteresisLatch", 1.0; scalarized = false)
  @test OMBackend.canonicalName("SampleClusters.HysteresisLatch") in OMBackend.ARRAY_PRESERVE_DE_MODELS
  @test [OMBackend.variableValues(s, "lat")[findlast(<=(t), s.t)] for t in (0.0, 0.5)] == [1.0, 1.0]
end

#= omc master: ys = 0.3 at 0 (sampled in the iteration after the initialization), 0.8 at 0.5; the latch of `when tr`
   took tr = pre(gre) from the cluster's first pass, true, and ys stayed 0 (both paths). =#
@testset "a when on a lifted cluster's pre() fires after the initialization ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.SamplerFeedback", 1.0; scalarized)
  @test [OMBackend.variableValues(s, "ys")[findlast(<=(t), s.t)] for t in (0.0, 0.5)] == [0.3, 0.8]
end

#= omc master: y turns true at 1.4633 (u at 0.8633 plus 0.6); the scalar path scheduled only the next arm's threshold,
   and y turned true at the step end after it (1.97). =#
@testset "a time threshold two elsewhen arms on (CDL TrueDelay)" begin
  local s = _sampleClusterSolution("SampleClusters.TrueDelayArm", 2.0)
  local y = OMBackend.variableValues(s, "y")
  @test isapprox(s.t[findfirst(==(1.0), y)], 1.4633; atol = 1e-3)
end

#= omc master: lat = 0 throughout. The array path evaluated all when-conditions before the bodies: `when c` fired on
   c = s and z with z from before `when m` set it false, and lat was 1 from 0.5. =#
@testset "a when on what another when's body sets at the instant ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.LatchAfterWhen", 1.0; scalarized)
  @test all(==(0.0), OMBackend.variableValues(s, "lat"))
end

#= omc master: lat = 0 throughout. The array path held `when e` only while `when trig` was about to run: the pass after
   it ran, e came from the relation on sub with s from before the sample (the lifted cluster ran before the equations
   gave sub again), and lat was 1 from 0.5. =#
@testset "a when on what another when's body sets, through the equations ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.LatchAfterSample", 1.0; scalarized)
  @test all(==(0.0), OMBackend.variableValues(s, "lat"))
end

#= A time event at its exact time. The array path (`_timeRel`) puts it at its band's edge, 3.7e-16 s late: entry
   0.2 + 3.7e-16 and the timer's end 1.0 + 2.2e-16, past the tick at 1.0 (h 1 from 1.25; omc and the scalar path 1.0).
   Broken there: its fix (a crossing at the exact time, f39d45b) was reverted, MSL SimpleTriacCircuit stopped at
   MaxIters with it. =#
@testset "a timer from a time event ends at a sample tick ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.TimerAtTick", 1.5; scalarized)
  local h = OMBackend.variableValues(s, "h")
  if scalarized
    @test h[findlast(<=(1.1), s.t)] == 1.0
    @test OMBackend.variableValues(s, "entry")[end] == 0.2
  else
    @test_broken h[findlast(<=(1.1), s.t)] == 1.0
    @test_broken OMBackend.variableValues(s, "entry")[end] == 0.2
  end
end

#= The elements of a literal parameter read by an index in a when-clause stay parameters (eliminateConstantParameters'
   dynamic reads): its elements were folded and the clause read their names (UndefVarError `val[1][1]`). =#
@testset "a literal matrix's row by an index in a when ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.TableRow", 1.2; scalarized)
  local y = (OMBackend.variableValues(s, "y[1]"), OMBackend.variableValues(s, "y[2]"))
  @test (y[1][end], y[2][end]) == (0.0, 1.0)
  @test (y[1][findlast(<(0.9), s.t)], y[2][findlast(<(0.9), s.t)]) == (1.0, 0.0)
end

#= MLS 8.6: an initial equation `pre(e) = c` gives pre(e) at the initialization. The scalar path's initial passes read
   pre(e) as e's start (0), and e started at 0 (CDL TrueFalseHold: its entry time 0, the hold kept y false). =#
@testset "pre() of an initial equation in a when initial() arm ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.InitialPre", 1.5; scalarized)
  local e = OMBackend.variableValues(s, "e")
  @test (e[1], e[findlast(<(1.0), s.t)]) == (-1.0e60, -1.0e60)
  @test e[end] ≈ 1.0
end

#= Timers of a component array reaching `u and time >= t + pre(entryTime)` at one instant: as separate continuous
   callbacks only one of them switched (scalar path; Buildings FanCoils.FourPipe's three fan-proven timers). =#
@testset "simultaneous elsewhen time thresholds ($(scalarized ? "scalar" : "array"))" for scalarized in (true, false)
  local s = _sampleClusterSolution("SampleClusters.SimultaneousTimers", 7.0; scalarized)
  local ts::Vector{Float64} = [1.5, 2.5, 4.5, 5.5, 6.5]
  for k in 1:2
    local p = OMBackend.variableValues(s, "tim[$k].passed")
    @test [p[findlast(<=(t), s.t)] for t in ts] == [0.0, 1.0, 0.0, 0.0, 1.0]
  end
  #= `g and time >= thr`: g false again releases the threshold, its next rising edge fires (the scalar path fired once) =#
  local g = _sampleClusterSolution("SampleClusters.GuardedThreshold", 4.0; scalarized)
  local n = OMBackend.variableValues(g, "n")
  @test [n[findlast(<=(t), g.t)] for t in (0.9, 1.5, 2.5, 3.5)] == [0.0, 1.0, 1.0, 2.0]
end

#= A when's Boolean read from the state vector: 4e-17 is false. An algebraic trigger the solve left at 4e-17 read true
   (`!= 0`), set the edge latch at the start, and the reset at its real edge was lost (Buildings FanCoils.FourPipe's
   conFCU3.heaPI at 18000 s). =#
@testset "when condition: a Boolean off by rounding" begin
  local s = _sampleClusterSolution("SampleClusters.NoisyTrigger", 2.0)
  @test s(1.5; idxs = :x) ≈ 0.5
  local integ = Base.invokelatest(OMBackend.DifferentialEquations.init, s.prob, s.alg)
  local i = findfirst(==(:b), OMBackend.CodeGeneration.getStatesAsSymbols(integ.f))
  local generated = Base.invokelatest(getproperty, OMBackend, Symbol(OMBackend.canonicalName("SampleClusters.NoisyTrigger")))
  #= `when b` and `when change(b)`, from pre(b) = 0 =#
  for c in (:condition1, :condition2)
    local condition = Base.invokelatest(getproperty, generated, c)
    local u = copy(integ.u)
    @test map((0.0, 4e-17, 1.0)) do v; u[i] = v; Base.invokelatest(condition, u, 0.5, integ, false) end == (false, false, true)
  end
end
