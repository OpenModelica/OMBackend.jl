#= A parameter without a binding that an initial algorithm assigns (Models/InitialAlgorithms.mo):
   one of the initialization's assigned parameters (ASSIGNED_PARAMETERS), as one an initial equation
   assigns. Left out, it kept its 0 against the algorithm's row: MSL Fluid RoomCO2's tracer index
   moved the volume's fixed T to 347 K, DCPowerSupply's vLim, iLim and cp stayed 0. =#
using Test
import OMBackend
import OMFrontend

@testset "Parameters an initial algorithm assigns" begin
  local file = joinpath(@__DIR__, "Models", "InitialAlgorithms.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("InitialAlgorithms.AssignedParameter",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("InitialAlgorithms.AssignedParameter"); tspan = (0.0, 1.0),
                                      reltol = 1e-8, abstol = 1e-8)
  @test sol.retcode == OMBackend.CodeGeneration.ModelingToolkit.SciMLBase.ReturnCode.Success
  #= ind = 2, k = 4: x = exp(-4 t), y + y^3 = 4 at the start =#
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-4) rtol = 1e-6
  local y0 = OMBackend.variableValues(sol, "y")[1]
  @test y0 + y0^3 ≈ 4 rtol = 1e-6
end

@testset "Bindings that read a parameter an initial equation assigns" begin
  #= PInt (fixed = false) from y; scaFac = 4 / PInt, dp_pos = abs(6000 scaFac^2), k from dp_pos: from PInt's start
     0.0 they gave no finite number, and DirectRHS refused them before the initialization assigned PInt (Buildings
     TableData2DLoadDep: PInt_nominal from an external table). PInt = 4, k = 200 / sqrt(6000). =#
  local file = joinpath(@__DIR__, "Models", "InitialAlgorithms.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("InitialAlgorithms.AssignedParameterFollowers",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("InitialAlgorithms.AssignedParameterFollowers"); tspan = (0.0, 1.0),
                                 reltol = 1e-8, abstol = 1e-8)
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-200 / sqrt(6000)) rtol = 1e-6
end

@testset "Free parameters from calls on external objects" begin
  #= PInt[i] (fixed = false) is a table's value: the initialization computes it, not the build =#
  local file = joinpath(@__DIR__, "Models", "ArrayPath.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ArrayPath.TableFreeParameters",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)); scalarize = true)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TableFreeParameters"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "x")[end] ≈ exp(-200 / sqrt(6000)) rtol = 1e-5
  #= The table read at a tunable parameter: computed in the run, for the run's value. =#
  OMBackend.withTunableParameters(["tq"]) do
    OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  end
  local solT = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TableFreeParameters"); tspan = (0.0, 1.0),
                                  parameters = Dict("tq" => 0.25))
  @test OMBackend.variableValues(solT, "x")[end] ≈ exp(-200 / sqrt(4 * 6000)) rtol = 1e-5
end

@testset "An external object in the early initial pass" begin
  #= The table's initial when (MSL CombiTimeTable's next time event) reads its tableID: read as its start 0.0, the C
     call threw and the pass gave no values, so the step of integer(floor(u + 0.5)) started at 0 for -1 (Buildings
     CDL Integers.Validation.Less): x(1) = 0.5 for 0 (Models/ArrayPath.mo). A periodic table's output read after the
     run read its C object's last event interval: u = 0 after t = 0.5 for 2 - 2t (TablePeriodic; Buildings VDI6007
     TestCase1's reference.y 323.25 K throughout). =#
  local file = joinpath(@__DIR__, "Models", "ArrayPath.mo")
  local (fm, cache) = OMFrontend.instantiateSCodeToFM("ArrayPath.TableRounded",
                                                      OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache))
  local sol = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TableRounded"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(sol, "k")[1] == -1
  @test OMBackend.variableValues(sol, "x")[end] ≈ 0.0 atol = 1e-6
  #= With an initial algorithm section the early pass left out the table's initial when: k(0) = 0, x(1) = 0.5. =#
  local (fmS, cacheS) = OMFrontend.instantiateSCodeToFM("ArrayPath.TableSection",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmS; functionList = OMFrontend.cacheToFunctionList(cacheS))
  local solS = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TableSection"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(solS, "k")[1] == -1
  @test OMBackend.variableValues(solS, "x")[end] ≈ 0.0 atol = 1e-6
  #= A derivative annotation on a function of an external object: the rule, and the time derivative 2 at the start
     (a central difference across the table's start read 0 before it: 1). =#
  local (fmD, cacheD) = OMFrontend.instantiateSCodeToFM("ArrayPath.TableSlope",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmD; functionList = OMFrontend.cacheToFunctionList(cacheD))
  local probD = first(OMBackend.getMTKProblem(OMBackend.canonicalName("ArrayPath.TableSlope")))
  local dT = zeros(length(probD.u0))
  probD.f.tgrad(dT, probD.u0, probD.p, 0.0)
  local xD = OMBackend.CodeGeneration.ModelingToolkit.SymbolicIndexingInterface.variable_index(probD, :x)
  @test dT[xD] ≈ 2.0
  local (fmP, cacheP) = OMFrontend.instantiateSCodeToFM("ArrayPath.TablePeriodic",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmP; functionList = OMFrontend.cacheToFunctionList(cacheP))
  local solP = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TablePeriodic"); tspan = (0.0, 1.0), saveat = 0.125)
  @test OMBackend.variableValues(solP, "u") ≈ [t <= 0.5 ? 2t : 2 - 2t for t in solP.t] atol = 1e-12
  #= A table's constructor reads a parameter another table's object gives: that object, then the parameter, then the
     table (Buildings' ETS heat pump: UndefVarError at module load). x(1) = 1. =#
  local (fmT, cacheT) = OMFrontend.instantiateSCodeToFM("ArrayPath.TableOfTable",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmT; functionList = OMFrontend.cacheToFunctionList(cacheT))
  local solT = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.TableOfTable"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(solT, "x")[end] ≈ 1.0 rtol = 1e-4
  #= A pump's curve case from a table's object (Buildings' FlowMachineInterface over the ETS heat pump's tables): the
     record parameter's equation in the equation section an initial equation; the branches not taken (curveSlope of
     {0, 0}, an error) not called in a binding or an initial if-equation; a record if-equation of a call (Buildings'
     peak_internal = if ... then Euler.getPeak(...) else ...) its fields the call's outputs by position. x(1) = 5. =#
  local (fmC, cacheC) = OMFrontend.instantiateSCodeToFM("ArrayPath.CurveOfTable",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmC; functionList = OMFrontend.cacheToFunctionList(cacheC))
  local solC = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.CurveOfTable"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(solC, "x")[end] ≈ 5.0 rtol = 1e-4
  #= A parameter on the left of an ordinary equation stays in the system (MSL FluxTubes, DrumBoiler). y(1) = 1.5. =#
  local (fmL, cacheL) = OMFrontend.instantiateSCodeToFM("ArrayPath.ParameterLeft",
                                                        OMFrontend.translateToSCode(OMFrontend.parseFile(file)))
  OMBackend.translate(fmL; functionList = OMFrontend.cacheToFunctionList(cacheL))
  local solL = OMBackend.simulate(OMBackend.canonicalName("ArrayPath.ParameterLeft"); tspan = (0.0, 1.0))
  @test OMBackend.variableValues(solL, "y")[end] ≈ 1.5 rtol = 1e-4
end
