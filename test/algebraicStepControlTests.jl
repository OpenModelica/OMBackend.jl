#=
Step control for the algebraic unknowns of a mass-matrix DAE solved with a
Rosenbrock method (CodeGeneration/algebraicStepControl.jl). Rodas5P's error
estimate is zero for algebraic unknowns: y = 100 sin t is solved in 6 steps
with a dense output wrong by 200. The callback keeps the dense output within
the tolerance and projects the step ends onto the algebraic equations.
=#
@testset "Algebraic step control" begin
  local CG = OMBackend.CodeGeneration
  local ODE = OMBackend.OrdinaryDiffEq
  local rodas = ODE.Rodas5P(autodiff = CG.ADTypes.AutoFiniteDiff())
  local mm = [1.0 0.0; 0.0 0.0]

  #= x' = 0, 0 = y - 100 sin t: only the algebraic unknown moves. =#
  local driven!(du, u, p, t) = (du[1] = 0.0; du[2] = u[2] - 100 * sin(t); nothing)
  local prob = ODE.ODEProblem(ODE.ODEFunction(driven!; mass_matrix = mm), [0.0, 0.0], (0.0, 10.0))
  local denseError(s) = maximum(abs(s(t)[2] - 100 * sin(t)) for t in range(0.0, 10.0; length = 2001))
  @test CG._algebraicRows(prob.f) == [2]
  local plain = ODE.solve(prob, rodas; reltol = 1e-6, abstol = 1e-7)
  @test denseError(plain) > 1.0                        # the problem the callback addresses
  local controlled = ODE.solve(prob, rodas; reltol = 1e-6, abstol = 1e-7,
                               callback = CG.withAlgebraicStepControl(nothing, prob))
  @test controlled.retcode == ReturnCode.Success
  @test denseError(controlled) < 1e-3

  #= x' = 1, 0 = y^2 - (1 + x): the step ends satisfy the nonlinear equation. =#
  local curved!(du, u, p, t) = (du[1] = 1.0; du[2] = u[2]^2 - (1 + u[1]); nothing)
  local prob2 = ODE.ODEProblem(ODE.ODEFunction(curved!; mass_matrix = mm), [0.0, 1.0], (0.0, 10.0))
  local residual(s) = maximum(abs(u[2]^2 - (1 + u[1])) for u in s.u)
  local projected = ODE.solve(prob2, rodas; reltol = 1e-3, abstol = 1e-4,
                              callback = CG.withAlgebraicStepControl(nothing, prob2))
  @test projected.retcode == ReturnCode.Success
  @test residual(projected) < 1e-7                   # the step ends to 1e-6 of the tolerance

  #= x' = 1, 0 = y^3 + y - 10 sin(3x): over a step the algebraic Jacobian 3y^2 + 1 changes so much
     that Newton with the step midpoint's Jacobian does not converge (51 of 332 step ends stayed
     unprojected, a residual up to 9e-3); Newton from the step end with the Jacobian at each iterate
     projects them (MSL RevoluteConstraint). =#
  local cubic!(du, u, p, t) = (du[1] = 1.0; du[2] = u[2]^3 + u[2] - 10 * sin(3 * u[1]); nothing)
  local prob4 = ODE.ODEProblem(ODE.ODEFunction(cubic!; mass_matrix = mm), [0.0, 0.0], (0.0, 10.0))
  local cubicResidual(s) = maximum(abs(u[2]^3 + u[2] - 10 * sin(3 * u[1])) for u in s.u)
  local cubic = ODE.solve(prob4, rodas; reltol = 1e-3, abstol = 1e-4,
                          callback = CG.withAlgebraicStepControl(nothing, prob4))
  @test cubic.retcode == ReturnCode.Success
  @test cubicResidual(cubic) < 1e-7

  #= The domain check (the problems' isoutofdomain, see withProblemCallbacks): a step end whose
     algebraic equations are not finite is rejected, so the solver retries smaller (MSL Spice3
     Inverter's first step ran its output node off to 1e232 and was accepted: Rodas's error
     estimate is 0 for algebraic unknowns); a finite one stands, however far from its equations (a
     step past an event, which the event's re-solve fixes: MSL TwoMass). Here y overflows the
     exponential above ~18. =#
  local node!(du, u, p, t) = (du[1] = 0.0; v = -5e13 * t;
                              du[2] = 1e-5 * (v^2 - u[2] * abs(u[2])) + 2e-12 * (v - u[2]) - 1e-14 * (exp((u[2] - v) / 0.025) - 1);
                              nothing)
  local prob3 = ODE.ODEProblem(ODE.ODEFunction(node!; mass_matrix = mm), [0.0, 0.0], (0.0, 1e-13))
  local cbs3 = CG.withAlgebraicStepControl(nothing, prob3)
  local domain = CG.AlgebraicDomainCheck(CG._stepControl(cbs3))
  local integ3 = ODE.init(prob3, rodas; callback = cbs3, isoutofdomain = domain)
  #= it keeps the right-hand side and parameters, not the integrator: the model module keeps the
     problem, and through the integrator every model's last solution stayed (MSL Magnetic
     ThreePhaseTransformerWithRectifier: 2.3 GB, a coverage worker's footprint past 8 GB) =#
  @test CG._stepControl(cbs3).model === (integ3.f, integ3.p)
  @test !domain([0.0, 10.0], nothing, 1e-15)
  @test domain([0.0, 20.0], nothing, 1e-15)
  @test domain([0.0, NaN], nothing, 1e-15)

  #= The left limit of an event inside a step is projected too (`_projectAtEvent!`): x' = 1, 0 = y - max(x - 1, 0),
     an event at x = 1.5 in the step 0.377..1.5+, which crosses y's kink at 1; the dense output gave y = 0.465
     (Buildings AgentPump1PipeExample: a pump signal at its limit 0, saved 0.031). =#
  local kinked!(du, u, p, t) = (du[1] = 1.0; du[2] = u[2] - max(u[1] - 1.0, 0.0); nothing)
  local prob5 = ODE.ODEProblem(ODE.ODEFunction(kinked!; mass_matrix = mm), [0.0, 0.0], (0.0, 4.0))
  local SB = OMBackend.ModelingToolkit.SciMLBase
  local cbs5 = CG.withAlgebraicStepControl(SB.ContinuousCallback((u, t, i) -> u[1] - 1.5, i -> nothing;
                                                                 initializealg = CG.HeldBack(SB.NoInit())), prob5)
  local kinked = ODE.solve(prob5, rodas; reltol = 1e-6, abstol = 1e-7, callback = cbs5,
                           isoutofdomain = CG.AlgebraicDomainCheck(CG._stepControl(cbs5)))
  @test kinked.u[findfirst(t -> abs(t - 1.5) < 1e-9, kinked.t)][2] ≈ 0.5 atol = 1e-9

  #= A fold (`_followFold!`): x' = -1, 0 = y^3 - y - x from y = 1.2. At x = -2/(3 sqrt(3)) (t = 0.9129) the branch
     y > 1/sqrt(3) ends and y goes on at the other root, -1.1547; the steps shrank to 1e-9 there and the run stopped
     Unstable (Buildings ETS HeatRecoveryHeatPump's pumps at zero speed, r_N). y(2) = -1.4257: y^3 - y = -1.472. =#
  local fold!(du, u, p, t) = (du[1] = -1.0; du[2] = u[2]^3 - u[2] - u[1]; nothing)
  local prob6 = ODE.ODEProblem(ODE.ODEFunction(fold!; mass_matrix = mm), [1.2^3 - 1.2, 1.2], (0.0, 2.0))
  local cbs6 = CG.withAlgebraicStepControl(nothing, prob6)
  local folded = ODE.solve(prob6, rodas; reltol = 1e-6, abstol = 1e-6, callback = cbs6,
                           isoutofdomain = CG.AlgebraicDomainCheck(CG._stepControl(cbs6)))
  @test folded.retcode == ReturnCode.Success
  @test folded.u[end][2] ≈ -1.4257 atol = 1e-4
  @test folded.t[findfirst(u -> u[2] < 0, folded.u)] ≈ 0.9129 atol = 1e-3

  #= An ODE has no algebraic rows: nothing is added. Other methods (a BDF
     controls the algebraic error itself, and its history would not match a
     changed state) and fixed steps do not use it. It is no event callback. =#
  local ode = ODE.ODEProblem((du, u, p, t) -> (du[1] = -u[1]; nothing), [1.0], (0.0, 1.0))
  @test CG.withAlgebraicStepControl(nothing, ode) === nothing
  local cbs = CG.withAlgebraicStepControl(nothing, prob)
  @test CG.isStepControl(only(cbs.discrete_callbacks))
  local control = only(cbs.discrete_callbacks).condition
  ODE.init(prob, OMBackend.OrdinaryDiffEqBDF.FBDF(autodiff = CG.ADTypes.AutoFiniteDiff()); callback = cbs)
  @test !control.active
  ODE.init(prob, rodas; callback = cbs, adaptive = false, dt = 0.5)
  @test !control.active
  ODE.init(prob, rodas; callback = cbs)
  @test control.active
  #= the Rodas methods by OrdinaryDiffEqCore's FSAL trait, not by name: Rodas4 and Rodas5P start a step from the
     state alone; Rosenbrock23 and Rodas3 reuse the last step's derivative =#
  local rosenbrock::Module = parentmodule(typeof(rodas))
  @test CG._isRodas(rodas) && CG._isRodas(rosenbrock.Rodas4())
  @test !CG._isRodas(rosenbrock.Rosenbrock23()) && !CG._isRodas(rosenbrock.Rodas3())
  @test !CG._isRodas(OMBackend.OrdinaryDiffEqBDF.FBDF())

  #= The algebraic block from the problem's Jacobian: a precomputed pick of
     where jac[rows, rows] is stored (a sparse Jacobian's nonzeros, 0 for a
     structural zero; a dense one's linear index). =#
  local rows = [2, 3]
  for jac in ([1.0 2 3; 4 5 6; 7 8 9], CG._SparseArrays.sparse([1.0 0 3; 0 5 0; 7 0 9]))
    local pick = CG._jacobianPick(jac, rows)
    local vals = CG._storedValues(jac)
    @test reshape([idx == 0 ? 0.0 : vals[idx] for idx in pick], 2, 2) == Matrix(jac)[rows, rows]
  end
end
