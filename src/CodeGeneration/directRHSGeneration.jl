#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2027, Open Source Modelica Consortium (OSMC),
* c/o Linköpings universitet, Department of Computer and Information Science,
* SE-58183 Linköping, Sweden.
*
* All rights reserved.
*
* THIS PROGRAM IS PROVIDED UNDER THE TERMS OF AGPL VERSION 3 LICENSE OR
* THIS OSMC PUBLIC LICENSE (OSMC-PL) VERSION 1.8.
* ANY USE, REPRODUCTION OR DISTRIBUTION OF THIS PROGRAM CONSTITUTES
* RECIPIENT'S ACCEPTANCE OF THE OSMC PUBLIC LICENSE OR THE GNU AGPL
* VERSION 3, ACCORDING TO RECIPIENTS CHOICE.
*
* The OpenModelica software and the OSMC (Open Source Modelica Consortium)
* Public License (OSMC-PL) are obtained from OSMC, either from the above
* address, from the URLs:
* http://www.openmodelica.org or
* https://github.com/OpenModelica/ or
* http://www.ida.liu.se/projects/OpenModelica,
* and in the OpenModelica distribution.
*
* GNU AGPL version 3 is obtained from:
* https://www.gnu.org/licenses/licenses.html#GPL
*
* This program is distributed WITHOUT ANY WARRANTY; without
* even the implied warranty of MERCHANTABILITY or FITNESS
* FOR A PARTICULAR PURPOSE, EXCEPT AS EXPRESSLY SET FORTH
* IN THE BY RECIPIENT SELECTED SUBSIDIARY LICENSE CONDITIONS OF OSMC-PL.
*
* See the full OSMC Public License conditions for more details.
*
*/ =#

#=
  Direct RHS Generation for OMJL

  Bypasses MTK's ODEProblem constructor by extracting the RHS function
  directly from the reduced system's symbolic equations. Its code is
  compact and index-based, each call computed once (`_statements`),
  wrapped in a RuntimeGeneratedFunction for world-age safety.

  This avoids the expensive LLVM compilation of deeply nested symbolic
  expressions that occur with MTK's default pipeline that occurred prior, reducing compilation
  time from 35+ minutes to seconds for large models.


  Author: John Tinnerholm
=#

# MTK-stage dump helpers (see CodeGeneration/MTKDump.jl).
import .MTKDump: dumpBuildDirectRHSInputs, dumpRHSExpression

#= A Modelica function's error in the right-hand side (an assert, Streams.error, a domain
   error) rejects the step, as OpenModelica's solvers treat it: the solver retries smaller, and
   an error a smaller step avoids does not end the run (MSL MeasuringTemperature: IF97's region
   error at a relation crossing's re-evaluation of the step's start, with the values after the
   crossing). If the solve fails anyway, the last such error is thrown (_rethrowRHSError), so a
   persistent one ends the run as before. =#
const LAST_RHS_ERROR = Ref{Any}(nothing)
#= _RHS_STEP_ERRORS: asserts.jl, after ModelicaAssertionError (included after this file). =#
struct _StepRejectingRHS{F} <: Function
  f::F
end
function (r::_StepRejectingRHS)(du, u, p, t)
  try
    r.f(du, u, p, t)
  catch err
    err isa _RHS_STEP_ERRORS || rethrow()
    LAST_RHS_ERROR[] = err
    fill!(du, NaN)
    return nothing
  end
  LAST_RHS_ERROR[] === nothing || (LAST_RHS_ERROR[] = nothing)
  return nothing
end
_resetRHSError!() = (LAST_RHS_ERROR[] = nothing; nothing)
function _rethrowRHSError(sol::ModelingToolkit.SciMLBase.AbstractODESolution)
  local err = LAST_RHS_ERROR[]
  LAST_RHS_ERROR[] = nothing
  (err === nothing || ModelingToolkit.SciMLBase.successful_retcode(sol.retcode)) || throw(err)
  return nothing
end

"""
    _buildDirectODEFunction(rhsFunc, u0, p_vec, t0; mass_matrix, sys, jacFunc, jacProto)

Build the `ODEFunction` for the direct-RHS problem. When
`OMBackend.DIRECT_RHS_TYPE_ERASE` is set the runtime-generated RHS (and the
symbolic Jacobian) are wrapped in `FunctionWrappers` so the resulting problem
type is constant across models; the solver then compiles its stepping / Newton
/ linear-solve machinery once instead of once per distinct model. `u0`, `p_vec`
and `t0` supply only the argument *types* the wrappers specialize on; their
values are immaterial. The mass matrix, Jacobian, time derivative `tgradFunc`
and `sys` are attached to the function we build, so type erasure does not drop
them.
"""
function _buildDirectODEFunction(rhsFunc, u0, p_vec, t0;
                                 mass_matrix=nothing, sys=nothing,
                                 jacFunc=nothing, jacProto=nothing, tgradFunc=nothing)
  rhsFunc = _StepRejectingRHS(rhsFunc)
  if !OMBackend.DIRECT_RHS_TYPE_ERASE[]
    local jacKw = jacFunc === nothing ? NamedTuple() : (; jac=jacFunc, jac_prototype=jacProto)
    local tgradKw = tgradFunc === nothing ? NamedTuple() : (; tgrad=tgradFunc)
    return mass_matrix === nothing ?
      ModelingToolkit.ODEFunction{true}(rhsFunc; sys=sys, jacKw..., tgradKw...) :
      ModelingToolkit.ODEFunction{true}(rhsFunc; mass_matrix=mass_matrix, sys=sys, jacKw..., tgradKw...)
  end
  local FW = ModelingToolkit.SciMLBase.FunctionWrapperSpecialize
  #= Multi-variant wrapper (Float64 + ForwardDiff Dual signatures) so autodiff
     solvers stay correct; the Jacobian is never called with Duals, so a single
     variant suffices there. =#
  local wrappedRHS = DiffEqBase.wrapfun_iip(rhsFunc, (u0, u0, p_vec, t0))
  local erasedKw = jacFunc === nothing ? NamedTuple() :
    (; jac = DiffEqBase.wrapfun_jac_iip(jacFunc, (jacProto, u0, p_vec, t0)),
       jac_prototype = jacProto)
  #= Every direct-RHS problem has a tgrad (_buildTimeDerivative): one erased type. =#
  tgradFunc === nothing ||
    (erasedKw = (; erasedKw..., tgrad = DiffEqBase.wrapfun_jac_iip(tgradFunc, (u0, u0, p_vec, t0))))
  return mass_matrix === nothing ?
    ModelingToolkit.ODEFunction{true, FW}(wrappedRHS; sys=sys, erasedKw...) :
    ModelingToolkit.ODEFunction{true, FW}(wrappedRHS; mass_matrix=mass_matrix, sys=sys, erasedKw...)
end

#= Re-initialization per problem (keyed by its reduced system, `prob.f.sys`,
   one per build): parameter vector -> consistent initial state, the vector's
   initialization-defined parameters assigned. See buildDirectRHSProblem. It
   was keyed by the generated RHS, which two models of the same equations
   share (one RuntimeGeneratedFunction per code): the last build's answered
   for both. =#
const DAE_REINIT = IdDict{Any, Function}()

"""
    buildDirectRHSProblem(reducedSystem, finalInitialValues, pars, tspan, callbacks; ...)

Build an ODEProblem by extracting the RHS function directly from the reduced MTK
system's symbolic equations, bypassing MTK's ODEProblem constructor.

The code is compact and index-based, each call computed once (`_statements`),
wrapped in a `RuntimeGeneratedFunction` for world-age safety.

Returns an `ODEProblem` ready for `solve()`. `callbacks` is not specialized on: its type holds the generated
module's closures (a new type per translate), and the method only passes it on; specialized, it compiled
12-14 s again for each translate of MSL BatchPlant_StandardWater.
"""
function buildDirectRHSProblem(reducedSystem, finalInitialValues, pars, tspan, @nospecialize(callbacks);
                               liftedDiscretes=String[],
                               freeParameters=String[],
                               assignedParameters=String[],
                               userPins=String[],
                               discreteVariables=String[],
                               tunableParameters=String[],
                               initRelations=Any[],
                               initClusters=Any[],
                               discreteStarts=Dict{String, Float64}())
  local states = ModelingToolkit.unknowns(reducedSystem)
  local params = ModelingToolkit.parameters(reducedSystem)
  # Use full_equations to inline observed variable definitions.
  # equations() may reference observed variables by name, which would appear
  # as undefined symbols in the generated RHS function. full_equations()
  # substitutes observed definitions, so only states and params remain.
  local eqs = ModelingToolkit.full_equations(reducedSystem)
  local iv = ModelingToolkit.get_iv(reducedSystem)
  local nStates = length(states)
  local nParams = length(params)
  local nEqs = length(eqs)

  @debug "DirectRHS: $(nStates) states, $(nParams) params, $(nEqs) equations"

  # Dump every Symbol/Num touching the post-MTK boundary. See MTKDump for
  # rationale and format.
  dumpBuildDirectRHSInputs(states, params, eqs, finalInitialValues, pars, reducedSystem, callbacks)

  #= Reject structurally imbalanced systems early. MTK's structural_simplify
     occasionally leaves reduced systems where full_equations(sys) != unknowns(sys)
     (observed in Rotational.Friction: 35 full_equations, 36 unknowns). Attempting
     to build an RHS from such a system produces nonsense results and eventually
     crashes with a BoundsError in the mass-matrix DAE initialization path. Fail
     here with a clear diagnostic instead. =#
  if nStates != 0 && nEqs != nStates
    error("DirectRHS: structural imbalance in reduced system: " *
          "$(nEqs) full_equations vs $(nStates) unknowns. " *
          "The model cannot be integrated as a well-posed DAE; " *
          "this is typically a residual issue from MTK structural_simplify.")
  end

  # Resolve parameter values first: _buildStateVector substitutes symbolic
  # parameter references in initial conditions, and an empty system needs
  # only them.
  #= Not refused: a parameter bound to one the initialization computes (assigned or free), which follows it
     (`follow!`, below). From the root's start value its binding may give no finite number: Buildings'
     TableData2DLoadDep scales by 1 / P_nominal, P_nominal = interpolate(PLR, PInt_nominal, 1), PInt_nominal
     (fixed = false) from an external table in an initial equation, 0.0 before. =#
  local followers = last(_dependentParameterNames(pars, union(Set{String}(assignedParameters), Set{String}(freeParameters))))
  local resolvedParams::Dict{String, Float64} =
    _resolveParamValues(pars; used = setdiff(Set{String}(variableName.(params)), followers))
  #= Parameters an initialization equation defines (fixed = false): assigned
     from u at the initial state (in the DAE init solve, at each evaluation).
     A row may read another assigned parameter: evaluating again settles a
     chain. =#
  local paramAssign = _initialParameterAssignments(reducedSystem, states, params, iv;
                                                   assignable = Set{String}(assignedParameters))
  local assignedNames = paramAssign === nothing ? OrderedSet{String}() :
    OrderedSet{String}(variableName(params[k]) for k in last(paramAssign))
  #= Real parameters without a value that no initialization equation assigns
     (FREE_PARAMETERS: fixed = false; the MSL InitSpringConstant's spring.c,
     which a fixed rev.a = 0 determines): unknowns of the DAE init solve. =#
  local freeIdx = Int[k for (k, p) in enumerate(params)
                      if variableName(p) in freeParameters && !(variableName(p) in assignedNames)]
  #= Parameters bound to an assigned or free one (spring.spring.c = spring.c)
     follow it; _buildParamVector resolved them from its start value. =#
  local dependents = _parameterDependents(pars, params,
                                          union(assignedNames, OrderedSet{String}(variableName(params[k]) for k in freeIdx));
                                          resolvedParams=resolvedParams)
  #= A follower of the system without a finite value that no dependent row computes would be 0.0: refused. =#
  local computed = dependents === nothing ? Set{String}() : Set{String}(variableName(params[k]) for k in dependents[2])
  local orphans = String[nm for nm in (variableName(p) for p in params)
                         if nm in followers && !isfinite(get(resolvedParams, nm, NaN)) && !(nm in computed)]
  isempty(orphans) || OMBackend.unsupported("parameters that do not resolve to finite numbers", join(orphans, ", "))
  isempty(setdiff(freeParameters, variableName.(params))) ||
    @debug "DirectRHS: free parameters not among the system's: $(setdiff(freeParameters, variableName.(params)))"
  local unknownParamNames::OrderedSet{String} = union(assignedNames, OrderedSet{String}(variableName(params[k]) for k in freeIdx),
                                  dependents === nothing ? OrderedSet{String}() : dependents[3])
  local follow! = _dependentsWriter(dependents)
  local assignParams! = paramAssign === nothing ? nothing : let (pF, pIdxs) = paramAssign
    (pv, u, t) -> begin
      for _ in 1:length(pIdxs)
        local vals = pF(u, pv, t)
        local changed = false
        for (i, k) in enumerate(pIdxs)
          local v = Float64(vals[i])
          changed |= !isequal(pv[k], v)
          pv[k] = v
        end
        follow! === nothing || follow!(pv)
        changed || break
      end
      nothing
    end
  end

  #= An empty system (0 unknowns after structural_simplify): a dummy 1-element
     state, so the ODE solver does not reject an empty range, with the system
     and its parameter values: its observed variables are the whole result (MSL
     Media Inverse_sine, IdealGasH2O, Utilities' readRealParameterModel), and
     without `sys` no signal could be read from the solution. Its events and
     initial parameter assignments as for any system; a free parameter is an
     unknown of the init solve, which it does not run. =#
  if nStates == 0
    @debug "DirectRHS: empty system (0 unknowns), building trivial dummy problem"
    isempty(freeIdx) || OMBackend.unsupported("free parameters (fixed = false) of a system without states",
                                              join((variableName(params[k]) for k in freeIdx), ", "))
    local emptyRHS = (du, _, _, _) -> (du[1] = 0.0)
    local f0 = ModelingToolkit.ODEFunction{true}(emptyRHS; sys = reducedSystem)
    local p0 = _buildParamVector(params, pars; resolvedParams=resolvedParams)
    #= the initial equations' values without the parameters the initialization assigns (their start values); one
       that cannot be evaluated leaves the start values =#
    local hardValues = try
      first(_collectHardInitializationValues(reducedSystem, finalInitialValues;
                                             resolvedParams = Dict{String, Float64}(k => v for (k, v) in resolvedParams
                                                                                    if !(k in unknownParamNames))))
    catch e
      OMBackend._fallback(e, :emptySystemHardValues; impact = :result)
      nothing
    end
    _setStartValueParameters!(p0, params, finalInitialValues, hardValues, ModelingToolkit.guesses(reducedSystem),
                              resolvedParams; observedEquations = ModelingToolkit.observed(reducedSystem))
    if assignParams! !== nothing
      assignParams!(p0, Float64[], tspan[1])
      DAE_REINIT[reducedSystem] = pv -> (assignParams!(pv, Float64[], tspan[1]); [0.0])
    end
    return ModelingToolkit.ODEProblem{true}(f0, [0.0], tspan, p0;
                                            callback=_extractAndMergeEventCallbacks(reducedSystem, callbacks))
  end

  # 1. Build the RHS function expression from symbolic equations
  local rhs_init = [eq.rhs for eq in eqs]
  #= A model with homotopy(): the simulation's RHS at λ = 1, where the blend
     is the actual expression (the simplified one folds away); only the
     initialization's (`rhsInitFunc`) reads λ. The simplified expression was
     evaluated at every step otherwise (an assert in it stopped a run). =#
  local homotopyIdx::Union{Nothing, Int} = findfirst(p -> variableName(p) == String(HOMOTOPY_LAMBDA), params)
  local rhs_list = homotopyIdx === nothing ? rhs_init :
    let actual = Dict(params[homotopyIdx] => 1.0)
      [Symbolics.substitute(r, actual) for r in rhs_init]
    end
  local f_ip_expr = _buildRHSExpression(rhs_list, states, params, iv)

  # Dump the actual generated RHS expression — see MTKDump.
  dumpRHSExpression(rhs_list, f_ip_expr)

  # 2. Create world-age-safe function via RuntimeGeneratedFunction
  local rhsFunc = _exprToRTGFunction(f_ip_expr)
  local rhsInitFunc = homotopyIdx === nothing ? rhsFunc :
    _exprToRTGFunction(_buildRHSExpression(rhs_init, states, params, iv))

  # 3. Build u0 and parameter vectors in the correct ordering.
  #= The initialization constraints read those as unknowns, not as the values
     resolved from their start values: `x = k` must hold for the solved k. =#
  local initResolved = isempty(unknownParamNames) ? resolvedParams :
    Dict{String, Float64}(k => v for (k, v) in resolvedParams if !(k in unknownParamNames))
  # Extract guesses from the reduced system. These are properly mapped to
  # post-simplification unknowns and provide Modelica start values for variables
  # that splitInitialValues could not map (pre-simplification names do not match).
  local systemGuesses = ModelingToolkit.guesses(reducedSystem)
  #= Two initialization values for one variable are refused, except for a
     discrete's (its fixed start is pre(v) = start). =#
  local valuesMayDiffer = union(Set{String}(discreteVariables), Set{String}(liftedDiscretes))
  local (hardInitialValues, initEqPinKeys) = _collectHardInitializationValues(
    reducedSystem, finalInitialValues; resolvedParams=initResolved, valuesMayDiffer=valuesMayDiffer)
  local observedEquations = ModelingToolkit.observed(reducedSystem)
  local u0 = _buildStateVector(states, finalInitialValues; resolvedParams=resolvedParams,
                                systemGuesses=systemGuesses,
                                hardInitialValues=hardInitialValues,
                                observedEquations=observedEquations)
  local p_vec = _buildParamVector(params, pars; resolvedParams=resolvedParams)
  _setStartValueParameters!(p_vec, params, finalInitialValues, hardInitialValues, systemGuesses, resolvedParams;
                            observedEquations = observedEquations)
  #= the same for other tunable parameter values (DAE_REINIT, below; `r` a `resolvedAt` result) =#
  local startValueParameters! = (pv, r) -> begin
    r === nothing && return nothing
    _setStartValueParameters!(pv, params, finalInitialValues,
                              first(_collectHardInitializationValues(reducedSystem, finalInitialValues;
                                                                     resolvedParams = r.initResolved,
                                                                     valuesMayDiffer = valuesMayDiffer)),
                              systemGuesses, r.resolved; observedEquations = observedEquations)
    nothing
  end
  #= The followers from the roots' start values, as the entry probes and the Jacobian's read them (with free roots
     only, no assignment runs before those). =#
  if follow! !== nothing
    try
      follow!(p_vec)
    catch e
      OMBackend._fallback(e, :followAtEntry)
    end
  end
  #= A discrete's initial row reading a follower without a finite value from the start values: the row is evaluated
     once, here, before the initialization assigns the root. =#
  local unsettled = Set{String}(nm for nm in followers if !isfinite(get(resolvedParams, nm, NaN)))
  _evaluateDiscreteInitialRows!(u0, reducedSystem, states, params, p_vec, Float64(tspan[1]), valuesMayDiffer;
                                unsettled = unsettled)
  #= A run with other tunable parameter values (DAE_REINIT, below). =#
  local (resolvedAt, entryAt, followTunable!) =
    _runEntry(reducedSystem; states, params, pars, finalInitialValues, systemGuesses, resolvedParams,
              unknownParamNames, valuesMayDiffer, observedEquations, uStart = copy(u0), tunableParameters)

  @debug "DirectRHS: u0 has $(count(!iszero, u0))/$(nStates) nonzero, p has $(count(!iszero, p_vec))/$(nParams) nonzero"
  OMBackend.envSwitch("OMBACKEND_INIT_TRACE") &&
    println("[initu0] states ", states, "\n[initu0] hard starts ", finalInitialValues, "\n[initu0] guesses ", systemGuesses,
            "\n[initu0] initialization equations ", ModelingToolkit.initialization_equations(reducedSystem),
            "\n[initu0] u0 ", u0)

  #= Symbolic sparse Jacobian; nothing when not differentiable. Built after
     u0/p_vec so the generated function can be probed once: an unresolved
     symbolic derivative surfaces only when the function runs, not at build. =#
  #= With the numeric partials: a call without a derivative annotation is differentiated in
     its own arguments. Without them the solver finite-differenced the states, by their
     magnitude, past a flow function's regularization (Buildings' Airflow.Multizone
     powerLaw05 around dp = 0 at pressures of 1e5 Pa: 47,225 steps for 36). =#
  #= `u` the start state (u0 is the solved one later) =#
  local (symJac, jacProto) = let u = u0
    withNumericPartials(() -> _buildSparseJacobian(rhs_list, states, params, iv, u, p_vec, tspan[1]))
  end
  local jacFunc = symJac === nothing ? nothing : _finiteJacobian(symJac, rhsFunc)
  local tgradFunc = let u = u0
    withNumericPartials(() -> _buildTimeDerivative(rhs_list, states, params, iv, rhsFunc, u, p_vec, tspan[1]))
  end

  # 4. Extract event callbacks from the reduced system and merge with custom callbacks.
  #    Our structural_simplify wrapper uses split=false, so the compiled event
  #    callbacks expect a flat parameter vector matching our p_vec format.
  local allCallbacks = _extractAndMergeEventCallbacks(reducedSystem, callbacks)
  #= The callback is stored UN-collapsed; the erasure happens at SOLVE time
     (simulateIMTK), in a settled world, so the FunctionWrappers it builds dispatch
     correctly to RGF-backed MTK callbacks (build-time collapse captured a stale world
     -> wrong events). The solve-time collapse also yields the model-independent erased
     type whose `solve` is baked into the image. =#

  # 5. Construct ODEProblem, handling mass matrix for DAE systems.
  #    Attach reducedSystem via sys= so callbacks can look up state/parameter
  #    names from integrator.f.sys (used by getStatesAsSymbols/getParametersAsSymbols).
  local massMatrix = ModelingToolkit.calculate_massmatrix(reducedSystem)
  local problem
  #= A pure ODE with free parameters, with derivative initial equations, or
     with ones whose value is not a number (`y = 2*x`), needs the init solve
     too: M = I. Without it they were left out (u0 the start values). =#
  if massMatrix isa LinearAlgebra.UniformScaling && isempty(freeIdx) &&
     isempty(first(_observedDerivativeInitEquations(reducedSystem, states; resolvedParams=initResolved))) &&
     !_hasSolvedInitializationRows(reducedSystem; resolvedParams=initResolved)
    @debug "DirectRHS: pure ODE (identity mass matrix)"
    local f = _buildDirectODEFunction(rhsFunc, u0, p_vec, tspan[1];
                                      sys=reducedSystem, jacFunc=jacFunc, jacProto=jacProto,
                                      tgradFunc=tgradFunc)
    assignParams! === nothing || assignParams!(p_vec, u0, tspan[1])
    #= Other tunable parameter values may change the start values and the
       parameters the initialization assigns. =#
    DAE_REINIT[reducedSystem] = pv -> begin
      followTunable!(pv)
      local r = resolvedAt(pv)
      startValueParameters!(pv, r)
      local u = entryAt(r)
      assignParams! === nothing || assignParams!(pv, u, tspan[1])
      u
    end
    problem = ModelingToolkit.ODEProblem{true}(f, u0, tspan, p_vec; callback=allCallbacks)
  else
    @debug "DirectRHS: DAE with mass matrix"
    #= The initialization at the start time (it evaluated at 0 for any start time:
       Buildings' DerivativeCheck examples from -1 initialized to the values at 0). =#
    local t0 = Float64(tspan[1])
    local mm = massMatrix isa LinearAlgebra.UniformScaling ?
      Matrix{Float64}(LinearAlgebra.I, nStates, nStates) : collect(massMatrix)
    #= A sparse Jacobian prototype needs a sparse mass matrix, otherwise the
       solver's W = M - gamma*J assembly densifies or mismatches. =#
    local mmForF = jacFunc === nothing ? mm : Symbolics.SparseArrays.sparse(mm)
    local f = _buildDirectODEFunction(rhsFunc, u0, p_vec, tspan[1];
                                      mass_matrix=mmForF, sys=reducedSystem,
                                      jacFunc=jacFunc, jacProto=jacProto, tgradFunc=tgradFunc)
    #= Pinned indices: vars whose u0 came from a fixed=true Modelica init eq
       (after splitInitialValues). The DAE init solver must NOT modify these,
       otherwise an algebraic var pinned by `start=1, fixed=true` (e.g.
       sd1.s_rel = 1) gets overwritten by the alg residual that depends on
       free vars (e.g. m1.s, m2.s) — collapsing to a different consistent
       root than the user requested. =#
    #= Hard initialization values also cover literal `x ~ v` initialization
       equations; those are user-requested constraints exactly like fixed=true
       starts and must survive the free phases of the init solve. The sidecar
       only knows splitInitialValues-level keys, so the literal init-eq keys
       are unioned in here. Lifted-discrete states are excluded everywhere:
       the discrete clusters set them at the start (their start bodies), and pinning
       them couples Newton to relation-kink defining rows it cannot satisfy. =#
    local discreteNames = OrderedSet{String}(liftedDiscretes)
    #= A state's start that is no fixed value is not held where an initialization equation of an observed variable
       reads the state: that equation determines it (MSL R134a2 with p and h its volumes' states: `volume1.medium.T =
       300` read h, held at the medium's default start, and the solve moved the fixed p instead). =#
    local readByObservedInit = _statesReadByObservedInitialization(reducedSystem, states)
    local pinnedKeyStrSet = OrderedSet{String}(
      k for k in union(setdiff(explicitPinnedInitialValueKeys(reducedSystem, hardInitialValues), readByObservedInit),
                       initEqPinKeys)
      if !(k in discreteNames))
    local pinnedIdx = Int[i for (i, st) in enumerate(states)
                          if variableName(st) in pinnedKeyStrSet]
    #= Discrete latches with literal init values: kept out of the Newton
       phases (their defining rows are relation cliffs) but re-imposed in the
       final constrained polish. =#
    local discretePinnedIdx = Int[i for (i, st) in enumerate(states)
                                  if variableName(st) in discreteNames && variableName(st) in initEqPinKeys]
    local derivativeInitTargets = _derivativeInitializationTargets(
      reducedSystem, states; resolvedParams=initResolved)
    local eqLabels = ModelingToolkit.equations(reducedSystem)
    #= Signal-valued initialization equations become extra residual rows of
       the init solve. Validate the generated evaluator once on the entry
       guesses; a throwing or non-finite evaluator must not poison Newton. =#
    local symInit = _symbolicInitializationResiduals(reducedSystem, states, params,
                                                     ModelingToolkit.get_iv(reducedSystem), mm;
                                                     resolvedParams=initResolved,
                                                     excludeNames=union(discreteNames, assignedNames))
    #= The residual rows for parameter values `pv` (a re-initialization for
       other tunable parameter values evaluates them at those). =#
    local symRowsAt = symInit === nothing ? nothing : let (gF, dIdxs, mmS) = symInit
      pv -> (du, u) -> begin
        local g = gF(u, pv, t0)
        Float64[dIdxs[i] == 0 ? Float64(g[i]) : du[dIdxs[i]] - mmS[i] * Float64(g[i])
                for i in 1:length(dIdxs)]
      end
    end
    #= Literal derivative targets on algebraic unknowns (a zero mass-matrix
       row): the init solve's derivative targets need a differential state, and
       dropped them. The MSL AIMC_Initialize's `der(aimc.idq_sr) = zeros(2)`, its
       steady state, on currents index reduction left algebraic. Their time
       derivatives come from the differentiated algebraic rows. =#
    local algIdx = Int[i for i in 1:size(mm, 1) if mm[i, i] == 0]
    local difIdx = Int[i for i in 1:size(mm, 1) if mm[i, i] != 0]
    local algDerTargets = Pair{Int, Float64}[t for t in derivativeInitTargets
                                             if 1 <= t.first <= size(mm, 1) && mm[t.first, t.first] == 0]
    #= Literal derivative targets on observed variables (not unknowns): the
       MSL FundamentalWave AIMC_Initialize's der(aimc.airGap.V_msr.re) = 0.
       der(w) = ∇w · u̇ + ∂w/∂t, u̇ the unknowns' derivatives (the algebraic
       ones as above). =#
    local obsDer = LinearAlgebra.isdiag(mm) ?
      _observedDerivativeTargets(reducedSystem, states, params, ModelingToolkit.get_iv(reducedSystem);
                                 resolvedParams=initResolved) : nothing
    #= ż_a with the symbolic Jacobian only (finite differences of finite
       differences are too noisy for the solve's tolerance, and n^2 RHS calls
       per iteration), and a diagonal mass matrix (row i the equation of
       unknown i). =#
    local needAlg = !isempty(algDerTargets) ||
      (obsDer !== nothing && any(j -> j <= obsDer[4] && mm[j, j] == 0, obsDer[3]))
    #= They were left out with a warning (MSL Fluid MomentumBalanceFittings,
       HeatExchangerSimulation, which then failed at the simulation anyway). =#
    needAlg && (jacFunc === nothing || !LinearAlgebra.isdiag(mm)) &&
      OMBackend.unsupported("derivative initial equations on algebraic or observed variables without a symbolic Jacobian or with a non-diagonal mass matrix",
                            length(algDerTargets))
    local ftAlg = needAlg ? _explicitTimeDerivative(rhs_list[algIdx], states, params, iv) : nothing
    local derRowsAt = (isempty(algDerTargets) && obsDer === nothing) ? nothing : let
      local pos = Dict(i => k for (k, i) in enumerate(algIdx))
      local tPos = Int[pos[t.first] for t in algDerTargets]
      local tVal = Float64[t.second for t in algDerTargets]
      pv -> begin
        local J = needAlg ? copy(jacProto) : nothing
        local nz = obsDer === nothing ? Float64[] : zeros(length(obsDer[2]))
        (du, u) -> begin
          local zdot = needAlg ?
            _algebraicDerivatives!(J, rhsFunc, jacFunc, ftAlg, mm, algIdx, difIdx, u, du, pv, t0) : Float64[]
          local rows = Float64[zdot[k] - v for (k, v) in zip(tPos, tVal)]
          obsDer === nothing && return rows
          local (nzF, I, Jc, n, tgts) = obsDer
          local udot = Float64[du[i] / (mm[i, i] == 0 ? 1.0 : mm[i, i]) for i in 1:n]
          needAlg && (udot[algIdx] = zdot)
          nzF(nz, u, pv, t0)
          local obsRows = -tgts
          for k in eachindex(I)
            obsRows[I[k]] += nz[k] * (Jc[k] <= n ? udot[Jc[k]] : 1.0)
          end
          vcat(rows, obsRows)
        end
      end
    end
    #= The init solve's RHS assigns the initialization-defined parameters
       first. Their f may assert where the model's own equations only guard
       (the MSL selectBranch asserts a regular loop position): at a trial point
       (the entry guesses, a line-search step, a finite difference) that is a
       non-finite residual the solve rejects, not a failed build. =#
    local initRhs = assignParams! === nothing ? rhsInitFunc : (du, u, p, t) -> begin
      try
        assignParams!(p, u, t)
      catch e
        OMBackend._fallback(e, :buildDirectRHSProblem_5)
        fill!(du, NaN)
        return nothing
      end
      rhsInitFunc(du, u, p, t)
    end
    local probeRows = let u = u0
      rowsAt -> try
        local duProbe = similar(u)
        initRhs(duProbe, u, p_vec, t0)
        all(isfinite, rowsAt(p_vec)(duProbe, u))
      catch _e
        OMBackend._fallback(_e, :buildDirectRHSProblem_6, impact = :result)
        false
      end
    end
    #= The kinds of rows are probed apart: a part that fails at the entry guesses is left out on its own. =#
    local parts = Any[]
    for (label, rowsAt) in (("symbolic initialization", symRowsAt), ("derivative", derRowsAt))
      rowsAt === nothing && continue
      #= A part not finite at the entry guesses was left out with a warning
         (MSL AIMC_withLosses, which then failed anyway). =#
      probeRows(rowsAt) || OMBackend.unsupported("$(label) initial-equation rows not finite at the entry guesses", label)
      push!(parts, rowsAt)
    end
    local residualsAt = isempty(parts) ? nothing : length(parts) == 1 ? parts[1] :
      pv -> (local fs = [r(pv) for r in parts]; (du, u) -> reduce(vcat, [f(du, u) for f in fs]))
    local extraResiduals = residualsAt === nothing ? nothing : residualsAt(p_vec)
    local initDiscretes = _initialDiscreteClusters(initClusters, reducedSystem, discreteStarts)
    local keptIdx = vcat(pinnedIdx, discretePinnedIdx)
    #= The relations' literal values select the branches the initialization
       holds for (MLS 8.6). Codegen takes them from the start attributes; at the
       entry point they come from the start state's observed values, which the
       initialization keeps where it can (the MSL V6 cylinder: `x > 0.933` with
       x = 1 - s_rel/L was true from s_rel's start 0, while the crank's
       kinematics puts x below it; the solve held the other branch's quartic far
       outside its range). Non-finite values keep the compiled literal. =#
    local initRels = _initialRelationLiterals(reducedSystem, params, initRelations)
    initRels === nothing || initRels.eval!(p_vec, u0, t0; finiteOnly = true)
    local uEntry = copy(u0)
    local firstErr = nothing
    #= each unknown's rank in the model's order (the start values' order): an underdetermined
       initialization fixes the first states (DAEInitSolve, phase 1b) =#
    local declared = Dict{String, Int}()
    for (k, pair) in enumerate(finalInitialValues)
      local name::Union{Nothing, String} = variableName(pair.first)
      name === nothing || get!(declared, name, k)
    end
    local stateOrder::Vector{Int} = Int[get(declared, variableName(st), typemax(Int)) for st in states]
    #= The arguments every initialization solve below shares. The states each row of the initialization's right-hand
       side reads group the solve's finite differences (_fdInitResidualJacobian); not with initialization-defined
       parameters (assignParams!), which read states too. =#
    local initKw = (; t0 = t0, sparsity = jacProto, stateOrder = stateOrder, pinned = pinnedIdx, eqLabels = eqLabels,
                    discrete_pinned = discretePinnedIdx,
                    jacobianStructure = assignParams! === nothing ? _readStructure(rhs_init, states) : nothing)
    local solveFree = (u, pv) -> _solveDAEInitializationFree!(u, initRhs, pv, mm, freeIdx, follow!; initKw...,
                                                              derivative_targets = derivativeInitTargets,
                                                              extra_residuals = extraResiduals)
    #= A model with homotopy(): from its simplified expressions to the actual ones. =#
    local refreshRelations! = initRels === nothing ? nothing :
      (uh, pvh) -> initRels.eval!(pvh, uh, t0; finiteOnly = true)
    local solveInit = homotopyIdx === nothing ? solveFree :
      (u, pv) -> _homotopyContinuation(solveFree, u, pv, homotopyIdx; refresh! = refreshRelations!)
    u0 = try
      solveInit(u0, p_vec)
    catch e
      OMBackend._fallback(e, :buildDirectRHSProblem_7, impact = :result)
      #= The relations at the failed solve's last point: where one differs, the
         initialization is solved again from the entry with it (the event
         iteration of the initialization, before a solution exists). =#
      local retried = initRels !== nothing && initRels.eval!(p_vec, u0, t0; finiteOnly = true) ?
        try
          solveInit(copy(uEntry), p_vec)
        catch e2
          OMBackend._fallback(e2, :buildDirectRHSProblem_8, impact = :result)
          nothing
        end : nothing
      if retried !== nothing
        retried
      else
        #= With discrete clusters the initialization is tried again from their start values. =#
        initDiscretes === nothing && rethrow()
        firstErr = e
        copy(uEntry)
      end
    end
    #= At the solved state, at the solve's time (the start time). =#
    assignParams! === nothing || assignParams!(p_vec, u0, t0)
    #= The relations' literals at the solved state; solved again until they settle. =#
    local useExtra = extraResiduals !== nothing
    #= The derivative targets of the solve in progress: a run with other
       tunable values sets its own (DAE_REINIT); its settles re-solved with
       the compiled ones (`der(x) = p` with a relation that flips: x = 2, omc 5). =#
    local targetsNow = Ref(derivativeInitTargets)
    local resolveWith = (u, pv, ok) -> begin
      local kept = u[keptIdx]
      local un = _solveDAEInitializationFree!(u, initRhs, pv, mm, freeIdx, follow!; initKw...,
                                              derivative_targets = targetsNow[],
                                              extra_residuals = useExtra ? residualsAt(pv) : nothing,
                                              converged = ok)
      #= A solve that relaxed the fixed starts is not a settled initialization. =#
      isapprox(un[keptIdx], kept; rtol = 1e-8, atol = 1e-10) || (ok[] = false)
      assignParams! === nothing || assignParams!(pv, un, t0)
      un
    end
    #= The differential states other than the clusters' members. =#
    local diffKept = Int[i for i in 1:size(mm, 1) if mm[i, i] != 0 &&
                         !(initDiscretes !== nothing && any(c -> i in c.memberIndex, initDiscretes.clusters))]
    #= The start path of the clusters solves from the entry: through the
       continuation too (it took the actual expressions' root, -0.347 for
       CubicRoot with an ideal diode beside it). =#
    local startSolve = homotopyIdx === nothing ? resolveWith :
      (u, pv, ok) -> _homotopyContinuation((a, b) -> resolveWith(a, b, Ref(true)), u, pv, homotopyIdx;
                                           refresh! = refreshRelations!, finalSolve = (a, b) -> resolveWith(a, b, ok))
    local (uSettled, settled) = _settleInitialDiscretes!(resolveWith, u0, uEntry, p_vec, initDiscretes, diffKept; t0 = t0,
                                                         startSolve = startSolve)
    firstErr === nothing || settled || throw(firstErr)
    u0 = uSettled
    u0 = _settleInitialRelations!(resolveWith, u0, p_vec, initRels; t0 = t0)
    #= A user's fixed value (a fixed start, a literal initial equation) the
       initialization moved: its phase that frees every variable found a root
       only without it (`x(start = 1, fixed = true)` with an initial equation
       that wants another x: x = 0.48, `v(fixed = true)` with `v = xa^2 + 1`:
       v = 1). OpenModelica refuses such a model. =#
    local userPinIdx::Vector{Int} = Int[]
    if !isempty(userPins)
      local userPinSet = Set{String}(userPins)
      #= A pin whose value reads a parameter the initialization computes (free,
         assigned by an initial equation, or bound to one of those) entered with
         that parameter's start, a placeholder: not the user's value. =#
      local pinValues::Dict{String, Any} = Dict{String, Any}()
      for (key, value) in Iterators.flatten(((p.first => p.second for p in finalInitialValues),
                                             (eq.lhs => eq.rhs for eq in ModelingToolkit.initialization_equations(reducedSystem))))
        local name::Union{Nothing, String} = variableName(key)
        name === nothing || (pinValues[name] = value)
      end
      local readsComputed = name -> begin
        local val = get(pinValues, name, nothing)
        val === nothing && return false
        local vars = try
          Symbolics.get_variables(Symbolics.unwrap(val))
        catch e
          OMBackend._fallback(e, :userPinReads)
          return true
        end
        any(v -> variableName(v) in unknownParamNames, vars)
      end
      append!(userPinIdx, (i for i in pinnedIdx if (local nm::Union{Nothing, String} = variableName(states[i]); nm in userPinSet) &&
                                                  !readsComputed(nm)))
    end
    local checkUserPins = (u, uIn) -> begin
      local moved = Int[i for i in userPinIdx if !isapprox(u[i], uIn[i]; rtol = 1e-8, atol = 1e-10)]
      isempty(moved) ||
        OMBackend.unsupported("fixed start values or initial equations that the initialization cannot hold",
                              join(("$(states[i]) = $(u[i]) (fixed $(uIn[i]))" for i in first(moved, 5)), ", "))
    end
    checkUserPins(u0, uEntry)
    problem = ModelingToolkit.ODEProblem{true}(f, u0, tspan, p_vec; callback=allCallbacks)
    #= The same initialization for other parameter values (tunable parameters,
       OMBackend.withTunableParameters): a run with changed parameters needs
       the consistent initial state for them, not the one solved here. It
       starts from this one, which is close for nearby values. =#
    local u0Solved = copy(u0)
    local obsTargets = last(_observedDerivativeInitEquations(reducedSystem, states; resolvedParams=initResolved))
    DAE_REINIT[reducedSystem] = pv -> begin
      followTunable!(pv)
      local r = resolvedAt(pv)
      startValueParameters!(pv, r)
      #= The entries the values change (a fixed start p, `x = p`) start from
         their new entry values, the others from this solution. =#
      local entry = entryAt(r)
      local u = copy(u0Solved)
      for i in eachindex(u)
        entry[i] != uEntry[i] && (u[i] = entry[i])
      end
      #= The derivative targets read them too (`der(x) = p` kept x for p = 2).
         Those on algebraic or observed variables are inside the residual
         functions built above: a change there is refused. =#
      local targets::Vector{Pair{Int, Float64}} = r === nothing ? derivativeInitTargets :
        _derivativeInitializationTargets(reducedSystem, states; resolvedParams=r.initResolved)
      if r !== nothing
        (Pair{Int, Float64}[t for t in targets if 1 <= t.first <= size(mm, 1) && mm[t.first, t.first] == 0] == algDerTargets &&
         last(_observedDerivativeInitEquations(reducedSystem, states; resolvedParams=r.initResolved)) == obsTargets) ||
          OMBackend.unsupported("other tunable parameter values in a derivative initial equation on an algebraic or observed variable",
                                join(r.changed, ", "))
      end
      targetsNow[] = targets
      try
        local solveRun = (uu, pp) -> _solveDAEInitializationFree!(uu, initRhs, pp, mm, freeIdx, follow!; initKw...,
                                         derivative_targets = targets,
                                         extra_residuals = useExtra ? residualsAt(pp) : nothing,
                                         warm = homotopyIdx === nothing)
        #= A model with homotopy(): the continuation from the run's entry, as
           OpenModelica's `-override` run does; warm from this solution it kept
           the compiled run's root (x = 1.879 for s = -2, OpenModelica -1.532). =#
        u = homotopyIdx === nothing ? solveRun(u, pv) :
          _homotopyContinuation(solveRun, copy(entry), pv, homotopyIdx; refresh! = refreshRelations!)
        assignParams! === nothing || assignParams!(pv, u, t0)
        u = first(_settleInitialDiscretes!(resolveWith, u, u, pv, initDiscretes, diffKept; startPath = false, t0 = t0))
        u = _settleInitialRelations!(resolveWith, u, pv, initRels; t0 = t0)
      finally
        targetsNow[] = derivativeInitTargets
      end
      #= OpenModelica fails such a run (`-override`), as it refuses such a model. =#
      checkUserPins(u, entry)
      u
    end
  end

  @debug "DirectRHS: problem constructed successfully"
  return problem
end

"""
The initialization of a model with homotopy() (MLS 3.7.4.4), as
OpenModelica's default for such a model: solved at λ = 0 (the simplified
expressions), then from each solution at λ = 1/3, 2/3 and 1 (the actual
ones), λ the parameter `pv[k]`. `refresh!(u, pv)` sets the relations'
literals at each step's solution: kept at the entry's, the limiters of
MSL SignalGenerator's op-amps stayed linear and the path returned to the
unstable equilibrium (OpenModelica: saturated, -15 V). The direct solve
from `u` when a step throws; λ is 1 afterwards either way.
"""
function _homotopyContinuation(solve, u, pv, k::Int; refresh! = nothing, finalSolve = solve)
  local uh = copy(u)
  local pvBefore = copy(pv)
  try
    for λ in (0.0, 1 / 3, 2 / 3)
      pv[k] = λ
      uh = solve(uh, pv)
      refresh! === nothing || refresh!(uh, pv)
    end
  catch e
    OMBackend._fallback(e, :homotopyContinuation, impact = :result)
    @warn "DirectRHS: the homotopy continuation failed; the initialization starts from the actual expressions" exception = e
    uh = copy(u)
    #= The relations' literals and free parameters as before the steps. =#
    copyto!(pv, pvBefore)
  finally
    pv[k] = 1.0
  end
  return finalSolve(uh, pv)
end

"""
Initialization equations of discretes that read the signals (an observed variable, another
state): the init solve leaves the discretes out, and only the rows with a literal or a
parameter value were pinned (_collectHardInitializationValues); the others were dropped.
Buildings' PartialConvertTime, `k = integer(modTimAux/lenWea) + 1; tNext = k*lenWea`:
tNext stayed 0, the weather file's time a year ahead. Evaluated on the entry state at t0,
again until none changes (tNext reads k).
"""
function _evaluateDiscreteInitialRows!(u0::Vector{Float64}, reducedSystem, states, params, p_vec::Vector{Float64},
                                       t0::Float64, discreteNames::AbstractSet{String};
                                       unsettled::AbstractSet{String} = Set{String}())::Vector{Float64}
  local stateIdx::Dict{String, Int} = Dict{String, Int}(variableName(st) => i for (i, st) in enumerate(states))
  local idxs = Int[]
  local exprs = Any[]
  for eq in ModelingToolkit.initialization_equations(reducedSystem)
    local key::Union{Nothing, String} = variableName(eq.lhs)
    local i = get(stateIdx, key, nothing)
    (i !== nothing && key in discreteNames) || continue
    _literalNumericValue(eq.rhs) === nothing || continue
    push!(idxs, i)
    push!(exprs, eq.rhs)
  end
  isempty(exprs) && return u0
  local iv = ModelingToolkit.get_iv(reducedSystem)
  local keep = _inlineObservedRows!(exprs, reducedSystem, states, params, iv)
  isempty(keep) && return u0
  if !isempty(unsettled)
    local reads = String[nm for r in keep for nm in (variableName(v) for v in Symbolics.get_variables(exprs[r]))
                         if nm in unsettled]
    isempty(reads) || OMBackend.unsupported("a discrete's initial equation reading a parameter the initialization computes",
                                            join(unique(reads), ", "))
  end
  local rows = try
    _exprToRTGFunction(Symbolics.build_function(exprs[keep], states, params, iv; expression = Val{true})[1])
  catch e
    OMBackend._fallback(e, :discreteInitialRows; impact = :result)
    return u0
  end
  for _ in 1:(length(keep) + 1)
    local values = Base.invokelatest(rows, u0, p_vec, t0)
    local changed = false
    for (j, r) in enumerate(keep)
      local v = Float64(values[j])
      (isfinite(v) && u0[idxs[r]] != v) || continue
      u0[idxs[r]] = v
      changed = true
    end
    changed || break
  end
  return u0
end

"""
Returns `(values, constraintKeys)`. `values` seeds u0; `constraintKeys`
names the literal initialization-equation LHS variables: user-requested
constraints that must stay pinned through the free phases of the init
solve regardless of what splitInitialValues demoted to guesses.
"""
function _collectHardInitializationValues(reducedSystem, finalInitialValues;
                                          resolvedParams::Union{Dict{String,Float64},Nothing}=nothing,
                                          valuesMayDiffer::Union{AbstractSet{String},Nothing}=nothing)
  local values = Dict{Any, Float64}()
  local constraintKeys = OrderedSet{String}()
  for pair in finalInitialValues
    local val = _tryToFloat64(pair.second; resolvedParams=resolvedParams)
    val === nothing && continue
    values[pair.first] = val
  end
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  #= Two of them that give one variable different values (an initial
     algorithm's x := 2 and `initial equation y = 3` with y = x): the last one
     was taken without a word; OpenModelica refuses the inconsistent system.
     Checked when `valuesMayDiffer` is given, but not for the names in it. =#
  local equationValues = Dict{String, Float64}()
  for eq in initEqs
    ModelingToolkit.isdifferential(eq.lhs) && continue
    #= A residual `0 ~ f(...)` gives no variable a value (MSL 4 SMPM_ResistiveBraking: two for
       its free parameters idq_sr, read as two values of a variable named 0.0). =#
    _literalNumericValue(eq.lhs) === nothing || continue
    local rhsVal = _literalNumericValue(eq.rhs)
    if rhsVal === nothing
      rhsVal = _tryToFloat64(eq.rhs; resolvedParams=resolvedParams)
    end
    rhsVal === nothing && continue
    local key::Union{Nothing, String} = variableName(eq.lhs)
    #= An expression on the left (`x + y = 1`) is solved, it gives no variable a value. =#
    key === nothing && continue
    local earlier = get(equationValues, key, nothing)
    (valuesMayDiffer === nothing || earlier === nothing || key in valuesMayDiffer ||
     isapprox(earlier, rhsVal; rtol = 1e-10, atol = 1e-12)) ||
      OMBackend.unsupported("initialization equations that give a variable two values",
                            "$(key) = $(earlier) and $(rhsVal)")
    equationValues[key] = rhsVal
    values[eq.lhs] = rhsVal
    push!(constraintKeys, key)
  end
  return (values, constraintKeys)
end


"""
What a run with other tunable parameter values needs (DAE_REINIT,
OMBackend.withTunableParameters; OpenModelica's `-override`), as
`(resolvedAt, entryAt, followTunable!)`:
- `followTunable!(pv)` sets the parameters bound to tunable ones
  (`q = 2 * p`, an MTK parameter whose value the run does not set) from
  their bindings. Stale, a relation-when read q's compiled value.
- `resolvedAt(pv)` is nothing when no parameter the entry state reads
  changed, else `(resolved, initResolved, changed)`: the parameter values
  as the build resolved them, with the run's. Only the parameters the
  symbolic start values, guesses and initialization equations read, and
  those their bindings read, are resolved again (all 140 of the MSL
  DoublePendulum's took 0.2 s a run).
- `entryAt(r)` is the entry state for them, evaluated as the build's
  (`uStart`): `x(start = p, fixed = true)` and `initial equation x = p`
  kept x(0) = 1 for p = 2. The parameters the initialization computes keep
  their start values.
"""
function _runEntry(reducedSystem; states, params, pars, finalInitialValues, systemGuesses, resolvedParams,
                   unknownParamNames, valuesMayDiffer, observedEquations, uStart, tunableParameters)
  local paramNames::Vector{String} = String[variableName(p) for p in params]
  local tunableSet = Set{String}(tunableParameters)
  local roots = OrderedSet{String}(nm for nm in paramNames
                                   if !(nm in unknownParamNames) &&
                                      OMBackend.isTunableParameter(nm, tunableSet))
  local followTunable! = something(_dependentsWriter(isempty(roots) ? nothing :
                                                      _parameterDependents(pars, params, roots; resolvedParams=resolvedParams)),
                                   _ -> nothing)
  local parsByName::Dict{String, Any} = Dict{String, Any}(variableName(k) => v for (k, v) in pars)
  local entryParams = _entryParameters(Iterators.flatten(((p.second for p in finalInitialValues),
                                                          (eq.rhs for eq in ModelingToolkit.initialization_equations(reducedSystem)),
                                                          (last(p) for p in systemGuesses))), parsByName)
  #= The run sets values; a bound parameter's comes from its binding (above). =#
  local valueIdx = Pair{String, Int}[nm => k for (k, nm) in enumerate(paramNames)
                                     if nm in entryParams && !(nm in unknownParamNames) &&
                                        _tryToFloat64(get(parsByName, nm, nothing)) !== nothing]
  local entryPars::Vector{Tuple{Any, Any, String}} = Tuple{Any, Any, String}[(k, v, variableName(k)) for (k, v) in pars if variableName(k) in entryParams]
  #= Those the initialization computes and their followers (unknownParamNames) are not refused, as in
     buildDirectRHSProblem. =#
  local used = Set{String}(nm for nm in paramNames if !(nm in unknownParamNames))
  local resolvedAt = pv -> begin
    local changed = Dict{String, Float64}(nm => Float64(pv[k]) for (nm, k) in valueIdx
                                          if Float64(pv[k]) != get(resolvedParams, nm, nothing))
    isempty(changed) && return nothing
    local parsAt = Dict{Any, Any}(k => get(changed, nm, v) for (k, v, nm) in entryPars)
    local resolved = merge(resolvedParams, _resolveParamValues(parsAt; used = used))
    local initResolved = isempty(unknownParamNames) ? resolved :
      Dict{String, Float64}(k => v for (k, v) in resolved if !(k in unknownParamNames))
    (resolved = resolved, initResolved = initResolved, changed = sort!(collect(keys(changed))))
  end
  local observedIndex::Dict{String, Vector{Int}} = _observedEquationsByVariable(observedEquations)
  local entryAt = r -> r === nothing ? copy(uStart) :
    _buildStateVector(states, finalInitialValues; resolvedParams=r.resolved, systemGuesses=systemGuesses,
                      hardInitialValues=first(_collectHardInitializationValues(reducedSystem, finalInitialValues;
                                                                               resolvedParams=r.initResolved,
                                                                               valuesMayDiffer=valuesMayDiffer)),
                      observedEquations=observedEquations, observedIndex=observedIndex)
  return (resolvedAt, entryAt, followTunable!)
end

"""
`pv -> nothing` writing the dependents' values into `pv`, for a
`_parameterDependents` result; nothing for nothing.
"""
function _dependentsWriter(dependents)
  dependents === nothing && return nothing
  local (dF, dIdxs) = dependents
  return pv -> begin
    local vals = dF(pv)
    for (i, k) in enumerate(dIdxs)
      pv[k] = Float64(vals[i])
    end
    nothing
  end
end

"""
The parameters `values` read that are in `parsByName`, and those their
bindings read. A value whose variables cannot be listed makes every
parameter one (the entry is then evaluated again for any change).
"""
function _entryParameters(values, parsByName::AbstractDict{String})::OrderedSet{String}
  local out = OrderedSet{String}()
  local pending = Any[v for v in values if _tryToFloat64(v) === nothing]
  while !isempty(pending)
    local vars = try
      Symbolics.get_variables(Symbolics.unwrap(pop!(pending)))
    catch e
      OMBackend._fallback(e, :entryParameters, impact = :result)
      return OrderedSet{String}(keys(parsByName))
    end
    for x in vars
      local nm::Union{Nothing, String} = variableName(x)
      (nm === nothing || nm in out || !haskey(parsByName, nm)) && continue
      push!(out, nm)
      push!(pending, parsByName[nm])
    end
  end
  return out
end

"""
    _statesReadByObservedInitialization(reducedSystem, states) -> Set{String}

The states (by name) the initialization equations of observed variables read through the observed definitions
(followed through other observed variables): the initialization solves them, so their starts are not held.
"""
function _statesReadByObservedInitialization(reducedSystem, states)::Set{String}
  local definitions::Dict{String, Any} = Dict{String, Any}(variableName(o.lhs) => o.rhs for o in ModelingToolkit.observed(reducedSystem))
  local stateNames::Set{String} = Set{String}(variableName(st) for st in states)
  local out = Set{String}()
  local seen = Set{String}()
  local pending::Vector{String} = String[]
  for eq in ModelingToolkit.initialization_equations(reducedSystem)
    local name::Union{Nothing, String} = variableName(eq.lhs)
    haskey(definitions, name) && push!(pending, name)
  end
  while !isempty(pending)
    local name = pop!(pending)
    name in seen && continue
    push!(seen, name)
    for v in Symbolics.get_variables(definitions[name])
      local k::Union{Nothing, String} = variableName(v)
      k === nothing && continue
      k in stateNames ? push!(out, k) : (haskey(definitions, k) && push!(pending, k))
    end
  end
  return out
end

"""
Whether an initialization equation needs a solve: one that is not a start
value `x = v`, a variable of the system and a number (a derivative row,
`y = 2*x`, `2*x = 4`).
"""
function _hasSolvedInitializationRows(reducedSystem; resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)::Bool
  local observedNames::Set{String} = Set{String}(variableName(o.lhs) for o in ModelingToolkit.observed(reducedSystem))
  local variables::Set{String} = union(observedNames, Set{String}(variableName(v) for v in Iterators.flatten((ModelingToolkit.unknowns(reducedSystem),
                                                                                               ModelingToolkit.parameters(reducedSystem)))))
  #= A number for an observed variable is solved for too: it is no state's start (MSL R134a2 with p and h its
     volumes' states: `volume1.medium.T = 300` left h at the medium's default, 420000 for 426130). =#
  return any(ModelingToolkit.initialization_equations(reducedSystem)) do eq
    local name::Union{Nothing, String} = variableName(eq.lhs)
    name === nothing || !(name in variables) || name in observedNames ||
      _tryToFloat64(eq.rhs; resolvedParams=resolvedParams) === nothing
  end
end

function _literalNumericValue(val)
  local raw = val
  raw = raw isa Symbolics.Num ? Symbolics.unwrap(raw) : raw
  raw isa Number && return Float64(raw)
  raw = Symbolics.value(raw)
  raw = raw isa Symbolics.Num ? Symbolics.unwrap(raw) : raw
  return raw isa Number ? Float64(raw) : nothing
end


function _derivativeInitializationTargets(reducedSystem, states;
                                          resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  local stateStrToIdx::Dict{String, Int} = Dict{String, Int}(variableName(st) => i for (i, st) in enumerate(states))
  local targets = Pair{Int, Float64}[]
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  for eq in initEqs
    local lhs = Symbolics.unwrap(eq.lhs)
    (SymbolicUtils.iscall(lhs) && SymbolicUtils.operation(lhs) isa Symbolics.Differential) || continue
    _requireFirstOrder(lhs, eq)
    #= The argument itself, not a suffix of the string: D() can hold an expression (no variable's name). =#
    local matchedIdx::Union{Nothing, Int} = get(stateStrToIdx, variableName(SymbolicUtils.arguments(lhs)[1]), nothing)
    matchedIdx === nothing && continue
    local target = _tryToFloat64(eq.rhs; resolvedParams=resolvedParams)
    target === nothing && continue
    push!(targets, matchedIdx => target)
  end
  return targets
end


"""
Initialization equations with a signal-valued RHS (references unknowns or
observed variables). Literal / parameter-resolvable rows are pinned via
_collectHardInitializationValues and _derivativeInitializationTargets;
the rows collected here become extra residual rows of the DAE init solve,
so user initial equations like `x = signal` and `der(x) = signal` hold at
t0. Returns `(gFunc, derIdxs, mmScales)` where `gFunc(u, p, t)` evaluates
the row expressions, `derIdxs[i] == 0` marks an algebraic row with residual
`g[i]`, and `derIdxs[i] > 0` marks a derivative row with residual
`du[derIdxs[i]] - mmScales[i] * g[i]`. Returns nothing when no such rows
exist or they cannot be reduced to states/params.
"""
function _symbolicInitializationResiduals(reducedSystem, states, params, iv, mm;
                                          resolvedParams::Union{Dict{String,Float64},Nothing}=nothing,
                                          excludeNames::AbstractSet{String}=OrderedSet{String}())
  OMBackend.envSwitch("OMBACKEND_INIT_SYMBOLIC_EQS") || return nothing
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  isempty(initEqs) && return nothing
  local stateStrToIdx::OrderedDict{String, Int} = OrderedDict{String, Int}(variableName(st) => i for (i, st) in enumerate(states))
  local exprs = Any[]
  local derIdxs = Int[]
  local mmScales = Float64[]
  #= A derivative a row reads (`der(x) = der(y)`) by its equation: left in, the
     row did not reduce to states and was dropped (x(0) = 0, OpenModelica 1). =#
  #= Filled on first use; a Ref, so the closure does not box it. =#
  local systemEqs::Base.RefValue{Union{Nothing, Vector{Symbolics.Equation}}} = Base.RefValue{Union{Nothing, Vector{Symbolics.Equation}}}(nothing)
  local withDerivatives = e -> begin
    _hasDerivative(Symbolics.unwrap(e)) || return e
    systemEqs[] === nothing && (systemEqs[] = ModelingToolkit.full_equations(reducedSystem))
    #= An observed variable's definition inside D() (`D(2y)`): 2 D(y) first. =#
    local ex = try
      Symbolics.expand_derivatives(e)
    catch err
      OMBackend._fallback(err, :initExpandDerivatives; impact = :result)
      e
    end
    local r = substituteDerivatives(ex, systemEqs[])
    r === nothing ? ex : r
  end
  for eq in initEqs
    local lhsName::Union{Nothing, String} = variableName(eq.lhs)
    if ModelingToolkit.isdifferential(eq.lhs)
      _requireFirstOrder(Symbolics.unwrap(eq.lhs), eq)
      #= Literal derivative rows are handled as derivative_targets. =#
      _tryToFloat64(eq.rhs; resolvedParams=resolvedParams) === nothing || continue
      local matchedIdx::Union{Nothing, Int} = get(stateStrToIdx, variableName(SymbolicUtils.arguments(Symbolics.unwrap(eq.lhs))[1]), nothing)
      #= der() of an observed variable (its definition inside D()) or of an
         algebraic unknown: a row of its own, the derivatives expanded and
         substituted (it was skipped without a word: `der(v) = x - 1` with
         v = 2y left x(0) = 0, OpenModelica -1). One that does not reduce is
         reported below. =#
      if matchedIdx === nothing || iszero(mm[matchedIdx, matchedIdx])
        push!(exprs, withDerivatives(eq.lhs - eq.rhs))
        push!(derIdxs, 0)
        push!(mmScales, 1.0)
        continue
      end
      push!(exprs, withDerivatives(eq.rhs))
      push!(derIdxs, matchedIdx)
      push!(mmScales, Float64(mm[matchedIdx, matchedIdx]))
    else
      #= Lifted-discrete rows belong to the t0 initialize affects; an assigned
         parameter's row assigns it (assignParams!). =#
      lhsName in excludeNames && continue
      #= Literal algebraic rows are pinned hard values, but only a state can
         be pinned: a literal row on an observed variable (an acceleration-
         zero condition, for example) must be enforced as a residual row. =#
      local rhsVal = _literalNumericValue(eq.rhs)
      rhsVal === nothing && (rhsVal = _tryToFloat64(eq.rhs; resolvedParams=resolvedParams))
      if rhsVal !== nothing && haskey(stateStrToIdx, lhsName)
        continue
      end
      push!(exprs, withDerivatives(eq.lhs - eq.rhs))
      push!(derIdxs, 0)
      push!(mmScales, 1.0)
    end
  end
  isempty(exprs) && return nothing
  local keep = _inlineObservedRows!(exprs, reducedSystem, states, params, iv)
  #= An initialization equation left out gives a wrong initial state: refused
     (a derivative of an algebraic unknown, `der(x) = der(z)`; the MSL
     ControlledTanks' pre(reset) row, which does not validate either). =#
  length(keep) < length(exprs) &&
    OMBackend.unsupported("initialization equations that do not reduce to the states and parameters",
                          join((string(exprs[i]) for i in setdiff(eachindex(exprs), keep)), "; "))
  isempty(keep) && return nothing
  #= In place: a reassigned `exprs` is boxed by the generator above. =#
  keepat!(exprs, keep)
  keepat!(derIdxs, keep)
  keepat!(mmScales, keep)
  #= With CSE, as the RHS: the rows have the observed equations substituted,
     which a multibody model (MSL fullRobot: 119 unknowns, 1809 observed
     equations) expands to millions of terms as a tree; Julia never finishes
     lowering such a function. =#
  local gFunc = try
    _exprToRTGFunction(_vectorFunctionCode(exprs, states, params, iv))
  catch e
    OMBackend._fallback(e, :_symbolicInitializationResiduals_2, impact = :result)
    @debug "DirectRHS: could not build symbolic initialization residuals" exception = e
    return nothing
  end
  return (gFunc, derIdxs, mmScales)
end

"""
Inline observed definitions into `exprs` on demand so only states, params
and the iv remain; the observed list is topologically ordered, so bounded
repeated substitution terminates. Returns the indices of the rows that
reduced to those (a row still reading der() inside an observed does not).
"""
function _inlineObservedRows!(exprs, reducedSystem, states, params, iv)::Vector{Int}
  local obsEqs = ModelingToolkit.observed(reducedSystem)
  local obsByStr::OrderedDict{String, Any} = OrderedDict{String, Any}(variableName(o.lhs) => o.rhs for o in obsEqs)
  local allowed::OrderedSet{String} = OrderedSet{String}(variableName(st) for st in states)
  for p in params
    push!(allowed, variableName(p))
  end
  push!(allowed, variableName(iv))
  for i in 1:length(exprs)
    for _ in 1:(length(obsEqs) + 1)
      local pending = OrderedDict{Any, Any}()
      for v in Symbolics.get_variables(exprs[i])
        local vs::Union{Nothing, String} = variableName(v)
        (vs === nothing || vs in allowed) && continue
        local definition = get(obsByStr, vs, nothing)
        definition === nothing || (pending[v] = definition)
      end
      isempty(pending) && break
      exprs[i] = Symbolics.substitute(exprs[i], pending)
    end
  end
  return Int[i for (i, ex) in enumerate(exprs)
             if all(v -> variableName(v) in allowed, Symbolics.get_variables(ex))]
end

"""
Initialization equations `p = f(...)` for a parameter p without a value
(fixed = false; the MSL analytic loop joints' positiveBranch, the branch of
the loop's solution that the initial positions select). No unknown of the
init solve is p: as a residual row the solve can only meet it by moving u
to where f is p's default, relaxing fixed starts (or not at all, for a
Boolean f). The init solve assigns p = f at each evaluation instead, and p
keeps its value at the initial state. Returns `(pFunc, pIdxs)`, where
`pFunc(u, p, t)` evaluates the values of `p[pIdxs]`, or nothing. A row whose
f reads its own p stays a residual row.
"""
function _initialParameterAssignments(reducedSystem, states, params, iv; assignable::AbstractSet{String})
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  local paramIdx::Dict{String, Int} = Dict{String, Int}(variableName(p) => i for (i, p) in enumerate(params))
  local exprs = Any[]
  local pIdxs = Int[]
  for eq in initEqs
    #= Only a parameter without a value (ASSIGNED_PARAMETERS): a bound or
       tunable one on the left is a residual row. =#
    local name::Union{Nothing, String} = variableName(eq.lhs)
    name in assignable || continue
    local k::Int = get(paramIdx, name, 0)
    k == 0 && continue
    push!(exprs, eq.rhs)
    push!(pIdxs, k)
  end
  isempty(exprs) && return nothing
  local keep = _inlineObservedRows!(exprs, reducedSystem, states, params, iv)
  filter!(keep) do i
    local own::Union{Nothing, String} = variableName(params[pIdxs[i]])
    !any(v -> variableName(v) == own, Symbolics.get_variables(exprs[i]))
  end
  isempty(keep) && return nothing
  local pFunc = try
    _exprToRTGFunction(_vectorFunctionCode(exprs[keep], states, params, iv))
  catch e
    OMBackend._fallback(e, :_initialParameterAssignments_2, impact = :result)
    @debug "DirectRHS: could not build the initial parameter assignments" exception = e
    return nothing
  end
  return (pFunc, pIdxs[keep])
end


"""
    _dependentParameterNames(pars, roots) -> (valByName, deps)

The bindings of `pars` by name (unwrapped), and the names of those whose binding reads one of `roots`, directly or
through other such parameters.
"""
function _dependentParameterNames(pars, roots::AbstractSet{String})::Tuple{OrderedDict{String, Any}, OrderedSet{String}}
  local valByName = OrderedDict{String, Any}()
  for (k, v) in pars
    valByName[variableName(k)] = v isa Symbolics.Num ? Symbolics.unwrap(v) : v
  end
  local deps = OrderedSet{String}()
  isempty(roots) && return (valByName, deps)
  local reads = Dict{String, Vector{String}}(
    name => (v isa Number ? String[] :
             String[nm for nm in (variableName(x) for x in Symbolics.get_variables(v)) if nm !== nothing])
    for (name, v) in valByName)
  local grew = true
  while grew
    grew = false
    for name in keys(valByName)
      (name in deps || name in roots) && continue
      any(x -> x in roots || x in deps, reads[name]) || continue
      push!(deps, name)
      grew = true
    end
  end
  return (valByName, deps)
end

"""
Parameters whose binding reads `roots` (directly or through other such
parameters): `spring.spring.c = spring.c` for the free spring.c of the MSL
InitSpringConstant. _buildParamVector resolved them from the roots' start
values (or left them at 0.0 where those give no finite number); a root the
initialization changes must carry them along. Returns
`(depFunc, depIdxs, depNames)` with `depFunc(p)` the values of `p[depIdxs]`
from the roots in `p` and `depNames` every dependent (in `params` or not),
or nothing. A dependent that still reads a name outside `params` after
substitution is left out.
"""
function _parameterDependents(pars, params, roots::AbstractSet{String};
                              resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  isempty(roots) && return nothing
  local (valByName, deps) = _dependentParameterNames(pars, roots)
  isempty(deps) && return nothing
  local paramIdx::Dict{String, Int} = Dict{String, Int}(variableName(p) => i for (i, p) in enumerate(params))
  #= Each dependent in terms of the roots and the parameters that stay: other
     dependents substituted by their bindings (bounded, bindings are acyclic),
     names outside `params` by their resolved values. =#
  local byVar = Dict{Any, Any}()
  for (k, _) in pars
    local nm::Union{Nothing, String} = variableName(k)
    local uk = k isa Symbolics.Num ? Symbolics.unwrap(k) : k
    if nm in deps
      byVar[uk] = valByName[nm]
    elseif !haskey(paramIdx, nm) && resolvedParams !== nothing && haskey(resolvedParams, nm)
      byVar[uk] = resolvedParams[nm]
    end
  end
  local depIdxs = Int[]
  local exprs = Any[]
  for d in deps
    local k = get(paramIdx, d, 0)
    k == 0 && continue
    local ex = valByName[d]
    for _ in 1:(length(deps) + 1)
      local next = Symbolics.substitute(ex, byVar)
      isequal(next, ex) && break
      ex = next
    end
    if !all(v -> haskey(paramIdx, variableName(v)), Symbolics.get_variables(ex))
      @debug "DirectRHS: dependent parameter $(d) reads a name outside the parameters; left at its value"
      continue
    end
    push!(depIdxs, k)
    push!(exprs, ex)
  end
  isempty(depIdxs) && return nothing
  local depFunc = try
    local fExpr = Symbolics.build_function(exprs, params; expression = Val{true})
    local fn = _exprToRTGFunction(fExpr[1])
    #= Probed once: a failing binding must not break every init evaluation. =#
    fn(ones(length(params)))
    fn
  catch e
    #= The dependents then keep their compiled values (a free parameter's,
       a tunable run's): a result, not only speed. =#
    OMBackend._fallback(e, :_parameterDependents, impact = :result)
    @debug "DirectRHS: could not build the dependent parameters" exception = e
    return nothing
  end
  return (depFunc, depIdxs, deps)
end

"""
The literal derivative initial equations `der(w) = c` whose w is not an
unknown: `(ws, cs)`.
"""
function _observedDerivativeInitEquations(reducedSystem, states;
                                          resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  local exprs = Any[]
  local tgts = Float64[]
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  local stateStrs::Set{String} = Set{String}(variableName(st) for st in states)
  for eq in initEqs
    local lhs = Symbolics.unwrap(eq.lhs)
    (SymbolicUtils.iscall(lhs) && SymbolicUtils.operation(lhs) isa Symbolics.Differential) || continue
    _requireFirstOrder(lhs, eq)
    local w = SymbolicUtils.arguments(lhs)[1]
    variableName(w) in stateStrs && continue
    local c = _tryToFloat64(eq.rhs; resolvedParams=resolvedParams)
    c === nothing && continue
    push!(exprs, w)
    push!(tgts, c)
  end
  return (exprs, tgts)
end

"""
Literal derivative initial equations `der(w) = c` on an observed w (not an
unknown; those are derivative targets): w inlined to the unknowns, its
gradient w.r.t. the unknowns and the independent variable (explicit time)
by the DAG differentiation, compiled as the nonzeros. Returns
`(nzFunc!, rows, cols, n, targets)`: row k's der(w) is
Σ nz * (col <= n ? u̇[col] : 1). Nothing when there are none or they
cannot be reduced or differentiated.
"""
function _observedDerivativeTargets(reducedSystem, states, params, iv;
                                    resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  local (exprs, tgts) = _observedDerivativeInitEquations(reducedSystem, states; resolvedParams=resolvedParams)
  isempty(exprs) && return nothing
  local keep = _inlineObservedRows!(exprs, reducedSystem, states, params, iv)
  length(keep) < length(exprs) &&
    @warn "DirectRHS: $(length(exprs) - length(keep)) derivative initial equations on observed variables not reduced to the unknowns; left out"
  isempty(keep) && return nothing
  exprs = exprs[keep]
  tgts = tgts[keep]
  try
    local Jw = _dagSparseJacobian(exprs, vcat(collect(states), [iv]))
    local (I, J, _) = Symbolics.SparseArrays.findnz(Jw)
    local nzSym = collect(Symbolics.SparseArrays.nonzeros(Jw))
    return (_exprToRTGFunction(_inPlaceFunctionCode(nzSym, states, params, iv)), I, J, length(states), tgts)
  catch e
    OMBackend._fallback(e, :_observedDerivativeTargets, impact = :result)
    @warn "DirectRHS: derivative initial equations on observed variables not differentiated; left out" exception = e
    return nothing
  end
end

"""
The RHS's explicit time derivative ∂F/∂t (states and parameters fixed),
the tgrad of the problem: by the DAG differentiation when every row has a
derivative rule and it evaluates finite at the entry, else by a central
difference (as the solver's own). Rosenbrock methods need it in each step;
their finite difference in t has a step growing with t, and its error in
the MSL SMEE machines' 50 Hz sources (~0.2 V/s at t = 2.8) set a floor
the algebraic step control chased until maxiters (SMEE_DOL stopped at
2.835 s after 1e6 steps).
"""
function _buildTimeDerivative(rhs_list, states, params, iv, rhsFunc, u0, p_vec, t0)
  #= Kill switch OMBACKEND_TGRAD=false: no tgrad (the solver differences in t itself). =#
  OMBackend.envSwitch("OMBACKEND_TGRAD") || return nothing
  local tg = _explicitTimeDerivative(rhs_list, states, params, iv)
  if tg !== nothing
    #= At the entry guesses (before the initialization): only a row the RHS
       evaluates finite may not come out non-finite. =#
    local ok = try
      local dT = similar(u0)
      local du = similar(u0)
      Base.invokelatest(tg, dT, u0, p_vec, t0)
      rhsFunc(du, u0, p_vec, t0)
      all(i -> isfinite(dT[i]) || !isfinite(du[i]), eachindex(dT))
    catch e
      OMBackend._fallback(e, :_buildTimeDerivative)
      false
    end
    ok && return tg
    @debug "DirectRHS: the symbolic time derivative does not evaluate at the entry; a finite difference instead"
  else
    @debug "DirectRHS: no symbolic time derivative; a finite difference instead"
  end
  return (dT, u, p, t) -> begin
    local h = cbrt(eps(Float64)) * max(1.0, abs(t))
    local f2 = similar(dT)
    rhsFunc(dT, u, p, t + h)
    rhsFunc(f2, u, p, t - h)
    @. dT = (dT - f2) / (2h)
    nothing
  end
end

"""
The time derivative of rows that do not read t.
"""
_zeroTimeDerivative(dT, _, _, _) = (fill!(dT, 0); nothing)

"""
∂F/∂t of the rows `exprs` (explicit time) by the DAG differentiation, as an
in-place `f!(out, u, p, t)`; nothing when a row has no derivative rule (a
time table).
"""
function _explicitTimeDerivative(exprs, states, params, iv)
  try
    #= The states as variables (x(t) would otherwise be a function of t), only t's column. =#
    local n = length(states)
    local Jt = _dagSparseJacobian(exprs, vcat(collect(states), [iv]); columns = BitSet((n + 1,)))
    Symbolics.SparseArrays.nnz(Jt) == 0 && return _zeroTimeDerivative
    local col = Any[Jt[i, n + 1] for i in 1:length(exprs)]
    return _exprToRTGFunction(_inPlaceFunctionCode(col, states, params, iv))
  catch e
    OMBackend._fallback(e, :_explicitTimeDerivative)
    @debug "DirectRHS: explicit time derivative not symbolic; a finite difference instead" exception = e
    return nothing
  end
end

"""
The time derivatives of the algebraic unknowns (zero mass-matrix rows of a
diagonal mass matrix) at (u, p, t): differentiating the algebraic rows
0 = F_a(u, t) gives J_aa ż_a = -(J_ad u̇_d + ∂F_a/∂t), with u̇_d = F_d / m_d
from `du` = F(u). J from the symbolic sparse Jacobian (kept sparse, written
into `J`), ∂F_a/∂t from `ft!` or, without it (or when it throws or is not
finite), by a second-order one-sided difference (a time switch at t sees
its right limit there). The raw RHS with p
fixed: parameters are constant in time. A singular J_aa takes the
least-squares solution; NaN if anything throws.
"""
function _algebraicDerivatives!(J, rhs, jac, ft!, mm, algIdx, difIdx, u, du, p, t)
  try
    jac(J, u, p, t)
    local Ft = Vector{Float64}(undef, length(algIdx))
    local symbolic = ft! !== nothing && try
      ft!(Ft, u, p, t)
      all(isfinite, Ft)
    catch e
      OMBackend._fallback(e, :_algebraicDerivatives!_1)
      false
    end
    if !symbolic
      local h = cbrt(eps(Float64)) * max(1.0, abs(t))
      local d1 = similar(du)
      local d2 = similar(du)
      rhs(d1, u, p, t + h)
      rhs(d2, u, p, t + 2h)
      for (k, i) in enumerate(algIdx)
        Ft[k] = (-3 * du[i] + 4 * d1[i] - d2[i]) / (2h)
      end
    end
    local udot_d = Float64[du[i] / mm[i, i] for i in difIdx]
    local b = J[algIdx, difIdx] * udot_d .+ Ft
    local Jaa = J[algIdx, algIdx]
    local F = LinearAlgebra.lu(Jaa; check = false)
    return LinearAlgebra.issuccess(F) ? -(F \ b) : -(LinearAlgebra.qr(Matrix(Jaa), LinearAlgebra.ColumnNorm()) \ b)
  catch e
    OMBackend._fallback(e, :_algebraicDerivatives!_2)
    return fill(NaN, length(algIdx))
  end
end

"""
The literal values of the if-equation relations at an initial state:
`eval!(pv, u, t)` writes 1.0/0.0 into their ifCond parameters and returns
whether one changed. From the codegen's entries (the ifCond parameter's name,
a Symbol; observed names, crossing functions, observed -> Bool); an entry whose
ifCond is not a parameter is left out, and when the crossing functions cannot be observed
there are none. Nothing when none remain.
"""
function _initialRelationLiterals(reducedSystem, params, entries)
  isempty(entries) && return nothing
  local paramIdx::Dict{String, Int} = Dict{String, Int}(variableName(p) => i for (i, p) in enumerate(params))
  local kept = Any[]
  local zcs = Any[]
  for (sym, names, fns, lit) in entries
    local k::Int = get(paramIdx, String(sym::Symbol), 0)
    k == 0 && continue
    push!(kept, (k, names, length(zcs) + 1, length(fns), lit))
    append!(zcs, fns)
  end
  isempty(kept) && return nothing
  local f = try
    _buildObservedFunction(reducedSystem, zcs)
  catch e
    OMBackend._fallback(e, :_initialRelationLiterals, impact = :result)
    @debug "DirectRHS: relation literals not observable; the initialization keeps the compiled ifConds" exception = e
    return nothing
  end
  local eval! = (pv, u, t; finiteOnly::Bool = false) -> begin
    #= The observed function and the literals come from the model's eval:
       called in the latest world (a re-initialization can run in an older). =#
    local vals = Base.invokelatest(f, u, pv, t)
    local changed = false
    for (k, names, off, n, lit) in kept
      local nt = NamedTuple{Tuple(names)}(Tuple(Float64(vals[off + i - 1]) for i in 1:n))
      finiteOnly && !all(isfinite, values(nt)) && continue
      local v = Base.invokelatest(lit, nt) ? 1.0 : 0.0
      changed |= pv[k] != v
      pv[k] = v
    end
    changed
  end
  return (eval! = eval!, idxs = Int[k for (k, _...) in kept])
end

"""
The discrete clusters at initialization, for `_settleInitialDiscretes!`:
the codegen's clusters (instances of their own) bound to the reduced
system (the problem does not exist yet), their members' start values
(index => value, those that evaluate) and per cluster the start values its
pre() reads take (MLS 8.6: pre(v) = v.start). Nothing when there are none
or they cannot be observed.
"""
function _initialDiscreteClusters(clusters, reducedSystem, startOf::AbstractDict{String, Float64})
  isempty(clusters) && return nothing
  local starts = Pair{Int, Float64}[]
  local preStarts = Vector{Union{Nothing, Float64}}[]
  try
    for c in clusters
      _bindToSystem!(c, reducedSystem)
      for (n, k) in zip(c.names, c.memberIndex)
        k == 0 || !haskey(startOf, n) || push!(starts, k => startOf[n])
      end
      push!(preStarts, Union{Nothing, Float64}[get(startOf, variableName(r), nothing)
                                               for r in c.reads[(c.nOperands + 1):(c.nOperands + c.nPre)]])
    end
  catch e
    OMBackend._fallback(e, :_initialDiscreteClusters, impact = :result)
    @debug "DirectRHS: discrete clusters not observable at initialization; not settled" exception = e
    return nothing
  end
  return (clusters = clusters, starts = starts, preStarts = preStarts)
end

"""
The members whose cluster body, at state u (relations literal, MLS 8.5;
pre() the start values, else the values in u; initial() true), gives
another value than u holds: index => value. Local buffers: a
re-initialization may run while another one does.
"""
function _initialDiscreteChanges(dc, u, pv, t0::Float64 = 0.0)
  local point = (u = u, p = pv, t = t0)
  local changes = Pair{Int, Float64}[]
  for (c, preStart) in zip(dc.clusters, dc.preStarts)
    local v = Base.invokelatest(c.values, u, pv, t0)
    local zs = similar(c.zs)
    Base.invokelatest(c.crossings!, zs, u, pv, t0)
    local rel = Bool[_tieLiteral(zs, k, c.strict[k]) for k in eachindex(c.rel)]
    local pre = [something(s, x) for (s, x) in zip(preStart, _preValues(c, v))]
    local vals = _callBody(c.body, point, _operands(c, v), pre, rel, copy(rel), true)
    vals === nothing && continue
    for (i, k) in enumerate(c.memberIndex)
      (k == 0 || u[k] == vals[i]) && continue
      push!(changes, k => Float64(vals[i]))
    end
  end
  return changes
end

"""
Initial fixpoint of the discrete clusters' mixed systems, as OpenModelica
solves them (MLS 8.6: a discrete equation outside a when holds at the
initial solution, its relations at their literal values, pre() at the
start values). The initial algorithm set the members from their
equations at the continuous start values before the solve (an ideal
diode's `off = s < 0` at s = 0: conducting); with a fixed inductor
current or capacitor voltage that entry can make the solve fail (MSL
HBridge_RL: 340 kA) or reach another fixpoint of the mixed system
(MultiPhase Rectifier: every diode conducting, 5.8e6 V).
When an entry member differs from its start value (`startPath`), from the
entry with the members at their start values: solved, the members take
their bodies' values at the solution, solved again until they stay.
Otherwise, or when that does not settle, from the first solution the same
way. A result is taken only if the differential states `kept` stay where
the solve it started from had them (OpenModelica keeps states without an
initial equation at their start: a diode with a free capacitor voltage
must not move it to reach the tie s = 0); else, and on a cycle, a pass
limit, a throw or a failed solve, the first solution stands and the event
iteration at the start settles the members as before.
Returns `(u, settled)`.
"""
function _settleInitialDiscretes!(resolve, u0, uEntry, pv, dc, kept::Vector{Int};
                                  startPath::Bool = true, maxPasses::Int = 10, startSolve = resolve, t0::Float64 = 0.0)
  dc === nothing && return (u0, false)
  local trace = OMBackend.envSwitch("OMBACKEND_INIT_TRACE")
  local pvFirst = copy(pv)
  local memberIdx = unique!(Int[k for c in dc.clusters for k in c.memberIndex if k != 0])
  local keptAt = (u, ref) -> isapprox(u[kept], ref[kept]; rtol = 1e-6, atol = 1e-9)
  #= From a solution `u` of the solve that started at `ref`. =#
  local iterate = function (u, ref)
    local changes = _initialDiscreteChanges(dc, u, pv, t0)
    local seen = Set{Vector{Float64}}()
    for _ in 1:maxPasses
      trace && println("[initdiscretes] members to change: ", changes)
      isempty(changes) && return u
      for (k, v) in changes
        u[k] = v
      end
      local key = u[memberIdx]
      key in seen && return nothing
      push!(seen, key)
      local ok = Ref(true)
      local un = resolve(copy(u), pv, ok)
      (ok[] && keptAt(un, ref)) || return nothing
      u = un
      changes = _initialDiscreteChanges(dc, u, pv, t0)
    end
    return nothing
  end
  local attempt = function (f)
    try
      return f()
    catch e
      OMBackend._fallback(e, :_settleInitialDiscretes!, impact = :result)
      @debug "DirectRHS: the discrete clusters did not settle at initialization" exception = e
      return nothing
    end
  end
  if startPath && any(kv -> uEntry[kv.first] != kv.second, dc.starts)
    local settled = attempt() do
      local u = copy(uEntry)
      for (k, v) in dc.starts
        u[k] = v
      end
      local ok = Ref(true)
      local un = startSolve(copy(u), pv, ok)
      trace && println("[initdiscretes] from the start values: ", ok[] ? "solved" : "not solved",
                       ", states kept: ", keptAt(un, u))
      (ok[] && keptAt(un, u)) ? iterate(un, u) : nothing
    end
    settled === nothing || return (settled, true)
    copyto!(pv, pvFirst)
  end
  local settled = attempt(() -> iterate(copy(u0), u0))
  settled === nothing || return (settled, true)
  trace && println("[initdiscretes] not settled; the first solution stands")
  copyto!(pv, pvFirst)
  return (u0, false)
end

"""
Initial event iteration for the if-equation relations: solved with their
entry values, the relations take their literal values at the solution
and, while one changes, the initialization is solved again (from the last
solution) for them. A cycle, a pass limit, a throw or a solve that does
not converge keeps the first solution and the entry parameters (MSL
EngineV6_analytic: the gas force's `v_rel < 0` was false at the entry,
the steady-state filter settled on the wrong torque).
"""
function _settleInitialRelations!(resolve, u0, pv, rels; maxPasses::Int = 5, t0::Float64 = 0.0)
  rels === nothing && return u0
  local pvFirst = copy(pv)
  local uFirst = copy(u0)
  local seen = Set{Vector{Float64}}([pv[rels.idxs]])
  local u = u0
  local err = nothing
  for pass in 1:(maxPasses + 1)
    try
      rels.eval!(pv, u, t0) || return u
      pass > maxPasses && break
      local key = pv[rels.idxs]
      key in seen && break
      push!(seen, key)
      local ok = Ref(true)
      local un = resolve(copy(u), pv, ok)
      ok[] || break
      u = un
    catch e
      OMBackend._fallback(e, :_settleInitialRelations!, impact = :result)
      err = e
      break
    end
  end
  @debug "DirectRHS: the relations did not settle at initialization; kept the entry branches" exception = err
  copyto!(pv, pvFirst)
  return uFirst
end

"""
The DAE init solve with the free parameters p[freeIdx] as unknowns: they
are appended to u as algebraic unknowns (zero mass-matrix rows whose
residuals are identically zero), so each phase may move them like a free
algebraic variable; `follow!(p)` updates the parameters bound to them.
Returns the states; p[freeIdx] keeps the solved values. The right-hand
side's structures (`sparsity`, `jacobianStructure`) are the states' alone:
not passed on with free parameters.
"""
function _solveDAEInitializationFree!(u0, rhs, pv, mm, freeIdx::Vector{Int}, follow!;
                                      extra_residuals=nothing, sparsity=nothing, jacobianStructure=nothing, kwargs...)
  isempty(freeIdx) && return _solveDAEInitialization!(u0, rhs, pv, mm; extra_residuals=extra_residuals, sparsity=sparsity,
                                                      jacobianStructure=jacobianStructure, kwargs...)
  local n = length(u0)
  local nq = length(freeIdx)
  local setFree! = (p, u) -> begin
    for (j, k) in enumerate(freeIdx)
      p[k] = u[n + j]
    end
    follow! === nothing || follow!(p)
    nothing
  end
  #= Copies, not views: the generated functions would compile again for
     SubArray arguments. =#
  local uN = similar(u0)
  local duN = similar(u0)
  local rhsExt = (du, u, p, t) -> begin
    setFree!(p, u)
    copyto!(uN, 1, u, 1, n)
    rhs(duN, uN, p, t)
    copyto!(du, 1, duN, 1, n)
    fill!(view(du, (n + 1):(n + nq)), 0.0)
    nothing
  end
  local extraExt = extra_residuals === nothing ? nothing : (du, u) -> begin
    copyto!(uN, 1, u, 1, n)
    copyto!(duN, 1, du, 1, n)
    extra_residuals(duN, uN)
  end
  local mmExt = zeros(eltype(mm), n + nq, n + nq)
  mmExt[1:n, 1:n] .= mm
  local uExt = _solveDAEInitialization!(vcat(u0, pv[freeIdx]), rhsExt, pv, mmExt;
                                        extra_residuals=extraExt, kwargs...)
  setFree!(pv, uExt)
  return uExt[1:n]
end

"""
    _buildRHSExpression(rhs_list, states, params, iv)

Build the in-place RHS function expression (`_inPlaceFunctionCode`).
Applies CSE (Common Subexpression Elimination) when available to decompose
deeply nested expressions into flat sequential assignments, which compile
much faster through LLVM.
"""
function _buildRHSExpression(rhs_list, states, params, iv)
  # Try with CSE first for better compilation performance
  try
    return _hoistExtractorCalls!(_inPlaceFunctionCode(rhs_list, states, params, iv))
  catch e
    OMBackend._fallback(e, :_buildRHSExpression)
    @warn "DirectRHS: CSE failed, using direct generation" exception=(e, catch_backtrace())
  end
  # Fallback without CSE
  local result = Symbolics.build_function(rhs_list, states, params, iv;
                                           expression=Val{true})
  return _demoteWideNumericLiterals!(result[2])
end

"""
    _buildSparseJacobian(rhs_list, states, params, iv, u0, p_vec, t0)

Build an in-place sparse symbolic Jacobian for the RHS so implicit solvers do
not finite-difference one RHS column per state every step. The generated
function is probed once at `(u0, p_vec, t0)`: an unresolved symbolic
derivative (opaque external call) passes build_function silently and only
throws when the function runs. The Jacobian is `_dagSparseJacobian`'s; where
that has no derivative for an array construct, Symbolics' sparsejacobian is
tried when no RHS equation's tree exceeds `DIRECT_JAC_TREE_NODE_LIMIT` nodes.
Returns `(jacFunc, jacPrototype)`, or `(nothing, nothing)` when generation is
disabled, no Jacobian is found, or the probe fails.
"""
function _buildSparseJacobian(rhs_list, states, params, iv, u0, p_vec, t0)
  OMBackend.DIRECT_JAC_GENERATION[] || return (nothing, nothing)
  try
    local jacSym = try
      _dagSparseJacobian(rhs_list, states)
    catch e
      e isa _NoDagDerivative || rethrow()
      if !e.retry
        @debug "DirectRHS: no derivative for $(e.what); solver will finite-difference"
        return (nothing, nothing)
      end
      #= Symbolics differentiates the trees: bounded by their size. =#
      if any(ex -> _exprLargerThan(ex, OMBackend.DIRECT_JAC_TREE_NODE_LIMIT[]), rhs_list)
        @debug "DirectRHS: no DAG derivative ($(e.what)) and an RHS equation has more than $(OMBackend.DIRECT_JAC_TREE_NODE_LIMIT[]) tree nodes; solver will finite-difference"
        return (nothing, nothing)
      end
      Symbolics.sparsejacobian(rhs_list, states)
    end
    #= The nonzeros as a vector: build_function applies no CSE to a sparse
       matrix (MSL Engine1b_analytic's 12 nonzeros: over 50 million Expr
       nodes and 10 GB; as a vector 14,123 nodes). The solver's Jacobian has
       the prototype's structure, so they are its nzval. =#
    local nzSym::AbstractVector = collect(Symbolics.SparseArrays.nonzeros(jacSym))
    local nzFuncs::Vector{Tuple{UnitRange{Int}, Function}} = _nonzeroFunctions(nzSym, states, params, iv)
    local jacProto::Symbolics.SparseArrays.SparseMatrixCSC{Float64, Int} = similar(jacSym, Float64)
    jacProto.nzval .= 0.0
    local nnz0::Int = length(nzSym)
    #= The generated code writes by position, without bounds checks. =#
    local jacFunc::Function = if length(nzFuncs) == 1
      local nzFunc::Function = nzFuncs[1][2]
      (J, u, p, t) -> begin
        local nz = Symbolics.SparseArrays.nonzeros(J)
        length(nz) == nnz0 || throw(DimensionMismatch("Jacobian with $(length(nz)) stored entries, not $(nnz0)"))
        nzFunc(nz, u, p, t)
        nothing
      end
    else
      (J, u, p, t) -> begin
        local nz = Symbolics.SparseArrays.nonzeros(J)
        length(nz) == nnz0 || throw(DimensionMismatch("Jacobian with $(length(nz)) stored entries, not $(nnz0)"))
        for part::Tuple{UnitRange{Int}, Function} in nzFuncs
          part[2](view(nz, part[1]), u, p, t)
        end
        nothing
      end
    end
    local probe::Symbolics.SparseArrays.SparseMatrixCSC{Float64, Int} = copy(jacProto)
    jacFunc(probe, u0, p_vec, t0)
    @debug "DirectRHS: symbolic sparse Jacobian with $(length(jacProto.nzval)) structural nonzeros"
    return (jacFunc, jacProto)
  catch e
    OMBackend._fallback(e, :_buildSparseJacobian)
    @debug "DirectRHS: symbolic Jacobian generation failed; solver will finite-difference" exception=(e, catch_backtrace())
    return (nothing, nothing)
  end
end

"""
    _nonzeroFunctions(nz, states, params, iv) -> Vector{Tuple{UnitRange{Int}, Function}}

The generated functions of `(out, u, p, t)` that write the values of the nonzeros `nz` (a Jacobian's, in its stored
order) of their range to `out`, each of at most `DIRECT_JAC_FUNCTION_NODE_LIMIT` Expr nodes (`_nonzeroExpression`): a
range of more nodes split into parts of about the limit, each split again where it still has more (a single nonzero
is one function however large). One function compiles in time and memory far beyond linear in its size: MSL
Spice3BenchmarkFourBitBinaryAdder's 5706 nonzeros, 275k nodes, took 149 s and 5.8 GB; parts of 45k-79k nodes 3-4 s
each.
"""
function _nonzeroFunctions(nz::AbstractVector, states::AbstractVector, params::AbstractVector,
                           iv::SymbolicUtils.BasicSymbolic)::Vector{Tuple{UnitRange{Int}, Function}}
  local limit::Int = OMBackend.DIRECT_JAC_FUNCTION_NODE_LIMIT[]
  local functions::Vector{Tuple{UnitRange{Int}, Function}} = Tuple{UnitRange{Int}, Function}[]
  local pending::Vector{UnitRange{Int}} = UnitRange{Int}[1:length(nz)]
  while !isempty(pending)
    local r::UnitRange{Int} = popfirst!(pending)
    local ex::Expr = _nonzeroExpression(nz[r], states, params, iv)
    local nodes::Int = _exprNodes(ex)
    if nodes > limit && length(r) > 1
      local parts::Int = min(length(r), cld(nodes, limit))
      local bounds::Vector{Int} = [first(r) - 1 + div(k * length(r), parts) for k in 0:parts]
      prepend!(pending, UnitRange{Int}[bounds[k] + 1:bounds[k + 1] for k in 1:parts])
      continue
    end
    push!(functions, (r, _exprToRTGFunction(ex)))
  end
  return functions
end

"""
The in-place generated code of the values `nz` (`_inPlaceFunctionCode`): the branches' assignments in their branches,
the numeric partials of a call's element extractors grouped (`_hoistCallPartials!`), its extractor calls one call of
its whole result (`_hoistExtractorCalls!`).
"""
function _nonzeroExpression(nz::AbstractVector, states::AbstractVector, params::AbstractVector,
                            iv::SymbolicUtils.BasicSymbolic)::Expr
  return _hoistExtractorCalls!(_hoistCallPartials!(_inPlaceFunctionCode(nz, states, params, iv)))
end

"""
The symbolic Jacobian, and where an entry is not finite at a point (its formula overflows:
d/dv 2/(1 + exp(-k*v)) is Inf/Inf at k*v = -702, MSL AIMC_Conveyor's smooth sign; Buildings'
Carnot COP at the start) that entry by differences of the right-hand side: the step was NaN,
the solver Unstable. Central differences, one-sided where a side leaves the right-hand
side's domain (|dT|^n at dT = 0: Buildings' borehole HexInternalElement), the symbolic entry
where neither is finite. With the numeric partials the symbolic Jacobian is built for more
models; before, a call without a derivative rule sent the whole Jacobian to the solver's
finite differences, which hid it.
"""
function _finiteJacobian(symJac::Function, rhsFunc::Function)::Function
  return (J, u, p, t) -> begin
    symJac(J, u, p, t)
    local nz = Symbolics.SparseArrays.nonzeros(J)
    all(isfinite, nz) && return nothing
    local rows = Symbolics.SparseArrays.rowvals(J)
    local up = similar(u); local duPlus = similar(u); local duMinus = similar(u)
    local du0 = nothing
    for j in axes(J, 2)
      local r = Symbolics.SparseArrays.nzrange(J, j)
      any(k -> !isfinite(nz[k]), r) || continue
      local h = cbrt(eps(Float64)) * max(1.0, abs(u[j]))
      copyto!(up, u); up[j] += h; rhsFunc(duPlus, up, p, t)
      copyto!(up, u); up[j] -= h; rhsFunc(duMinus, up, p, t)
      for k in r
        isfinite(nz[k]) && continue
        local i = rows[k]
        local d = (duPlus[i] - duMinus[i]) / (2h)
        if !isfinite(d)
          du0 === nothing && (du0 = similar(u); rhsFunc(du0, u, p, t))
          d = (duPlus[i] - du0[i]) / h
          isfinite(d) || (d = (du0[i] - duMinus[i]) / h)
        end
        isfinite(d) && (nz[k] = d)
      end
    end
    return nothing
  end
end

#= An expression _dagSparseJacobian has no derivative for. `retry`: whether
   Symbolics' sparsejacobian may have one (array constructs, Differential,
   Integral); a call without a derivative rule or a callable symbolic leaves
   Symbolics with an unresolved derivative too. =#
struct _NoDagDerivative <: Exception
  what::String
  retry::Bool
end

"""
    _readStructure(rows, states) -> Union{Nothing, SparseMatrixCSC{Float64, Int}}

Which `states` each expression of `rows` reads, as a sparse matrix (an entry for each row and state it reads):
every read, through conditions and function arguments too, each shared subexpression visited once. `nothing`
where a row uses a scalarized state's whole array.
"""
function _readStructure(rows::AbstractVector, states::AbstractVector)::Union{Nothing, SA.SparseMatrixCSC{Float64, Int}}
  local stateIdx::Dict{Any, Int} = Dict{Any, Int}(Symbolics.unwrap(s) => j for (j, s) in enumerate(states))
  local arrParents::Set{Any} = Set{Any}(SymbolicUtils.arguments(u)[1] for u in keys(stateIdx)
                                        if SymbolicUtils.iscall(u) && SymbolicUtils.operation(u) === getindex)
  local memo::IdDict{Any, BitSet} = IdDict{Any, BitSet}()
  local readsOf::Vector{BitSet} = Vector{BitSet}(undef, length(rows))
  for (i, r) in enumerate(rows)
    local reads::Union{Nothing, BitSet} = _stateReads!(memo, Symbolics.unwrap(r), stateIdx, arrParents)
    reads === nothing && return nothing
    readsOf[i] = reads
  end
  local n::Int = sum(length, readsOf; init = 0)
  local rowIdx::Vector{Int} = Vector{Int}(undef, n)
  local colIdx::Vector{Int} = Vector{Int}(undef, n)
  local k::Int = 0
  for (i, reads) in enumerate(readsOf), j in reads
    k += 1
    rowIdx[k] = i
    colIdx[k] = j
  end
  return SA.sparse(rowIdx, colIdx, ones(n), length(rows), length(states))
end

"The states `x` reads (_readStructure), `memo` by node; `nothing` for a scalarized state's whole array."
function _stateReads!(memo::IdDict{Any, BitSet}, @nospecialize(x), stateIdx::Dict{Any, Int},
                      arrParents::Set{Any})::Union{Nothing, BitSet}
  local hit::Union{Nothing, BitSet} = get(memo, x, nothing)
  hit === nothing || return hit
  local reads::BitSet = BitSet()
  local j::Int = get(stateIdx, x, 0)
  if j > 0
    push!(reads, j)
  elseif x in arrParents
    return nothing
  elseif SymbolicUtils.iscall(x)
    for a in SymbolicUtils.arguments(x)
      local r::Union{Nothing, BitSet} = _stateReads!(memo, a, stateIdx, arrParents)
      r === nothing && return nothing
      union!(reads, r)
    end
  end
  memo[x] = reads
  return reads
end

"""
The sparse symbolic Jacobian of `rhs_list` with respect to `states`,
differentiating each expression as the DAG it is: a subexpression shared
by several uses (the observed equations full_equations inlines, a
multibody chain of frames) is differentiated once per state, and the
derivatives share their subexpressions the same way. Symbolics'
sparsejacobian differentiates the trees: MSL EngineV6_analytic's 17
equations are 1,943 DAG nodes but 14.6 million tree nodes, and its 17x17
Jacobian took 48 s and 15 GB. The structure is Symbolics'
(jacobian_sparsity: an entry for each state an equation reads), the rules
are its derivative rules (derivative_idx); throws _NoDagDerivative where
there is none.
"""
function _dagSparseJacobian(rhs_list, states; columns::Union{Nothing, AbstractSet{Int}} = nothing)
  local stateIdx = Dict{Any, Int}(Symbolics.unwrap(s) => j for (j, s) in enumerate(states))
  #= Whole-array uses of scalarized states would read no state here. =#
  local arrParents = Set{Any}(SymbolicUtils.arguments(u)[1] for u in keys(stateIdx)
                              if SymbolicUtils.iscall(u) && SymbolicUtils.operation(u) === getindex)
  local D::_DagDeps = _DagDeps(stateIdx, arrParents, IdDict{Any, BitSet}())
  local I = Int[]
  local J = Int[]
  local V = Symbolics.Num[]
  #= made at a state's first use: `columns` may be one of thousands =#
  local memos::Vector{IdDict{Any, Any}} = Vector{IdDict{Any, Any}}(undef, length(states))
  for (i, ex) in enumerate(rhs_list)
    local x = Symbolics.unwrap(ex)
    for j in _dagDeps(D, x)
      columns === nothing || j in columns || continue
      isassigned(memos, j) || (memos[j] = IdDict{Any, Any}())
      push!(I, i)
      push!(J, j)
      push!(V, Symbolics.Num(_dagDerivative(D, x, j, memos[j])))
    end
  end
  return Symbolics.SparseArrays.sparse(I, J, V, length(rhs_list), length(states))
end

"The state dependencies of `_dagSparseJacobian`'s expressions: the states' indices, the arrays of scalarized states (a
whole-array use reads no state here), the dependencies found (`memo`)."
struct _DagDeps
  stateIdx::Dict{Any, Int}
  arrParents::Set{Any}
  memo::IdDict{Any, BitSet}
end

"The indices of the states `x` depends on (`_dagSparseJacobian`), memoized."
function _dagDeps(D::_DagDeps, x)::BitSet
  local hit = get(D.memo, x, nothing)
  hit === nothing || return hit
  local j = get(D.stateIdx, x, 0)
  local d = BitSet()
  if j > 0
    push!(d, j)
  elseif x in D.arrParents
    throw(_NoDagDerivative("array use of a scalarized state", true))
  elseif SymbolicUtils.iscall(x)
    for a in SymbolicUtils.arguments(x)
      union!(d, _dagDeps(D, a))
    end
  end
  D.memo[x] = d
  return d
end

#= Combined as plain terms, not with + and *: canonical sums and products
   merge their operands' terms, copying what the DAG shares (EngineV6_analytic
   grew to 16 GB that way too). Symbolic 0 and 1 (the rules of sign, floor,
   comparisons) fold like numbers. =#
_dagIsZero(x)::Bool = (local v = SymbolicUtils.unwrap_const(x); v isa Number && iszero(v))
_dagIsOne(x)::Bool = (local v = SymbolicUtils.unwrap_const(x); v isa Number && isone(v))
_dagPlus(a, b) = _dagIsZero(a) ? b : _dagIsZero(b) ? a : SymbolicUtils.term(+, a, b; vartype = Symbolics.VartypeT)
_dagTimes(a, b) = (_dagIsZero(a) || _dagIsZero(b)) ? 0 : _dagIsOne(a) ? b : _dagIsOne(b) ? a :
                  SymbolicUtils.term(*, a, b; vartype = Symbolics.VartypeT)
_dagSum(terms) = foldl(_dagPlus, terms; init = 0)
_dagIsSum(x)::Bool = SymbolicUtils.isadd(x) || (SymbolicUtils.isterm(x) && SymbolicUtils.operation(x) === (+))
_dagIsProduct(x)::Bool = SymbolicUtils.ismul(x) || (SymbolicUtils.isterm(x) && SymbolicUtils.operation(x) === (*))

"The derivative of `x` by the state `j` (`_dagSparseJacobian`), as plain terms, memoized in `memo`."
function _dagDerivative(D::_DagDeps, x, j::Int, memo::IdDict{Any, Any})
  local T = Symbolics.VartypeT
  j in _dagDeps(D, x) || return 0
  local hit = get(memo, x, nothing)
  hit === nothing || return hit
  local r = if get(D.stateIdx, x, 0) == j
    1
  elseif _dagIsSum(x)
    _dagSum(Any[_dagDerivative(D, a, j, memo) for a in SymbolicUtils.arguments(x) if j in _dagDeps(D, a)])
  elseif _dagIsProduct(x)
    #= `factors`, not `args`: one local in two branches is assigned twice, and the generator would box it =#
    local factors = SymbolicUtils.arguments(x)
    _dagSum(Any[_dagTimes(foldl(_dagTimes, (factors[k] for k in eachindex(factors) if k != i); init = 1),
                          _dagDerivative(D, factors[i], j, memo))
                for i in eachindex(factors) if j in _dagDeps(D, factors[i])])
  elseif SymbolicUtils.isdiv(x)
    local (num, den) = SymbolicUtils.arguments(x)
    local dn = _dagDerivative(D, num, j, memo)
    local dd = _dagDerivative(D, den, j, memo)
    local a = _dagIsZero(dn) ? 0 : SymbolicUtils.term(/, dn, den; vartype = T)
    local b = _dagIsZero(dd) ? 0 : SymbolicUtils.term(/, _dagTimes(num, dd), SymbolicUtils.term(^, den, 2; vartype = T); vartype = T)
    _dagIsZero(b) ? a : _dagIsZero(a) ? SymbolicUtils.term(-, b; vartype = T) : SymbolicUtils.term(-, a, b; vartype = T)
  elseif SymbolicUtils.ispow(x) && !(j in _dagDeps(D, SymbolicUtils.arguments(x)[2]))
    local (b, e) = SymbolicUtils.arguments(x)
    local ev = SymbolicUtils.unwrap_const(e)
    local bPow = ev isa Number ? (isone(ev - 1) ? b : SymbolicUtils.term(^, b, ev - 1; vartype = T)) :
                 SymbolicUtils.term(^, b, SymbolicUtils.term(-, e, 1; vartype = T); vartype = T)
    _dagTimes(_dagTimes(e, bPow), _dagDerivative(D, b, j, memo))
  elseif SymbolicUtils.isterm(x)
    local f = SymbolicUtils.operation(x)
    local args = SymbolicUtils.arguments(x)
    if f === ifelse || f === SymbolicUtils.ifelse_eager || f === SymbolicUtils.ifelse_branching
      local dt = _dagDerivative(D, args[2], j, memo)
      local df = _dagDerivative(D, args[3], j, memo)
      (_dagIsZero(dt) && _dagIsZero(df)) ? 0 : SymbolicUtils.term(f, args[1], dt, df; vartype = T)
    elseif f isa Symbolics.Differential || f isa Symbolics.Integral || f === getindex
      throw(_NoDagDerivative(string(f), true))
    elseif f isa SymbolicUtils.Operator
      #= Pre, Sample, Hold, Shift: new variables, as in Symbolics. =#
      0
    elseif f isa SymbolicUtils.BasicSymbolic
      throw(_NoDagDerivative(string(f), false))
    else
      local total::Any = 0
      for (i, a) in enumerate(args)
        j in _dagDeps(D, a) || continue
        local rule = Symbolics.derivative_idx(x, i)
        rule === nothing && throw(_NoDagDerivative(string(f), false))
        _dagIsZero(rule) && continue
        total = _dagPlus(total, _dagTimes(rule, _dagDerivative(D, a, j, memo)))
      end
      total
    end
  else
    throw(_NoDagDerivative(string(typeof(x)), true))
  end
  memo[x] = r
  return r
end

"""
Symbolic simplification can fold integer parameter products into exact
Rational{BigInt} coefficients; one such literal promotes every downstream
operation to BigFloat, allocating per RHS call. Demote at the generated-code
boundary where Float64 semantics are already assumed. Exact integer
literals (Int128/BigInt) stay untouched: RNG state constants are bit-exact
and exceed Float64's 2^53 integer range.
"""
_demoteWideNumericLiterals!(x) =
  x isa Union{Rational, BigFloat, Irrational} ? Float64(x) : x
function _demoteWideNumericLiterals!(ex::Expr)
  local args::Vector{Any} = ex.args
  for i in eachindex(args)
    local a = args[i]
    if a isa Expr
      _demoteWideNumericLiterals!(a)
    elseif a isa Union{Rational, BigFloat, Irrational}
      args[i] = Float64(a)
    end
  end
  return ex
end

#= The names in the code `_statements` makes: the calls' temporaries (the prefix and a number), the arguments. =#
const _TEMPORARY_PREFIX::String = "##call#"
const _STATES_ARGUMENT::Symbol = Symbol("##u")
const _PARAMETERS_ARGUMENT::Symbol = Symbol("##p")
const _TIME_ARGUMENT::Symbol = Symbol("##t")
const _OUT_ARGUMENT::Symbol = Symbol("##out")

"""
The code of the vector `exprs` as statements of our own: a temporary assigned per call (equal calls share one), each
after those it reads, and the values of `exprs`. SymbolicUtils numbers the calls (`Code.cse`) and writes the code of
each (`Code.toexpr`, both exported); the statements and their names are made here, so what rewrites them
(`_sinkBranchAssignments!`, `_hoistCallPartials!`, `_hoistExtractorCalls!`) does not depend on the form of
`Symbolics.build_function`'s code (Symbolics 7.56.4 changed it: a function in the branch not taken was called).
"""
function _statements(exprs::AbstractVector, states::AbstractVector, params::AbstractVector, iv::SymbolicUtils.BasicSymbolic)::Tuple{Vector{Any}, Vector{Any}}
  local bound = SymbolicUtils.Code.cse(Any[Symbolics.unwrap(e) for e in exprs])
  local state = SymbolicUtils.Code.LazyState()
  local rewrites::Dict{Any, Any} = state.rewrites
  rewrites[:nanmath] = true
  rewrites[iv] = _TIME_ARGUMENT
  for (i, s) in enumerate(states)
    rewrites[Symbolics.unwrap(s)] = Expr(:ref, _STATES_ARGUMENT, i)
  end
  for (i, p) in enumerate(params)
    rewrites[Symbolics.unwrap(p)] = Expr(:ref, _PARAMETERS_ARGUMENT, i)
  end
  #= no call in them: cse returns the values alone =#
  bound isa SymbolicUtils.Code.Let || return (Any[], Any[SymbolicUtils.Code.toexpr(v, state) for v in bound])
  local statements::Vector{Any} = Vector{Any}(undef, length(bound.pairs))
  for (k, assignment) in enumerate(bound.pairs)
    local name::Symbol = Symbol(_TEMPORARY_PREFIX, k)
    statements[k] = Expr(:(=), name, SymbolicUtils.Code.toexpr(assignment.rhs, state))
    rewrites[assignment.lhs] = name
  end
  return (statements, Any[SymbolicUtils.Code.toexpr(v, state) for v in bound.body])
end

"The function of `arguments` whose body is `statements` (the vector itself, not a copy), without bounds checks."
function _functionCode(arguments::Vector{Any}, statements::Vector{Any})::Expr
  return Expr(:function, Expr(:tuple, arguments...),
              Expr(:block, Expr(:macrocall, Symbol("@inbounds"), LineNumberNode(0), _exprOfArgs(:block, statements))))
end

"The code of `(u, p, t) -> values of exprs` (`_statements`), the branches' assignments in their branches."
function _vectorFunctionCode(exprs::AbstractVector, states::AbstractVector, params::AbstractVector, iv::SymbolicUtils.BasicSymbolic)::Expr
  local (statements::Vector{Any}, results::Vector{Any}) = _statements(exprs, states, params, iv)
  push!(statements, Expr(:vect, results...))
  return _sinkBranchAssignments!(_functionCode(Any[_STATES_ARGUMENT, _PARAMETERS_ARGUMENT, _TIME_ARGUMENT], statements))
end

"""
The code of `(out, u, p, t)` that writes the values of `exprs` to `out` (`_statements`), the branches' assignments in
their branches.
"""
function _inPlaceFunctionCode(exprs::AbstractVector, states::AbstractVector, params::AbstractVector, iv::SymbolicUtils.BasicSymbolic)::Expr
  local (statements::Vector{Any}, results::Vector{Any}) = _statements(exprs, states, params, iv)
  local n::Int = length(statements)
  resize!(statements, n + length(results) + 1)
  for (i, v) in enumerate(results)
    statements[n + i] = Expr(:(=), Expr(:ref, _OUT_ARGUMENT, i), v)
  end
  statements[end] = _OUT_ARGUMENT
  return _sinkBranchAssignments!(_demoteWideNumericLiterals!(
    _functionCode(Any[_OUT_ARGUMENT, _STATES_ARGUMENT, _PARAMETERS_ARGUMENT, _TIME_ARGUMENT], statements)))
end

"""
    _sinkBranchAssignments!(ex) -> ex

The code (`_statements`) assigns every call before the `if` that selects an `ifelse`'s
branch, so the branch not taken was evaluated too: a Modelica function there that fails for that
branch's values failed the call (MSL PsychrometricData: `if x < 5e-6 then 200 else
Medium.saturationTemperature(ps_phi[i])` at ps_phi = 0; MLS 3.6.5 evaluates the chosen branch only).
In place, in each block: a temporary that only one branch reads, directly or through the
temporaries moved there, is assigned in the innermost branch that holds all its reads.
"""
function _sinkBranchAssignments!(ex::Expr)::Expr
  local worklist = Any[ex]
  while !isempty(worklist)
    local e = pop!(worklist)
    e isa Expr || continue
    e.head === :block && _sinkBranchAssignmentsInBlock!(e)
    append!(worklist, e.args)
  end
  return ex
end

"The temporary of a call (`_statements`) that a statement assigns, or `nothing`."
function _assignedTemporary(@nospecialize(st))::Union{Nothing, Symbol}
  (st isa Expr && st.head === :(=) && length(st.args) == 2 && st.args[1] isa Symbol) || return nothing
  local name::String = String(st.args[1]::Symbol)
  return startswith(name, _TEMPORARY_PREFIX) ? st.args[1] : nothing
end

"The two-branch `if` a temporary's statement assigns, or `nothing` (an `elseif` chain is not split)."
function _assignedIf(@nospecialize(st))::Union{Nothing, Expr}
  (st isa Expr && st.head === :(=) && length(st.args) == 2) || return nothing
  local rhs = st.args[2]
  (rhs isa Expr && rhs.head === :if && length(rhs.args) == 3) || return nothing
  return _assignedTemporary(st) === nothing ? nothing : rhs
end

"""
The branch path `at` of the statement (or branch) `e` recorded in `readAt` for each temporary of `defined` that `e`
reads: the common prefix of the paths of its reads.
"""
function _recordReads!(readAt::Dict{Symbol, Vector{Tuple{Int, Int}}}, @nospecialize(e), at::Vector{Tuple{Int, Int}},
                       defined::Dict{Symbol, Int})::Nothing
  if e isa Symbol
    haskey(defined, e) || return nothing
    local before::Union{Nothing, Vector{Tuple{Int, Int}}} = get(readAt, e, nothing)
    readAt[e] = before === nothing ? at : _commonBranchPrefix(before, at)
  elseif e isa Expr
    for a in e.args
      _recordReads!(readAt, a, at, defined)
    end
  end
  return nothing
end

"The longest common prefix of two branch paths (`a` itself where it is the whole of it: the paths are not changed)."
function _commonBranchPrefix(a::Vector{Tuple{Int, Int}}, b::Vector{Tuple{Int, Int}})::Vector{Tuple{Int, Int}}
  local n = 0
  while n < min(length(a), length(b)) && a[n + 1] == b[n + 1]
    n += 1
  end
  return n == length(a) ? a : a[1:n]
end

"""
`_sinkBranchAssignments!` in the statements of one block. From the last statement back, each
temporary's reads are known when its assignment is reached (CSE assigns before it reads): its place
is the common prefix of the branch paths of its reads (a path: `(statement, 2)` for a then branch,
`(statement, 3)` for an else branch, outermost first); a statement in a branch reads in that
branch, its own branches one level deeper.
"""
function _sinkBranchAssignmentsInBlock!(block::Expr)::Expr
  local stmts = block.args
  local defined = Dict{Symbol, Int}()
  local temporaries::Vector{Union{Nothing, Symbol}} = Vector{Union{Nothing, Symbol}}(undef, length(stmts))
  for (i, st) in enumerate(stmts)
    local v = _assignedTemporary(st)
    temporaries[i] = v
    v === nothing || (defined[v] = i)
  end
  any(i -> _assignedIf(stmts[i]) !== nothing, values(defined)) || return block
  #= one empty path for every statement outside the branches: the paths are shared, never changed =#
  local top::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[]
  local place::Vector{Vector{Tuple{Int, Int}}} = fill(top, length(stmts))
  local readAt = Dict{Symbol, Vector{Tuple{Int, Int}}}()
  for i in length(stmts):-1:1
    local st = stmts[i]
    local v::Union{Nothing, Symbol} = temporaries[i]
    v === nothing || (place[i] = get(readAt, v, top))
    local ifex = _assignedIf(st)
    if ifex === nothing
      _recordReads!(readAt, v === nothing ? st : st.args[2], place[i], defined)
    else
      _recordReads!(readAt, ifex.args[1], place[i], defined)
      for k in (2, 3)
        _recordReads!(readAt, ifex.args[k], vcat(place[i], [(i, k)]), defined)
      end
    end
  end
  local moved = Dict{Tuple{Int, Int}, Vector{Int}}()
  for i in eachindex(stmts)
    isempty(place[i]) || push!(get!(moved, last(place[i]), Int[]), i)
  end
  isempty(moved) && return block
  block.args = Any[_withSunkStatements(stmts, moved, i) for i in eachindex(stmts) if isempty(place[i])]
  return block
end

"""
Statement `i` of `stmts` (`_sinkBranchAssignmentsInBlock!`): an if-expression's assignment with the statements
`moved` places in its branches (each one rebuilt alike) before the branch's own; any other statement as it is.
"""
function _withSunkStatements(stmts::Vector{Any}, moved::Dict{Tuple{Int, Int}, Vector{Int}}, i::Int)
  local st = stmts[i]
  local ifex = _assignedIf(st)
  (ifex === nothing || !(haskey(moved, (i, 2)) || haskey(moved, (i, 3)))) && return st
  local branches::Vector{Expr} = Expr[Expr(:block, Any[_withSunkStatements(stmts, moved, j) for j in get(moved, (i, k), Int[])]...,
                                           _branchStatements(ifex.args[k])...)
                                      for k in (2, 3)]
  return Expr(:(=), st.args[1], Expr(:if, ifex.args[1], branches...))
end

"The statements of an if-expression's branch `b`: a block's, else `b` alone."
_branchStatements(@nospecialize(b))::Vector{Any} = b isa Expr && b.head === :block ? b.args : Any[b]


"""
    _exprToRTGFunction(f_expr)

Convert a function expression (`_inPlaceFunctionCode`, `Symbolics.build_function`) to a
`RuntimeGeneratedFunction` for world-age safety. This allows the generated
RHS function to be called from any world age, avoiding the world-age
issues that would occur with a plain `eval`.
"""
function _exprToRTGFunction(f_expr)
  local arrow_expr = f_expr
  # Convert :(function (args...) body end) to :((args...) -> body) if needed
  if f_expr isa Expr && f_expr.head === :function
    local args_part = f_expr.args[1]
    local body_part = f_expr.args[2]
    # Handle named function: :(fname(a, b, c))
    if args_part isa Expr && args_part.head === :call
      args_part = Expr(:tuple, args_part.args[2:end]...)
    end
    arrow_expr = Expr(:->, args_part, body_part)
  end
  return RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
    @__MODULE__, @__MODULE__, arrow_expr)
end


"""
    _buildStateVector(states, finalInitialValues)

Build the initial state vector `u0`, ordered to match `unknowns(reducedSystem)`.
The values are matched to the states by name (`variableName`): a key may be
`Num`-wrapped where the state is not.
"""
function _buildStateVector(states, finalInitialValues;
                           resolvedParams::Union{Dict{String,Float64},Nothing}=nothing,
                           systemGuesses=nothing,
                           hardInitialValues=nothing,
                           observedEquations=nothing,
                           observedIndex::Union{Nothing, Dict{String, Vector{Int}}}=nothing)
  local nStates = length(states)
  local u0 = zeros(Float64, nStates)
  local stateStrToIdx = Dict{String, Int}()
  for (i, s) in enumerate(states)
    stateStrToIdx[variableName(s)] = i
  end
  local matchedSet = OrderedSet{String}()
  local hardValueMap = Dict{Any, Float64}()
  for pair in finalInitialValues
    local name::Union{Nothing, String} = variableName(pair.first)
    #= A fixed start (finalInitialValues). One that reads other unknowns (`y = 2x`)
       is solved by the initialization (_hasSolvedInitializationRows): 0.0 is its
       placeholder. One that reads none and cannot be evaluated is refused, not
       0.0 (a guess may be). =#
    local val = _tryToFloat64(pair.second; resolvedParams=resolvedParams)
    if val === nothing
      _readsUnknowns(pair.second, resolvedParams) ||
        OMBackend.unsupported("a start value that cannot be evaluated", "$(pair.first) = $(pair.second)")
      @warn "DirectRHS: a start value reads other variables; 0.0 until the initialization solves it" key = pair.first val = pair.second
      val = 0.0
    end
    hardValueMap[pair.first] = val
    local i::Int = get(stateStrToIdx, name, 0)
    if i > 0
      u0[i] = val
      push!(matchedSet, name)
    end
  end
  if hardInitialValues !== nothing
    for (key, val) in hardInitialValues
      hardValueMap[key] = val
      local name::Union{Nothing, String} = variableName(key)
      local i::Int = get(stateStrToIdx, name, 0)
      if i > 0 && !(name in matchedSet)
        u0[i] = val
        push!(matchedSet, name)
      end
    end
  end
  local aliasMatched = 0
  if observedEquations !== nothing && !isempty(observedEquations)
    aliasMatched = _propagateObservedAliasInitialValues!(
      u0, states, matchedSet, hardValueMap, observedEquations;
      equationsByVariable = observedIndex === nothing ? _observedEquationsByVariable(observedEquations) : observedIndex)
  end
  # Fill unmatched states from system guesses (post-simplification variable space).
  # These provide Modelica start values for algebraic variables whose pre-simplification
  # names did not match the reduced system unknowns.
  local guessMatched = 0
  if systemGuesses !== nothing && !isempty(systemGuesses)
    for (gk, gv) in systemGuesses
      local name::Union{Nothing, String} = variableName(gk)
      local i::Int = get(stateStrToIdx, name, 0)
      if i > 0 && !(name in matchedSet)
        local val = _toFloat64(gv; resolvedParams=resolvedParams)
        u0[i] = val
        push!(matchedSet, name)
        guessMatched += 1
      end
    end
  end
  @debug "DirectRHS: matched $(length(matchedSet))/$(nStates) states ($(length(matchedSet) - guessMatched) hard, $(aliasMatched) via observed aliases, $(guessMatched) from guesses)"
  return u0
end


"""
    _observedEquationsByVariable(observedEquations) -> Dict{String, Vector{Int}}

For each variable (by name), the observed equations that read or define it, in their order. Built once per entry
state, not per state and round.
"""
function _observedEquationsByVariable(observedEquations::AbstractVector{Symbolics.Equation})::Dict{String, Vector{Int}}
  local index::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  for (i, eq) in enumerate(observedEquations)
    for v in Iterators.flatten((Symbolics.get_variables(eq.lhs), Symbolics.get_variables(eq.rhs)))
      local name::Union{Nothing, String} = variableName(v)
      name === nothing && continue
      local eqs::Vector{Int} = get!(() -> Int[], index, name)
      (isempty(eqs) || last(eqs) != i) && push!(eqs, i)
    end
  end
  return index
end

"""
`equationsByVariable`: the observed equations of each variable (`_observedEquationsByVariable`).

The states in their order, pass by pass, as long as one is resolved, as if each pass tried every unmatched state: a
state that was not resolved is tried again only when a state of one of its equations was resolved since (its
equations read nothing else new), in the same pass when that state comes before it, else in the next one. The known
values are one copy of `hardValueMap` (`known`); a state's own name's values leave it while the state is tried
(`_resolveObservedAffineInitialValue`).
"""
function _propagateObservedAliasInitialValues!(u0, states, matchedSet::OrderedSet{String},
                                               hardValueMap::Dict{Any, Float64},
                                               observedEquations; equationsByVariable::Dict{String, Vector{Int}})
  local aliasMatched::Int = 0
  local n::Int = length(states)
  local names::Vector{Union{Nothing, String}} = Union{Nothing, String}[variableName(st) for st in states]
  local statesOf::Dict{String, Vector{Int}} = Dict{String, Vector{Int}}()
  for (i::Int, nm::Union{Nothing, String}) in enumerate(names)
    nm === nothing || push!(get!(Vector{Int}, statesOf, nm), i)
  end
  local namesOf::Vector{Vector{String}} = Vector{String}[String[] for _ in observedEquations]
  for (nm::String, eqs::Vector{Int}) in equationsByVariable, e::Int in eqs
    push!(namesOf[e], nm)
  end
  local known::Dict{Any, Any} = Dict{Any, Any}(hardValueMap)
  local keysByName::Dict{Union{Nothing, String}, Vector{Any}} = Dict{Union{Nothing, String}, Vector{Any}}()
  for k in keys(known)
    push!(get!(Vector{Any}, keysByName, variableName(k)), k)
  end
  local now::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}(collect(1:n))
  local next::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}()
  local inNow::BitVector = trues(n)
  local inNext::BitVector = falses(n)
  while !isempty(now)
    while !isempty(now)
      local i::Int = pop!(now)
      inNow[i] = false
      local stStr::Union{Nothing, String} = names[i]
      stStr in matchedSet && continue
      local st = states[i]
      local resolved::Union{Nothing, Float64} =
        _resolveObservedAffineInitialValue(st, observedEquations, known, equationsByVariable, keysByName)
      resolved === nothing && continue
      u0[i] = resolved
      hardValueMap[st] = resolved
      haskey(known, st) || push!(get!(Vector{Any}, keysByName, stStr), st)
      known[st] = resolved
      push!(matchedSet, stStr)
      aliasMatched += 1
      local none::Vector{Int} = Int[]
      for e::Int in get(equationsByVariable, stStr, none), nm::String in namesOf[e], j::Int in get(statesOf, nm, none)
        names[j] in matchedSet && continue
        if j > i
          inNow[j] || (push!(now, j); inNow[j] = true)
        else
          inNext[j] || (push!(next, j); inNext[j] = true)
        end
      end
    end
    (now, next) = (next, now)
    (inNow, inNext) = (inNext, inNow)
  end
  return aliasMatched
end

"""
    _resolveObservedAffineInitialValue(target, observedEquations, known, equationsByVariable, keysByName) -> value

The value of `target` from the first of its observed equations that is affine in it once the values of `known` are
in, without the values of `target`'s own name (`keysByName`: the keys of `known` by name), which leave `known` while
it is tried.
"""
function _resolveObservedAffineInitialValue(target, observedEquations, known::Dict{Any, Any},
                                            equationsByVariable::Dict{String, Vector{Int}},
                                            keysByName::Dict{Union{Nothing, String}, Vector{Any}})
  local targetName::Union{Nothing, String} = variableName(target)
  local eqs::Vector{Int} = get(equationsByVariable, targetName, Int[])
  isempty(eqs) && return nothing
  local own::Vector{Pair{Any, Any}} = Pair{Any, Any}[k => known[k] for k in get(keysByName, targetName, Any[])]
  foreach(kv::Pair{Any, Any} -> delete!(known, first(kv)), own)
  try
    for i in eqs
      local resolved::Union{Nothing, Float64} = _resolveAffineInitialValue(target, observedEquations[i], known)
      resolved === nothing || return resolved
    end
    return nothing
  finally
    foreach(kv::Pair{Any, Any} -> (known[first(kv)] = last(kv)), own)
  end
end


function _resolveAffineInitialValue(target, eq, knownValues::Dict)
  local expr = Symbolics.substitute(eq.lhs - eq.rhs, knownValues)
  local y0 = _substituteTargetNumeric(expr, target, 0.0)
  y0 === nothing && return nothing
  local y1 = _substituteTargetNumeric(expr, target, 1.0)
  y1 === nothing && return nothing
  local y2 = _substituteTargetNumeric(expr, target, 2.0)
  y2 === nothing && return nothing
  local slope1 = y1 - y0
  local slope2 = y2 - y1
  iszero(slope1) && return nothing
  isapprox(slope1, slope2; atol=1e-8, rtol=1e-8) || return nothing
  local value = -y0 / slope1
  return isfinite(value) ? Float64(value) : nothing
end


function _substituteTargetNumeric(expr, target, value::Float64)
  local substituted = Symbolics.substitute(expr, Dict(target => value))
  return _literalNumericValue(substituted)
end


"""
    _buildParamVector(params, pars)

Build the parameter vector, ordered to match `parameters(reducedSystem)`.
Resolves parameter-to-parameter dependencies by iteratively substituting
known numeric values until all parameters are numeric (or until convergence).
"""
function _buildParamVector(params, pars; resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  local nParams = length(params)
  local p_vec = zeros(Float64, nParams)

  # Resolve parameter values by iterative substitution (reuse if already done)
  if resolvedParams === nothing
    resolvedParams = _resolveParamValues(pars; used = Set{String}(variableName.(params)))
  end

  local matched = 0
  for (i, p) in enumerate(params)
    local pStr::Union{Nothing, String} = variableName(p)
    local value::Union{Nothing, Float64} = get(resolvedParams, pStr, nothing)
    if value !== nothing
      p_vec[i] = value
      matched += 1
    end
  end
  @debug "DirectRHS: resolved $(matched)/$(nParams) parameters to numeric values"
  return p_vec
end

"""
MTK's parameter `x#0` of a variable x with `der(x) = 0` (observed `x ~ x#0`; MTK's own initialization solves it):
x's initial value, its fixed start, else its start. 0 before, a fixed start of x could not hold. Only where x is
`x#0` itself (`observedEquations`, when given): in `x ~ v#0 t + x#0` it is x's value at t = 0, not its start.
"""
function _setStartValueParameters!(p_vec::Vector{Float64}, params, finalInitialValues, hardInitialValues,
                                   systemGuesses, resolvedParams::Dict{String, Float64}; observedEquations = nothing)
  local idx = Dict{String, Int}()
  for (i, p) in enumerate(params)
    local name::Union{Nothing, String} = variableName(p)
    (name === nothing || !endswith(name, "#0")) && continue
    idx[chop(name; tail = 2)] = i
  end
  isempty(idx) && return p_vec
  if observedEquations !== nothing
    local plain = Set{String}()
    for eq in observedEquations
      local (l, r) = (variableName(eq.lhs), variableName(eq.rhs))
      (l !== nothing && r !== nothing && endswith(r, "#0") && chop(r; tail = 2) == l) && push!(plain, l)
    end
    filter!(kv -> first(kv) in plain, idx)
  end
  isempty(idx) && return p_vec
  local done = Set{String}()
  for source in (hardInitialValues, finalInitialValues, systemGuesses)
    source === nothing && continue
    for (k, v) in source
      local name::Union{Nothing, String} = variableName(k)
      (name === nothing || !haskey(idx, name) || name in done) && continue
      local val = _tryToFloat64(v; resolvedParams = resolvedParams)
      val === nothing && continue
      p_vec[idx[name]] = val
      push!(done, name)
    end
  end
  return p_vec
end


"""
    _evalSymbolicFunctionCall(expr, nameToNumeric)

Try to numerically evaluate a Symbolics call expression (e.g. a registered
Modelica function applied to parameter symbols) by walking down to leaf
arguments, substituting each leaf with its known numeric value from
`nameToNumeric`, and invoking the Julia function held by
`SymbolicUtils.operation(expr)` via `Base.invokelatest`.

Returns `Float64` on success or `nothing` if any leaf is unresolved or
the evaluation throws. The recursive design lets the resolver handle
nested calls like `arrayCtor(scaleFun(p1), p2)` without needing the
symbol-name lookup to find each function.

Tuple-returning Modelica functions show up as registered scalar wrappers
that return a `Tuple`; in that case we cannot map a single Float64 back,
so callers must treat `nothing` here as "not resolvable through this
path" and fall back to the next strategy.
"""
function _evalSymbolicFunctionCall(expr, nameToNumeric::Dict{String, Float64})
  local v = _symbolicCallValue(expr, nameToNumeric)
  #= A Boolean parameter's value as 0/1 (`canRepeatWeatherFile = abs(mod(lenWea, 3.1536e7)) <
     0.01`, Buildings' ISO13790 zones). =#
  return v isa Real ? Float64(v) : nothing
end

"""
A value of _evalSymbolicFunctionCall's walk: a constant as it is (a Boolean or a String
argument of a Modelica function, `use_Rb` and the instance name of Buildings' borehole
resistance functions: made Float64, or dropped, the call was not evaluated), a parameter by
its number, a call by its result; nothing when a leaf is unknown.
"""
function _symbolicCallValue(expr, nameToNumeric::Dict{String, Float64})
  expr isa Union{Number, AbstractString} && return expr
  expr isa Symbolics.Num && (expr = Symbolics.unwrap(expr))
  expr isa SymbolicUtils.BasicSymbolic || return nothing
  #= A constant (a literal 500.0, a pre-folded 0.0015, false, a String) is a non-call,
     non-sym BasicSymbolic: its value, not a free variable looked up by name. =#
  if !SymbolicUtils.iscall(expr) && !SymbolicUtils.issym(expr)
    local v = Symbolics.value(expr)
    return v isa Union{Number, AbstractString} ? v : nothing
  end
  if SymbolicUtils.iscall(expr)
    #= an ifelse by its condition: the branch it takes only (the other a call of values it fails for: Buildings'
       FlowMachineInterface `powEu_internal = if curve == 1 then Euler.power(...) else ...`) =#
    if SymbolicUtils.operation(expr) === ifelse
      local (c, t, f) = SymbolicUtils.arguments(expr)
      local cv = _symbolicCallValue(c, nameToNumeric)
      cv isa Real || return nothing
      return _symbolicCallValue(MTK_CodeGenerationUtil._noEventCondition(cv) ? t : f, nameToNumeric)
    end
    local operands = SymbolicUtils.arguments(expr)
    local args::Vector{Any} = Vector{Any}(undef, length(operands))
    for (i, a) in enumerate(operands)
      local av = _symbolicCallValue(a, nameToNumeric)
      av === nothing && return nothing
      args[i] = av
    end
    local result = try
      Base.invokelatest(SymbolicUtils.operation(expr), args...)
    catch _e
      OMBackend._fallback(_e, :_evalSymbolicFunctionCall_2)
      return nothing
    end
    return result isa Number ? result : nothing
  end
  #= Leaf symbolic (free variable): look up by name. =#
  return get(nameToNumeric, variableName(expr), nothing)
end


"""
The number `v` holds, or nothing. SymbolicUtils keeps a constant as a
Const term: `Num(1.0)` unwraps to one, not to a Number, so a test for a
Number missed every constant (each was resolved by substitution, 0.6 s for
the MSL DoublePendulum's 140 parameters).
"""
function _constantNumber(v)
  local u = v isa Symbolics.Num ? Symbolics.unwrap(v) : v
  u isa Number && return u
  u isa Symbolics.SymbolicUtils.BasicSymbolic || return nothing
  local c = Symbolics.SymbolicUtils.unwrap_const(u)
  return c isa Number ? c : nothing
end

"""
    _resolveParamValues(pars; used = nothing)

Resolve parameter values by iteratively substituting known numeric values
into symbolic parameter expressions. Returns a Dict{String, Float64}
mapping parameter names to their numeric values. One of `used` (the system's
parameters, by name; all when nothing) that does not resolve is refused.
"""
function _resolveParamValues(pars; used::Union{Nothing, Set{String}} = nothing)
  # Separate numeric and symbolic parameter values
  local numericByStr = Dict{String, Float64}()
  local symbolicByKey = Vector{Tuple{Any, Any, String}}()  # (unwrapped_key, unwrapped_val, str_key)

  for (k, v) in pars
    local kStr::Union{Nothing, String} = variableName(k)
    kStr === nothing && continue
    local cv = _constantNumber(v)
    if cv !== nothing
      numericByStr[kStr] = Float64(cv)
    else
      local uk = k isa Symbolics.Num ? Symbolics.unwrap(k) : k
      push!(symbolicByKey, (uk, v isa Symbolics.Num ? Symbolics.unwrap(v) : v, kStr))
    end
  end

  @debug "DirectRHS: $(length(numericByStr)) numeric params, $(length(symbolicByKey)) symbolic params to resolve"

  # Build a substitution dict from numeric values (using unwrapped symbolic keys)
  local subDict = Dict{Any, Any}()
  for (k, _) in pars
    local kStr::Union{Nothing, String} = variableName(k)
    if haskey(numericByStr, kStr)
      local uk = k isa Symbolics.Num ? Symbolics.unwrap(k) : k
      subDict[uk] = numericByStr[kStr]
    end
  end

  #= Each pass resolves a parameter at least, or is the last: a chain of bindings in the reverse order takes one pass
     per parameter. =#
  for iteration in 1:length(symbolicByKey)
    local newlyResolved = 0
    local remaining = Vector{Tuple{Any, Any, String}}()
    for (uk, uv, kStr) in symbolicByKey
      local resolved = try
        Symbolics.substitute(uv, subDict)
      catch _e
        OMBackend._fallback(_e, :_resolveParamValues_1)
        uv  # substitution failed, keep original
      end
      # Unwrap Num if needed before checking for numeric
      local unwrapped = resolved isa Symbolics.Num ? Symbolics.unwrap(resolved) : resolved
      local cval = _constantNumber(unwrapped)
      if cval !== nothing
        local fval = Float64(cval)
        numericByStr[kStr] = fval
        subDict[uk] = fval
        newlyResolved += 1
      else
        # Fallback: substitution by name (`variableName`), for symbolic objects
        # in the expression whose identity differs from the parameter keys'.
        local nameDict = Dict{Any, Any}()
        local freeVars = try
          Symbolics.get_variables(uv)
        catch _e
          OMBackend._fallback(_e, :_resolveParamValues_2)
          Any[]
        end
        for fv in freeVars
          local fvName::Union{Nothing, String} = variableName(fv)
          local fvValue::Union{Nothing, Float64} = get(numericByStr, fvName, nothing)
          fvValue === nothing || (nameDict[fv] = fvValue)
        end
        if !isempty(nameDict)
          local resolved2 = try
            Symbolics.substitute(uv, nameDict)
          catch _e
            OMBackend._fallback(_e, :_resolveParamValues_3)
            uv
          end
          # Unwrap Num if needed, then check for numeric result
          local unwrapped2 = resolved2 isa Symbolics.Num ? Symbolics.unwrap(resolved2) : resolved2
          local cval2 = _constantNumber(unwrapped2)
          if cval2 !== nothing
            local fval2 = Float64(cval2)
            numericByStr[kStr] = fval2
            subDict[uk] = fval2
            newlyResolved += 1
            continue
          end
          # Last resort: Symbolics.value of the substituted result (a term with a name left has no number: not
          # tried, as a throw for each such binding and pass costs more than the substitution)
          local value2 = Symbolics.value(resolved2)
          local numVal::Union{Nothing, Float64} = value2 isa Real && !(value2 isa Symbolics.Num) ? Float64(value2) : nothing
          if numVal !== nothing && isfinite(numVal)
            numericByStr[kStr] = numVal
            subDict[uk] = numVal
            newlyResolved += 1
            continue
          end
          # Pre-evaluate Modelica function calls whose args are all numeric.
          # The symbolic operation reference (`SymbolicUtils.operation`)
          # holds the registered Julia function, so we can invoke it
          # directly without resolving the function name through a fresh
          # Module's namespace. `invokelatest` covers the case where the
          # function was registered after this call site was compiled.
          local fnVal = try
            _evalSymbolicFunctionCall(unwrapped2, numericByStr)
          catch _e
            OMBackend._fallback(_e, :_resolveParamValues_5)
            nothing
          end
          if fnVal !== nothing && isfinite(fnVal)
            numericByStr[kStr] = fnVal
            subDict[uk] = fnVal
            newlyResolved += 1
            continue
          end
        end
        push!(remaining, (uk, uv, kStr))
      end
    end
    symbolicByKey = remaining
    if newlyResolved == 0
      break
    end
    @debug "DirectRHS: resolved $(newlyResolved) more params in iteration $(iteration) ($(length(remaining)) remaining)"
  end

  #= A parameter of the system (`used`) without a (finite) number would be 0.0
     in the simulation: refused. =#
  local unresolved = filter(e -> used === nothing || e[3] in used, symbolicByKey)
  isempty(unresolved) ||
    OMBackend.unsupported("parameters that do not resolve to finite numbers",
                          join(("$(kStr) = $(uv)" for (_, uv, kStr) in unresolved), ", "))

  return numericByStr
end


"""
    _extractAndMergeEventCallbacks(reducedSystem, customCallbacks)

Extract continuous and discrete event callbacks from the reduced MTK system
and merge them with custom callbacks (e.g. VSS structural change callbacks).

Requires the reduced system to have been compiled with `split=false` so that
the generated event callback functions expect a flat parameter vector.
"""
function _extractAndMergeEventCallbacks(reducedSystem, @nospecialize(customCallbacks))
  local eventCBs
  try
    eventCBs = ModelingToolkit.process_events(reducedSystem)
  catch ex
    #= Without the system's own events (if-equation relations, whens) the
       result is wrong (it went on with the custom callbacks only, a warning:
       MSL CauerLowPassSC on 2026-09-27; none in the 425 models now). =#
    isempty(ModelingToolkit.continuous_events(reducedSystem)) && isempty(ModelingToolkit.discrete_events(reducedSystem)) ||
      OMBackend.unsupported("events of the reduced system that process_events cannot build", sprint(showerror, ex))
    OMBackend._fallback(ex, :_extractAndMergeEventCallbacks)
    return customCallbacks
  end
  if eventCBs === nothing
    @debug "DirectRHS: no events in reduced system"
    return customCallbacks
  end
  @debug "DirectRHS: extracted event callbacks from reduced system"
  #= In the order of process_events(sys; callback = customCallbacks), the system's continuous
     callbacks, then the custom ones, the custom discrete callbacks, then the system's, as the
     erased set (_joinCallbacks): its merge made the tuple of them all. =#
  local events::DiffEqBase.CallbackSet = _joinCallbacks(eventCBs)
  local custom::DiffEqBase.CallbackSet = _joinCallbacks(customCallbacks)
  return DiffEqBase.CallbackSet(Any[events.continuous_callbacks..., custom.continuous_callbacks...],
                                Any[custom.discrete_callbacks..., events.discrete_callbacks...])
end


"""
    withProblemCallbacks(problem, buildCallbacks, callbacks) -> problem

`problem` with the model's final event callbacks `callbacks`, ahead of them the
events of the MTK system it was built with (its callbacks other than those of
`buildCallbacks`, the set it was built from). A solve uses the problem's alone:
solve() merges `problem.kwargs[:callback]` with the callbacks it is given, so a
callback in both would run twice. The structural (VSS) paths build their
problems from the build's callbacks, which stay the full set. With the
algebraic step control among `callbacks`, the problem's `isoutofdomain` is its
step-end check (AlgebraicDomainCheck). Every continuous callback moves the
integrator to its events with the held discretes put back (`holdingBack`).
"""
function withProblemCallbacks(problem, buildCallbacks, callbacks)
  local built = Base.IdSet{Any}(_callbackList(buildCallbacks))
  local own = filter(c -> !(c in built), _callbackList(get(problem.kwargs, :callback, nothing)))
  #= With the algebraic step control, its check of a step end before the step is accepted. =#
  local control = _stepControl(callbacks)
  local domain = control === nothing ? NamedTuple() : (; isoutofdomain = AlgebraicDomainCheck(control))
  #= Lazily: a remake of an MTK problem with trivial initialization would
     otherwise run it now, at build time, instead of in the solve. =#
  return ModelingToolkit.SciMLBase.remake(problem; callback = holdingBack(_joinCallbacks(own..., callbacks)),
                                          lazy_initialization = true, domain...)
end
_callbackList(::Nothing) = Any[]
_callbackList(cb::DiffEqBase.CallbackSet) = Any[cb.continuous_callbacks..., cb.discrete_callbacks...]
_callbackList(cb::ModelingToolkit.SciMLBase.DECallback) = Any[cb]

"""
The re-initializations a merged callback can carry for all its components:
NoInit (the state as the affect left it) or nothing (the integrator's own,
BrownFullBasicInit for a DAE: defaultInitializeKwargs). They differ, and
OrdinaryDiffEqCore applies it at every event of the callback, also where it
only moves to the event time (`change_t_via_interpolation!`). The merge
created the callback with nothing for components that asked NoInit (MTK's
events): a full re-solve at each event, at the solve's abstol, and MSL
DifferenceAmplifier stopped with InitialFailure at its ramp's end.
EventReinit (a branch event's re-solve of the algebraic unknowns) has no
state either, so a callback carrying it is as model-independent. HeldBack
(integralDiscretes.jl) wraps one of these and is mergeable as what it wraps.
"""
_mergeableReinit(ia)::Bool = ia === nothing || ia isa ModelingToolkit.SciMLBase.NoInit || ia isa EventReinit

#= Typed callable structs for the merged continuous callback. Typed fields and a
   concrete struct type keep the merged condition/affect inferred (vs a closure
   boxing its captures); the FunctionWrapper in `_eraseContinuousCallbacks` erases
   the outer type for the image bake. =#
struct _MergedContinuousCondition{S}
  subs::S
  offsets::Vector{Int}
  nsub::Int
end

# `integrator` stays untyped: the FunctionWrapper declares it `Any` to keep the
# wrapped callback type model-independent.
# `out` / `u` are AbstractVector, NOT Vector: SciML's VectorContinuousCallback passes
# `out` as a SubArray view of the rootfind buffer. A concrete `Vector{Float64}` arg (here
# or in the FunctionWrapper signature) forces a convert/copy, so writes to `out` land in a
# discarded copy and no crossing is ever detected.
function (c::_MergedContinuousCondition)(out::AbstractVector{Float64}, u::AbstractVector{Float64},
                                         t::Float64, integrator)::Nothing
  local SB = ModelingToolkit.SciMLBase
  for k in 1:c.nsub
    local s = c.subs[k]
    if s isa SB.VectorContinuousCallback
      s.condition(view(out, (c.offsets[k] + 1):c.offsets[k + 1]), u, t, integrator)
    else
      out[c.offsets[k] + 1] = s.condition(u, t, integrator)
    end
  end
  return nothing
end

# One struct serves both affect! and affect_neg! (selected by `neg`). The vector
# affect signature is (integrator, componentIndex).
struct _MergedContinuousAffect{S}
  subs::S
  offsets::Vector{Int}
  lens::Vector{Int}
  nsub::Int
  neg::Bool
end

function (a::_MergedContinuousAffect)(integrator, gidx::Int)::Nothing
  local SB = ModelingToolkit.SciMLBase
  # Map the global 1-based component index to (subIndex, localIndex).
  local k::Int = a.nsub
  local li::Int = a.lens[a.nsub]
  for kk in 1:a.nsub
    if gidx <= a.offsets[kk + 1]
      k = kk
      li = gidx - a.offsets[kk]
      break
    end
  end
  local s = a.subs[k]
  local aff = a.neg ? s.affect_neg! : s.affect!
  aff === nothing && return nothing
  s isa SB.VectorContinuousCallback ? aff(integrator, li) : aff(integrator)
  return nothing
end

#= SciMLBase 3's VectorContinuousCallback has no affect_neg!: its affect! is
   called once per event instant with the events of all components, 0 (none),
   +1 (upcrossing) or -1 (downcrossing). A scalar sub gets its affect! or
   affect_neg! by the sign; a vector sub gets its slice. =#
const _VCC_HAS_AFFECT_NEG = hasfield(ModelingToolkit.SciMLBase.VectorContinuousCallback, :affect_neg!)

struct _MergedContinuousEvents{S}
  subs::S
  offsets::Vector{Int}
  nsub::Int
end

function (m::_MergedContinuousEvents)(integrator, events::AbstractVector)::Nothing
  local SB = ModelingToolkit.SciMLBase
  for k in 1:m.nsub
    local s = m.subs[k]
    local slice = view(events, (m.offsets[k] + 1):m.offsets[k + 1])
    if s isa SB.VectorContinuousCallback
      any(!iszero, slice) && s.affect!(integrator, slice)
    else
      local e = slice[1]
      local aff = e > 0 ? s.affect! : e < 0 ? s.affect_neg! : nothing
      aff === nothing || aff(integrator)
    end
  end
  return nothing
end

# Runs every sub-callback's `initialize` at integration start. Lets a sub carrying a
# custom initialize (e.g. chua's DAE event) collapse WITHOUT dropping it; the merge
# is FunctionWrapper-erased so the VCC's initialize param stays model-independent.
struct _MergedContinuousInitialize{S}
  subs::S
  nsub::Int
end

function (m::_MergedContinuousInitialize)(_, u, t, integrator)::Nothing
  for k in 1:m.nsub
    local s = m.subs[k]
    s.initialize(s, u, t, integrator)
  end
  return nothing
end

"""
    _eraseContinuousCallbacks(cbset)

Collapse the continuous callbacks of a `CallbackSet` into a single
`VectorContinuousCallback` whose combined condition / affect! / affect_neg! are
typed callable structs wrapped in `FunctionWrappers` (integrator typed `Any`)
that dispatch to the original per-component callbacks by index. This removes the
two model-specific axes of the callback type, the tuple arity (number of
continuous callbacks) and the per-event closure types, so the `CallbackSet` type
is constant across models and `solve` can be compiled once and baked into the
image. Per-component event semantics are preserved exactly: each component's own
condition, affect! and affect_neg! are called unchanged. Discrete callbacks are
passed through.

Called at SOLVE time (see `simulateIMTK`) in a settled world, so it collapses any
callable — OM-generated closures and MTK `process_events` `CompiledCondition` /
`FunctionalAffect` alike (the integrator never dispatches on the concrete type).
Returns `cbset` unchanged (no collapse) when there is no continuous callback, or on
any structural surprise: a non-`CallbackSet` argument, a continuous entry that is
neither a scalar `ContinuousCallback` nor a `VectorContinuousCallback`, non-uniform
`rootfind` / `save_positions` across components, or any component carrying event
metadata a flat merge cannot represent (a custom `initialize` / `finalize`, an
`idxs` slice, or a re-initialization other than nothing, NoInit or EventReinit (each also
within a HeldBack), or not the same for all components).
"""
function _eraseContinuousCallbacks(cbset)
  local SB = ModelingToolkit.SciMLBase
  cbset isa SB.CallbackSet || return cbset
  local subs = collect(cbset.continuous_callbacks)
  local dc = cbset.discrete_callbacks
  isempty(subs) && return cbset
  for s in subs
    (s isa SB.ContinuousCallback || s isa SB.VectorContinuousCallback) || return cbset
  end
  #= No parentmodule check: this runs at SOLVE time (see simulateIMTK), in a settled
     world, so MTK process_events callbacks (CompiledCondition / FunctionalAffect,
     RGF-backed) collapse correctly too. The structural guard below is the only safety
     bound the integrator needs (it never dispatches on the concrete callback type). =#
  #= A flat merge is faithful only when no sub-callback carries event metadata the
     merge cannot represent: a custom `finalize` (would be dropped), an `idxs` slice
     (the condition would read the wrong state), or a re-initialization the merged
     callback cannot carry for all of them (`_mergeableReinit`, and the same for
     all: post-event DAE consistency would change). A custom `initialize` IS
     allowed: it is preserved via the merged initialize below (chua's DAE event). =#
  local reinit = subs[1].initializealg
  for s in subs
    (s.finalize === SB.FINALIZE_DEFAULT &&
     s.idxs === nothing &&
     _mergeableReinit(s.initializealg) &&
     typeof(s.initializealg) == typeof(reinit)) || return cbset
  end
  #= A single VectorContinuousCallback applies one rootfind / save_positions to
     every component, so only collapse when these already agree. =#
  local rootfind = subs[1].rootfind
  local savePos = subs[1].save_positions
  for s in subs
    (s.rootfind == rootfind && s.save_positions == savePos) || return cbset
  end
  local lens::Vector{Int} = Int[(s isa SB.VectorContinuousCallback) ? s.len : 1 for s in subs]
  local offsets::Vector{Int} = cumsum(vcat(0, lens))   # offsets[k] = #components before sub k
  local total::Int = offsets[end]
  local nsub::Int = length(subs)
  local condF = _MergedContinuousCondition(subs, offsets, nsub)
  local initF = _MergedContinuousInitialize(subs, nsub)
  local FW = DiffEqBase.FunctionWrapper
  local condW = FW{Nothing, Tuple{AbstractVector{Float64}, AbstractVector{Float64}, Float64, Any}}(condF)
  #= Always FunctionWrapper-wrap the merged initialize (even when every sub uses the
     default) so the VCC's initialize param is the SAME model-independent type whether or
     not a sub carries a custom initialize -> chua and the other models share one type. =#
  local initW = FW{Nothing, Tuple{Any, Any, Any, Any}}(initF)
  local vcc = if _VCC_HAS_AFFECT_NEG
    local affW = FW{Nothing, Tuple{Any, Int}}(_MergedContinuousAffect(subs, offsets, lens, nsub, false))
    local affNW = FW{Nothing, Tuple{Any, Int}}(_MergedContinuousAffect(subs, offsets, lens, nsub, true))
    SB.VectorContinuousCallback(condW, affW, affNW, total;
                                initialize = initW, rootfind = rootfind, save_positions = savePos,
                                initializealg = reinit)
  else
    local evW = FW{Nothing, Tuple{Any, Any}}(_MergedContinuousEvents(subs, offsets, nsub))
    SB.VectorContinuousCallback(condW, evW, total;
                                initialize = initW, rootfind = rootfind, save_positions = savePos,
                                initializealg = reinit)
  end
  return _joinCallbacks(vcc, dc...)
end

"""
    _joinCallbacks(parts...) -> CallbackSet

The callbacks of `parts` (callback sets, callbacks, nothing) in one set, each kind in the order of the parts as
SciMLBase's `CallbackSet(parts...)` orders them, but as two `Vector{Any}`, DiffEqBase's own erased form: one type for
every model. The vararg constructor makes a tuple of the callbacks' types, a new type at each merge of a build, and the
functions given the set or the problem holding it compiled again for each model (2026-11-04, MSL BatchPlant: 91
instances of `split_callbacks`, 4 s; 12 of its translate's 12.8 s of compilation on such types). DiffEqBase's erased
loops call each callback through `invokelatest`, in the order of the set.
"""
function _joinCallbacks(@nospecialize(parts...))::DiffEqBase.CallbackSet
  local continuous = Any[]
  local discrete = Any[]
  for p in parts
    _appendCallbacks!(continuous, discrete, p)
  end
  return DiffEqBase.CallbackSet(continuous, discrete)
end

"""
The continuous and discrete callbacks of `set` appended to `continuous` and `discrete` (none for `nothing`).
"""
_appendCallbacks!(::Vector{Any}, ::Vector{Any}, ::Nothing)::Nothing = nothing
function _appendCallbacks!(continuous::Vector{Any}, discrete::Vector{Any}, set::DiffEqBase.CallbackSet)::Nothing
  append!(continuous, set.continuous_callbacks)
  append!(discrete, set.discrete_callbacks)
  return nothing
end
_appendCallbacks!(continuous::Vector{Any}, ::Vector{Any}, @nospecialize(cb::ModelingToolkit.SciMLBase.AbstractContinuousCallback))::Nothing =
  (push!(continuous, cb); nothing)
_appendCallbacks!(::Vector{Any}, discrete::Vector{Any}, @nospecialize(cb::ModelingToolkit.SciMLBase.AbstractDiscreteCallback))::Nothing =
  (push!(discrete, cb); nothing)

"""
    _ErasedCall{R}(f)

A function of a model's callback in an untyped field: called with any arguments, it calls `f` with them (a dispatch
at run time; the model's function is compiled for the arguments it gets), its value converted to `R` (`Nothing`:
ignored). Its type is the same for every model (`_erasedCallback`). Not a FunctionWrapper: one of those compiles a C
function for each wrapped function's type when it is made (at the translation), and its constructor specialized on it.
"""
struct _ErasedCall{R} <: Function
  f::Any
  _ErasedCall{R}(@nospecialize(f)) where {R} = new{R}(f)
end

(c::_ErasedCall{Nothing})(args...)::Nothing = (c.f(args...); nothing)
(c::_ErasedCall{Bool})(args...)::Bool = convert(Bool, c.f(args...))

"""
    _erasedHook(f)

`f` as an `_ErasedCall{Nothing}`; SciMLBase's default hooks as they are (one type for every model already, and
`save_final_discretes!` compares a finalize hook with its default).
"""
_erasedHook(f::typeof(ModelingToolkit.SciMLBase.INITIALIZE_DEFAULT))::typeof(ModelingToolkit.SciMLBase.INITIALIZE_DEFAULT) = f
_erasedHook(f::typeof(ModelingToolkit.SciMLBase.FINALIZE_DEFAULT))::typeof(ModelingToolkit.SciMLBase.FINALIZE_DEFAULT) = f
_erasedHook(@nospecialize(f))::_ErasedCall{Nothing} = _ErasedCall{Nothing}(f)

"""
    _erasedCallback(cb)

`cb` with its condition and affect! as `_ErasedCall`s and its hooks through `_erasedHook`, its other fields as they are
(`_erasedCallbacks`); not specialized on the callback's type (one per model).
"""
function _erasedCallback(@nospecialize(cb::ModelingToolkit.SciMLBase.DiscreteCallback))::ModelingToolkit.SciMLBase.DiscreteCallback
  return ModelingToolkit.SciMLBase.DiscreteCallback(
    _ErasedCall{Bool}(cb.condition), _ErasedCall{Nothing}(cb.affect!),
    _erasedHook(cb.initialize), _erasedHook(cb.finalize), cb.save_positions, cb.initializealg,
    cb.saved_clock_partitions, cb.initialize_save_discretes)
end

function _erasedCallback(@nospecialize(cb::ModelingToolkit.SciMLBase.VectorContinuousCallback))::ModelingToolkit.SciMLBase.VectorContinuousCallback
  #= the condition writes into `out` (a view of the root finder's buffer): passed as it is =#
  return ModelingToolkit.SciMLBase.VectorContinuousCallback(
    _ErasedCall{Nothing}(cb.condition), _ErasedCall{Nothing}(cb.affect!), cb.len,
    _erasedHook(cb.initialize), _erasedHook(cb.finalize), cb.idxs, cb.rootfind, cb.interp_points, cb.save_positions,
    cb.dtrelax, cb.abstol, cb.reltol, cb.repeat_nudge, cb.initializealg, cb.saved_clock_partitions,
    cb.maybe_discontinuity, cb.initialize_save_discretes)
end

"""
    _erasedCallbacks(cbs) -> CallbackSet

The array code's callbacks `cbs` (each a DiscreteCallback or a VectorContinuousCallback) in one set (`_joinCallbacks`),
each erased (`_erasedCallback`): one callback type for every model. The solver's callback functions take a callback as
an argument (`find_callback_time`, `apply_discrete_callback!`, the root finder's zero function) and were compiled
again for each model's own function types: 0.3-0.8 s of a model's first simulate (MSL CoupledClutches 0.76 s,
DCPM_Start 0.56 s), 5.3 s of EngineV6's with its event code. OrdinaryDiffEqCore wraps the functions of a callback
itself only where its hooks are the defaults (`_despecialize_callbacks!`); the array code's callbacks have their own
(`_startHysteresis!`, `_restoreStart!`, `_finiteFirstStep!`, ...).
"""
_erasedCallbacks(cbs::Vector{Any})::DiffEqBase.CallbackSet = _joinCallbacks(Any[_erasedCallback(cb) for cb in cbs]...)

"""
    _eraseCallbackSet(cbset)

`cbset` (a `CallbackSet`, one callback or nothing) for the solve: its continuous callbacks collapsed
(`_eraseContinuousCallbacks`), then the erased set of `_joinCallbacks`. The integrator's type then no longer holds the
tuple of the model's callbacks, so `solve` and the initialization compile once per process, not once per model
(2026-11-04: 0.6-0.9 s of `solve!` and 0.25 s of `initialize_dae!` per model). A solve that merges another callback set
with it (a `callback` keyword) splats it back into tuples: correct, only specialized again.
"""
_eraseCallbackSet(@nospecialize(cbset))::DiffEqBase.CallbackSet = _joinCallbacks(_eraseContinuousCallbacks(cbset))


"""
    _toFloat64(val; resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)

Convert a value to Float64, handling Symbolics.Num wrappers, constant symbolic
expressions, and parameter references (resolved via resolvedParams dict).
"""
function _toFloat64(val; resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)
  local resolved = _tryToFloat64(val; resolvedParams=resolvedParams)
  resolved === nothing || return resolved
  @warn "DirectRHS: could not convert value to Float64, using 0.0" val=val type=typeof(val)
  return 0.0
end

function _tryToFloat64(val; resolvedParams::Union{Dict{String,Float64},Nothing}=nothing)::Union{Float64, Nothing}
  local cv = _constantNumber(val)
  cv === nothing || return Float64(cv)
  local unwrapped = val isa Symbolics.Num ? Symbolics.unwrap(val) : val
  # The free variables: time, parameters by name; a constant term is folded at the end
  local freeVars = try
    Symbolics.get_variables(unwrapped)
  catch _e
    OMBackend._fallback(_e, :_tryToFloat64_1)
    return nothing
  end
  #= A start value reading time: the build's start time, SC.BUILD_START_TIME[] (u0 is built
     once; _startTimeGuard refuses another start time). =#
  local timeVars::Vector{Any} = Any[v for v in freeVars if isIndependentVariable(v)]
  if !isempty(timeVars)
    local t0::Float64 = SC.BUILD_START_TIME[]
    return _tryToFloat64(Symbolics.substitute(unwrapped, Dict{Any, Any}(v => t0 for v in timeVars));
                         resolvedParams = resolvedParams)
  end
  if resolvedParams !== nothing
    # Direct name lookup (handles bare parameter references)
    local key::Union{Nothing, String} = variableName(val)
    haskey(resolvedParams, key) && return resolvedParams[key]
    # Substitute known parameters into the expression
    if !isempty(freeVars)
      local subDict::Dict{Any,Any} = Dict{Any,Any}()
      for fv in freeVars
        local fvValue::Union{Nothing, Float64} = get(resolvedParams, variableName(fv), nothing)
        fvValue === nothing || (subDict[fv] = fvValue)
      end
      if !isempty(subDict)
        local resolved = Symbolics.substitute(unwrapped, subDict)
        local cval = _constantNumber(resolved)
        cval === nothing || return Float64(cval)
        local rv = resolved isa Symbolics.Num ? Symbolics.unwrap(resolved) : resolved
        local vextract = Symbolics.value(rv)
        vextract isa Number && return Float64(vextract)
        #= A call the substitution does not fold (`floor(2.7)` of the start
           `integer(p27)`: the fixed state started at 0.0). =#
        local folded = _evalConstantTerm(rv)
        folded isa Number && return Float64(folded)
      end
    end
  end
  isempty(freeVars) && (local folded = _evalConstantTerm(unwrapped); folded isa Number) && return Float64(folded)
  return nothing
end

"""
An initialization equation on der(der(x)) (Differential(t, 2)) was taken as
one on der(x): its order is not checked where the state is matched.
Refused, as OpenModelica does.
"""
function _requireFirstOrder(@nospecialize(lhs), eq)
  local op = SymbolicUtils.operation(lhs)
  local order = hasproperty(op, :order) ? getproperty(op, :order) : 1
  order == 1 || OMBackend.unsupported("an initial equation on a derivative of order $(order)", string(eq))
  return nothing
end

"""
    substituteDerivatives(expr, eqs)

`expr` with each derivative `D(x)` replaced by the right side of its explicit
equation `D(x) ~ f` among `eqs`; nothing when a derivative has none.
"""
function substituteDerivatives(expr, eqs)
  local SU = Symbolics.SymbolicUtils
  local subs = Dict{Any, Any}()
  for eq in eqs
    local l = Symbolics.unwrap(eq.lhs)
    SU.iscall(l) && SU.operation(l) isa Symbolics.Differential && (subs[l] = eq.rhs)
  end
  local r = isempty(subs) ? expr : Symbolics.substitute(expr, subs)
  return _hasDerivative(Symbolics.unwrap(r)) ? nothing : r
end

function _hasDerivative(@nospecialize(x))::Bool
  local SU = Symbolics.SymbolicUtils
  SU.iscall(x) || return false
  SU.operation(x) isa Symbolics.Differential && return true
  return any(_hasDerivative, SU.arguments(x))
end

"""
Whether a value reads a variable that is neither time nor a resolved parameter.
"""
function _readsUnknowns(@nospecialize(val), resolvedParams)::Bool
  local u = val isa Symbolics.Num ? Symbolics.unwrap(val) : val
  u isa Number && return false
  local vars = try
    Symbolics.get_variables(u)
  catch e
    OMBackend._fallback(e, :_readsUnknowns)
    return true
  end
  return any(v -> !isIndependentVariable(v) && (resolvedParams === nothing || !haskey(resolvedParams, variableName(v))), vars)
end

"""
A symbolic term without variables, evaluated by applying its operations to
its evaluated arguments; nothing where it has a variable.
"""
function _evalConstantTerm(@nospecialize(x))
  local u = x isa Symbolics.Num ? Symbolics.unwrap(x) : x
  u isa Number && return u
  local v = Symbolics.value(u)
  v isa Number && return v
  Symbolics.SymbolicUtils.iscall(u) || return nothing
  local args = Any[_evalConstantTerm(a) for a in Symbolics.SymbolicUtils.arguments(u)]
  any(a -> a === nothing, args) && return nothing
  return try
    Symbolics.SymbolicUtils.operation(u)(args...)
  catch e
    OMBackend._fallback(e, :_evalConstantTerm)
    nothing
  end
end
