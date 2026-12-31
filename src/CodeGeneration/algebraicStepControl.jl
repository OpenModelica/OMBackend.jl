#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2026, Open Source Modelica Consortium (OSMC),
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

#= The algebraic unknowns of a mass-matrix DAE solved with a Rodas method.

   A stiffly accurate Rosenbrock step (Rodas5P) satisfies the algebraic
   equations only in their linearization, and only at its end, so its
   embedded error estimate is zero for the algebraic unknowns:
   - It does not see their variation between the step ends. An algebraic
     unknown driven by time grows steps by 10 each (x' = 0, 0 = y - 100 sin t:
     6 steps over [0, 10], a dense output wrong by 200). Events on such a
     variable are located on that dense output: a friction element held by a
     time-varying torque missed a short excess over its breakaway limit, or
     found it late.
   - At the step end they satisfy nonlinear algebraic equations only to the
     local error. OpenModelica computes algebraic variables from the states at
     every step; here an assert such as the MSL GasForce's `s_rel <= L + 1e-12`
     saw a piston 6.6e-9 past its stroke.

   So after each accepted step:
   1. The dense output of the algebraic unknowns at three points of the step
      is compared with the algebraic equations there: one Newton correction
      on the algebraic rows (differential unknowns kept) is the error of the
      interpolant there. Scaled by the tolerances like the solver's own error,
      the largest caps the next step as a step-size controller would. The
      accepted step stays; what follows is kept accurate (steps are not
      rejected, so an error within one step is not bounded, only the next
      steps are).
   2. The algebraic unknowns at the step end are projected onto their
      equations (Newton with the Jacobian of step 1; where that does not
      converge, with the Jacobian at each iterate). A Rodas step starts from
      the state alone (no FSAL derivative, no history), so this needs no
      restart.
   3. Before a step is accepted (the solve's `isoutofdomain`,
      AlgebraicDomainCheck): a step end where the algebraic equations do not
      evaluate to finite numbers is rejected, and the solver retries with a
      smaller step. The error estimate and step 2 cannot catch it: an
      unknown that ran off to 1e176 sets its own error scale, and no Newton
      recovers from there. Only that: a step end merely far from the
      equations stands, as one past an event whose re-solve fixes it.
   Other methods control the algebraic error themselves (BDF through its
   predictor) or keep state a changed step end would not match, so only Rodas
   methods use it. Its work arrays belong to one solve at a time: parallel
   solves of one build need their own callbacks (as the event callbacks do). =#

"""
    AlgebraicStepControl

The DiscreteCallback condition that does the work after each accepted step
(see the top of the file), with its work arrays. `isStepControl` tells it
from event callbacks.
"""
mutable struct AlgebraicStepControl
  rows::Vector{Int}          # the algebraic rows, which are also the algebraic unknowns
  active::Bool               # this solve: a Rodas method, adaptive, the mass-matrix form
  work::Any                  # this solve's AlgebraicWork (the state's element type), or nothing
  capDt::Float64             # the step and its error when the current run of caps began (0: no run)
  capErr::Float64
  floorErr::Float64          # an error that did not shrink with the step: errors up to twice it do not cap
  lastDt::Float64            # the last capped step and its error (0: the last step was not capped)
  lastErr::Float64
  model::Any                 # this solve's right-hand side and parameters (f, p), for AlgebraicDomainCheck (it
                             # gets only the state); not the integrator, which holds the solution: kept in the
                             # model module's problem, every model's last solution stayed (MSL Magnetic
                             # ThreePhaseTransformerWithRectifier: 3.3 GB after its run)
  shrinking::Int             # accepted steps in a row, each shorter than the one before (_followFold!)
  previousDt::Float64        # the last accepted step
  runDt::Float64             # the step before the run of shrinking steps, and the algebraic unknowns at its end
  runStart::Vector{Float64}
  nextTry::Float64           # the step at or below which the run's next continuation is tried
end

AlgebraicStepControl(rows::Vector{Int}) = AlgebraicStepControl(rows, false, nothing, 0.0, 0.0, 0.0, 0.0, 0.0, nothing,
                                                               0, 0.0, 0.0, zeros(length(rows)), 0.0)

#= A solve's work arrays, concretely typed: the work after a step runs behind
   one dynamic dispatch (_control!). The fields were `Any` (a dispatch per
   access), the factorization and each solve allocated, and a sparse
   Jacobian's algebraic block was read entry by entry with a search each
   (item 3 of the consolidation: 77 % of the MSL AIMC_DOL's solve). =#
struct AlgebraicWork{V<:AbstractVector, G<:AbstractVector, M<:AbstractMatrix, JC, JV}
  u::V                       # a state inside the step or at its end
  f0::V                      # f at u
  f1::V                      # f with one algebraic unknown perturbed
  g::G                       # f[rows]
  correction::G              # a Newton correction of the algebraic unknowns
  J::M                       # d f[rows] / d u[rows] at the step's midpoint, factorized in place
  jac::JC                    # the full Jacobian when the problem has one (f.jac), else nothing
  jacValues::JV              # its stored values (a sparse Jacobian's nonzeros, a dense one's elements)
  pick::Vector{Int}          # where each entry of J (column-major) is in jacValues; 0: not stored (zero)
end

"""
    isStepControl(callback) -> Bool

Whether a callback is the algebraic step control of a mass-matrix build
(`withAlgebraicStepControl`), not an event callback.
"""
isStepControl(@nospecialize(cb)) = cb isa DiffEqBase.DiscreteCallback && cb.condition isa AlgebraicStepControl

"""
    NotAnEvent(f)

The condition `f` of a callback that is no event of the model: it changes no variable at an instant of the model's
own (assert checks, a run's bookkeeping: its start state, its first step, the delays' histories, the loops' roots).
Called as `f`, specialized on the arguments' types: unspecialized (`args...`), its call of `f` was inferred on `Any`
arguments, and with it what `f` calls (MSL EngineV6's assert crossings: the rows of the asserts, the solves of its
algebraic loops and their residual functions, again for abstract arguments). [`isEventCallback`](@ref) tells such
callbacks from events.
"""
struct NotAnEvent{F} <: Function
  f::F
end

(c::NotAnEvent)(args::Vararg{Any, N}) where {N} = c.f(args...)

"""
    isEventCallback(callback) -> Bool

Whether `callback` (of [`getMTKProblem`](@ref OMBackend.getMTKProblem)'s or [`eventCallbacks`](@ref OMBackend.eventCallbacks)'
callbacks, or of a problem's) is an event
of the model: a relation's crossing, a when-condition, a sample, a delay's jump, a structural change. False for the
algebraic step control ([`isStepControl`](@ref)), the assert checks and a run's bookkeeping callbacks (`NotAnEvent`).
Counting the event callbacks of a model, one callback can hold several events (a vector of crossings). A solved
problem's continuous callbacks merged into one (`_eraseContinuousCallbacks`) are an event where one of them is.
"""
function isEventCallback(@nospecialize(cb))::Bool
  cb isa Union{DiffEqBase.DiscreteCallback, DiffEqBase.ContinuousCallback, DiffEqBase.VectorContinuousCallback} ||
    return false
  local condition::Any = _conditionFunction(cb.condition)
  condition isa _MergedContinuousCondition && return any(isEventCallback, condition.subs)
  return !(condition isa AlgebraicStepControl || condition isa NotAnEvent)
end

"""
    relationStepKwargs(problem, kwargs, tspan) -> NamedTuple

The largest step of a scalarized model's solve with crossing events (its continuous event callbacks) or `delay()`
(`delays`), unless the caller gives one: the span over OpenModelica's 500 output intervals, where OpenModelica's solver
stops (DASSL steps to each output point). The crossing functions are checked at least as often as OpenModelica checks
them: a hysteresis on a sine that dips below its lower limit for 8 s every 180 s, no states: the first steps grew past
100 s and the first dip at 130.9 fell between the checks. The values between the step ends come from the dense output:
a kink of an algebraic variable inside a step (a limiter reached, `noEvent`) is rounded there. Buildings CHPs
EnergyConversion: with the array code's bound (`ArrayPreserveDE._stepKwargs`, 9/500 of the span: 54 s) the fuel flow
at 420 s was 0.00415 (Dymola and omc 0.00428, step ends 409 and 463 s). The delay's history holds its argument at the
step ends, linear between them: off by h^2/8 times the argument's second derivative. Buildings ReliefFan's moving
average `(mu - delay(mu, 300))/300` (mu the integral of a ramp) was 0.009 high with steps of 50 s (omc 0.00016, steps
of 7.2 s): its damper closed 1.7 s late.
"""
function relationStepKwargs(problem, kwargs::Base.Pairs, tspan; delays::Bool = false)::NamedTuple
  local span::Tuple{Float64, Float64} = (Float64(tspan[1]), Float64(tspan[2]))
  (haskey(kwargs, :dtmax) || span[2] == span[1]) && return (;)
  local bound::NamedTuple = (; dtmax = abs(span[2] - span[1]) / ArrayPreserveDE.OUTPUT_INTERVALS)
  delays && return bound
  local callbacks = hasproperty(problem, :kwargs) ? get(problem.kwargs, :callback, nothing) : nothing
  local crossings::Bool = any(cb -> cb isa Union{DiffEqBase.ContinuousCallback, DiffEqBase.VectorContinuousCallback} &&
                                    isEventCallback(cb), _callbackList(callbacks))
  return crossings ? bound : (;)
end

"A callback's condition behind the wrappers of a type-erased callback (`_ErasedCall`, a FunctionWrapper)."
_conditionFunction(@nospecialize(c))::Any =
  c isa _ErasedCall ? c.f : c isa DiffEqBase.FunctionWrapper ? c.obj[] : c

#= Exponent of the step-size rule: the dense output's error is taken to grow
   like dt^4. Limits of the factor on the next step, as a step-size
   controller's. Where in the step the dense output is checked (its error
   peaks near 0.8 of a Rodas5P step, not at the midpoint). The projection's
   Newton iterations (with the check's Jacobian, so they converge linearly;
   then with the Jacobian at each iterate) stop below this fraction of the
   tolerance, near a nonlinear solver's
   accuracy: a relation or assert at a threshold must not see the step's
   error; or where the correction is round-off. =#
const _ALGEBRAIC_ERROR_ORDER = 4
const _ALGEBRAIC_STEP_FACTORS = (0.2, 10.0)
const _ALGEBRAIC_CHECK_POINTS = (0.2, 0.5, 0.8)
const _PROJECTION_TOLERANCE = 1.0e-6
const _PROJECTION_ITERATIONS = 8

"""
The algebraic rows of a diagonal mass matrix, or none (an ODE, a
DAEFunction, a mass matrix that mixes rows).
"""
function _algebraicRows(f)
  hasproperty(f, :mass_matrix) || return Int[]
  local mm = f.mass_matrix
  mm isa LinearAlgebra.UniformScaling && return Int[]
  LinearAlgebra.isdiag(mm) || return Int[]
  return Int[i for i in axes(mm, 1) if iszero(mm[i, i])]
end

"""
A Rodas method: a Rosenbrock method that starts each step from the state
alone, no FSAL derivative (OrdinaryDiffEqCore's `isfsal` trait: Rodas3P ...
Rodas6P; not Rosenbrock23, Rodas3 or Rodas3d, whose steps reuse the last
derivative).
"""
_isRodas(alg) = alg isa OrdinaryDiffEq.OrdinaryDiffEqCore.OrdinaryDiffEqRosenbrockAdaptiveAlgorithm &&
                !OrdinaryDiffEq.OrdinaryDiffEqCore.isfsal(alg)

const _SparseArrays = Symbolics.SparseArrays

"""
Where the entries of jac[rows, rows] are stored (column-major over J):
an index into a sparse Jacobian's nonzeros (0 where it stores none), or a
dense one's linear index.
"""
function _jacobianPick(jac, rows::Vector{Int})::Vector{Int}
  local pick = Vector{Int}(undef, length(rows)^2)
  local n = 0
  for k in rows, r in rows
    n += 1
    pick[n] = _storedIndex(jac, r, k)
  end
  return pick
end

"`_jacobianPick` of a sparse Jacobian: each column's stored entries read once, not searched for every row."
function _jacobianPick(jac::_SparseArrays.AbstractSparseMatrixCSC, rows::Vector{Int})::Vector{Int}
  local n::Int = length(rows)
  local pick::Vector{Int} = zeros(Int, n * n)
  local place::Vector{Int} = zeros(Int, size(jac, 1))   # each row's place in `rows`; 0: not one of them
  for (i, r) in enumerate(rows)
    place[r] = i
  end
  local rv = _SparseArrays.rowvals(jac)
  for (j, k) in enumerate(rows), idx in _SparseArrays.nzrange(jac, k)
    local i::Int = place[rv[idx]]
    i == 0 || (pick[(j - 1) * n + i] = idx)
  end
  return pick
end
_storedIndex(jac::AbstractMatrix, r::Int, k::Int) = LinearIndices(jac)[r, k]
function _storedIndex(jac::_SparseArrays.AbstractSparseMatrixCSC, r::Int, k::Int)
  local rv = _SparseArrays.rowvals(jac)
  for idx in _SparseArrays.nzrange(jac, k)
    rv[idx] == r && return idx
  end
  return 0
end
_storedValues(jac::_SparseArrays.AbstractSparseMatrixCSC) = _SparseArrays.nonzeros(jac)
_storedValues(jac::AbstractMatrix) = vec(jac)

"""
At the start of a solve: whether it applies (a Rodas method with adaptive
steps on the mass-matrix form: a DAE solver gets the residual form), and
work arrays of the state's element type (dual numbers under ForwardDiff).
"""
function _startStepControl!(c::AlgebraicStepControl, integrator)
  local f = hasproperty(integrator, :f) ? integrator.f : nothing
  c.active = f !== nothing && hasproperty(integrator, :alg) && _isRodas(integrator.alg) &&
             integrator.opts.adaptive && _algebraicRows(f) == c.rows
  c.active || return nothing
  c.capDt = 0.0; c.capErr = 0.0; c.floorErr = 0.0; c.lastDt = 0.0; c.lastErr = 0.0
  c.shrinking = 0; c.previousDt = 0.0; c.runDt = 0.0
  c.model = (integrator.f, integrator.p)
  local u = integrator.u
  local n = length(c.rows)
  local fjac = hasproperty(f, :jac) ? f.jac : nothing
  local jac = fjac === nothing ? nothing :
              (hasproperty(f, :jac_prototype) && f.jac_prototype !== nothing ? similar(f.jac_prototype, eltype(u)) :
                                                                              similar(u, length(u), length(u)))
  c.work = AlgebraicWork(similar(u), similar(u), similar(u), similar(u, n), similar(u, n), similar(u, n, n),
                         jac, jac === nothing ? nothing : _storedValues(jac),
                         jac === nothing ? Int[] : _jacobianPick(jac, c.rows))
  return nothing
end

"""
The absolute tolerance of an algebraic unknown that a solve controlling the error of its states only leaves out
(mtkCodeGeneration.jl `defaultToleranceKwargs`, OMBACKEND_STATES_ERROR_CONTROL): the step's error estimate divides
by it, which makes the unknown's entry 0, as Inf would. Told apart from the Inf of a derivative unknown: the checks
of the algebraic unknowns here and at events (`_scaledNorm`, `_jumpFold!`) take the solve's own tolerance for it
(`_abstolAt`). With Inf they took none: the step control's cap, its projection's check and the event re-solve's
tolerance test were off.
"""
const STATES_ONLY_ABSTOL = 1.0e300

"""
    _abstolAt(abstol, k, solveAbstol) -> tolerance

The absolute tolerance of unknown `k` in the checks of the algebraic unknowns: `solveAbstol` (`_solveAbstol`) for one
the error control on the states leaves out (`STATES_ONLY_ABSTOL`), else the solve's.
"""
_abstolAt(abstol::Number, k::Int, solveAbstol) = abstol
_abstolAt(abstol::AbstractVector, k::Int, solveAbstol) = (local a = abstol[k]; a == STATES_ONLY_ABSTOL ? solveAbstol : a)

"""
The tolerance-scaled RMS norm of a correction of the algebraic unknowns at u.
"""
function _scaledNorm(rows::Vector{Int}, integrator, correction, u)
  local abstol = integrator.opts.abstol
  local reltol = integrator.opts.reltol
  local solveAbstol = _solveAbstol(integrator)
  local total = zero(real(eltype(u)))
  for (i, k) in enumerate(rows)
    local scale = _abstolAt(abstol, k, solveAbstol) + (reltol isa Number ? reltol : reltol[k]) * abs(u[k])
    total += (correction[i] / scale)^2
  end
  return sqrt(total / length(rows))
end

"""
f[rows] at (w.u, t) into w.g.
"""
_algebraicResidual!(w::AlgebraicWork, rows::Vector{Int}, integrator, t) = _algebraicResidualOf!(w, rows, integrator.f, integrator.p, t)

"""
f[rows] at (w.u, t), with the right-hand side `f` and parameters `p`, into w.g.
"""
function _algebraicResidualOf!(w::AlgebraicWork, rows::Vector{Int}, f, p, t)
  f(w.f0, w.u, p, t)
  for (i, r) in enumerate(rows)
    w.g[i] = w.f0[r]
  end
  return w.g
end

"""
d f[rows] / d u[rows] at (w.u, t) into w.J: from the problem's Jacobian
when it has one, else by forward differences; factorized in place. The
factorization, or nothing when singular.
"""
function _algebraicJacobian!(w::AlgebraicWork, rows::Vector{Int}, integrator, t)
  local f = integrator.f
  local p = integrator.p
  if w.jac !== nothing
    f.jac(w.jac, w.u, p, t)
    local vals = w.jacValues
    for (n, idx) in enumerate(w.pick)
      w.J[n] = idx == 0 ? zero(eltype(w.J)) : vals[idx]
    end
  else
    f(w.f0, w.u, p, t)
    for (j, k) in enumerate(rows)
      local uk = w.u[k]
      local h = sqrt(eps(Float64)) * max(1.0, abs(uk))
      w.u[k] = uk + h
      f(w.f1, w.u, p, t)
      w.u[k] = uk
      for (i, r) in enumerate(rows)
        w.J[i, j] = (w.f1[r] - w.f0[r]) / h
      end
    end
  end
  local F = LinearAlgebra.lu!(w.J; check = false)
  return LinearAlgebra.issuccess(F) ? F : nothing
end

"""
The largest error of the dense output of the algebraic unknowns at the
check points of the last step, in the solver's error norm (1 is the
tolerance), and the factorized Jacobian at the midpoint (nothing when
singular or when the step has no length).
"""
function _algebraicError!(w::AlgebraicWork, rows::Vector{Int}, integrator)
  local t0 = integrator.tprev
  local dt = integrator.t - t0
  local zeroErr = zero(real(eltype(w.u)))
  #= A step of no length (at a tstop) has no interpolation of its own. =#
  abs(dt) <= 8 * eps(max(abs(t0), 1.0)) && return (zeroErr, nothing)
  integrator(w.u, t0 + dt / 2)
  local F = _algebraicJacobian!(w, rows, integrator, t0 + dt / 2)
  F === nothing && return (zeroErr, nothing)   # singular: nothing to judge
  local err = zeroErr
  for θ in _ALGEBRAIC_CHECK_POINTS
    local tθ = t0 + θ * dt
    integrator(w.u, tθ)
    LinearAlgebra.ldiv!(w.correction, F, _algebraicResidual!(w, rows, integrator, tθ))
    err = max(err, _scaledNorm(rows, integrator, w.correction, w.u))
  end
  return (err, F)
end

"""
Newton on the algebraic rows at the step end, differential unknowns kept:
first with the Jacobian of the step's midpoint (step 1's factorization `F`),
then, where that does not converge, again from the step end with the Jacobian
at each iterate. Kept only if one of them converges; the state is left as it
was otherwise.

The midpoint's Jacobian converges only linearly, and not within
`_PROJECTION_ITERATIONS` where the algebraic Jacobian changes much over the
step. MSL RevoluteConstraint: at reltol 1e-6 the body's w_a[1] (omc: 0)
reached 6.0e-7, outside its validation tube (~4e-7); 1.1e-8 with the second
Newton. At reltol 1e-3, 4 of its 51 step ends stayed unprojected (an algebraic
residual up to 1e-2).
"""
function _projectStepEnd!(w::AlgebraicWork, rows::Vector{Int}, F, integrator)
  F === nothing && return nothing
  local u = integrator.u
  copyto!(w.u, u)
  local converged::Bool = false
  for _ in 1:_PROJECTION_ITERATIONS
    local step = _projectionStep!(w, rows, F, integrator)
    isfinite(step) || break
    converged = step < _PROJECTION_TOLERANCE
    converged && break
  end
  if !converged
    copyto!(w.u, u)
    converged = _newtonFromStepEnd!(w, rows, integrator)
  end
  converged || return nothing
  for k in rows
    u[k] = w.u[k]
  end
  return nothing
end

"""
Newton on the algebraic rows from w.u (the step end), with the Jacobian at
each iterate. Whether it converged; w.u then holds the projection. It stops
where the correction does not shrink, so a step end it cannot reach costs two
Jacobians, not `_PROJECTION_ITERATIONS`.
"""
function _newtonFromStepEnd!(w::AlgebraicWork, rows::Vector{Int}, integrator)::Bool
  local previous = zero(real(eltype(w.u)))
  for iteration in 1:_PROJECTION_ITERATIONS
    local J = try
      _algebraicJacobian!(w, rows, integrator, integrator.t)
    catch err
      #= The model's right-hand side threw at the iterate. =#
      OMBackend._fallback(err, :algebraicProjection)
      return false
    end
    J === nothing && return false
    local step = _projectionStep!(w, rows, J, integrator)
    isfinite(step) || return false
    step < _PROJECTION_TOLERANCE && return true
    (iteration == 1 || step < previous) || return false
    previous = step
  end
  return false
end

"""
One Newton iteration on the algebraic rows at (w.u, integrator.t) with the
factorization `F`: w.u corrected. The correction's norm scaled by the
tolerances (`_scaledNorm`); zero where it is round-off, NaN where the
model's residual threw.
"""
function _projectionStep!(w::AlgebraicWork, rows::Vector{Int}, F, integrator)
  try
    LinearAlgebra.ldiv!(w.correction, F, _algebraicResidual!(w, rows, integrator, integrator.t))
  catch err
    #= The model's residual threw (a singular factorization is `nothing`). =#
    OMBackend._fallback(err, :algebraicProjection)
    return convert(real(eltype(w.u)), NaN)
  end
  local correction = w.correction
  local roundoff::Bool = true
  for (i, k) in enumerate(rows)
    w.u[k] -= correction[i]
    roundoff &= abs(correction[i]) <= 16 * eps(max(abs(w.u[k]), 1.0))
  end
  local step = _scaledNorm(rows, integrator, correction, w.u)
  return roundoff ? zero(step) : step
end

"""
The condition of the callback: the work, before the integrator saves the
step (a DiscreteCallback's affect would run after the save, which would
keep the unprojected step end). It never fires. Not after a continuous
event: the event iteration solves the algebraic unknowns then.
"""
function (c::AlgebraicStepControl)(_, _, integrator)
  c.active || return false
  _continuousEventFired(integrator) && return (_endFoldRun!(c); false)
  _control!(c, c.work, integrator)
  return false
end

function _control!(c::AlgebraicStepControl, w::AlgebraicWork, integrator)
  local dt = integrator.t - integrator.tprev
  local (err, F) = _algebraicError!(w, c.rows, integrator)
  if isfinite(err) && err > 0
    #= An error floor: since a run of caps began the step has at least halved
       and the error has not (it falls like dt^4 where the step causes it). It
       does not come from the step (the MSL SMPM_Braking's dummy derivative
       row: 1.7e-5 at every step size), and capping on it would shrink the
       step until maxiters. =#
    c.capErr > 0 && abs(dt) <= 0.5 * c.capDt && err >= 0.5 * c.capErr && (c.floorErr = max(c.floorErr, err))
    #= Nor one that falls slower than dt^2 from the last capped step (MSL R134a2 with p and h its volumes'
       states: the derivative unknown der(p), ~1e7 and fast, fell like dt; capped from its first error of 2.3e5,
       the steps went to 1e-12 and stayed). =#
    c.lastDt > 0 && abs(dt) <= 0.5 * c.lastDt && err > c.lastErr * (abs(dt) / c.lastDt)^2 && (c.floorErr = max(c.floorErr, err))
    local capped = false
    if err > 2 * c.floorErr
      local (lo, hi) = _ALGEBRAIC_STEP_FACTORS
      local factor = clamp(0.9 * err^(-1 / _ALGEBRAIC_ERROR_ORDER), lo, hi)
      local cap = abs(dt) * factor
      if cap < abs(integrator.dtpropose)
        ModelingToolkit.SciMLBase.set_proposed_dt!(integrator, sign(dt) * cap)
        capped = true
      end
    end
    if !capped
      c.capDt = 0.0; c.capErr = 0.0
    elseif c.capErr == 0
      c.capDt = abs(dt); c.capErr = err
    end
    (c.lastDt, c.lastErr) = capped ? (abs(dt), err) : (0.0, 0.0)
  end
  _projectStepEnd!(w, c.rows, F, integrator)
  _followFold!(c, integrator, dt)
  return nothing
end

#= A fold of the algebraic equations: the branch the algebraic unknowns are on ends (two roots meet and vanish), and
   the solution goes on on another branch. Buildings' flow-controlled pump at its speed's zero (Characteristics.pressure,
   r_N its unknown): dp(r_N) has a local maximum 0 at r_N = 0 and a minimum some ten Pa below 0 at r_N ~ 0.03 (the
   curve regularized below delta = 0.05). When the circuit's dp falls below that minimum, r_N has no root near its
   value; omc's nonlinear solver, from its extrapolated start, finds r_N's other root (ETS HeatRecoveryHeatPump's pumEva
   0.215 -> -0.204 between 26325 and 26330 s). A Rodas step solves the algebraic equations linearized, so it follows
   the branch to its end: the steps shrank from 0.39 s to 3e-8 s and the run stopped there (Unstable).
   So after a run of shrinking steps (`_FOLD_RUN_STEPS`, the step down to `_FOLD_RUN_SHRINK` of the one before the run)
   the algebraic unknowns are continued past their end: their move over the run extrapolated (`_FOLD_EXTRAPOLATIONS`
   times it: the other root can be far, y^3 - y = x's at its fold y = 0.577 is -1.155, 55 times the run's move), and
   damped Newton from there (`_foldNewton!`). A root on the far side is kept: one unknown
   at least `_FOLD_DISTANCE` tolerances from its value, in the direction of its move over the run and by a quarter of
   that move at least. Not the whole move's norm: unknowns that do not jump can dominate it (ETS pumCon's fold: the
   valves' dp moved 73 Pa over the run, 2e5 tolerances, r_N 0.03). Newton back to the root the run ends at is not
   kept. Only where the algebraic Jacobian is near singular, scaled by its rows (`_FOLD_SINGULAR`, the rows' largest
   entries over all unknowns): a fold is where it turns singular, and the shrinking steps of a front (a steep
   sigmoid, a short ramp) cap the step as a fold does, while a second root ahead could be one the model never reaches
   (y^3 - y = x, |x| < 0.385 on a front: three roots throughout). Where none is found, it is tried again at each
   further tenfold shrink, from the same run. An event ends the run: its restart proposes a small step, and the
   event's jump is no move of a branch (relationRefresh.jl `_restartStepSize!`). =#
const _FOLD_RUN_STEPS = 8
const _FOLD_RUN_SHRINK = 1.0e-3
const _FOLD_EXTRAPOLATIONS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
const _FOLD_DISTANCE = 100.0
const _FOLD_SINGULAR = 1.0e-2

"The run of shrinking steps ended (an event, a continuation)."
_endFoldRun!(c::AlgebraicStepControl) = (c.shrinking = 0; c.previousDt = 0.0; nothing)

"""
After an event's restart (`_restartStepSize!`): the run of shrinking steps of the step control, if active, ended.
"""
function _endFoldRunAt!(integrator)::Nothing
  local check = integrator.opts.isoutofdomain
  check isa AlgebraicDomainCheck && _endFoldRun!(check.control)
  return nothing
end

"""
After the step `dt`: the run of shrinking steps counted, and at its end the algebraic unknowns continued past a fold
(`_jumpFold!`).
"""
function _followFold!(c::AlgebraicStepControl, integrator, dt)::Nothing
  local u = integrator.u
  eltype(u) === Float64 || return nothing
  local h = abs(dt)
  if c.previousDt > 0 && h < c.previousDt
    c.shrinking += 1
  else
    c.shrinking = 0
    c.runDt = h
    c.nextTry = _FOLD_RUN_SHRINK * h
    for (i, k) in enumerate(c.rows)
      c.runStart[i] = u[k]
    end
  end
  c.previousDt = h
  (c.shrinking >= _FOLD_RUN_STEPS && h <= c.nextTry) || return nothing
  if c.work isa AlgebraicWork && _jumpFold!(c, c.work, integrator)
    _endFoldRun!(c)
  else
    c.nextTry = h / 10
  end
  return nothing
end

"""
The algebraic unknowns at the step end moved on along their move over the run of shrinking steps and solved again
(`_foldNewton!`); whether a root on the far side was found (`integrator.u` holds it then, else it is as it was).
"""
function _jumpFold!(c::AlgebraicStepControl, w::AlgebraicWork, integrator)::Bool
  local u = integrator.u
  eltype(u) === Float64 || return false
  local rows = c.rows
  local y = u[rows]
  local move = y .- c.runStart
  local abstol = integrator.opts.abstol
  local reltol = integrator.opts.reltol
  local solveAbstol = _solveAbstol(integrator)
  local weight = [1 / (_abstolAt(abstol, k, solveAbstol) + (reltol isa Number ? reltol : reltol[k]) * abs(y[i]))^2
                  for (i, k) in enumerate(rows)]
  local length2 = sum(i -> weight[i] * move[i]^2, eachindex(move))
  (isfinite(length2) && length2 > 0) || return false
  _nearSingular(w, rows, integrator) || return false
  for m in _FOLD_EXTRAPOLATIONS
    copyto!(w.u, u)
    for (i, k) in enumerate(rows)
      w.u[k] = y[i] + m * move[i]
    end
    _foldNewton!(w, rows, integrator) || continue
    local beyond = findfirst(i -> (local d = w.u[rows[i]] - y[i]; d * move[i] > 0 && abs(d) >= abs(move[i]) / 4 &&
                                   weight[i] * d^2 >= _FOLD_DISTANCE^2), eachindex(move))
    if beyond !== nothing
      for k in rows
        u[k] = w.u[k]
      end
      @debug "[fold] algebraic unknowns continued past a fold" t = integrator.t m unknown = rows[beyond]
      return true
    end
  end
  return false
end

"""
Whether the algebraic Jacobian at the step end is near singular: its smallest singular value with each row divided
by the row's largest entry over all unknowns (differential ones too) at most `_FOLD_SINGULAR`. By forward differences
over all unknowns (n + 1 evaluations, at a run's end only). At y^3 - y = x's fold the row is (-1, 3y^2 - 1): 0.005
when the run ends there, 2 on the upper branch away from it.
"""
function _nearSingular(w::AlgebraicWork, rows::Vector{Int}, integrator)::Bool
  local (f, p, t) = (integrator.f, integrator.p, integrator.t)
  local n = length(rows)
  local J = zeros(n, n)
  local scale = zeros(n)
  copyto!(w.u, integrator.u)
  f(w.f0, w.u, p, t)
  local column = 0
  local next = 1
  for k in eachindex(w.u)
    local uk = w.u[k]
    local h = sqrt(eps(Float64)) * max(1.0, abs(uk))
    w.u[k] = uk + h
    f(w.f1, w.u, p, t)
    w.u[k] = uk
    local algebraic = next <= n && rows[next] == k
    algebraic && (column = next; next += 1)
    for (i, r) in enumerate(rows)
      local d = (w.f1[r] - w.f0[r]) / h
      scale[i] = max(scale[i], abs(d))
      algebraic && (J[i, column] = d)
    end
  end
  for i in 1:n
    scale[i] > 0 && (@views J[i, :] ./= scale[i])
  end
  all(isfinite, J) || return false
  return minimum(LinearAlgebra.svdvals(J)) <= _FOLD_SINGULAR
end

const _FOLD_NEWTON_ITERATIONS = 30

"""
Newton on the algebraic rows from w.u, differential unknowns kept, with the Jacobian at each iterate
(`_algebraicJacobian!`: the problem's, or forward differences), each step halved (up to 10 times) until the largest
residual falls: from an extrapolated start the full step overshoots. Whether its correction fell below
`_PROJECTION_TOLERANCE` (w.u then holds the root).
"""
function _foldNewton!(w::AlgebraicWork, rows::Vector{Int}, integrator)::Bool
  local t = integrator.t
  try
    local size = maximum(abs, _algebraicResidual!(w, rows, integrator, t))
    for _ in 1:_FOLD_NEWTON_ITERATIONS
      isfinite(size) || return false
      local F = _algebraicJacobian!(w, rows, integrator, t)
      F === nothing && return false
      #= w.g: the residual at w.u (the start's, or the accepted line search point's) =#
      LinearAlgebra.ldiv!(w.correction, F, w.g)
      local fraction = 1.0
      local next = Inf
      for _ in 0:10
        for (i, k) in enumerate(rows)
          w.u[k] -= fraction * w.correction[i]
        end
        next = maximum(abs, _algebraicResidual!(w, rows, integrator, t))
        isfinite(next) && next < size && break
        for (i, k) in enumerate(rows)
          w.u[k] += fraction * w.correction[i]
        end
        fraction /= 2
        next = Inf
      end
      isfinite(next) || return false
      size = next
      _scaledNorm(rows, integrator, w.correction, w.u) < _PROJECTION_TOLERANCE && return true
    end
  catch err
    #= The model's residual threw at an iterate. =#
    OMBackend._fallback(err, :foldNewton)
  end
  return false
end

"""
The algebraic unknowns at an event's time inside a step (`change_t_via_interpolation!` of a `HeldBack`), before the
save of its left limit and the affects: projected onto their equations as at a step end. The dense output there is
not on them: a step across a kink of an algebraic unknown (a limiter at its bound, a table's breakpoint) rounds it.
Buildings AgentPump1PipeExample: the pump signal max(TSouOut - 283.65, 0) reaches 0 at 1350 s, where a hysteresis
switches; the step 1090..1350+ saved 0.0314 as its left limit (Dymola 0), and 0.4754 at the table's breakpoint at 900
(0.5). Only with the step control active (a Rodas method on the mass-matrix form, `opts.isoutofdomain` its
`AlgebraicDomainCheck`); no change where Newton does not converge.
"""
function _projectAtEvent!(integrator)::Nothing
  local check = integrator.opts.isoutofdomain
  check isa AlgebraicDomainCheck || return nothing
  local c::AlgebraicStepControl = check.control
  (c.active && c.work !== nothing) || return nothing
  _projectEventState!(c, c.work, integrator)
  return nothing
end

function _projectEventState!(c::AlgebraicStepControl, w::AlgebraicWork, integrator)::Nothing
  local u = integrator.u
  copyto!(w.u, u)
  _newtonFromStepEnd!(w, c.rows, integrator) || return nothing
  for k in c.rows
    u[k] = w.u[k]
  end
  return nothing
end

"""
    AlgebraicDomainCheck(control)

The solve's `isoutofdomain` with the algebraic step control `control` (step 3
at the top of the file): whether the proposed step end `u` at `t` is rejected.
"""
struct AlgebraicDomainCheck
  control::AlgebraicStepControl
end

function (d::AlgebraicDomainCheck)(u, _, t)
  local c = d.control
  c.active || return false
  return _outOfDomain(c, c.work, c.model, u, t)
end

"""
Whether the algebraic equations at the step end u at t do not evaluate to finite numbers (or
throw): the step is rejected. MSL Spice3 Inverter: no capacitance at the output node, so its
voltage is algebraic, and at the start both MOSFETs sit at the edge of conduction (the residual
~ k (v^2 - D^2), its slope gmin alone, 2e-12). The first Rodas step's stage went to 1e4 V, the
exponentials to 1e176 and the residual to Inf, and the step was accepted. A step end that is only
far from the equations stands: a stricter check (its residual against the step's start values')
held MSL TwoMass before its time event at 0.7 s, where the step past the event leaves the old
branch's equations and the event's re-solve fixes the unknowns.
"""
function _outOfDomain(c::AlgebraicStepControl, w::AlgebraicWork, model::Tuple{Any, Any}, u, t)::Bool
  copyto!(w.u, u)
  local g = try
    _algebraicResidualOf!(w, c.rows, model[1], model[2], t)
  catch err
    #= The model's residual threw at the step end (a domain error of a run-off value). =#
    OMBackend._fallback(err, :algebraicDomain)
    return true
  end
  return !all(isfinite, g)
end

"""
The algebraic step control of `callbacks`, or nothing.
"""
function _stepControl(callbacks)
  local i = findfirst(isStepControl, _callbackList(callbacks))
  return i === nothing ? nothing : _callbackList(callbacks)[i].condition
end

"""
    withAlgebraicStepControl(callbacks, problem) -> callbacks

For a mass-matrix DAE, add a DiscreteCallback that after each accepted step
of a Rodas method keeps the algebraic unknowns accurate (see the top of the
file): their dense output caps the next step, and the step end is projected
onto the algebraic equations. It is emitted first among the model's discrete
callbacks, so it sees the step as the solver took it. An ODE is returned
unchanged; other methods and DAE solvers (the residual form) do not use it.
"""
function withAlgebraicStepControl(callbacks, problem)
  local rows = _algebraicRows(problem.f)
  isempty(rows) && return callbacks
  local c = AlgebraicStepControl(rows)
  local cb = DiffEqBase.DiscreteCallback(c, _ -> nothing;
                                         initialize = (_, _, _, integrator) -> _startStepControl!(c, integrator),
                                         save_positions = (false, false),
                                         initializealg = ModelingToolkit.SciMLBase.NoInit())
  return _joinCallbacks(cb, callbacks)
end
