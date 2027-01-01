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
The initial system of an array model solved in its blocks, as OpenModelica sorts its initial system (BLT): each initial
equation matched to an unknown it reads, the strongly connected blocks of that matching solved one after another, each
with the unknowns of the blocks before it known. One system of all unknowns from their start values can read values
that are not defined there: MSL FluidHeatFlow TestOpenTank's T = T0 reads h = H / m, NaN at the starts m = H = 0, while
the level's equation alone gives m first. The incidence comes from finite differences at generic points; a system that
is not structurally regular, or that is one block, is solved whole.
=#

"""
    _ScaledResidual(residual!, scale, rows)

`scaledTrustRegionSolve`'s residual: `residual!` of the unknowns times `scale`, each row times `rows`. `residual!` is a
field of abstract type: the problem has one type for every model, so NonlinearSolve's solve compiles once (into the
package image) and not again for each model's residual. NaN where `residual!` throws at a trial point (a domain error,
a function's assert: `_RHS_STEP_ERRORS`), a step the trust region rejects and shortens: thrown on, it ended the
initialization (MSL HeatExchangerSimulation, 20 cells per pipe: IF97's `T < 273.15 K` at 139 K, the array model did
not start).
"""
struct _ScaledResidual
  residual!::Function
  scale::Vector{Float64}
  rows::Vector{Float64}
end

function (r::_ScaledResidual)(res::AbstractVector, w::AbstractVector, ::Any)::Nothing
  try
    r.residual!(res, w .* r.scale)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    fill!(res, NaN)
    return nothing
  end
  res .*= r.rows
  return nothing
end

"""
    RowReads

Per residual row, the unknowns it reads (`InitialSystem`'s structure); `nothing`: not known, each row may read each
unknown.
"""
const RowReads = Union{Nothing, Vector{Vector{Int}}}

"""
    ColumnGroups(n, reads)

The columns of the Jacobian of a system of `n` unknowns in groups (`columnGroups`): no row reads two columns of a
group, so one evaluation with all of a group's unknowns moved gives each of their columns, with the bits one evaluation
per column gives. `rows`: per column, the rows that read it. Without `reads`: a group and all `m` rows per column.
"""
struct ColumnGroups
  groups::Vector{Vector{Int}}
  rows::Vector{Vector{Int}}
end

function ColumnGroups(n::Int, reads::RowReads, m::Int = n)::ColumnGroups
  reads === nothing && return ColumnGroups([[k] for k in 1:n], fill(collect(1:m), n))
  #= counted first: where each column's rows start in the sparse matrix =#
  local counts::Vector{Int} = zeros(Int, n + 1)
  counts[1] = 1
  for columns::Vector{Int} in reads, k::Int in columns
    counts[k + 1] += 1
  end
  local starts::Vector{Int} = cumsum(counts)
  local place::Vector{Int} = starts[1:n]
  local rowOf::Vector{Int} = Vector{Int}(undef, starts[end] - 1)
  for (i::Int, columns::Vector{Int}) in enumerate(reads), k::Int in columns
    rowOf[place[k]] = i
    place[k] += 1
  end
  local rows::Vector{Vector{Int}} = Vector{Int}[rowOf[starts[k]:(starts[k + 1] - 1)] for k in 1:n]
  local pattern::_SPARSE.SparseMatrixCSC{Float64, Int} =
    _SPARSE.SparseMatrixCSC(length(reads), n, starts, rowOf, ones(starts[end] - 1))
  return ColumnGroups(columnGroups(pattern), rows)
end

"""
    _eachColumn!(column!, evaluate!, c, x, h, xp, rp)

`column!(k, rp)` for each column `k` of `c`, `rp` the values of `evaluate!(rp, xp)` with `xp` the point `x`, its unknown
`k` moved by `h[k]`: a group of columns at a time (`ColumnGroups`). A group whose evaluation throws
(`_RHS_STEP_ERRORS`) or has a value that is not finite is evaluated column by column: a column's trial point outside a
function's domain is its own only.
"""
function _eachColumn!(@nospecialize(column!::Function), @nospecialize(evaluate!::Function), c::ColumnGroups,
                      x::AbstractVector{Float64}, h::Vector{Float64}, xp::Vector{Float64}, rp::Vector{Float64})::Nothing
  copyto!(xp, x)
  for group::Vector{Int} in c.groups
    if length(group) > 1
      for k::Int in group
        xp[k] = x[k] + h[k]
      end
      local together::Bool = try
        evaluate!(rp, xp)
        all(isfinite, rp)
      catch err
        err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
        false
      end
      for k::Int in group
        together && column!(k, rp)
        xp[k] = x[k]
      end
      together && continue
    end
    for k::Int in group
      xp[k] = x[k] + h[k]
      evaluate!(rp, xp)
      column!(k, rp)
      xp[k] = x[k]
    end
  end
  return nothing
end

"""
    _ScaledJacobian(residual, columns)

The Jacobian of `scaledTrustRegionSolve`'s `residual` by forward differences of FiniteDiff's steps, a group of
`columns` per evaluation (`_eachColumn!`): the bits of `ADTypes.AutoFiniteDiff()`'s, which evaluates the system once per
unknown. MSL BranchingDynamicPipes' 194 unknowns: 21 groups.
"""
struct _ScaledJacobian
  residual::_ScaledResidual
  columns::ColumnGroups
  h::Vector{Float64}
  r::Vector{Float64}
  rp::Vector{Float64}
  xp::Vector{Float64}
end

_ScaledJacobian(residual::_ScaledResidual, columns::ColumnGroups, n::Int, m::Int = n)::_ScaledJacobian =
  _ScaledJacobian(residual, columns, zeros(n), zeros(m), zeros(m), zeros(n))

function (j::_ScaledJacobian)(J::AbstractMatrix, w::AbstractVector, ::Any)::Nothing
  j.residual(j.r, w, nothing)
  local step::Float64 = sqrt(eps(Float64))
  j.h .= max.(step .* abs.(w), step)
  fill!(J, 0.0)
  _eachColumn!((k::Int, rp::Vector{Float64}) -> _differenceColumn!(J, k, j.columns.rows[k], rp, j.r, j.h[k]),
               (rp::Vector{Float64}, xp::Vector{Float64}) -> j.residual(rp, xp, nothing), j.columns, w, j.h, j.xp, j.rp)
  return nothing
end

"Column `k` of `J` on its `rows`: the differences of `rp` and `r` over the step `h`."
function _differenceColumn!(J::AbstractMatrix, k::Int, rows::Vector{Int}, rp::Vector{Float64}, r::Vector{Float64},
                            h::Float64)::Nothing
  for i::Int in rows
    J[i, k] = (rp[i] - r[i]) / h
  end
  return nothing
end

"The relative distance within which `scaledTrustRegionSolve` keeps the first of two solutions."
const SAME_SOLUTION = 1.0e-9

"How many times `scaledTrustRegionSolve` solves again with other scales (`_stepScale`)."
const INITIAL_RESCALINGS = 3

"""
    scaledTrustRegionSolve(residual!, z0, scale, steps = INITIAL_SOLVE_STEPS, reads = nothing,
                           rescalings = INITIAL_RESCALINGS) -> (ok, z, retcode)

The solution of `residual!(res, z) = 0` from `z0`, as OpenModelica scales its nonlinear systems: each unknown by
`scale` (its start's magnitude, 1 for a zero start), so the finite differences step relative to it (MSL
LightningImpulse: T10 ~ 4e-7 and tau ~ 1e-5 beside eta ~ 1), each residual by its largest Jacobian entry at the guess;
solved in a trust region, in rounds of at most `steps` steps while the residual shrinks (OpenModelica's hybrid dogleg): undamped Newton ran to LightningImpulse's degenerate root
(tau1 = tau2, eta = 0). `reads` (`RowReads`): the differences evaluate the system once per group of unknowns no row
reads two of (`ColumnGroups`), not once per unknown.

`z0` itself where its residual is zero: the system is solved under any scaling, no unknown moved (SystemDynamics
World2: `y = y_start` blocks, a step past a state's start put a table's input at 1 + 1e-7, outside its [0, 1], and its
assert stopped the initialization). Not a residual within the tolerance unscaled: a row of small Jacobian entries is
not solved there (MSL SMEE_LoadDump: its relations at the start then did not settle).

A solution found with raised scales (`_stepScale`) is solved once more with its own: a quadratic residual has slope 0 at
a zero start, the Newton step there is 1e8, and with that scale a residual of 0.006 was within the tolerance
(PowerSystems' DC machine: a steady-state start that was not steady).
"""
function scaledTrustRegionSolve(@nospecialize(residual!::Function), z0::Vector{Float64},
                                scale::Vector{Float64}, steps::Int = INITIAL_SOLVE_STEPS,
                                reads::RowReads = nothing, rescalings::Int = INITIAL_RESCALINGS)::Tuple{Bool, Vector{Float64}, Any}
  local r0::Vector{Float64} = similar(z0)
  local rows::Vector{Float64} = zeros(length(z0))
  residual!(r0, z0)
  all(iszero, r0) && return (true, copy(z0), NonlinearSolve.SciMLBase.ReturnCode.Success)
  local columns::ColumnGroups = ColumnGroups(length(z0), reads)
  #= each unknown's step, of its scale =#
  local h::Vector{Float64} = 1.0e-7 .* max.(abs.(z0) ./ scale, 1.0)
  _eachColumn!(residual!, columns, z0, h .* scale, similar(z0), similar(z0)) do k::Int, rp::Vector{Float64}
    for i::Int in columns.rows[k]
      rows[i] = max(rows[i], abs(rp[i] - r0[i]) / h[k])
    end
  end
  rows .= map(r -> (r > 0 && isfinite(r)) ? 1 / r : 1.0, rows)
  local scaled::_ScaledResidual = _ScaledResidual(residual!, scale, rows)
  local f = NonlinearSolve.NonlinearFunction{true}(scaled; jac = _ScaledJacobian(scaled, columns, length(z0)))
  local solveFrom::Function = (w::Vector{Float64}) ->
    NonlinearSolve.solve(NonlinearSolve.NonlinearProblem(f, w), NonlinearSolve.TrustRegion(autodiff = ADTypes.AutoFiniteDiff());
                         abstol = INITIAL_SOLVE_ABSTOL, reltol = 1e-10, maxiters = steps)
  local sol = solveFrom(z0 ./ scale)
  #= out of steps on its way (`CONTINUATION_SOLVE_STEPS`): on from there, while each round shrinks the residual =#
  local taken::Int = steps
  local size::Float64 = maximum(abs, rows .* r0)
  while sol.retcode === NonlinearSolve.SciMLBase.ReturnCode.MaxIters && taken + steps <= INITIAL_SOLVE_STEPS &&
        maximum(abs, sol.resid) <= ROUND_PROGRESS * size
    size = maximum(abs, sol.resid)
    sol = solveFrom(collect(sol.u))
    taken += steps
  end
  NonlinearSolve.SciMLBase.successful_retcode(sol) && return (true, sol.u .* scale, sol.retcode)
  #= a start gives no magnitude where it is 0: the scales again from a Newton step, the solve once more. The step's
     differences move with the scales, so the next ones differ by rounding at least: a limit, not until they are equal =#
  rescalings == 0 && return (false, sol.u .* scale, sol.retcode)
  local stepped::Vector{Float64} = _stepScale(residual!, z0, r0, scale, columns)
  stepped == scale && return (false, sol.u .* scale, sol.retcode)
  local (ok::Bool, z::Vector{Float64}, retcode) = scaledTrustRegionSolve(residual!, z0, stepped, steps, reads, rescalings - 1)
  ok || return (false, z, retcode)
  #= the step's scales are those of a Newton step, not of the solution, and the tolerance is relative to them: solved from
     there with the solution's own, taken where it moves =#
  local own::Vector{Float64} = max.(scale, abs.(z))
  local (okOwn::Bool, zOwn::Vector{Float64}, retcodeOwn) = scaledTrustRegionSolve(residual!, z, own, steps, reads, 0)
  okOwn && all(k::Int -> abs(zOwn[k] - z[k]) <= SAME_SOLUTION * own[k], eachindex(z)) && return (true, z, retcode)
  return (okOwn, zOwn, retcodeOwn)
end

"""
    _stepScale(residual!, z0, r0, scale, columns) -> scale

The scales of `scaledTrustRegionSolve`'s unknowns raised to the size of a Newton step from `z0` (`r0` its residual),
for a solve that failed with them. A zero start has scale 1, and the finite differences step about 1e-8 from it: below
the rounding of a residual far from 0 (ScalableTestSuite BreakerNetwork: `Imax[1] = 1e9`, `Imax` free and starting at
0; a step of 1.5e-8 leaves `Imax[1] - 1e9` unchanged, the Jacobian 0, the solve stalled). The step's differences here
are relative to the residual's size too, so they are above its rounding. `scale` itself where the step has no
solution (a singular Jacobian, a value that is not finite, a trial point that throws).
"""
function _stepScale(@nospecialize(residual!::Function), z0::Vector{Float64}, r0::Vector{Float64},
                    scale::Vector{Float64}, columns::ColumnGroups)::Vector{Float64}
  local n::Int = length(z0)
  local largest::Float64 = maximum(abs, r0)
  isfinite(largest) || return scale
  local J::Matrix{Float64} = zeros(n, n)
  local h::Vector{Float64} = 1.0e-7 .* max.(abs.(z0), scale, largest)
  try
    _eachColumn!((k::Int, rp::Vector{Float64}) -> _differenceColumn!(J, k, columns.rows[k], rp, r0, h[k]), residual!,
                 columns, z0, h, similar(z0), similar(z0))
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    return scale
  end
  all(isfinite, J) || return scale
  local f = _LINALG.lu(J; check = false)
  _LINALG.issuccess(f) || return scale
  local step::Vector{Float64} = f \ r0
  all(isfinite, step) || return scale
  return max.(scale, abs.(step))
end

"The most steps of `leastNormNewton`, and its relative step and scaled residual at a solution."
const LEAST_NORM_STEPS = 50
const LEAST_NORM_STEP = 1.0e-9
const LEAST_NORM_RESIDUAL = 1.0e-8

"""
The last pivot, of the first, below which `leastNormNewton`'s Jacobian is singular: some times the round-off of its forward differences
(sqrt(eps)). A singular one has 1e-8 there; MSL HeatExchangerSimulation's of 300 unknowns, regular, 4e-6. Below it central differences
decide (`_determined`).
"""
const SINGULAR_PIVOT = 10 * sqrt(eps(Float64))

"""
    _determined(residual!, w, m) -> Bool

Whether the Jacobian of the `m` scaled residuals at `w` is regular, where forward differences cannot tell: central ones, whose
round-off is some 1e-11, the rows and columns brought to one size, the last pivot of the first at least 1e-9 (MSL
ThreePhaseTransformerWithRectifier's start: 4e-8; one equation twice: 1e-11 or less).
"""
function _determined(residual!::_ScaledResidual, w::Vector{Float64}, m::Int)::Bool
  local n::Int = length(w)
  local J::Matrix{Float64} = zeros(m, n)
  local (above::Vector{Float64}, below::Vector{Float64}, x::Vector{Float64}) = (zeros(m), zeros(m), copy(w))
  for k::Int in 1:n
    local h::Float64 = cbrt(eps(Float64)) * max(abs(w[k]), 1.0)
    x[k] = w[k] + h
    residual!(above, x, nothing)
    x[k] = w[k] - h
    residual!(below, x, nothing)
    x[k] = w[k]
    @views J[:, k] .= (above .- below) ./ (2h)
  end
  all(isfinite, J) || return false
  local ofSize = (sizes::Matrix{Float64}) -> map(s::Float64 -> s > 0 ? 1 / sqrt(s) : 1.0, sizes)
  for _ in 1:5
    local (rows::Matrix{Float64}, columns::Matrix{Float64}) = (ofSize(maximum(abs, J; dims = 2)), ofSize(maximum(abs, J; dims = 1)))
    J .*= rows .* columns
  end
  local factors = _LINALG.qr!(J, _LINALG.ColumnNorm())
  return abs(factors.factors[n, n]) >= 1.0e-9 * abs(factors.factors[1, 1])
end

"""
    leastNormNewton(residual!, z0, scale, reads, m = length(z0)) -> (ok, z)

The solution of `residual!(res, z) = 0` from `z0` by Newton's method with the least-norm step where the Jacobian is
singular (QR with column pivoting), its rows scaled again at each step: a block of the initial system in which the
trust region found no solution. At the start values of a fluid network all pressures of a pipe are equal and its flows
0, so no row reads the temperature a flow would carry, and its column is 0. The trust region of
`scaledTrustRegionSolve` then hardly moves; the least-norm step leaves that unknown and gives the pressures a
difference, and the next Jacobian is regular (MSL HeatingSystem: omc's solution in 5 steps). A step to a point that is
not finite is halved. Where the Jacobian at the solution is singular, on with its columns scaled too (the steps no longer the least-norm
ones): an unknown read with a small coefficient is determined then. No solution where it is singular so as well (`_determined`):
other values solve the block too.

`m`: the number of equations, more than the unknowns for an over-determined system; the steps are least-squares ones
then, and the solution satisfies every equation (`initialize`'s redundant initial equations).
"""
function leastNormNewton(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64},
                         reads::RowReads = nothing, m::Int = length(z0))::Tuple{Bool, Vector{Float64}}
  local n::Int = length(z0)
  local scaled::_ScaledResidual = _ScaledResidual(residual!, scale, ones(m))
  local jacobian!::_ScaledJacobian = _ScaledJacobian(scaled, ColumnGroups(n, reads, m), n, m)
  local (r::Vector{Float64}, J::Matrix{Float64}, A::Matrix{Float64}) = (zeros(m), zeros(m, n), zeros(m, n))
  local (w::Vector{Float64}, trial::Vector{Float64}) = (z0 ./ scale, zeros(n))
  scaled(r, w, nothing)
  all(isfinite, r) || return (false, z0)
  local scaledColumns::Bool = false
  for _ in 1:LEAST_NORM_STEPS
    jacobian!(J, w, nothing)
    all(isfinite, J) || return (false, z0)
    local rows::Vector{Float64} = Float64[x > 0 ? 1 / x : 1.0 for x in vec(maximum(abs, J; dims = 2))]
    A .= rows .* J
    #= the unknowns' own scales, all 1 for the least-norm step =#
    local columns::Vector{Float64} = scaledColumns ? Float64[x > 0 ? 1 / x : 1.0 for x in vec(maximum(abs, A; dims = 1))] : ones(n)
    scaledColumns && (A .*= columns')
    local factors = _LINALG.qr!(A, _LINALG.ColumnNorm())
    local regular::Bool = abs(factors.factors[n, n]) > SINGULAR_PIVOT * abs(factors.factors[1, 1])
    local step::Vector{Float64} = factors \ (rows .* r)
    scaledColumns && (step .*= columns)
    all(isfinite, step) || return (false, z0)
    local part::Float64 = 1.0
    while true
      trial .= w .- part .* step
      scaled(r, trial, nothing)
      all(isfinite, r) && break
      part /= 2
      part < 1.0e-3 && return (false, z0)
    end
    copyto!(w, trial)
    if part == 1.0 && all(k::Int -> abs(step[k]) <= LEAST_NORM_STEP * max(abs(w[k]), 1.0), 1:n)
      #= singular: once more with the columns scaled, an unknown its rows read with a small coefficient only is determined
         all the same (MSL ThreePhaseTransformerWithRectifier: three voltages with 1e-14 beside the currents') =#
      if !(regular || scaledColumns)
        scaledColumns = true
        continue
      end
      return (all(k::Int -> abs(rows[k] * r[k]) <= LEAST_NORM_RESIDUAL, 1:m) && (regular || _determined(scaled, w, m)), w .* scale)
    end
  end
  return (false, z0)
end

"""
    _solveInitial(residual!, z0, scale, steps, reads) -> (ok, z)

A block of the initial system from `z0`: in the trust region (`scaledTrustRegionSolve`), else by `leastNormNewton`.
"""
function _solveInitial(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64}, steps::Int,
                       reads::RowReads)::Tuple{Bool, Vector{Float64}}
  local (ok::Bool, z::Vector{Float64}, _) = scaledTrustRegionSolve(residual!, z0, scale, steps, reads)
  return ok ? (true, z) : leastNormNewton(residual!, z0, scale, reads)
end

"The absolute tolerance of `scaledTrustRegionSolve`'s scaled residual."
const INITIAL_SOLVE_ABSTOL = 1e-10

"The most steps of one initial solve (`scaledTrustRegionSolve`)."
const INITIAL_SOLVE_STEPS = 1000

"""
The steps of a round of one initial solve in the continuation of homotopy() (`homotopyStart!`, λ < 1). A step of the
continuation that has no solution is given up and the initialization starts from the start values, so a solve that does
not converge costs its time only: MSL BranchingDynamicPipes (194 unknowns, λ = 0) took 1000 steps twice, 29 s of the
translate's 37 and again of the simulation. The solves that converge there take 16 steps at most (MSL 4.1.0, 11 models);
DeltaRobot's Scenario1 takes a second round.
"""
const CONTINUATION_SOLVE_STEPS = 100

"The residual after a round of steps, of that before it, with which `scaledTrustRegionSolve` goes on for another round."
const ROUND_PROGRESS = 0.5

"""
    _ErasedResidual(residual!)

A residual `residual!(res, z, p)` behind a field of abstract type: the problem has one type for every model
(`newtonInitialSolve`).
"""
struct _ErasedResidual
  residual!::Function
end

function (r::_ErasedResidual)(res::AbstractVector, z::AbstractVector, p::Any)::Nothing
  try
    r.residual!(res, z, p)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    fill!(res, NaN)
  end
  return nothing
end

"""
    newtonInitialSolve(residual!, z0) -> solution

The initial system `residual!(res, z, p) = 0` solved by Newton from `z0`, with finite differences: an array model's
initialization where the scaled trust region (`sortedInitialSolve`) found no solution. Its problem is one type for every
model (`_ErasedResidual`): NonlinearSolve's solve compiles once, into the package image; over the model's own closure
it was inferred again for each model, run or not (PID_Controller 0.18 s, 2026-11-18).
"""
function newtonInitialSolve(@nospecialize(residual!::Function), z0::Vector{Float64})
  local prob = NonlinearSolve.NonlinearProblem(NonlinearSolve.NonlinearFunction{true}(_ErasedResidual(residual!)), z0)
  return NonlinearSolve.solve(prob, NonlinearSolve.NewtonRaphson(autodiff = ADTypes.AutoFiniteDiff());
                              abstol = 1e-10, reltol = 1e-10)
end

"""
    SteadyRow(row, unknown, sign)

A row of the initial system that is `sign * der(x)`, the initial equation `der(x) = 0`, with the unknown `x` is
(`_steadyRows`).
"""
struct SteadyRow
  row::Int
  unknown::Int
  sign::Float64
end

"The first step of `pseudoTransientSolve` in s, the factors a step grows and shrinks by, the last one, and the most solves."
const PSEUDO_FIRST_STEP = 1.0e-3
const PSEUDO_GROWTH = 3.0
const PSEUDO_SHRINK = 0.1
const PSEUDO_LAST_STEP = 1.0e12
const PSEUDO_SOLVES = 100

"""
    pseudoTransientSolve(residual!, z0, scale, reads, steady) -> (ok, z)

A steady-state start (`der(x) = 0` for the states of `steady`) from `z0` as the end of a transient: implicit Euler steps
of growing length, the row of `der(x) = 0` holding `der(x) = (x - x of the step before) / step`, then the initial system
itself from where they arrive. Each step is a start near its solution, which the steady state is not. MSL
HeatExchangerSimulation, two pipes of 20 cells in counterflow with inlet flows of 0.2 kg/s: at the start values no
pressure differs, so nothing flows, and Newton's method went to -13500 K; 14 steps here (omc does not start it). The
result solves `residual!`, whatever the steps were. The step shrinks where one has no solution.
"""
function pseudoTransientSolve(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64},
                              reads::RowReads, steady::Vector{SteadyRow})::Tuple{Bool, Vector{Float64}}
  isempty(steady) && return (false, z0)
  local (z::Vector{Float64}, before::Vector{Float64}) = (copy(z0), copy(z0))
  local step::Base.RefValue{Float64} = Base.RefValue{Float64}(PSEUDO_FIRST_STEP)
  local stepResidual!::Function = function (res, w)
    residual!(res, w)
    for s::SteadyRow in steady
      res[s.row] -= s.sign * (w[s.unknown] - before[s.unknown]) / step[]
    end
    return nothing
  end
  #= the rows der(x) = 0 read x too =#
  local stepReads::RowReads = reads === nothing ? nothing : copy.(reads)
  stepReads === nothing || foreach(s::SteadyRow -> s.unknown in stepReads[s.row] || push!(stepReads[s.row], s.unknown), steady)
  local stepBlocks::Vector{SystemBlock} = _blocksOf(stepResidual!, z0, scale, stepReads)
  local blocks::Vector{SystemBlock} = _blocksOf(residual!, z0, scale, reads)
  local (failed::Int, arrivals::Int) = (0, 0)
  for _ in 1:PSEUDO_SOLVES
    local (ok::Bool, w::Vector{Float64}) = _sortedLeastNorm(stepResidual!, z, scale, stepReads, stepBlocks)
    if !ok
      #= as many in a row: no transient to follow =#
      (failed += 1) > 8 && return (false, z0)
      step[] *= PSEUDO_SHRINK
      continue
    end
    failed = 0
    local change::Float64 = maximum(s::SteadyRow -> abs(w[s.unknown] - before[s.unknown]) / scale[s.unknown], steady)
    z = w
    copyto!(before, z)
    if step[] >= 1.0 && change < 1.0e-2
      local (arrived::Bool, end_::Vector{Float64}) = _sortedLeastNorm(residual!, z, scale, reads, blocks)
      arrived && return (true, end_)
      #= a steady state that is not determined (a conserved mass) has no regular Jacobian however late; a slow system only moves
         little in a step yet =#
      change < 1.0e-9 && (arrivals += 1) >= 3 && return (false, z0)
    end
    step[] *= PSEUDO_GROWTH
    step[] > PSEUDO_LAST_STEP && return (false, z0)
  end
  return (false, z0)
end

"The rows and the unknowns of a block of a system (`initialBlocks`)."
const SystemBlock = Tuple{Vector{Int}, Vector{Int}}

"The blocks of the system `residual!` by its structure `reads`; none where it is not known, or the system is one block."
function _blocksOf(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64}, reads::RowReads)::Vector{SystemBlock}
  reads === nothing && return SystemBlock[]
  local found::Union{Nothing, Tuple{Vector{SystemBlock}, Vector{Vector{Int}}}} = initialBlocks(residual!, z0, scale, reads)
  return found === nothing ? SystemBlock[] : found[1]
end

"The system `residual!` from `z0` in its `blocks` (`_blocksOf`), each by `leastNormNewton`; whole without them."
function _sortedLeastNorm(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64},
                          reads::RowReads, blocks::Vector{SystemBlock})::Tuple{Bool, Vector{Float64}}
  isempty(blocks) && return leastNormNewton(residual!, z0, scale, reads)
  local z::Vector{Float64} = copy(z0)
  local (full::Vector{Float64}, zz::Vector{Float64}) = (similar(z0), similar(z0))
  for (rows::Vector{Int}, cols::Vector{Int}) in blocks
    local blockResidual!::Function = function (res, w)
      copyto!(zz, z)
      zz[cols] .= w
      residual!(full, zz)
      res .= view(full, rows)
      return nothing
    end
    local (ok::Bool, w::Vector{Float64}) = leastNormNewton(blockResidual!, z[cols], scale[cols], _blockReads(reads, (rows, cols)))
    ok || return (false, z0)
    z[cols] .= w
  end
  return (true, z)
end

"""
    sortedInitialSolve(residual!, z0, scale, reads, steps = INITIAL_SOLVE_STEPS) -> (ok, z, retcode)

The initial system `residual!(res, z) = 0` solved in its blocks (`initialBlocks`; `reads`: each row's unknowns from the
structure, `nothing`: from finite differences), each by `_solveInitial` with the unknowns of the blocks
before it known, a level of blocks at a time (`_blockLevels`, `_solveLevel!`); solved whole from `z0` where it has one
block, is not structurally regular, or a block has no solution.
"""
function sortedInitialSolve(@nospecialize(residual!::Function), z0::Vector{Float64}, scale::Vector{Float64},
                            reads::Union{Nothing, Vector{Vector{Int}}},
                            steps::Int = INITIAL_SOLVE_STEPS)::Tuple{Bool, Vector{Float64}, Any}
  local found::Union{Nothing, Tuple{Vector{Tuple{Vector{Int}, Vector{Int}}}, Vector{Vector{Int}}}} =
    initialBlocks(residual!, z0, scale, reads)
  if found !== nothing
    local (blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, incidence::Vector{Vector{Int}}) = found
    local z::Vector{Float64} = copy(z0)
    local solved::Bool = true
    for level::Vector{Int} in _blockLevels(blocks, incidence)
      _solveLevel!(z, residual!, scale, blocks[level], steps, reads) || (solved = false; break)
    end
    solved && return (true, z, NonlinearSolve.SciMLBase.ReturnCode.Success)
  end
  return scaledTrustRegionSolve(residual!, z0, scale, steps, reads)
end

"""
    _blockReads(reads, (rows, cols)) -> RowReads

What the rows of a block read of its own unknowns, as positions in the block (`scaledTrustRegionSolve`).
"""
function _blockReads(reads::RowReads, block::Tuple{Vector{Int}, Vector{Int}})::RowReads
  reads === nothing && return nothing
  local place::Dict{Int, Int} = Dict{Int, Int}(c => k for (k, c) in enumerate(block[2]))
  return Vector{Int}[Int[k for k in (get(place, c, 0) for c in reads[i]) if k != 0] for i in block[1]]
end

"""
    _blockLevels(blocks, reads) -> levels

The blocks of the initial system (indices of `blocks`, in their order) by level: a block's level is one past the
highest level of the blocks whose unknowns its rows read (`reads`), 1 where it reads none. The blocks of a level read
none of each other's unknowns, and each reads only blocks of lower levels.
"""
function _blockLevels(blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, reads::Vector{Vector{Int}})::Vector{Vector{Int}}
  local owner::Vector{Int} = zeros(Int, length(reads))
  for (b::Int, (_, cols)) in enumerate(blocks), c::Int in cols
    owner[c] = b
  end
  local level::Vector{Int} = zeros(Int, length(blocks))
  local levels::Vector{Vector{Int}} = Vector{Int}[]
  for (b::Int, (rows, _)) in enumerate(blocks)
    local l::Int = 1
    for i::Int in rows, c::Int in reads[i]
      local o::Int = owner[c]
      o == b && continue
      level[o] == 0 && error("the initial system's block $(b) reads block $(o), which comes after it")
      l = max(l, level[o] + 1)
    end
    level[b] = l
    while length(levels) < l
      push!(levels, Int[])
    end
    push!(levels[l], b)
  end
  return levels
end

"""
    _solveLevel!(z, residual!, scale, blocks, steps, reads) -> ok

The blocks of one level (`_blockLevels`) solved, `z` holding the unknowns of the lower levels and taking each block's
solution; `false` where a block has none. One block alone (`_solveBlock!`); more in lockstep, `LOCKSTEP_BLOCKS` at a
time (`_solveLockstep!`).
"""
function _solveLevel!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                      blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, steps::Int = INITIAL_SOLVE_STEPS,
                      reads::RowReads = nothing)::Bool
  length(blocks) == 1 && return _solveBlock!(z, residual!, scale, blocks[1], steps, reads)
  for part in Iterators.partition(eachindex(blocks), LOCKSTEP_BLOCKS)
    _solveLockstep!(z, residual!, scale, blocks[part], steps, reads) || return false
  end
  return true
end

"The most blocks of a level `_solveLockstep!` solves together (a coroutine each)."
const LOCKSTEP_BLOCKS = 256

"""
    _solveBlock!(z, residual!, scale, (rows, cols), steps, reads) -> ok

The block's unknowns `cols` solved from `z` (`_solveInitial`) for its residual rows `rows`, the other unknowns
as in `z`; into `z` where solved.
"""
function _solveBlock!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                      block::Tuple{Vector{Int}, Vector{Int}}, steps::Int = INITIAL_SOLVE_STEPS,
                      reads::RowReads = nothing)::Bool
  local (rows::Vector{Int}, cols::Vector{Int}) = block
  local (full::Vector{Float64}, zz::Vector{Float64}) = (similar(z), similar(z))
  local blockResidual::Function = function (res, w)
    copyto!(zz, z)
    zz[cols] .= w
    residual!(full, zz)
    res .= view(full, rows)
    return nothing
  end
  local (ok::Bool, w::Vector{Float64}) = _solveInitial(blockResidual, z[cols], scale[cols], steps, _blockReads(reads, block))
  ok && (z[cols] .= w)
  return ok
end

"""
    _solveLockstep!(z, residual!, scale, blocks, steps, reads) -> ok

Blocks of one level solved together: each by `_solveInitial` as `_solveBlock!`, in a coroutine of its own
(a task switched to and from with `yieldto`), and each round of their residuals one evaluation of the system, with
every waiting block's trial unknowns in it (`_evaluateRound!`). A block's rows read none of the others' unknowns
(`_blockLevels`), so each sees the residuals it sees solved alone, and takes the same solution; the system is evaluated
once per round, not once per block and round. One block per level each evaluating the system made the initialization
quadratic in the blocks: ScalableTestSuite's CounterCurrentHeatExchangerEquations_N_1280, 3837 blocks of one state
each (`TW[i] = 300`), 11 evaluations of 24 us each per block, 1.06 s of the simulation's 1.2 s. `yieldto`, not the
scheduler: a switch through a `Channel` cost about 10 us, as much as the evaluations it saved.
"""
function _solveLockstep!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                         blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, steps::Int = INITIAL_SOLVE_STEPS,
                         reads::RowReads = nothing)::Bool
  length(blocks) == 1 && return _solveBlock!(z, residual!, scale, blocks[1], steps, reads)
  local m::Int = length(blocks)
  local zz::Vector{Float64} = copy(z)
  local values::Vector{Any} = Any[nothing for _ in 1:m]
  local solutions::Vector{Union{Nothing, Vector{Float64}}} = Union{Nothing, Vector{Float64}}[nothing for _ in 1:m]
  local errors::Vector{Any} = Any[nothing for _ in 1:m]
  local coordinator::Task = current_task()
  local tasks::Vector{Task} =
    Task[Task(() -> _lockstepBlock!(k, blocks[k], z, zz, scale, values, coordinator, solutions, errors, steps, reads))
         for k in 1:m]
  #= each block runs to its first evaluation (`:wait`) or to its end =#
  local waiting::Vector{Int} = Int[k for k in 1:m if yieldto(tasks[k]) === :wait]
  local full::Vector{Float64} = similar(z)
  while !isempty(waiting)
    _evaluateRound!(values, waiting, blocks, residual!, zz, z, full)
    local kept::Int = 0
    for k::Int in waiting
      yieldto(tasks[k]) === :wait && (waiting[kept += 1] = k)
    end
    resize!(waiting, kept)
  end
  for k::Int in 1:m
    errors[k] === nothing || throw(errors[k])
  end
  any(isnothing, solutions) && return false
  for k::Int in 1:m
    z[blocks[k][2]] .= solutions[k]::Vector{Float64}
  end
  return true
end

"""
One block of `_solveLockstep!` in its coroutine: its residual puts its trial unknowns into `zz`, switches to the
`coordinator` (`:wait`) for the round's evaluation and reads its rows' values (`values[k]`, or the error it threw);
`solutions[k]` its solution (`nothing`: none), `errors[k]` an error its solve threw. At its end it switches to the
coordinator (`:done`) and is not switched to again.
"""
function _lockstepBlock!(k::Int, block::Tuple{Vector{Int}, Vector{Int}}, z::Vector{Float64}, zz::Vector{Float64},
                         scale::Vector{Float64}, values::Vector{Any}, coordinator::Task,
                         solutions::Vector{Union{Nothing, Vector{Float64}}}, errors::Vector{Any},
                         steps::Int, reads::RowReads)::Nothing
  local cols::Vector{Int} = block[2]
  local blockResidual::Function = function (res, w)
    zz[cols] .= w
    yieldto(coordinator, :wait)
    local v::Any = values[k]
    v isa Exception && throw(v)
    res .= v::Vector{Float64}
    return nothing
  end
  try
    local (ok::Bool, w::Vector{Float64}) = _solveInitial(blockResidual, z[cols], scale[cols], steps, _blockReads(reads, block))
    ok && (solutions[k] = w)
  catch err
    errors[k] = err
  end
  yieldto(coordinator, :done)
  return nothing
end

"""
    _evaluateRound!(values, waiting, blocks, residual!, zz, z, full)

One round of `_solveLockstep!`: the system at `zz` (the waiting blocks' trial unknowns, the rest as in `z`), each
waiting block's rows into `values`. Where that throws (a trial point outside a function's domain, an assert), each
waiting block evaluated alone, its trial unknowns in `z`: its value or its error is what its solve alone would see.
"""
function _evaluateRound!(values::Vector{Any}, waiting::Vector{Int}, blocks::Vector{Tuple{Vector{Int}, Vector{Int}}},
                         @nospecialize(residual!::Function), zz::Vector{Float64}, z::Vector{Float64},
                         full::Vector{Float64})::Nothing
  try
    residual!(full, zz)
    for k::Int in waiting
      #= its block has copied the values of the round before (`_lockstepBlock!`): their vector again =#
      local v::Any = values[k]
      if v isa Vector{Float64}
        copyto!(v, view(full, blocks[k][1]))
      else
        values[k] = full[blocks[k][1]]
      end
    end
    return nothing
  catch err
    err isa InterruptException && rethrow()
  end
  local alone::Vector{Float64} = similar(z)
  for k::Int in waiting
    local (rows::Vector{Int}, cols::Vector{Int}) = blocks[k]
    copyto!(alone, z)
    alone[cols] .= view(zz, cols)
    try
      residual!(full, alone)
      values[k] = full[rows]
    catch err
      err isa InterruptException && rethrow()
      values[k] = err
    end
  end
  return nothing
end

"""
    initialBlocks(residual!, z, scale, structure) -> Union{Nothing, Tuple{blocks, reads}}

The blocks of the initial system `residual!(res, z) = 0` in the order they are solved: (residual rows, unknowns), from
a perfect matching of the rows to the unknowns they read (`structure`, the code generation's `InitialSystem`: every
branch of an if-expression read, as OpenModelica's matching; where it has none `_initialIncidence`) and the strongly
connected components of the rows (Tarjan: a row's block after the blocks of the unknowns it reads); with the unknowns
each row reads. `nothing` for a system without a perfect matching, without an incidence, or of one block.
"""
function initialBlocks(@nospecialize(residual!::Function), z::Vector{Float64}, scale::Vector{Float64},
                       structure::Union{Nothing, Vector{Vector{Int}}}
                       )::Union{Nothing, Tuple{Vector{Tuple{Vector{Int}, Vector{Int}}}, Vector{Vector{Int}}}}
  local n::Int = length(z)
  n > 1 || return nothing
  local reads::Union{Nothing, Vector{Vector{Int}}} =
    structure === nothing ? _initialIncidence(residual!, z, scale) : structure
  reads === nothing && return nothing
  local colOfRow::Vector{Int} = zeros(Int, n)
  local rowOfCol::Vector{Int} = zeros(Int, n)
  local visited::BitVector = falses(n)
  for i::Int in 1:n
    fill!(visited, false)
    _augment!(i, reads, colOfRow, rowOfCol, visited) || return nothing
  end
  local after::Vector{Vector{Int}} = [Int[rowOfCol[c] for c in reads[i] if c != colOfRow[i]] for i in 1:n]
  local components::Vector{Vector{Int}} = _stronglyConnected(after)
  length(components) > 1 || return nothing
  return (Tuple{Vector{Int}, Vector{Int}}[(rows, colOfRow[rows]) for rows in components], reads)
end

"""
    _initialIncidence(residual!, z, scale) -> Union{Nothing, Vector{Vector{Int}}}

Per residual row, the unknowns it reads: the rows that change when one unknown moves by 1e-4 of its scale, at `z` and
at two generic points beside it (a value that is not defined at the start values, a reading that cancels at one point).
A row counts at the points where it is finite; `nothing` where a row is finite at none of them.
"""
function _initialIncidence(@nospecialize(residual!::Function), z::Vector{Float64},
                           scale::Vector{Float64})::Union{Nothing, Vector{Vector{Int}}}
  local n::Int = length(z)
  local depends::BitMatrix = falses(n, n)
  local seen::BitVector = falses(n)
  local r::Vector{Float64} = zeros(n)
  local rp::Vector{Float64} = zeros(n)
  for j::Int in 0:2
    local g::Vector{Float64} =
      j == 0 ? copy(z) : [z[k] + scale[k] * (0.1 + 0.07 * mod(k * (2j + 5), 11) / 11) for k in 1:n]
    try
      residual!(r, g)
      local finite::BitVector = isfinite.(r)
      any(finite) || continue
      local gp::Vector{Float64} = similar(g)
      for k::Int in 1:n
        copyto!(gp, g)
        gp[k] += 1.0e-4 * scale[k]
        residual!(rp, gp)
        for i::Int in 1:n
          (finite[i] && !(rp[i] == r[i])) && (depends[i, k] = true)
        end
      end
      seen .|= finite
    catch err
      err isa InterruptException && rethrow()
      continue
    end
  end
  all(seen) || return nothing
  return Vector{Int}[findall(view(depends, i, :)) for i in 1:n]
end

"An augmenting path from row `i` (Kuhn's matching): `true` where `i` got an unknown."
function _augment!(i::Int, reads::Vector{Vector{Int}}, colOfRow::Vector{Int}, rowOfCol::Vector{Int},
                   visited::BitVector)::Bool
  for c::Int in reads[i]
    visited[c] && continue
    visited[c] = true
    if rowOfCol[c] == 0 || _augment!(rowOfCol[c], reads, colOfRow, rowOfCol, visited)
      colOfRow[i] = c
      rowOfCol[c] = i
      return true
    end
  end
  return false
end

"""
    _stronglyConnected(after) -> Vector{Vector{Int}}

The strongly connected components of the graph `i -> after[i]` (Tarjan), each after the components it reaches: the
order the blocks are solved in.
"""
function _stronglyConnected(after::Vector{Vector{Int}})::Vector{Vector{Int}}
  local n::Int = length(after)
  local index::Vector{Int} = zeros(Int, n)
  local low::Vector{Int} = zeros(Int, n)
  local onStack::BitVector = falses(n)
  local stack::Vector{Int} = Int[]
  local components::Vector{Vector{Int}} = Vector{Int}[]
  #= Base's: this module's Ref is SimCode's reference =#
  local counter::Base.RefValue{Int} = Base.Ref(0)
  for v::Int in 1:n
    index[v] == 0 && _tarjan!(v, after, index, low, onStack, stack, components, counter)
  end
  return components
end

"One visit of Tarjan's algorithm from `v`."
function _tarjan!(v::Int, after::Vector{Vector{Int}}, index::Vector{Int}, low::Vector{Int}, onStack::BitVector,
                  stack::Vector{Int}, components::Vector{Vector{Int}}, counter::Base.RefValue{Int})::Nothing
  counter[] += 1
  index[v] = counter[]
  low[v] = counter[]
  push!(stack, v)
  onStack[v] = true
  for w::Int in after[v]
    if index[w] == 0
      _tarjan!(w, after, index, low, onStack, stack, components, counter)
      low[v] = min(low[v], low[w])
    elseif onStack[w]
      low[v] = min(low[v], index[w])
    end
  end
  if low[v] == index[v]
    #= the component: the stack from `v` on =#
    local at::Int = something(findlast(==(v), stack))
    local component::Vector{Int} = stack[at:end]
    resize!(stack, at - 1)
    for w::Int in component
      onStack[w] = false
    end
    push!(components, sort!(component))
  end
  return nothing
end
