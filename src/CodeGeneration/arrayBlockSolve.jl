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
Large algebraic loops of an array model (blocks of more than NEWTON_BLOCK_SIZE equation instances: loops that couple
the elements, MSL EngineV6's cylinders through the crankshaft), torn (`_tearBlock`), solved inside its equations, so the
solver integrates the states only: Newton on the residuals in the iteration variables, the Jacobian by colored finite
differences and its factorization kept from call to call (a simplified Newton, refreshed where it would not converge
in time), from the last solution.
=#

const _SPARSE = ModelingToolkit.Symbolics.SparseArrays
const _LINALG = ModelingToolkit.Symbolics.SparseArrays.LinearAlgebra
const _UMFPACK_LU = _SPARSE.UMFPACK.UmfpackLU{Float64, Int}

"Blocks of up to this many iteration variables are factored dense (LAPACK, in place), larger ones sparse (UMFPACK)."
const DENSE_BLOCK_SIZE = 128

"Singular values of a dense block's Jacobian below this share of the largest are zero (`_blockJacobian!`)."
const RANK_TOLERANCE = 1.0e-6

"""
The most column colors of a linear loop's Jacobian for its direct solve in every call (`_blockLinear!`): a Jacobian
costs one evaluation per color, Newton with a kept one about eight in all (MSL EngineV6's loops of two unknowns).
"""
const LINEAR_DIRECT_COLORS = 4

"""
The margin of a linear loop's tolerance over its measured round-off steps (`BlockSolver.floor`, `_measureFloor!`).
"""
const FLOOR_MARGIN = 4.0

"The largest tolerance a measured round-off step gives (of the value): the bound of the steps that stop contracting."
const FLOOR_LIMIT = 1.0e-5

"The solves with kept factors a linear loop's measured round-off steps are used for, before they are measured again."
const FLOOR_LIFE = 50

"""
    columnColors(S) -> Vector{Int}

A greedy coloring of the columns of the sparse pattern `S`: columns that share no row get one color, so one residual
evaluation perturbing all of a color's columns gives each of their Jacobian columns (Curtis, Powell, Reid).
"""
function columnColors(S::_SPARSE.SparseMatrixCSC{Float64, Int})::Vector{Int}
  local colors::Vector{Int} = zeros(Int, size(S, 2))
  local used::Vector{BitVector} = BitVector[]
  for j in 1:size(S, 2)
    local rows::AbstractVector{Int} = @view S.rowval[S.colptr[j]:(S.colptr[j + 1] - 1)]
    local c::Int = _firstFreeGroup(used, rows)
    if c == 0
      push!(used, falses(size(S, 1)))
      c = length(used)
    end
    local taken::BitVector = used[c]
    for r::Int in rows
      taken[r] = true
    end
    colors[j] = c
  end
  return colors
end

"""
    BlockSolver(pattern, colors, guess, linear = false; nominal = ones(length(guess)))

The solver of one large algebraic loop of an array model (`blockSolve!`): the columns of each color of its residuals'
sparsity in its iteration variables, the Jacobian on that sparsity and its factorization, kept between calls (dense
up to `DENSE_BLOCK_SIZE` variables: the factors in place with their pivots; else sparse), the last solution (the next
call's guess; the start values until a solve succeeded), the size of each of its residuals there (`rsolved`; -1
before the first) and counters (residual evaluations, Jacobians, failed solves).
`rankDeficient`: the dense Jacobian was singular and `factors` holds its pseudo-inverse (`_blockJacobian!`).
`linear`: the residuals are affine in the iteration variables (`_affineIn` of the explicit solutions and residuals).
`held`: the discrete state at its last Jacobian (`_holdDiscretes!`), which its kept factors are for.
`nominal`: the iteration variables' nominal values (1 without the attribute), the scale of the differences, the steps
and the varied starts below 1 in size: as in OpenModelica's solvers, max(nominal, |x|) where the scale was max(1, |x|).
`start`: the start values (the guess the solver was made with), the last guess where none from the last solution
converges.
`floor`: of a linear loop, each unknown's round-off step, of its value (`_measureFloor!`): the steps of its exact
matrix that stopped contracting, times `FLOOR_MARGIN`; a step within it is converged (`_relativeStep`). Zero until
measured and after `floorLife` solves with kept factors (`FLOOR_LIFE`), when it is measured again.
`past`: the last solution on another branch than the run's (`_keepPastRoots!`); empty before there was one.
`fixed`: the values of the residuals' parts that do not depend on the iteration variables (`_hoistFixed`); `hasFixed`: they are
those of the present solve (`solving`).
"""
mutable struct BlockSolver
  const groups::Vector{Vector{Int}}
  const J::_SPARSE.SparseMatrixCSC{Float64, Int}
  const dense::Bool
  const linear::Bool
  const factors::Matrix{Float64}
  const pivots::Vector{_LINALG.BlasInt}
  F::Union{Nothing, _UMFPACK_LU}
  factored::Bool
  rankDeficient::Bool
  const y::Vector{Float64}
  const x::Vector{Float64}
  const r::Vector{Float64}
  const rp::Vector{Float64}
  const xp::Vector{Float64}
  const dx::Vector{Float64}
  const h::Vector{Float64}
  const held::Vector{Float64}
  const nominal::Vector{Float64}
  const start::Vector{Float64}
  const floor::Vector{Float64}
  floorLife::Int
  solved::Bool
  const rsolved::Vector{Float64}
  residuals::Int
  jacobians::Int
  failures::Int
  past::Vector{Float64}
  const fixed::Vector{Float64}
  solving::Bool
  hasFixed::Bool
end

"""
    _evaluatesFixed!(s, size) -> Bool

Whether this evaluation of the loop's residuals evaluates their fixed parts, `size` values in `s.fixed` (`BLOCK_k_fixed!`): the first
one of a solve, and each outside a solve (`_passBlock!`).
"""
@inline function _evaluatesFixed!(s::BlockSolver, size::Int)::Bool
  s.hasFixed && return false
  length(s.fixed) == size || resize!(s.fixed, size)
  return true
end

"""
A copy of a solver for a copied problem (`deepcopy(prob.p)`): its buffers and dense factors copied, a sparse
factorization not (the copy factors again: a copied UMFPACK object shared its C memory with the original's).
"""
function Base.deepcopy_internal(s::BlockSolver, dict::IdDict)::BlockSolver
  haskey(dict, s) && return dict[s]
  local c::BlockSolver = BlockSolver(Vector{Int}[copy(g) for g in s.groups], copy(s.J), s.dense, s.linear, copy(s.factors), copy(s.pivots),
                                     nothing, s.dense && s.factored, s.rankDeficient, copy(s.y), copy(s.x), copy(s.r),
                                     copy(s.rp), copy(s.xp),
                                     copy(s.dx), copy(s.h), copy(s.held), copy(s.nominal), copy(s.start), copy(s.floor), s.floorLife,
                                     s.solved, copy(s.rsolved),
                                     s.residuals, s.jacobians,
                                     s.failures, copy(s.past), copy(s.fixed), false, false)
  dict[s] = c
  return c
end

"""
    _columnsByColor(colors, n) -> Vector{Vector{Int}}

The columns `1:n` of each color of `colors` (`columnColors`), in order.
"""
function _columnsByColor(colors::Vector{Int}, n::Int)::Vector{Vector{Int}}
  local filled::Vector{Int} = zeros(Int, maximum(colors; init = 0))
  for j::Int in 1:n
    filled[colors[j]] += 1
  end
  local groups::Vector{Vector{Int}} = Vector{Int}[Vector{Int}(undef, k) for k::Int in filled]
  fill!(filled, 0)
  for j::Int in 1:n
    local c::Int = colors[j]
    filled[c] += 1
    groups[c][filled[c]] = j
  end
  return groups
end

function BlockSolver(pattern::_SPARSE.SparseMatrixCSC{Float64, Int}, colors::Vector{Int}, guess::Vector{Float64},
                     linear::Bool = false; nominal::Vector{Float64} = ones(length(guess)))::BlockSolver
  local n::Int = length(guess)
  length(nominal) == n || throw(DimensionMismatch("$(length(nominal)) nominal values for $(n) unknowns"))
  local groups::Vector{Vector{Int}} = _columnsByColor(colors, n)
  local dense::Bool = n <= DENSE_BLOCK_SIZE
  return BlockSolver(groups, copy(pattern), dense, linear, zeros(dense ? n : 0, dense ? n : 0), zeros(_LINALG.BlasInt, dense ? n : 0),
                     nothing, false, false, copy(guess), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n),
                     Float64[], copy(nominal), copy(guess), zeros(n), 0, false, fill(-1.0, n), 0, 0, 0, Float64[], Float64[], false, false)
end

"A solve without parameters (the solver's own tests): its residuals read no discrete state (`_holdDiscretes!`)."
_holdDiscretes!(::BlockSolver, ::Nothing)::Nothing = nothing

"A solve without parameters: kept factors are for its matrix (`_sameDiscretes`)."
_sameDiscretes(::BlockSolver, ::Nothing)::Bool = true

"""
    BlockResidual(blocks!, k)

The residual function of a model's `k`-th large algebraic loop: `blocks!(k, res, y, du, a, u, p, t, z, mode, fire)`,
the model's one function that calls its loops' residual functions (`BLOCKS!`, a branch per loop). `blockSolve!` and
`_passBlock!` are specialized on the residual's type: one type per model, not one per loop (MSL EngineV6, 13 loops:
0.225 s of compile each).
"""
struct BlockResidual{F <: Function} <: Function
  blocks!::F
  k::Int
end

@inline (r::BlockResidual)(res::AbstractVector, y::AbstractVector, du::AbstractVector, a::AbstractVector, u::AbstractVector, p,
                           t::Real, z::CrossingOut, mode::Bool, fire::Bool)::Nothing =
  r.blocks!(r.k, res, y, du, a, u, p, t, z, mode, fire)

"""
    blockSolve!(s, residual!, du, a, u, p, t, z, mode, fire)

Solve a large algebraic loop of an array model where the equations reach it: `residual!(res, y, du, a, u, p, t, z,
mode, fire)` places the iteration variables `y` where the equations read them (du, a), computes the loop's other
unknowns from them and evaluates its residuals. Newton from the last solution with the kept factorization, else with
a Jacobian in every step (also from the start values), then with differences over sqrt(eps) of each unknown's own
size, over a step of the unknowns' size, with shortened steps, and for a loop never solved from its start values
varied (all, then those at which the residuals are not finite, `_finiteStart!`); the relations keep their values during the solve, then the residuals are evaluated once more at the solution
with the caller's `z` and `mode` (crossing functions, relation values). Last, the solution kept on another branch
(`past`). Where no solve converges, the unknowns are
NaN (the solver rejects the step; an initialization fails). An iterate whose last Jacobian was singular is no
solution (`rankDeficient`: its steps were least-norm steps, small where the residuals are not), but where all else
fails one whose residuals are zero to round-off (`_consistentIterate`: a loop singular in its mode and consistent).
A linear loop whose Jacobian costs at most `LINEAR_DIRECT_COLORS` evaluations is solved directly first
(`_blockLinear!`).
"""
function blockSolve!(s::BlockSolver, residual!::R, du::AbstractVector, a::AbstractVector, u::AbstractVector, p, t::Real,
                     z::CrossingOut, mode::Bool, fire::Bool)::Nothing where {R <: Function}
  eltype(a) === Float64 ||
    error("array model: an algebraic loop solved in the equations needs Float64 values (a solver with finite differences)")
  #= of concrete type: an abstract `Tuple` boxed it (208 B per call) and made each residual call a dynamic one =#
  local args::Tuple{typeof(du), typeof(a), typeof(u), typeof(p), typeof(t), CrossingOut, Bool, Bool} =
    (du, a, u, p, t, NO_CROSSINGS, false, fire)
  local before::Int = s.residuals
  (s.solving, s.hasFixed) = (true, false)
  s.x .= s.y
  local ok::Bool = s.linear && length(s.groups) <= LINEAR_DIRECT_COLORS && _blockAttempt!(s, residual!, args, :linear)
  if !(ok && !s.rankDeficient)
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, s.solved ? :kept : :full)
  end
  #= a linear loop whose kept factors failed: differences over the unknowns' size (exact for it) before the standard
     ones, whose round-off times a bad condition leaves no contraction (below). MSL Spice3BenchmarkFourBitBinaryAdder's
     loops of 26 unknowns (a gate's nodes, its transistors' junctions states): :full and :fine failed after 51
     Jacobians each and :coarse solved, in 7200 of 37800 right-hand sides; the simulation 93 s to 50 s, its states
     within 1.2e-4 V of omc's (9.9e-4 V before) =#
  local linearFirst::Bool = s.linear && !(ok && !s.rankDeficient)
  if linearFirst
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, :coarse)
  end
  if !(ok && !s.rankDeficient) && s.solved
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, :full)
  end
  if !(ok && !s.rankDeficient)
    #= unknowns far below 1 whose standard differences, over at least sqrt(eps), cross a kink of the residuals
       (`_differenceStep`; MSL DifferentialAmplifier's op-amp limiter): differences over their own size =#
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, :fine)
  end
  if !(ok && !s.rankDeficient) && !linearFirst
    #= a loop linear in its unknowns and badly conditioned (ideal switches: both thyristors of a commutating pair
       conducting for a pass of the event iteration, 1e-5 ohm against 1e5): the forward differences' round-off,
       1e-8 of the Jacobian, times the condition leaves Newton's method no contraction. Differences over a step of
       the unknowns' size are exact for a linear loop (`coarse`) =#
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, :coarse)
    #= of a nonlinear loop, a solution only where it is one by the local slopes (`_localRoot!`) =#
    (ok && !s.rankDeficient && !s.linear) && (ok = _localRoot!(s, residual!, args))
  end
  if !(ok && !s.rankDeficient)
    #= a loop whose full Newton steps overshoot (a pipe's flow, the root of the pressure difference, at zero flow:
       each step lands as far on the other side): steps shortened until the residuals fall (`_blockDamped!`) =#
    s.x .= s.y
    ok = _blockAttempt!(s, residual!, args, :damped)
  end
  if !(ok && !s.rankDeficient) && s.solved
    #= the last solution a guess from which no Newton converges (Buildings HeatPumpDHWTank: the tank's valve loop,
       its pressures 303359 from the last solution, 300132 from the start values; the run stopped, every step
       rejected): from the start values, as OpenModelica's solvers retry =#
    for kind in (:full, :damped)
      s.x .= s.start
      ok = _blockAttempt!(s, residual!, args, kind)
      (ok && !s.rankDeficient) && break
    end
  end
  if !(ok && !s.rankDeficient) && !s.solved
    #= start values at which the residuals are stationary in an unknown (a MOSFET's current at a drain-source
       voltage of zero is even in it: the Jacobian's column is zero and no step leaves the point; MSL Spice3 Nand,
       its output node at 0 V): from the start values varied by 0.1 of their size, as OpenModelica's "vary the
       initial values" (nonlinearSolverHybrd.c: x += 0.1 nominal), with shortened steps =#
    s.x .= s.y .+ 0.1 .* max.(s.nominal, abs.(s.y))
    ok = _blockAttempt!(s, residual!, args, :damped)
  end
  if !(ok && !s.rankDeficient) && !s.solved
    #= start values at which the residuals are not finite: only the unknowns that make them so varied =#
    s.x .= s.y
    ok = _finiteStart!(s, residual!, args) && _blockAttempt!(s, residual!, args, :damped)
  end
  if !(ok && !s.rankDeficient) && !isempty(s.past)
    #= just past the end of a solution branch: the solution found further on (`_keepPastRoots!`) =#
    s.x .= s.past
    ok = _blockAttempt!(s, residual!, args, :full)
  end
  if !(ok && !s.rankDeficient)
    #= a loop singular in its present mode but consistent (MSL OpenTank's ports above the level, both closed:
       `m_flow = 0` from either side, the pressures free up to the pipe's equation): an iterate of least-norm steps
       whose residuals are zero to round-off, as OpenModelica's solver accepts it (MSL TanksWithOverflow's overflow
       pipe at the start); one whose residuals stay (rows without a derivative) is none =#
    for kind in (:full, :damped)
      s.x .= s.y
      ok = _blockAttempt!(s, residual!, args, kind) && (!s.rankDeficient || _consistentIterate(s))
      ok && break
    end
    ok && (s.rankDeficient = false)
  end
  ok = ok && !s.rankDeficient
  if ok
    s.y .= s.x
    s.solved = true
    s.rsolved .= abs.(s.r)
    #= a linear loop's measured round-off steps: for `FLOOR_LIFE` solves that iterated =#
    if s.floorLife > 0 && s.residuals > before + 1
      s.floorLife -= 1
      s.floorLife == 0 && fill!(s.floor, 0.0)
    end
  else
    s.failures += 1
    fill!(s.x, NaN)
  end
  #= the last evaluation was at the solution unless crossing functions or relation values are asked for =#
  if ok
    (_noCrossings(z) && !mode) || residual!(s.r, s.x, du, a, u, p, t, z, mode, fire)
  else
    #= of a loop that did not solve at its NaN unknowns, for what the equations after it read; a function's assert
       there (`x0 < x1` of NaN: MSL Fluid's regFun3 in a pipe's friction) is no other failure than the loop's. Fixed parts
       that throw are NaN too: thrown again here, before the unknowns are placed, they left the loop's unknowns at their
       last values, and the run went on =#
    s.hasFixed || (fill!(s.fixed, NaN); s.hasFixed = true)
    try
      residual!(s.r, s.x, du, a, u, p, t, z, mode, fire)
    catch err
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      fill!(s.r, NaN)
    end
  end
  (s.solving, s.hasFixed) = (false, false)
  return nothing
end

"""
    _finiteStart!(s, residual!, args) -> Bool

The unknowns `s.x` at which residuals are not finite, those of them varied by 0.1 of their nominal values that leave more
residuals finite, the others as they are; whether all residuals are finite there, and were not before. A divisor that
starts at zero: MSL FluxTubes' `R_m = 1/G_m`, the permeance an unknown of the loop beside the flux density B; varied
with it, the reluctance far off at B = 0.1 T, the shortened steps crept (100 of them, a hundredth of the way each).
"""
function _finiteStart!(s::BlockSolver, residual!::R, args::Tuple)::Bool where {R <: Function}
  all(isfinite, s.x) || return false
  _trialResiduals!(s, residual!, args)
  local finite::Int = count(isfinite, s.r)
  finite == length(s.r) && return false
  for j::Int in eachindex(s.x)
    local xj::Float64 = s.x[j]
    s.x[j] = xj + 0.1 * max(s.nominal[j], abs(xj))
    _trialResiduals!(s, residual!, args)
    local now::Int = count(isfinite, s.r)
    now > finite ? (finite = now) : (s.x[j] = xj)
    finite == length(s.r) && return true
  end
  return false
end

"""
    _localRoot!(s, residual!, args) -> Bool

Whether the iterate `s.x` of Newton with differences over the unknowns' size (`:coarse`) is a solution of a nonlinear
loop: the Newton step there with standard differences (`_blockJacobian!`) within 1e-5 of the values (as
`_blockNewton!`'s steps that stop contracting); the last evaluation is at `s.x`. Such differences are secants over the
unknowns' size, exact for an affine loop only: across an exponential they are many times its slope at the iterate, and
the steps they give shrink to zero where the residuals do not. MSL HeatingNPN_NORGate and HeatingPNP_NORGate (their
capacitances 0): a transistor's junction temperature at 219 K and its collector at -9.2 V of a -6 V supply, the
residuals 4.05 after 28 contracting steps (2.75 at the guess); the run went on from there (the heat capacitor's
temperature 178 K at the end, omc 332 K). The Jacobian evaluated here is kept as the block's (a least-norm one is not).
"""
function _localRoot!(s::BlockSolver, residual!::R, args::Tuple)::Bool where {R <: Function}
  try
    local near::Bool = _blockJacobian!(s, residual!, args)
    if near
      _blockStep!(s)
      near = _relativeStep(s.x, s.dx, s.nominal) <= 1.0e5
    end
    if s.rankDeficient
      s.rankDeficient = false
      s.factored = false
    end
    residual!(s.r, s.x, args...)
    s.residuals += 1
    return near && all(isfinite, s.r)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    return false
  end
end

"""
    _consistentIterate(s) -> Bool

Whether the residuals `s.r` at the iterate `s.x` of the block's Jacobian `s.J` are zero to round-off
(`_consistentResiduals`).
"""
_consistentIterate(s::BlockSolver)::Bool = _consistentResiduals(s.r, s.J, s.x, s.nominal)

"""
    _consistentResiduals(r, J, x, nominal) -> Bool

Whether the residuals `r` at the iterate `x` are zero to round-off: each within 1e-8 of what the row's terms move by
over the unknowns' size (its Jacobian row's entries times the unknowns, at least their nominal values); a row without
a derivative within `ZERO_ROW_ROUNDOFF` of the largest row's (Buildings Test4NodesFeeder BalancedStepUp.DD: a
delta-delta transformer's current balance, its row without a derivative at 1.4e-14 against rows of 33, was NaN at
every step). The test of an iterate of least-norm steps (a singular Jacobian), whose step goes to zero where the
residuals are only stationary: `blockSolve!`'s (`_consistentIterate`) and `loopFamilySolve!`'s.
"""
function _consistentResiduals(r::Vector{Float64}, J::_SPARSE.SparseMatrixCSC{Float64, Int}, x::Vector{Float64},
                              nominal::AbstractVector{Float64})::Bool
  local scale::Vector{Float64} = zeros(length(r))
  for j in axes(J, 2), k in _SPARSE.nzrange(J, j)
    scale[J.rowval[k]] += abs(J.nzval[k]) * max(nominal[j], abs(x[j]))
  end
  return _withinRoundoff(r, scale)
end

"`_consistentResiduals` of a dense Jacobian (a loop family's, `loopFamilySolve!`)."
function _consistentResiduals(r::Vector{Float64}, J::Matrix{Float64}, x::Vector{Float64},
                              nominal::AbstractVector{Float64})::Bool
  local scale::Vector{Float64} = zeros(length(r))
  for j in axes(J, 2), i in eachindex(r)
    scale[i] += abs(J[i, j]) * max(nominal[j], abs(x[j]))
  end
  return _withinRoundoff(r, scale)
end

"A row without a derivative's residual, relative to the largest row's scale, that is round-off (`_consistentResiduals`)."
const ZERO_ROW_ROUNDOFF = 1.0e-12

"Whether each residual `r[i]` is within 1e-8 of its row's `scale[i]`, a row of scale 0 within `ZERO_ROW_ROUNDOFF` of the largest."
function _withinRoundoff(r::Vector{Float64}, scale::Vector{Float64})::Bool
  local floor::Float64 = ZERO_ROW_ROUNDOFF * maximum(scale; init = 0.0)
  return all(i::Int -> isfinite(r[i]) && abs(r[i]) <= max(1.0e-8 * scale[i], floor), eachindex(r))
end

"""
    _blockAttempt!(s, residual!, args, kind) -> Bool

One attempt of `blockSolve!`: the direct solve of a linear loop (`kind` `:linear`, `_blockLinear!`), Newton with the
kept factorization (`:kept`), with a Jacobian in every step
(`:full`), that with differences over the unknowns' size (`:coarse`) or over sqrt(eps) of each one's own size
(`:fine`, `_differenceStep`), or with shortened steps (`:damped`,
`_blockDamped!`). An error of the residuals at an iterate or at a point the Jacobian's
differences perturb (a domain error: `cos` of an infinite angle, a root of a negative number; a function's assert:
the scalar path's `_RHS_STEP_ERRORS`) is a failed attempt, kept as the right-hand side's last error
(`StepRejectingRHS`): thrown on, it ended a run from the check of the asserts after a step, which no wrapper guards
(MSL MultiBody UniversalConstraint).
"""
function _blockAttempt!(s::BlockSolver, residual!::R, args::Tuple, kind::Symbol)::Bool where {R <: Function}
  try
    kind === :damped && return _blockDamped!(s, residual!, args)
    kind === :linear && return _blockLinear!(s, residual!, args)
    return _blockNewton!(s, residual!, args, kind !== :kept;
                         differences = kind in (:coarse, :fine) ? kind : :standard)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    return false
  end
end

"""
    _blockNewton!(s, residual!, args, full) -> Bool

Newton on the block's residuals from `s.x` (in place), the last evaluation at the returned iterate. `full`: a Jacobian
in every step (from the start values, or where the kept one failed); otherwise the kept factorization while the steps
contract fast enough to converge within the iterations left (at least twofold; as many iterations as a Jacobian costs
evaluations, its colors, and ten: EngineV6's linear loop of 90 variables, 47 colors, refreshed its Jacobian in half the
calls with ten), else a Jacobian at the current iterate. Within 1e-10 of their values (every step component, relative,
absolute near zero) the steps go on while they contract at least twofold, to round-off (1e-15): a solve's last digits
then do not depend on its guess (a relation on a loop's unknown flipped back and forth between the passes of an event
iteration and the checks after the steps, its hysteresis 1e-12 at a tolerance of 1e-8, below the loop's 1e-10). The
guess is kept when its first step is at round-off already, or within 1e-8 with each of its residuals no larger than
at the solution last accepted (`rsolved`, `_withinSolved`: a solve from its own solution returns it); the steps of a
Jacobian of this call that stop contracting end within 1e-5 (EngineV6's forces of 1e9 cancel to zero only that far).
A linear loop (`s.linear`): its Jacobian by differences over the unknowns' size (`:coarse`) is its matrix, so one for
the call, also where kept factors do not converge (not one per step: MSL Spice3BenchmarkFourBitBinaryAdder's `:coarse`
solves took 4.1 Jacobians each; a guess of 1e25 from a trial point of the solver still takes the steps its round-off
needs); the steps of that matrix that stop contracting are the loop's round-off steps (`_measureFloor!`), the
tolerance of each unknown in the solves after it (`_relativeStep`), which then converge with the kept factors: the
adder's linear loops 11.2 Jacobians to 2.0 per right-hand side, 603 to 96 per Jacobian of the model; its simulation
29.6 s to 25.0 s, the states within 8.7e-7 V of those before at reltol 1e-8.
"""
function _blockNewton!(s::BlockSolver, residual!::R, args::Tuple, full::Bool;
                       differences::Symbol = :standard)::Bool where {R <: Function}
  local x::Vector{Float64} = s.x; local r::Vector{Float64} = s.r; local dx::Vector{Float64} = s.dx
  residual!(r, x, args...)
  s.residuals += 1
  local fresh::Bool = false
  #= a linear loop's Jacobian by differences over the unknowns' size is its matrix: one for the call, also where
     kept factors do not converge (standard differences of a coefficient of 1e-12 beside terms of 1e-3 are round-off) =#
  differences = (s.linear && !full) ? :coarse : differences
  local exact::Bool = s.linear && differences === :coarse
  if full || !s.factored
    _blockJacobian!(s, residual!, args; differences) || return false
    fresh = true
  end
  local maxiters::Int = full ? 50 : 10 + length(s.groups)
  local previous::Float64 = Inf
  #= the steps taken with an exact matrix of this call; the one before the last, its sizes, in s.xp (`_measureFloor!`) =#
  local exactSteps::Int = 0
  local slow::Bool = false
  for iteration in 1:maxiters
    all(isfinite, r) || return false
    (exact && fresh && exactSteps > 0) && (s.xp .= abs.(dx))
    _blockStep!(s)
    local step::Float64 = _relativeStep(x, dx, s.nominal, s.floor)
    #= EngineV6's piston speed at top dead center, zero to round-off, flipped a relation in every pass of the event
       iteration while each solve stepped again. A badly conditioned loop's step at its solution is round-off times
       the condition, beyond 1e-15 of the values: a guess whose residuals are no larger than those at the solution
       last accepted (`rsolved`, at the same guess the same ones) is kept too. MSL ThyristorBridge2mPulse_DC_Drive, a
       commutating pair of thyristors (1e-5 ohm against 1e5): residuals of 2e-15 to 6e-15 of their terms, steps of
       1e-10 back and forth, a thyristor's `s < 0` at s = +-1.1e-10 flipped in every pass. Only where the step is
       within 1e-8 of the values (`step <= 100`): DC_Drive's are up to 10; a guess far from the solution whose
       residuals are small for the loop's scale was kept as well (MSL ThyristorBridge2mPulse_R: steps up to 7e14, the
       mean values off from the first period). Each residual against its own size there, not the largest of all
       (`_withinSolved`) =#
    if iteration == 1 && (step <= 1.0e-5 || (step <= 100.0 && _withinSolved(r, s.rsolved)))
      #= else on with the fresh Jacobian's step, in s.dx =#
      fresh || _solvedByFresh!(s, residual!, args, differences) || ((fresh, step) = (true, Inf))
    end
    if iteration == 1 && (step <= 1.0e-5 || (step <= 100.0 && _withinSolved(r, s.rsolved)))
      #= a Jacobian of this call evaluated last at its perturbed points (the equations' du and a there): back at the
         iterate =#
      if fresh
        residual!(r, x, args...)
        s.residuals += 1
      end
      return true
    end
    x .-= dx
    all(isfinite, x) || return false
    residual!(r, x, args...)
    s.residuals += 1
    local rate::Float64 = step / previous
    previous = step
    (exact && fresh) && (exactSteps += 1)
    if step <= 1.0e-5 || (step <= 1.0 && rate > 0.5)
      (fresh || _solvedByFresh!(s, residual!, args, differences)) && return all(isfinite, r)
      (fresh, previous) = (true, Inf)
      continue
    end
    step <= 1.0 && continue
    if rate >= 1.0 && fresh && _relativeStep(x, dx, s.nominal) <= 1.0e5
      all(isfinite, r) || return false
      exact && _measureFloor!(s, exactSteps >= 2)
      return true
    end
    if full
      exact || _blockJacobian!(s, residual!, args; differences) || return false
    elseif rate > 0.5 || step * rate^(maxiters - iteration) > 1.0
      #= diverging with a Jacobian of this call: the full Newton's; slow with one: on with it =#
      (fresh && rate >= 1.0) && return false
      if !fresh
        #= a linear loop's kept factors, one step whose rate does not reach the tolerance in the iterations left: the
           rates of an iteration with a fixed matrix are not one number (an unknown that follows the others' errors
           1e9 times over: 0.5 in one step, 1e-3 in the next); a Jacobian after the second such step =#
        if exact && rate < 1.0 && !slow
          slow = true
        else
          _blockJacobian!(s, residual!, args; differences) || return false
          fresh = true
          previous = Inf
        end
      end
    else
      slow = false
    end
  end
  #= the iterations used up while polishing: within 1e-10 =#
  return previous <= 1.0 && all(isfinite, r)
end

"""
    _solvedByFresh!(s, residual!, args, differences) -> Bool

Whether the iterate `s.x`, a solution by the size of the step the block's kept factors give, is one: with factors of the
present discrete state, or residuals no larger than at the solution last accepted; else by the step of a Jacobian there,
within 1e-8 of the values. An event can replace a row: of OpenIPSL's line fault (2e-16 ohm: a coefficient of 2e15) the
factors gave a step of 1e-15 for a residual of 4.75 of the row after it, and the fault stayed on until the next Jacobian. A
singular Jacobian, or residuals that throw beside the iterate, say nothing: the iterate stands. Where it stands the kept
factors do too, from here on for this discrete state: a loop of several solutions close to each other (MSL
HeatingNPN_NORGate's transistors, heated by their currents) took another one with the new factors. Not factors with a row
that hides residuals now (`_hidesResiduals`): a fault cleared where its current is zero has a solution that fits both rows,
and the old one accepted every iterate after it. Where it does not stand, the new Jacobian is the block's, its step in
`s.dx`. The last evaluation is at `s.x`.
"""
function _solvedByFresh!(s::BlockSolver, residual!::R, args::Tuple, differences::Symbol)::Bool where {R <: Function}
  (_withinSolved(s.r, s.rsolved) || _sameDiscretes(s, args[4])) && return true
  local values::Vector{Float64} = copy(s.J.nzval)
  local factors::Matrix{Float64} = copy(s.factors)
  local pivots::Vector{_LINALG.BlasInt} = copy(s.pivots)
  local F::Union{Nothing, _UMFPACK_LU} = s.F
  s.F = nothing   #= the kept one is not factored again in place =#
  local regular::Bool = false
  local evaluated::Bool = true
  try
    regular = _blockJacobian!(s, residual!, args; differences) && !s.rankDeficient
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    evaluated = false
  end
  residual!(s.r, s.x, args...)
  s.residuals += 1
  if regular
    _blockStep!(s)
    _relativeStep(s.x, s.dx, s.nominal, s.floor) > 100.0 && return false
  end
  if evaluated && _hidesResiduals(s.J, values)
    #= the new factors; none of a singular Jacobian =#
    regular || ((s.factored, s.rankDeficient) = (false, false))
    return true
  end
  copyto!(s.J.nzval, values)
  copyto!(s.factors, factors)
  copyto!(s.pivots, pivots)
  s.F = F
  (s.factored, s.rankDeficient) = (true, false)
  _holdDiscretes!(s, args[4])
  return true
end

"How many times larger than now a row of the kept factors' Jacobian can be for them to be kept (`_hidesResiduals`)."
const STIFFER_ROW = 1.0e3

"""
Whether a row of the Jacobian with the values `before` is more than `STIFFER_ROW` times larger than that row of `J`: a step of
its factors is as much too small for the row's residual.
"""
function _hidesResiduals(J::_SPARSE.SparseMatrixCSC{Float64, Int}, before::Vector{Float64})::Bool
  local now::Vector{Float64} = zeros(size(J, 1))
  local then::Vector{Float64} = zeros(size(J, 1))
  for (k::Int, row::Int) in enumerate(J.rowval)
    now[row] = max(now[row], abs(J.nzval[k]))
    then[row] = max(then[row], abs(before[k]))
  end
  return any(i::Int -> then[i] > STIFFER_ROW * now[i], eachindex(now))
end

"""
    _blockLinear!(s, residual!, args) -> Bool

The solve of a loop whose residuals are affine in its unknowns (`s.linear`) from `s.x`. With kept factors made at the
present discrete state (`_sameDiscretes`) first one step with them: where the step after it is within 1e-10 of the
values the matrix has not moved (a circuit of constant resistances between switchings: two evaluations). A switching
changes the matrix, and that second step, of the old factors, measures the old one: MSL SMPM_Braking's diode bridge
at the start, its currents zero to round-off, took the kept factors' solution under each new set of relations, whose
round-off signs set the relations again (six relations alternating between two sets). Else the Jacobian at the iterate by differences over the unknowns'
size (exact for affine residuals, `:coarse`), one step with its factors, and steps of iterative refinement with them
while they are beyond 1e-10 of the values (at most two). False for a singular Jacobian, residuals not finite or
refinement that does not get within 1e-10 (the general attempts follow); the last evaluation is at the returned
iterate. A matrix that moves with the states (MSL EngineV6's loops of two unknowns) costs the Jacobian's colors and
three evaluations, where Newton with a kept Jacobian needed eight to nine.
"""
function _blockLinear!(s::BlockSolver, residual!::R, args::Tuple)::Bool where {R <: Function}
  local x::Vector{Float64} = s.x; local r::Vector{Float64} = s.r; local dx::Vector{Float64} = s.dx
  residual!(r, x, args...)
  s.residuals += 1
  all(isfinite, r) || return false
  if s.factored && !s.rankDeficient && _sameDiscretes(s, args[4])
    _blockStep!(s)
    x .-= dx
    all(isfinite, x) || return false
    residual!(r, x, args...)
    s.residuals += 1
    all(isfinite, r) || return false
    _blockStep!(s)
    _relativeStep(x, dx, s.nominal, s.floor) <= 1.0 && return true
  end
  (_blockJacobian!(s, residual!, args; differences = :coarse) && !s.rankDeficient) || return false
  for iteration in 1:3
    _blockStep!(s)
    #= a refinement step within 1e-10: the solution as the last step left it =#
    iteration > 1 && _relativeStep(x, dx, s.nominal, s.floor) <= 1.0 && return true
    x .-= dx
    all(isfinite, x) || return false
    residual!(r, x, args...)
    s.residuals += 1
    all(isfinite, r) || return false
  end
  #= refinement that does not converge (a badly conditioned loop): the general attempts =#
  return false
end

"""
    _withinSolved(r, rsolved) -> Bool

Whether each of the residuals `r` at a guess is no larger than it was at the solution last accepted (`rsolved`, their
sizes there; -1 before the first solve). Each against its own: a loop's equations have units of their own, and the
largest of all hid one that grew. MSL BatchPlant_StandardWater's loop of a tank's port, a valve and a pipe (unknowns:
two pressures of 1e5 Pa): the port's pressure equation left 4.7e-6 Pa at a solution, the valve's flow equation
2.8e-11 kg/s; at the next time of the event location (the valve's opening on a ramp) the flow equation's residual was
1.3e-7 kg/s, below 4.7e-6, and the guess was kept with a flow of -1.13e-6 kg/s where it is -1.00e-6. The crossing
function of `m_flow < -1e-6` was constant over the bracket, the crossing was placed where the flow is -5.2e-7, the
check after the step took it back, and the run did not pass t = 1.0000000018 (an event at every second step of
2.2e-16 s).
"""
function _withinSolved(r::Vector{Float64}, rsolved::Vector{Float64})::Bool
  for i in eachindex(r, rsolved)
    abs(r[i]) <= rsolved[i] || return false
  end
  return true
end

"""
The largest component of the step `dx` at `x` in units of 1e-10 of the values (relative; absolute near zero, in units
of the unknowns' nominal values).
"""
function _relativeStep(x::Vector{Float64}, dx::Vector{Float64}, nominal::Vector{Float64})::Float64
  local step::Float64 = 0.0
  for i in eachindex(x)
    step = max(step, abs(dx[i]) / (1.0e-10 * (nominal[i] + abs(x[i]))))
  end
  return step
end

"""
`_relativeStep` with each unknown's tolerance at least its measured round-off step `floor` (of its value, `BlockSolver.floor`):
the largest component of `dx` in units of its tolerance.
"""
function _relativeStep(x::Vector{Float64}, dx::Vector{Float64}, nominal::Vector{Float64}, floor::Vector{Float64})::Float64
  local step::Float64 = 0.0
  for i in eachindex(x)
    step = max(step, abs(dx[i]) / (max(1.0e-10, floor[i]) * (nominal[i] + abs(x[i]))))
  end
  return step
end

"""
    _measureFloor!(s, two)

The round-off steps of the linear loop of `s` from the steps of its exact matrix that stopped contracting at `s.x`: the
last one (`s.dx`) and, with `two`, the one before (its sizes in `s.xp`), of the values, times `FLOOR_MARGIN`, at most
`FLOOR_LIMIT`; used for `FLOOR_LIFE` solves with kept factors. An unknown with a coefficient of 1e-12 (a junction's
minimal conductance) in an equation of terms of 1e-3 has steps of 1e-7 of its value from the residuals' round-off:
the test of 1e-10 was out of reach, a solve ended only where the steps of a Jacobian of the call stopped contracting,
and each solve took a Jacobian (MSL Spice3BenchmarkFourBitBinaryAdder's loops of 26 unknowns: 2 per solve).
"""
function _measureFloor!(s::BlockSolver, two::Bool)::Nothing
  for i in eachindex(s.x)
    local sample::Float64 = two ? max(abs(s.dx[i]), s.xp[i]) : abs(s.dx[i])
    s.floor[i] = min(FLOOR_MARGIN * sample / (s.nominal[i] + abs(s.x[i])), FLOOR_LIMIT)
  end
  s.floorLife = FLOOR_LIFE
  return nothing
end

"""
    _blockDamped!(s, residual!, args) -> Bool

Newton on the block's residuals from `s.x` with a Jacobian in every step and each step shortened (halved, at most
twelve times) until the sum of the squared residuals falls: the Newton direction is one of descent for it. Converged
where the full step is within 1e-10 of the values (as `_blockNewton!`); false where no shortened step lowers the
residuals, a Jacobian fails, or after 100 steps. The last evaluation is at the returned iterate.
"""
function _blockDamped!(s::BlockSolver, residual!::R, args::Tuple)::Bool where {R <: Function}
  local x::Vector{Float64} = s.x; local r::Vector{Float64} = s.r; local dx::Vector{Float64} = s.dx
  local x0::Vector{Float64} = s.xp
  all(isfinite, x) || return false
  residual!(r, x, args...)
  s.residuals += 1
  for _ in 1:100
    all(isfinite, r) || return false
    _blockJacobian!(s, residual!, args) || return false
    _blockStep!(s)
    all(isfinite, dx) || return false
    local step::Float64 = _relativeStep(x, dx, s.nominal)
    if step <= 1.0
      x .-= dx
      residual!(r, x, args...)
      s.residuals += 1
      return all(isfinite, r)
    end
    local before::Float64 = sum(abs2, r)
    local scale::Float64 = 1.0
    local lower::Bool = false
    x0 .= x
    for _ in 1:13
      x .= x0 .- scale .* dx
      _trialResiduals!(s, residual!, args)
      if all(isfinite, r) && sum(abs2, r) < (1.0 - 1.0e-4 * scale) * before
        lower = true
        break
      end
      scale /= 2.0
    end
    lower || return false
  end
  return false
end

"""
    _trialResiduals!(s, residual!, args) -> Nothing

The residuals `s.r` at a shortened step's trial point `s.x` (`_blockDamped!`); NaN where the residuals throw there (a
domain error, a function's assert: `_RHS_STEP_ERRORS`), a trial that does not lower them, the step halved again.
Thrown on, it ended the attempt at the full step: MSL HeatExchangerSimulation (20 cells per pipe), the start's loop,
IF97's `T < 273.15 K` at 139 K, the array model did not start.
"""
function _trialResiduals!(s::BlockSolver, residual!::R, args::Tuple)::Nothing where {R <: Function}
  s.residuals += 1
  try
    residual!(s.r, s.x, args...)
  catch err
    err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    _OMBACKEND.CodeGeneration.LAST_RHS_ERROR[] = err
    fill!(s.r, NaN)
  end
  return nothing
end

"The Newton step `s.dx` for the residuals `s.r` with the kept factorization (the least-norm one with a pseudo-inverse)."
function _blockStep!(s::BlockSolver)::Nothing
  if s.rankDeficient
    _LINALG.mul!(s.dx, s.factors, s.r)
  elseif s.dense
    s.dx .= s.r
    _LINALG.LAPACK.getrs!('N', s.factors, s.pivots, s.dx)
  else
    _LINALG.ldiv!(s.dx, s.F::_UMFPACK_LU, s.r)
  end
  return nothing
end

"""
    _differenceStep(x, differences, nominal) -> Float64

The step of a forward difference in an unknown of value `x`: `:standard` sqrt(eps) of its size, at least its nominal
value `nominal` (1 without the attribute); `:coarse` its size, at least `nominal`; `:fine` sqrt(eps) of its own size
(of `nominal` at zero), for an unknown far below 1 whose standard step crosses a kink of the residuals (MSL
DifferentialAmplifier: a current of 1.6 mA reaches its op-amp's limiter with a gain of 1e9, the standard step of
1.5e-8 A moves its input by 15 V, beyond the 9.7 V to the supply).
"""
function _differenceStep(x::Float64, differences::Symbol, nominal::Float64)::Float64
  differences === :fine && return sqrt(eps(Float64)) * (iszero(x) ? nominal : abs(x))
  return (differences === :coarse ? 1.0 : sqrt(eps(Float64))) * max(nominal, abs(x))
end

"""
    _blockJacobian!(s, residual!, args; differences) -> Bool

The block's Jacobian at `s.x` (residuals `s.r` there) by forward differences (steps `_differenceStep`), one evaluation
per color, factored
(dense in place; sparse with the kept factorization's symbolic analysis); false for one not finite or a singular
sparse one (no factorization kept: the next solve starts with a Jacobian). A singular dense one gives its
pseudo-inverse for least-norm steps (`rankDeficient`; singular values below `RANK_TOLERANCE` of the largest count as
zero, the forward differences' accuracy), not kept either: products of unknowns that start at zero have no
derivative there (MSL QuasiStatic SinglePhase Rectifier's power balance `v * conj(i)`: two zero rows at the start
values, the loop never solved and its 83 variables NaN through a run that ended in Success), and the least-norm step
of the other rows leaves that point.
"""
function _blockJacobian!(s::BlockSolver, residual!::R, args::Tuple;
                         differences::Symbol = :standard)::Bool where {R <: Function}
  local x::Vector{Float64} = s.x; local xp::Vector{Float64} = s.xp; local h::Vector{Float64} = s.h
  local J::_SPARSE.SparseMatrixCSC{Float64, Int} = s.J
  for cols in s.groups
    xp .= x
    for j in cols
      h[j] = _differenceStep(x[j], differences, s.nominal[j])
      xp[j] += h[j]
    end
    residual!(s.rp, xp, args...)
    s.residuals += 1
    for j in cols, k in _SPARSE.nzrange(J, j)
      J.nzval[k] = (s.rp[J.rowval[k]] - s.r[J.rowval[k]]) / h[j]
    end
  end
  s.jacobians += 1
  s.factored = false
  s.rankDeficient = false
  _holdDiscretes!(s, args[4])
  all(isfinite, J.nzval) || return false
  if s.dense
    fill!(s.factors, 0.0)
    for j in 1:size(J, 2), k in _SPARSE.nzrange(J, j)
      s.factors[J.rowval[k], j] = J.nzval[k]
    end
    s.factored = _LINALG.LAPACK.getrf!(s.factors, s.pivots; check = false)[3] == 0
    if !s.factored
      s.factors .= _LINALG.pinv(Matrix(J); rtol = RANK_TOLERANCE)
      s.rankDeficient = true
      return true
    end
  else
    local F::_UMFPACK_LU = s.F === nothing ? _LINALG.lu(J; check = false) : _LINALG.lu!(s.F::_UMFPACK_LU, J; check = false)
    s.factored = _LINALG.issuccess(F)
    s.F = s.factored ? F : nothing
  end
  return s.factored
end
