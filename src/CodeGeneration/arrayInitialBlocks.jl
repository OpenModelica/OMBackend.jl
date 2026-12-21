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
    scaledTrustRegionSolve(residual!, z0, scale, steps = INITIAL_SOLVE_STEPS) -> (ok, z, retcode)

The solution of `residual!(res, z) = 0` from `z0`, as OpenModelica scales its nonlinear systems: each unknown by
`scale` (its start's magnitude, 1 for a zero start), so the finite differences step relative to it (MSL
LightningImpulse: T10 ~ 4e-7 and tau ~ 1e-5 beside eta ~ 1), each residual by its largest Jacobian entry at the guess;
solved in a trust region of at most `steps` steps (OpenModelica's hybrid dogleg): undamped Newton ran to LightningImpulse's degenerate root
(tau1 = tau2, eta = 0).

`z0` itself where its residual is zero: the system is solved under any scaling, no unknown moved (SystemDynamics
World2: `y = y_start` blocks, a step past a state's start put a table's input at 1 + 1e-7, outside its [0, 1], and its
assert stopped the initialization). Not a residual within the tolerance unscaled: a row of small Jacobian entries is
not solved there (MSL SMEE_LoadDump: its relations at the start then did not settle).
"""
function scaledTrustRegionSolve(@nospecialize(residual!::Function), z0::Vector{Float64},
                                scale::Vector{Float64}, steps::Int = INITIAL_SOLVE_STEPS)::Tuple{Bool, Vector{Float64}, Any}
  local r0::Vector{Float64} = similar(z0)
  local rp::Vector{Float64} = similar(z0)
  local rows::Vector{Float64} = zeros(length(z0))
  residual!(r0, z0)
  all(iszero, r0) && return (true, copy(z0), NonlinearSolve.SciMLBase.ReturnCode.Success)
  for k::Int in eachindex(z0)
    local zp::Vector{Float64} = copy(z0)
    local h::Float64 = 1.0e-7 * max(abs(z0[k]) / scale[k], 1.0)
    zp[k] += h * scale[k]
    residual!(rp, zp)
    rows .= max.(rows, abs.(rp .- r0) ./ h)
  end
  rows .= map(r -> (r > 0 && isfinite(r)) ? 1 / r : 1.0, rows)
  local prob = NonlinearSolve.NonlinearProblem(NonlinearSolve.NonlinearFunction{true}(_ScaledResidual(residual!, scale, rows)),
                                               z0 ./ scale)
  local sol = NonlinearSolve.solve(prob, NonlinearSolve.TrustRegion(autodiff = ADTypes.AutoFiniteDiff());
                                   abstol = INITIAL_SOLVE_ABSTOL, reltol = 1e-10, maxiters = steps)
  NonlinearSolve.SciMLBase.successful_retcode(sol) && return (true, sol.u .* scale, sol.retcode)
  #= a start gives no magnitude where it is 0: the scales again from a Newton step, the solve once more =#
  local stepped::Vector{Float64} = _stepScale(residual!, z0, r0, scale)
  stepped == scale && return (false, sol.u .* scale, sol.retcode)
  return scaledTrustRegionSolve(residual!, z0, stepped, steps)
end

"""
    _stepScale(residual!, z0, r0, scale) -> scale

The scales of `scaledTrustRegionSolve`'s unknowns raised to the size of a Newton step from `z0` (`r0` its residual),
for a solve that failed with them. A zero start has scale 1, and the finite differences step about 1e-8 from it: below
the rounding of a residual far from 0 (ScalableTestSuite BreakerNetwork: `Imax[1] = 1e9`, `Imax` free and starting at
0; a step of 1.5e-8 leaves `Imax[1] - 1e9` unchanged, the Jacobian 0, the solve stalled). The step's differences here
are relative to the residual's size too, so they are above its rounding. `scale` itself where the step has no
solution (a singular Jacobian, a value that is not finite, a trial point that throws).
"""
function _stepScale(@nospecialize(residual!::Function), z0::Vector{Float64}, r0::Vector{Float64},
                    scale::Vector{Float64})::Vector{Float64}
  local n::Int = length(z0)
  local largest::Float64 = maximum(abs, r0)
  isfinite(largest) || return scale
  local J::Matrix{Float64} = zeros(n, n)
  local rp::Vector{Float64} = similar(z0)
  for k::Int in 1:n
    local zp::Vector{Float64} = copy(z0)
    local h::Float64 = 1.0e-7 * max(abs(z0[k]), scale[k], largest)
    zp[k] += h
    try
      residual!(rp, zp)
    catch err
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      return scale
    end
    J[:, k] .= (rp .- r0) ./ h
  end
  all(isfinite, J) || return scale
  local f = _LINALG.lu(J; check = false)
  _LINALG.issuccess(f) || return scale
  local step::Vector{Float64} = f \ r0
  all(isfinite, step) || return scale
  return max.(scale, abs.(step))
end

"The absolute tolerance of `scaledTrustRegionSolve`'s scaled residual."
const INITIAL_SOLVE_ABSTOL = 1e-10

"The most steps of one initial solve (`scaledTrustRegionSolve`)."
const INITIAL_SOLVE_STEPS = 1000

"""
The most steps of one initial solve in the continuation of homotopy() (`homotopyStart!`, λ < 1). A step of the
continuation that has no solution is given up and the initialization starts from the start values, so a solve that does
not converge costs its time only: MSL BranchingDynamicPipes (194 unknowns, λ = 0) took 1000 steps twice, 29 s of the
translate's 37 and again of the simulation. The solves that converge there take 16 steps at most (MSL 4.1.0, 11 models).
"""
const CONTINUATION_SOLVE_STEPS = 100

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
    sortedInitialSolve(residual!, z0, scale, reads, steps = INITIAL_SOLVE_STEPS) -> (ok, z, retcode)

The initial system `residual!(res, z) = 0` solved in its blocks (`initialBlocks`; `reads`: each row's unknowns from the
structure, `nothing`: from finite differences), each by `scaledTrustRegionSolve` with the unknowns of the blocks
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
      _solveLevel!(z, residual!, scale, blocks[level], steps) || (solved = false; break)
    end
    solved && return (true, z, NonlinearSolve.SciMLBase.ReturnCode.Success)
  end
  return scaledTrustRegionSolve(residual!, z0, scale, steps)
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
    _solveLevel!(z, residual!, scale, blocks, steps) -> ok

The blocks of one level (`_blockLevels`) solved, `z` holding the unknowns of the lower levels and taking each block's
solution; `false` where a block has none. One block alone (`_solveBlock!`); more in lockstep, `LOCKSTEP_BLOCKS` at a
time (`_solveLockstep!`).
"""
function _solveLevel!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                      blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, steps::Int = INITIAL_SOLVE_STEPS)::Bool
  length(blocks) == 1 && return _solveBlock!(z, residual!, scale, blocks[1], steps)
  for part in Iterators.partition(eachindex(blocks), LOCKSTEP_BLOCKS)
    _solveLockstep!(z, residual!, scale, blocks[part], steps) || return false
  end
  return true
end

"The most blocks of a level `_solveLockstep!` solves together (a coroutine each)."
const LOCKSTEP_BLOCKS = 256

"""
    _solveBlock!(z, residual!, scale, (rows, cols), steps) -> ok

The block's unknowns `cols` solved from `z` (`scaledTrustRegionSolve`) for its residual rows `rows`, the other unknowns
as in `z`; into `z` where solved.
"""
function _solveBlock!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                      block::Tuple{Vector{Int}, Vector{Int}}, steps::Int = INITIAL_SOLVE_STEPS)::Bool
  local (rows::Vector{Int}, cols::Vector{Int}) = block
  local full::Vector{Float64} = similar(z)
  local blockResidual::Function = function (res, w)
    local zz::Vector{Float64} = copy(z)
    zz[cols] .= w
    residual!(full, zz)
    res .= view(full, rows)
    return nothing
  end
  local (ok::Bool, w::Vector{Float64}, _) = scaledTrustRegionSolve(blockResidual, z[cols], scale[cols], steps)
  ok && (z[cols] .= w)
  return ok
end

"""
    _solveLockstep!(z, residual!, scale, blocks, steps) -> ok

Blocks of one level solved together: each by `scaledTrustRegionSolve` as `_solveBlock!`, in a coroutine of its own
(a task switched to and from with `yieldto`), and each round of their residuals one evaluation of the system, with
every waiting block's trial unknowns in it (`_evaluateRound!`). A block's rows read none of the others' unknowns
(`_blockLevels`), so each sees the residuals it sees solved alone, and takes the same solution; the system is evaluated
once per round, not once per block and round. One block per level each evaluating the system made the initialization
quadratic in the blocks: ScalableTestSuite's CounterCurrentHeatExchangerEquations_N_1280, 3837 blocks of one state
each (`TW[i] = 300`), 11 evaluations of 24 us each per block, 1.06 s of the simulation's 1.2 s. `yieldto`, not the
scheduler: a switch through a `Channel` cost about 10 us, as much as the evaluations it saved.
"""
function _solveLockstep!(z::Vector{Float64}, @nospecialize(residual!::Function), scale::Vector{Float64},
                         blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}, steps::Int = INITIAL_SOLVE_STEPS)::Bool
  length(blocks) == 1 && return _solveBlock!(z, residual!, scale, blocks[1], steps)
  local m::Int = length(blocks)
  local zz::Vector{Float64} = copy(z)
  local values::Vector{Any} = Vector{Any}(undef, m)
  local solutions::Vector{Union{Nothing, Vector{Float64}}} = Union{Nothing, Vector{Float64}}[nothing for _ in 1:m]
  local errors::Vector{Any} = Any[nothing for _ in 1:m]
  local coordinator::Task = current_task()
  local tasks::Vector{Task} =
    Task[Task(() -> _lockstepBlock!(k, blocks[k], z, zz, scale, values, coordinator, solutions, errors, steps)) for k in 1:m]
  #= each block runs to its first evaluation (`:wait`) or to its end =#
  local waiting::Vector{Int} = Int[k for k in 1:m if yieldto(tasks[k]) === :wait]
  local full::Vector{Float64} = similar(z)
  while !isempty(waiting)
    _evaluateRound!(values, waiting, blocks, residual!, zz, z, full)
    waiting = Int[k for k in waiting if yieldto(tasks[k]) === :wait]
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
                         steps::Int)::Nothing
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
    local (ok::Bool, w::Vector{Float64}, _) = scaledTrustRegionSolve(blockResidual, z[cols], scale[cols], steps)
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
      values[k] = full[blocks[k][1]]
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
  for i::Int in 1:n
    _augment!(i, reads, colOfRow, rowOfCol, falses(n)) || return nothing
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
      for k::Int in 1:n
        local gp::Vector{Float64} = copy(g)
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
    local component::Vector{Int} = Int[]
    while true
      local w::Int = pop!(stack)
      onStack[w] = false
      push!(component, w)
      w == v && break
    end
    push!(components, sort!(component))
  end
  return nothing
end
