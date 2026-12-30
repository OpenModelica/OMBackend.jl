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

#= The initialization of the array models (ArrayPreserveDE): one method for every model, over its parameters `p` and the
   model's code they hold (`p.code`, ArrayModelCode): the initial system's solve, its redundant equations, the lifted
   clusters' passes, homotopy(). Generated into each model's module before, and compiled again with each
   (PID_Controller: 0.2 s of its first simulate). =#

"The loops' unknowns of the initial solve (`initLoopPlaces`): their guesses."
function loopGuesses(p::ArrayModelParameters)::Vector{Float64}
  return Float64[f > 0 ? p.loops[f][j, m] : p.blocks[-f].y[j] for (f::Int, j::Int, m::Int) in p.code.initLoopPlaces]
end

"The loops' guesses set to `x` (in the order of `initLoopPlaces`)."
function loopGuesses!(p::ArrayModelParameters, x::AbstractVector)::ArrayModelParameters
  for (k::Int, (f::Int, j::Int, m::Int)) in enumerate(p.code.initLoopPlaces)
    f > 0 ? (p.loops[f][j, m] = x[k]) : (p.blocks[-f].y[j] = x[k])
  end
  return p
end

"""
    SolveGuesses(p)

What an initial solve starts from besides the states, and leaves moved where it fails: the parameters with fixed = false it
determines, the loop families' and the large blocks' guesses, and whether each block was solved (`_restoreGuesses!`).
"""
struct SolveGuesses
  parameters::Vector{Float64}
  loops::Vector{Matrix{Float64}}
  blocks::Vector{Vector{Float64}}
  solved::Vector{Bool}
end

SolveGuesses(p::ArrayModelParameters)::SolveGuesses =
  SolveGuesses(p.values[p.code.initParams], map(copy, p.loops), Vector{Float64}[copy(b.y) for b in p.blocks],
               Bool[b.solved for b in p.blocks])

"The guesses of `p` as they were at `g`; the blocks' kept factorizations, of another point, not used."
function _restoreGuesses!(p::ArrayModelParameters, g::SolveGuesses)::Nothing
  p.values[p.code.initParams] .= g.parameters
  for (G::Matrix{Float64}, before::Matrix{Float64}) in zip(p.loops, g.loops)
    copyto!(G, before)
  end
  for (k::Int, b) in enumerate(p.blocks)
    copyto!(b.y, g.blocks[k])
    b.solved = g.solved[k]
    b.factored = false
  end
  return nothing
end

"""
    initialize(u0, p, t, guesses = loopGuesses(p)) -> Vector

The initial state: the free states (and fixed = false parameters, into p.values) the initial equations determine,
solved for them with the unknowns of the loops the initial equations reach (`InitialSystem`, from `guesses`; the loops'
residuals rows of the solve), as OpenModelica's initial system; the loops solved again in the equations at the solution,
from it. MLS 8.6, as the MTK path: the relations at the guess, a solve with them, then at the solution again, until they
settle (a branch the solved state selects); relations that cycle change one at a time (`_oneRelationAtATime!`), and keep
the first solution where that finds no consistent branch. The
solve sorted into blocks as OpenModelica's initial system (arrayInitialBlocks.jl), each solved scaled in a trust region;
Newton where that fails, then a steady-state start as the end of a transient (`pseudoTransientSolve`). No solution: refused as the MTK path refuses it (OpenModelica fails there too).
"""
function initialize(u0::AbstractVector, p::ArrayModelParameters, t::Real,
                    guesses::Vector{Float64} = loopGuesses(p))::AbstractVector
  local c::ArrayModelCode = p.code
  local nS::Int = length(c.initUnknowns)
  local nR::Int = nS + length(c.initParams)
  local nAlg::Int = length(p.abuf)
  local u::AbstractVector = copy(u0)
  local du::AbstractVector = similar(u); local a::AbstractVector = similar(u, nAlg)
  local setUnknowns!::Function = function (uu::AbstractVector, z::AbstractVector)
    uu[c.initUnknowns] .= view(z, 1:nS)
    p.values[c.initParams] .= view(z, (nS + 1):nR)
    loopGuesses!(p, view(z, (nR + 1):length(z)))
    return uu
  end
  #= the state derivatives at the last evaluation (`_steadyRows`) =#
  local derivatives::Base.RefValue{Union{Nothing, AbstractVector}} = Base.RefValue{Union{Nothing, AbstractVector}}(nothing)
  #= the initial equations' instances and the loops' residuals; the relations keep their values during a solve =#
  local uz::Vector{Float64} = Vector{Float64}(undef, length(u0))
  local duz::Vector{Float64} = similar(uz); local az::Vector{Float64} = similar(uz, nAlg)
  local everyResidual::Function = function (res::AbstractVector, z::AbstractVector)
    uz .= u0
    setUnknowns!(uz, z)
    p.pass.x .= view(z, (nR + 1):length(z))
    p.pass.on = true
    try
      c.equations!(duz, az, uz, p, t, NO_CROSSINGS, false)
    finally
      p.pass.on = false
    end
    c.initialResiduals!(view(res, 1:c.nInit), duz, az, uz, p, t)
    view(res, (c.nInit + 1):length(res)) .= p.pass.r
    derivatives[] = duz
    return nothing
  end
  #= the relations and their crossing functions at `w` itself, the loops' unknowns among it: not at the loops' own solutions =#
  local relationsAt!::Function = function (w::Vector{Float64}, out::CrossingOut, mode::Bool)
    p.pass.x .= view(w, (nR + 1):length(w))
    p.pass.on = true
    try
      c.equations!(du, a, setUnknowns!(u, w), p, t, out, mode)
    finally
      p.pass.on = false
    end
    return nothing
  end
  #= those of the square system: without the redundant ones =#
  local every::Vector{Float64} =
    Vector{Float64}(undef, isempty(c.initRedundant) ? 0 : nR + length(guesses) + length(c.initRedundant))
  local residual::Function = function (res::AbstractVector, z::AbstractVector, _)
    isempty(c.initRedundant) && return everyResidual(res, z)
    everyResidual(every, z)
    view(res, 1:nR) .= view(every, c.initRows)
    view(res, (nR + 1):length(res)) .= view(every, (c.nInit + 1):length(every))
    return nothing
  end
  local z::Vector{Float64} = vcat(u0[c.initUnknowns], p.values[c.initParams], guesses)
  local scale::Vector{Float64} = map(x::Float64 -> x == 0 ? 1.0 : abs(x), z)
  local whole::Function = (res::AbstractVector, w::AbstractVector) -> residual(res, w, nothing)
  local first::Union{Nothing, Vector{Float64}} = nothing
  #= the relations and event functions' values `first` was solved with =#
  local firstWith::Tuple{Vector{Bool}, Vector{Float64}} = (Bool[], Float64[])
  local seen::Vector{Tuple{Vector{Bool}, Vector{Float64}}} = Tuple{Vector{Bool}, Vector{Float64}}[]
  local steps::Int = p.homotopy[1] < 1 ? CONTINUATION_SOLVE_STEPS : INITIAL_SOLVE_STEPS
  for _ in 1:20
    c.equations!(du, a, setUnknowns!(u, z), p, t, NO_CROSSINGS, true)
    local rel0::Vector{Bool} = copy(p.rel); local e0::Vector{Float64} = copy(p.evv)
    if (rel0, e0) in seen
      #= a step of homotopy()'s continuation: its first solution =#
      local (consistent::Bool, zOne::Vector{Float64}) = p.homotopy[1] < 1 ? (false, first) :
        _consistentRelations!(p, first, firstWith, (w::Vector{Float64}) -> sortedInitialSolve(whole, w, scale, c.initReads, steps),
                              relationsAt!)
      if consistent && !isempty(c.initRedundant)
        c.equations!(du, a, setUnknowns!(u, zOne), p, t, NO_CROSSINGS, true)
        local rowsOne::Vector{Float64} = zeros(c.nInit)
        c.initialResiduals!(rowsOne, du, a, u, p, t)
        consistent = _redundantHold(rowsOne, c, du, u)
      end
      consistent || (p.rel .= rel0; p.evv .= e0)
      c.equations!(du, a, setUnknowns!(u, consistent ? zOne : first), p, t, NO_CROSSINGS, true)
      return u
    end
    push!(seen, (rel0, e0))
    local (ok::Bool, zs::Vector{Float64}, _) = sortedInitialSolve(whole, z, scale, c.initReads, steps)
    local from::Vector{Float64} = z
    if ok
      z = zs
    else
      local sol = newtonInitialSolve(residual, z)
      if DiffEqBase.SciMLBase.successful_retcode(sol)
        z = copy(sol.u)
      else
        #= a steady state no solve finds from the start values (not in homotopy()'s continuation, whose steps are given
           up instead) =#
        local steady::Vector{SteadyRow} = p.homotopy[1] < 1 ? SteadyRow[] :
          _steadyRows(whole, derivatives, z, scale, c.initUnknowns, nR)
        local (arrived::Bool, end_::Vector{Float64}) = pseudoTransientSolve(whole, z, scale, c.initReads, steady)
        arrived || _OMBACKEND.unsupported("fixed start values or initial equations that the initialization cannot hold",
                                          string("the initial system (", sol.retcode, ")"))
        z = end_
      end
    end
    first === nothing && ((first, firstWith) = (copy(z), (rel0, e0)))
    c.equations!(du, a, setUnknowns!(u, z), p, t, NO_CROSSINGS, true)
    (p.rel == rel0 && p.evv == e0) || continue
    #= the redundant equations at the settled relations, and at the end of homotopy()'s continuation =#
    (isempty(c.initRedundant) || p.homotopy[1] < 1) && return u
    local rows::Vector{Float64} = zeros(c.nInit)
    c.initialResiduals!(rows, du, a, u, p, t)
    _redundantHold(rows, c, du, u) && return u
    #= the square system's rows are chosen by what they read; where a redundant equation does not hold at its solution, all
       the equations: with the currents of MSL ThreePhaseTransformerWithRectifier 0, the fixed field strengths of its three
       cores are one condition, and their flux densities' equations were left out =#
    local (held::Bool, zAll::Vector{Float64}) =
      leastNormNewton(everyResidual, from, scale, nothing, length(z) + length(c.initRedundant))
    #= none: the first solution, which `checkRedundantInitial` refuses =#
    c.equations!(du, a, setUnknowns!(u, held ? zAll : z), p, t, NO_CROSSINGS, true)
    (!held || (p.rel == rel0 && p.evv == e0)) && return u
    z = zAll
    (first, firstWith) = (copy(z), (rel0, e0))
  end
  c.equations!(du, a, setUnknowns!(u, first), p, t, NO_CROSSINGS, true)
  return u
end

"The most solves of one `_oneRelationAtATime!`."
const RELATION_PIVOTS = 100

"""
    _consistentRelations!(p, first, with, solve, relations!) -> (consistent, z)

A consistent branch of the initial system from its solution `first` of the relations and event functions' values `with`,
where all relations taken at each solution cycle: one at a time (`_oneRelationAtATime!`), the relations of branches not
taken false, then true. `false`: none found, or a trial point outside a function's domain (`_RHS_STEP_ERRORS`); the
guesses in `p` are then as before.
"""
function _consistentRelations!(p::ArrayModelParameters, first::Vector{Float64}, with::Tuple{Vector{Bool}, Vector{Float64}},
                               @nospecialize(solve::Function), @nospecialize(relations!::Function))::Tuple{Bool, Vector{Float64}}
  local guesses::SolveGuesses = SolveGuesses(p)
  for unread::Bool in (false, true)
    p.rel .= with[1]
    p.evv .= with[2]
    try
      local (consistent::Bool, z::Vector{Float64}) = _oneRelationAtATime!(p, first, unread, solve, relations!)
      consistent && return (true, z)
    catch err
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
    end
    _restoreGuesses!(p, guesses)
  end
  return (false, first)
end

"""
    _oneRelationAtATime!(p, z, unread, solve, relations!) -> (consistent, z)

From the solution `z` of the relations in `p`, the first relation that does not hold at it changed before the next solve
(`solve(z)`), until all hold. That is Murty's least-index pivoting, which ends at the consistent branch of ideal switches
with resistances (a P-matrix), where changing all of them at once can cycle: the diodes of PowerSystems' three-phase
rectifier in its steady state. `relations!(z, out, mode)`: the equations at `z`, the crossing functions into `out`, with
`mode` the relations into `p`.

Relations with the same crossing function that do not hold change together: one condition, stated once for the voltage and
once for the current of a diode. A relation in a branch not taken is `unread`: with the value it had last, a diode goes
from one end of its characteristic to the other, past the piece between them, which is the one with `false` for
`if s > V ... elseif s < -V ... else` and with `true` for `if s > V ... elseif s >= -V ... else`. Event functions' values
are taken all at once. `false`: no consistent branch in `RELATION_PIVOTS` solves, relations solved with before (one at
equality, on either side of it by the round-off of the solves: OpenIPSL's GGOV1), or no solution found for a branch.
"""
function _oneRelationAtATime!(p::ArrayModelParameters, z::Vector{Float64}, unread::Bool, @nospecialize(solve::Function),
                              @nospecialize(relations!::Function))::Tuple{Bool, Vector{Float64}}
  local n::Int = length(p.rel)
  local isRelation::BitVector = p.code.relationSlot
  local (held::Vector{Bool}, values::Vector{Float64}) = (copy(p.rel), copy(p.evv))
  local crossing::Vector{Float64} = zeros(n)
  #= the relations the equations have evaluated: the others are the when-equations' =#
  local reached::Vector{Bool} = fill(false, n)
  local solved::Vector{Tuple{Vector{Bool}, Vector{Float64}}} = Tuple{Vector{Bool}, Vector{Float64}}[]
  for _ in 1:RELATION_PIVOTS
    relations!(z, CrossingOut(fill!(crossing, NaN)), false)
    for i::Int in 1:n
      isRelation[i] || continue
      reached[i] |= !isnan(crossing[i])
      reached[i] && isnan(crossing[i]) && (held[i] = p.rel[i] = unread)
    end
    relations!(z, NO_CROSSINGS, true)
    local fails::Vector{Bool} = Bool[isRelation[i] && (held[i] ? crossing[i] > 0 : crossing[i] < 0) for i in 1:n]
    local k::Union{Nothing, Int} = findfirst(fails)
    if k === nothing
      p.rel == held && p.evv == values && return (true, z)
      #= an event function's value, or a relation at equality =#
      copyto!(held, p.rel)
    else
      for i::Int in k:n
        fails[i] && abs(crossing[i]) == abs(crossing[k]) && (held[i] = !held[i])
      end
    end
    copyto!(values, p.evv)
    (held, values) in solved && return (false, z)
    push!(solved, (copy(held), copy(values)))
    p.rel .= held
    local (ok::Bool, next::Vector{Float64}, _) = solve(z)
    ok || return (false, z)
    z = next
  end
  return (false, z)
end

"""
    _steadyRows(residual!, derivatives, z, scale, unknowns, nRows) -> Vector{SteadyRow}

The rows `der(x) = 0` of a steady-state start among the first `nRows` of the initial system `residual!`, by their values
at two generic points near `z`: a row that is, to the bit, the derivative of a state among the `unknowns` (`derivatives`:
the state derivatives at `residual!`'s last evaluation) at both, each state for one row at most. Which of two states with
the same derivative a row is taken for changes the steps of `pseudoTransientSolve`, not what it solves in the end; one
state for several rows left the others no derivative (a network of pipes, volumes of one mass balance each: 21 rows for
10 states, no step solved).
"""
function _steadyRows(@nospecialize(residual!::Function), derivatives::Base.RefValue{Union{Nothing, AbstractVector}},
                     z::Vector{Float64}, scale::Vector{Float64}, unknowns::Vector{Int}, nRows::Int)::Vector{SteadyRow}
  local rows::Vector{SteadyRow} = SteadyRow[]
  isempty(unknowns) && return rows
  local residuals::Matrix{Float64} = Matrix{Float64}(undef, nRows, 2)
  local slopes::Matrix{Float64} = Matrix{Float64}(undef, length(unknowns), 2)
  local at::Vector{Float64} = similar(z)
  local r::Vector{Float64} = similar(z)
  local points::Int = 0
  for phase::Int in 0:1
    for k::Int in eachindex(z)
      at[k] = z[k] + 1.0e-3 * scale[k] * (1.1 + sin(k + phase * k^2))
    end
    try
      residual!(r, at)
    catch err
      err isa _OMBACKEND.CodeGeneration._RHS_STEP_ERRORS || rethrow()
      break
    end
    points += 1
    copyto!(view(residuals, :, points), view(r, 1:nRows))
    copyto!(view(slopes, :, points), view(derivatives[], unknowns))
  end
  points == 0 && return rows
  local free::BitVector = trues(length(unknowns))
  sizehint!(rows, min(nRows, length(unknowns)))
  for i::Int in 1:nRows
    residuals[i, 1] == 0 && continue
    local k::Int = _sameSize(residuals, i, slopes, free, points)
    k == 0 && continue
    free[k] = false
    push!(rows, SteadyRow(i, k, sign(residuals[i, 1] * slopes[k, 1])))
  end
  return rows
end

"The first `free` row of `slopes` that is row `i` of `residuals` but for the sign at each of the `points`; 0 for none."
function _sameSize(residuals::Matrix{Float64}, i::Int, slopes::Matrix{Float64}, free::BitVector, points::Int)::Int
  for c::Int in axes(slopes, 1)
    free[c] || continue
    local same::Bool = true
    for p::Int in 1:points
      same &= abs(slopes[c, p]) == abs(residuals[i, p])
    end
    same && return c
  end
  return 0
end

"The largest residual of a redundant initial equation that holds."
const REDUNDANT_RESIDUAL = 1.0e-6

"The size of a state's derivative, of the state's, a second, that is steady (`_redundantHolds`)."
const STEADY_RATE = 1.0e-8

"""
Whether a redundant initial equation of residual `r` holds at the state `u` of derivatives `du`: within `REDUNDANT_RESIDUAL`,
or where it is `der(x) = 0` (`steady`) within `STEADY_RATE` of the state's size: a pressure of 2e5 Pa that changes by 3e-5 Pa/s,
the round-off of the flows into its volume, is steady.
"""
function _redundantHolds(r::Float64, steady::Bool, du::AbstractVector, u::AbstractVector)::Bool
  abs(r) <= REDUNDANT_RESIDUAL && return true
  steady || return false
  for k::Int in eachindex(du, u)
    abs(du[k]) == abs(r) && abs(r) <= STEADY_RATE * abs(u[k]) && return true
  end
  return false
end

"Whether every redundant initial equation of `c` holds (`_redundantHolds`), `rows` the initial equations' residuals."
function _redundantHold(rows::Vector{Float64}, c::ArrayModelCode, du::AbstractVector, u::AbstractVector)::Bool
  for (k::Int, r::Int) in enumerate(c.initRedundant)
    _redundantHolds(rows[r], c.initRedundantSteady[k], du, u) || return false
  end
  return true
end

"""
    checkRedundantInitial(u, p, t)

The initial equations beyond the free states (`initRedundant`) at the initial state: each satisfied by what the others
gave, as OpenModelica keeps a model whose redundant initial equations are consistent; an error for one that is not.
"""
function checkRedundantInitial(u::AbstractVector, p::ArrayModelParameters, t::Real)::Nothing
  local c::ArrayModelCode = p.code
  local du::AbstractVector = similar(u); local a::AbstractVector = similar(u, length(p.abuf))
  c.equations!(du, a, u, p, t, NO_CROSSINGS, false)
  local res::Vector{Float64} = zeros(c.nInit)
  c.initialResiduals!(res, du, a, u, p, t)
  for (k::Int, r::Int) in enumerate(c.initRedundant)
    _redundantHolds(res[r], c.initRedundantSteady[k], du, u) ||
      _OMBACKEND.unsupported("fixed start values or initial equations that the initialization cannot hold",
                             string("the initialization is over-determined: ", c.initRedundantTexts[k],
                                    " (residual ", res[r], ")"))
  end
  return nothing
end

"""
    initialClusters!(uStart, u, p, t, preStart, used, guessStart) -> Vector

The start's mixed system (MLS 8.6: pre() the start values), as OpenModelica and the MTK path
(`_settleInitialDiscretes!`): the initial system was solved with the lifted clusters' variables (`clusterPre`) at
`used` (their start values); their initial arms (`initialAlgorithms!`) gave their values at that solution. Where those
differ, the initial system again from the start values `uStart` with them, pre() of them the start values `preStart`,
until they stay (a cycle or 10 passes: the last solution stands, the start's event iteration settles them). MSL
RobotR3's bearing friction: solved unlocked (`a = sa + tau0_max`), the steady start held the motor at the friction's
limit (La.i = -0.43, omc 0); locked, sa keeps its start in the initial system (`InitialSystem`).
"""
function initialClusters!(uStart::AbstractVector, u::AbstractVector, p::ArrayModelParameters, t::Real,
                          preStart::Vector{Float64}, used::Vector{Float64}, guessStart::Vector{Float64})::AbstractVector
  local c::ArrayModelCode = p.code
  length(c.initRows) > 0 || return u
  local seen::Vector{Vector{Float64}} = Vector{Float64}[used]
  for _ in 1:10
    local now::Vector{Float64} = p.d[c.clusterPre]
    now in seen && return u
    push!(seen, now)
    p.dpre[c.clusterPre] .= preStart
    u = initialize(copy(uStart), p, t, copy(guessStart))
    isempty(c.initRedundant) || checkRedundantInitial(u, p, t)
    c.initialAlgorithms!(u, p, t)
  end
  return u
end

"""
    homotopyStart!(u0, p, t) -> Vector

homotopy() (MLS 3.7.4.4), as OpenModelica's default and the scalarized route (`_homotopyContinuation`): the start
solved at λ = 0 (the simplified expressions), then from each solution at λ = 1/3 and 2/3, the relations and the loops'
guesses at each step's solution; the initialization at λ = 1 follows from the last. MSL's IdealizedOpAmpLimited
(SignalGenerator): from the start values the limiter's loop went to the unstable linear solution, all values 0
(OpenModelica: saturated). A step that fails: the initialization from the start values.
"""
function homotopyStart!(u0::AbstractVector, p::ArrayModelParameters, t::Real)::AbstractVector
  local u::AbstractVector = copy(u0)
  local before::Tuple{Vector{Float64}, Vector{Float64}, Vector{Bool}, Vector{Float64}} = _discreteState(p)
  local wcond::Vector{Bool} = copy(p.wcond)
  local guesses::SolveGuesses = SolveGuesses(p)
  try
    for λ::Float64 in (0.0, 1 / 3, 2 / 3)
      p.homotopy[1] = λ
      length(p.code.initRows) > 0 && (u = initialize(u, p, t))
      startSolution!(u, p, t, false)
    end
  catch e
    _OMBACKEND._fallback(e, :arrayHomotopyContinuation, impact = :result)
    u = copy(u0)
    p.d .= before[1]; p.dpre .= before[2]; p.rel .= before[3]; p.evv .= before[4]
    p.wcond .= wcond
    _restoreGuesses!(p, guesses)
  finally
    p.homotopy[1] = 1.0
  end
  return u
end



"""
    _enterMode!(u0, p, starts) -> Nothing

The start of a mode entered at a structural change (`simulateModes`), in the place of its initialization: the states
and discrete variables named in `starts` (the values at the change, by the mode's names) take them, the states' pre()
and reinit buffers and the discrete variables' pre() with them; the others keep their start values. The run starts
after the change's event (`ArrayRuntimeState.entered`).
"""
function _enterMode!(u0::AbstractVector{Float64}, p::ArrayModelParameters, starts::AbstractDict{String, Float64})::Nothing
  local stateIndex::Dict{String, Int} = p.model.STATE_INDEX
  local discreteIndex::Dict{String, Int} = p.model.DISCRETE_INDEX
  for (name::String, value::Float64) in starts
    local i::Int = get(stateIndex, name, 0)
    if i > 0
      u0[i] = value
      continue
    end
    local k::Int = get(discreteIndex, name, 0)
    k > 0 && (p.d[k] = value; p.dpre[k] = value)
  end
  p.upre .= u0; p.ureinit .= u0
  p.state.entered = true
  return nothing
end
