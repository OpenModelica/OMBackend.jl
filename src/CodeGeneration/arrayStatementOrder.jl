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

#= Author: John Tinnerholm

   The statements of a generated function of the array models (ArrayPreserveDE) in an order that puts statements of one
   shape next to each other, for `_rollRuns` to roll: a model's equations repeat by shape, but in an order of their
   dependencies, other shapes between them (MSL EngineV6's cylinders). A statement moves only past statements it does
   not depend on and that do not depend on it: what each reads and writes is known element by element
   (`_statementAccesses`), and a statement whose accesses are not known keeps its place among all others. =#

"The functions a statement may call and still be reordered (`_accesses!`): arithmetic and Base's math, no state written."
const _ORDER_FUNCTIONS = Set{Symbol}([:+, :-, :*, :/, :^, :\, :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh,
                                      :tanh, :exp, :log, :log10, :log2, :sqrt, :cbrt, :abs, :sign, :min, :max, :floor,
                                      :ceil, :round, :trunc, :div, :rem, :mod, :Float64, :Int, :Bool, :float, :ifelse,
                                      :(==), :!=, :<, :>, :<=, :>=, :!, :hypot])

"The most loop iterations `_accesses!` enumerates for one statement; more and the statement keeps its place."
const ORDER_ITERATIONS = 100_000

"""
What a statement reads and writes (`StateRead`, the buffers of `_bufferOf`), its loops enumerated. `iterations`
counts the loops' iterations walked (`ORDER_ITERATIONS`).
"""
mutable struct StatementAccess
  reads::Vector{StateRead}
  writes::Vector{StateRead}
  iterations::Int
end

"""
    _evalIndex(x, env) -> (known, value)

The integer value of the index code `x` with the loop counters and slots `env`: literals, symbols of `env`, `+`, `-`,
`*`, and an integer table at known subscripts (`[7255, 7261][_run + 1]`, `M[1, _c]`).
"""
function _evalIndex(@nospecialize(x::Any), env::Dict{Symbol, Int})::Tuple{Bool, Int}
  x isa Int && return (true, x)
  x isa Symbol && return haskey(env, x) ? (true, env[x]) : (false, 0)
  x isa Expr || return (false, 0)
  if x.head === :ref && x.args[1] isa Array{Int}
    return _tableElement(x.args[1], x, env)
  end
  _isIndexArithmetic(x) || return (false, 0)
  local op::Symbol = x.args[1]
  local n::Int = length(x.args) - 1
  local value::Int = op === :* ? 1 : 0
  for k::Int in 1:n
    local (ok::Bool, v::Int) = _evalIndex(x.args[k + 1], env)
    ok || return (false, 0)
    #= `a - b`: the first operand added, the second subtracted; `-a`: subtracted from 0 =#
    value = op === :* ? value * v : (op === :+ || (k == 1 && n > 1)) ? value + v : value - v
  end
  return op === :- && n > 2 ? (false, 0) : (true, value)
end

"""
The element of `table` at the subscripts of `x` (`table[i, j]`, `_evalIndex`): its linear index counted as they are
evaluated; not known for a subscript not known or outside the table.
"""
function _tableElement(table::Array{Int}, x::Expr, env::Dict{Symbol, Int})::Tuple{Bool, Int}
  local n::Int = length(x.args) - 1
  local at::Int = 1
  local stride::Int = 1
  for d::Int in 1:n
    local (ok::Bool, v::Int) = _evalIndex(x.args[d + 1], env)
    local extent::Int = n == 1 ? length(table) : size(table, d)
    (ok && 1 <= v <= extent) || return (false, 0)
    at += (v - 1) * stride
    stride *= extent
  end
  #= fewer subscripts than dimensions: only where the dimensions left out have one element =#
  return stride == length(table) ? (true, table[at]) : (false, 0)
end

"""
    _accessOf(x, env) -> (known, access)

The element the buffer reference `x` (`a[...]`, `p.d[...]`) names (`StateRead`) at the loop counters `env`;
not known for a buffer of no name (`_bufferOf`), several subscripts or a subscript not known (`_evalIndex`).
"""
function _accessOf(x::Expr, env::Dict{Symbol, Int})::Tuple{Bool, StateRead}
  local buffer::Symbol = _bufferOf(x.args[1])
  (buffer === :none || length(x.args) != 2) && return (false, (:all, 0))
  local (ok::Bool, at::Int) = _evalIndex(x.args[2], env)
  return (ok, (buffer, at))
end

"""
    _accesses!(acc, x, env, values) -> known

Adds what the code `x` reads and writes to `acc`, its `for` loops over known ranges enumerated with their counters in
`env`; `values`: the locals of a value (not an index). Known: arithmetic and `_ORDER_FUNCTIONS` of literals, `t`, the
parameter locals (`P_...`, views of `p.values`, never written here), tables, buffer elements at known subscripts, under
assignments to buffer elements (not `p.values`), `let` and `begin` blocks, `local`s, `if`, `&&`, `||`, `for` and a
loop's metadata (`:loopinfo`, no access).
"""
function _accesses!(acc::StatementAccess, @nospecialize(x::Any), env::Dict{Symbol, Int}, values::Set{Symbol})::Bool
  (x isa Number || x isa LineNumberNode || x isa String || x isa Array{Int}) && return true
  if x isa Symbol
    return x === :t || haskey(env, x) || x in values || startswith(String(x), "P_")
  end
  x isa Expr || return false
  local h::Symbol = x.head
  if h === :ref
    if x.args[1] isa Symbol && startswith(String(x.args[1]::Symbol), "P_") || x.args[1] isa Array{Int}
      return _allAccesses!(acc, env, values, @view x.args[2:end])
    end
    local (ok::Bool, at::StateRead) = _accessOf(x, env)
    ok || return false
    push!(acc.reads, at)
    return _allAccesses!(acc, env, values, @view x.args[2:end])
  elseif h === :(=)
    local lhs::Any = x.args[1]
    (lhs isa Expr && lhs.head === :ref) || return false
    local (known::Bool, written::StateRead) = _accessOf(lhs, env)
    (known && written[1] !== :pv) || return false
    _accesses!(acc, x.args[2], env, values) || return false
    _allAccesses!(acc, env, values, @view lhs.args[2:end]) || return false
    push!(acc.writes, written)
    return true
  elseif h === :call
    (x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS) || return false
    return _allAccesses!(acc, env, values, @view x.args[2:end])
  elseif h === :block || h === :if || h === :elseif || h === :&& || h === :||
    return _allAccesses!(acc, env, values, x.args)
  elseif h === :let
    (x.args[1] isa Expr && isempty((x.args[1]::Expr).args)) || return false
    return _accesses!(acc, x.args[2], copy(env), copy(values))
  elseif h === :local
    local def::Any = x.args[1]
    (def isa Expr && def.head === :(=) && def.args[1] isa Symbol) || return false
    local name::Symbol = def.args[1]
    local (isIndex::Bool, v::Int) = _evalIndex(def.args[2], env)
    if isIndex
      env[name] = v
      return true
    end
    _accesses!(acc, def.args[2], env, values) || return false
    push!(values, name)
    return true
  elseif h === :for
    local spec::Any = x.args[1]
    (spec isa Expr && spec.head === :(=) && spec.args[1] isa Symbol) || return false
    local range::Any = spec.args[2]
    (range isa Expr && range.head === :call && length(range.args) == 3 && range.args[1] === :(:)) || return false
    local (okLo::Bool, lo::Int) = _evalIndex(range.args[2], env)
    local (okHi::Bool, hi::Int) = _evalIndex(range.args[3], env)
    (okLo && okHi) || return false
    acc.iterations += max(0, hi - lo + 1)
    acc.iterations > ORDER_ITERATIONS && return false
    for k::Int in lo:hi
      local inner::Dict{Symbol, Int} = copy(env)
      inner[spec.args[1]::Symbol] = k
      _accesses!(acc, x.args[2], inner, copy(values)) || return false
    end
    return true
  elseif h === :loopinfo
    #= a loop's metadata (`_noUnroll`): no access =#
    return true
  end
  return false
end

"Whether `_accesses!` knows each of `xs`, adding their accesses to `acc`."
function _allAccesses!(acc::StatementAccess, env::Dict{Symbol, Int}, values::Set{Symbol}, xs::AbstractVector{Any})::Bool
  for x in xs
    _accesses!(acc, x, env, values) || return false
  end
  return true
end

"""
    _statementAccesses(x) -> Union{Nothing, StatementAccess}

What the statement `x` reads and writes (`_accesses!`); `nothing` where that is not known.
"""
function _statementAccesses(@nospecialize(x::Any))::Union{Nothing, StatementAccess}
  local acc::StatementAccess = StatementAccess(StateRead[], StateRead[], 0)
  _accesses!(acc, x, Dict{Symbol, Int}(), Set{Symbol}()) || return nothing
  return acc
end

"""
    _dependencies(stmts) -> predecessors

For each statement of `stmts`, the earlier statements it must stay after: the last writer of each element it reads
or writes and the readers of each element it writes since that element's last write; a statement whose accesses are
not known (`_statementAccesses`) after all earlier statements, and all later ones after it.
"""
function _dependencies(stmts::Vector{Any})::Vector{Vector{Int}}
  local preds::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in stmts]
  local lastWrite::Dict{StateRead, Int} = Dict{StateRead, Int}()
  local readers::Dict{StateRead, Vector{Int}} = Dict{StateRead, Vector{Int}}()
  local sinceBarrier::Vector{Int} = Int[]
  local barrier::Int = 0
  for k::Int in eachindex(stmts)
    local acc::Union{Nothing, StatementAccess} = _statementAccesses(stmts[k])
    if acc === nothing
      append!(preds[k], sinceBarrier)
      barrier == 0 || push!(preds[k], barrier)
      empty!(sinceBarrier)
      empty!(lastWrite)
      empty!(readers)
      barrier = k
      continue
    end
    barrier == 0 || push!(preds[k], barrier)
    for r::StateRead in acc.reads
      local w::Int = get(lastWrite, r, 0)
      (w == 0 || w == k) || push!(preds[k], w)
    end
    for w::StateRead in acc.writes
      local last::Int = get(lastWrite, w, 0)
      (last == 0 || last == k) || push!(preds[k], last)
      local since::Union{Nothing, Vector{Int}} = get(readers, w, nothing)
      since === nothing && continue
      for r::Int in since
        r == k || push!(preds[k], r)
      end
    end
    for w::StateRead in acc.writes
      lastWrite[w] = k
      delete!(readers, w)
    end
    for r::StateRead in acc.reads
      push!(get!(Vector{Int}, readers, r), k)
    end
    push!(sinceBarrier, k)
  end
  return Vector{Int}[unique!(sort!(p)) for p in preds]
end

"""
    _firstReady!(heap, taken) -> k

The smallest index of `heap` not yet `taken`, 0 if none; taken indices on its top are popped (lazy deletion).
"""
function _firstReady!(heap::DataStructures.BinaryMinHeap{Int}, taken::BitVector)::Int
  while !isempty(heap)
    local k::Int = first(heap)
    taken[k] || return k
    pop!(heap)
  end
  return 0
end

"""
    _groupedOrder(stmts, ids) -> order

An order of `stmts` (indices) that keeps each statement after those it depends on (`_dependencies`) and takes next
the first ready statement of the last one's shape (`ids`, nonzero: `_rollRuns`' shapes), else the first ready one: the
statements of a shape next to each other where their dependencies allow, the original order otherwise.
"""
function _groupedOrder(stmts::Vector{Any}, ids::Vector{Int})::Vector{Int}
  local n::Int = length(stmts)
  local preds::Vector{Vector{Int}} = _dependencies(stmts)
  local waiting::Vector{Int} = Int[length(p) for p in preds]
  local succs::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:n]
  for k::Int in 1:n, j::Int in preds[k]
    push!(succs[j], k)
  end
  #= ready statements in min-heaps, all and per shape; a taken one leaves them lazily (`_firstReady!`) =#
  local ready::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}(Int[k for k in 1:n if waiting[k] == 0])
  local readyOf::Dict{Int, DataStructures.BinaryMinHeap{Int}} = Dict{Int, DataStructures.BinaryMinHeap{Int}}()
  for k::Int in 1:n
    (waiting[k] == 0 && ids[k] != 0) || continue
    push!(get!(DataStructures.BinaryMinHeap{Int}, readyOf, ids[k]), k)
  end
  local taken::BitVector = falses(n)
  local order::Vector{Int} = Vector{Int}(undef, n)
  local nTaken::Int = 0
  local shape::Int = 0
  while true
    local group::Union{Nothing, DataStructures.BinaryMinHeap{Int}} = shape == 0 ? nothing : get(readyOf, shape, nothing)
    local k::Int = group === nothing ? 0 : _firstReady!(group, taken)
    k == 0 && (k = _firstReady!(ready, taken))
    k == 0 && break
    taken[k] = true
    nTaken += 1
    order[nTaken] = k
    shape = ids[k]
    for s::Int in succs[k]
      waiting[s] -= 1
      waiting[s] == 0 || continue
      push!(ready, s)
      ids[s] == 0 || push!(get!(DataStructures.BinaryMinHeap{Int}, readyOf, ids[s]), s)
    end
  end
  nTaken == n || error("the statements' dependencies have a cycle")
  return order
end
