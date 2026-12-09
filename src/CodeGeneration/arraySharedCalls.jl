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

   Calls of the model's pure Modelica functions shared in a generated function of the array models (ArrayPreserveDE): a
   record-valued call is one call per field read (`waterBaseProp_ph(p, h, phase, region)[k]` of MSL Media's IF97, 988 of
   them in MSL BatchPlant_StandardWater's right-hand side with 10 different arguments), each evaluating the whole record.
   The scalar path calls such a function once per arguments too (`_hoistExtractorCalls!`). =#

"""
A read of a generated function's state by a shared call's argument: the buffer (`:u`, `:a`, `:du`, `:y`, `:res`, a loop
family's residuals `:_rv`; `:pd`
for the discrete values `p.d`, `:pv` for the parameter values `p.values`) and the element (its literal linear index;
0 for any element). `(:all, 0)`: everything (a write the pass does not resolve).
"""
const StateRead = Tuple{Symbol, Int}

"The buffers a generated function's statements read and write by name (`StateRead`)."
const _SHARED_BUFFERS = (:u, :a, :du, :y, :res, :_rv)

"Operations allowed around a shared call's argument reads (`_plainArgument!`): no state written, no call of the model."
const _PLAIN_OPERATIONS = (:round, :Int, :Float64, :Bool, :float, :+, :-, :*, :/, :^, :abs, :!, :(==), :!=, :min, :max)

"""
    _bufferOf(x) -> Symbol

The buffer `x` names (`StateRead`): one of `_SHARED_BUFFERS`, `p.d` as `:pd`, `p.values` as `:pv`; `:none` for
anything else.
"""
function _bufferOf(@nospecialize(x::Any))::Symbol
  x isa Symbol && return x in _SHARED_BUFFERS ? x : :none
  (x isa Expr && x.head === :. && x.args[1] === :p && x.args[2] isa QuoteNode) || return :none
  local field::Any = (x.args[2]::QuoteNode).value
  return field === :d ? :pd : field === :values ? :pv : :none
end

"The loops' counters in whose bodies calls are shared (`_shareCalls`): no counters outside a loop."
const NO_COUNTERS = Symbol[]

"""
    _counterIndex(x, counters) -> Bool

Whether `x` is a subscript of a loop's body in its counters `counters` only: an integer literal, a counter, `+`,
`-`, `*` of these (`a[1892 + _k]`, a rolled run's `u[27 + 2 * _run]`), or an element of a table of integers at such
subscripts (a run rolled with tables, `u[([10, 12, 14])[_run + 1]]`: `_rollRuns` of the cold functions; MSL
BatchPlant_StandardWater's `assertRows!`, 40 calls of an IF97 record in a pass of such a loop).
"""
function _counterIndex(@nospecialize(x::Any), counters::Vector{Symbol})::Bool
  x isa Int && return true
  x isa Symbol && return x in counters
  (x isa Expr && x.head === :ref && x.args[1] isa Array{Int}) &&
    return all(a::Any -> _counterIndex(a, counters), @view x.args[2:end])
  (x isa Expr && x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in (:+, :-, :*)) || return false
  return all(a::Any -> _counterIndex(a, counters), @view x.args[2:end])
end

"""
    _plainArgument!(reads, x, counters = NO_COUNTERS) -> Bool

Whether `x` is an argument a shared call may take (`_isSharedCall`): literals, `t`, the parameter locals (`P_...`), the
shared values (`_call...`), elements of the buffers at literal subscripts, and `_PLAIN_OPERATIONS` of these; the
elements it reads onto `reads`. In a loop's body (`counters`: the counters of the loops around it) also the counters
and the elements at subscripts in them (`_counterIndex`), read as any element of their buffer.
"""
function _plainArgument!(reads::Vector{StateRead}, @nospecialize(x::Any), counters::Vector{Symbol} = NO_COUNTERS)::Bool
  (x isa Number || x isa QuoteNode || x isa String) && return true
  if x isa Symbol
    x === :t && return true
    x in (:Int, :Float64, :Bool) && return true
    x in counters && return true
    local name::String = String(x)
    return startswith(name, "P_") || startswith(name, "_call")
  end
  x isa Expr || return false
  if x.head === :ref
    local buffer::Symbol = _bufferOf(x.args[1])
    buffer === :none && return false
    all(i::Any -> _counterIndex(i, counters), @view x.args[2:end]) || return false
    push!(reads, (buffer, length(x.args) == 2 && x.args[2] isa Int ? x.args[2]::Int : 0))
    return true
  end
  (x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in _PLAIN_OPERATIONS) || return false
  return all(a::Any -> _plainArgument!(reads, a, counters), @view x.args[2:end])
end

"Whether `x` is a call of one of the pure functions `pure` whose arguments are all plain (`_plainArgument!`)."
function _isSharedCall(@nospecialize(x::Any), pure::Set{Symbol}, counters::Vector{Symbol} = NO_COUNTERS)::Bool
  (x isa Expr && x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in pure) || return false
  local reads::Vector{StateRead} = StateRead[]
  return all(a::Any -> _plainArgument!(reads, a, counters), @view x.args[2:end])
end

"The elements the shared call `call` reads (`_plainArgument!`)."
function _callReads(call::Expr, counters::Vector{Symbol} = NO_COUNTERS)::Vector{StateRead}
  local reads::Vector{StateRead} = StateRead[]
  for a::Any in @view call.args[2:end]
    _plainArgument!(reads, a, counters)
  end
  return reads
end

"The calls of the pure functions `pure` in `x`, at any position, counted by their expression (`_isSharedCall`)."
function _countSharedCalls!(counts::Dict{Expr, Int}, @nospecialize(x::Any), pure::Set{Symbol},
                            counters::Vector{Symbol} = NO_COUNTERS)::Nothing
  x isa Expr || return nothing
  if _isSharedCall(x, pure, counters)
    counts[x] = get(counts, x, 0) + 1
    return nothing
  end
  for a::Any in x.args
    _countSharedCalls!(counts, a, pure, counters)
  end
  return nothing
end

"""
Whether the call head `f` may write what a shared call reads: a mutating function (`!`). The relations', event
functions' and index checks' helpers (`_rel`, `_timeRel`, `_evfn`, `_checkedIndex`) write at most the run state
(`p.rel`, `p.evv`), not what a shared call reads, and have no `!`.
"""
function _mayWriteState(@nospecialize(f::Any), pure::Set{Symbol})::Bool
  if f isa Symbol
    f in pure && return false
    return endswith(String(f), "!")
  end
  f isa Function && return endswith(String(nameof(f)), "!")
  f isa Expr && f.head === :. && f.args[end] isa QuoteNode && return endswith(String((f.args[end]::QuoteNode).value), "!")
  return true
end

"The element an assignment to `lhs` writes onto `writes` (`StateRead`): `(:all, 0)` where it is not a buffer element."
function _assignmentWrites!(writes::Vector{StateRead}, @nospecialize(lhs::Any))::Nothing
  if lhs isa Expr && lhs.head === :ref
    local buffer::Symbol = _bufferOf(lhs.args[1])
    buffer === :none && (push!(writes, (:all, 0)); return nothing)
    push!(writes, (buffer, length(lhs.args) == 2 && lhs.args[2] isa Int ? lhs.args[2]::Int : 0))
  elseif lhs isa Expr && lhs.head === :tuple
    for x::Any in lhs.args
      _assignmentWrites!(writes, x)
    end
  elseif lhs isa Symbol
    (lhs in _SHARED_BUFFERS || lhs === :p || startswith(String(lhs), "P_")) && push!(writes, (:all, 0))
  else
    push!(writes, (:all, 0))
  end
  return nothing
end

"What the statement `x` may write, at any position (`StateRead`): assignments and the calls of `_mayWriteState`."
function _stateWrites!(writes::Vector{StateRead}, @nospecialize(x::Any), pure::Set{Symbol})::Nothing
  x isa Expr || return nothing
  if x.head === :local || x.head === :const
    #= a local's definition writes the local, its value is walked below =#
  elseif x.head in (:(=), :(+=), :(-=), :(*=), :(/=), :(.=), :(.+=), :(.-=), :(.*=), :(./=))
    _assignmentWrites!(writes, x.args[1])
  elseif x.head === :call && _mayWriteState(x.args[1], pure)
    push!(writes, (:all, 0))
  end
  for a::Any in x.args
    #= a local's definition: its name is no write =#
    (x.head === :local && a isa Expr && a.head === :(=) && a.args[1] isa Symbol) && (_stateWrites!(writes, a.args[2], pure); continue)
    _stateWrites!(writes, a, pure)
  end
  return nothing
end

"Whether the reads `reads` meet the writes `writes` (`StateRead`; element 0: any element)."
function _readsWritten(reads::Vector{StateRead}, writes::Vector{StateRead})::Bool
  for (wb::Symbol, wi::Int) in writes
    wb === :all && return true
    for (rb::Symbol, ri::Int) in reads
      rb === wb && (wi == 0 || ri == 0 || wi == ri) && return true
    end
  end
  return false
end

"Whether `x` leaves its statement early (`return`, `break`, `continue`, a `@goto`): then nothing of it is shared."
function _exitsEarly(@nospecialize(x::Any))::Bool
  x isa Expr || return false
  x.head in (:return, :break, :continue, :symbolicgoto) && return true
  x.head === :macrocall && return true
  return any(_exitsEarly, x.args)
end

"""
Whether the `let` block `x` binds a name a shared call's arguments read (`_plainArgument!`): a buffer, `p`, `t`, a
parameter local, a shared value or one of the loops' counters `counters`.
"""
function _letShadows(x::Expr, counters::Vector{Symbol} = NO_COUNTERS)::Bool
  local bindings::Vector{Any} = x.args[1] isa Expr && x.args[1].head === :block ? x.args[1].args : Any[x.args[1]]
  for b::Any in bindings
    b isa LineNumberNode && continue
    local name::Any = b isa Expr && b.head === :(=) ? b.args[1] : b
    name isa Symbol || return true
    (_readByShared(name) || name in counters) && return true
  end
  return false
end

"Whether a shared call's arguments read the name `name` outside a loop (`_plainArgument!`): a buffer, `p`, `t`, a parameter local, a shared value."
_readByShared(name::Symbol)::Bool =
  name in _SHARED_BUFFERS || name === :p || name === :t || startswith(String(name), "P_") || startswith(String(name), "_call")

"""
The shared calls (`_isSharedCall`, counted more than once in `counts`) `x` evaluates whenever it runs, in the order it
evaluates them, onto `found`: the operands of calls, assignments' values, the conditions of `if`, `&&` and `||`, the
bindings and body of a `let` block (an instance's `_col`) that binds none of the names they read; not the branches,
loops or closures.
"""
function _unconditionalCalls!(found::Vector{Expr}, @nospecialize(x::Any), pure::Set{Symbol}, counts::Dict{Expr, Int},
                              counters::Vector{Symbol} = NO_COUNTERS)::Nothing
  x isa Expr || return nothing
  local h::Symbol = x.head
  if h === :call
    if _isSharedCall(x, pure, counters)
      (get(counts, x, 0) > 1 && !(x in found)) && push!(found, x)
      return nothing
    end
    for a::Any in @view x.args[2:end]
      _unconditionalCalls!(found, a, pure, counts, counters)
    end
  elseif h in (:if, :elseif, :&&, :||)
    _unconditionalCalls!(found, x.args[1], pure, counts, counters)
  elseif h in (:(=), :(+=), :(-=), :(*=), :(/=))
    _unconditionalCalls!(found, x.args[2], pure, counts, counters)
  elseif h in (:block, :ref, :vect, :tuple, :local, :...) || (h === :let && !_letShadows(x, counters))
    for a::Any in x.args
      _unconditionalCalls!(found, a, pure, counts, counters)
    end
  end
  return nothing
end

"""
`x` with the shared calls of `shared` replaced by their locals, at any position but in a `let` that shadows
(`_letShadows`) or a loop that binds one of `counters` again (`_bindsCounter`: another loop's counter of that name).
"""
function _replaceShared(@nospecialize(x::Any), shared::Dict{Expr, Tuple{Symbol, Vector{StateRead}}}, pure::Set{Symbol},
                        counters::Vector{Symbol} = NO_COUNTERS)::Any
  x isa Expr || return x
  x.head === :let && _letShadows(x, counters) && return x
  (x.head === :for && !isempty(counters) && _bindsCounter(x.args[1], counters)) && return x
  if x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in pure
    local entry::Union{Nothing, Tuple{Symbol, Vector{StateRead}}} = get(shared, x, nothing)
    entry === nothing || return entry[1]
  end
  return Expr(x.head, Any[_replaceShared(a, shared, pure, counters) for a::Any in x.args]...)
end

"""
Whether the loop specification `spec` (`k = range`, or a block of them) binds one of `counters`, whatever its range;
a specification that is neither (a destructuring one) counts as binding.
"""
function _bindsCounter(@nospecialize(spec::Any), counters::Vector{Symbol})::Bool
  spec isa Expr || return true
  spec.head === :block && return any(s::Any -> _bindsCounter(s, counters), spec.args)
  (spec.head === :(=) && spec.args[1] isa Symbol) || return true
  return (spec.args[1]::Symbol) in counters
end

"""
    _loopCounter(x) -> Symbol

The counter of the loop `x` whose body's calls are shared (`_shareCalls`): `for k = range; ...; end` with one counter
that is none of the names a shared call's arguments read (`_readByShared`) and a range that reads only integer
literals (`0:1`, a rolled run's `0:3`, a literal vector of columns); `:none` for any other loop.
"""
function _loopCounter(x::Expr)::Symbol
  (x.head === :for && length(x.args) == 2) || return :none
  local spec::Any = x.args[1]
  (spec isa Expr && spec.head === :(=) && length(spec.args) == 2) || return :none
  local counter::Any = spec.args[1]
  (counter isa Symbol && !_readByShared(counter)) || return :none
  (x.args[2] isa Expr && (x.args[2]::Expr).head === :block) || return :none
  return _literalRange(spec.args[2]) ? counter : :none
end

"Whether the loop range `x` is of integer literals only: `a:b`, `a:s:b`, a vector of them."
function _literalRange(@nospecialize(x::Any))::Bool
  x isa Int && return true
  x isa Vector{Int} && return true
  x isa Expr || return false
  (x.head === :call && x.args[1] === :(:)) && return all(a::Any -> a isa Int, @view x.args[2:end])
  x.head === :vect && return all(a::Any -> a isa Int, x.args)
  return false
end

"""
    _shareCalls(stmts, pure, counter, counters = NO_COUNTERS) -> Vector{Any}

The statements `stmts` of a generated function with each call of a pure function (`pure`: the model's functions not
called as impure, `Gen.impure`) on plain arguments (`_isSharedCall`) that they make more than once evaluated once: at
the first statement that evaluates it whenever it runs (`_unconditionalCalls!`) a local (`_callN`, `counter` numbering
them) takes its value before that statement, and the later statements read it, until a statement may write what its
arguments read (`_stateWrites!`): from that one on it is evaluated again. A statement that writes what a call reads
or leaves early shares none of its own. A pure function's value is the same for the same arguments (MLS 12.3).

A loop over literal columns (`_loopCounter`: a class's instances, `for _k = 0:1`; a rolled run) shares in its body
likewise, each pass on its own: the statements of the body with the loop's counter among `counters`, the locals in the
body. A call there reads its elements at subscripts in the counters (`a[1892 + _k]`), any element of the buffer to the
writes. MSL BatchPlant_StandardWater: one statement of a two-instance class read 67 fields of
`waterBaseProp_ph(u[27 + _k], u[29 + _k], round(Int, p.d[606 + _k]), 0)`, a call each.
"""
function _shareCalls(stmts::Vector{Any}, pure::Set{Symbol}, counter::Base.RefValue{Int},
                     counters::Vector{Symbol} = NO_COUNTERS)::Vector{Any}
  isempty(pure) && return stmts
  local counts::Dict{Expr, Int} = Dict{Expr, Int}()
  for st::Any in stmts
    _countSharedCalls!(counts, st, pure, counters)
  end
  #= none shared among these statements: only their loops' bodies, and `stmts` itself where none of those shares =#
  if !any(n::Int -> n > 1, values(counts))
    local loops::Vector{Any} = stmts
    for (i::Int, st::Any) in enumerate(stmts)
      _isSharingLoop(st) || continue
      local loop::Expr = _shareLoopCalls(st::Expr, pure, counter, counters)
      loop === st && continue
      loops === stmts && (loops = copy(stmts))
      loops[i] = loop
    end
    return loops
  end
  local shared::Dict{Expr, Tuple{Symbol, Vector{StateRead}}} = Dict{Expr, Tuple{Symbol, Vector{StateRead}}}()
  local out::Vector{Any} = Any[]
  local writes::Vector{StateRead} = StateRead[]
  local found::Vector{Expr} = Expr[]
  for st::Any in stmts
    empty!(writes)
    _stateWrites!(writes, st, pure)
    isempty(writes) ||
      filter!(kv::Pair{Expr, Tuple{Symbol, Vector{StateRead}}} -> !_readsWritten(kv[2][2], writes), shared)
    local current::Any = isempty(shared) ? st : _replaceShared(st, shared, pure, counters)
    empty!(found)
    _exitsEarly(current) || _unconditionalCalls!(found, current, pure, counts, counters)
    local added::Bool = false
    for call::Expr in found
      local reads::Vector{StateRead} = _callReads(call, counters)
      _readsWritten(reads, writes) && continue
      counter[] += 1
      local name::Symbol = Symbol("_call", counter[])
      push!(out, :(local $name = $call))
      shared[call] = (name, reads)
      added = true
    end
    added && (current = _replaceShared(current, shared, pure, counters))
    push!(out, _isSharingLoop(current) ? _shareLoopCalls(current::Expr, pure, counter, counters) : current)
  end
  return out
end

"""
    _slotLocals(body, counters) -> Vector{Symbol}

The index slots a loop's body declares at its start, each fixed in a pass like the loop's counter: `local s1 =
table[1, _c]`, an element of a table of integers at subscripts in the counters `counters` (`_counterIndex`; a
class's loop over its instances' columns, `_loopCode`). Calls at subscripts in them are shared in each pass as those in
the counter (MSL Media's IF97 record `waterBaseProp_ph(u[s1], u[10 + s1], 0, 0)`, 76 times per volume in
ScalableTestSuite's SteamPipe). Not a name the body binds again (`_bindings`), a counter, or one a shared call's
arguments read (`_readByShared`).
"""
function _slotLocals(body::Vector{Any}, counters::Vector{Symbol})::Vector{Symbol}
  local slots::Vector{Symbol} = Symbol[]
  for st::Any in body
    st isa LineNumberNode && continue
    (st isa Expr && st.head === :local && length(st.args) == 1) || break
    local def::Any = st.args[1]
    (def isa Expr && def.head === :(=) && def.args[1] isa Symbol) || break
    local name::Symbol = def.args[1]
    local value::Any = def.args[2]
    (value isa Expr && value.head === :ref && value.args[1] isa Array{Int} &&
     all(i::Any -> _counterIndex(i, counters), @view value.args[2:end])) || break
    (_readByShared(name) || name in counters || name in slots) && break
    push!(slots, name)
  end
  return Symbol[name for name in slots if sum(st::Any -> _bindings(st, name), body; init = 0) == 1]
end

"""
    _bindings(x, name) -> Int

The number of times the code `x` binds the name `name`: an assignment to it (`=`, `+=`, ...; alone, typed or in a
tuple), a loop's or a `let` block's variable, a declaration without a value (`local name`, `global name`), an
argument of a function or closure.
"""
function _bindings(@nospecialize(x::Any), name::Symbol)::Int
  x isa Expr || return 0
  local n::Int = 0
  if !isempty(x.args)
    local target::Any = x.args[1]
    if endswith(String(x.head), "=") || x.head === :-> || x.head === :function
      (target === name || (target isa Expr && target.head !== :ref && target.head !== :. && _names(target, name))) && (n += 1)
    elseif x.head === :local || x.head === :global
      any(a::Any -> a === name, x.args) && (n += 1)
    end
  end
  for a::Any in x.args
    n += _bindings(a, name)
  end
  return n
end

"Whether the code `x` names `name`."
_names(@nospecialize(x::Any), name::Symbol)::Bool =
  x === name || (x isa Expr && any(a::Any -> _names(a, name), x.args))

"Whether the statement `x` is a loop whose body's calls are shared (`_loopCounter`) and that does not leave early."
_isSharingLoop(@nospecialize(x::Any))::Bool = x isa Expr && _loopCounter(x) !== :none && !_exitsEarly(x)

"""
The loop `x` (`_isSharingLoop`) with the calls of its body shared in each pass (`_shareCalls` with its counter and
the index slots its body declares, `_slotLocals`); `x` itself where its counter is that of a loop around it
(`counters`) or its body shares nothing.
"""
function _shareLoopCalls(x::Expr, pure::Set{Symbol}, counter::Base.RefValue{Int}, counters::Vector{Symbol})::Expr
  local own::Symbol = _loopCounter(x)
  own in counters && return x
  local body::Vector{Any} = (x.args[2]::Expr).args
  local inner::Vector{Symbol} = vcat(counters, own)
  local sharedBody::Vector{Any} = _shareCalls(body, pure, counter, vcat(inner, _slotLocals(body, inner)))
  return sharedBody === body ? x : Expr(:for, x.args[1], Expr(:block, sharedBody...))
end
