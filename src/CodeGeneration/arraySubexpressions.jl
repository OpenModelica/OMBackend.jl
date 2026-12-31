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

   Subexpressions an assignment of the array models' generated code (ArrayPreserveDE) evaluates more than once,
   evaluated once into a local before it: a torn block's residuals repeat the products of a body's rotation and its
   angular velocity (MSL EngineV6's BLOCK_13!: one statement of 4.2k nodes). The same operations on the same values:
   the results are the same to the bit. =#

"An argument of a node in the key of `_SubexpressionTable`: the id of an expression argument."
struct _SubId
  id::Int
end

"""
A leaf argument of a node in the key of `_SubexpressionTable`, compared as `Expr` equality compares one
(`Base.isequal_exprarg`: of one type and egal, a `QuoteNode` by its value): a run's table, a vector in the code, equals
only itself (two tables of equal values are two subexpressions, as `Dict{Expr}` keys); hashed as `Expr`'s hash hashes it.
"""
struct _Leaf
  x::Any
end

Base.isequal(a::_Leaf, b::_Leaf)::Bool = a.x isa typeof(b.x) && (a.x === b.x || (a.x isa QuoteNode && a.x == b.x))
Base.hash(a::_Leaf, h::UInt)::UInt = hash(a.x, h)

"""
The nodes of an assignment's value (`_sharedValues`) by their structure: each `Expr` an id, the same for equal code
(hash-consing: a node's key is its head and its arguments, an expression argument by its id, a leaf as `Expr` equality
compares it, `_Leaf`), with its size
(`_nodeCount`) and whether it reads a value (an element, `a[...]`, among its operands: its arguments after the first),
all in one pass from the leaves. Comparing, hashing and measuring a subexpression again at each of its ancestors made a
long fold quadratic: a `sum` of N elements is N - 1 nested `+` (6.8 s for one `sum` of 4096 elements).
"""
struct _SubexpressionTable
  idOf::IdDict{Expr, Int}
  ids::Dict{Vector{Any}, Int}
  first::Vector{Expr}
  size::Vector{Int}
  reads::Vector{Bool}
end

_SubexpressionTable() = _SubexpressionTable(IdDict{Expr, Int}(), Dict{Vector{Any}, Int}(), Expr[], Int[], Bool[])

"The id of the node `x` in `t` (`_SubexpressionTable`), its arguments' first; `first[id]` the first node of its structure."
function _subexpressionId!(t::_SubexpressionTable, x::Expr)::Int
  local known::Int = get(t.idOf, x, 0)
  known == 0 || return known
  local key::Vector{Any} = Vector{Any}(undef, length(x.args) + 1)
  key[1] = x.head
  local size::Int = 1
  local reads::Bool = x.head === :ref
  for (k::Int, y::Any) in enumerate(x.args)
    if y isa Expr
      local id::Int = _subexpressionId!(t, y)
      key[k + 1] = _SubId(id)
      size += t.size[id]
      reads |= k >= 2 && t.reads[id]
    else
      key[k + 1] = _Leaf(y)
      size += 1
    end
  end
  local next::Int = length(t.first) + 1
  local id::Int = get!(t.ids, key, next)
  if id == next
    push!(t.first, x)
    push!(t.size, x.head === :loopinfo ? 0 : size)
    push!(t.reads, reads)
  end
  t.idOf[x] = id
  return id
end

"Whether `x` calls one of `_ORDER_FUNCTIONS` (arithmetic, Base's math)."
_isOrderCall(x::Expr)::Bool = x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS

"The code whose parts an assignment's value may not evaluate, or not once, or with names of their own: a branch, a reduction's loop (`_reductionLoop`)."
const _NOT_ONCE = (:if, :elseif, :&&, :||, :let, :for)

"""
    _countSubexpressions!(counts, t, x)

The value calls of at least 4 nodes that `x` evaluates whenever it runs, by their ids in `t` (`_SubexpressionTable`),
counted onto `counts`: calls of `_ORDER_FUNCTIONS` that read a value (so no subscript's integer arithmetic,
`_affineForm`, which reads none); not under `if`, `&&` or `||` (a branch's call may not run), not in the arguments of
other calls (a model function's call is shared by `_shareCalls` on its plain arguments), not in a reduction's loop, whose
terms read its iterator (`sum(n)` of 50 Integers: `round(Int, p.d[t])` shared before the loop, `t` undefined).
"""
function _countSubexpressions!(counts::AbstractDict{Int, Int}, t::_SubexpressionTable, @nospecialize(x::Any))::Nothing
  x isa Expr || return nothing
  x.head in _NOT_ONCE && return nothing
  if x.head === :call
    _isOrderCall(x) || return nothing
    local id::Int = t.idOf[x]
    (t.reads[id] && t.size[id] >= 4) && (counts[id] = get(counts, id, 0) + 1)
    for y in @view x.args[2:end]
      _countSubexpressions!(counts, t, y)
    end
    return nothing
  end
  for y in x.args
    _countSubexpressions!(counts, t, y)
  end
  return nothing
end

"`x` with the occurrences that `_countSubexpressions!` counts of the ids of `names` (in `t`) replaced by their names."
function _replaceSubexpressions(@nospecialize(x::Any), names::Dict{Int, Symbol}, t::_SubexpressionTable)::Any
  x isa Expr || return x
  x.head in _NOT_ONCE && return x
  if x.head === :call
    _isOrderCall(x) || return x
    local name::Union{Nothing, Symbol} = get(names, t.idOf[x], nothing)
    name === nothing || return name
  end
  return _exprOfArgs(x.head, Any[_replaceSubexpressions(y, names, t) for y in x.args])
end

"""
    _sharedValues(value, counter) -> (locals, value)

The code `value` (an assignment's right side) with each subexpression it evaluates more than once
(`_countSubexpressions!`) once into a local (`_eN`, `counter` numbering them), the largest first; the locals in an
order where each follows those it reads. Taken where it saves nodes: `(c - 1) * (n - 1) > 3` for `c` occurrences of
`n` nodes. Subexpressions are compared by their ids (`_SubexpressionTable`), made once.

The counts are taken once. A taken subexpression of `c` occurrences becomes one (its local's value): each of its own
subexpressions loses `c - 1` times its occurrences in it. A larger one that holds it occurs once (else it would have
been taken first) and stays once, so counts only fall, and a subexpression no longer taken never is again: the
candidates are visited once, the largest first (equal sizes in the order the value first evaluates them). A taken subexpression is
never in one taken later (smaller), so all are replaced in one pass at the end.
"""
function _sharedValues(@nospecialize(value::Any), counter::Base.RefValue{Int})::Tuple{Vector{Expr}, Any}
  value isa Expr || return (Expr[], value)
  local t::_SubexpressionTable = _SubexpressionTable()
  _subexpressionId!(t, value)
  local counts::DataStructures.OrderedDict{Int, Int} = DataStructures.OrderedDict{Int, Int}()
  _countSubexpressions!(counts, t, value)
  local candidates::Vector{Int} = Int[sub for (sub, c) in counts if c >= 2]
  isempty(candidates) && return (Expr[], value)
  sort!(candidates; by = sub::Int -> t.size[sub], rev = true)
  local names::Dict{Int, Symbol} = Dict{Int, Symbol}()
  local taken::Vector{Int} = Vector{Int}(undef, length(candidates))
  local n::Int = 0
  local inner::DataStructures.OrderedDict{Int, Int} = DataStructures.OrderedDict{Int, Int}()
  for best::Int in candidates
    local c::Int = counts[best]
    (c >= 2 && (c - 1) * (t.size[best] - 1) > 3) || continue
    counter[] += 1
    names[best] = Symbol("_e", counter[])
    n += 1
    taken[n] = best
    empty!(inner)
    _countSubexpressions!(inner, t, t.first[best])
    for (sub, k) in inner
      counts[sub] -= (c - 1) * k
    end
  end
  resize!(taken, n)
  isempty(taken) && return (Expr[], value)
  local defs::Vector{Pair{Symbol, Any}} =
    Pair{Symbol, Any}[names[best] => _exprOfArgs(t.first[best].head,
                                             Any[_replaceSubexpressions(y, names, t) for y in t.first[best].args])
                      for best in taken]
  return (Expr[:(local $(first(d)) = $(last(d))) for d in _definitionOrder(defs)], _replaceSubexpressions(value, names, t))
end

"""
The locals `defs` (name => value) in an order where each follows the locals its value reads: a local taken later
is read by those taken before it (a part of them), and may read one of them (a sum of a part and another value).
The first one whose reads are defined next (Kahn's order, the smallest index first).
"""
function _definitionOrder(defs::Vector{Pair{Symbol, Any}})::Vector{Pair{Symbol, Any}}
  local at::Dict{Symbol, Int} = Dict{Symbol, Int}(first(d) => k for (k, d) in enumerate(defs))
  local names::Set{Symbol} = Set{Symbol}(keys(at))
  local left::Vector{Int} = zeros(Int, length(defs))
  local readers::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in defs]
  for (k::Int, d::Pair{Symbol, Any}) in enumerate(defs)
    for nm::Symbol in intersect!(_symbolsIn!(Set{Symbol}(), last(d)), names)
      left[k] += 1
      push!(readers[at[nm]], k)
    end
  end
  local ready::DataStructures.BinaryMinHeap{Int} = DataStructures.BinaryMinHeap{Int}(Int[k for k in eachindex(defs) if left[k] == 0])
  local out::Vector{Pair{Symbol, Any}} = Vector{Pair{Symbol, Any}}(undef, length(defs))
  local n::Int = 0
  while !isempty(ready)
    local k::Int = pop!(ready)
    n += 1
    out[n] = defs[k]
    for r::Int in readers[k]
      left[r] -= 1
      left[r] == 0 && push!(ready, r)
    end
  end
  n == length(defs) || error("the shared subexpressions read each other")
  return out
end

"""
    _shareSubexpressions(stmts) -> stmts

The statements `stmts` of a generated function with each assignment to an element (`a[...] = value`, in a `let`, a
loop or a block) evaluating its repeated subexpressions once (`_sharedValues`), the locals before it in a block of its
own scope where it stands alone (so that `_splitStatements` keeps them together).
"""
function _shareSubexpressions(stmts::Vector{Any})::Vector{Any}
  local counter::Base.RefValue{Int} = Base.RefValue{Int}(0)
  return Any[_sharedIn(s, counter, true) for s in stmts]
end

"The statement `x` with its assignments' repeated subexpressions shared (`_shareSubexpressions`); `top`: a function's own statement."
function _sharedIn(@nospecialize(x::Any), counter::Base.RefValue{Int}, top::Bool)::Any
  x isa Expr || return x
  if x.head === :(=) && x.args[1] isa Expr && (x.args[1]::Expr).head === :ref
    local (locals::Vector{Expr}, value::Any) = _sharedValues(x.args[2], counter)
    isempty(locals) && return x
    local block::Expr = Expr(:block, locals..., Expr(:(=), x.args[1], value))
    return top ? Expr(:let, Expr(:block), block) : block
  elseif x.head === :block
    local args::Vector{Any} = sizehint!(Any[], length(x.args))
    for y in x.args
      local z::Any = _sharedIn(y, counter, false)
      #= a block in a block: its locals in the enclosing scope, as `let` would not be needed there =#
      if z isa Expr && z.head === :block && !(y isa Expr && (y::Expr).head === :block)
        append!(args, z.args)
      else
        push!(args, z)
      end
    end
    return _exprOfArgs(:block, args)
  elseif x.head === :let || x.head === :for
    return Expr(x.head, x.args[1], _sharedIn(x.args[2], counter, false))
  elseif x.head === :if || x.head === :elseif
    return Expr(x.head, x.args[1], Any[_sharedIn(y, counter, false) for y in @view x.args[2:end]]...)
  end
  return x
end
