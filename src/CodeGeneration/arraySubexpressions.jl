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

"""
Whether `x` is a subexpression `_shareSubexpressions` takes: a call of `_ORDER_FUNCTIONS` (arithmetic, Base's math)
that reads a value (an element, a local) and is no subscript's integer arithmetic (`_affineForm`).
"""
function _isValueCall(@nospecialize(x::Any))::Bool
  (x isa Expr && x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS) || return false
  _affineForm(x)[1] && return false
  return _readsValue(x)
end

"Whether the code `x` reads a value: an element (`a[...]`), or a symbol that is no loop counter's integer arithmetic."
function _readsValue(@nospecialize(x::Any))::Bool
  x isa Expr || return false
  x.head === :ref && return true
  for y in @view x.args[2:end]
    _readsValue(y) && return true
  end
  return false
end

"""
    _countSubexpressions!(counts, x)

The value calls (`_isValueCall`) of at least 4 nodes that `x` evaluates whenever it runs, counted onto `counts`: not
under `if`, `&&` or `||` (a branch's call may not run), not in the arguments of other calls (a model function's call
is shared by `_shareCalls` on its plain arguments).
"""
function _countSubexpressions!(counts::AbstractDict{Expr, Int}, @nospecialize(x::Any))::Nothing
  x isa Expr || return nothing
  x.head in (:if, :elseif, :&&, :||) && return nothing
  if x.head === :call
    (x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS) || return nothing
    _isValueCall(x) && _nodeCount(x) >= 4 && (counts[x] = get(counts, x, 0) + 1)
    for y in @view x.args[2:end]
      _countSubexpressions!(counts, y)
    end
    return nothing
  end
  for y in x.args
    _countSubexpressions!(counts, y)
  end
  return nothing
end

"`x` with the occurrences that `_countSubexpressions!` counts of the keys of `names` replaced by their names."
function _replaceSubexpressions(@nospecialize(x::Any), names::Dict{Expr, Symbol})::Any
  x isa Expr || return x
  x.head in (:if, :elseif, :&&, :||) && return x
  if x.head === :call
    (x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS) || return x
    local name::Union{Nothing, Symbol} = get(names, x, nothing)
    name === nothing || return name
  end
  return Expr(x.head, Any[_replaceSubexpressions(y, names) for y in x.args]...)
end

"""
    _sharedValues(value, counter) -> (locals, value)

The code `value` (an assignment's right side) with each subexpression it evaluates more than once
(`_countSubexpressions!`) once into a local (`_eN`, `counter` numbering them), the largest first; the locals in an
order where each follows those it reads. Taken where it saves nodes: `(c - 1) * (n - 1) > 3` for `c` occurrences of
`n` nodes.

The counts are taken once. A taken subexpression of `c` occurrences becomes one (its local's value): each of its own
subexpressions loses `c - 1` times its occurrences in it. A larger one that holds it occurs once (else it would have
been taken first) and stays once, so counts only fall, and a subexpression no longer taken never is again: the
candidates are visited once, the largest first (equal sizes in the order the value first evaluates them). A taken subexpression is
never in one taken later (smaller), so all are replaced in one pass at the end.
"""
function _sharedValues(@nospecialize(value::Any), counter::Base.RefValue{Int})::Tuple{Vector{Expr}, Any}
  local counts::DataStructures.OrderedDict{Expr, Int} = DataStructures.OrderedDict{Expr, Int}()
  _countSubexpressions!(counts, value)
  local candidates::Vector{Expr} = Expr[sub for (sub, c) in counts if c >= 2]
  isempty(candidates) && return (Expr[], value)
  local sizes::Dict{Expr, Int} = Dict{Expr, Int}(sub => _nodeCount(sub) for sub in candidates)
  sort!(candidates; by = sub::Expr -> sizes[sub], rev = true)
  local names::Dict{Expr, Symbol} = Dict{Expr, Symbol}()
  local taken::Vector{Expr} = Expr[]
  local inner::Dict{Expr, Int} = Dict{Expr, Int}()
  for best::Expr in candidates
    local c::Int = counts[best]
    (c >= 2 && (c - 1) * (sizes[best] - 1) > 3) || continue
    counter[] += 1
    names[best] = Symbol("_e", counter[])
    push!(taken, best)
    empty!(inner)
    _countSubexpressions!(inner, best)
    for (sub, k) in inner
      counts[sub] -= (c - 1) * k
    end
  end
  isempty(taken) && return (Expr[], value)
  local defs::Vector{Pair{Symbol, Any}} =
    Pair{Symbol, Any}[names[best] => Expr(best.head, Any[_replaceSubexpressions(y, names) for y in best.args]...)
                      for best in taken]
  return (Expr[:(local $(first(d)) = $(last(d))) for d in _definitionOrder(defs)], _replaceSubexpressions(value, names))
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
  local out::Vector{Pair{Symbol, Any}} = Pair{Symbol, Any}[]
  while !isempty(ready)
    local k::Int = pop!(ready)
    push!(out, defs[k])
    for r::Int in readers[k]
      left[r] -= 1
      left[r] == 0 && push!(ready, r)
    end
  end
  length(out) == length(defs) || error("the shared subexpressions read each other")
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
    local args::Vector{Any} = Any[]
    for y in x.args
      local z::Any = _sharedIn(y, counter, false)
      #= a block in a block: its locals in the enclosing scope, as `let` would not be needed there =#
      if z isa Expr && z.head === :block && !(y isa Expr && (y::Expr).head === :block)
        append!(args, z.args)
      else
        push!(args, z)
      end
    end
    return Expr(:block, args...)
  elseif x.head === :let || x.head === :for
    return Expr(x.head, x.args[1], _sharedIn(x.args[2], counter, false))
  elseif x.head === :if || x.head === :elseif
    return Expr(x.head, x.args[1], Any[_sharedIn(y, counter, false) for y in @view x.args[2:end]]...)
  end
  return x
end
