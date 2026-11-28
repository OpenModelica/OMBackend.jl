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
function _countSubexpressions!(counts::Dict{Expr, Int}, @nospecialize(x::Any))::Nothing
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

"`x` with the occurrences of `sub` that `_countSubexpressions!` counts replaced by `name`."
function _replaceSubexpression(@nospecialize(x::Any), sub::Expr, name::Symbol)::Any
  x isa Expr || return x
  x.head in (:if, :elseif, :&&, :||) && return x
  if x.head === :call
    (x.args[1] isa Symbol && (x.args[1]::Symbol) in _ORDER_FUNCTIONS) || return x
    x == sub && return name
  end
  return Expr(x.head, Any[_replaceSubexpression(y, sub, name) for y in x.args]...)
end

"""
    _sharedValues(value, counter) -> (locals, value)

The code `value` (an assignment's right side) with each subexpression it evaluates more than once
(`_countSubexpressions!`) once into a local (`_eN`, `counter` numbering them), the largest first; the locals in an
order where each follows those it reads. Taken where it saves nodes: `(c - 1) * (n - 1) > 3` for `c` occurrences of
`n` nodes.
"""
function _sharedValues(@nospecialize(value::Any), counter::Base.RefValue{Int})::Tuple{Vector{Expr}, Any}
  local defs::Vector{Pair{Symbol, Any}} = Pair{Symbol, Any}[]
  local current::Any = value
  local counts::Dict{Expr, Int} = Dict{Expr, Int}()
  while true
    empty!(counts)
    _countSubexpressions!(counts, current)
    for (_, d) in defs
      _countSubexpressions!(counts, d)
    end
    local best::Union{Nothing, Expr} = nothing
    local bestSize::Int = 0
    for (sub, c) in counts
      c >= 2 || continue
      local n::Int = _nodeCount(sub)
      ((c - 1) * (n - 1) > 3 && n > bestSize) || continue
      (best, bestSize) = (sub, n)
    end
    best === nothing && break
    counter[] += 1
    local name::Symbol = Symbol("_e", counter[])
    current = _replaceSubexpression(current, best, name)
    for j::Int in eachindex(defs)
      defs[j] = first(defs[j]) => _replaceSubexpression(last(defs[j]), best, name)
    end
    push!(defs, name => best)
  end
  return (Expr[:(local $(first(d)) = $(last(d))) for d in _definitionOrder(defs)], current)
end

"""
The locals `defs` (name => value) in an order where each follows the locals its value reads: a local taken later
is read by those taken before it (a part of them), and may read one of them (a sum of a part and another value).
"""
function _definitionOrder(defs::Vector{Pair{Symbol, Any}})::Vector{Pair{Symbol, Any}}
  local names::Set{Symbol} = Set{Symbol}(first(d) for d in defs)
  local reads::Vector{Set{Symbol}} = Set{Symbol}[intersect!(_symbolsIn!(Set{Symbol}(), last(d)), names) for d in defs]
  local out::Vector{Pair{Symbol, Any}} = Pair{Symbol, Any}[]
  local done::Set{Symbol} = Set{Symbol}()
  local left::Vector{Int} = collect(eachindex(defs))
  while !isempty(left)
    local at::Int = 0
    for j::Int in eachindex(left)
      issubset(reads[left[j]], done) && (at = j; break)
    end
    at == 0 && error("the shared subexpressions read each other")
    local k::Int = popat!(left, at)
    push!(out, defs[k])
    push!(done, first(defs[k]))
  end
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
