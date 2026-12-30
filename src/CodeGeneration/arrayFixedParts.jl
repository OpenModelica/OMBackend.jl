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

   The parts of a torn block's residual function (ArrayPreserveDE's `BLOCK_k!`) that do not depend on its iteration
   variables, evaluated once per solve. `blockSolve!` evaluates the residuals about seven times per solve, a color of
   the Jacobian's differences or a Newton step each, at one time, one state and one set of the values computed before the loop:
   a body's rotation, its centrifugal force, a friction's table lookup are the same each time (MSL FullRobot's loop of
   its six joint accelerations: 6.8 evaluations per solve). The same operations on the same values in the same order:
   the results are the same to the bit. =#

"The vector of a block's fixed parts (`BlockSolver.fixed`) in its residual function."
const FIXED_PARTS = :_fixed

"The least operations (`FixedClass.cost`) of a part worth a place in `FIXED_PARTS`: one alone costs what its read does."
const FIXED_PART_COST = 2

"The least operations per evaluation the fixed parts of a block save for it to have any: below, the call for them costs more."
const FIXED_BLOCK_COST = 20

"The most points (`LoopPoints`) of a loop whose fixed parts are looked for."
const FIXED_POINTS = 10_000

"""
The iterations of the loops around a statement: the loops from the outermost with their counters' first values and
lengths, and each counter's and index slot's value at each of the `n` points, the innermost loop's running fastest.
"""
struct LoopPoints
  loops::Vector{Tuple{Symbol, Int, Int}}
  values::Dict{Symbol, Vector{Int}}
  n::Int
end

LoopPoints() = LoopPoints(Tuple{Symbol, Int, Int}[], Dict{Symbol, Vector{Int}}(), 1)

"The points of a loop of `counter` over `length` values from `first` inside the loops of `points`."
function _innerPoints(points::LoopPoints, counter::Symbol, first::Int, length::Int)::LoopPoints
  local values::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}(s => repeat(v; inner = length) for (s, v) in points.values)
  values[counter] = repeat(collect(first:(first + length - 1)); outer = points.n)
  return LoopPoints([points.loops; (counter, first, length)], values, points.n * length)
end

"""
    _indexValues(x, points) -> (known, values)

The value of the subscript code `x` at each of `points`: literals, counters and slots, `+`, `-`, `*` of these, an element
of a table of integers at such subscripts.
"""
function _indexValues(@nospecialize(x::Any), points::LoopPoints)::Tuple{Bool, Vector{Int}}
  x isa Int && return (true, fill(x, points.n))
  if x isa Symbol
    local kept::Union{Nothing, Vector{Int}} = get(points.values, x, nothing)
    return kept === nothing ? (false, Int[]) : (true, kept)
  end
  x isa Expr || return (false, Int[])
  local isTable::Bool = x.head === :ref && x.args[1] isa Array{Int}
  (isTable || _isIndexArithmetic(x)) || return (false, Int[])
  local args::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, length(x.args) - 1)
  for d::Int in eachindex(args)
    local (known::Bool, v::Vector{Int}) = _indexValues(x.args[d + 1], points)
    known || return (false, Int[])
    args[d] = v
  end
  if isTable
    return _tableValues(x.args[1]::Array{Int}, args, points.n)
  end
  local op::Symbol = x.args[1]
  op === :+ && return (true, reduce(.+, args))
  op === :* && return (true, reduce(.*, args))
  return length(args) == 1 ? (true, .-args[1]) : length(args) == 2 ? (true, args[1] .- args[2]) : (false, Int[])
end

"""
    _tableValues(table, args, n) -> (known, values)

The elements of `table` at `n` points, `args[d][k]` its subscript `d` at the point `k`; not known where one is outside.
"""
function _tableValues(table::Array{Int}, args::Vector{Vector{Int}}, n::Int)::Tuple{Bool, Vector{Int}}
  local flat::Vector{Int} = vec(table)
  #= one subscript counts through the whole table =#
  local sizes::Vector{Int} = length(args) == 1 ? Int[length(flat)] : Int[size(table, d) for d in eachindex(args)]
  (n == 0 || prod(sizes) == length(flat)) || return (false, Int[])
  local out::Vector{Int} = Vector{Int}(undef, n)
  for k::Int in 1:n
    local at::Int = 0
    for d::Int in length(args):-1:1
      local i::Int = args[d][k]
      1 <= i <= sizes[d] || return (false, Int[])
      at = at * sizes[d] + (i - 1)
    end
    out[k] = flat[at + 1]
  end
  return (true, out)
end

"""
A piece of code in a block: whether its value is `fixed` during a solve, is a Float64 (`real`), can be evaluated where
the code would not have reached it (`total`: it throws nothing), and its operations (`cost`, by their time).
"""
struct FixedClass
  fixed::Bool
  real::Bool
  total::Bool
  cost::Int
end

const NOT_FIXED = FixedClass(false, false, false, 0)

"The most conditions a part that may throw is evaluated under (`_withoutFixed`): each is written again with every such part."
const FIXED_CONDITIONS = 3

"""
The search for the fixed parts of a block (`_hoistFixed`): the elements its statements write and how often (`writes`), the
buffers they write at unknown places (`whole`), those read before such a write (`early`), the buffers' `sizes`, the classes of the present statement's nodes, the places of the parts
found, by the loop they are in (`scope`) and their code, how many places, and the operations they save per evaluation.
"""
mutable struct FixedSearch
  const writes::Dict{StateRead, Int}
  const whole::Set{Symbol}
  const early::Set{StateRead}
  const parameters::Dict{Symbol, Symbol}
  const pure::Set{Symbol}
  const realOutputs::Dict{Symbol, Vector{Bool}}
  const sizes::Dict{Symbol, Int}
  const classes::IdDict{Expr, FixedClass}
  const places::Dict{Tuple{Int, Expr}, Expr}
  scopes::Int
  size::Int
  saved::Int
end

"The operations of a call of `f` (`FixedClass.cost`), by their time."
_operationCost(f::Symbol)::Int = f in (:/, :\, :div, :rem, :mod) ? 4 : f in (:sqrt, :hypot, :cbrt) ? 5 : f === :^ || f in _PURE_MATH ? 15 : 1

"The functions of `_ORDER_FUNCTIONS` that throw at no Float64 values."
const _TOTAL_FUNCTIONS = Set{Symbol}([:+, :-, :*, :/, :abs, :sign, :min, :max, :float, :Float64, :ifelse, :(==), :!=, :<, :>, :<=, :>=, :!,
                                      :exp, :tanh, :sinh, :cosh, :atan, :cbrt, :hypot])

"The functions of `_ORDER_FUNCTIONS` whose value is a Float64 where one argument is."
const _REAL_OF_ANY = Set{Symbol}([:+, :-, :*, :min, :max])

"The functions of `_ORDER_FUNCTIONS` whose value is a Float64 where the first argument is."
const _REAL_OF_FIRST = Set{Symbol}([:^, :abs, :sign, :hypot])

"The class of the leaf `x` (`FixedClass`)."
function _leafClass(s::FixedSearch, @nospecialize(x::Any), points::LoopPoints)::FixedClass
  x isa Float64 && return FixedClass(true, true, true, 0)
  (x isa Number || x isa String || x isa QuoteNode) && return FixedClass(true, false, true, 0)
  x isa Symbol || return NOT_FIXED
  x === :t && return FixedClass(true, true, true, 0)
  (x in (:Int, :Float64, :Bool) || haskey(points.values, x)) && return FixedClass(true, false, true, 0)
  local kind::Union{Nothing, Symbol} = get(s.parameters, x, nothing)
  kind === nothing || return FixedClass(true, kind === :real, true, 0)
  return startswith(String(x), "OBJECT_") ? FixedClass(true, false, true, 0) : NOT_FIXED
end

"Whether no statement of the block writes an element of `buffer` at `at`; the ones written later are read before that (`early`)."
function _isUnwritten(s::FixedSearch, buffer::Symbol, at::Vector{Int})::Bool
  buffer in s.whole && return false
  local unwritten::Bool = true
  for k::Int in at
    haskey(s.writes, (buffer, k)) || continue
    unwritten = false
    push!(s.early, (buffer, k))
  end
  return unwritten
end

"Whether the model's function `f` has one output, a Real (`FixedSearch.realOutputs`)."
function _isOneReal(s::FixedSearch, f::Symbol)::Bool
  local outputs::Union{Nothing, Vector{Bool}} = get(s.realOutputs, f, nothing)
  return outputs !== nothing && length(outputs) == 1 && outputs[1]
end

"Whether the code `x`, an operand of arithmetic, is an array: `[...]`, a whole parameter array, a function's result that is not one Real."
_isArrayValue(s::FixedSearch, @nospecialize(x::Any))::Bool =
  x isa Symbol ? get(s.parameters, x, :none) === :array :
  x isa Expr && (x.head === :vect || (x.head === :call && x.args[1] in s.pure && !(x.args[1] in _PURE_MATH) &&
                                      !_isOneReal(s, x.args[1]::Symbol)))

"The buffers of values before an event or of the step's left end, which no evaluation writes."
const _LEFT_VALUES = (:(p.dpre), :(p.upre), :(p.aleft))

"The class of the element `x` (`a[...]`; `FixedClass`)."
function _elementClass(s::FixedSearch, x::Expr, points::LoopPoints)::FixedClass
  local base::Any = x.args[1]
  #= behind a condition an element may be past the buffer's end where the condition does not hold (`if i == 1 then 0
     else x[i - 1]`): `total` only where every one is known to be inside =#
  local value::FixedClass = FixedClass(true, true, isempty(points.loops), 0)
  if base isa Array{Int}
    return first(_indexValues(x, points)) ? FixedClass(true, false, true, 0) : NOT_FIXED
  elseif base isa Symbol && startswith(String(base), "P_")
    return all(y::Any -> first(_indexValues(y, points)), @view x.args[2:end]) ? value : NOT_FIXED
  elseif base isa Expr && base.head === :call
    #= an output of a function's call, or a field of the record it returns =#
    local call::FixedClass = _fixedClass(s, base, points)
    local k::Any = x.args[2]
    local real::Bool = base.args[1] isa Symbol && k isa Int && get(get(s.realOutputs, base.args[1], Bool[]), k, false)
    return call.fixed && length(x.args) == 2 && k isa Int ? FixedClass(true, real, false, call.cost) : NOT_FIXED
  elseif base in _LEFT_VALUES
    return first(_indexValues(x.args[2], points)) ? value : NOT_FIXED
  end
  local buffer::Symbol = _bufferOf(base)
  (buffer in (:a, :u, :du, :pd, :pv) && length(x.args) == 2) || return NOT_FIXED
  local (known::Bool, at::Vector{Int}) = _indexValues(x.args[2], points)
  (known && _isUnwritten(s, buffer, at)) || return NOT_FIXED
  haskey(s.sizes, buffer) || return value
  return FixedClass(true, true, all(in(1:s.sizes[buffer]), at), 0)
end

"The class of the call `x` with its arguments' `args` (`FixedClass`)."
function _callClass(s::FixedSearch, x::Expr, args::Vector{FixedClass})::FixedClass
  local f::Any = x.args[1]
  (f isa Symbol && all(c::FixedClass -> c.fixed, args)) || return NOT_FIXED
  local cost::Int = sum(c::FixedClass -> c.cost, args; init = 0)
  local total::Bool = all(c::FixedClass -> c.total, args)
  if f in _ORDER_FUNCTIONS
    any(y::Any -> _isArrayValue(s, y), @view x.args[2:end]) && return NOT_FIXED
    local real::Bool = f in _REAL_OF_ANY ? any(c::FixedClass -> c.real, args) :
                       f in _REAL_OF_FIRST ? args[1].real :
                       f === :ifelse ? length(args) == 3 && args[2].real && args[3].real :
                       f in (:floor, :ceil, :round, :trunc) ? length(args) == 1 && args[1].real :
                       f in (:/, :\, :sqrt, :cbrt, :Float64, :float) || f in _PURE_MATH
    return FixedClass(true, real, total && f in _TOTAL_FUNCTIONS,
                      cost + _operationCost(f) * max(1, length(args) - 1))
  end
  return f in s.pure ? FixedClass(true, _isOneReal(s, f), false, cost + 30) : NOT_FIXED
end

"The class of the code `x` at `points` (`FixedClass`), kept by node (`FixedSearch.classes`)."
function _fixedClass(s::FixedSearch, @nospecialize(x::Any), points::LoopPoints)::FixedClass
  x isa Expr || return _leafClass(s, x, points)
  local kept::Union{Nothing, FixedClass} = get(s.classes, x, nothing)
  kept === nothing || return kept
  local class::FixedClass = NOT_FIXED
  if x.head === :ref
    class = _elementClass(s, x, points)
  elseif x.head === :call
    class = _callClass(s, x, FixedClass[_fixedClass(s, y, points) for y in @view x.args[2:end]])
  elseif x.head in (:if, :elseif, :&&, :||, :vect)
    local parts::Vector{FixedClass} = FixedClass[_fixedClass(s, y, points) for y in x.args]
    if all(c::FixedClass -> c.fixed, parts) && (x.head in (:&&, :||, :vect) || length(parts) == 3)
      class = FixedClass(true, x.head in (:if, :elseif) && parts[2].real && parts[3].real,
                         x.head !== :vect && all(c::FixedClass -> c.total, parts),
                         1 + sum(c::FixedClass -> c.cost, parts; init = 0))
    end
  elseif x.head === :block
    #= a branch: its one expression =#
    local values::Vector{Any} = Any[y for y in x.args if !(y isa LineNumberNode)]
    length(values) == 1 && (class = _fixedClass(s, values[1], points))
  end
  s.classes[x] = class
  return class
end

"""
The place of the fixed part `part` in the loops of `points` (`scope`): the element of `FIXED_PARTS` its counters give, with
its definition onto `defs` where the scope does not have the part already.
"""
function _fixedPlace!(s::FixedSearch, defs::Vector{Any}, part::Expr, cost::Int, points::LoopPoints, scope::Int)::Any
  s.saved += points.n * cost
  local kept::Union{Nothing, Expr} = get(s.places, (scope, part), nothing)
  kept === nothing || return copy(kept)
  local index::AffineForm = AffineForm(s.size + 1, Pair{Symbol, Int}[])
  local stride::Int = 1
  for (counter::Symbol, from::Int, length::Int) in Iterators.reverse(points.loops)
    pushfirst!(index.terms, counter => stride)
    index = AffineForm(index.constant - from * stride, index.terms)
    stride *= length
  end
  s.size += points.n
  local place::Expr = Expr(:ref, FIXED_PARTS, _formCode(index))
  s.places[(scope, part)] = place
  push!(defs, Expr(:(=), copy(place), part))
  return copy(place)
end

"""
A condition on the way to a part of a statement: its code and whether it holds there. A part behind conditions that are
fixed too is evaluated under them; behind one that is not, only where it throws nothing (`FixedClass.total`).
"""
const PartCondition = Tuple{Any, Bool}

"The code `x` with its fixed parts by their places (`_fixedPlace!`), behind `conditions`, all fixed (`reached`) or not."
function _withoutFixed(s::FixedSearch, defs::Vector{Any}, @nospecialize(x::Any), points::LoopPoints, scope::Int,
                       conditions::Vector{PartCondition}, reached::Bool)::Any
  x isa Expr || return x
  local class::FixedClass = _fixedClass(s, x, points)
  if class.fixed
    class.cost >= FIXED_PART_COST || return x
    if class.real && (class.total || (reached && length(conditions) <= FIXED_CONDITIONS))
      local part::Expr = x
      if !class.total
        for (condition, holds::Bool) in Iterators.reverse(conditions)
          part = holds ? Expr(:if, condition, part, 0.0) : Expr(:if, condition, 0.0, part)
        end
      end
      return _fixedPlace!(s, defs, part, class.cost, points, scope)
    end
  end
  if x.head === :call
    return Expr(:call, x.args[1], Any[_withoutFixed(s, defs, y, points, scope, conditions, reached) for y in @view x.args[2:end]]...)
  elseif x.head === :if || x.head === :elseif
    local fixedCondition::Bool = _fixedClass(s, x.args[1], points).fixed
    local parts::Vector{Any} = Vector{Any}(undef, length(x.args))
    parts[1] = _withoutFixed(s, defs, x.args[1], points, scope, conditions, reached)
    for k::Int in 2:length(x.args)
      #= the branch's condition for the branch alone =#
      push!(conditions, (x.args[1], k == 2))
      parts[k] = _withoutFixed(s, defs, x.args[k], points, scope, conditions, reached && fixedCondition)
      pop!(conditions)
    end
    return Expr(x.head, parts...)
  elseif x.head === :&& || x.head === :||
    return Expr(x.head, _withoutFixed(s, defs, x.args[1], points, scope, conditions, reached),
                Any[_withoutFixed(s, defs, y, points, scope, conditions, false) for y in @view x.args[2:end]]...)
  elseif x.head === :block
    return Expr(:block, Any[_withoutFixed(s, defs, y, points, scope, conditions, reached) for y in x.args]...)
  end
  return x
end

"The range `lo:hi` of the literal loop `x` (`for c in lo:hi`): (whether it is one, its counter, lo, its length)."
function _literalLoop(x::Expr)::Tuple{Bool, Symbol, Int, Int}
  local no::Tuple{Bool, Symbol, Int, Int} = (false, :none, 0, 0)
  local spec::Any = x.args[1]
  (spec isa Expr && spec.head === :(=) && spec.args[1] isa Symbol) || return no
  local range::Any = spec.args[2]
  (range isa Expr && range.head === :call && length(range.args) == 3 && range.args[1] === :(:) &&
   range.args[2] isa Int && range.args[3] isa Int) || return no
  return (true, spec.args[1], range.args[2], max(0, range.args[3] - range.args[2] + 1))
end

"The index slot the statement `x` declares (`local s1 = table[1, _c]`): (whether it does, its name, its values)."
function _slotValues(@nospecialize(x::Any), points::LoopPoints)::Tuple{Bool, Symbol, Vector{Int}}
  local def::Any = x isa Expr && x.head === :local ? x.args[1] : nothing
  (def isa Expr && def.head === :(=) && def.args[1] isa Symbol) || return (false, :none, Int[])
  local (known::Bool, values::Vector{Int}) = _indexValues(def.args[2], points)
  return (known, def.args[1], values)
end

"""
What the statements `stmts` write onto `s`: each element of a statement in loops over literal ranges, another statement's by
`_stateWrites!`. False where that is not known.
"""
function _blockWrites!(s::FixedSearch, stmts::Vector{Any}, points::LoopPoints)::Bool
  local here::LoopPoints = LoopPoints(points.loops, copy(points.values), points.n)
  for st in stmts
    st isa Expr || continue
    if st.head === :let && _isOneColumn(st)
      _blockWrites!(s, _statementsOf(st.args[2]), here) || return false
      continue
    elseif st.head === :block
      _blockWrites!(s, st.args, here) || return false
      continue
    elseif st.head === :for
      local (literal::Bool, counter::Symbol, from::Int, length::Int) = _literalLoop(st)
      if literal && length * here.n <= FIXED_POINTS
        _blockWrites!(s, _statementsOf(st.args[2]), _innerPoints(here, counter, from, length)) || return false
        continue
      end
    elseif st.head === :local
      local (slot::Bool, name::Symbol, values::Vector{Int}) = _slotValues(st, here)
      slot && (here.values[name] = values; continue)
    elseif st.head === :(=) && st.args[1] isa Expr && (st.args[1]::Expr).head === :ref
      local target::Expr = st.args[1]
      local buffer::Symbol = _bufferOf(target.args[1])
      if buffer !== :none && Base.length(target.args) == 2
        local (known::Bool, at::Vector{Int}) = _indexValues(target.args[2], here)
        if known
          foreach(k::Int -> (s.writes[(buffer, k)] = get(s.writes, (buffer, k), 0) + 1), at)
          continue
        end
      end
    end
    local writes::Vector{StateRead} = StateRead[]
    _stateWrites!(writes, st, s.pure)
    for (buffer::Symbol, k::Int) in writes
      buffer === :all && return false
      #= more than once: by a statement that is not looked into =#
      k == 0 ? push!(s.whole, buffer) : (s.writes[(buffer, k)] = get(s.writes, (buffer, k), 0) + 2)
    end
  end
  return true
end

"The statements of a body (a block's, or the one)."
_statementsOf(@nospecialize(x::Any))::Vector{Any} = x isa Expr && x.head === :block ? x.args : Any[x]

"""
    _separateFixed!(s, stmts, points, scope) -> (fixed, rest)

The statements `stmts` in the loops of `points` in two: `fixed`, the definitions of their fixed parts and the assignments whose
values are fixed, to run once per solve; `rest`, the statements with those parts by their places.
"""
function _separateFixed!(s::FixedSearch, stmts::Vector{Any}, points::LoopPoints, scope::Int)::Tuple{Vector{Any}, Vector{Any}}
  local here::LoopPoints = LoopPoints(points.loops, copy(points.values), points.n)
  local fixed::Vector{Any} = Any[]
  local rest::Vector{Any} = sizehint!(Any[], length(stmts))
  for st in stmts
    if st isa Expr && (st.head === :block || _isOneColumn(st))
      local isLet::Bool = st.head === :let
      local inner::Vector{Any} = _statementsOf(isLet ? st.args[2] : st)
      #= with index slots of its own: the same code is another part than outside =#
      local ownSlots::Bool = any(x::Any -> x isa Expr && x.head === :local, inner)
      ownSlots && (s.scopes += 1)
      local (f::Vector{Any}, r::Vector{Any}) = _separateFixed!(s, inner, here, ownSlots ? s.scopes : scope)
      _hasWork(f) && push!(fixed, isLet ? Expr(:let, Expr(:block), Expr(:block, f...)) : Expr(:block, f...))
      _hasWork(r) && push!(rest, isLet ? Expr(:let, Expr(:block), Expr(:block, r...)) : Expr(:block, r...))
    elseif st isa Expr && st.head === :for
      local (literal::Bool, counter::Symbol, from::Int, length::Int) = _literalLoop(st)
      if literal && length * here.n <= FIXED_POINTS
        s.scopes += 1
        local (once::Vector{Any}, each::Vector{Any}) =
          _separateFixed!(s, _statementsOf(st.args[2]), _innerPoints(here, counter, from, length), s.scopes)
        _hasWork(once) && push!(fixed, Expr(:for, st.args[1], Expr(:block, once...)))
        _hasWork(each) && push!(rest, Expr(:for, st.args[1], Expr(:block, each...)))
      else
        push!(rest, st)
      end
    elseif st isa Expr && st.head === :local
      local (slot::Bool, name::Symbol, values::Vector{Int}) = _slotValues(st, here)
      slot && (here.values[name] = values; push!(fixed, st))
      push!(rest, st)
    elseif st isa Expr && st.head === :loopinfo
      push!(fixed, st); push!(rest, st)
    elseif st isa Expr && st.head === :(=) && st.args[1] isa Expr && (st.args[1]::Expr).head === :ref
      _separateAssignment!(s, fixed, rest, st, here, scope)
    else
      push!(rest, st)
    end
  end
  return (_withUsedSlots(fixed, here), _withUsedSlots(rest, here))
end

"Whether `stmts` do anything but declare index slots."
_hasWork(stmts::Vector{Any})::Bool = any(x::Any -> x isa Expr && x.head !== :local && x.head !== :loopinfo, stmts)

"The statements `stmts` without the index slots of `points` (`local s1 = ...`) that none of them reads."
function _withUsedSlots(stmts::Vector{Any}, points::LoopPoints)::Vector{Any}
  local read::Set{Symbol} = Set{Symbol}()
  local out::Vector{Any} = Vector{Any}(undef, length(stmts))
  #= filled from the end: `at` is the first place taken =#
  local at::Int = length(stmts) + 1
  for st in Iterators.reverse(stmts)
    if first(_slotValues(st, points))
      _localName(st) in read || continue
      _symbolsIn!(read, st.args[1].args[2])
    else
      _symbolsIn!(read, st)
    end
    at -= 1
    out[at] = st
  end
  return deleteat!(out, 1:(at - 1))
end

"An assignment to an element of a block in its two parts (`_separateFixed!`)."
function _separateAssignment!(s::FixedSearch, fixed::Vector{Any}, rest::Vector{Any}, st::Expr, points::LoopPoints,
                              scope::Int)::Nothing
  empty!(s.classes)
  local target::Expr = st.args[1]
  local class::FixedClass = _fixedClass(s, st.args[2], points)
  if class.fixed
    local buffer::Symbol = _bufferOf(target.args[1])
    local (known::Bool, at::Vector{Int}) = _indexValues(target.args[2], points)
    #= an unknown written here alone: fixed for the statements after this one =#
    if known && buffer in (:a, :du) && !(buffer in s.whole) && allunique(at) &&
       all(k::Int -> get(s.writes, (buffer, k), 0) == 1 && !((buffer, k) in s.early), at)
      foreach(k::Int -> delete!(s.writes, (buffer, k)), at)
      s.saved += points.n * (class.cost + 1)
      push!(fixed, st)
      return nothing
    end
  end
  push!(rest, Expr(:(=), target, _withoutFixed(s, fixed, st.args[2], points, scope, PartCondition[], true)))
  return nothing
end

"""
    _hoistFixed(stmts, unknowns, parameters, pure, realOutputs, sizes) -> (fixed, rest, size)

The statements of a torn block's residual function in two (`_separateFixed!`): `fixed`, run once per solve
(`BLOCK_k_fixed!`), and `rest`, run in each evaluation, with the number of elements of `FIXED_PARTS` they share. `unknowns`: the
elements the iteration variables are placed at (by the first statement, over `_j`). `parameters`: the parameter
locals, each a Float64 (`:real`), an Integer or Boolean (`:other`) or an array (`:array`); `pure`: the functions whose calls have no effect, `realOutputs`: of the model's
functions, which outputs are one Real; `sizes`: the lengths of the buffers `a`, `u` and `du`. No fixed statements where the block writes elements that are not known or they save less than
`FIXED_BLOCK_COST` operations.
"""
function _hoistFixed(stmts::Vector{Any}, unknowns::Vector{StateRead}, parameters::Dict{Symbol, Symbol}, pure::Set{Symbol},
                     realOutputs::Dict{Symbol, Vector{Bool}}, sizes::Dict{Symbol, Int})::Tuple{Vector{Any}, Vector{Any}, Int}
  local none::Tuple{Vector{Any}, Vector{Any}, Int} = (Any[], stmts, 0)
  local placing::Any = isempty(stmts) ? nothing : first(stmts)
  (placing isa Expr && placing.head === :for && _literalLoop(placing)[2] === :_j) || return none
  local s::FixedSearch = FixedSearch(Dict{StateRead, Int}(k => 2 for k in unknowns), Set{Symbol}(), Set{StateRead}(), parameters, pure, realOutputs, sizes,
                                     IdDict{Expr, FixedClass}(), Dict{Tuple{Int, Expr}, Expr}(), 0, 0, 0)
  local others::Vector{Any} = stmts[2:end]
  _blockWrites!(s, others, LoopPoints()) || return none
  local (fixed::Vector{Any}, rest::Vector{Any}) = _separateFixed!(s, others, LoopPoints(), 0)
  s.saved >= FIXED_BLOCK_COST || return none
  return (fixed, Any[placing; rest], s.size)
end
