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

#= Author: John Tinnerholm

   An array model's cold functions (equations!: the results, the events, the start) run without being compiled: their statements as a
   tape of operations on Float64 registers (`ColdTape`), interpreted by one method that the package image holds compiled. The kept code of
   the function is the source; a statement the tape has no operations for (a Modelica function's call, a loop's solve, an Integer's
   arithmetic beyond sums and products) goes with its neighbors into a small function of the model's own, compiled as before.
   The operations are the functions the compiled code calls, in its order: the same bits. =#

"The operations of a `ColdTape`."
@enum TapeOp::UInt8 T_LOAD T_LOADC T_STORE T_STOREC T_MOVE T_ADD T_SUB T_MUL T_DIV T_NEG T_POW T_POWI T_LT T_LE T_EQ T_NE T_NOT T_JUMP T_JUMPF T_LOOP T_NEXT T_REL T_TIMEREL T_ROUND T_INT T_MIN T_MAX T_ATAN2 T_MATH T_LOADB T_STOREB T_FUNCTION T_ELEMENT T_CALL T_OWN

"The functions of one argument an operation `T_MATH` calls, by its number."
const TAPE_MATH = Function[sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, exp, log, log10, sqrt, abs, sign, floor, ceil]
const TAPE_MATH_NUMBER = Dict{Symbol, Int}(nameof(f) => k for (k, f) in enumerate(TAPE_MATH))

"The buffers a tape reads and writes, by number."
const TAPE_BUFFERS = Dict{Any, Int}(:a => 1, :u => 2, :du => 3, :values => 4, :d => 5, :dpre => 6, :aleft => 7, :upre => 8, :homotopy => 9)

"One operation: the register it writes, the ones it reads; a place's or a relation's number, a jump's target."
struct TapeInstruction
  op::TapeOp
  d::Int32
  x::Int32
  y::Int32
end

"An element of a buffer: its place, and what the counters of the loops around add to it."
struct TapePlace
  buffer::Int32
  base::Int32
  s1::Int32
  s2::Int32
  s3::Int32
end

"""
A statement that calls a function of the package (`blockSolve!`, `loopFamilySolve!`, `_aliasValues!`) on the model's constants: the arguments,
those of the run by their names (`TapeArgument`). `initial`: the call in its place while the initial system holds the loop (`p.pass.on`).
"""
struct TapeCall
  f::Function
  arguments::Vector{Any}
  initial::Union{Nothing, TapeCall}
end

"An argument of a `TapeCall` the run gives: `:du`, `:a`, `:u`, `:p`, `:t`, `:z`, `:mode`, `:fire`, `:values`, `:pass`, or the block `k` (`:block`)."
struct TapeArgument
  name::Symbol
  k::Int
end

"The registers and buffers of a running tape, of the problem's parameters (`ArrayRuntimeState.tapes`)."
struct TapeScratch
  registers::Vector{Float64}
  buffers::Vector{Vector{Float64}}
  objects::Vector{Any}   #= the functions' results that are no scalars =#
end
TapeScratch() = TapeScratch(Float64[], Vector{Vector{Float64}}(undef, 9), Any[])

"""
The call of a function of the model (`T_FUNCTION`): of each argument its register and type (`:F`, `:I`, `:B`); a result kept as it is by its
number (`:O`); a vector of the registers given (`:V`); a constant of the model's module (an external object, `:C`).
"""
struct TapeFunction
  f::Function
  arguments::Vector{Tuple{Int32, Symbol, Any}}
end

"A cold function's statements as operations, with the calls and functions they name, the constants in their registers."
struct ColdTape
  code::Vector{TapeInstruction}
  places::Vector{TapePlace}
  registers::Vector{Float64}
  calls::Vector{TapeCall}
  own::Vector{Function}
  functions::Vector{TapeFunction}
  objects::Int
  executed::Int   #= the operations of one run, about (`executedOperations`) =#
  taking::Threads.SpinLock   #= held while a run takes or gives back its registers (`ArrayRuntimeState.tapes`) =#
end

"What the tape has no operation for."
struct NoTape <: Exception
  what::String
end

"A loop whose counter picks an entry of a table: written out."
struct WriteOut <: Exception
  counter::Symbol
end

"The making of a tape: its parts, the registers of the constants and the locals, the counters' levels, the indices' known symbols."
mutable struct TapeMaker
  code::Vector{TapeInstruction}
  places::Vector{TapePlace}
  constants::Dict{UInt64, Int32}
  registers::Vector{Float64}
  locals::Dict{Symbol, Tuple{Int32, Symbol}}
  levels::Vector{Symbol}
  indices::Dict{Symbol, AffineForm}
  parameters::Dict{Symbol, Any}
  free::Vector{Int32}
  functions::Vector{TapeFunction}
  objects::Vector{Any}   #= the types of the functions' results kept as they are (`:O`), by number =#
  constantOf::Function   #= a constant of the model's module by its symbol; `nothing` without one =#
end
TapeMaker(parameters::Dict{Symbol, Any}, @nospecialize(constantOf::Function)) =
  TapeMaker(TapeInstruction[], TapePlace[], Dict{UInt64, Int32}(), Float64[], Dict{Symbol, Tuple{Int32, Symbol}}(), Symbol[],
            Dict{Symbol, AffineForm}(), parameters, Int32[], TapeFunction[], Any[], constantOf)

emit!(m::TapeMaker, op::TapeOp, d = 0, x = 0, y = 0)::Int = (push!(m.code, TapeInstruction(op, d, x, y)); length(m.code))

"A register for a value, free ones first."
register!(m::TapeMaker)::Int32 = isempty(m.free) ? (push!(m.registers, 0.0); Int32(length(m.registers))) : pop!(m.free)

"The register that holds the constant `v`, by its bits (0.0 and -0.0 are two)."
constant!(m::TapeMaker, v::Float64)::Int32 =
  get!(() -> (push!(m.registers, v); Int32(length(m.registers))), m.constants, reinterpret(UInt64, v))

"The integer code `x` of an index as an affine form of the counters."
function tapeIndex(m::TapeMaker, @nospecialize(x::Any))::AffineForm
  x isa Int && return AffineForm(x, Pair{Symbol, Int}[])
  if x isa Symbol
    local known::Union{Nothing, AffineForm} = get(m.indices, x, nothing)
    known === nothing || return known
    x in m.levels && return AffineForm(0, Pair{Symbol, Int}[x => 1])
    throw(NoTape("the subscript $(x)"))
  end
  x isa Expr || throw(NoTape("a subscript"))
  if x.head === :ref
    local table::Any = x.args[1]
    table isa Array{Int} || (table = tableOf(table))
    local at::Vector{Int} = Int[]
    for y in @view x.args[2:end]
      local f::AffineForm = tapeIndex(m, y)
      for (s, k) in f.terms
        k == 0 || throw(WriteOut(s))
      end
      push!(at, f.constant)
    end
    return AffineForm(table[at...], Pair{Symbol, Int}[])
  end
  _isIndexArithmetic(x) || throw(NoTape("a subscript $(x.head)"))
  local forms::Vector{AffineForm} = AffineForm[tapeIndex(m, y) for y in @view x.args[2:end]]
  if x.args[1] === :*
    local product::AffineForm = AffineForm(1, Pair{Symbol, Int}[])
    for f in forms
      isempty(f.terms) || isempty(product.terms) || throw(NoTape("a product of counters"))
      product = isempty(f.terms) ? AffineForm(product.constant * f.constant, Pair{Symbol, Int}[s => k * f.constant for (s, k) in product.terms]) :
                AffineForm(product.constant * f.constant, Pair{Symbol, Int}[s => k * product.constant for (s, k) in f.terms])
    end
    return product
  end
  local sum::AffineForm = forms[1]
  x.args[1] === :- && length(forms) == 1 && return _addForm(AffineForm(0, Pair{Symbol, Int}[]), sum, -1)
  for f in @view forms[2:end]
    sum = _addForm(sum, f, x.args[1] === :- ? -1 : 1)
  end
  return sum
end

"A table of integers written as an array literal."
function tableOf(@nospecialize(x::Any))::Array{Int}
  x isa Expr && x.head === :vect && all(y -> y isa Int, x.args) && return Int[y for y in x.args]
  throw(NoTape("a subscripted $(x isa Expr ? x.head : x)"))
end

"The place's number of the element `x[index]` of a buffer."
function place!(m::TapeMaker, x::Expr)::Tuple{Int, Bool}
  local b::Any = x.args[1]
  local buffer::Int = b isa Symbol ? get(TAPE_BUFFERS, b, 0) :
    b isa Expr && b.head === :. && b.args[1] === :p && b.args[2] isa QuoteNode ? get(TAPE_BUFFERS, b.args[2].value, 0) : 0
  (buffer == 0 || length(x.args) != 2) && throw(NoTape("an element of $(b)"))
  local f::AffineForm = tapeIndex(m, x.args[2])
  local s::Vector{Int} = zeros(Int, 3)
  for (c, k) in f.terms
    k == 0 && continue
    s[findfirst(==(c), m.levels)::Int] += k
  end
  push!(m.places, TapePlace(buffer, f.constant, s[1], s[2], s[3]))
  return (length(m.places), any(!=(0), s))
end

"The number of the Boolean buffer `x` is an element of: 1 `p.wnew`, 2 `p.sampleActive`, 3 `p.wcond`; 0 for another."
function _flagBuffer(x::Expr)::Int
  local b::Any = x.args[1]
  (b isa Expr && b.head === :. && b.args[1] === :p && b.args[2] isa QuoteNode && length(x.args) == 2) || return 0
  return b.args[2].value === :wnew ? 1 : b.args[2].value === :sampleActive ? 2 : b.args[2].value === :wcond ? 3 : 0
end

"The element's number of a Boolean buffer; one that moves with a counter: the loop written out."
function flagPlace(m::TapeMaker, x::Expr)::Int
  local f::AffineForm = tapeIndex(m, x.args[2])
  for (s, k) in f.terms
    k == 0 || throw(WriteOut(s))
  end
  return f.constant
end

"The register is given back where it holds a value in between: no constant, no local."
release!(m::TapeMaker, r::Int32, own::Bool)::Nothing = (own && push!(m.free, r); nothing)

"""
    value!(m, x) -> (register, type, own)

The code of the expression `x` on the tape: the register of its value; `:F` a Float64, `:I` an Integer (kept as the Float64 it is),
`:B` a Boolean (1.0 or 0.0), `:U` a number that is a Float64 or an Integer as it comes (0 of an Integer has no sign: no minus and no
product with another such number on the tape); whether the register is its own.
"""
function value!(m::TapeMaker, @nospecialize(x::Any))::Tuple{Int32, Symbol, Bool}
  x isa Float64 && return (constant!(m, x), :F, false)
  x isa Int && return (constant!(m, Float64(x)), :I, false)
  x isa Bool && return (constant!(m, Float64(x)), :B, false)
  if x isa Symbol
    local known::Union{Nothing, Tuple{Int32, Symbol}} = get(m.locals, x, nothing)
    if known !== nothing
      local (slot::Int32, type::Symbol) = known
      if type === :O
        local kind::Symbol = _kindOf(m.objects[slot])
        kind === :O && throw(NoTape("a result that is no number"))
        local whole::Int32 = register!(m)
        emit!(m, T_ELEMENT, whole, slot, 0)
        return (whole, kind, true)
      end
      return (slot, type, false)
    end
    x === :t && return (Int32(1), :F, false)
    haskey(m.parameters, x) && return value!(m, m.parameters[x])
    throw(NoTape("$(x)"))
  end
  x isa Expr || throw(NoTape("a $(typeof(x))"))
  if x.head === :ref
    if x.args[1] isa Symbol && haskey(m.locals, x.args[1]) && m.locals[x.args[1]][2] === :O && length(x.args) == 2 && x.args[2] isa Int
      local e::Int32 = register!(m)
      emit!(m, T_ELEMENT, e, m.locals[x.args[1]][1], x.args[2])
      return (e, _elementKind(m.objects[m.locals[x.args[1]][1]], x.args[2]), true)
    end
    if _isModelFunction(m, x.args[1]) && length(x.args) == 2 && x.args[2] isa Int
      push!(m.objects, Any)
      local number::Int = length(m.objects)
      m.objects[number] = function!(m, x.args[1], number, true)
      local ef::Int32 = register!(m)
      emit!(m, T_ELEMENT, ef, number, x.args[2])
      return (ef, _elementKind(m.objects[number], x.args[2]), true)
    end
    local flags::Int = _flagBuffer(x)
    if flags != 0
      local b::Int32 = register!(m)
      emit!(m, T_LOADB, b, flags, flagPlace(m, x))
      return (b, :B, true)
    end
    local (k::Int, moves::Bool) = place!(m, x)
    local r::Int32 = register!(m)
    emit!(m, moves ? T_LOADC : T_LOAD, r, k)
    return (r, :F, true)
  elseif x.head === :block
    #= the value of the last; the others for what they do (a relation's crossing function) =#
    local rest::Vector{Any} = Any[y for y in x.args if !(y isa LineNumberNode)]
    isempty(rest) && throw(NoTape("an empty block"))
    for y in @view rest[1:(end - 1)]
      if y isa Expr && y.head in (:local, :(=))
        statement!(m, y)
      else
        local before::Tuple{Int32, Symbol, Bool} = value!(m, y)
        release!(m, before[1], before[3])
      end
    end
    return value!(m, rest[end])
  elseif x.head === :let
    local outer::Dict{Symbol, Tuple{Int32, Symbol}} = copy(m.locals)
    foreach(y -> letBinding!(m, y), x.args[1] isa Expr && x.args[1].head === :block ? x.args[1].args : Any[x.args[1]])
    local inner::Tuple{Int32, Symbol, Bool} = value!(m, x.args[2])
    local kept::Int32 = register!(m)
    emit!(m, T_MOVE, kept, inner[1]); release!(m, inner[1], inner[3])
    m.locals = outer
    return (kept, inner[2], true)
  elseif x.head === :if || x.head === :&& || x.head === :||
    return branch!(m, x)
  elseif x.head === :call
    return call!(m, x)
  end
  throw(NoTape("$(x.head)"))
end

"The binding `x = value` of a `let` as a local."
function letBinding!(m::TapeMaker, @nospecialize(x::Any))::Nothing
  x isa LineNumberNode && return nothing
  (x isa Expr && x.head === :(=) && x.args[1] isa Symbol) || throw(NoTape("a let's binding"))
  local v::Tuple{Int32, Symbol, Bool} = value!(m, x.args[2])
  local r::Int32 = register!(m)
  emit!(m, T_MOVE, r, v[1]); release!(m, v[1], v[3])
  m.locals[x.args[1]] = (r, v[2])
  return nothing
end

"An if-expression, `&&` or `||`: the operands evaluated where they are reached."
function branch!(m::TapeMaker, x::Expr)::Tuple{Int32, Symbol, Bool}
  x.head === :if && length(x.args) != 3 && throw(NoTape("an if without else"))
  local (c::Int32, ct::Symbol, own::Bool) = value!(m, x.args[1])
  ct === :B || throw(NoTape("a condition"))
  local out::Int32 = register!(m)
  if x.head !== :if
    emit!(m, T_MOVE, out, c); release!(m, c, own)
    x.head === :|| && emit!(m, T_NOT, out, out)
    local skip::Int = emit!(m, T_JUMPF, 0, out)
    local (b::Int32, bt::Symbol, bown::Bool) = value!(m, x.args[2])
    bt === :B || throw(NoTape("an operand of $(x.head)"))
    emit!(m, T_MOVE, out, b); release!(m, b, bown)
    if x.head === :||
      #= reached with !x true: the value is the second operand's; skipped: true =#
      local over::Int = emit!(m, T_JUMP)
      m.code[skip] = TapeInstruction(T_JUMPF, length(m.code) + 1, out, 0)
      emit!(m, T_NOT, out, out)
      m.code[over] = TapeInstruction(T_JUMP, length(m.code) + 1, 0, 0)
    else
      m.code[skip] = TapeInstruction(T_JUMPF, length(m.code) + 1, out, 0)
    end
    return (out, :B, true)
  end
  local toElse::Int = emit!(m, T_JUMPF, 0, c); release!(m, c, own)
  local (v::Int32, vt::Symbol, vown::Bool) = value!(m, x.args[2])
  emit!(m, T_MOVE, out, v); release!(m, v, vown)
  local toEnd::Int = emit!(m, T_JUMP)
  m.code[toElse] = TapeInstruction(T_JUMPF, length(m.code) + 1, m.code[toElse].x, 0)
  local (w::Int32, wt::Symbol, wown::Bool) = value!(m, x.args[3])
  emit!(m, T_MOVE, out, w); release!(m, w, wown)
  m.code[toEnd] = TapeInstruction(T_JUMP, length(m.code) + 1, 0, 0)
  #= branches of two types: a Float64 where one is; an Integer read as the Float64 it is =#
  (vt === wt || (vt !== :B && wt !== :B)) || throw(NoTape("branches of two types"))
  return (out, vt === wt ? vt : :U, true)
end

"The relation operators by number."
const TAPE_RELATIONS = Dict{Any, Int}(:< => 1, :<= => 2, :> => 3, :>= => 4, (<) => 1, (<=) => 2, (>) => 3, (>=) => 4)

function binary!(m::TapeMaker, op::TapeOp, x::Tuple{Int32, Symbol, Bool}, y::Tuple{Int32, Symbol, Bool}, type::Symbol)::Tuple{Int32, Symbol, Bool}
  release!(m, x[1], x[3]); release!(m, y[1], y[3])
  local r::Int32 = register!(m)
  emit!(m, op, r, x[1], y[1])
  type === :I && emit!(m, T_INT, r, r)
  return (r, type, true)
end

function call!(m::TapeMaker, x::Expr)::Tuple{Int32, Symbol, Bool}
  local f::Any = x.args[1]
  local args = @view x.args[2:end]
  if f in (:+, :*, :-, :/) && length(args) >= 2 && (length(args) == 2 || f in (:+, :*))
    local op::TapeOp = f === :+ ? T_ADD : f === :* ? T_MUL : f === :- ? T_SUB : T_DIV
    local acc::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    for y in @view args[2:end]
      local v::Tuple{Int32, Symbol, Bool} = value!(m, y)
      (acc[2] === :B || v[2] === :B) && throw(NoTape("arithmetic of a Boolean"))
      (f === :* && (acc[2] === :U || v[2] === :U) && acc[2] !== :F && v[2] !== :F) && throw(NoTape("a product of numbers of unknown type"))
      acc = binary!(m, op, acc, v, acc[2] === :I && v[2] === :I && f !== :/ ? :I :
                    f === :/ || acc[2] === :F || v[2] === :F ? :F : :U)
    end
    return acc
  elseif f === :- && length(args) == 1
    local n::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    n[2] in (:B, :U) && throw(NoTape("minus a Boolean or a number of unknown type"))
    release!(m, n[1], n[3])
    local r::Int32 = register!(m)
    emit!(m, T_NEG, r, n[1])
    n[2] === :I && emit!(m, T_INT, r, r)
    return (r, n[2], true)
  elseif f === :^ && length(args) == 2
    local b::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    b[2] === :F || throw(NoTape("a power of an Integer"))
    if args[2] isa Int
      return binary!(m, T_POWI, b, value!(m, args[2]), :F)
    end
    local e::Tuple{Int32, Symbol, Bool} = value!(m, args[2])
    e[2] === :F || throw(NoTape("an exponent"))
    return binary!(m, T_POW, b, e, :F)
  elseif haskey(TAPE_RELATIONS, f) || f in (:(==), :(!=))
    length(args) == 2 || throw(NoTape("a comparison"))
    local p::Tuple{Int32, Symbol, Bool} = value!(m, args[1]); local q::Tuple{Int32, Symbol, Bool} = value!(m, args[2])
    f in (:>, :>=, >, >=) && return binary!(m, f in (:>, >) ? T_LT : T_LE, q, p, :B)
    return binary!(m, f in (:<, <) ? T_LT : f in (:<=, <=) ? T_LE : f === :(==) ? T_EQ : T_NE, p, q, :B)
  elseif f === :! && length(args) == 1
    local b1::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    b1[2] === :B || throw(NoTape("not of a value"))
    release!(m, b1[1], b1[3])
    local rn::Int32 = register!(m)
    emit!(m, T_NOT, rn, b1[1])
    return (rn, :B, true)
  elseif f isa Symbol && haskey(TAPE_MATH_NUMBER, f) && length(args) == 1
    local g::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    g[2] === :F || throw(NoTape("$(f) of an Integer"))
    release!(m, g[1], g[3])
    local rm::Int32 = register!(m)
    emit!(m, T_MATH, rm, g[1], TAPE_MATH_NUMBER[f])
    return (rm, :F, true)
  elseif f in (:max, :min, :atan) && length(args) == 2
    local u1::Tuple{Int32, Symbol, Bool} = value!(m, args[1]); local u2::Tuple{Int32, Symbol, Bool} = value!(m, args[2])
    (u1[2] === :F && u2[2] === :F) || throw(NoTape("$(f) of an Integer"))
    return binary!(m, f === :max ? T_MAX : f === :min ? T_MIN : T_ATAN2, u1, u2, :F)
  elseif f in (:Float64, :float) && length(args) == 1
    local h::Tuple{Int32, Symbol, Bool} = value!(m, args[1])
    f === :float && h[2] === :B && throw(NoTape("float of a Boolean"))
    return (h[1], :F, h[3])
  elseif f === :round && length(args) == 2 && args[1] === :Int
    local w::Tuple{Int32, Symbol, Bool} = value!(m, args[2])
    w[2] === :B && throw(NoTape("round of a Boolean"))
    release!(m, w[1], w[3])
    local ri::Int32 = register!(m)
    emit!(m, T_ROUND, ri, w[1])
    return (ri, :I, true)
  elseif (f === _rel || f === _timeRel) && length(args) == 7 && args[1] === :z && args[2] === :p && args[3] === :mode && haskey(TAPE_RELATIONS, args[7])
    local slot::AffineForm = tapeIndex(m, args[4])
    isempty(slot.terms) || throw(WriteOut(first(slot.terms[1])))
    local x1::Tuple{Int32, Symbol, Bool} = value!(m, args[5]); local x2::Tuple{Int32, Symbol, Bool} = value!(m, args[6])
    (x1[2] === :B || x2[2] === :B) && throw(NoTape("a relation of Booleans"))
    push!(m.places, TapePlace(TAPE_RELATIONS[args[7]], slot.constant, 0, 0, 0))
    release!(m, x1[1], x1[3]); release!(m, x2[1], x2[3])
    local rr::Int32 = register!(m)
    #= the relation's number and operator in the operation after it =#
    emit!(m, f === _rel ? T_REL : T_TIMEREL, rr, x1[1], x2[1])
    emit!(m, T_OWN, 0, length(m.places))
    return (rr, :B, true)
  end
  _isModelFunction(m, x) || throw(NoTape("a call of $(f)"))
  local out::Int32 = register!(m)
  local made::Any = function!(m, x, out, false)
  _kindOf(made) === :O && throw(NoTape("a result that is no number"))
  return (out, _kindOf(made), true)
end

"The type of a value of the Julia type `T` on the tape: `:F`, `:I`, `:B`, `:U` for a number not known better, `:O` for another."
_kindOf(@nospecialize(T::Any))::Symbol = T === Float64 ? :F : T === Int ? :I : T === Bool ? :B : T isa Type && T <: Union{Float64, Int} ? :U : :O

"`_kindOf` the element `k` of a value of the type `T`."
function _elementKind(@nospecialize(T::Any), k::Int)::Symbol
  local E::Any = T isa DataType && T <: Tuple ? (k <= fieldcount(T) ? fieldtype(T, k) : Any) : T isa Type && T <: AbstractArray ? eltype(T) : Any
  _kindOf(E) === :O && throw(NoTape("an element that is no number"))
  return _kindOf(E)
end

"Whether `x` is a call of a function of the model."
_isModelFunction(m::TapeMaker, @nospecialize(x::Any))::Bool =
  x isa Expr && x.head === :call && x.args[1] isa Symbol && !isdefined(Base, x.args[1]) && m.constantOf(x.args[1]) isa Function

const TAPE_TYPES = Dict{Symbol, DataType}(:F => Float64, :I => Int, :B => Bool)

"""
    function!(m, x, out, object) -> type

The call `x` of a function of the model onto the tape, its result to the register `out`, or kept as it is as the object `out`. The type
Julia infers for the result: the function runs on these types, so the inference is made once.
"""
function function!(m::TapeMaker, x::Expr, out::Integer, object::Bool)::Any
  local f::Function = m.constantOf(x.args[1])
  local arguments::Vector{Tuple{Int32, Symbol, Any}} = Vector{Tuple{Int32, Symbol, Any}}(undef, length(x.args) - 1)
  local types::Vector{Any} = Vector{Any}(undef, length(x.args) - 1)
  local given::Vector{Int32} = Int32[]
  for (k::Int, y::Any) in enumerate(@view x.args[2:end])
    if y isa Vector{Float64}
      arguments[k] = (Int32(0), :C, y)
      types[k] = Vector{Float64}
    elseif y isa Symbol && startswith(String(y), "OBJECT")
      arguments[k] = (Int32(0), :C, m.constantOf(y))
      types[k] = typeof(arguments[k][3])
    elseif y isa Symbol && haskey(m.locals, y) && m.locals[y][2] === :O
      arguments[k] = (m.locals[y][1], :O, nothing)
      types[k] = m.objects[m.locals[y][1]]
    elseif y isa Expr && y.head === :vect
      local registers::Vector{Int32} = Vector{Int32}(undef, length(y.args))
      for (j::Int, e::Any) in enumerate(y.args)
        local ev::Tuple{Int32, Symbol, Bool} = value!(m, e)
        ev[2] === :F || throw(NoTape("a vector of Integers"))
        registers[j] = ev[1]; ev[3] && push!(given, ev[1])
      end
      isempty(registers) && throw(NoTape("an empty vector"))
      arguments[k] = (Int32(0), :V, registers)
      types[k] = Vector{Float64}
    elseif _isModelFunction(m, y)
      #= its result as it is, a number or not =#
      push!(m.objects, Any)
      local number::Int = length(m.objects)
      m.objects[number] = function!(m, y, number, true)
      arguments[k] = (Int32(number), :O, nothing)
      types[k] = m.objects[number]
    else
      local v::Tuple{Int32, Symbol, Bool} = value!(m, y)
      v[2] === :U && throw(NoTape("an argument of unknown type"))
      arguments[k] = (v[1], v[2], nothing)
      types[k] = TAPE_TYPES[v[2]]
      v[3] && push!(given, v[1])
    end
  end
  append!(m.free, given)
  push!(m.functions, TapeFunction(f, arguments))
  emit!(m, T_FUNCTION, out, length(m.functions), object)
  return Base.invokelatest(Core.Compiler.return_type, f, Tuple{types...})
end

"The statement `x` onto the tape."
function statement!(m::TapeMaker, @nospecialize(x::Any))::Nothing
  x isa Expr || return nothing
  if x.head === :block
    foreach(y -> statement!(m, y), x.args)
  elseif x.head === :loopinfo
  elseif x.head === :let
    (x.args[1] isa Expr && isempty(x.args[1].args)) || throw(NoTape("a let"))
    scoped!(() -> statement!(m, x.args[2]), m)
  elseif x.head === :for
    loop!(m, x)
  elseif x.head === :local && length(x.args) == 1 && x.args[1] isa Expr && x.args[1].head === :(=)
    local target::Any = x.args[1].args[1]
    target isa Expr && target.head === :(::) && (target = target.args[1])
    target isa Symbol || throw(NoTape("a local"))
    if occursin(r"^s\d+$", String(target)) || target === :_col
      m.indices[target] = tapeIndex(m, x.args[1].args[2])
    elseif _isModelFunction(m, x.args[1].args[2])
      #= of whatever type: kept as it is, its elements read (`T_ELEMENT`) =#
      push!(m.objects, Any)
      local number::Int = length(m.objects)
      m.objects[number] = function!(m, x.args[1].args[2], number, true)
      m.locals[target] = (Int32(number), :O)
    else
      local v::Tuple{Int32, Symbol, Bool} = value!(m, x.args[1].args[2])
      local r::Int32 = register!(m)
      emit!(m, T_MOVE, r, v[1]); release!(m, v[1], v[3])
      m.locals[target] = (r, v[2])
    end
  elseif x.head === :(=) && x.args[1] isa Expr && x.args[1].head === :ref
    local w::Tuple{Int32, Symbol, Bool} = value!(m, x.args[2])
    local flags::Int = _flagBuffer(x.args[1])
    if flags != 0
      w[2] === :B || throw(NoTape("a condition of a number"))
      emit!(m, T_STOREB, w[1], flags, flagPlace(m, x.args[1])); release!(m, w[1], w[3])
      return nothing
    end
    local (k::Int, moves::Bool) = place!(m, x.args[1])
    emit!(m, moves ? T_STOREC : T_STORE, w[1], k); release!(m, w[1], w[3])
  else
    throw(NoTape("a statement $(x.head)"))
  end
  return nothing
end

"`f()` with the locals and index symbols it makes forgotten after it."
function scoped!(@nospecialize(f::Function), m::TapeMaker)::Nothing
  local (locals, indices) = (copy(m.locals), copy(m.indices))
  f()
  for (n, (r, type)) in m.locals
    #= an object's number (`:O`) is no register =#
    (haskey(locals, n) || type === :O) || push!(m.free, r)
  end
  m.locals = locals; m.indices = indices
  return nothing
end

"The most operations a loop written out may take."
const TAPE_WRITTEN_OUT = 20_000

function loop!(m::TapeMaker, x::Expr)::Nothing
  local (counter::Any, range::Any) = (x.args[1].args[1], x.args[1].args[2])
  (counter isa Symbol && range isa Expr && range.args[1] === :(:) && length(range.args) == 3) || throw(NoTape("a loop"))
  local lo::AffineForm = tapeIndex(m, range.args[2]); local hi::AffineForm = tapeIndex(m, range.args[3])
  (isempty(lo.terms) && isempty(hi.terms)) || throw(NoTape("a loop's range"))
  hi.constant < lo.constant && return nothing
  counter in m.levels && throw(NoTape("a counter twice"))
  local (nCode::Int, nPlaces::Int, free::Vector{Int32}, locals, indices) =
    (length(m.code), length(m.places), copy(m.free), copy(m.locals), copy(m.indices))
  if length(m.levels) < 3
    try
      push!(m.levels, counter)
      local begins::Int = emit!(m, T_LOOP, length(m.levels), lo.constant)
      scoped!(() -> statement!(m, x.args[2]), m)
      emit!(m, T_NEXT, length(m.levels), hi.constant, begins + 1)
      pop!(m.levels)
      return nothing
    catch err
      (err isa WriteOut && err.counter === counter) || (pop!(m.levels); rethrow())
      pop!(m.levels)
      resize!(m.code, nCode); resize!(m.places, nPlaces); m.free = free; m.locals = locals; m.indices = indices
    end
  end
  for k::Int in lo.constant:hi.constant
    scoped!(m) do
      m.indices[counter] = AffineForm(k, Pair{Symbol, Int}[])
      statement!(m, x.args[2])
    end
    length(m.code) - nCode > TAPE_WRITTEN_OUT && throw(NoTape("a long loop"))
  end
  return nothing
end

"The `TapeCall` of the statement `x`, its constants from `constantOf(symbol)`; `nothing` for another statement."
function tapeCall(@nospecialize(x::Any), @nospecialize(constantOf::Function))::Union{Nothing, TapeCall}
  x isa Expr || return nothing
  if x.head === :if && length(x.args) == 3 && x.args[1] == :(p.pass.on)
    local (initial, other) = (tapeCall(_only(x.args[2]), constantOf), tapeCall(_only(x.args[3]), constantOf))
    return initial === nothing || other === nothing ? nothing : TapeCall(other.f, other.arguments, initial)
  end
  (x.head === :call && x.args[1] isa Function) || return nothing
  local arguments::Vector{Any} = Vector{Any}(undef, length(x.args) - 1)
  for (k::Int, y::Any) in enumerate(@view x.args[2:end])
    #= the residuals of a model on Float64 vectors: of the type every model has =#
    y isa Expr && y.head === :if && y.args[1] isa Expr && y.args[1].args[1] === _erasedCall && (y = y.args[2])
    y isa Expr && y.head === :block && length(y.args) == 1 && (y = y.args[1])
    if y isa Symbol
      local given::Any = y in (:du, :a, :u, :p, :t, :z, :mode, :fire) ? TapeArgument(y, 0) : constantOf(y)
      given === nothing && return nothing
      arguments[k] = given
    elseif y isa Expr
      if y.head === :ref && y.args[1] == :(p.blocks) && y.args[2] isa Int
        arguments[k] = TapeArgument(:block, y.args[2])
      elseif y == :(p.values)
        arguments[k] = TapeArgument(:values, 0)
      elseif y == :(p.pass)
        arguments[k] = TapeArgument(:pass, 0)
      elseif y.head === :ref && y.args[1] === :BLOCK_RESIDUALS && y.args[2] isa Int
        constantOf(:BLOCK_RESIDUALS) === nothing && return nothing
        arguments[k] = constantOf(:BLOCK_RESIDUALS)[y.args[2]]
      elseif y.head === :vect && all(z -> z isa Int, y.args)
        arguments[k] = Int[z for z in y.args]
      else
        return nothing
      end
    else
      arguments[k] = y
    end
  end
  return TapeCall(x.args[1], arguments, nothing)
end

"The one statement of a block, or `x` itself."
function _only(@nospecialize(x::Any))::Any
  (x isa Expr && x.head === :block) || return x
  local rest::Vector{Any} = Any[y for y in x.args if !(y isa LineNumberNode)]
  return length(rest) == 1 ? rest[1] : x
end

"""
    coldTape(stmts, parameters, evaluateOwn, constantOf) -> ColdTape

The tape of the statements `stmts` of a cold function. `parameters`: the scalar parameter locals' definitions. `evaluateOwn(stmts)`: the
function `(du, a, u, p, t, z, mode, fire) -> fired` of statements the tape does not take; `constantOf(symbol)`: a constant of the model's
module, `nothing` for a symbol it has none of.
"""
function coldTape(stmts::Vector{Any}, parameters::Dict{Symbol, Any}, @nospecialize(evaluateOwn::Function),
                  @nospecialize(constantOf::Function))::ColdTape
  local n::Int = length(stmts)
  local calls::Vector{Union{Nothing, TapeCall}} = Union{Nothing, TapeCall}[tapeCall(s, constantOf) for s in stmts]
  #= which statements are the model's own: those the tape refuses, and all between a local's first and last mention where one of
     them is =#
  local own::BitVector = falses(n)
  local declared::Set{Symbol} = Set{Symbol}(_localName(s) for s in stmts if s isa Expr && s.head === :local)
  local mentioned::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for (k::Int, s::Any) in enumerate(stmts), name::Symbol in _symbolsIn!(Set{Symbol}(), s)
    name in declared && push!(get!(Vector{Int}, mentioned, name), k)
  end
  local m::TapeMaker = TapeMaker(parameters, constantOf)
  push!(m.registers, 0.0)   #= t =#
  #= each statement's operations made once, and put together after =#
  local made::Vector{Vector{TapeInstruction}} = fill(TapeInstruction[], n)   #= one empty vector, only replaced =#
  for (k::Int, s::Any) in enumerate(stmts)
    calls[k] === nothing || continue
    local (free::Vector{Int32}, locals, indices) = (copy(m.free), copy(m.locals), copy(m.indices))
    try
      statement!(m, s)
      made[k] = m.code
    catch err
      err isa Union{NoTape, WriteOut} || rethrow()
      own[k] = true
      m.free = free; m.locals = locals; m.indices = indices
      s isa Expr && s.head === :local && (m.locals[_localName(s)] = (Int32(1), :F))
      empty!(m.levels)
    end
    m.code = TapeInstruction[]
  end
  local changed::Bool = true
  while changed
    changed = false
    for ks::Vector{Int} in values(mentioned)
      (any(k -> own[k], ks) && !all(@view own[first(ks):last(ks)])) || continue
      own[first(ks):last(ks)] .= true
      changed = true
    end
  end
  local code::Vector{TapeInstruction} = TapeInstruction[]
  local taken::Vector{TapeCall} = TapeCall[]
  local functions::Vector{Function} = Function[]
  local k::Int = 1
  while k <= n
    if own[k]
      local last_::Int = something(findnext(!, own, k), n + 1) - 1
      push!(functions, evaluateOwn(stmts[k:last_]))
      push!(code, TapeInstruction(T_OWN, length(functions), 0, 0))
      k = last_ + 1
      continue
    elseif calls[k] !== nothing
      push!(taken, calls[k])
      push!(code, TapeInstruction(T_CALL, length(taken), 0, 0))
    else
      appendJumps!(code, made[k])
    end
    k += 1
  end
  return ColdTape(code, m.places, m.registers, taken, functions, m.functions, length(m.objects), executedOperations(code), Threads.SpinLock())
end

"""
The operations one run of `code` executes, about: the loops' bodies by their passes, both branches of an if, a function's or a solver's call
as some tens of operations.
"""
function executedOperations(code::Vector{TapeInstruction})::Int
  local (count::Int, times::Vector{Int}) = (0, Int[1])
  local ends::Dict{Int, Int} = Dict{Int, Int}(Int(i.y) => Int(i.x) for i in code if i.op === T_NEXT)   #= the body's first operation => the last count =#
  for (k::Int, i::TapeInstruction) in enumerate(code)
    if i.op === T_LOOP
      push!(times, times[end] * max(1, get(ends, k + 1, Int(i.x)) - Int(i.x) + 1))
    elseif i.op === T_NEXT
      count += times[end]; pop!(times)
      continue
    end
    count += times[end] * (i.op === T_FUNCTION ? 20 : i.op in (T_CALL, T_OWN) ? 50 : 1)
  end
  return count
end

"The operations `part` onto `code`, their jumps' targets moved."
function appendJumps!(code::Vector{TapeInstruction}, part::Vector{TapeInstruction})::Nothing
  local by::Int32 = length(code)
  for i::TapeInstruction in part
    push!(code, i.op === T_JUMP || i.op === T_JUMPF ? TapeInstruction(i.op, i.d + by, i.x, i.y) :
                i.op === T_NEXT ? TapeInstruction(i.op, i.d, i.x, i.y + by) : i)
  end
  return nothing
end

"The value of the argument `x` of a `TapeCall`."
function tapeArgument(@nospecialize(x::Any), du::Vector{Float64}, a::Vector{Float64}, u::Vector{Float64}, p::ArrayModelParameters, t::Float64,
                      z::CrossingOut, mode::Bool, fire::Bool)::Any
  x isa TapeArgument || return x
  local n::Symbol = x.name
  return n === :du ? du : n === :a ? a : n === :u ? u : n === :p ? p : n === :t ? t : n === :z ? z : n === :mode ? mode :
         n === :fire ? fire : n === :values ? p.values : n === :pass ? p.pass : p.blocks[x.k]
end

@noinline function _runCall(call::TapeCall, du, a, u, p, t, z, mode, fire)::Nothing
  p.pass.on && call.initial !== nothing && return _runCall(call.initial, du, a, u, p, t, z, mode, fire)
  call.f(Any[tapeArgument(x, du, a, u, p, t, z, mode, fire) for x in call.arguments]...)
  return nothing
end

"The statements of a cold function at (u, t) by its tape, as the compiled function runs them; whether an algorithm's when fired."
function runTape!(tape::ColdTape, du::Vector{Float64}, a::Vector{Float64}, u::Vector{Float64}, p::ArrayModelParameters, t::Float64,
                  z::CrossingOut, mode::Bool, fire::Bool)::Bool
  #= registers of the problem's, one set per tape that runs (a function of the model's own can run another) =#
  local free::Vector{Any} = p.state.tapes
  #= two threads can read one solution, whose points share the state =#
  local scratch::TapeScratch = lock(() -> isempty(free) ? TapeScratch() : pop!(free)::TapeScratch, tape.taking)
  copyto!(resize!(scratch.registers, length(tape.registers)), tape.registers)
  scratch.registers[1] = t
  resize!(scratch.objects, tape.objects)
  local buffers::Vector{Vector{Float64}} = scratch.buffers
  buffers[1] = a; buffers[2] = u; buffers[3] = du; buffers[4] = p.values
  buffers[5] = p.d; buffers[6] = p.dpre; buffers[7] = p.aleft; buffers[8] = p.upre; buffers[9] = p.homotopy
  try
    return _runTape!(tape, scratch.registers, scratch.objects, buffers, du, a, u, p, t, z, mode, fire)
  finally
    lock(() -> push!(free, scratch), tape.taking)
  end
end

function _runTape!(tape::ColdTape, r::Vector{Float64}, objects::Vector{Any}, buffers::Vector{Vector{Float64}}, du::Vector{Float64}, a::Vector{Float64},
                   u::Vector{Float64}, p::ArrayModelParameters, t::Float64, z::CrossingOut, mode::Bool, fire::Bool)::Bool
  local (code::Vector{TapeInstruction}, places::Vector{TapePlace}) = (tape.code, tape.places)
  local fired::Bool = false
  local (c1::Int, c2::Int, c3::Int) = (0, 0, 0)
  local pc::Int = 1
  local n::Int = length(code)
  @inbounds while pc <= n
    local i::TapeInstruction = code[pc]
    local op::TapeOp = i.op
    pc += 1
    if op === T_LOAD
      local at::TapePlace = places[i.x]
      r[i.d] = buffers[at.buffer][at.base]
    elseif op === T_LOADC
      local ac::TapePlace = places[i.x]
      r[i.d] = buffers[ac.buffer][ac.base + ac.s1 * c1 + ac.s2 * c2 + ac.s3 * c3]
    elseif op === T_MUL
      r[i.d] = r[i.x] * r[i.y]
    elseif op === T_ADD
      r[i.d] = r[i.x] + r[i.y]
    elseif op === T_SUB
      r[i.d] = r[i.x] - r[i.y]
    elseif op === T_NEG
      r[i.d] = -r[i.x]
    elseif op === T_DIV
      r[i.d] = r[i.x] / r[i.y]
    elseif op === T_STORE
      local st::TapePlace = places[i.x]
      buffers[st.buffer][st.base] = r[i.d]
    elseif op === T_STOREC
      local sc::TapePlace = places[i.x]
      buffers[sc.buffer][sc.base + sc.s1 * c1 + sc.s2 * c2 + sc.s3 * c3] = r[i.d]
    elseif op === T_MOVE
      r[i.d] = r[i.x]
    elseif op === T_LOOP
      i.d == 1 ? (c1 = i.x) : i.d == 2 ? (c2 = i.x) : (c3 = i.x)
    elseif op === T_NEXT
      local c::Int = (i.d == 1 ? (c1 += 1) : i.d == 2 ? (c2 += 1) : (c3 += 1))
      c <= i.x && (pc = i.y)
    elseif op === T_JUMPF
      r[i.x] == 0.0 && (pc = i.d)
    elseif op === T_JUMP
      pc = i.d
    elseif op === T_LT
      r[i.d] = r[i.x] < r[i.y]
    elseif op === T_LE
      r[i.d] = r[i.x] <= r[i.y]
    elseif op === T_EQ
      r[i.d] = r[i.x] == r[i.y]
    elseif op === T_NE
      r[i.d] = r[i.x] != r[i.y]
    elseif op === T_NOT
      r[i.d] = r[i.x] == 0.0
    elseif op === T_MATH
      r[i.d] = _tapeMath(i.y, r[i.x])
    elseif op === T_POWI
      r[i.d] = _tapePower(r[i.x], Int(r[i.y]))
    elseif op === T_POW
      r[i.d] = r[i.x] ^ r[i.y]
    elseif op === T_ROUND
      r[i.d] = Float64(round(Int, r[i.x]))
    elseif op === T_INT
      r[i.d] = r[i.x] + 0.0
    elseif op === T_MAX
      r[i.d] = max(r[i.x], r[i.y])
    elseif op === T_MIN
      r[i.d] = min(r[i.x], r[i.y])
    elseif op === T_ATAN2
      r[i.d] = atan(r[i.x], r[i.y])
    elseif op === T_REL || op === T_TIMEREL
      local rel::TapePlace = places[code[pc].x]
      pc += 1
      r[i.d] = _tapeRelation(z, p, mode, Int(rel.base), r[i.x], r[i.y], rel.buffer, op === T_TIMEREL)
    elseif op === T_LOADB
      r[i.d] = i.x == 1 ? p.wnew[i.y] : i.x == 2 ? p.sampleActive[i.y] : p.wcond[i.y]
    elseif op === T_STOREB
      i.x == 1 ? (p.wnew[i.y] = r[i.d] != 0.0) : i.x == 2 ? (p.sampleActive[i.y] = r[i.d] != 0.0) : (p.wcond[i.y] = r[i.d] != 0.0)
    elseif op === T_FUNCTION
      local result::Any = _runFunction(tape.functions[i.x], r, objects)
      i.y == 0 ? (r[i.d] = _tapeNumber(result)) : (objects[i.d] = result)
    elseif op === T_ELEMENT
      r[i.d] = i.y == 0 ? _tapeNumber(objects[i.x]) : _tapeElement(objects[i.x], Int(i.y))
    elseif op === T_CALL
      _runCall(tape.calls[i.d], du, a, u, p, t, z, mode, fire)
    else
      fired = _runOwn(tape.own[i.d], du, a, u, p, t, z, mode, fire) || fired
    end
  end
  return fired
end

"The model's function of `call` on the registers' values, of the types the compiled code gives them."
@noinline function _runFunction(call::TapeFunction, r::Vector{Float64}, objects::Vector{Any})::Any
  return call.f(Any[type === :F ? r[n] : type === :I ? Int(r[n]) : type === :B ? r[n] != 0.0 : type === :O ? objects[n] :
                    type === :V ? Float64[r[k] for k in c::Vector{Int32}] : c for (n, type, c) in call.arguments]...)
end

"A number a function gave, as a Float64."
_tapeNumber(@nospecialize(x::Any))::Float64 = x isa Float64 ? x : x isa Int ? Float64(x) : x isa Bool ? Float64(x) : Float64(x)::Float64

"The element `k` of what a function gave, as a Float64."
_tapeElement(@nospecialize(x::Any), k::Int)::Float64 =
  x isa Vector{Float64} ? x[k] : x isa Tuple ? _tapeNumber(getfield(x, k)) : _tapeNumber(x[k])

@noinline _runOwn(@nospecialize(f::Function), du, a, u, p, t, z, mode, fire)::Bool = f(du, a, u, p, t, z, mode, fire)::Bool

"`x^n` as Julia computes it with a literal `n` (`Base.literal_pow`)."
_tapePower(x::Float64, n::Int)::Float64 = n == 2 ? x * x : n == 3 ? x * x * x : n == 1 ? x : n == 0 ? 1.0 : n == -1 ? inv(x) :
  n == -2 ? (local i = inv(x); i * i) : x^n

function _tapeMath(k::Integer, x::Float64)::Float64
  return k == 1 ? sin(x) : k == 2 ? cos(x) : k == 3 ? tan(x) : k == 4 ? asin(x) : k == 5 ? acos(x) : k == 6 ? atan(x) : k == 7 ? sinh(x) :
         k == 8 ? cosh(x) : k == 9 ? tanh(x) : k == 10 ? exp(x) : k == 11 ? log(x) : k == 12 ? log10(x) : k == 13 ? sqrt(x) :
         k == 14 ? abs(x) : k == 15 ? sign(x) : k == 16 ? floor(x) : ceil(x)
end

function _tapeRelation(z::CrossingOut, p::ArrayModelParameters, mode::Bool, k::Int, x::Float64, y::Float64, op::Integer, timed::Bool)::Bool
  timed && return op == 1 ? _coldTimeRel(z, p, mode, k, x, y, <) : op == 2 ? _coldTimeRel(z, p, mode, k, x, y, <=) :
                  op == 3 ? _coldTimeRel(z, p, mode, k, x, y, >) : _coldTimeRel(z, p, mode, k, x, y, >=)
  return op == 1 ? _coldRel(z, p, mode, k, x, y, <) : op == 2 ? _coldRel(z, p, mode, k, x, y, <=) :
         op == 3 ? _coldRel(z, p, mode, k, x, y, >) : _coldRel(z, p, mode, k, x, y, >=)
end

"""
The operations a cold function runs on its tape before it is compiled after all: as many as cost what the compilation does. It takes some 18 us
per operation of the tape (MSL EngineV6, level 0) and saves some 1.5 ns each time the operation runs.
"""
tapeLimit(tape::ColdTape)::Int = 3_000_000 + 12_000 * length(tape.code)

"""
    ColdFunction(model, name, code)

A cold function of an array model's module `model` (`ColdCode`) by its tape: `code` holds its definition and its parts'. On another type than
Float64 (dual numbers), and once it has run `tapeLimit` operations, the function is compiled as written (`compiledFunction!`).
"""
mutable struct ColdFunction <: Function
  const model::Module
  const name::Symbol
  const code::Vector{Expr}
  const tape::ColdTape
  const result::Bool   #= whether it gives `_fired` =#
  #= the time-invariant values first (equations!) =#
  const kept::Union{Nothing, Vector{UnitRange{Int}}}
  const compiling::ReentrantLock
  @atomic ran::Int
  @atomic compiled::Union{Nothing, Function}
end

"One line: an error that names it (a MethodError) printed its code and tape."
Base.show(io::IO, f::ColdFunction)::Nothing = print(io, "ColdFunction(", nameof(f.model), ".", f.name, ")")

#= as a function of the model's: Base gives a callable's type's module =#
Base.parentmodule(f::ColdFunction)::Module = f.model

"The function `f` compiled as written, evaluated at its first use."
function compiledFunction!(f::ColdFunction)::Function
  local c::Union{Nothing, Function} = @atomic f.compiled
  c === nothing || return c
  return lock(f.compiling) do
    local by::Union{Nothing, Function} = @atomic f.compiled
    by === nothing || return by
    for d::Expr in f.code
      Core.eval(f.model, _coldRelations(_evaluatedForm(d, Base.JLOptions().check_bounds != 1)))
    end
    return @atomic f.compiled = Base.invokelatest(getfield, f.model, Symbol(f.name, "_compiled"))::Function
  end
end

"Whether the call of `f` on these buffers goes by the tape. Not in the package's own precompilation: the limit, whose module would be closed."
_byTape(f::ColdFunction, du, a, u, t)::Bool =
  a isa Vector{Float64} && u isa Vector{Float64} && du isa Vector{Float64} && t isa Union{Float64, Integer} &&
  ((@atomic f.ran) <= tapeLimit(f.tape) || ccall(:jl_generating_output, Cint, ()) != 0)

"`f` by its tape; whether an algorithm's when fired."
function _runCold(f::ColdFunction, du::Vector{Float64}, a::Vector{Float64}, u::Vector{Float64}, p::ArrayModelParameters, t::Float64,
                  z::CrossingOut, mode::Bool, fire::Bool)::Bool
  f.kept === nothing || keptInvariants!(a, p, f.kept) || Base.invokelatest(getfield(f.model, :invariants!), a, p)
  @atomic f.ran += f.tape.executed
  return runTape!(f.tape, du, a, u, p, t, z, mode, fire)
end

function (f::ColdFunction)(du, a, u, p::ArrayModelParameters, t, z::CrossingOut, mode::Bool, fire::Bool = false)
  if _byTape(f, du, a, u, t)
    local fired::Bool = _runCold(f, du, a, u, p, Float64(t), z, mode, fire)
    return f.result ? fired : nothing
  end
  return f.result ? Base.invokelatest(compiledFunction!(f), du, a, u, p, t, z, mode, fire) :
                    Base.invokelatest(compiledFunction!(f), du, a, u, p, t, z, mode)
end

function (f::ColdFunction)(du, a, u, p::ArrayModelParameters, t)
  _byTape(f, du, a, u, t) || return Base.invokelatest(compiledFunction!(f), du, a, u, p, t)
  _runCold(f, du, a, u, p, Float64(t), NO_CROSSINGS, false, false)
  return nothing
end

"No states: the time-invariant values read parameters alone."
const NO_STATES = Float64[]

function (f::ColdFunction)(a, p::ArrayModelParameters)
  _byTape(f, NO_STATES, a, NO_STATES, 0.0) || return Base.invokelatest(compiledFunction!(f), a, p)
  _runCold(f, NO_STATES, a, NO_STATES, p, 0.0, NO_CROSSINGS, false, false)
  return nothing
end

"The cold functions run by their tapes, in the order they are made (equations! computes the invariants)."
const TAPE_FUNCTIONS = (:invariants!, :assertRows!, :crossings!, :equations!)

"""
    coldFunction(model, name, code) -> ColdFunction

The `ColdFunction` of the definition of `name` in `code`, its last, and of the parts it calls, before it.
"""
function coldFunction(model::Module, name::Symbol, code::Vector{Expr})::ColdFunction
  local parts::Dict{Symbol, Expr} = Dict{Symbol, Expr}(_functionName(d) => d for d in code)
  local parameters::Dict{Symbol, Any} = Dict{Symbol, Any}()
  local views::Dict{Symbol, Any} = Dict{Symbol, Any}()
  local stmts::Vector{Any} = Any[]
  local constantOf::Function = (s::Symbol) -> Base.invokelatest(isdefined, model, s) ? Base.invokelatest(getfield, model, s) : nothing
  local kept::Union{Nothing, Vector{UnitRange{Int}}} =
    _takeStatements!(stmts, parameters, views, parts[name].args[2].args, parts) ? constantOf(:INVARIANT_SLOTS) : nothing
  local owns::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local evaluateOwn::Function = function (own::Vector{Any})
    local f::Symbol = Symbol(name, "_own", owns[] += 1)
    local used::Set{Symbol} = _symbolsIn!(Set{Symbol}(), Expr(:block, own...))
    local locals::Vector{Any} = Any[haskey(views, q) ? views[q] : :(local $q = $(parameters[q]))
                                    for q in sort!(collect(used)) if haskey(views, q) || haskey(parameters, q)]
    local definition::Expr = :(function $f(du, a, u, p, t, z, mode, fire)
                                 $(locals...)
                                 local _fired::Bool = false
                                 @inbounds begin
                                   $(own...)
                                 end
                                 return _fired
                               end)
    definition = Expr(:function, definition.args[1],
                      Base.JLOptions().check_bounds == 1 ? definition.args[2] : _directAccess(definition.args[2]))
    Core.eval(model, _coldRelations(definition))
    return Base.invokelatest(getfield, model, f)::Function
  end
  local tape::ColdTape = coldTape(stmts, parameters, evaluateOwn, constantOf)
  local main::Expr = parts[name]
  local renamed::Expr = Expr(:function, _renamedCall(main.args[1], Symbol(name, "_compiled")), main.args[2])
  return ColdFunction(model, name, Expr[code[1:(end - 1)]; renamed], tape, name === :equations!, kept, ReentrantLock(), 0, nothing)
end

"""
The statements of a cold function's `body`, those of the parts it calls in their places, into `stmts`; the parameters' locals
into `parameters` (their values) and `views` (an array's). Whether the body keeps the invariants' slots (`... || ...`).
"""
function _takeStatements!(stmts::Vector{Any}, parameters::Dict{Symbol, Any}, views::Dict{Symbol, Any}, body::Vector{Any},
                          parts::Dict{Symbol, Expr})::Bool
  local keeps::Bool = false
  for s::Any in body
    s isa Expr || continue
    if s.head === :local
      local target::Any = s.args[1] isa Expr ? s.args[1].args[1] : nothing
      target isa Symbol && startswith(String(target), "P_") || continue   #= _fired, z, mode, fire: the tape's own =#
      local value::Any = s.args[1].args[2]
      _isView(value) ? (views[target] = s) : (parameters[target] = value)
    elseif s.head === :macrocall
      local inner::Any = s.args[end]
      for x::Any in (inner isa Expr && inner.head === :block ? inner.args : Any[inner])
        local part::Union{Nothing, Symbol} = _partCalled(x, parts)
        part === nothing ? (x isa Expr && push!(stmts, x)) :
          (keeps |= _takeStatements!(stmts, parameters, views, parts[part].args[2].args, parts))
      end
    elseif s.head === :||
      keeps = true
    end
  end
  return keeps
end

"Whether `x` is a view of `p.values` (an array parameter's local)."
_isView(@nospecialize(x::Any))::Bool = x isa Expr && x.head === :call && x.args[1] in (:view, :reshape)

"The part of `parts` the statement `x` calls: `f(...)` or `_fired = f(...) || _fired`; `nothing` for another statement."
function _partCalled(@nospecialize(x::Any), parts::Dict{Symbol, Expr})::Union{Nothing, Symbol}
  x isa Expr || return nothing
  x.head === :(=) && x.args[1] === :_fired && x.args[2] isa Expr && x.args[2].head === :|| && return _partCalled(x.args[2].args[1], parts)
  return x.head === :call && x.args[1] isa Symbol && haskey(parts, x.args[1]) ? x.args[1] : nothing
end

"The signature `x` of a function with the name `name`."
_renamedCall(x::Expr, name::Symbol)::Expr = x.head === :call ? Expr(:call, name, x.args[2:end]...) : Expr(x.head, _renamedCall(x.args[1], name), x.args[2:end]...)

"""
    withTapes(cold) -> Expr

The module `ColdCode` with the functions of `TAPE_FUNCTIONS` as `ColdFunction`s, made when it is evaluated: neither they nor their parts
are defined, lowered or compiled as functions.
"""
function withTapes(cold::Expr)::Expr
  local body::Vector{Any} = cold.args[3].args
  local rest::Vector{Any} = Any[]
  local taken::Dict{Symbol, Vector{Expr}} = Dict{Symbol, Vector{Expr}}(n => Expr[] for n in TAPE_FUNCTIONS)
  for x::Any in body
    local name::Symbol = x isa Expr && x.head === :function ? _functionName(x) : Symbol("")
    local of::Symbol = Symbol(first(split(String(name), "_chunk")))
    haskey(taken, of) ? push!(taken[of], x) : push!(rest, x)
  end
  for n::Symbol in TAPE_FUNCTIONS
    isempty(taken[n]) && continue
    local defs::Vector{Expr} = Expr[[d for d in taken[n] if _functionName(d) !== n]; [d for d in taken[n] if _functionName(d) === n]]
    push!(rest, :(const $n = $(coldFunction)(@__MODULE__, $(QuoteNode(n)), $(defs))))
  end
  return Expr(:module, cold.args[1], cold.args[2], Expr(:block, rest...))
end
