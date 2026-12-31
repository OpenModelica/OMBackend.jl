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

   The element copies `a[i] = a[j]` and `a[i] = -a[j]` of the array models' generated code (ArrayPreserveDE) out of the
   solver's functions: the alias equations of a part of a variable (an MSL connection of one cylinder's frame to the
   crankshaft's; `_eliminateAliases!` joins whole variables only). In the right-hand side, the crossing functions, the
   torn blocks and the loop families' residuals, a read of a copy's element reads its source, and the copy goes where
   nothing else reads its element; equations! (the results) and the other functions keep theirs, and a copy in a torn
   block stays where equations! reaches the block without one of its own. Known element by element: each copy's
   elements and each read's at every iteration of the loops around it (a loop family's at each member). The same values
   read: the results are the same to the bit (MSL 4.1.0: 15 examples, among them Spice3's inverters, HeatingNPN_NORGate,
   DoublePendulum; the right-hand side's copies 104 -> 1). =#

"The functions whose reads of a copied element read its source and whose copies go where no other code reads them."
const _COPY_FREE = r"^(RHS!|crossings!|BLOCK_\d+(_fixed)?!|LOOPRES_\d+!)(_chunk\d+)?$"

"The most loop iterations `_aliasScan!` walks in one module; more and the copies stay."
const COPY_ITERATIONS = 2_000_000

"A read site's element each time it runs: the values of the loop counters around it, the element."
const SiteSamples = Vector{Tuple{Vector{Int}, Int}}

"""
What `_aliasScan!` finds in the functions of a module: the copies (`target => (source, negated)`), the targets copied
from two sources and the elements other statements write; per function, the elements it reads and those its copies
write; for the functions that read sources (`sites`), each read site's elements and its loop counters, and each copy
statement's targets; the functions `a` is passed to whole. `conditional`: inside a branch (a copy there is no alias: a
write). `unknown`: an element of `a` read or written at a subscript not known (nothing changes then). `tables`: the
module's integer tables (`LOOP_COLS_f`, `LOOP_IDS_f`), for the subscripts of the loop families' residuals.
"""
mutable struct AliasScan
  copies::Dict{Int, Tuple{Int, Bool}}
  conflicting::Set{Int}
  plainWrites::Set{Int}
  reads::Set{Int}
  copied::Set{Int}
  collectSites::Bool
  sites::IdDict{Expr, Tuple{Vector{Symbol}, SiteSamples}}
  mixedSites::Base.IdSet{Expr}
  copyStatements::IdDict{Expr, Vector{Int}}
  passedTo::Set{Symbol}
  conditional::Int
  unknown::Bool
  iterations::Int
  tables::Dict{Symbol, Matrix{Int}}
end

AliasScan(tables::Dict{Symbol, Matrix{Int}} = Dict{Symbol, Matrix{Int}}()) =
  AliasScan(Dict{Int, Tuple{Int, Bool}}(), Set{Int}(), Set{Int}(), Set{Int}(), Set{Int}(), false,
            IdDict{Expr, Tuple{Vector{Symbol}, SiteSamples}}(), Base.IdSet{Expr}(), IdDict{Expr, Vector{Int}}(),
            Set{Symbol}(), 0, false, 0, tables)

"The code `x` with the names of the module's integer tables `tables` replaced by the tables (for `_evalIndex`)."
function _withTables(@nospecialize(x::Any), tables::Dict{Symbol, Matrix{Int}})::Any
  x isa Symbol && return get(tables, x, x)
  x isa Expr || return x
  return _exprOfArgs(x.head, Any[_withTables(y, tables) for y in x.args])
end

"Whether `x` is a read of an element of `a` (`a[i]`)."
_isElementRead(@nospecialize(x::Any))::Bool = x isa Expr && x.head === :ref && x.args[1] === :a && length(x.args) == 2

"""
    _copyOf(x) -> (copy, source subscript, negated)

Whether the assignment `x` is an element copy, `a[i] = a[j]` or `a[i] = -a[j]`; the code of `j`; whether negated.
"""
function _copyOf(x::Expr)::Tuple{Bool, Any, Bool}
  (x.head === :(=) && _isElementRead(x.args[1])) || return (false, nothing, false)
  local value::Any = x.args[2]
  _isElementRead(value) && return (true, (value::Expr).args[2], false)
  if value isa Expr && value.head === :call && length(value.args) == 2 && value.args[1] === :- && _isElementRead(value.args[2])
    return (true, (value.args[2]::Expr).args[2], true)
  end
  return (false, nothing, false)
end

"The name a `local` declares (`local x = v`, `local x::T = v`), or `Symbol(\"\")`."
function _declaredName(@nospecialize(x::Any))::Symbol
  x isa Symbol && return x
  (x isa Expr && x.head === :(::) && x.args[1] isa Symbol) && return x.args[1]::Symbol
  return Symbol("")
end

"Adds the element `at` that the read site `x` reads at the loop counters `loops` (their values in `env`)."
function _addSample!(s::AliasScan, x::Expr, loops::Vector{Symbol}, env::Dict{Symbol, Int}, at::Int)::Nothing
  local entry::Tuple{Vector{Symbol}, SiteSamples} = get!(() -> (copy(loops), SiteSamples()), s.sites, x)
  entry[1] == loops || (push!(s.mixedSites, x); return nothing)
  push!(entry[2], (Int[env[v] for v in loops], at))
  return nothing
end

"""
    _aliasScan!(s, x, env, loops)

Adds what the code `x` reads and writes of `a` to `s` (`AliasScan`), its loops over known ranges walked with their
counters in `env` (those around it: `loops`), its integer `local`s in `env`.
"""
function _aliasScan!(s::AliasScan, @nospecialize(x::Any), env::Dict{Symbol, Int}, loops::Vector{Symbol})::Nothing
  (s.unknown || !(x isa Expr)) && return nothing
  local h::Symbol = x.head
  if h === :ref
    if x.args[1] === :a
      local (known::Bool, at::Int) = length(x.args) == 2 ? _evalIndex(x.args[2], env) : (false, 0)
      known || (s.unknown = true; return nothing)
      push!(s.reads, at)
      s.collectSites && _addSample!(s, x, loops, env, at)
    else
      #= what is indexed: a call's result too (`(f(..., [a[55], ...]))[1 + _run]`, a record's field) =#
      _aliasScan!(s, x.args[1], env, loops)
    end
    for y in @view x.args[2:end]
      _aliasScan!(s, y, env, loops)
    end
  elseif h === :(=)
    local lhs::Any = x.args[1]
    if _isElementRead(lhs)
      local (knownTarget::Bool, target::Int) = _evalIndex((lhs::Expr).args[2], env)
      knownTarget || (s.unknown = true; return nothing)
      local (isCopy::Bool, from::Any, negated::Bool) = _copyOf(x)
      if isCopy && s.conditional == 0
        local (knownFrom::Bool, source::Int) = _evalIndex(from, env)
        knownFrom || (s.unknown = true; return nothing)
        push!(s.copied, target)
        local held::Tuple{Int, Bool} = get!(s.copies, target, (source, negated))
        held == (source, negated) || push!(s.conflicting, target)
        s.collectSites && push!(get!(() -> Int[], s.copyStatements, x), target)
      else
        push!(s.plainWrites, target)
      end
      _aliasScan!(s, (lhs::Expr).args[2], env, loops)
    elseif lhs isa Expr && lhs.head === :ref && lhs.args[1] === :a
      s.unknown = true
      return nothing
    elseif lhs isa Expr
      for y in lhs.args
        _aliasScan!(s, y, env, loops)
      end
    end
    _aliasScan!(s, x.args[2], env, loops)
  elseif h === :local
    local def::Any = x.args[1]
    if def isa Expr && def.head === :(=)
      local name::Symbol = _declaredName(def.args[1])
      local (isIndex::Bool, v::Int) = _evalIndex(def.args[2], env)
      if name !== Symbol("") && isIndex
        env[name] = v
        return nothing
      end
      name === Symbol("") || delete!(env, name)
      _aliasScan!(s, def.args[2], env, loops)
    end
  elseif h === :let
    #= its bindings in order, those of an integer known (a loop family's `_col = LOOP_COLS_f[j, _m]`, `s1 = ...`) =#
    local inner::Dict{Symbol, Int} = copy(env)
    local bindings::Any = x.args[1]
    for b in (bindings isa Expr && bindings.head === :block ? bindings.args : Any[bindings])
      if b isa Expr && b.head === :(=) && b.args[1] isa Symbol
        _aliasScan!(s, b.args[2], inner, loops)
        local (isIndex::Bool, v::Int) = _evalIndex(_withTables(b.args[2], s.tables), inner)
        isIndex ? (inner[b.args[1]::Symbol] = v) : delete!(inner, b.args[1]::Symbol)
      else
        _aliasScan!(s, b, inner, loops)
      end
    end
    _aliasScan!(s, x.args[2], inner, loops)
  elseif h === :for
    local spec::Any = x.args[1]
    local range::Any = spec isa Expr && spec.head === :(=) ? spec.args[2] : nothing
    local ranged::Bool = spec isa Expr && spec.head === :(=) && spec.args[1] isa Symbol && range isa Expr &&
                         range.head === :call && length(range.args) == 3 && range.args[1] === :(:)
    local (okLo::Bool, lo::Int) = ranged ? _evalIndex(range.args[2], env) : (false, 0)
    local (okHi::Bool, hi::Int) = ranged ? _evalIndex(range.args[3], env) : (false, 0)
    if !(okLo && okHi)
      _aliasScan!(s, x.args[2], copy(env), loops)
      return nothing
    end
    s.iterations += max(0, hi - lo + 1)
    s.iterations > COPY_ITERATIONS && (s.unknown = true; return nothing)
    local counter::Symbol = spec.args[1]::Symbol
    push!(loops, counter)
    local iteration::Dict{Symbol, Int} = Dict{Symbol, Int}()
    for k::Int in lo:hi
      #= the locals of the iteration before out of it =#
      merge!(empty!(iteration), env)
      iteration[counter] = k
      _aliasScan!(s, x.args[2], iteration, loops)
    end
    pop!(loops)
  elseif h === :if || h === :elseif || h === :&& || h === :||
    _aliasScan!(s, x.args[1], env, loops)
    s.conditional += 1
    for y in @view x.args[2:end]
      _aliasScan!(s, y, env, loops)
    end
    s.conditional -= 1
  elseif h === :function || h === :module
    return nothing
  else
    h === :call && any(y -> y === :a, @view x.args[2:end]) && push!(s.passedTo, _calleeName(x.args[1]))
    h === :call && _calleeName(x.args[1]) === :loopFamilySolve! && _loopUnknowns!(s, x)
    for y in x.args
      _aliasScan!(s, y, env, loops)
    end
  end
  return nothing
end

"""
    _loopUnknowns!(s, call)

The algebraic unknowns of the loop family that `call` (`loopFamilySolve!(residual, f, LOOP_IDS_f, ..., nS, ...)`) solves:
written and read there (not copies). Not known (its ids not a table of the module): `s.unknown`.
"""
function _loopUnknowns!(s::AliasScan, call::Expr)::Nothing
  local ids::Any = length(call.args) >= 8 ? call.args[4] : nothing
  local nS::Any = length(call.args) >= 8 ? call.args[8] : nothing
  if !(ids isa Symbol && haskey(s.tables, ids) && nS isa Int)
    s.unknown = true
    return nothing
  end
  for id in s.tables[ids::Symbol]
    id > nS || continue
    push!(s.plainWrites, id - nS)
    push!(s.reads, id - nS)
  end
  return nothing
end

"""
    _scanFunction!(s, def)

Adds what the function `def` reads and writes of `a` to `s` (`_aliasScan!`); a loop family's residuals
(`LOOPRES_f!(..., _m)`) for each of its members `_m` (the columns of `LOOP_COLS_f`).
"""
function _scanFunction!(s::AliasScan, def::Expr)::Nothing
  local m::Union{Nothing, RegexMatch} = match(r"^LOOPRES_(\d+)!$", String(_functionName(def)))
  if m === nothing
    _aliasScan!(s, def.args[2], Dict{Symbol, Int}(), Symbol[])
    return nothing
  end
  local cols::Symbol = Symbol("LOOP_COLS_", m.captures[1])
  haskey(s.tables, cols) || (s.unknown = true; return nothing)
  local members::Int = size(s.tables[cols], 2)
  s.iterations += members
  s.iterations > COPY_ITERATIONS && (s.unknown = true; return nothing)
  local loops::Vector{Symbol} = Symbol[:_m]
  for k::Int in 1:members
    _aliasScan!(s, def.args[2], Dict{Symbol, Int}(:_m => k), loops)
  end
  return nothing
end

"The module's constant integer tables (`const LOOP_COLS_f = [...]`): name => table."
function _integerTables(code::Expr)::Dict{Symbol, Matrix{Int}}
  local consts::Vector{Expr} = Expr[]
  _constantsIn!(consts, code)
  local out::Dict{Symbol, Matrix{Int}} = Dict{Symbol, Matrix{Int}}()
  for c in consts
    local def::Expr = c.args[1]::Expr
    def.args[2] isa Matrix{Int} && (out[def.args[1]::Symbol] = def.args[2]::Matrix{Int})
  end
  return out
end

"""
The calls that take `a` whole and read no copied element of it: the block solves, which pass it to the blocks' residual
functions (`BLOCK_k!`, scanned with the module's functions; what the solves read of it: their iteration variables, which
the blocks write); the loop families' solves (`loopFamilySolve!`: their unknowns, to their residual functions, also
scanned); `_erasedCall` (its type only) and `===`; `_aliasValues!` at the end of `equations!`, which writes only
elements no code reads and reads the roots, which `equations!` computes with its copies.
"""
const _BUFFER_CALLS = Set{Symbol}([:blockSolve!, :_passBlock!, :loopFamilySolve!, :_erasedCall, :(===), :_aliasValues!])

"""
    _aliasRootTaken!(g, root, n) -> Bool

Whether `_aliasValues!` can read the root `root` of a result-only alias of `n` elements (`_resultAliases`). A state
or an algebraic variable always can. A parameter can when its value has `n` elements; then it is in the layout
(`_paramValue!`), as a read of it in the code would put it there.
"""
function _aliasRootTaken!(g::Gen, root::String, n::Int)::Bool
  g.vars[root].kind === :param || return true
  local v::Any = _paramValue!(g, root)
  return (v isa AbstractArray ? length(v) : 1) == n
end

"""
    _aliasTable(g, aliases, layoutOf) -> Vector{NTuple{5, Int}}

The table of `_aliasValues!` for the result-only aliases `aliases` (member, root, negated): per member, its first
place in `a` less one, its root's buffer (1: `a`, 2: `u`, 3: `p.values`), the root's first place there less one, the
number of elements, 1 where negated. Sorted by the member's place.
"""
function _aliasTable(g::Gen, aliases::Vector{Tuple{String, String, Bool}},
                     layoutOf::Dict{String, Tuple{Int, Int}})::Vector{NTuple{5, Int}}
  local rows::Vector{NTuple{5, Int}} = Vector{NTuple{5, Int}}(undef, length(aliases))
  for (k::Int, (member::String, root::String, negated::Bool)) in enumerate(aliases)
    local mi::VarInfo = g.vars[member]
    local ri::VarInfo = g.vars[root]
    local (buffer::Int, base::Int) = ri.kind === :alg ? (1, ri.codeOffset) : ri.kind === :state ? (2, ri.codeOffset) :
                                                        (3, layoutOf[root][1])
    rows[k] = (mi.codeOffset, buffer, base, prod(mi.dims; init = 1), Int(negated))
  end
  return sort!(rows)
end

"""
    _aliasValues!(a, u, values, table)

The result-only alias variables (`_resultAliases`), each `member = ±root` element by element (`_aliasTable`): their
statements were 7834 of the 37209 nodes of MSL EngineV6's `equations!`. Copies and negations: the same bits.
"""
function _aliasValues!(a::AbstractVector, u::AbstractVector, values::AbstractVector,
                       table::Vector{NTuple{5, Int}})::Nothing
  @inbounds for (target::Int, buffer::Int, base::Int, n::Int, negated::Int) in table
    if buffer == 1
      _copyElements!(a, a, target, base, n, negated == 1)
    elseif buffer == 2
      _copyElements!(a, u, target, base, n, negated == 1)
    else
      _copyElements!(a, values, target, base, n, negated == 1)
    end
  end
  return nothing
end

"`a[target + k] = ±from[base + k]` for `k` in `1:n`."
function _copyElements!(a::AbstractVector, from::AbstractVector, target::Int, base::Int, n::Int, negated::Bool)::Nothing
  if negated
    @inbounds for k::Int in 1:n
      a[target + k] = -from[base + k]
    end
  else
    @inbounds for k::Int in 1:n
      a[target + k] = from[base + k]
    end
  end
  return nothing
end

"The name a call calls (`f`, `M.f`, a function or a global reference interpolated), or `Symbol(\"\")`."
function _calleeName(@nospecialize(f::Any))::Symbol
  f isa Symbol && return f
  f isa Function && return nameof(f)
  f isa GlobalRef && return f.name
  (f isa Expr && f.head === :. && f.args[end] isa QuoteNode && (f.args[end]::QuoteNode).value isa Symbol) &&
    return (f.args[end]::QuoteNode).value::Symbol
  return Symbol("")
end

"The name a function definition defines (`function f(...)`, with `where` or a return type), or `Symbol(\"\")`."
function _functionName(def::Expr)::Symbol
  local sig::Any = def.args[1]
  while sig isa Expr && (sig.head === :where || sig.head === :(::))
    sig = sig.args[1]
  end
  return sig isa Expr && sig.head === :call && sig.args[1] isa Symbol ? sig.args[1]::Symbol : Symbol("")
end

"The function definitions in `x` (in submodules too), onto `defs`."
function _functionsIn!(defs::Vector{Expr}, @nospecialize(x::Any))::Nothing
  x isa Expr || return nothing
  if x.head === :function
    push!(defs, x)
    return nothing
  end
  for y in x.args
    _functionsIn!(defs, y)
  end
  return nothing
end

"A function's name without its part number (`RHS!_chunk3` -> `RHS!`)."
_baseName(name::Symbol)::String = replace(String(name), r"_chunk\d+$" => "")

"""
    _namesIn!(out, x, names, withBuffer)

The symbols of `x` that are in `names`, onto `out` (a function's references to the module's functions and constants);
with `withBuffer`, only those inside a call that is passed `a` (a call or a solve on the buffers: not a function handed
to a problem's constructor, `ODEFunction(RHS!)`).
"""
function _namesIn!(out::Set{Symbol}, @nospecialize(x::Any), names::Set{Symbol}, withBuffer::Bool = false,
                   inBufferCall::Bool = false)::Nothing
  if x isa Symbol
    (x in names && (inBufferCall || !withBuffer)) && push!(out, x)
  elseif x isa Expr
    local inner::Bool = inBufferCall || (x.head === :call && any(y -> y === :a, x.args))
    for y in x.args
      _namesIn!(out, y, names, withBuffer, inner)
    end
  end
  return nothing
end

"The `const name = value` definitions of `x` outside its functions (in submodules too), onto `out`."
function _constantsIn!(out::Vector{Expr}, @nospecialize(x::Any))::Nothing
  (x isa Expr && x.head !== :function) || return nothing
  if x.head === :const && x.args[1] isa Expr && (x.args[1]::Expr).head === :(=) && (x.args[1]::Expr).args[1] isa Symbol
    push!(out, x)
    return nothing
  end
  for y in x.args
    _constantsIn!(out, y)
  end
  return nothing
end

"""
    _reachedBy(code, defs) -> Dict(function => the module's functions it reaches)

For each function of `defs` the functions of `defs` it reaches with the buffers: named inside a call passed `a` (a
call, `BLOCKS!` in a block solve's `BlockResidual`) or through a module constant that names them (`BLOCK_RESIDUALS`),
transitively.
"""
function _reachedBy(code::Expr, defs::Vector{Expr})::Dict{Symbol, Set{Symbol}}
  local functions::Set{Symbol} = Set{Symbol}(_functionName(d) for d in defs)
  local constants::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  local consts::Vector{Expr} = Expr[]
  _constantsIn!(consts, code)
  for x in consts
    local def::Expr = x.args[1]::Expr
    local named::Set{Symbol} = Set{Symbol}()
    _namesIn!(named, def.args[2], functions)
    isempty(named) || (constants[def.args[1]::Symbol] = named)
  end
  local known::Set{Symbol} = union(functions, keys(constants))
  local direct::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  for d in defs
    local named::Set{Symbol} = Set{Symbol}()
    _namesIn!(named, d.args[2], known, true)
    local callees::Set{Symbol} = get!(() -> Set{Symbol}(), direct, _functionName(d))
    for n in named
      n in functions ? push!(callees, n) : union!(callees, constants[n])
    end
  end
  local reached::Dict{Symbol, Set{Symbol}} = Dict{Symbol, Set{Symbol}}()
  for f in keys(direct)
    local seen::Set{Symbol} = Set{Symbol}()
    local todo::Vector{Symbol} = collect(direct[f])
    while !isempty(todo)
      local g::Symbol = pop!(todo)
      g in seen && continue
      push!(seen, g)
      local next::Union{Nothing, Set{Symbol}} = get(direct, g, nothing)
      next === nothing || append!(todo, next)
    end
    reached[f] = seen
  end
  return reached
end

"""
    _rootOf(copies, usable, at) -> (root, negated)

The element `at` reads through the copies `copies` (a chain followed to an element no usable copy writes) and whether
negated.
"""
function _rootOf(copies::Dict{Int, Tuple{Int, Bool}}, usable::Set{Int}, at::Int)::Tuple{Int, Bool}
  local (root::Int, negated::Bool) = (at, false)
  local steps::Int = 0
  while root in usable && steps <= length(usable)
    local (source::Int, sign::Bool) = copies[root]
    (root, negated) = (source, xor(negated, sign))
    steps += 1
  end
  return (root, negated)
end

"""
    _siteIndex(loops, samples) -> (fits, index code)

The subscript code of the elements `samples` gives for the loop counters `loops`: a literal, an affine form of the
counters, or a table over one counter's range.
"""
function _siteIndex(loops::Vector{Symbol}, samples::SiteSamples)::Tuple{Bool, Any}
  local (base::Vector{Int}, at0::Int) = samples[1]
  if isempty(loops)
    return all(s -> s[2] == at0, samples) ? (true, at0) : (false, nothing)
  end
  #= affine: each counter's coefficient from a sample that differs from the first in that counter only =#
  local coefficients::Vector{Int} = zeros(Int, length(loops))
  local affine::Bool = true
  for (i::Int, _) in enumerate(loops)
    local k::Int = 0
    for (n::Int, (vals::Vector{Int}, _)) in enumerate(samples)
      if vals[i] != base[i] && all(j::Int -> j == i || vals[j] == base[j], eachindex(loops))
        k = n
        break
      end
    end
    k == 0 && continue
    local (vals::Vector{Int}, at::Int) = samples[k]
    local (q::Int, r::Int) = divrem(at - at0, vals[i] - base[i])
    r == 0 || (affine = false; break)
    coefficients[i] = q
  end
  local constant::Int = at0 - sum(coefficients .* base)
  if affine && _fitsAffine(samples, constant, coefficients)
    return (true, _formCode(AffineForm(constant, Pair{Symbol, Int}[loops[i] => coefficients[i] for i in eachindex(loops)])))
  end
  length(loops) == 1 || return (false, nothing)
  local byCounter::Dict{Int, Int} = Dict{Int, Int}()
  for (vals::Vector{Int}, at::Int) in samples
    get!(byCounter, vals[1], at) == at || return (false, nothing)
  end
  local (lo::Int, hi::Int) = extrema(keys(byCounter))
  all(v -> haskey(byCounter, v), lo:hi) || return (false, nothing)
  local table::Vector{Int} = Int[byCounter[v] for v in lo:hi]
  return (true, Expr(:ref, table, _formCode(AffineForm(1 - lo, Pair{Symbol, Int}[loops[1] => 1]))))
end

"Whether each element of `samples` is `constant` plus its loop counters times `coefficients` (`_siteIndex`)."
function _fitsAffine(samples::SiteSamples, constant::Int, coefficients::Vector{Int})::Bool
  for (vals::Vector{Int}, at::Int) in samples
    local value::Int = constant
    for i::Int in eachindex(coefficients, vals)
      value += coefficients[i] * vals[i]
    end
    value == at || return false
  end
  return true
end

"""
    _sourceReads(s, copies, usable) -> replacements

For each read site `s` found (`AliasScan`'s sites) that reads a copied element: the read of its source (`±a[...]`),
where all its elements read the same way (none negated, or all) and their subscripts have a code (`_siteIndex`).
"""
function _sourceReads(s::AliasScan, copies::Dict{Int, Tuple{Int, Bool}}, usable::Set{Int})::IdDict{Expr, Any}
  local out::IdDict{Expr, Any} = IdDict{Expr, Any}()
  for (site::Expr, (loops::Vector{Symbol}, samples::SiteSamples)) in s.sites
    site in s.mixedSites && continue
    any(sample -> sample[2] in usable, samples) || continue
    local mapped::SiteSamples = SiteSamples(undef, length(samples))
    local negative::Bool = false
    local mixed::Bool = false
    for (k::Int, (vals::Vector{Int}, at::Int)) in enumerate(samples)
      local (root::Int, negated::Bool) = _rootOf(copies, usable, at)
      k == 1 && (negative = negated)
      mixed = negated != negative
      mixed && break
      mapped[k] = (vals, root)
    end
    mixed && continue
    local (fits::Bool, index::Any) = _siteIndex(loops, mapped)
    fits || continue
    local read::Expr = Expr(:ref, :a, index)
    out[site] = negative ? Expr(:call, :-, read) : read
  end
  return out
end

"""
    _replacedIn(x, replacements, free, drop)

The code `x` with, in the functions `_COPY_FREE` names (`free`: inside one), the read sites of `replacements`
replaced, and the statements of `drop` left out (and the `let`s and loops left with no statements).
"""
function _replacedIn(@nospecialize(x::Any), replacements::IdDict{Expr, Any}, drop::Base.IdSet{Expr}, free::Bool)::Any
  x isa Expr || return x
  if x.head === :function
    local inFree::Bool = occursin(_COPY_FREE, String(_functionName(x)))
    return Expr(:function, x.args[1], _replacedIn(x.args[2], replacements, drop, inFree))
  end
  free || return _exprOfArgs(x.head, Any[_replacedIn(y, replacements, drop, false) for y in x.args])
  local replacement::Any = get(replacements, x, nothing)
  replacement === nothing || return replacement
  if x.head === :block || x.head === :let || x.head === :for
    local args::Vector{Any} = Vector{Any}(undef, length(x.args))
    local n::Int = 0
    for (k::Int, y) in enumerate(x.args)
      local isStatement::Bool = k > 1 || x.head === :block
      (isStatement && y isa Expr && y in drop) && continue
      local z::Any = _replacedIn(y, replacements, drop, true)
      (isStatement && _isDropped(z)) && continue
      n += 1
      args[n] = z
    end
    resize!(args, n)
    x.head === :block || length(args) == 2 || push!(args, Expr(:block))
    return _exprOfArgs(x.head, args)
  end
  return _exprOfArgs(x.head, Any[_replacedIn(y, replacements, drop, true) for y in x.args])
end

"Whether `x` is a `let` or a loop left with no statements but `local`s (their scope its own): left out."
function _isDropped(@nospecialize(x::Any))::Bool
  (x isa Expr && (x.head === :let || x.head === :for)) || return false
  local body::Any = x.args[2]
  body isa Expr || return false
  return all(y -> y isa LineNumberNode || y === nothing || (y isa Expr && y.head === :local), (body::Expr).args)
end

"""
    _withoutAliasCopies(code, skip) -> code

The module code `code` with its element copies out of the solver's functions (`_COPY_FREE`): their reads of a copied
element read the source, and a copy goes where after that no code reads its element but code with a copy of its own
(equations!, the results). `skip`: the model's functions (Modelica functions, not of the buffers). Where an element of
`a` is read or written at a subscript not known, or `a` is passed whole to a call other than the module's functions and
`_BUFFER_CALLS`, `code` as it is.
"""
function _withoutAliasCopies(code::Expr, skip::Set{Symbol})::Expr
  local defs::Vector{Expr} = Expr[]
  _functionsIn!(defs, code)
  filter!(d -> !(_functionName(d) in skip), defs)
  local tables::Dict{Symbol, Matrix{Int}} = _integerTables(code)
  local s::AliasScan = AliasScan(tables)
  for d in defs
    s.collectSites = occursin(_COPY_FREE, String(_functionName(d)))
    _scanFunction!(s, d)
    s.unknown && return code
  end
  local names::Set{Symbol} = Set{Symbol}(_functionName(d) for d in defs)
  all(f::Symbol -> f in names || f in _BUFFER_CALLS, s.passedTo) || return code
  local usable::Set{Int} = setdiff(Set{Int}(keys(s.copies)), s.conflicting, s.plainWrites)
  isempty(usable) && return code
  local replacements::IdDict{Expr, Any} = _sourceReads(s, s.copies, usable)
  local rewritten::Expr = _replacedIn(code, replacements, Base.IdSet{Expr}(), false)
  #= after the reads of the sources: the copies no code reads but code that has a copy of its own =#
  local again::Vector{Expr} = Expr[]
  _functionsIn!(again, rewritten)
  filter!(d -> !(_functionName(d) in skip), again)
  local freeReads::Set{Int} = Set{Int}()
  local readsBy::Dict{String, Set{Int}} = Dict{String, Set{Int}}()
  local copiedBy::Dict{String, Set{Int}} = Dict{String, Set{Int}}()
  local t::AliasScan = AliasScan(tables)
  local owner::IdDict{Expr, Symbol} = IdDict{Expr, Symbol}()
  for d in again
    local name::Symbol = _functionName(d)
    t.collectSites = occursin(_COPY_FREE, String(name))
    (t.reads, t.copied) = (Set{Int}(), Set{Int}())
    _scanFunction!(t, d)
    t.unknown && return code
    t.collectSites && union!(freeReads, t.reads)
    union!(get!(() -> Set{Int}(), readsBy, _baseName(name)), t.reads)
    union!(get!(() -> Set{Int}(), copiedBy, _baseName(name)), t.copied)
    #= a scan adds copy statements only where it collects the sites =#
    t.collectSites || continue
    for stmt in keys(t.copyStatements)
      get!(owner, stmt, name)
    end
  end
  local blocked::Set{Int} = copy(freeReads)
  for (base::String, reads::Set{Int}) in readsBy
    occursin(_COPY_FREE, base) && continue
    union!(blocked, setdiff(reads, copiedBy[base]))
  end
  #= a copy in a function the others reach (a torn block, from equations!) writes their results too: it stays unless
     each of them has its own =#
  local reached::Dict{Symbol, Set{Symbol}} = _reachedBy(rewritten, again)
  local callers::Dict{Symbol, Vector{String}} = Dict{Symbol, Vector{String}}()
  for (f::Symbol, callees::Set{Symbol}) in reached
    occursin(_COPY_FREE, String(f)) && continue
    local base::String = _baseName(f)
    for g in callees
      push!(get!(() -> String[], callers, g), base)
    end
  end
  local drop::Base.IdSet{Expr} = Base.IdSet{Expr}()
  local none::Vector{String} = String[]
  for (stmt::Expr, targets::Vector{Int}) in t.copyStatements
    _copiesUnread(targets, usable, blocked, copiedBy, get(callers, owner[stmt], none)) && push!(drop, stmt)
  end
  isempty(drop) && return rewritten
  return _replacedIn(rewritten, IdDict{Expr, Any}(), drop, false)
end

"""
Whether the copies to the elements `targets` can go: each usable, read by no code without a copy of its own (`blocked`)
and copied by each of the functions `results` too (`copiedBy`).
"""
function _copiesUnread(targets::Vector{Int}, usable::Set{Int}, blocked::Set{Int}, copiedBy::Dict{String, Set{Int}},
                       results::Vector{String})::Bool
  for at in targets
    (at in usable && !(at in blocked)) || return false
    for k in results
      at in copiedBy[k] || return false
    end
  end
  return true
end
