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
   crankshaft's; `_eliminateAliases!` joins whole variables only). In the right-hand side, the crossing functions and the
   torn blocks, a read of a copy's element reads its source, and the copy goes where nothing else reads its element;
   equations! (the results) and the other functions keep theirs. Known element by element: each copy's elements and
   each read's at every iteration of the loops around it. The same values read: the results are the same to the bit. =#

"The functions whose reads of a copied element read its source and whose copies go where no other code reads them."
const _COPY_FREE = r"^(RHS!|crossings!|BLOCK_\d+!)(_chunk\d+)?$"

"The most loop iterations `_aliasScan!` walks in one module; more and the copies stay."
const COPY_ITERATIONS = 2_000_000

"A read site's element each time it runs: the values of the loop counters around it, the element."
const SiteSamples = Vector{Tuple{Vector{Int}, Int}}

"""
What `_aliasScan!` finds in the functions of a module: the copies (`target => (source, negated)`), the targets copied
from two sources and the elements other statements write; per function, the elements it reads and those its copies
write; for the functions that read sources (`sites`), each read site's elements and its loop counters, and each copy
statement's targets; the functions `a` is passed to whole. `conditional`: inside a branch (a copy there is no alias: a
write). `unknown`: an element of `a` read or written at a subscript not known (nothing changes then).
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
end

AliasScan() = AliasScan(Dict{Int, Tuple{Int, Bool}}(), Set{Int}(), Set{Int}(), Set{Int}(), Set{Int}(), false,
                        IdDict{Expr, Tuple{Vector{Symbol}, SiteSamples}}(), Base.IdSet{Expr}(), IdDict{Expr, Vector{Int}}(),
                        Set{Symbol}(), 0, false, 0)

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
        if haskey(s.copies, target)
          s.copies[target] == (source, negated) || push!(s.conflicting, target)
        else
          s.copies[target] = (source, negated)
        end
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
    local inner::Dict{Symbol, Int} = copy(env)
    _aliasScan!(s, x.args[1], inner, loops)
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
    for k::Int in lo:hi
      local iteration::Dict{Symbol, Int} = copy(env)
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
    for y in x.args
      _aliasScan!(s, y, env, loops)
    end
  end
  return nothing
end

"""
The calls that take `a` whole and read no copied element of it: the block solves, which pass it to the blocks' residual
functions (`BLOCK_k!`, scanned with the module's functions; what the solves read of it: their iteration variables, which
the blocks write), and `===`.
"""
const _BUFFER_CALLS = Set{Symbol}([:blockSolve!, :_passBlock!, :(===)])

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
  if affine && all(s -> constant + sum(coefficients .* s[1]) == s[2], samples)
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
    local mapped::SiteSamples = SiteSamples()
    local signs::Set{Bool} = Set{Bool}()
    for (vals::Vector{Int}, at::Int) in samples
      local (root::Int, negated::Bool) = _rootOf(copies, usable, at)
      push!(signs, negated)
      push!(mapped, (vals, root))
    end
    length(signs) == 1 || continue
    local (fits::Bool, index::Any) = _siteIndex(loops, mapped)
    fits || continue
    local read::Expr = Expr(:ref, :a, index)
    out[site] = first(signs) ? Expr(:call, :-, read) : read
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
  free || return Expr(x.head, Any[_replacedIn(y, replacements, drop, false) for y in x.args]...)
  haskey(replacements, x) && return replacements[x]
  if x.head === :block || x.head === :let || x.head === :for
    local args::Vector{Any} = Any[]
    for (k::Int, y) in enumerate(x.args)
      if k > 1 || x.head === :block
        (y isa Expr && y in drop) && continue
        local z::Any = _replacedIn(y, replacements, drop, true)
        _isDropped(z) && continue
        push!(args, z)
      else
        push!(args, _replacedIn(y, replacements, drop, true))
      end
    end
    x.head === :block || length(args) == 2 || push!(args, Expr(:block))
    return Expr(x.head, args...)
  end
  return Expr(x.head, Any[_replacedIn(y, replacements, drop, true) for y in x.args]...)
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
  local s::AliasScan = AliasScan()
  for d in defs
    s.collectSites = occursin(_COPY_FREE, String(_functionName(d)))
    _aliasScan!(s, d.args[2], Dict{Symbol, Int}(), Symbol[])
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
  local t::AliasScan = AliasScan()
  for d in again
    local name::Symbol = _functionName(d)
    t.collectSites = occursin(_COPY_FREE, String(name))
    (t.reads, t.copied) = (Set{Int}(), Set{Int}())
    _aliasScan!(t, d.args[2], Dict{Symbol, Int}(), Symbol[])
    t.unknown && return code
    t.collectSites && union!(freeReads, t.reads)
    union!(get!(() -> Set{Int}(), readsBy, _baseName(name)), t.reads)
    union!(get!(() -> Set{Int}(), copiedBy, _baseName(name)), t.copied)
  end
  local blocked::Set{Int} = copy(freeReads)
  for (base::String, reads::Set{Int}) in readsBy
    occursin(_COPY_FREE, base) && continue
    union!(blocked, setdiff(reads, copiedBy[base]))
  end
  local drop::Base.IdSet{Expr} = Base.IdSet{Expr}()
  for (stmt::Expr, targets::Vector{Int}) in t.copyStatements
    all(at -> at in usable && !(at in blocked), targets) && push!(drop, stmt)
  end
  isempty(drop) && return rewritten
  return _replacedIn(rewritten, IdDict{Expr, Any}(), drop, false)
end
