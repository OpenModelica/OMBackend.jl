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

#= A model function called many times with the same literal arguments: one function of those calls' other
   arguments, the literals folded into its code (`_specializedCalls`). =#

"""
The fewest calls with one set of literal arguments for which a function of the others is made (`_specializedCalls`).
Each such function is compiled once more, so a model pays for it at its translate: MSL Spice3's Nor, two sets of 8
calls of its MOS function, 0.36 s to 0.41 s for a simulation of 35 ms that became 25 ms; not from 8 calls on then.
"""
const SPECIALIZED_CALL_SITES = 32

"The fewest literal arguments of such calls."
const SPECIALIZED_CALL_LITERALS = 8

"The most such functions of a model: each is compiled once more (7 ms for MSL Spice3's transistor function, 25 ms for its MOS function)."
const SPECIALIZED_CALL_FUNCTIONS = 8

"Whether the argument `x` of a call in generated code is a literal: a number, a truth value, a text, or a vector of them."
_literalArgument(@nospecialize(x::Any))::Bool =
  x isa Union{Real, String} || (x isa Expr && x.head === :vect && all(_literalArgument, x.args))

"""
    _callTemplate(call) -> Union{Nothing, Tuple{Expr, Vector{Any}, Int}}

The call `call` of a model function as a template and what fills it: the call with each argument that is not a
literal replaced by a parameter `_v1`, `_v2`, ... (a vector written out, `[a[1], 0.0, a[2]]`, by its elements that are
not literals: the vector is built in the function, where its use is seen and no vector is allocated), those
arguments in order, and the number of literal arguments. `nothing` for a call with a splat, keyword arguments or no
argument other than literals.
"""
function _callTemplate(call::Expr)::Union{Nothing, Tuple{Expr, Vector{Any}, Int}}
  local args::Vector{Any} = Vector{Any}(undef, length(call.args))
  args[1] = call.args[1]
  local values::Vector{Any} = Any[]
  local literals::Int = 0
  for i::Int in 2:length(args)
    local a::Any = call.args[i]
    (a isa Expr && a.head in (:..., :parameters, :kw)) && return nothing
    if _literalArgument(a)
      literals += 1
      args[i] = a
    elseif a isa Expr && a.head === :vect && !any(e -> e isa Expr && e.head === :..., a.args)
      args[i] = Expr(:vect, Any[_literalArgument(e) ? e : _templateParameter!(values, e) for e in a.args]...)
    else
      args[i] = _templateParameter!(values, a)
    end
  end
  isempty(values) && return nothing
  return (_exprOfArgs(:call, args), values, literals)
end

"The parameter (`_v1`, `_v2`, ...) that stands for the argument `x` in a template, `x` onto `values` (`_callTemplate`)."
_templateParameter!(values::Vector{Any}, @nospecialize(x::Any))::Symbol = (push!(values, x); Symbol("_v", length(values)))

"The names the definitions `defs` of a model's functions give them: `const f = (args...) -> ...` and `function f(args...)`."
function _definedFunctionNames(defs::Vector{Any})::Set{Symbol}
  local names::Set{Symbol} = Set{Symbol}()
  foreach(x::Any -> _definedFunctionNames!(names, x), defs)
  return names
end

"The names the definitions in the statement `x` give functions, into `names` (`_definedFunctionNames`)."
function _definedFunctionNames!(names::Set{Symbol}, @nospecialize(x::Any))::Nothing
  x isa Expr || return nothing
  if x.head === :function
    local name::Symbol = _functionName(x)
    name === Symbol("") || push!(names, name)
  elseif x.head === :const && length(x.args) == 1 && x.args[1] isa Expr && x.args[1].head === :(=) &&
         x.args[1].args[1] isa Symbol
    push!(names, x.args[1].args[1]::Symbol)
  elseif x.head in (:block, :toplevel, :macrocall)
    foreach(a::Any -> _definedFunctionNames!(names, a), x.args)
  end
  return nothing
end

"""
    _specializedCalls(code, functions) -> Expr

The model's code `code` with the calls of its functions `functions` that share their literal arguments through one
function of the other arguments each: `f(300.15, 1.0, false, ..., [a[7], a[3]])` at 477 places becomes
`f__c1(a[7], a[3])`, and `f__c1(_v1, _v2) = @inline f(300.15, 1.0, false, ..., [_v1, _v2])`, not inlined where it is
called. The function is compiled once with the literals in it: what depends on them alone is computed by the
compiler, the branches they decide are gone, and the vector of the arguments is not allocated. MSL Spice3's
transistor function (`bjtNoBypassCode`, 100 arguments, 99 of them the same literals at each of the 477 calls of
Spice3BenchmarkFourBitBinaryAdder): 63.0 ns and 112 B per call to 35.5 ns and none, the same values; 7 ms more to
compile. The adder's simulation 18.2 s to 14.5 s with its transistor and diode functions so (477 and 162 calls), the
same steps and states to the bit; its translate and first simulate as before (8.7 s and 1.5 s, 8.3 s and 1.0 s:
the calls are shorter). Of 46 other MSL models none has such calls. Only for calls of at least `SPECIALIZED_CALL_LITERALS` literal arguments shared by at least
`SPECIALIZED_CALL_SITES` calls, the `SPECIALIZED_CALL_FUNCTIONS` most called of a model: another model's code is as
it was. The definitions follow the model's functions (before the submodules that import the names so far).
"""
function _specializedCalls(code::Expr, functions::Set{Symbol})::Expr
  isempty(functions) && return code
  #= the templates and how many calls have each =#
  local sites::Dict{Expr, Int} = Dict{Expr, Int}()
  local order::Vector{Expr} = Expr[]
  _countTemplates!(sites, order, code, functions)
  local chosen::Vector{Expr} = Expr[t for t in order if sites[t] >= SPECIALIZED_CALL_SITES]
  isempty(chosen) && return code
  sort!(chosen; by = t -> sites[t], rev = true, alg = MergeSort)
  length(chosen) > SPECIALIZED_CALL_FUNCTIONS && resize!(chosen, SPECIALIZED_CALL_FUNCTIONS)
  local names::Dict{Expr, Symbol} = Dict{Expr, Symbol}()
  local perFunction::Dict{Symbol, Int} = Dict{Symbol, Int}()
  for t in chosen
    local f::Symbol = t.args[1]::Symbol
    perFunction[f] = get(perFunction, f, 0) + 1
    names[t] = Symbol(f, "__c", perFunction[f])
  end
  #= the calls through their functions, the inner ones first =#
  _callsSpecialized!(code, names, functions)
  #= the definitions: after the last of the model's functions =#
  local definitions::Vector{Any} = Any[]
  for t in chosen
    local parameters::Vector{Symbol} = _templateParameters(t)
    #= not inlined where it is called (the meta form: `stripBeginBlocks` leaves `@noinline`'s function no block) =#
    push!(definitions, :(function $(names[t])($(parameters...))
                           $(Expr(:meta, :noinline))
                           return @inline $t
                         end))
  end
  local at::Union{Nothing, Int} = findlast(a -> _definesOneOf(a, functions), code.args)
  at === nothing && (at = 0)
  splice!(code.args, (at + 1):at, definitions)
  return code
end

"The templates of the calls of `functions` in `x` with enough literals (`_callTemplate`): how many calls have each, and their order."
function _countTemplates!(sites::Dict{Expr, Int}, order::Vector{Expr}, @nospecialize(x::Any), functions::Set{Symbol})::Nothing
  x isa Expr || return nothing
  if x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in functions
    #= no template for a call of fewer arguments than the literals it needs =#
    local t::Union{Nothing, Tuple{Expr, Vector{Any}, Int}} =
      length(x.args) > SPECIALIZED_CALL_LITERALS ? _callTemplate(x) : nothing
    if t !== nothing && t[3] >= SPECIALIZED_CALL_LITERALS
      local n::Int = get(sites, t[1], 0)
      n == 0 && push!(order, t[1])
      sites[t[1]] = n + 1
    end
  end
  for a::Any in x.args
    _countTemplates!(sites, order, a, functions)
  end
  return nothing
end

"`x` with its calls of the templates `names` through their functions, the inner ones first."
function _callsSpecialized!(@nospecialize(x::Any), names::Dict{Expr, Symbol}, functions::Set{Symbol})::Any
  x isa Expr || return x
  for i in eachindex(x.args)
    x.args[i] = _callsSpecialized!(x.args[i], names, functions)
  end
  #= a template has at least `SPECIALIZED_CALL_LITERALS` arguments (`_countTemplates!`) =#
  (x.head === :call && length(x.args) > SPECIALIZED_CALL_LITERALS && x.args[1] isa Symbol &&
   (x.args[1]::Symbol) in functions) || return x
  local t::Union{Nothing, Tuple{Expr, Vector{Any}, Int}} = _callTemplate(x)
  t === nothing && return x
  local name::Union{Nothing, Symbol} = get(names, t[1], nothing)
  return name === nothing ? x : Expr(:call, name, t[2]...)
end

"The parameters `_v1`, `_v2`, ... of the template `t` (`_callTemplate`), in order."
function _templateParameters(t::Expr)::Vector{Symbol}
  local found::Vector{Symbol} = Symbol[]
  for a in @view t.args[2:end]
    if a isa Symbol && startswith(String(a), "_v")
      push!(found, a)
    elseif a isa Expr && a.head === :vect
      for e in a.args
        (e isa Symbol && startswith(String(e), "_v")) && push!(found, e)
      end
    end
  end
  return found
end

"Whether the statement `x` of a module's code defines one of the functions `functions` (`_definedFunctionNames`)."
function _definesOneOf(@nospecialize(x::Any), functions::Set{Symbol})::Bool
  x isa Expr || return false
  x.head === :function && return _functionName(x) in functions
  (x.head === :const && length(x.args) == 1 && x.args[1] isa Expr && x.args[1].head === :(=)) &&
    return x.args[1].args[1] in functions
  x.head in (:block, :toplevel, :macrocall) && return any(a -> _definesOneOf(a, functions), x.args)
  return false
end

"""
Whether `x` is an array written out of number literals only: `[0.0, 0.0, 1.0]`, `[1.0 0.0; 0.0 1.0]`, `[1 2 3]`
(`:vect`, `:vcat`, `:hcat`, rows `:row`).
"""
function _literalArrayExpr(@nospecialize(x::Any))::Bool
  (x isa Expr && x.head in (:vect, :vcat, :hcat)) || return false
  return all(e::Any -> e isa Real || (e isa Expr && e.head === :row && all(r::Any -> r isa Real, e.args)), x.args) &&
         !isempty(x.args)
end

"""
    _literalArrayConstants(code, functions) -> Expr

The model's code `code` with each array of number literals (`_literalArrayExpr`) passed to a model function
(`functions`), directly or in a record (a tuple), read from a constant of the module (`_LIT1`, `_LIT2`, ...; one per
array), defined at the module's start (`ColdCode` and `StartCode` import it). Such an array was code to compile and an
allocation at each call: MSL EngineV6's `resolveDyade1([0.0 1.0 0.0; 1.0 -0.0 0.0; 0.0 0.0 -1.0], [0.0, 0.0, 0.0], ...)`
in the solver's functions, Media's `h_Tlow(("H2O", 0.01801528, ..., [-39479.6083, ...], [...], ...), T)` in the model's
functions (MoistAir's `h_pTX`, called at each iteration of `solveOneNonlinearEquation`: 150 kB per right-hand side of
RoomCO2WithControls). A model function writes into no input (MLS 12.2: inputs are read-only; an external C function's
are `const`; the code of the model's functions copies an array assigned whole). The specialized functions
(`_specializedCalls`, where the compiler folds the literals) are left as they are.
"""
function _literalArrayConstants(code::Expr, functions::Set{Symbol})::Expr
  isempty(functions) && return code
  local constants::Dict{Expr, Symbol} = Dict{Expr, Symbol}()
  local order::Vector{Expr} = Expr[]
  local constant!(a::Expr)::Symbol = get!(constants, a) do
    push!(order, a)
    Symbol("_LIT", length(order))
  end
  _literalArraysAsConstants!(code, functions, constant!)
  isempty(order) && return code
  local definitions::Vector{Any} = Any[:(const $(constants[a]) = $a) for a in order]
  splice!(code.args, 1:0, definitions)
  return code
end

"The literal arrays of the arguments of the calls of `functions` in `x` as constants (`constant!`), and those its functions copy."
function _literalArraysAsConstants!(x::Expr, functions::Set{Symbol}, constant!::F)::Nothing where {F}
  _isSpecializedFunction(x) && return nothing
  x.head in (:->, :function) && _uncopiedConstantLocals!(x, functions, constant!)
  if x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in functions
    for i::Int in 2:length(x.args)
      _literalArgument!(x, i, constant!)
    end
  end
  for a::Any in x.args
    a isa Expr && _literalArraysAsConstants!(a, functions, constant!)
  end
  return nothing
end

"""
The literal arrays of the argument `i` of `x` as constants: the argument itself or the fields of a record (a tuple, nested;
splatted: `h_Tlow(("H2O", 0.01801528, ..., [-39479.6083, ...], ...)..., T)`).
"""
function _literalArgument!(x::Expr, i::Int, constant!::F)::Nothing where {F}
  local a::Any = x.args[i]
  if _literalArrayExpr(a)
    x.args[i] = constant!(a::Expr)
  elseif a isa Expr && (a::Expr).head in (:tuple, :...)
    for j::Int in eachindex((a::Expr).args)
      _literalArgument!(a::Expr, j, constant!)
    end
  end
  return nothing
end

"""
    _uncopiedConstantLocals!(f, functions, constant!)

The locals of the function `f` (`:->`, `:function`) that hold a copy of literals (`local a = Base.copy([-7.85951783,
...])`: MSL Media's protected constant arrays, `saturationPressureLiquid`'s `a` and `n`, 224 B at each call) and that
`f` only reads (`_onlyReads`): the literals themselves, not copied at each call. An array value in the code is taken as
it is; an array written out (`_literalArrayExpr`) becomes a constant of the module (`constant!`). Where the local is
bound once, its reads at literal indices are the values (`r1 ^ n[3]` as `r1 ^ 3.0`: the compiler takes the power's
integer case at compile time; RoomCO2WithControls' right-hand side 23.8 to 20.4 µs), and a local read so only is not
kept.
"""
function _uncopiedConstantLocals!(f::Expr, functions::Set{Symbol}, constant!::F)::Nothing where {F}
  local found::Vector{Expr} = _copiedLiterals!(Expr[], f)
  for assignment::Expr in found
    local name::Symbol = assignment.args[1]::Symbol
    _onlyReads(f, name, functions) || continue
    local literal::Any = (assignment.args[2]::Expr).args[2]
    #= its elements at literal indices (`n[3]`) the values themselves, where it is bound once: `r1 ^ 3.0` =#
    local values::Union{Nothing, Array} = literal isa Array ? literal :
                                          (literal::Expr).head === :vect ? Any[e for e in (literal::Expr).args] : nothing
    if values !== nothing && _bindingCount(f, name) == 1
      _elementsInlined!(f, name, values)
      if !_mentionsOutside(f, name, assignment)
        assignment.args[2] = nothing
        continue
      end
    end
    assignment.args[2] = literal isa Expr ? constant!(literal) : literal
  end
  return nothing
end

"The assignments of `x` that give a local a copy of literals (`local a = Base.copy([...])`), into `found`."
function _copiedLiterals!(found::Vector{Expr}, x::Expr)::Vector{Expr}
  if x.head === :local && length(x.args) == 1 && x.args[1] isa Expr && (x.args[1]::Expr).head === :(=)
    local assignment::Expr = x.args[1]::Expr
    local value::Any = assignment.args[2]
    if assignment.args[1] isa Symbol && value isa Expr && (value::Expr).head === :call && length((value::Expr).args) == 2 &&
       (value::Expr).args[1] == :(Base.copy) &&
       ((value::Expr).args[2] isa AbstractArray{<:Real} || _literalArrayExpr((value::Expr).args[2]))
      push!(found, assignment)
    end
  end
  for a::Any in x.args
    a isa Expr && _copiedLiterals!(found, a)
  end
  return found
end

"How often the code `x` binds `s` (`s = ...`, `local s = ...`, a `for` variable, a parameter)."
function _bindingCount(x::Expr, s::Symbol)::Int
  local n::Int = (x.head === :(=) && !isempty(x.args) && x.args[1] === s) ? 1 : 0
  #= a parameter of a closure or function of that name =#
  (x.head in (:->, :function) && !isempty(x.args) &&
   (x.args[1] === s || (x.args[1] isa Expr && _mentionsOutside(x.args[1]::Expr, s, x)))) && (n += 1)
  for a::Any in x.args
    a isa Expr && (n += _bindingCount(a::Expr, s))
  end
  return n
end

"The reads `s[i]`, `s[i, j]` of the array `values` named `s` in `x` at literal indices in bounds: the values."
function _elementsInlined!(x::Expr, s::Symbol, values::Array)::Nothing
  for i::Int in eachindex(x.args)
    local a::Any = x.args[i]
    a isa Expr || continue
    local r::Expr = a::Expr
    if r.head === :ref && length(r.args) >= 2 && r.args[1] === s && all(k::Any -> k isa Int, @view r.args[2:end]) &&
       checkbounds(Bool, values, (r.args[2:end]::Vector{Any})...)
      local v::Any = values[(r.args[2:end]::Vector{Any})...]
      if v isa Real
        x.args[i] = v
        continue
      end
    end
    _elementsInlined!(r, s, values)
  end
  return nothing
end

"Whether `x` mentions `s` outside the statement `definition`."
function _mentionsOutside(x::Expr, s::Symbol, definition::Expr)::Bool
  x === definition && return false
  for a::Any in x.args
    (a === s || (a isa Expr && _mentionsOutside(a::Expr, s, definition))) && return true
  end
  return false
end

"""
Whether the code `x` only reads the array `s`: its elements (`s[i]`, not on the left of an assignment), its size
(`size`, `length`), an argument of a model function (`functions`; MLS 12.2: inputs are read-only). Any other use (a
write into it, another name for it, a return of it, an argument of another function) is not a read only.
"""
function _onlyReads(x::Expr, s::Symbol, functions::Set{Symbol})::Bool
  for i::Int in eachindex(x.args)
    local a::Any = x.args[i]
    if a === s
      local read::Bool = (x.head === :ref && i == 1) || (x.head === :local) || (x.head === :(=) && i == 1) ||
                         (x.head === :call && i >= 2 && x.args[1] isa Symbol &&
                          ((x.args[1]::Symbol) in functions || x.args[1] === :size || x.args[1] === :length))
      read || return false
    elseif a isa Expr
      (i == 1 && (a::Expr).head === :ref && !isempty((a::Expr).args) && (a::Expr).args[1] === s &&
       endswith(String(x.head), "=")) && return false
      _onlyReads(a::Expr, s, functions) || return false
    end
  end
  return true
end

"Whether the statement `x` defines a specialized function (`f__c1`, `_specializedCalls`)."
_isSpecializedFunction(x::Expr)::Bool = x.head === :function && occursin(r"__c\d+$", String(_functionName(x)))

"""
    _expandedVectorDots(code) -> Expr

The code `code` with each scalar product of two vectors written out (`vectorDot([a, b], [c, d])`, `sum([a, b] .* [c,
d])` at each call: two vectors and their product allocated) as the sum of the products, `a * c + b * d`. MSL MoistAir's
`h_pTX`: `vectorDot([h_Tlow(H2O, T), h_Tlow(Air, T)], [X_steam, X_air])`, 240 B at each call. Only for fewer than 16
elements: there `sum` adds from the left (`(p1 + p2) + p3`), as `+(p1, p2, p3)` does, the same value to the bit.
"""
function _expandedVectorDots(code::Expr)::Expr
  _expandVectorDots!(code)
  return code
end

"The scalar product's function as the generated code names it (`_expandVectorDots!`)."
const _VECTOR_DOT = :(OMBackend.CodeGeneration.vectorDot)

"The scalar products in `x` written out (`_expandedVectorDots`)."
function _expandVectorDots!(x::Expr)::Nothing
  for i::Int in eachindex(x.args)
    local a::Any = x.args[i]
    a isa Expr || continue
    _expandVectorDots!(a::Expr)
    local c::Expr = a::Expr
    if c.head === :call && length(c.args) == 3 && c.args[1] isa Expr && c.args[1] == _VECTOR_DOT &&
       _writtenOutVector(c.args[2]) && _writtenOutVector(c.args[3]) &&
       length((c.args[2]::Expr).args) == length((c.args[3]::Expr).args) && length((c.args[2]::Expr).args) < 16
      local products::Vector{Any} = Any[Expr(:call, :*, l, r) for (l, r) in zip((c.args[2]::Expr).args, (c.args[3]::Expr).args)]
      x.args[i] = length(products) == 1 ? products[1] : Expr(:call, :+, products...)
    end
  end
  return nothing
end

"Whether `x` is a vector written out element by element (`[a, b]`), none of them splatted (`v...`)."
_writtenOutVector(@nospecialize(x::Any))::Bool =
  x isa Expr && x.head === :vect && !isempty(x.args) &&
  !any(e::Any -> e isa Expr && (e.head === :... || e.head === :parameters), x.args)

"""
    _cheaperLiteralArithmetic!(code) -> Expr

The code `code` with the operations on a literal written as their cheaper equal, the same value to the bit, also in
the model's functions (the solver's functions have `_power` from their IR already):
- `a / c` with `c` a power of two (`a / 2.0`, MSL 4.1.0: 18313; `/ 4.0` 622, `/ 8.0` 207, `/ 1.0` 1097) as
  `a * (1 / c)`: a division costs about four times a product, and multiplying by `2^-k` rounds as dividing by `2^k`
  does (both are the exact quotient rounded, `c` and `1 / c` normal numbers);
- `b ^ e` with `e` an integer from -8 to 8 (`_power`).
"""
function _cheaperLiteralArithmetic!(code::Expr)::Expr
  _cheaperArithmetic!(code)
  return code
end

"The operations on a literal in `x` as their cheaper equal (`_cheaperLiteralArithmetic!`)."
function _cheaperArithmetic!(x::Expr)::Nothing
  for i::Int in eachindex(x.args)
    local a::Any = x.args[i]
    a isa Expr || continue
    _cheaperArithmetic!(a::Expr)
    local c::Expr = a::Expr
    (c.head === :call && length(c.args) == 3) || continue
    if c.args[1] === :/ && _powerOfTwo(c.args[3])
      x.args[i] = Expr(:call, :*, c.args[2], 1.0 / Float64(c.args[3]::Real))
    elseif c.args[1] === :^ && _smallIntegerExponent(c.args[3])
      x.args[i] = _power(c.args[2], c.args[3])
    end
  end
  return nothing
end

"Whether `c` is a Float64 or Int literal `±2^k` with `c` and `1 / c` normal numbers (`_cheaperLiteralArithmetic!`)."
function _powerOfTwo(@nospecialize(c::Any))::Bool
  (c isa Float64 || (c isa Int && c != 0)) || return false
  local f::Float64 = Float64(c::Union{Float64, Int})
  (isfinite(f) && f != 0.0) || return false
  local m::Float64 = abs(f)
  return m == 2.0^exponent(m) && -1022 <= exponent(m) <= 1022
end
