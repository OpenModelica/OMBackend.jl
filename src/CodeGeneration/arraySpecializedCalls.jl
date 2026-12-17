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
  local template::Expr = Expr(:call, call.args[1])
  local values::Vector{Any} = Any[]
  local literals::Int = 0
  local parameter = (@nospecialize(x::Any)) -> (push!(values, x); Symbol("_v", length(values)))
  for a in @view call.args[2:end]
    (a isa Expr && a.head in (:..., :parameters, :kw)) && return nothing
    if _literalArgument(a)
      literals += 1
      push!(template.args, a)
    elseif a isa Expr && a.head === :vect && !any(e -> e isa Expr && e.head === :..., a.args)
      push!(template.args, Expr(:vect, Any[_literalArgument(e) ? e : parameter(e) for e in a.args]...))
    else
      push!(template.args, parameter(a))
    end
  end
  isempty(values) && return nothing
  return (template, values, literals)
end

"The names the definitions `defs` of a model's functions give them: `const f = (args...) -> ...` and `function f(args...)`."
function _definedFunctionNames(defs::Vector{Any})::Set{Symbol}
  local names::Set{Symbol} = Set{Symbol}()
  local scan!(@nospecialize(x::Any))::Nothing = begin
    x isa Expr || return nothing
    if x.head === :function
      local name::Symbol = _functionName(x)
      name === Symbol("") || push!(names, name)
    elseif x.head === :const && length(x.args) == 1 && x.args[1] isa Expr && x.args[1].head === :(=) &&
           x.args[1].args[1] isa Symbol
      push!(names, x.args[1].args[1]::Symbol)
    elseif x.head in (:block, :toplevel, :macrocall)
      foreach(scan!, x.args)
    end
    return nothing
  end
  foreach(scan!, defs)
  return names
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
  local count!(@nospecialize(x::Any))::Nothing = begin
    x isa Expr || return nothing
    if x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in functions
      local t = _callTemplate(x)
      if t !== nothing && t[3] >= SPECIALIZED_CALL_LITERALS
        haskey(sites, t[1]) || push!(order, t[1])
        sites[t[1]] = get(sites, t[1], 0) + 1
      end
    end
    foreach(count!, x.args)
    return nothing
  end
  count!(code)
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
  local rewrite(@nospecialize(x::Any))::Any = begin
    x isa Expr || return x
    for i in eachindex(x.args)
      x.args[i] = rewrite(x.args[i])
    end
    (x.head === :call && x.args[1] isa Symbol && (x.args[1]::Symbol) in functions) || return x
    local t = _callTemplate(x)
    (t === nothing || !haskey(names, t[1])) && return x
    return Expr(:call, names[t[1]], t[2]...)
  end
  rewrite(code)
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
