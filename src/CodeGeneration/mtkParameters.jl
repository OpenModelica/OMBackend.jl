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

#= MTK code generation: parameter equations, arrays, assignments and data structures. =#

#= A parameter binding in Julia (createParameterEquationsMTK, createParameterAssignmentsMTK).
   An element of the result of a call with literal arguments, `p[i, j] = f(...)[i, j]` (an
   array parameter scalarized), reads one evaluation of the call: `_parameterCalls`, a local
   of the model function, by the call's hash (of the SimCode call: its generated code's text
   carried the code generator's line numbers). Every element called it (Buildings'
   TemperatureResponseMatrix: 152 calls of an impure function that computes a g-function
   and writes a file, 15 s each); a binding is evaluated once. =#
"""
`bindExp`: a binding, or a start value (a parameter without a binding).
"""
function _parameterBindingExpr(@nospecialize(bindExp::SC.Exp), simCode::SC.SIM_CODE)
  local e = Base.ScopedValues.@with(MTK_CodeGenerationUtil.IFELSE_CALL_BRANCHES => true, expToJuliaExpMTK(bindExp, simCode))
  _isLiteralCallElement(bindExp) || return e
  #= the indexing, inside the quote blocks of the translation =#
  local ref = _singleBlockPayload(e)
  (ref isa Expr && ref.head === :ref && ref.args[1] isa Expr) || return e
  local callExpr = ref.args[1]
  ref.args[1] = :(get!(() -> $callExpr, _parameterCalls, $(hash((bindExp::SC.ASUB).exp))))
  return e
end

"""
f(...)[i, ...] with literal arguments and subscripts.
"""
_isLiteralCallElement(@nospecialize(e::SC.Exp))::Bool =
  e isa SC.ASUB && e.exp isa SC.CALL && all(_isLiteralExp, e.exp.args) && all(s -> s isa SC.ICONST, e.subs)

"""
A parameter's value: its binding, else its start (a literal or an expression of other
parameters: MSL 4.1.0's lightning examples), else 0.0.
"""
function _parameterValueExp(simVar::SC.SIMVAR)::SC.Exp
  local k = simVar.varKind::SC.PARAMETER
  k.bindExp === nothing || return k.bindExp
  return something(simVar.attributes.start, SC.RCONST(0.0))
end

"""
    createParameterEquationsMTK(parameters, simCode)

The parameters' values as `p => value` pairs (a String parameter skipped). Both sides of a
pair are wrapped with `Symbolics.wrap` to keep the pair element type at `Pair{Num, Num}`:
without the left wrap MTK failed `convert(Pair{Num}, Pair{BasicSymbolicImpl{SymReal},
Float64})` where the parameter symbol resolves to a bare `BasicSymbolic` (SpeedControlledDCPM);
`Symbolics.wrap` is a no-op on a `Num`. An Integer or Boolean value as a float.
"""
function createParameterEquationsMTK(parameters::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local parameterEquations::Vector{Expr} = Vector{Expr}(undef, length(parameters))
  local n::Int = 0
  local ht::SC.HT = simCode.stringToSimVarHT
  for param::String in parameters
    local simVar = last(ht[param])
    if simVar.varKind isa SC.STRING
      @warn "String parameter $(param) found in numeric parameter list; skipping."
      continue
    end
    simVar.varKind isa SC.PARAMETER ||
      throw(ErrorException("Unknown SimVarType for parameter: " * string(param) * " of type: " * string(simVar.varKind)))
    local bindExp = _parameterValueExp(simVar)
    n += 1
    parameterEquations[n] = if isIntOrBool(bindExp)
      quote
        $(LineNumberNode(@__LINE__, "$param eq"))
        Symbolics.wrap($(Symbol(simVar.name))) => Symbolics.wrap(float($(_parameterBindingExpr(bindExp, simCode))))
      end
    else
      :(Symbolics.wrap($(Symbol(simVar.name))) => Symbolics.wrap($(_parameterBindingExpr(bindExp, simCode))))
    end
  end
  return resize!(parameterEquations, n)
end

"""
  Creates array parameter definitions for MTK.
  Array parameters (e.g. record fields like R_T::Real[3,3]) are created as
  concrete Julia arrays assigned to their symbol names, so that the generated
  algorithmic functions can subscript into them.
"""
function createArrayParametersMTK(arrayParameters::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local exprs::Vector{Expr} = Vector{Expr}(undef, length(arrayParameters))
  local n::Int = 0
  local ht::SC.HT = simCode.stringToSimVarHT
  for param::String in arrayParameters
    local simVar::SC.SIMVAR = last(ht[param])
    SC.isArrayParameter(simVar) || continue
    n += 1
    local bindExp::Union{Nothing, SC.Exp} = (simVar.varKind::SC.PARAMETER).bindExp
    if bindExp !== nothing
      exprs[n] = :($(Symbol(simVar.name)) = $(expToJuliaExpMTK(bindExp, simCode)))
      continue
    end
    #= AUDIT (ombackend-bug-audit-2026-06-05 #12): no binding expression. Mirror the scalar
       parameter paths (createParameterEquationsMTK / createParameterArray) and consult the
       declared start attribute before defaulting to zeros, so an unbound array parameter
       carrying a non-zero array-literal start is not silently materialized as all zeros. Only
       an explicit array-literal start is emitted directly (a scalar/other start has ambiguous
       broadcast shape); anything else falls through to a warned zeros materialization so the
       gap is attributable. =#
    local start = simVar.attributes.start
    if start isa SC.ARRAY_EXP
      exprs[n] = :($(Symbol(simVar.name)) = $(expToJuliaExpMTK(start, simCode)))
    else
      @warn "[MTK GEN: createArrayParametersMTK] array parameter $(simVar.name): no binding and no array-literal start; materializing as zeros($(simVar.dims)). Any function subscripting it computes with zeros."
      exprs[n] = :($(Symbol(simVar.name)) = zeros(Float64, $(simVar.dims...)))
    end
  end
  return _shareIndexedCalls(resize!(exprs, n), "sharedArrayCall#")
end

"""
The binding the model function assigns a parameter (createParameterAssignmentsMTK),
or nothing. A tunable parameter stays the symbolic @parameters variable: a parameter
bound to it (`rate = 3 * k`) then lowers to a symbolic expression, so changing k
changes rate too. One without a binding (a free parameter, fixed = false) is
computed by the initialization.
"""
function _assignedBinding(param::String, ht::SC.HT)::Union{Nothing, SC.Exp}
  OMBackend.isTunableParameter(param) && return nothing
  local simVar::SC.SIMVAR = last(ht[param])
  return SC.isScalarParameter(simVar) ? (simVar.varKind::SC.PARAMETER).bindExp : nothing
end

"""
The parameters the model function assigns no value: the equations and the other
parameters' bindings refer to them by name, as the symbolic parameters.
"""
unassignedParameters(parameters::Vector{String}, simCode::SC.SIM_CODE)::Set{Symbol} =
  Set{Symbol}(Symbol(p) for p in parameters if _assignedBinding(p, simCode.stringToSimVarHT) === nothing)

"""
  Creates parameters assignments *(:=) on a MTK parameters compatible format.
"""
function createParameterAssignmentsMTK(parameters::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local parameterEquations::Vector{Expr} = Vector{Expr}(undef, length(parameters))
  local n::Int = 0
  local ht::SC.HT = simCode.stringToSimVarHT
  for param::String in parameters
    local bindExp = _assignedBinding(param, ht)
    bindExp === nothing && continue
    local simVar = last(ht[param])
    #= Solution for https://github.com/SciML/ModelingToolkit.jl/issues/991 =#
    #TODO: Is this workaround still relevant? John 2023-02-22
    local expr = if isIntOrBool(bindExp)
      quote
        $(LineNumberNode(@__LINE__, "$param eq"))
        $(Symbol(simVar.name)) = float($(_parameterBindingExpr(bindExp, simCode)))
      end
    else
      quote
        $(LineNumberNode(@__LINE__, "$param eq"))
        $(Symbol(simVar.name)) = $(_parameterBindingExpr(bindExp, simCode))
      end
    end
    n += 1
    parameterEquations[n] = expr
  end
  return _shareIndexedCalls(resize!(parameterEquations, n), "sharedCall#")
end

"Heads whose parts are evaluated conditionally, repeatedly, later or in a scope of their own: a call inside them is not
shared."
const _UNSHARED_HEADS = (:if, :elseif, :&&, :||, :->, :function, :let, :for, :while, :try, :generator, :comprehension,
                         :typed_comprehension, :quote, :macrocall, :struct, :module)

"Whether a call inside `x` is not shared: `x` has a head of `_UNSHARED_HEADS` or defines a function (`f(x) = ...`)."
_unshared(x::Expr)::Bool = x.head in _UNSHARED_HEADS || (x.head === :(=) && x.args[1] isa Expr && (x.args[1]::Expr).head === :call)

"Whether `x` reads or assigns one of `names`."
function _mentionsAny(@nospecialize(x::Any), names::Set{Symbol})::Bool
  x isa Symbol && return x in names
  x isa Expr || return false
  for a in x.args
    _mentionsAny(a, names) && return true
  end
  return false
end

"`counts` of the calls that `x` indexes (`f(...)[i, ...]`), outside the parts in `_UNSHARED_HEADS`."
function _countIndexedCalls!(counts::Dict{Expr, Int}, @nospecialize(x::Any))::Nothing
  (x isa Expr && !_unshared(x)) || return nothing
  if x.head === :ref
    local c = _singleBlockPayload(x.args[1])
    c isa Expr && c.head === :call && (counts[c] = get(counts, c, 0) + 1)
  end
  for a in x.args
    _countIndexedCalls!(counts, a)
  end
  return nothing
end

"""
`x` with each call indexed more than once (`counts`) replaced by its local; the assignment of a local new to `locals`
pushed to `hoisted`, after those of the shared calls in its arguments.
"""
function _replaceIndexedCalls(@nospecialize(x::Any), counts::Dict{Expr, Int}, locals::Dict{Expr, Symbol},
                              hoisted::Vector{Expr}, prefix::String, number::Base.RefValue{Int})
  (x isa Expr && !_unshared(x)) || return x
  local args = Any[_replaceIndexedCalls(a, counts, locals, hoisted, prefix, number) for a in x.args]
  if x.head === :ref
    local c = _singleBlockPayload(x.args[1])
    if c isa Expr && c.head === :call && get(counts, c, 0) >= 2
      local v = get(locals, c, nothing)
      if v === nothing
        v = locals[c] = Symbol(prefix, number[] += 1)
        push!(hoisted, Expr(:(=), v, args[1]))
      end
      args[1] = v
    end
  end
  return _exprOfArgs(x.head, args)
end

"""
    _shareIndexedCalls(statements, prefix)

The statements of the model function, with a call that they index more than once (`x[1] = f(a)[1]`,
`x[2] = f(a)[2]`, or the elements of one array literal) assigned once to a local (`prefix` and a number) before the
first statement that reads it; they index the local. The call and its arguments were written, and evaluated, once per
element, and the size of the model function made its lowering slow.
"""
function _shareIndexedCalls(statements::Vector{Expr}, prefix::String)::Vector{Expr}
  local counts = Dict{Expr, Int}()
  foreach(s -> _countIndexedCalls!(counts, s), statements)
  any(>(1), values(counts)) || return statements
  local locals = Dict{Expr, Symbol}()
  local out = Expr[]
  sizehint!(out, length(statements))
  local number = Base.RefValue{Int}(0)
  for s in statements
    #= the assignments of the new locals onto `out`, before the statement =#
    local r = _replaceIndexedCalls(s, counts, locals, out, prefix, number)
    push!(out, r)
    isempty(locals) && continue
    #= a statement that assigns a name a shared call reads ends that share: the calls after it read the new value (the
       assignments are not in the order of their dependencies) =#
    local assigned = _assignedNames(s)
    isempty(assigned) || filter!(p -> !_mentionsAny(first(p), assigned), locals)
  end
  return out
end

"The names that the statement `s` assigns (`x = ...`, in its blocks)."
function _assignedNames(s::Expr)::Set{Symbol}
  return _assignedInBlocks!(Set{Symbol}(), s)
end

"The names that `x` assigns, into `names` (`_assignedNames`)."
function _assignedInBlocks!(names::Set{Symbol}, @nospecialize(x::Any))::Set{Symbol}
  x isa Expr || return names
  if x.head === :(=) && x.args[1] isa Symbol
    push!(names, x.args[1]::Symbol)
  elseif x.head === :block
    for a in x.args
      _assignedInBlocks!(names, a)
    end
  end
  return names
end

"""
  createStringParameterAssignments(simCode) -> Vector{Expr}
Emit one module-level Julia assignment per Modelica `String` parameter, e.g.
```julia
table2_combiTimeTable_fileName = "NoName"
lossTable_fileName = "NoName"
```
"""
function createStringParameterAssignments(simCode::SC.SIM_CODE)::Vector{Expr}
  local exprs::Vector{Expr} = Expr[]
  local emitted = Set{String}()
  #= Variables the SimCode passes eliminated (aliases, folded equations): no
     longer in the table, and not bound at module level either. =#
  local eliminated = union(OrderedSet{String}(simCode.eliminatedVariables),
                           OrderedSet{String}(a.eliminatedName for a in simCode.aliasMap))
  #= at module level the model's functions are CodeGeneration's (Buildings' ShaGFunction:
     a String parameter bound to a function's SHA) =#
  local funcNames = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  #= the parameters that cannot be computed at module level (_emitDataStructureParameter!) =#
  local failed = Set{String}()
  for (varName::String, entry::Tuple{Int, SC.SIMVAR}) in simCode.stringToSimVarHT
    varName in emitted && continue
    OMBackend.isTunableParameter(varName) && continue
    local simVar::SC.SIMVAR = last(entry)
    local k = simVar.varKind
    local bindExp = k isa SC.STRING ? k.bindExp :
      (SC.hasBindingExp(simVar) && _isLiteralBind(k.bindExp)) ? k.bindExp : nothing
    #= A String variable set by an equation (`s = if time > 0.5 then "ab"
       else "abc"`) was assigned nowhere: an UndefVarError at module load. =#
    bindExp === nothing && simVar.varKind isa SC.STRING &&
      OMBackend.unsupported("a String variable set by an equation", varName)
    bindExp === nothing && continue
    #= A String kind is a String parameter, but also a String variable: one
       reading time or a variable changes during the simulation, assigned here
       once (`t` undefined at module level). A String it reads is checked on
       its own. =#
    if simVar.varKind isa SC.STRING
      local reads = SC.allCrefNames(bindExp)
      local varying = _expMentionsTime(bindExp) || any(reads) do c
        local e = get(simCode.stringToSimVarHT, c, nothing)
        e !== nothing && last(e).varKind isa Union{SC.STATE, SC.STATE_DERIVATIVE, SC.ALG_VARIABLE, SC.DISCRETE, SC.INPUT}
      end
      varying && OMBackend.unsupported("a String variable that changes during the simulation", varName)
      local gone = [c for c in reads if c in eliminated]
      isempty(gone) || OMBackend.unsupported("a String variable that reads an eliminated variable",
                                             varName * ": " * join(gone, ", "))
      #= the computed parameters it reads at module level first, each after what it reads (Buildings' SHAgfun, the
         SHA of the borehole coordinates computeCoordinates gives: UndefVarError at module load before) =#
      for r::String in reads
        _emitDataStructureParameter!(exprs, r, simCode, emitted, Set{String}(), failed, funcNames)
      end
    end
    #= Only emit literal bindings at module level. Computed defaults / cross-
       parameter refs cannot be safely lowered before MTK builds `pars`. The
       DATA_STRUCTURE_ASSIGNMENTS at module top reference these names (e.g.
       CombiTimeTable's `startTime` / `shiftTime` / `fileName`); without an
       emission step, loading the module raises UndefVarError. =#
    local rhs = try
      expToJuliaExpMTK(bindExp, simCode)
    catch _e
      OMBackend._fallback(_e, :stringParameterBinding; only = UnsupportedLowering, impact = :result)
      continue
    end
    #= and the names its lowered form reads: a whole array is read by its elements, resolved through their aliases
       (Buildings' ChillerBorefield: the borefield data's cooBor, the elements of the model's cooBor[i][j], an
       UndefVarError at module load) =#
    if simVar.varKind isa SC.STRING
      for r::String in _tableNamesRead(rhs, simCode)
        _emitDataStructureParameter!(exprs, r, simCode, emitted, Set{String}(), failed, funcNames)
      end
    end
    rhs isa Expr && !isempty(funcNames) && qualifyModelicaFunctions!(rhs, funcNames)
    push!(exprs, :( $(Symbol(simVar.name)) = $(rhs) ))
    push!(emitted, varName)
  end
  append!(exprs, _dataStructureParameterPrelude(simCode, emitted))
  return exprs
end

"""
The names of the table's variables the lowered Julia expression `ex` reads, in their order.
"""
function _tableNamesRead(@nospecialize(ex), simCode::SC.SIM_CODE)::Vector{String}
  local out = OrderedSet{String}()
  _collectTableNames!(out, ex, simCode)
  return collect(out)
end

function _collectTableNames!(out::OrderedSet{String}, @nospecialize(x), simCode::SC.SIM_CODE)::Nothing
  if x isa Symbol
    local s = String(x)
    haskey(simCode.stringToSimVarHT, s) && push!(out, s)
  elseif x isa Expr
    for a in x.args
      _collectTableNames!(out, a, simCode)
    end
  end
  return nothing
end

"""
Parameters with a computed binding that a DATA_STRUCTURE's binding reads (MSL 4.1
CombiTimeTable's isCsvExt from its file name, an argument of the table's constructor):
at module level as well, each after what it reads; a parameter that reads anything
else (a variable, an array or another data structure) is left as it was.
"""
function _dataStructureParameterPrelude(simCode::SC.SIM_CODE, emitted::Set{String})::Vector{Expr}
  local ht = simCode.stringToSimVarHT
  local out = Expr[]
  local visiting = Set{String}()
  #= a parameter that cannot be computed at module level (it reads a variable, or its binding
     does not lower): not tried again from each parameter that reads it =#
  local failed = Set{String}()
  #= at module level the model's functions are CodeGeneration's (qualifyModelicaFunctions!) =#
  local funcNames::OrderedSet{Symbol} = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  for (_, (_, sv)) in ht
    (sv.varKind isa SC.DATA_STRUCTURE && sv.varKind.bindExp !== nothing) || continue
    for nm::String in SC.allCrefNames(sv.varKind.bindExp)
      _emitDataStructureParameter!(out, nm, simCode, emitted, visiting, failed, funcNames)
    end
  end
  return out
end

"""
The assignment of the parameter `nm` (`_dataStructureParameterPrelude`), after those of the parameters its binding
reads, onto `out`: whether `nm` is computed (`emitted`). `visiting`: the parameters on the way to it (a cycle);
`failed`: those that cannot be computed at module level.
"""
function _emitDataStructureParameter!(out::Vector{Expr}, nm::String, simCode::SC.SIM_CODE, emitted::Set{String},
                                      visiting::Set{String}, failed::Set{String}, funcNames::OrderedSet{Symbol})::Bool
  nm in emitted && return true
  (nm in visiting || nm in failed) && return false
  local e = get(simCode.stringToSimVarHT, nm, nothing)
  e === nothing && return false
  local sv = last(e)
  (SC.isScalarParameter(sv) && !OMBackend.isTunableParameter(nm)) || return false
  local b = sv.varKind.bindExp
  b === nothing && return false
  push!(visiting, nm)
  local ok::Bool = true
  for r::String in SC.allCrefNames(b)
    ok = _emitDataStructureParameter!(out, r, simCode, emitted, visiting, failed, funcNames)
    ok || break
  end
  local rhs = ok ? OMBackend._tryOr(() -> expToJuliaExpMTK(b, simCode), nothing, :dataStructureParameterPrelude;
                                   only = UnsupportedLowering, impact = :result) : nothing
  delete!(visiting, nm)
  rhs === nothing && (push!(failed, nm); return false)
  rhs isa Expr && !isempty(funcNames) && qualifyModelicaFunctions!(rhs, funcNames)
  push!(out, :($(Symbol(sv.name)) = $(rhs)))
  push!(emitted, nm)
  return true
end

#= Emit the array parameters' bindings at module top so that DATA_STRUCTURE
   constructor calls (CombiTable / CombiTimeTable / ExternalObject) can
   reference them by their bare Julia name. Without this, the in-function
   emission via createArrayParametersMTK happens too late: it lives inside
   `function <Model>Model(tspan)`, while DATA_STRUCTURE_ASSIGNMENTS run at
   module load time. =#
"""
Whether `arr[idxs...] = val` stores `val` as it is: the indices within `arr`, `val` a value of
its element type (an integer-valued Real for Int, a Real for Float64, a Bool for Bool).
"""
function _storesElement(arr::Array{T}, idxs::Vector{Int}, @nospecialize(val))::Bool where {T}
  checkbounds(Bool, arr, idxs...) || return false
  T === Bool && return val isa Bool
  T === Int && return _isIntValue(val)
  return val isa Real
end

"A value `Int` converts exactly: an integer-valued Real within Int's range."
_isIntValue(@nospecialize(v))::Bool = v isa Integer || (v isa Real && isinteger(v) && typemin(Int) <= v <= typemax(Int))

"""
Module-level prelude for array parameters referenced by DATA_STRUCTURE
constructors. Two cases:

  1. The HT carries a single array parameter entry with a literal-array bind.
     Emit `name = <array-expr>` directly.
  2. The HT carries scalarized entries (e.g. `tableData[1][1]`,
     `tableData[1][2]`, ..., `tableData[3][2]`) and the parent name has no
     bind of its own. Reconstruct an N-dim Julia matrix from the scalar
     element bindings and emit `tableData = <reconstructed>`. Required
     because ExternalObject constructors (CombiTable, CombiTimeTable, ...)
     appear at module top and reference the parent array name.
"""
function createArrayParameterPrelude(simCode::SC.SIM_CODE)::Vector{Expr}
  local exprs::Vector{Expr} = Expr[]
  local ht::SC.HT = simCode.stringToSimVarHT

  #= Restrict the prelude to arrays actually referenced by DATA_STRUCTURE
     constructor calls. Emitting every array parameter at module top would
     shadow MTK's per-model parameter handling for arrays not needed at
     module-load time (e.g. body_r_CM in MultiBody models), perturbing the
     resulting integration trajectory. =#
  local neededBases::OrderedSet{String} = OrderedSet{String}()
  for (_, (_, simVar)) in ht
    (simVar.varKind isa SC.DATA_STRUCTURE && simVar.varKind.bindExp isa SC.CALL) &&
      SC.identifierNames!(neededBases, simVar.varKind.bindExp)
  end
  #= Also an array parameter an element of which the residual equations read (the array of the
     element's reference). This rescues `world_gravityArrowHead_lengthDirection[2]` and the
     cluster of MultiBody examples where `eliminateDeadParameters` / `eliminateConstantParameters`
     did not substitute the element (the array was kept as an array parameter but never emitted
     module-top), so MTK eval fails with `<name>[idx] not defined`.
     An element read whose array and itself are no variables is an orphan (the defensive fallback
     at the end), recorded here so that it is emitted even when no array is needed. =#
  local reads::Vector{SC.Read} = SC.Read[]
  foreach(eq -> SC.crefReads!(reads, eq.exp), simCode.residualEquations)
  local orphans::OrderedSet{String} = OrderedSet{String}()
  for r::SC.Read in reads
    local ref::Union{Nothing, SC.IR.ComponentRef} = r.cref.ref
    (r.dynamic || ref === nothing) && continue
    local array::SC.IR.ComponentRef = SC.IR.upToFirstSubscripted(ref)
    array === ref && continue
    local base::String = SC.identifierOf(simCode, array)
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, base, nothing)
    if entry !== nothing
      SC.isArrayParameter(last(entry)) && push!(neededBases, base)
    else
      local name::String = SC.crefName(r.cref)
      haskey(ht, name) || push!(orphans, name)
    end
  end
  if isempty(neededBases)
    for name in orphans
      push!(exprs, :( $(Symbol(name)) = 0.0 ))
    end
    return exprs
  end

  local emitted::OrderedSet{String} = OrderedSet{String}()
  for (varName::String, entry::Tuple{Int, SC.SIMVAR}) in ht
    local simVar::SC.SIMVAR = last(entry)
    local bindExp::Union{Nothing, SC.Exp} = SC.isArrayParameter(simVar) ? simVar.varKind.bindExp : nothing
    bindExp === nothing && continue
    varName ∈ neededBases || continue
    varName ∈ emitted && continue
    push!(emitted, varName)
    local rhs = try
      expToJuliaExpMTK(bindExp, simCode)
    catch _e
      OMBackend._fallback(_e, :arrayParameterBinding; only = UnsupportedLowering, impact = :result)
      continue
    end
    push!(exprs, :( $(Symbol(simVar.name)) = $(rhs) ))
  end

  #= A needed array whose elements are the variables (scalarized parameters): the elements by
     their references' indices, the array by its reference's identifier. =#
  local scalarGroups::Dict{String, Vector{Tuple{Vector{Int}, Any, Int}}} = Dict{String, Vector{Tuple{Vector{Int}, Any, Int}}}()
  for (_, entry::Tuple{Int, SC.SIMVAR}) in ht
    local simVar::SC.SIMVAR = last(entry)
    local ref::Union{Nothing, SC.IR.ComponentRef} = simVar.ref
    ref === nothing && continue
    local array::SC.IR.ComponentRef = SC.IR.upToFirstSubscripted(ref)
    #= an element of the array: subscripted on its last part only =#
    (array === ref || length(array.parts) != length(ref.parts)) && continue
    local baseName::String = SC.identifierOf(simCode, array)
    baseName ∈ neededBases || continue
    baseName ∈ emitted && continue
    local indices::Union{Nothing, Vector{Int}} = SC.IR.literalIndices(SC.IR.subscripts(ref))
    (indices === nothing || isempty(indices)) && continue
    #= A literal binding; one of an expression of parameters, its value at the build (MSL 4
       BearingFriction's ExternalCombiTable1D(table = tau_pos) with RobotR3's tau_pos = [0, Rv0
       / unitTorque; ...]: the table was undefined). =#
    local b = SC.isScalarParameter(simVar) ? simVar.varKind.bindExp : nothing
    local val = b === nothing ? nothing : b isa SC.NumberLiteral ? b.value : SC.valueAtBuildStart(b, simCode)
    val === nothing && continue
    push!(get!(() -> Tuple{Vector{Int}, Any, Int}[], scalarGroups, baseName),
          (indices, val, length(indices)))
  end

  for (baseName::String, entries::Vector{Tuple{Vector{Int}, Any, Int}}) in scalarGroups
    baseName ∈ emitted && continue
    local nDims::Int = entries[1][3]
    all(e -> e[3] == nDims, entries) || continue
    local maxIdx::Vector{Int} = zeros(Int, nDims)
    for (idxs, _, _) in entries
      for d in 1:nDims
        maxIdx[d] = max(maxIdx[d], idxs[d])
      end
    end
    local expectedCount::Int = prod(maxIdx)
    length(entries) == expectedCount || continue
    local elemType = isa(entries[1][2], Bool) ? Bool :
                     isa(entries[1][2], Integer) ? Int : Float64
    local arr = Array{elemType}(undef, maxIdx...)
    local complete::Bool = true
    for (idxs, val, _) in entries
      if !_storesElement(arr, idxs, val)
        complete = false
        break
      end
      arr[idxs...] = val
    end
    complete || continue
    push!(emitted, baseName)
    push!(exprs, :( $(Symbol(baseName)) = $(arr) ))
  end

  #= Defensive fallback: a residual reads an element `<name>[i]` whose array is no variable (no
     array parameter, no scalarized PARAMETER), so neither pass above emitted it. Observed for
     the `World` component's `gravityArrowHead.lengthDirection[2..3]` cluster
     on MultiBody examples (RollingWheel / Surfaces / RollingWheelSetDriving
     / ...): the frontend instantiates the parent record but never registers
     the per-index parameters as SimVars, so codegen leaks subscripted CREFs
     into the residual that point at nothing. Emit `var"<name>[i]" = 0.0`
     for every observed index — the codegen produces `Symbol("<name>[i]")`
     bindings, so the recovery variable has to be the bracketed name itself,
     not the parent. Default value 0.0 is wrong if the model actually uses
     the parameter dynamically, but for visualization-only constants
     (`gravityArrowHead`, axis arrows, ...) it is benign. =#
  for name in orphans
    push!(exprs, :( $(Symbol(name)) = 0.0 ))
  end

  return exprs
end

"""
    createDataStructureAssignments(dataStructureVariables, simCode; owner = simCode.name) -> Vector{Expr}

The module-level assignments of the data structures (records, external objects) named in
`dataStructureVariables`; an external object is registered under the model `owner`, whose build
frees it (a structural mode's are its model's).
"""
function createDataStructureAssignments(dataStructureVariables::Vector{String}, simCode::SC.SIM_CODE;
                                        owner::String = simCode.name)::Vector{Expr}
  local dsAssignments::Vector{Expr} = Expr[]
  #= Same Modelica-function name set used by rewriteEquations: needed to qualify
     bare calls (e.g. Modelica_Blocks_Types_ExternalCombiTimeTable_constructor)
     so they resolve to the OMBackend.CodeGeneration wrapper rather than failing
     with UndefVarError in the per-model module scope. Surfaces on every model
     using CombiTable / CombiTimeTable / ExternalObject constructors. =#
  local funcNames = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  local order = _DataStructureOrder(Set{String}(dataStructureVariables), Set{String}(), Set{String}(), Set{String}(),
                                    Dict{String, Bool}())
  for ds in dataStructureVariables
    _assignDataStructure!(dsAssignments, ds, simCode, order, funcNames, owner)
  end
  append!(dsAssignments, _recordArrayFieldArrays(dataStructureVariables, simCode))
  return dsAssignments
end

"""
The data structures of `createDataStructureAssignments` (`names`) assigned or on the way (`assigned`), the
parameters reading one assigned among them (`parameters`; `failed`: those that do not lower), and whether a
parameter reads one (`reads`).
"""
struct _DataStructureOrder
  names::Set{String}
  assigned::Set{String}
  parameters::Set{String}
  failed::Set{String}
  reads::Dict{String, Bool}
end

"""
Whether the binding of the scalar parameter `nm` reads a data structure, itself or through the parameters it reads:
not computed in the prelude (`_emitDataStructureParameter!`), assigned with the data structures instead.
"""
function _readsDataStructure(nm::String, simCode::SC.SIM_CODE, order::_DataStructureOrder)::Bool
  local known::Union{Nothing, Bool} = get(order.reads, nm, nothing)
  known === nothing || return known
  order.reads[nm] = false
  local e = get(simCode.stringToSimVarHT, nm, nothing)
  local sv = e === nothing ? nothing : last(e)
  (sv !== nothing && SC.isScalarParameter(sv) && !OMBackend.isTunableParameter(nm) && sv.varKind.bindExp !== nothing) ||
    return false
  local r::Bool = any(SC.allCrefNames(sv.varKind.bindExp)) do x::String
    local xe = get(simCode.stringToSimVarHT, x, nothing)
    (xe !== nothing && last(xe).varKind isa SC.DATA_STRUCTURE) || _readsDataStructure(x, simCode, order)
  end
  order.reads[nm] = r
  return r
end

"""
The assignment of the parameter `nm` that reads a data structure (`_readsDataStructure`) onto `out`, after those of
the data structures and such parameters its binding reads (Buildings' ETS heat pump: the table of the electric power,
scaled by `QHeaDes_flow_nominal` over the capacity another table gives at the nominal temperatures, the
`getTable2DValue` of that table's object; its constructor read `table[1][1]`, not defined at module load). Its other
reads are the prelude's.
"""
function _assignReadingParameter!(out::Vector{Expr}, nm::String, simCode::SC.SIM_CODE, order::_DataStructureOrder,
                                  funcNames::OrderedSet{Symbol}, owner::String)::Nothing
  (nm in order.parameters || nm in order.failed) && return nothing
  push!(order.parameters, nm)
  local sv::SC.SIMVAR = last(simCode.stringToSimVarHT[nm])
  local b::SC.Exp = sv.varKind.bindExp
  for x::String in SC.allCrefNames(b)
    if x in order.names
      _assignDataStructure!(out, x, simCode, order, funcNames, owner)
    elseif _readsDataStructure(x, simCode, order)
      _assignReadingParameter!(out, x, simCode, order, funcNames, owner)
    end
  end
  local rhs = OMBackend._tryOr(() -> expToJuliaExpMTK(b, simCode), nothing, :dataStructureReadingParameter;
                               only = UnsupportedLowering, impact = :result)
  rhs === nothing && (push!(order.failed, nm); return nothing)
  rhs isa Expr && !isempty(funcNames) && qualifyModelicaFunctions!(rhs, funcNames)
  push!(out, :($(Symbol(sv.name)) = $(rhs)))
  return nothing
end

"""
The assignment of the data structure `ds` onto `out` (`createDataStructureAssignments`), once, after the parameters
reading a data structure that its binding reads.
"""
function _assignDataStructure!(out::Vector{Expr}, ds::String, simCode::SC.SIM_CODE, order::_DataStructureOrder,
                               funcNames::OrderedSet{Symbol}, owner::String)::Nothing
  ds in order.assigned && return nothing
  push!(order.assigned, ds)
  local dsAssignments::Vector{Expr} = out
  local simVar = last(simCode.stringToSimVarHT[ds])
  #= An unbound DATA_STRUCTURE is a dead/eliminated record field with no remaining reference
     (a Medium `data` field whose uses were constant-folded away); emit nothing rather than
     failing the model. =#
  local bindExp = simVar.varKind isa SC.DATA_STRUCTURE ? simVar.varKind.bindExp : nothing
  bindExp === nothing && return nothing
  for x::String in SC.allCrefNames(bindExp)
    _readsDataStructure(x, simCode, order) && _assignReadingParameter!(out, x, simCode, order, funcNames, owner)
  end
  local rhs = expToJuliaExpMTK(bindExp, simCode)
  if rhs isa Expr
    qualifyModelicaFunctions!(rhs, funcNames)
  end
  #= an external object by its name in the terms that read it (ExternalObjectRef), owned by
     this model's build and freed with it by its class's destructor =#
  local callee = bindExp isa SC.CALL ? String(bindExp.name) : ""
  local destructor = endswith(callee, "_constructor") ? Symbol(replace(callee, r"_constructor$" => "_destructor")) : Symbol("")
  local expr = quote
    $(LineNumberNode(@__LINE__, "$ds eq"))
    $(Symbol(simVar.name)) = OMBackend.CodeGeneration._externalObjectRef($(QuoteNode(Symbol(simVar.name))), $(rhs),
                                                                      $(QuoteNode(destructor)), $(OMBackend.canonicalName(owner)))
  end
  push!(dsAssignments, expr)
  #= A record's fields by their flattened names too (`Medium_data[1]_MM`): the equations
     read the record, the eliminated observed equations its fields (the MSL ideal-gas
     mixtures' molar masses: UndefVarError). =#
  if bindExp isa SC.RECORD && length(bindExp.fieldNames) == length(bindExp.exps)
    for (field, fieldExp) in zip(bindExp.fieldNames, bindExp.exps)
      local fieldRhs = try
        expToJuliaExpMTK(fieldExp, simCode)
      catch _e
        OMBackend._fallback(_e, :recordFieldBinding; only = UnsupportedLowering, impact = :result)
        continue
      end
      local fieldRef::SC.IR.ComponentRef = SC.fieldCref(SC.irRef(simVar), field)
      local fieldSym::Symbol = Symbol(SC.identifierOf(simCode, fieldRef))
      push!(dsAssignments, :($(fieldSym) = $(fieldRhs)))
      #= An array field's elements by their scalarized names too (`Medium_data_alow[1]`). =#
      if fieldExp isa SC.ARRAY_EXP
        for k in eachindex(fieldExp.elements)
          push!(dsAssignments, :($(Symbol(SC.identifierOf(simCode, SC.IR.elementCref(fieldRef, Int[k])))) = $(fieldSym)[$(k)]))
        end
      end
    end
  end
  return nothing
end

"""
For an array of records `base[1..n]` among the data structures, each field as an array
`base_field = [base[1]_field, ...]`: a whole record array passed to a function goes field
by field (`h_T(Medium_data_name, Medium_data_MM, ...)`). The elements by their references (an
element's last literal index), the identifiers derived from the array's.
"""
function _recordArrayFieldArrays(dataStructureVariables::Vector{String}, simCode::SC.SIM_CODE)::Vector{Expr}
  local ht::SC.HT = simCode.stringToSimVarHT
  local elements::OrderedDict{SC.IR.ComponentRef, Dict{Int, Vector{String}}} = OrderedDict{SC.IR.ComponentRef, Dict{Int, Vector{String}}}()
  for ds in dataStructureVariables
    local simVar::SC.SIMVAR = last(ht[ds])
    local bindExp::Union{Nothing, SC.Exp} = simVar.varKind isa SC.DATA_STRUCTURE ? simVar.varKind.bindExp : nothing
    bindExp isa SC.RECORD || continue
    local ref::SC.IR.ComponentRef = SC.irRef(simVar)
    local subscripts::Vector{SC.IR.Subscript} = SC.IR.subscripts(ref)
    local index::Union{Nothing, Int} = isempty(subscripts) ? nothing : SC.IR.literalIndex(last(subscripts))
    index === nothing && continue
    local array::SC.IR.ComponentRef = SC.IR.withLastSubscripts(ref, subscripts[1:end - 1])
    get!(() -> Dict{Int, Vector{String}}(), elements, array)[index] = bindExp.fieldNames
  end
  local out::Vector{Expr} = Expr[]
  for (array::SC.IR.ComponentRef, byIndex::Dict{Int, Vector{String}}) in elements
    local n::Int = length(byIndex)
    (all(i -> haskey(byIndex, i), 1:n) && allequal(values(byIndex))) || continue
    for field in byIndex[1]
      local parts::Vector{Symbol} = Symbol[Symbol(SC.identifierOf(simCode, SC.fieldCref(SC.IR.elementCref(array, Int[i]), field))) for i in 1:n]
      push!(out, :($(Symbol(SC.identifierOf(simCode, SC.fieldCref(array, field)))) = [$(parts...)]))
    end
  end
  return out
end

"""
    _foldParameterBindStatic(exp, simCode; depth = 0)

Statically fold a parameter bind expression to a Float64. Returns nothing
when the expression depends on anything that is not a parameter chain
grounded in literals.
"""
function _foldParameterBindStatic(@nospecialize(exp::SC.Exp), simCode::SC.SIM_CODE;
                                  depth::Int = 0)::Union{Float64, Nothing}
  depth > 32 && return nothing
  exp isa Union{SC.RCONST, SC.ICONST} && return Float64(exp.value)
  exp isa SC.BCONST && return exp.value ? 1.0 : 0.0
  exp isa SC.ENUM_LITERAL && return Float64(exp.index)
  exp isa SC.CAST && return _foldParameterBindStatic(exp.exp, simCode; depth = depth + 1)
  if exp isa SC.UNARY
    local v = _foldParameterBindStatic(exp.exp, simCode; depth = depth + 1)
    return v === nothing ? nothing : -v
  elseif exp isa SC.BINARY
    local l = _foldParameterBindStatic(exp.exp1, simCode; depth = depth + 1)
    l === nothing && return nothing
    local r = _foldParameterBindStatic(exp.exp2, simCode; depth = depth + 1)
    r === nothing && return nothing
    exp.op === SC.OP_ADD && return l + r
    exp.op === SC.OP_SUB && return l - r
    exp.op === SC.OP_MUL && return l * r
    exp.op === SC.OP_DIV && return l / r
    exp.op === SC.OP_POW && return l ^ r
    return nothing
  elseif exp isa SC.EXP_CREF
    exp.cref.sym === :time && return nothing
    local entry = get(simCode.stringToSimVarHT, SC.crefName(exp.cref), nothing)
    entry === nothing && return nothing
    local simVar::SC.SIMVAR = last(entry)
    SC.hasBindingExp(simVar) || return nothing
    return _foldParameterBindStatic((simVar.varKind::SC.PARAMETER).bindExp::SC.Exp, simCode; depth = depth + 1)
  end
  return nothing
end

"""
  Creates a parameter array.
  A parameter array is an array containing the values of the parameters sorted by index.
  The index here is the index assigned by the code generator earlier in the lowering
  of the hybrid DAE.
"""
function createParameterArray(parameters::Vector{String}, simCode::SC.SIM_CODE)::Vector{Union{Float64, Symbol}}
  local paramArray::Vector{Union{Float64, Symbol}} = Vector{Union{Float64, Symbol}}(undef, length(parameters))
  local hT::SC.HT = simCode.stringToSimVarHT
  for (i::Int, param::String) in enumerate(parameters)
    local simVar = last(hT[param])
    simVar.varKind isa SC.PARAMETER ||
      throw(ErrorException("createParameterArray: parameter $(param) has no bound expression (got $(simVar.varKind))."))
    local hasBind = simVar.varKind.bindExp !== nothing
    local bindExp = _parameterValueExp(simVar)
    #= Fold statically; a codegen-time module-scope eval can read stale
       same-named symbols left behind by previously translated models. =#
    local folded = _foldParameterBindStatic(bindExp, simCode)
    local parValue::Union{Float64, Symbol}
    if folded !== nothing
      parValue = :($(folded))
    elseif hasBind
      #= Non-foldable bind (cross-parameter chain through a call, string,
         array): read the in-scope parameter assignment at runtime. =#
      parValue = :($(Symbol(param)))
    else
      @warn "[MTK GEN: createParameterArray] parameter $(param): no bind and non-literal start; substituting 0 in the legacy parameter array. Any event-driven read of this parameter via the aux[1] mirror will be wrong (the modern MTK path is unaffected)."
      parValue = :(0.0)
    end
    paramArray[i] = parValue
  end
  return paramArray
end
