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

#= Elimination of the variables that only feed outputs (eliminateNonDynamic). =#

"The element variables of the arrays by the arrays (`elementArray`: `x` => `x[1]`, `x[2]`)."
function elementsByBase(simCode::SIM_CODE)::Dict{Symbol, Vector{String}}
  local index::Dict{Symbol, Vector{String}} = Dict{Symbol, Vector{String}}()
  for name::String in keys(simCode.stringToSimVarHT)
    local array::Union{Nothing, Symbol} = elementArray(simCode, name)
    array === nothing || push!(get!(Vector{String}, index, array), name)
  end
  return index
end

"""
    equationVariableNames(e, ht, elements)

The variables of the table a residual reads (`crefReads!`): a name of the table; for another
read, its array's variable (an element's by literal subscripts, or a read by a subscript that is
no literal: the reference's key), and every element variable of the array it reads (a read of the
whole array, or by a subscript that is no literal; by `arrayBase`).
"""
function equationVariableNames(e::Exp, ht::HT, elements::Dict{Symbol, Vector{String}})::OrderedSet{String}
  local names = OrderedSet{String}()
  local seen::Set{Read} = Set{Read}()
  for read::Read in crefReads!(Read[], e)
    read in seen && continue
    push!(seen, read)
    local (c::SimCref, dynamic::Bool) = (read.cref, read.dynamic)
    local name::String = readKey(c)
    if !dynamic && haskey(ht, name)
      push!(names, name)
      continue
    end
    local base::String = String(c.sym)
    ((dynamic || !isempty(c.subs)) && haskey(ht, base)) && push!(names, base)
    c.ref === nothing && continue
    local members::Union{Nothing, Vector{String}} = get(elements, arrayBase(c.ref), nothing)
    members === nothing || union!(names, members)
  end
  return names
end

"The numbers (`numberOf`) of the unknowns among `names`, sorted."
function unknownNumbers(names::OrderedSet{String}, numberOf::Dict{String, Int})::Vector{Int}
  local numbers::Vector{Int} = Vector{Int}(undef, length(names))
  local n::Int = 0
  for name::String in names
    local number::Int = get(numberOf, name, 0)
    number == 0 && continue
    n += 1
    numbers[n] = number
  end
  return sort!(resize!(numbers, n))
end

"""
    freshMatching(simCode)

A matching of the current residuals to the unknowns (those of the causalization are stale
after the passes): each unknown's residual (`0` for none), the numbers by name, the unknowns by number
and what each residual reads (`equationVariableNames`); empty if there are more residuals than unknowns, the
matching alone empty if it fails.
"""
function freshMatching(simCode::SIM_CODE)::Tuple{Vector{Int}, Dict{String, Int}, Dict{Int, String},
                                                 Vector{OrderedSet{String}}}
  local ht = simCode.stringToSimVarHT
  local residuals = simCode.residualEquations
  local numberOf = Dict{String, Int}()
  local nameOf = Dict{Int, String}()
  for (name, (_, v)) in ht
    isUnknownVarKind(v.varKind) || continue
    local number::Int = length(numberOf) + 1
    numberOf[name] = number
    nameOf[number] = name
  end
  local n = length(numberOf)
  length(residuals) > n && return (Int[], numberOf, nameOf, OrderedSet{String}[])
  local elements::Dict{Symbol, Vector{String}} = elementsByBase(simCode)
  local reads::Vector{OrderedSet{String}} =
    OrderedSet{String}[equationVariableNames(eq.exp, ht, elements) for eq in residuals]
  local rows = OrderedDict{Int, Vector{Int}}()
  for (i, names) in enumerate(reads)
    rows[i] = unknownNumbers(names, numberOf)
  end
  #= the matching takes a square system: empty rows for the variables over the equations =#
  for i in (length(residuals) + 1):n
    rows[i] = Int[]
  end
  local matchOrder = try
    last(GraphAlgorithms.matching(rows, n))
  catch err
    #= a large system can overflow the recursive matching's stack: no elimination =#
    err isa StackOverflowError || _fallback(err, :outputOnlyMatching)
    return (Int[], numberOf, nameOf, reads)
  end
  return (matchOrder, numberOf, nameOf, reads)
end

"""
    essentialEquations(simCode, matchOrder, nameOf, reads)

The residuals the dynamics need: from those of the states, their derivatives, the discrete,
irreducible variables, the aliases' representatives, what the asserts and the if-equations
read, and the unmatched residuals that read an unknown, backward along what they read to the
residuals that solve it (an array's elements' for its name).
"""
function essentialEquations(simCode::SIM_CODE, matchOrder::Vector{Int}, nameOf::Dict{Int, String},
                            reads::Vector{OrderedSet{String}})::OrderedSet{Int}
  local ht = simCode.stringToSimVarHT
  local solvedBy = Dict{String, Int}()
  #= the residuals solving an array's element variables, by the array (`arrayBase`) =#
  local solvedByBase::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for (k, i) in enumerate(matchOrder)
    (i > 0 && haskey(nameOf, k)) || continue
    local name = nameOf[k]
    solvedBy[name] = i
    local array::Union{Nothing, Symbol} = elementArray(simCode, name)
    array === nothing || push!(get!(Vector{Int}, solvedByBase, array), i)
  end
  local seeds = OrderedSet{Int}()
  for (name, (_, v)) in ht
    v.varKind isa Union{STATE, STATE_DERIVATIVE, DISCRETE} && seedSolver!(seeds, solvedBy, name)
  end
  for name::String in simCode.irreducibleVariables
    seedSolver!(seeds, solvedBy, name)
  end
  for e::AliasEntry in simCode.aliasMap
    seedSolver!(seeds, solvedBy, e.representativeName)
  end
  for name::String in assertNames!(OrderedSet{String}(), simCode.asserts)
    seedSolver!(seeds, solvedBy, name)
  end
  for name::String in ifEquationNames!(OrderedSet{String}(), simCode.ifEquations)
    seedSolver!(seeds, solvedBy, name)
  end
  local matched = Set{Int}(i for i in matchOrder if i > 0)
  for i in eachindex(reads)
    i in matched && continue
    readsAnyUnknown(reads[i], ht) && push!(seeds, i)
  end
  local essential = OrderedSet{Int}()
  local queue = collect(seeds)
  while !isempty(queue)
    local i = popfirst!(queue)
    i in essential && continue
    push!(essential, i)
    1 <= i <= length(reads) || continue
    for n in reads[i]
      local solver::Int = get(solvedBy, n, 0)
      (solver > 0 && !(solver in essential)) && push!(queue, solver)
      local ref::Union{Nothing, IR.ComponentRef} = referenceOf(simCode, n)
      local solving::Union{Nothing, Vector{Int}} = ref === nothing ? nothing : get(solvedByBase, ref.name, nothing)
      solving === nothing && continue
      for j in solving
        j in essential || push!(queue, j)
      end
    end
  end
  return essential
end

"The residual that solves `name` (`solvedBy`), where one does, added to `seeds`."
function seedSolver!(seeds::OrderedSet{Int}, solvedBy::Dict{String, Int}, name::String)::Nothing
  local solver::Int = get(solvedBy, name, 0)
  solver > 0 && push!(seeds, solver)
  return nothing
end

"Whether one of `names` is an unknown of the table (`isUnknownVarKind`)."
function readsAnyUnknown(names::OrderedSet{String}, ht::HT)::Bool
  for name::String in names
    local entry::Union{Nothing, Tuple{Int, SIMVAR}} = get(ht, name, nothing)
    (entry !== nothing && isUnknownVarKind(last(entry).varKind)) && return true
  end
  return false
end

#= Linearity in a variable =#

"The name of a variable reference, or of an element by literal subscripts; `nothing` for another expression."
scalarReferenceName(e::EXP_CREF)::Union{Nothing, String} = crefName(e.cref)
function scalarReferenceName(e::ASUB)::Union{Nothing, String}
  (e.exp isa EXP_CREF && all(s -> s isa ICONST, e.subs)) || return nothing
  return elementKey(e.exp.cref, Int[(s::ICONST).value for s in e.subs])
end
scalarReferenceName(::Exp)::Union{Nothing, String} = nothing

"""
    occursLinearly(e, name)

Whether the variable `name` appears in `e`, and if so only affinely (never under a nonlinear
operator or in a function's argument): `(occurs, linear)`. Conservative: what is not known to
be linear is not.
"""
function occursLinearly(@nospecialize(e::Exp), name::String)::Tuple{Bool, Bool}
  local n = scalarReferenceName(e)
  n === nothing || return (n == name, true)
  e isa Union{ScalarLiteral, WILD} && return (false, true)
  e isa Union{UNARY, CAST} && return occursLinearly(e.exp, name)
  if e isa BINARY
    local ((o1, l1), (o2, l2)) = (occursLinearly(e.exp1, name), occursLinearly(e.exp2, name))
    e.op in (OP_ADD, OP_SUB) && return (o1 || o2, l1 && l2)
    e.op in (OP_MUL, OP_SCALAR_PRODUCT) && return (o1 || o2, l1 && l2 && !(o1 && o2))
    e.op === OP_DIV && return (o1 || o2, l1 && !o2)
    if e.op === OP_POW
      o2 && return (true, false)
      o1 || return (false, true)
      return (true, l1 && isOneLiteral(e.exp2))
    end
    return (o1 || o2, !(o1 || o2))
  elseif e isa IFEXP
    first(occursLinearly(e.cond, name)) && return (true, false)
    local ((ot, lt), (oe, le)) = (occursLinearly(e.thenExp, name), occursLinearly(e.elseExp, name))
    return (ot || oe, lt && le)
  end
  local occurs = name in crefNames!(OrderedSet{String}(), e)
  return (occurs, !occurs)
end

"Whether `name` appears in the residual `e`, affinely: the observed equation solves it linearly (Symbolics.symbolic_linear_solve)."
isLinearlySolvableFor(e::Exp, name::String)::Bool = occursLinearly(e, name) == (true, true)

#= The pass =#

"Whether a residual that is not in `removed` reads `name` (`readBy`: the residuals by the names they read)."
function hasRemainingReader(readBy::Dict{String, OrderedSet{Int}}, removed::OrderedSet{Int}, name::String)::Bool
  local readers::Union{Nothing, OrderedSet{Int}} = get(readBy, name, nothing)
  readers === nothing && return false
  for i::Int in readers
    i in removed || return true
  end
  return false
end

"Whether a remaining residual reads the variable `name`, or its array's variable (`elementArray`, `keyOf`)."
function isReadByRemaining(simCode::SIM_CODE, name::String, readBy::Dict{String, OrderedSet{Int}},
                           removed::OrderedSet{Int})::Bool
  hasRemainingReader(readBy, removed, name) && return true
  local array::Union{Nothing, Symbol} = elementArray(simCode, name)
  array === nothing && return false
  local base::Union{Nothing, String} = keyOf(simCode, array)
  return base !== nothing && hasRemainingReader(readBy, removed, base)
end


"""
    eliminateOutputOnlyVariables(simCode, options)

The algebraic (and array) variables the dynamics do not need (`essentialEquations`, on a
fresh matching) removed with the residuals that define them, if those solve them linearly;
recorded for the observed equations. `options`: with `reachability` every such variable, else
only those a pattern of `patterns` matches; none a pattern of `keepPatterns` matches. A variable that a remaining residual (or one reading its
array's name), a when-clause, an initial equation reads, a Complex part, one of a fixed start,
is kept with its residual, to a fixed point (what a kept residual reads stays too). Never every
residual. Candidates on a cycle of what their residuals read are kept too (cyclicNames): the observed
equations need an order. Nothing for a model with modes or translated again at its structural changes.
"""
function eliminateOutputOnlyVariables(simCode::SIM_CODE, options::EliminationOptions)::SIM_CODE
  (hasSubModels(simCode) || hasFrontendModel(simCode)) && return simCode
  local (matchOrder, numberOf, nameOf, reads) = freshMatching(simCode)
  isempty(matchOrder) && return simCode
  local ht = simCode.stringToSimVarHT
  local residuals = simCode.residualEquations
  local essential = essentialEquations(simCode, matchOrder, nameOf, reads)
  length(essential) == length(residuals) && return simCode
  local variableOf = Dict{Int, String}(i => nameOf[k] for (k, i) in enumerate(matchOrder) if i > 0 && haskey(nameOf, k))
  local removed = OrderedSet{Int}()
  local pairs = Tuple{String, Int}[]
  for i in 1:length(residuals)
    (i in essential || !haskey(variableOf, i)) && continue
    local name = variableOf[i]
    (haskey(ht, name) && last(ht[name]).varKind isa ALG_VARIABLE) || continue
    #= the patterns are the user's, on the identifiers (`codeName`) =#
    local id::String = codeName(simCode, name)
    (options.reachability || any(p -> occursin(p, id), options.patterns)) || continue
    any(p -> occursin(p, id), options.keepPatterns) && continue
    isLinearlySolvableFor(residuals[i].exp, name) || continue
    push!(removed, i)
    push!(pairs, (name, i))
  end
  (isempty(removed) || length(removed) >= length(residuals)) && return simCode
  local readBy = Dict{String, OrderedSet{Int}}()
  for (i, names) in enumerate(reads), n in names
    push!(get!(OrderedSet{Int}, readBy, n), i)
  end
  local whenReads = OrderedSet{String}()
  foreach(w -> whenCrefNames!(whenReads, w.whenEquation), simCode.whenEquations)
  local complexParts = OrderedSet{String}()
  complexFieldNames!(complexParts, residuals, simCode)
  complexFieldNames!(complexParts, simCode.initialEquations, simCode)
  for ifEq in simCode.ifEquations, b in ifEq.branches
    complexFieldNames!(complexParts, b.residualEquations, simCode)
  end
  complexFieldNames!(complexParts, simCode.eliminatedEquations, simCode)
  local initialReads = OrderedSet{String}()
  for eq in simCode.initialEquations
    eq isa ARRAY_EQUATION && continue
    foreach((@nospecialize(e::Exp)) -> crefNames!(initialReads, e), equationExps(eq))
  end
  local candidates = OrderedSet{String}(first(p) for p in pairs)
  local kept = cyclicNames(OrderedDict{String, OrderedSet{String}}(n => reads[i] for (n, i) in pairs))
  for (name, i) in pairs
    name in kept && delete!(removed, i)
  end
  local more = true
  while more
    more = false
    for name in candidates
      name in kept && continue
      (isReadByRemaining(simCode, name, readBy, removed) || name in whenReads || name in initialReads ||
       name in complexParts || (haskey(ht, name) && hasFixedStart(last(ht[name])))) || continue
      push!(kept, name)
      more = true
      if haskey(numberOf, name)
        local i = matchOrder[numberOf[name]]
        i > 0 && delete!(removed, i)
      end
    end
  end
  local eliminated = Tuple{String, Int}[p for p in pairs if !(first(p) in kept)]
  local newHT = copy(ht)
  foreach(n -> n in kept || delete!(newHT, n), candidates)
  @debug "[SIMCODE: $(simCode.name): eliminateNonDynamic] eliminated $(length(eliminated)) variables (kept $(length(kept)))"
  return update(simCode; stringToSimVarHT = newHT,
                residualEquations = RESIDUAL_EQUATION[eq for (i, eq) in enumerate(residuals) if !(i in removed)],
                eliminatedVariables = vcat(simCode.eliminatedVariables, String[first(p) for p in eliminated]),
                eliminatedEquations = vcat(simCode.eliminatedEquations, RESIDUAL_EQUATION[residuals[last(p)] for p in eliminated]))
end
