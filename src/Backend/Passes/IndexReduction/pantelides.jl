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

#= Pantelides' algorithm (C. C. Pantelides, The consistent initialization of differential-
   algebraic systems, SIAM J. Sci. Stat. Comput. 9(2), 1988) on a Structure. =#

"""
    PantelidesMatching(variableRow, rowVariable)

A matching of rows and highest derivatives: `variableRow[v]` the row variable v is matched to,
`rowVariable[r]` the variable row r is matched to (0: none).
"""
mutable struct PantelidesMatching
  variableRow::Vector{Int}
  rowVariable::Vector{Int}
end

"""
    Search

The work arrays of the augmenting-path searches: a visit is marked with the search's number
(`epoch`), so no array is cleared between searches; the rows and variables the last search
visited, for differentiating them where it failed. `rows`, `position`, `through`: the path of the search under way
(`augmentingPath!`), kept between searches: made anew for each, a chain of N rods allocated a path's length per row
(index reduction of 1600 rods: 362 MiB in `pantelides!`).
"""
mutable struct Search
  epoch::Int
  rowMark::Vector{Int}
  variableMark::Vector{Int}
  visitedRows::Vector{Int}
  visitedVariables::Vector{Int}
  rows::Vector{Int}
  position::Vector{Int}
  through::Vector{Int}
end

Search() = Search(0, Int[], Int[], Int[], Int[], Int[], Int[], Int[])

"The search's marks grown to `nRows` rows and `nVariables` variables (differentiation adds both)."
function growMarks!(search::Search, nRows::Int, nVariables::Int)::Search
  length(search.rowMark) < nRows && append!(search.rowMark, zeros(Int, nRows - length(search.rowMark)))
  length(search.variableMark) < nVariables && append!(search.variableMark, zeros(Int, nVariables - length(search.variableMark)))
  return search
end

"The matching grown to `nRows` rows and `nVariables` variables, the new ones unmatched."
function growMatching!(m::PantelidesMatching, nRows::Int, nVariables::Int)::PantelidesMatching
  length(m.rowVariable) < nRows && append!(m.rowVariable, zeros(Int, nRows - length(m.rowVariable)))
  length(m.variableRow) < nVariables && append!(m.variableRow, zeros(Int, nVariables - length(m.variableRow)))
  return m
end

"""
    augmentingPath!(s, m, search, root) -> Bool

An augmenting path from the unmatched row `root` over the highest derivatives (depth first,
with an explicit stack: a model's paths can be thousands long); where one exists the matching
is changed along it. The rows and variables visited are left in `search`.
"""
function augmentingPath!(s::Structure, m::PantelidesMatching, search::Search, root::Int)::Bool
  search.epoch += 1
  local epoch = search.epoch
  empty!(search.visitedRows)
  empty!(search.visitedVariables)
  local rows::Vector{Int} = empty!(search.rows)          # the path's rows
  local position::Vector{Int} = empty!(search.position)  # the next neighbor to try of each row on the path; 0: not looked at yet
  local through::Vector{Int} = empty!(search.through)    # through[k]: the variable leading from rows[k] to rows[k + 1]
  push!(rows, root)
  push!(position, 0)
  search.rowMark[root] = epoch
  push!(search.visitedRows, root)
  while !isempty(rows)
    local r = rows[end]
    local neighbors = s.incidence[r]
    if position[end] == 0
      #= a free highest derivative ends the path =#
      for v in neighbors
        if isHighest(s, v) && m.variableRow[v] == 0
          m.variableRow[v] = r
          m.rowVariable[r] = v
          for k in length(through):-1:1
            m.variableRow[through[k]] = rows[k]
            m.rowVariable[rows[k]] = through[k]
          end
          return true
        end
      end
      position[end] = 1
    end
    local next = 0
    while position[end] <= length(neighbors)
      local v = neighbors[position[end]]
      position[end] += 1
      if isHighest(s, v) && search.variableMark[v] != epoch
        next = v
        break
      end
    end
    if next == 0
      pop!(rows); pop!(position)
      isempty(through) || pop!(through)
      continue
    end
    search.variableMark[next] = epoch
    push!(search.visitedVariables, next)
    local owner = m.variableRow[next]
    if search.rowMark[owner] != epoch
      search.rowMark[owner] = epoch
      push!(search.visitedRows, owner)
      push!(through, next)
      push!(rows, owner)
      push!(position, 0)
    end
  end
  return false
end

"""
    addDerivative!(s, v) -> Int

The derivative of variable `v` as a new variable of the structure (`IR.derivativeCref` of its
reference: `\$DER.` before its name); its index.
"""
function addDerivative!(s::Structure, v::Int)::Int
  s.derivative[v] == 0 || return s.derivative[v]
  local d::Int = addVariable!(s, IR.derivativeCref(s.crefs[v]))
  s.derivative[v] = d
  s.antiderivative[d] = v
  return d
end

"""
    artificialStates!(s, partition, variables; prefer = true) -> Int

A derivative for each continuous variable of StateSelect.always, and with `prefer` of
StateSelect.prefer, whose alias set the model does not differentiate (MLS 4.8.8.1: always "use
it as a state", prefer "use it as a state if possible"; OpenModelica's artificial states,
BackendDAECreate.lowerVarkind): Pantelides then differentiates the equations that make it one,
and the choice of states ranks it (`chooseDummies`). RollingWheelSet's `der_theta1` (always);
MSL Fluid's medium states (`p`, `T` or `h` of `preferredMediumStates`, a tank's `level`), which
the mass and energy balances otherwise leave to `m` and `U`. Not where an alias is
differentiated (RollingWheelSet's `x`, its prismatic joint's `s`): that alias is the state, a
derivative of `x` would be a dummy (`der(x) = der(s)` read at different orders). The number of
prefer variables given a derivative.
"""
function artificialStates!(s::Structure, partition::IR.Partition, variables::IR.VariableSet; prefer::Bool = true,
                           shapes::Union{Nothing, EquationShapes} = nothing)::Int
  local root = aliasRoots(s, partition; shapes)
  local differentiated = Set{Int}(root[v] for v in eachindex(s.variables) if s.derivative[v] != 0)
  local preferred = 0
  for v in 1:length(s.variables)
    (s.derivative[v] == 0 && s.antiderivative[v] == 0 && !(root[v] in differentiated)) || continue
    local var = get(variables, s.variables[v], nothing)
    var === nothing && continue
    local select = var.attributes.stateSelect
    (select === IR.ALWAYS || (prefer && select === IR.PREFER)) || continue
    addDerivative!(s, v)
    push!(differentiated, root[v])
    select === IR.PREFER && (preferred += 1)
  end
  return preferred
end

"""
    addDerivativeRow!(s, r) -> Int

The derivative of row `r` as a new row: it reads what r reads and each of their derivatives.
"""
function addDerivativeRow!(s::Structure, r::Int)::Int
  s.differentiated[r] == 0 || return s.differentiated[r]
  local read::Vector{Int} = s.incidence[r]
  local n::Int = length(read)
  local reads = Vector{Int}(undef, 2 * n)
  copyto!(reads, read)
  for v in read
    local d = s.derivative[v]
    d == 0 && throw(NotHandled("a derivative missing for $(s.variables[v]) (a structural error)"))
    d in @view(reads[1:n]) && continue
    n += 1
    reads[n] = d
  end
  resize!(reads, n)
  push!(s.rows, s.rows[r])
  push!(s.incidence, reads)
  push!(s.differentiated, 0)
  push!(s.origin, r)
  s.differentiated[r] = length(s.rows)
  return length(s.rows)
end

"The number of times row `r` is a derivative of a row of the partition."
function rowOrder(s::Structure, r::Int)::Int
  local n = 0
  while s.origin[r] != 0
    r = s.origin[r]
    n += 1
  end
  return n
end

"""
    pantelides!(s; maxOrder = 10) -> PantelidesMatching

Pantelides' algorithm on `s`: each row of the partition is matched to a highest derivative by an
augmenting path; where none exists, the rows and variables the search visited are a
structurally singular subset: they are differentiated (new rows and derivative variables in
`s`), the visited variables' derivatives matched to the visited rows' derivatives, and the
search repeats from the row's derivative. Rows are matched greedily first (most need no
search). Throws NotHandled for a system that is structurally singular itself (a row reading
no continuous variable, or a row differentiated more than `maxOrder` times).
"""
function pantelides!(s::Structure; maxOrder::Int = 10)::PantelidesMatching
  local nRows = length(s.rows)
  local m = PantelidesMatching(zeros(Int, length(s.variables)), zeros(Int, nRows))
  for r in 1:nRows
    for v in s.incidence[r]
      if isHighest(s, v) && m.variableRow[v] == 0
        m.variableRow[v] = r
        m.rowVariable[r] = v
        break
      end
    end
  end
  local search = Search()
  for k in 1:nRows
    #= a row differentiated by an earlier search is no longer an equation of the system: its derivative is =#
    (m.rowVariable[k] == 0 && s.differentiated[k] == 0) || continue
    local r = k
    while true
      growMarks!(search, length(s.rows), length(s.variables))
      augmentingPath!(s, m, search, r) && break
      #= a row reading no continuous variable is not helped by differentiating (0 = 0); one reading only states is: its derivative reads theirs =#
      isempty(s.incidence[r]) && throw(NotHandled(singularMessage(s, search.visitedRows)))
      rowOrder(s, r) >= maxOrder && throw(NotHandled(singularMessage(s, search.visitedRows)))
      #= the search's own arrays: the next search clears them =#
      local rows::Vector{Int} = search.visitedRows
      local variables::Vector{Int} = search.visitedVariables
      foreach(v -> addDerivative!(s, v), variables)
      foreach(row -> addDerivativeRow!(s, row), rows)
      growMatching!(m, length(s.rows), length(s.variables))
      for v in variables
        local d = s.derivative[v]
        m.variableRow[d] = s.differentiated[m.variableRow[v]]
        m.rowVariable[m.variableRow[d]] = d
        m.variableRow[v] = 0
      end
      for row in rows
        m.rowVariable[row] = 0
      end
      #= the rows' derivatives matched above; the search's own row continues as its derivative =#
      r = s.differentiated[r]
      m.rowVariable[r] == 0 || break
    end
  end
  return m
end

"""
    initialDerivatives!(s, m, names) -> Set{Int}

The derivatives of the variables `names` that initial equations read (`initialDerivativeReads`) where they have none:
of an algebraic variable (MSL FundamentalWave IMC_Initialize's steady state `der(aimc.airGap.V_mrr.re) = 0`; Rotational
InitializeFlange's `der(flange.phi) = w_start` on a flange whose angle is an alias of a state). Each is given a
derivative and the row matched to it (`m`) differentiated; the variables that row reads without a derivative the same,
down to the variables with one (the states, those index reduction differentiated). The new derivative variables: dummy
derivatives of the plan (their variables stay algebraic, their derivatives computed from the differentiated rows).
"""
function initialDerivatives!(s::Structure, m::PantelidesMatching, names::Vector{Symbol})::Set{Int}
  local added = Set{Int}()
  local rows = Int[]
  for name in names
    local v::Int = get(s.index, name, 0)
    v == 0 || demandDerivative!(s, m, added, rows, v)
  end
  while !isempty(rows)
    local r::Int = pop!(rows)
    for v in s.incidence[r]
      demandDerivative!(s, m, added, rows, v)
    end
    addDerivativeRow!(s, r)
  end
  return added
end

"""
The derivative of variable `v` for `initialDerivatives!` where it has none: added (to `added`), the row matched to `v`
to be differentiated (to `rows`). NotHandled where no row is matched to `v`.
"""
function demandDerivative!(s::Structure, m::PantelidesMatching, added::Set{Int}, rows::Vector{Int}, v::Int)::Nothing
  s.derivative[v] == 0 || return nothing
  local r::Int = v <= length(m.variableRow) ? m.variableRow[v] : 0
  local name::Symbol = s.variables[v]
  r == 0 && throw(NotHandled("der($(name)) in an initial equation: no equation is matched to $(name)"))
  push!(added, addDerivative!(s, v))
  push!(rows, r)
  return nothing
end

"The names of the variables `equations` read der() of (`der(x)` of a reference: the initial equations' derivatives)."
function initialDerivativeReads(equations::Vector{IR.Equation})::Vector{Symbol}
  local names = Symbol[]
  for eq in equations
    IR.foreachRootExp(eq) do @nospecialize(e::IR.Expression)
      IR.foreachExp(e) do @nospecialize(x::IR.Expression)
        if IR.isBuiltinCall(x, :der)
          local a::IR.Expression = only((x::IR.CALL).arguments)
          a isa IR.CREF && push!(names, a.cref.name)
        end
        nothing
      end
      nothing
    end
  end
  return unique!(names)
end

"The message for a structurally singular subset: its equations and the variables they read."
function singularMessage(s::Structure, rows::Vector{Int})::String
  local names = unique(Symbol[s.variables[v] for r in rows for v in s.incidence[r]])
  return "a structurally singular system: $(length(rows)) equations (rows $(join(first(rows, 8), ", "))) " *
         "over the variables $(join(first(names, 12), ", "))$(length(names) > 12 ? ", ..." : "")"
end

"""
    derivativeSeeds(s, functions; constants) -> Seeds

The seeds of d/dt in the structure: a variable's derivative is its derivative variable (a
reference of type Real); a name outside the structure (a parameter, a constant, a discrete
variable) has none (0); one of `constants` (the variables the plan's structure read as constants,
`Plan.constants`) the derivative 0.
"""
function derivativeSeeds(s::Structure, functions::Vector{IR.ModelicaFunction};
                         constants::Set{Symbol} = Set{Symbol}())::Seeds
  local variable = name -> begin
    local v = get(s.index, name, 0)
    v == 0 && return nothing
    local d = s.derivative[v]
    (d == 0 && name in constants) && return ZERO
    d == 0 && throw(NotHandled("the derivative of $(name), which Pantelides' algorithm gave none"))
    return IR.CREF(s.crefs[d], IR.T_REAL())
  end
  return Seeds(variable, 1.0, Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions))
end

"""
    differentiatedEquations(s, partition, functions) -> Dict{Int, Vector{Equation}}

The equations Pantelides' algorithm differentiated, symbolically: for each equation of the
partition (by index) its first, second, ... derivative. An if-equation's rows (its positions)
can be differentiated unequally often: its derivative of order j holds the positions
differentiated at least j times (an if-equation of those positions, its conditions kept).
"""
function differentiatedEquations(s::Structure, partition::IR.Partition, functions::Vector{IR.ModelicaFunction})::Dict{Int, Vector{IR.Equation}}
  local orders = Dict{Int, Vector{Int}}()                 # equation => order of each position
  for r in eachindex(s.rows)
    s.origin[r] == 0 || continue
    local row = s.rows[r]
    local byPosition = get!(() -> Int[], orders, row.equation)
    length(byPosition) < row.position && append!(byPosition, zeros(Int, row.position - length(byPosition)))
    byPosition[row.position] = rowOrder(s, lastDerivative(s, r))
  end
  local seeds = derivativeSeeds(s, functions)
  local out = Dict{Int, Vector{IR.Equation}}()
  for (eq, byPosition) in orders
    #= every position of an if-equation, the ones that are no rows (a Boolean `on = true`) of order 0:
       its reversed else-branch is indexed by the count of them all =#
    local e = partition.equations[eq]
    e isa IR.IF_EQUATION && length(byPosition) < length(e.elseEquations) &&
      append!(byPosition, zeros(Int, length(e.elseEquations) - length(byPosition)))
    local n = maximum(byPosition; init = 0)
    n == 0 && continue
    local chain = Vector{IR.Equation}(undef, n)
    #= the inlined form, as the structure read it =#
    local current = inlinedEquation!(s, eq, partition, seeds.functions)
    for j in 1:n
      current = differentiateEquation(positionsOf(current, byPosition, j), seeds)
      chain[j] = current
    end
    out[eq] = chain
  end
  return out
end

"""
    derivedName(s, name, order) -> Union{Nothing, Symbol}

The name of the `order`-th derivative variable of `name` in the structure `s` (`name` itself at order 0); `nothing`
where the structure has none.
"""
function derivedName(s::Structure, name::Symbol, order::Int)::Union{Nothing, Symbol}
  order == 0 && return name
  local v::Int = get(s.index, name, 0)
  for _ in 1:order
    v == 0 && return nothing
    v = s.derivative[v]
  end
  return v == 0 ? nothing : s.variables[v]
end

"The position among `names` and the order (at most `order`) of the derivative variable named `target` (`derivedName`); (0, 0) where it is none of them."
function derivedSlot(s::Structure, names::Vector{Symbol}, target::Symbol, order::Int)::Tuple{Int, Int}
  for (k::Int, n::Symbol) in enumerate(names), o::Int in 0:order
    derivedName(s, n, o) === target && return (k, o)
  end
  return (0, 0)
end

"""
    chainKey(s, names, order, constants) -> Vector{Int}

What the references `names` of an equation are to its differentiation `order` times by the structure `s`
(`derivativeSeeds` with `constants`): per name, -2 time, -3 a name outside the structure (no derivative), else the
number of its derivative variables up to `order` (1000 more where the chain ends on one of `constants`); then which of
those variables and derivative variables are the same ones. Two equations of one shape and one key have derivatives
of one shape, their names the derivative variables at the same places (measured: making the derivatives by shape and
renaming them saved nothing, EngineV6 85 MiB either way: the cost is the derivatives' size; the commit's check of each
iteration needs none of them, `forDerivatives`).
"""
function chainKey(s::Structure, names::Vector{Symbol}, order::Int, constants::Set{Symbol})::Vector{Int}
  local n::Int = length(names)
  local key::Vector{Int} = Vector{Int}(undef, n)
  local read::Vector{Int} = Int[]
  sizehint!(read, n)
  for (k::Int, name::Symbol) in enumerate(names)
    local v::Int = get(s.index, name, 0)
    if v == 0
      key[k] = name === :time ? -2 : -3
      continue
    end
    local depth::Int = 0
    push!(read, v)
    while depth < order && s.derivative[v] != 0
      v = s.derivative[v]
      depth += 1
      push!(read, v)
    end
    key[k] = depth + ((depth < order && s.variables[v] in constants) ? 1000 : 0)
  end
  resize!(key, n + length(read))
  for (k::Int, x::Int) in enumerate(read)
    key[n + k] = findfirst(==(x), read)::Int
  end
  return key
end

"""
    positionsOf(eq, byPosition, j) -> Equation

The equation of the positions differentiated at least `j` times: a scalar equation itself; of
an if-equation (`eq` holding the positions differentiated at least `j - 1` times), the if-equation
of those positions.
"""
positionsOf(eq::IR.Equation, ::Vector{Int}, ::Int)::IR.Equation = eq

function positionsOf(eq::IR.IF_EQUATION, byPosition::Vector{Int}, j::Int)::IR.Equation
  #= `eq` holds the positions with order >= j - 1, in order: the indices among them of those with order >= j =#
  local held = Int[k for k in eachindex(byPosition) if byPosition[k] >= j - 1]
  local keep = Int[i for (i, k) in enumerate(held) if byPosition[k] >= j]
  length(keep) == length(held) && return eq
  #= the else-branch reversed (as the lowering keeps it): its equation of position i is its (n + 1 - i)-th =#
  local n = length(held)
  local elseEquations = IR.Equation[eq.elseEquations[n + 1 - i] for i in reverse(keep)]
  return IR.IF_EQUATION(IR.EquationBranch[IR.EquationBranch(b.condition, IR.Equation[b.equations[i] for i in keep]) for b in eq.branches],
                        elseEquations, eq.source, eq.attributes)
end

"The row `r` and its derivatives, in order."
function derivativeChain(s::Structure, r::Int)::Vector{Int}
  local out = Int[r]
  while s.differentiated[out[end]] != 0
    push!(out, s.differentiated[out[end]])
  end
  return out
end

"The last derivative of the row `r` (`derivativeChain`'s last), `r` itself where it has none."
function lastDerivative(s::Structure, r::Int)::Int
  while s.differentiated[r] != 0
    r = s.differentiated[r]
  end
  return r
end
