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

#= Dummy derivatives (S. E. Mattsson, G. Söderlind, Index reduction in differential-algebraic
   equations using dummy derivatives, SIAM J. Sci. Comput. 14(3), 1993) with Modelica's state
   selection (MLS 4.8.8.1): which derivatives become algebraic, so the states left are the ones
   StateSelect asks for, a choice that is regular at the start. =#

"""
    declaredClasses(s, partition, variables, natural; dynamic) -> Vector{StateSelect}

Each structure variable's StateSelect as declared: its `stateSelect` attribute, DEFAULT without
one (and for a variable the model does not declare, `\$DER.x`). With `dynamic` (the dynamic
state sets' ranking), a variable without one is NEVER where only index reduction differentiates
it (no equation of the model reads its derivative, `natural`): OpenModelica's rule
(`algebraicState` in its IndexReduction.mo), by which a MultiBody body keeps its quaternion and
angular velocity (StateSelect.avoid), not the rotation matrix entries of its frames; and no
higher than the highest StateSelect of its alias set where the set has one (MSL's Body declares
`r_0` avoid, its alias `frame_a.r_0`, whose derivative the body's equations read, none: the
body's position is avoided as its quaternion is; an alias of an `always` variable stays below
it).
"""
function declaredClasses(s::Structure, partition::IR.Partition, variables::IR.VariableSet, natural::BitVector;
                         dynamic::Bool = false)::Vector{IR.StateSelect}
  local classes = fill(IR.DEFAULT, length(s.variables))
  local root = dynamic ? aliasRoots(s, partition) : Int[]
  #= the highest StateSelect declared in each alias set, by its representative variable, where one is =#
  local explicit::Vector{IR.StateSelect} = fill(IR.NEVER, length(root))
  local given::BitVector = falses(length(root))
  for v in eachindex(s.variables)
    local var = get(variables, s.variables[v], nothing)
    (var === nothing || var.attributes.stateSelect === nothing) && continue
    classes[v] = var.attributes.stateSelect
    dynamic && (explicit[root[v]] = max(explicit[root[v]], classes[v]); given[root[v]] = true)
  end
  dynamic || return classes
  for v in eachindex(s.variables)
    local var = get(variables, s.variables[v], nothing)
    (var === nothing || var.attributes.stateSelect !== nothing) && continue
    local own = (s.derivative[v] != 0 && natural[s.derivative[v]]) ? IR.DEFAULT : IR.NEVER
    classes[v] = given[root[v]] ? min(explicit[root[v]], own) : own
  end
  return classes
end

"""
    dummyClass(s, declared, c) -> StateSelect

How much the candidate `c` (a derivative) should stay a state's derivative: making it a dummy
derivative makes the variable it is the derivative of algebraic, so its class is that
variable's StateSelect (`declared`, `declaredClasses`); NEVER for a derivative of a
derivative: `\$DER.x` is a state only where no declared variable can be (a declared `v = der(x)`
of StateSelect.avoid before it, as OpenModelica, which has no such candidate, chooses).
"""
function dummyClass(s::Structure, declared::Vector{IR.StateSelect}, c::Int)::IR.StateSelect
  local a = s.antiderivative[c]
  a == 0 && return IR.DEFAULT
  s.antiderivative[a] != 0 && return IR.NEVER
  return declared[a]
end

"""
    aliasClasses(s, partition, variables, declared) -> Vector{StateSelect}

Each structure variable's StateSelect as OpenModelica reads it after its alias elimination: the
highest one declared in its alias set (`declared`; the variables `a = b`, `a = -b` equations
join: RollingWheelSet's `der_theta1(stateSelect = always)` and its joint's `der_theta1`);
NEVER for a set of derivative variables only (`\$DER.x` is a state only where no declared
variable can be; by the kinds, `antiderivatives`).
"""
function aliasClasses(s::Structure, partition::IR.Partition, variables::IR.VariableSet,
                      declared::Vector{IR.StateSelect})::Vector{IR.StateSelect}
  local root = aliasRoots(s, partition)
  #= by the set's representative variable; NEVER where no declared variable is in it =#
  local best::Vector{IR.StateSelect} = fill(IR.NEVER, length(s.variables))
  local antiderivative::Dict{Symbol, Symbol} = antiderivatives(variables)
  for v in eachindex(s.variables)
    (haskey(variables, s.variables[v]) && !haskey(antiderivative, s.variables[v])) || continue
    best[root[v]] = max(best[root[v]], declared[v])
  end
  return best[root]
end

"""
    aliasRoots(s, partition) -> Vector{Int}

Each structure variable's alias set, as a representative variable: the sets the alias equations
of `partition` (`a = b`, `a = -b`) join.
"""
function aliasRoots(s::Structure, partition::IR.Partition; shapes::Union{Nothing, EquationShapes} = nothing)::Vector{Int}
  local parent = collect(eachindex(s.variables))
  #= an equation not written (`RowSource`): an alias where its shape's first equation is one, of its own names =#
  local forms::IdDict{ShapeClass, Union{Nothing, Tuple{Int, Int}}} = IdDict{ShapeClass, Union{Nothing, Tuple{Int, Int}}}()
  for i::Int in eachindex(partition.equations)
    local pair::Union{Nothing, Tuple{Symbol, Symbol}} = nothing
    if isassigned(partition.equations, i)
      pair = aliasPair(partition.equations[i])
    else
      local shape::EquationShape = shapeAt!(shapes::EquationShapes, partition.equations, i)::EquationShape
      local class::ShapeClass = shape.class
      local form::Union{Nothing, Tuple{Int, Int}} = get!(() -> aliasPairForm(class), forms, class)
      form === nothing || (pair = (shape.names[form[1]], shape.names[form[2]]))
    end
    pair === nothing && continue
    local (a, b) = (get(s.index, first(pair), 0), get(s.index, last(pair), 0))
    (a == 0 || b == 0) && continue
    local (ra::Int, rb::Int) = (aliasRoot!(parent, a), aliasRoot!(parent, b))
    ra == rb || (parent[ra] = rb)
  end
  return Int[aliasRoot!(parent, v) for v in eachindex(s.variables)]
end

"The root of `v` in `aliasRoots`' union-find `parent`, the path to it halved."
function aliasRoot!(parent::Vector{Int}, v::Int)::Int
  while parent[v] != v
    parent[v] = parent[parent[v]]
    v = parent[v]
  end
  return v
end

"The positions among `class.names` of the two variables its first equation makes aliases (`aliasPair`); `nothing`: none."
function aliasPairForm(class::ShapeClass)::Union{Nothing, Tuple{Int, Int}}
  local own::Union{Nothing, Tuple{Symbol, Symbol}} =
    aliasPair(IR.SCALAR_EQUATION(class.lhs, class.rhs, IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
  own === nothing && return nothing
  return (IR.shapePosition(class.names, own[1]), IR.shapePosition(class.names, own[2]))
end

"The two variables of an alias equation (`a = b`, `a = -b`, `-a = b`); `nothing` for another equation."
function aliasPair(eq::IR.Equation)::Union{Nothing, Tuple{Symbol, Symbol}}
  eq isa IR.SCALAR_EQUATION || return nothing
  local a::Union{Nothing, Symbol} = aliasedName(eq.lhs)
  a === nothing && return nothing
  local b::Union{Nothing, Symbol} = aliasedName(eq.rhs)
  return b === nothing ? nothing : (a, b)
end

"The variable a side of an alias equation names (`a`, `-a`); `nothing` for another expression."
function aliasedName(@nospecialize(e::IR.Expression))::Union{Nothing, Symbol}
  e isa IR.CREF && return e.cref.name
  (e isa IR.UNARY && e.op === IR.UMINUS) || return nothing
  local x::IR.Expression = e.exp
  return x isa IR.CREF ? x.cref.name : nothing
end

"""
    candidateClass(s, aliasClass, declared, c) -> Int

The order of the candidate `c` among the dummy derivatives: by the StateSelect of the alias set
of the variable it is the derivative of (`aliasClasses`), within that by the variable's own
StateSelect (`dummyClass`: of two aliases the one declared `always` stays the state).
"""
function candidateClass(s::Structure, aliasClass::Vector{IR.StateSelect}, declared::Vector{IR.StateSelect}, c::Int)::Int
  local a = s.antiderivative[c]
  local set = a == 0 ? IR.DEFAULT : aliasClass[a]
  return 10 * Int(set) + Int(dummyClass(s, declared, c))
end

"Whether the candidate `c` is the derivative of a variable of `fixed = true`."
function fixedStart(s::Structure, variables::IR.VariableSet, c::Int)::Bool
  local a = s.antiderivative[c]
  local var = a == 0 ? nothing : get(variables, s.variables[a], nothing)
  return var !== nothing && var.attributes.fixed isa IR.BOOLEAN && var.attributes.fixed.value
end

"""
    rowEquation(s, r, partition, differentiated, functions) -> Equation

The equation of row `r`: the partition's equation (inlined, as the structure reads it), or its
derivative of the row's order; of an if-equation the row's position as one scalar equation
(`ifPosition`: its Jacobian entries are those of the branch the start values take, MSL
SMEE_Generator's ramp `if time < 0.1 then ... else ...`).
"""
function rowEquation(s::Structure, r::Int, partition::IR.Partition, differentiated::Dict{Int, Vector{IR.Equation}},
                     functions::Dict{Symbol, IR.ModelicaFunction})::IR.Equation
  local k = rowOrder(s, r)
  local eq = s.rows[r].equation
  local e = k == 0 ? inlinedEquation!(s, eq, partition, functions) : differentiated[eq][k]
  return e isa IR.IF_EQUATION ? ifPosition(e, positionIndex(s, r)) : e
end

"""
    positionIndex(s, r) -> Int

The index of row `r`'s position in its equation's derivative of the row's order, which holds the
positions differentiated at least that often, in order (`positionsOf`); the position itself at
order 0.
"""
function positionIndex(s::Structure, r::Int)::Int
  local k = rowOrder(s, r)
  local (eq, p) = (s.rows[r].equation, s.rows[r].position)
  k == 0 && return p
  local n = 0
  for r0 in eachindex(s.rows)
    (s.origin[r0] == 0 && s.rows[r0].equation == eq && s.rows[r0].position <= p) || continue
    rowOrder(s, last(derivativeChain(s, r0))) >= k && (n += 1)
  end
  return n
end

"""
    ifPosition(eq, k) -> Equation

The equations of an if-equation at position `k` as one scalar equation, its residual the
if-expression of the branches' (`if c1 then lhs1 - rhs1 elseif ... else lhs - rhs end = 0`);
the if-equation itself where a position holds another kind of equation.
"""
function ifPosition(eq::IR.IF_EQUATION, k::Int)::IR.Equation
  local es = positionEquations(eq, k)
  all(e -> e isa IR.SCALAR_EQUATION, es) || return eq
  local otherwise::IR.SCALAR_EQUATION = es[end]
  local value::IR.Expression = minus(otherwise.lhs, otherwise.rhs)
  for i::Int in length(eq.branches):-1:1
    local taken::IR.SCALAR_EQUATION = es[i]
    value = IR.IF_EXPRESSION(eq.branches[i].condition, minus(taken.lhs, taken.rhs), value, IR.T_REAL())
  end
  return IR.SCALAR_EQUATION(value, ZERO, IR.T_REAL(), eq.source, eq.attributes)
end

"""
    partialDerivative(eq, name, functions) -> Union{Nothing, Expression}

The partial derivative of a scalar equation's residual (`lhs - rhs`) by the variable `name`;
`nothing` for an if-equation or where differentiation does not handle the equation.
"""
function partialDerivative(@nospecialize(eq::IR.Equation), name::Symbol, functions::Dict{Symbol, IR.ModelicaFunction};
                           derivativeCalls::Bool = false)::Union{Nothing, IR.Expression}
  eq isa IR.SCALAR_EQUATION || return nothing
  local seeds = Seeds(n -> n === name ? ONE : nothing, 0.0, functions, Symbol[], derivativeCalls)
  return try
    minus(differentiate(eq.lhs, seeds), differentiate(eq.rhs, seeds))
  catch err
    err isa NotHandled || rethrow()
    nothing
  end
end

"""
    partialDerivative!(s, eq, name, functions) -> Union{Nothing, Expression}

`partialDerivative(eq, name, functions)` by the shape of `eq` (`shapeOf!`): the derivative of its class's first
equation by the reference at the position of `name`, made once and kept in `s` (`Structure.partials`), with the
references of `eq` in place; `nothing` as for that one. The choice of dummy derivatives differentiates each row of a
block by each candidate, at up to four points and for the dynamic sets again, and the blocks of an array of components
are one another renamed: ScalableTestSuite SteamPipe, one block a volume, whose `der(d) = rho_ph_der(...)` is not
differentiated by a call's argument (NotHandled, thrown and caught at 0.85 ms each: 8 to 10 a volume, 11 ms of
index reduction a volume).

Made for `eq` itself where a renamed derivative is not told by the shape (`sharedPartial`): `eq` has no shape or does
not name `name`; it or its class reads `time` (a reference like any other to a shape, `y = time` is `a = b`;
differentiation gives it no seed); the class's equation takes a part of a value (a record's field, an array's
element: a reference differentiation makes from another) or reads a whole array or record; its derivative reads a
reference the class does not name
(an inlined function's field of a record argument). And for an if-equation's position (`ifPosition`: a new equation
at each call, which the shapes would keep).
"""
function partialDerivative!(s::Structure, @nospecialize(eq::IR.Equation), name::Symbol,
                            functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.Expression}
  eq isa IR.SCALAR_EQUATION || return partialDerivative(eq, name, functions)
  (eq.lhs isa IR.IF_EXPRESSION && eq.rhs === ZERO) && return partialDerivative(eq, name, functions)
  local shape::Union{Nothing, EquationShape} = shapeOf!(s.shapes, eq)
  shape === nothing && return partialDerivative(eq, name, functions)
  local k::Int = IR.shapePosition(shape.names, name)
  (k == 0 || IR.shapePosition(shape.names, :time) != 0) && return partialDerivative(eq, name, functions)
  local class::ShapeClass = shape.class
  local key::Tuple{ShapeClass, Int} = (class, k)
  local d::ShapePartial = get!(() -> sharedPartial(class, k, eq, functions), s.partials, key)
  d === missing && return partialDerivative(eq, name, functions)
  (d === nothing || shape.names === class.names) && return d
  #= the references of `eq` by name, the first node of each =#
  local nodes::Dict{Symbol, IR.CREF} = Dict{Symbol, IR.CREF}()
  local note::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF && !haskey(nodes, x.cref.name) && (nodes[x.cref.name] = x)
    false
  end
  IR.anyExp(note, eq.lhs)
  IR.anyExp(note, eq.rhs)
  local missed::Base.RefValue{Bool} = Base.RefValue{Bool}(false)
  local rename::Function = (@nospecialize(x::IR.Expression)) -> begin
    x isa IR.CREF || return x
    local j::Int = IR.shapePosition(class.names, x.cref.name)
    local own::Union{Nothing, IR.CREF} = j == 0 ? nothing : get(nodes, shape.names[j], nothing)
    own === nothing && (missed[] = true; return x)
    return IR.CREF(own.cref, x.ty)
  end
  local renamed::IR.Expression = IR.mapExp(rename, d)
  return missed[] ? partialDerivative(eq, name, functions) : renamed
end

"""
    sharedPartial(class, k, eq, functions) -> ShapePartial

The partial derivative of the first equation of `class` by its `k`-th reference (`partialDerivative`; the equation's
type, source and attributes those of `eq`, one of the class) for the class's equations to take renamed
(`partialDerivative!`); `missing` where they do not: the class reads `time`, takes a part of a reference's value
(`IR.SUBSCRIPTED`, `IR.RECORD_ELEMENT`, `IR.TUPLE_ELEMENT` of an `IR.CREF`), reads a whole array or record (a shape
does not tell whether another of its names is an element or field of it: `f(a) + b.T` and `f(r) + r.T` are one
shape, their derivatives by the field are not one another renamed), or the derivative reads a reference the class
does not name. A part of another value (a call's result: MSL Spice3's `bjtNoBypassCode(...)[k]`, 2160 equations of
Spice3BenchmarkFourBitBinaryAdder differentiated one by one, 7.9 s) names no reference of its own.
"""
function sharedPartial(class::ShapeClass, k::Int, eq::IR.SCALAR_EQUATION,
                       functions::Dict{Symbol, IR.ModelicaFunction})::ShapePartial
  IR.shapePosition(class.names, :time) != 0 && return missing
  local part::Function = (@nospecialize(x::IR.Expression)) ->
    (x isa Union{IR.SUBSCRIPTED, IR.RECORD_ELEMENT, IR.TUPLE_ELEMENT} && x.exp isa IR.CREF) ||
    (x isa IR.CREF && x.ty isa Union{IR.T_ARRAY, IR.T_RECORD})
  (IR.anyExp(part, class.lhs) || IR.anyExp(part, class.rhs)) && return missing
  local d::Union{Nothing, IR.Expression} =
    partialDerivative(IR.SCALAR_EQUATION(class.lhs, class.rhs, eq.ty, eq.source, eq.attributes), class.names[k], functions)
  d === nothing && return nothing
  local foreign::Function = (@nospecialize(x::IR.Expression)) -> x isa IR.CREF && IR.shapePosition(class.names, x.cref.name) == 0
  return IR.anyExp(foreign, d) ? missing : d
end

"Whether `e` reads no continuous variable of `s` (nor `time`): a constant entry of a Jacobian."
function isConstantEntry(e::IR.Expression, s::Structure)::Bool
  return !IR.anyExp((x::IR.Expression) -> x isa IR.CREF && (x.cref.name === :time || haskey(s.index, x.cref.name)), e)
end

"""
    components(rows, columns, reads) -> Vector{Tuple{Vector{Int}, Vector{Int}}}

The independent blocks of a rows-by-columns structure (connected components of its bipartite
graph; `reads[r]`: what the row `r` of `rows` reads, the columns among it): selection can be
made block by block.
"""
function components(rows::Vector{Int}, columns::Vector{Int}, reads::Vector{Vector{Int}})::Vector{Tuple{Vector{Int}, Vector{Int}}}
  #= the rows by their indices, the columns next to them by the negative of theirs =#
  local parent::Dict{Int, Int} = sizehint!(Dict{Int, Int}(), length(rows) + length(columns))
  for r::Int in rows
    parent[r] = r
  end
  for c::Int in columns
    parent[-c] = -c
  end
  for r::Int in rows
    local a::Int = findRoot!(parent, r)
    for c::Int in reads[r]
      haskey(parent, -c) || continue
      local b::Int = findRoot!(parent, -c)
      a == b && continue
      parent[a] = b
      a = b
    end
  end
  local groups::Dict{Int, Tuple{Vector{Int}, Vector{Int}}} = Dict{Int, Tuple{Vector{Int}, Vector{Int}}}()
  for r::Int in rows
    push!(get!(() -> (Int[], Int[]), groups, findRoot!(parent, r))[1], r)
  end
  for c::Int in columns
    push!(get!(() -> (Int[], Int[]), groups, findRoot!(parent, -c))[2], c)
  end
  return collect(values(groups))
end

"""
    choiceClasses(s, columns, aliasClass, declared, natural) -> Dict{Int, Int}

The order of the candidate `columns` by class in `chooseDummies` (the lower first a dummy): by
`candidateClass`, within one the derivatives the model's own equations read (`natural`) after
the others.
"""
choiceClasses(s::Structure, columns::Vector{Int}, aliasClass::Vector{IR.StateSelect}, declared::Vector{IR.StateSelect},
              natural::BitVector)::Dict{Int, Int} =
  Dict{Int, Int}(c => 2 * candidateClass(s, aliasClass, declared, c) + (natural[c] ? 1 : 0) for c in columns)

"Whether the candidate `c` is the derivative of a StateSelect.always variable, by its class (`choiceClasses`)."
isAlways(classes::Dict{Int, Int}, c::Int)::Bool = (classes[c] ÷ 2) % 10 == Int(IR.ALWAYS)

"Whether the choice `chosen` makes the derivative of a StateSelect.always variable a dummy."
function needsAlways(chosen::Vector{Int}, classes::Dict{Int, Int})::Bool
  for c::Int in chosen
    isAlways(classes, c) && return true
  end
  return false
end

"""
    chooseDummies(s, rows, columns, ...) -> Vector{Int}

`length(rows)` of `columns` making the Jacobian d rows / d columns regular: the dummy
derivatives of this level, by the module's priority rule (see `IndexReduction`). The columns
are tried by StateSelect (never, avoid, default, prefer; always only if nothing else
regularizes; of the alias set, then of the variable itself: `candidateClass`), within one the
derivatives the model's own equations do not read before those they read (`natural`: of a
variable the model gives an equation for its derivative, a state as OpenModelica keeps it; MSL
MultiPhase Rectifier's inductor currents, not the source's pin currents), then first the
columns with constant entries (`x = L * sin(phi)` keeps phi the state, as
OpenModelica), then by the largest pivot of the Jacobian at the start values (Gaussian
elimination with pivoting in the class's columns), among equals the derivative of a derivative
variable, then a variable without a fixed start, then the later variable (so the first
declared and the fixed stay states, as OpenModelica chooses). Where the start values do not
give a regular choice, their pivots are kept and the rest chosen first at the start values
carried through the relations explicit equations give (`propagatedValues` without `generic`,
computed once in `start`: a start given to `body.r_0` only, the Jacobian reading the line
force's `r_rel_0`, MSL MultiBody's SpringDamperSystem), then at a generic point (a special
start, all currents 0, makes entries vanish): first one that keeps those relations
(`propagatedValues`, computed once in `generic`), then `genericValues`, else structurally,
those pivots first. The derivative of a StateSelect.always variable that one point gives (the other
entries zero there: MSL MultiBody SpringDamperParallel's point mass on a universal joint, whose rotation
matrices have no declared start) is no pivot kept: the next points are tried for a choice without one.
"""
function chooseDummies(s::Structure, rows::Vector{Int}, columns::Vector{Int}, partition::IR.Partition,
                       differentiated::Dict{Int, Vector{IR.Equation}}, variables::IR.VariableSet,
                       functions::Dict{Symbol, IR.ModelicaFunction}, values::StartValues,
                       classes::Dict{Int, Int}, natural::BitVector,
                       generic::Base.RefValue{Union{Nothing, StartValues}},
                       start::Base.RefValue{Union{Nothing, StartValues}})::Vector{Int}
  #= within a class, first the derivatives of derivative variables (`\$DER.x` has no name of its own: a
     declared variable it equals, `w = der(phi)`, makes the better state), then of variables without
     a fixed start (of the aliases `I1.phi`, `I1.flange_a.phi`, whose entries tie, the one the user
     fixed stays the state, as OpenModelica), then the later declared =#
  local ranked::Vector{NTuple{5, Int}} = sort!(NTuple{5, Int}[dummyRank(s, variables, classes, c) for c in columns])
  local order::Vector{Int} = Int[-last(k) for k in ranked]
  local undifferentiated::Base.RefValue{Bool} = Base.RefValue{Bool}(false)
  local atStart = numericChoice(s, rows, order, classes, partition, differentiated, functions, values; partial = true,
                                undifferentiated)
  (atStart !== nothing && length(atStart) == length(rows) && !needsAlways(atStart, classes)) && return atStart
  #= a choice that needs an always variable's derivative: returned where no point gives another (`dummyDerivatives`
     refuses it), not a structural one whose Jacobian is singular =#
  local refused::Union{Nothing, Vector{Int}} = (atStart !== nothing && length(atStart) == length(rows)) ? atStart : nothing
  #= an entry that differentiation does not give (a derivative function's call by its argument: NotHandled) is
     missing at every point: no numeric choice, and the points below are not made for it (the carried start values
     and the generic point of a pipe of 1280 volumes with IF97: 2.5 ms and 3.3 MB a volume, each choice `nothing`).
     The carried start values are made here as before (`start`: `carriedStarts` reads them, of the structure as it
     is now) =#
  if undifferentiated[]
    start[] === nothing &&
      (start[] = propagatedValues(s, partition, differentiated, functions, values, natural; generic = false))
    return structuralChoice(s, rows, order)
  end
  #= the declared start values alone can make the Jacobian singular: the pivots they give kept, the rest at the start
     values carried through the explicit relations (a variable without a start that an equation gives from those
     with one); a special start (all currents 0) is singular there too: then at a generic point that keeps the
     relations (`propagatedValues`), else at one that does not =#
  local forced::Vector{Int} = atStart === nothing ? Int[] : Int[c for c in atStart if !isAlways(classes, c)]
  start[] === nothing &&
    (start[] = propagatedValues(s, partition, differentiated, functions, values, natural; generic = false))
  local carried = numericChoice(s, rows, order, classes, partition, differentiated, functions, something(start[]);
                                forced)
  (carried === nothing || needsAlways(carried, classes)) || return carried
  refused === nothing && (refused = carried)
  generic[] === nothing && (generic[] = propagatedValues(s, partition, differentiated, functions, values, natural))
  for point in (something(generic[]), genericValues(values))
    local numeric = numericChoice(s, rows, order, classes, partition, differentiated, functions, point; forced)
    (numeric === nothing || needsAlways(numeric, classes)) || return numeric
    refused === nothing && (refused = numeric)
  end
  refused === nothing || return refused
  order = let isForced = Set{Int}(forced); vcat(forced, filter(c -> !(c in isForced), order)) end
  return structuralChoice(s, rows, order)
end

"The place of the candidate `c` in the order `chooseDummies` tries them in: the lower first, `-c` last."
dummyRank(s::Structure, variables::IR.VariableSet, classes::Dict{Int, Int}, c::Int)::NTuple{5, Int} =
  (classes[c], isFirstDerivative(s, c) ? 1 : 0, fixedStart(s, variables, c) ? 1 : 0, -baseVariable(s, c), -c)

"Whether `c` is the derivative of a variable that is no derivative itself."
isFirstDerivative(s::Structure, c::Int)::Bool = s.antiderivative[c] != 0 && s.antiderivative[s.antiderivative[c]] == 0

"""
    numericChoice(s, rows, order, classes, partition, differentiated, functions, values) -> Union{Nothing, Vector{Int}}

`chooseDummies`' choice by the Jacobian of the rows by the candidate columns at `values`:
Gaussian elimination with pivoting, the `forced` columns first, then the columns in the classes'
order (each class its constant columns first), the largest pivot of a class first; `nothing`
where an entry does not evaluate, a forced column has no pivot, or the classes give fewer pivots
than rows (with `partial`, the pivots found). `undifferentiated`: set where the entry reached is one that
differentiation does not give (`partialDerivative!`: `nothing` at any values).
"""
function numericChoice(s::Structure, rows::Vector{Int}, order::Vector{Int}, classes::Dict{Int, Int}, partition::IR.Partition,
                       differentiated::Dict{Int, Vector{IR.Equation}}, functions::Dict{Symbol, IR.ModelicaFunction},
                       values::StartValues; forced::Vector{Int} = Int[], partial::Bool = false,
                       undifferentiated::Union{Nothing, Base.RefValue{Bool}} = nothing)::Union{Nothing, Vector{Int}}
  #= the nonzero entries (row, column, value), the rows' incidence read (a block can hold thousands of rows) =#
  local position = Dict{Int, Int}(c => j for (j, c) in enumerate(order))
  local entries = Tuple{Int, Int, Float64}[]
  local constant = trues(length(order))
  local nonzero = falses(length(order))
  for (i, r) in enumerate(rows)
    local eq = rowEquation(s, r, partition, differentiated, functions)
    for c in s.incidence[r]
      local j = get(position, c, 0)
      j == 0 && continue
      local d = partialDerivative!(s, eq, s.variables[c], functions)
      (d === nothing && undifferentiated !== nothing) && (undifferentiated[] = true)
      local x = d === nothing ? nothing : evaluate(d, values)
      x === nothing && return nothing
      x == 0 && continue
      push!(entries, (i, j, x))
      nonzero[j] = true
      (constant[j] && !isConstantEntry(d, s)) && (constant[j] = false)
    end
  end
  #= within a class, first the columns whose entries are constant (the variable solved linearly,
     `x = L * sin(phi)`'s x): an entry that reads the states (`L * cos(phi)`) can vanish =#
  local groups = [(classes[order[j]], constant[j] && nonzero[j] ? 0 : 1) for j in eachindex(order)]
  local perm = sortperm(groups; alg = Base.Sort.MergeSort)
  local moved = invperm(perm)
  #= `columns`, not `order` again: the comprehension above reads `order`, and a reassigned capture is boxed =#
  local columns::Vector{Int} = order[perm]
  groups = groups[perm]
  local A = Elimination(length(rows), length(columns))
  local scale = 1.0
  for (i, j, x) in entries
    setEntry!(A, i, moved[j], x)
    scale = max(scale, abs(x))
  end
  local tolerance = 1e-10 * scale
  A.negligible = 1e-15 * scale
  #= a pivot takes a row: at most as many as rows, the first `n` made =#
  local chosen::Vector{Int} = Vector{Int}(undef, length(rows))
  local n::Int = 0
  #= the columns already chosen elsewhere (at the start values) first, each by its largest entry =#
  for c::Int in forced
    local k::Int = get(position, c, 0)
    k == 0 && return nothing
    local bj::Int = moved[k]
    local (_, bi, _) = largestEntry(A, bj:bj, tolerance)
    bi == 0 && return nothing
    eliminate!(A, bi, bj)
    n += 1
    chosen[n] = c
  end
  local j0 = 1
  while n < length(rows) && j0 <= length(columns)
    #= the columns of the next StateSelect class (its constant columns, then the others) =#
    local j1 = j0
    while j1 < length(columns) && groups[j1 + 1] == groups[j0]
      j1 += 1
    end
    while n < length(rows)
      local (_, bi, bj) = largestEntry(A, j0:j1, tolerance)
      bi == 0 && break
      eliminate!(A, bi, bj)
      n += 1
      chosen[n] = columns[bj]
    end
    j0 = j1 + 1
  end
  return (partial || n == length(rows)) ? resize!(chosen, n) : nothing
end

"""
    Elimination(m, n)

`numericChoice`'s matrix, sparse: each row's nonzero entries by column, each column's rows with
an entry, the rows still active and the columns taken as pivots; entries below `negligible`
(cancelled by elimination) are dropped. For the pivot search (`largestEntry`): each column's largest entry among
the active rows and its row (`best`, `bestRow`: of a column taken or without such an entry -Inf and 0), kept in a
tree of maxima over the columns (`tree`, `leaves` its width), made again for the columns a step changed (`stale`,
`changed`). Searched entry by entry over every untaken column at each pivot, a block of n rows took n^2 steps: a
chain of 1600 rods is one block of 9595, 0.42 s of the 1.2 s of its index reduction.
"""
mutable struct Elimination
  rows::Vector{Dict{Int, Float64}}
  columns::Vector{Set{Int}}
  active::BitVector
  taken::BitVector
  negligible::Float64
  best::Vector{Float64}
  bestRow::Vector{Int}
  stale::BitVector
  changed::Vector{Int}
  leaves::Int
  tree::Vector{Float64}
end

function Elimination(m::Int, n::Int)
  local leaves::Int = max(1, nextpow(2, n))
  return Elimination([Dict{Int, Float64}() for _ in 1:m], [Set{Int}() for _ in 1:n], trues(m), falses(n), 0.0,
                     fill(-Inf, n), zeros(Int, n), falses(n), Int[], leaves, fill(-Inf, 2 * leaves))
end

"Column `j` of `A` changed (an entry, a row's activity, taken): its largest entry is found again at the next search."
function staleColumn!(A::Elimination, j::Int)::Nothing
  A.stale[j] && return nothing
  A.stale[j] = true
  push!(A.changed, j)
  return nothing
end

"Entry (i, j) of `A` set to `x` (dropped where it is negligible)."
function setEntry!(A::Elimination, i::Int, j::Int, x::Float64)::Nothing
  if abs(x) <= A.negligible
    pop!(A.rows[i], j, nothing) === nothing || delete!(A.columns[j], i)
  else
    A.rows[i][j] = x
    push!(A.columns[j], i)
  end
  staleColumn!(A, j)
  return nothing
end

"The largest entries of the columns that changed found again, and the tree of maxima with them."
function refreshColumns!(A::Elimination)::Nothing
  for j::Int in A.changed
    A.stale[j] = false
    local (best::Float64, row::Int) = (-Inf, 0)
    if !A.taken[j]
      #= the first of the largest, in the column's own order: as the search entry by entry took it =#
      for i::Int in A.columns[j]
        A.active[i] || continue
        local x::Float64 = abs(A.rows[i][j])
        x > best && ((best, row) = (x, i))
      end
    end
    A.best[j] = best
    A.bestRow[j] = row
    local node::Int = A.leaves + j - 1
    A.tree[node] = best
    node >>= 1
    while node >= 1
      A.tree[node] = max(A.tree[2 * node], A.tree[2 * node + 1])
      node >>= 1
    end
  end
  empty!(A.changed)
  return nothing
end

"The largest of the columns `lo:hi` in the subtree `node` of `A.tree` (over the columns `from:to`) and the first column that has it; (-Inf, 0) where there is none."
function largestColumn(A::Elimination, node::Int, from::Int, to::Int, lo::Int, hi::Int)::Tuple{Float64, Int}
  (hi < from || to < lo || A.tree[node] == -Inf) && return (-Inf, 0)
  from == to && return (A.tree[node], from)
  local middle::Int = (from + to) >> 1
  if lo <= from && to <= hi
    #= the whole subtree: down to the first leaf of its maximum =#
    return A.tree[2 * node] >= A.tree[2 * node + 1] ? largestColumn(A, 2 * node, from, middle, lo, hi) :
                                                      largestColumn(A, 2 * node + 1, middle + 1, to, lo, hi)
  end
  local (a::Float64, ja::Int) = largestColumn(A, 2 * node, from, middle, lo, hi)
  local (b::Float64, jb::Int) = largestColumn(A, 2 * node + 1, middle + 1, to, lo, hi)
  return (ja != 0 && (jb == 0 || a >= b)) ? (a, ja) : (b, jb)
end

"""
The largest entry above `tolerance` of the active rows in the untaken columns `js`: (its magnitude, row, column); row 0
where none is. Of equal ones the first column's, in it the first of the column's own order.
"""
function largestEntry(A::Elimination, js::UnitRange{Int}, tolerance::Float64)::Tuple{Float64, Int, Int}
  refreshColumns!(A)
  local (best::Float64, j::Int) = largestColumn(A, 1, 1, A.leaves, first(js), last(js))
  (j == 0 || !(best > tolerance)) && return (tolerance, 0, 0)
  return (best, A.bestRow[j], j)
end

"""
    eliminate!(A, bi, bj)

One step of `numericChoice`'s elimination: entry (bi, bj) the pivot, its row and column taken,
the column cleared in the active rows.
"""
function eliminate!(A::Elimination, bi::Int, bj::Int)::Nothing
  A.taken[bj] = true
  A.active[bi] = false
  local pivotRow = A.rows[bi]
  #= the pivot's row is no candidate any more: in each of its columns =#
  foreach((k::Int) -> staleColumn!(A, k), keys(pivotRow))
  local p = pivotRow[bj]
  for i in collect(A.columns[bj])
    (i == bi || !A.active[i]) && continue
    local row = A.rows[i]
    local f = row[bj] / p
    for (k, v) in pivotRow
      k == bj ? setEntry!(A, i, k, 0.0) : setEntry!(A, i, k, get(row, k, 0.0) - f * v)
    end
  end
  return nothing
end

"""
    propagatedValues(s, partition, differentiated, functions, values, natural; generic = true) -> StartValues

A generic point that keeps the relations the equations give explicitly: a variable an equation
determines once the others it reads are known (linear in it: `gamma = p * phi`, a connection's
`a = b`, their derivatives) takes the value that equation gives there (`solveAt`); where none is
left to solve, the next of the others takes its start moved by `genericOffset` (`genericValues`),
the states first (of the derivatives the model's own equations read, `natural`), lower
derivatives before higher. `genericValues` alone moves apart two variables an equation ties
(MSL ActuatorWithNoise: the machine's rotor angle and its controller's), where a choice regular
there is singular on every trajectory. Without `generic`, the start values carried through
those relations instead, an estimate of the initial point: the others take their start as it
is (0 where none is given), those of a fixed start first, then those of a given start
(`startRank`), so a variable without a start takes what an equation gives from those with one.
"""
function propagatedValues(s::Structure, partition::IR.Partition, differentiated::Dict{Int, Vector{IR.Equation}},
                          functions::Dict{Symbol, IR.ModelicaFunction}, values::StartValues, natural::BitVector;
                          generic::Bool = true)::StartValues
  local point = generic ? genericValues(values) : ownValues(values)
  local assigned = falses(length(s.variables))
  local open = Int[length(s.incidence[r]) for r in eachindex(s.rows)]
  #= the rows that read each variable: counted, then filled in order =#
  local filled::Vector{Int} = zeros(Int, length(s.variables))
  for r::Int in eachindex(s.rows), c::Int in s.incidence[r]
    filled[c] += 1
  end
  local readers::Vector{Vector{Int}} = Vector{Int}[Vector{Int}(undef, n) for n in filled]
  fill!(filled, 0)
  for r::Int in eachindex(s.rows), c::Int in s.incidence[r]
    filled[c] += 1
    readers[c][filled[c]] = r
  end
  local queue = Int[r for r in eachindex(s.rows) if open[r] == 1]
  #= each variable's rank once, not at every comparison of the sort =#
  local ranked::Vector{NTuple{4, Int}} =
    sort!(NTuple{4, Int}[seedRank(s, values.variables, natural, generic, v) for v in eachindex(s.variables)])
  local seeds::Vector{Int} = Int[last(k) for k in ranked]
  local next = 1
  while true
    while !isempty(queue)
      local r = pop!(queue)
      open[r] == 1 || continue
      local c = s.incidence[r][findfirst(v -> !assigned[v], s.incidence[r])]
      local value = solveAt(s, rowEquation(s, r, partition, differentiated, functions), s.variables[c], functions, point)
      value === nothing && continue
      point.cache[s.variables[c]] = value
      markAssigned!(queue, assigned, open, readers, c)
    end
    while next <= length(seeds) && assigned[seeds[next]]
      next += 1
    end
    next > length(seeds) && break
    #= its start, at the generic point moved by its offset (a derivative, no variable of its own: from 0) =#
    local name = s.variables[seeds[next]]
    point.cache[name] = something(point(name), generic ? genericOffset(name) : 0.0)
    markAssigned!(queue, assigned, open, readers, seeds[next])
  end
  return point
end

"The order in which `propagatedValues` gives the variables their starts: that of variable `v`, itself last."
function seedRank(s::Structure, variables::IR.VariableSet, natural::BitVector, generic::Bool, v::Int)::NTuple{4, Int}
  local d::Int = s.derivative[v]
  return (generic ? 0 : startRank(s, variables, v), d != 0 && natural[d] ? 0 : 1, derivativeOrder(s, v), v)
end

"How much the start of variable `v` is given: 0 a fixed start, 1 a declared one, 2 none (or no variable of its own)."
function startRank(s::Structure, variables::IR.VariableSet, v::Int)::Int
  local var::Union{Nothing, IR.Variable} = get(variables, s.variables[v], nothing)
  (var === nothing || var.attributes.start === nothing) && return 2
  return var.attributes.fixed isa IR.BOOLEAN && var.attributes.fixed.value ? 0 : 1
end

"`propagatedValues`' step: variable `c` known, the rows that then read one unknown queued."
function markAssigned!(queue::Vector{Int}, assigned::BitVector, open::Vector{Int}, readers::Vector{Vector{Int}}, c::Int)::Nothing
  assigned[c] = true
  for r in readers[c]
    open[r] -= 1
    open[r] == 1 && push!(queue, r)
  end
  return nothing
end

"""
    solveAt(s, eq, name, functions, point) -> Union{Nothing, Float64}

The value of `name` that solves the scalar equation `eq`, the other variables at `point`: one
Newton step from its value there, exact as `eq` is linear in it; `nothing` where it is not, the
coefficient vanishes or a value is not known.
"""
function solveAt(s::Structure, eq::IR.Equation, name::Symbol, functions::Dict{Symbol, IR.ModelicaFunction},
                 point::StartValues)::Union{Nothing, Float64}
  eq isa IR.SCALAR_EQUATION || return nothing
  local d = partialDerivative!(s, eq, name, functions)
  (d === nothing || readsVariable(d, name)) && return nothing
  local coefficient = evaluate(d, point)
  (coefficient === nothing || abs(coefficient) < ZERO_PIVOT) && return nothing
  #= the guess in the cache while the residual is evaluated (a derivative has no variable of its own: 0) =#
  local guess = something(point(name), 0.0)
  point.cache[name] = guess
  local residual = evaluate(minus(eq.lhs, eq.rhs), point)
  residual === nothing && (delete!(point.cache, name); return nothing)
  return guess - residual / coefficient
end

"Whether `e` reads the variable `name`."
function readsVariable(e::IR.Expression, name::Symbol)::Bool
  return IR.anyExp((x::IR.Expression) -> x isa IR.CREF && x.cref.name === name, e)
end

"""
    structuralChoice(s, rows, order) -> Vector{Int}

The first columns in `order` that can be matched to the rows (a greedy choice in the transversal
matroid: a column is taken where a matching of the rows to the taken columns grows).
"""
function structuralChoice(s::Structure, rows::Vector{Int}, order::Vector{Int})::Vector{Int}
  local columnRows = Dict{Int, Vector{Int}}(c => Int[] for c in order)
  for (i, r) in enumerate(rows), c in s.incidence[r]
    local reading::Union{Nothing, Vector{Int}} = get(columnRows, c, nothing)
    reading === nothing || push!(reading, i)
  end
  local rowMatch::Vector{Int} = zeros(Int, length(rows))     # row -> column taken
  local chosen::Vector{Int} = Vector{Int}(undef, length(rows))
  local n::Int = 0
  local seen::Vector{Int} = zeros(Int, length(rows))         # row -> the last search that visited it
  for (search::Int, c::Int) in enumerate(order)
    n == length(rows) && break
    _augmentChoice!(rowMatch, columnRows, c, seen, search) || continue
    n += 1
    chosen[n] = c
  end
  n == length(rows) || throw(NotHandled("dummy derivatives: no regular choice of $(length(rows)) of $(length(order)) derivatives (a structural error)"))
  return chosen
end

"An augmenting path from `c` (`structuralChoice`'s matching; row `i` visited: `seen[i] == search`); `rowMatch` with it."
function _augmentChoice!(rowMatch::Vector{Int}, columnRows::Dict{Int, Vector{Int}}, c::Int, seen::Vector{Int},
                         search::Int)::Bool
  for i::Int in columnRows[c]
    seen[i] == search && continue
    seen[i] = search
    if rowMatch[i] == 0 || _augmentChoice!(rowMatch, columnRows, rowMatch[i], seen, search)
      rowMatch[i] = c
      return true
    end
  end
  return false
end

"""
    DynamicSet(level, candidates, chosen, jacobian, linked)

A dynamic state set (OpenModelica's state sets): of the derivatives `candidates` of a block of the
dummy derivatives' choice, as many as `jacobian` has rows are dummy derivatives, which ones
switched while the simulation runs to keep the largest pivots. The set's states are a selection of
the candidates' variables `V`, `x = A * V` and `der(x) = A * der(V)` with a discrete selection
matrix `A` (`dynamicSet!`). `chosen` are the dummies the start values choose, `jacobian` the
block's Jacobian by the candidates once its dummies of constant pivots are eliminated
(`staticElimination`: a quaternion's norm `2 Q`; a Cartesian pendulum's `2 x, 2 y` at both levels,
positions and velocities), whose pivots decide the choice. Each candidate is the derivative of a
variable that is no derivative itself, so the choice at one level does not change the candidates
of the next. `linked`: the candidates of the sets of the higher derivative levels that select
with it (`linkSets`), each in the order of `candidates`: a pendulum's velocities `vx, vy` with
its positions `x, y`, where `der(x) = vx`.
"""
struct DynamicSet
  level::Int
  candidates::Vector{Int}
  chosen::Vector{Int}
  jacobian::Matrix{IR.Expression}
  linked::Vector{Vector{Int}}
end

"""
    dynamicSets(s, level, rows, columns, chosen, classes, partition, differentiated, functions, values,
                natural, generic) -> Vector{DynamicSet}

The dynamic state sets of a block (`rows` by the candidate `columns`) whose dummies are `chosen`
(`chooseDummies` by `classes`), where its choice depends on the state: the dummies that remain
once those of constant pivots are eliminated (`staticElimination`, in the classes' order: a
pendulum's `der(\$DER.x)` by `der(\$DER.x) = der(vx)`, a body's position by its frame's) are
the choice to make, class by class; a class's candidates are its columns not eliminated, its
Jacobian the rows that remain and read no remaining dummy of another class (an entry that
vanishes at the generic point that keeps the explicit relations, `propagatedValues` in
`generic`, dropped: zero on the trajectories), split into its independent parts (two bodies'
quaternions). A part of one row and at least two candidates, each the derivative of a variable
that is no derivative, is a set: the block's determinant is its pivot times that of the other
rows by their dummies (MSL UniversalConstraint: a body's angles by the rotation constraint, its
positions by the translations'). None where the choice is static (no class with both dummies
and states, every dummy eliminated, or its pivots constants) or an entry does not
differentiate. One row only for now (the switch, `dynamicSet!`, compares single pivots): a
quaternion's norm (MSL MultiBody's bodies), a pendulum.
"""
function dynamicSets(s::Structure, level::Int, rows::Vector{Int}, columns::Vector{Int}, chosen::Vector{Int},
                     classes::Dict{Int, Int}, partition::IR.Partition, differentiated::Dict{Int, Vector{IR.Equation}},
                     functions::Dict{Symbol, IR.ModelicaFunction}, values::StartValues, natural::BitVector,
                     generic::Base.RefValue{Union{Nothing, StartValues}})::Vector{DynamicSet}
  #= a class with dummies and states has a choice to make =#
  local dummyCount = Dict{Int, Int}()
  foreach(c -> dummyCount[classes[c]] = get(dummyCount, classes[c], 0) + 1, chosen)
  any(((k, n),) -> count(c -> classes[c] == k, columns) > n, dummyCount) || return DynamicSet[]
  local equations = IR.Equation[rowEquation(s, r, partition, differentiated, functions) for r in rows]
  local order = sort(chosen; by = c -> classes[c], alg = Base.Sort.MergeSort)
  local reduced = staticElimination(s, rows, equations, order, columns, functions, values)
  reduced === nothing && return DynamicSet[]
  local (dummies, remaining, M) = reduced
  isempty(dummies) && return DynamicSet[]
  #= the dummies as a set: the membership tests here and below ran over the vector per entry =#
  local dummySet::Set{Int} = Set{Int}(dummies)
  local eliminated = Set{Int}(c for c in chosen if !(c in dummySet))
  local sets = DynamicSet[]
  #= an entry that vanishes at the generic point that keeps the explicit relations is zero on the trajectories
     (MSL ActuatorWithNoise: a rotor angle's, the machine's and its controller's angles tied, gamma = gammaC) =#
  generic[] === nothing && (generic[] = propagatedValues(s, partition, differentiated, functions, values, natural))
  for k::Int in unique(Int[classes[c] for c in dummies])
    local group::Vector{Int} = sort(Int[c for c in columns if classes[c] == k && !(c in eliminated)])
    local groupSet::Set{Int} = Set{Int}(group)
    #= the rows whose remaining dummies are all of class k: a one-row part of them reads no other class's dummy,
       so the block's determinant is its pivot times the other rows' by their dummies, whatever those rows read
       (MSL UniversalConstraint: the rotation constraint by the angles; the translations' rows by the positions
       and the angles); tested by the row's entries, not by every dummy =#
    local classRows::Vector{Int} = Int[i for i in remaining if all(c -> !(c in dummySet) || classes[c] == k, keys(M[i]))]
    for i in classRows
      local magnitudes::Dict{Int, Float64} =
        Dict{Int, Float64}(c => abs(something(evaluate(e, something(generic[])), Inf)) for (c, e) in M[i] if c in groupSet)
      local scale::Float64 = maximum((x for (_, x) in magnitudes if isfinite(x)); init = 0.0)
      for (c, x) in magnitudes
        (isfinite(x) && x <= 1e-10 * scale) && delete!(M[i], c)
      end
    end
    #= of the rows of the class only, those `components` reads =#
    local reads::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, length(M))
    for i::Int in classRows
      reads[i] = Int[c for c in group if haskey(M[i], c)]
    end
    for (partRows, partColumns) in components(classRows, group, reads)
      local partDummies::Vector{Int} = filter(c -> c in dummySet, partColumns)
      (length(partRows) == 1 && length(partDummies) == 1 && length(partColumns) >= 2) || continue
      all(c::Int -> isFirstDerivative(s, c), partColumns) || continue
      local candidates::Vector{Int} = sort(partColumns)
      local J::Matrix{IR.Expression} = IR.Expression[get(M[only(partRows)], c, ZERO) for _ in 1:1, c in candidates]
      isConstantEntry(M[only(partRows)][only(partDummies)], s) && continue
      push!(sets, DynamicSet(level, candidates, partDummies, J, Vector{Int}[]))
    end
  end
  return sets
end

"""
    staticElimination(s, rows, equations, order, columns, functions, values)
        -> Union{Nothing, Tuple{Vector{Int}, Vector{Int}, Vector{Dict{Int, Expression}}}}

The dummies of a block (`order`, the classes' order) that a constant pivot eliminates, the same
at every point, by symbolic Gaussian elimination of the block's Jacobian (`equations` by
`columns`): each dummy in turn by its largest constant entry in a row not yet a pivot's, again
while one more is eliminated. The dummies left (in `order`), the rows left (indices into `rows`)
and every row's entries by column (`nothing` where an entry does not differentiate or a constant
does not evaluate).
"""
function staticElimination(s::Structure, rows::Vector{Int}, equations::Vector{IR.Equation}, order::Vector{Int},
                           columns::Vector{Int}, functions::Dict{Symbol, IR.ModelicaFunction},
                           values::StartValues)::Union{Nothing, Tuple{Vector{Int}, Vector{Int}, Vector{Dict{Int, IR.Expression}}}}
  local wanted = Set{Int}(columns)
  local M = [Dict{Int, IR.Expression}() for _ in rows]
  #= the rows that have, or had, an entry in a column (one that has none any more is passed over) =#
  local rowsOf::Dict{Int, Vector{Int}} = Dict{Int, Vector{Int}}()
  for (i, r) in enumerate(rows), c in s.incidence[r]
    c in wanted || continue
    local d = partialDerivative!(s, equations[i], s.variables[c], functions)
    d === nothing && return nothing
    isZeroExp(d) && continue
    M[i][c] = d
    push!(get!(() -> Int[], rowsOf, c), i)
  end
  local active = trues(length(rows))
  #= The dummies are tried in `order`, pass after pass while one more is eliminated. A dummy tried without a constant
     pivot has none until an entry of its column changes (a row that is a pivot's only leaves), so only the dummies
     whose column an elimination changed are tried again: in the same pass those later in the order, in the next the
     earlier ones (`queue`: the pass and the place in the order, the next first). Every dummy against every row each
     pass, a chain of 3200 rods took 1.6 s and 505 MiB here (one block of 19195 rows). =#
  local place::Dict{Int, Int} = Dict{Int, Int}(c => k for (k, c) in enumerate(order))
  local eliminated::BitVector = falses(length(order))
  local queuedFor::Vector{Int} = fill(1, length(order))
  local queue::DataStructures.BinaryMinHeap{Tuple{Int, Int}} = DataStructures.BinaryMinHeap{Tuple{Int, Int}}()
  foreach((k::Int) -> push!(queue, (1, k)), eachindex(order))
  local noRows::Vector{Int} = Int[]
  while !isempty(queue)
    local (pass::Int, k::Int) = pop!(queue)
    #= queued again since, or eliminated =#
    (queuedFor[k] == pass && !eliminated[k]) || continue
    queuedFor[k] = 0
    local c::Int = order[k]
    #= the largest constant entry of the column, of equal ones the first row's =#
    local (pivot, value) = (0, 0.0)
    for i::Int in get(rowsOf, c, noRows)
      active[i] || continue
      local d::Union{Nothing, IR.Expression} = get(M[i], c, nothing)
      (d === nothing || !isConstantEntry(d, s)) && continue
      local x = evaluate(d, values)
      x === nothing && return nothing
      (abs(x) > max(abs(value), ZERO_PIVOT) || (pivot != 0 && abs(x) == abs(value) && i < pivot)) && ((pivot, value) = (i, x))
    end
    pivot == 0 && continue
    for i::Int in rowsOf[c]
      (i == pivot || !active[i]) && continue
      local row::Dict{Int, IR.Expression} = M[i]
      local below::Union{Nothing, IR.Expression} = get(row, c, nothing)
      below === nothing && continue
      local factor = times(real(1.0 / value), below)
      for (j, e) in M[pivot]
        if j == c
          delete!(row, c)
          continue
        end
        local entry::Union{Nothing, IR.Expression} = get(row, j, nothing)
        local updated = minus(entry === nothing ? ZERO : entry, times(factor, e))
        if isZero(updated)
          delete!(row, j)
        else
          entry === nothing && push!(get!(() -> Int[], rowsOf, j), i)
          row[j] = updated
        end
        #= the column's dummy tried again: later in this pass, or in the next =#
        local kj::Int = get(place, j, 0)
        (kj == 0 || kj == k || eliminated[kj]) && continue
        local due::Int = kj > k ? pass : pass + 1
        (queuedFor[kj] == 0 || due < queuedFor[kj]) || continue
        queuedFor[kj] = due
        push!(queue, (due, kj))
      end
    end
    active[pivot] = false
    eliminated[k] = true
  end
  return (Int[order[k] for k in eachindex(order) if !eliminated[k]], findall(active), M)
end

"""
    linkSets(s, sets, root) -> Vector{DynamicSet}

The dynamic sets with the set of each one's derivative level linked to it: a set whose variables
are aliases (`root`, `aliasRoots`) of the candidates of a set one level lower (`der(x) = vx`: a
pendulum's velocities `vx, vy` and the derivatives of its positions `x, y`) selects as that one
does, by its matrix, and goes into its `linked` (the switches would come at the same instant:
one switch keeps them together, the velocities the positions' derivatives).
"""
function linkSets(s::Structure, sets::Vector{DynamicSet}, root::Vector{Int})::Vector{DynamicSet}
  local linked = falses(length(sets))
  local bases = Pair{Int, DynamicSet}[]
  #= the lowest derivative levels first (the positions), each followed up its derivative chain =#
  for b in sortperm([set.level for set in sets]; rev = true)
    linked[b] && continue
    local levels = Vector{Int}[]
    local level::Int = sets[b].level
    local candidates::Vector{Int} = sets[b].candidates
    while true
      local next::Int = _derivativeSet(s, sets, root, linked, b, level, candidates)
      next == 0 && break
      local set = sets[next]
      candidates = Int[set.candidates[findfirst(d -> root[s.antiderivative[d]] == root[c], set.candidates)] for c in candidates]
      push!(levels, candidates)
      linked[next] = true
      level = set.level
    end
    push!(bases, b => DynamicSet(sets[b].level, sets[b].candidates, sets[b].chosen, sets[b].jacobian, levels))
  end
  return DynamicSet[set for (b, set) in sort(bases; by = first) if !linked[b]]
end

"""
The set of `sets` (`linkSets`) at `level - 1`, not `b` and not yet `linked`, whose candidates are the derivatives of
`candidates` (one each, by their roots `root`); 0 for none. A function: in `linkSets`' loop, which reassigns `level`
and `candidates`, a closure would box them.
"""
function _derivativeSet(s::Structure, sets::Vector{DynamicSet}, root::Vector{Int}, linked::BitVector, b::Int,
                        level::Int, candidates::Vector{Int})::Int
  for a::Int in eachindex(sets)
    local set::DynamicSet = sets[a]
    (!linked[a] && a != b && set.level == level - 1 && length(set.candidates) == length(candidates)) || continue
    local roots::Set{Int} = Set{Int}(root[s.antiderivative[c]] for c in set.candidates)
    (length(roots) == length(set.candidates) && all((c::Int) -> root[c] in roots, candidates)) && return a
  end
  return 0
end

"A block of the dummy derivatives' choice: its level, rows, candidates and the dummies chosen among them."
struct BlockTrace
  level::Int
  rows::Vector{Int}
  candidates::Vector{Int}
  dummies::Vector{Int}
end

"""
    dummyDerivatives(s, partition, differentiated, variables, functions; sets, trace) -> Set{Int}

The dummy derivatives (Mattsson-Söderlind): level by level from the highest, the differentiated
equations (in their highest form, then one differentiation less, while still differentiated)
and as candidates the highest derivatives they read (then the chosen ones one differentiation
less), a regular choice of as many candidates as equations per independent block
(`chooseDummies`; `start` takes the start values carried through the explicit relations where
a choice made that point). Throws NotHandled where a StateSelect.always variable would have to become
a dummy. With OMBACKEND_DYNAMIC_STATE_SETS, a variable without a StateSelect is ranked as
OpenModelica ranks it (`declaredClasses`), and a block whose choice depends on the state adds
its sets (`dynamicSets`) to `sets`, those of derivative levels linked (`linkSets`). `trace`
gets each block: its level (1 the highest derivatives), rows, candidates and dummies
(`explain`).
"""
function dummyDerivatives(s::Structure, partition::IR.Partition, differentiated::Dict{Int, Vector{IR.Equation}},
                          variables::IR.VariableSet, functions::Vector{IR.ModelicaFunction};
                          sets::Vector{DynamicSet} = DynamicSet[],
                          trace::Union{Nothing, Vector{BlockTrace}} = nothing,
                          start::Base.RefValue{Union{Nothing, StartValues}} =
                            Ref{Union{Nothing, StartValues}}(nothing))::Set{Int}
  local functionsByName = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions)
  local values = StartValues(variables, functions; equations = vcat(partition.equations, partition.initialEquations))
  local generic = Ref{Union{Nothing, StartValues}}(nothing)
  local dynamic = envSwitch("OMBACKEND_DYNAMIC_STATE_SETS")
  local natural = naturalDerivatives(s)
  local declared = declaredClasses(s, partition, variables, natural; dynamic)
  local aliasClass = aliasClasses(s, partition, variables, declared)
  local dummies = Set{Int}()
  local rows = Int[r for r in eachindex(s.rows) if s.differentiated[r] == 0 && s.origin[r] != 0]
  local candidates = unique(Int[v for r in rows for v in s.incidence[r] if isHighest(s, v) && s.antiderivative[v] != 0])
  local level = 0
  while !isempty(rows)
    level += 1
    #= a dummy derivative per row =#
    local chosenLevel::Vector{Int} = sizehint!(Int[], length(rows))
    for (blockRows, blockColumns) in components(rows, candidates, s.incidence)
      isempty(blockRows) && continue
      length(blockColumns) < length(blockRows) &&
        throw(NotHandled("dummy derivatives: $(length(blockRows)) differentiated equations and $(length(blockColumns)) derivatives in a block"))
      local classes = choiceClasses(s, blockColumns, aliasClass, declared, natural)
      local chosen = chooseDummies(s, blockRows, blockColumns, partition, differentiated, variables, functionsByName, values,
                                   classes, natural, generic, start)
      append!(chosenLevel, chosen)
      trace === nothing || push!(trace, BlockTrace(level, blockRows, blockColumns, chosen))
      dynamic && append!(sets, dynamicSets(s, level, blockRows, blockColumns, chosen, classes, partition, differentiated,
                                           functionsByName, values, natural, generic))
    end
    local forced = [s.variables[s.antiderivative[c]] for c in chosenLevel if dummyClass(s, declared, c) == IR.ALWAYS]
    isempty(forced) || throw(NotHandled("StateSelect.always: $(join(first(forced, 5), ", ")) cannot stay states"))
    union!(dummies, chosenLevel)
    rows = Int[s.origin[r] for r in rows if s.origin[s.origin[r]] != 0]
    candidates = unique(Int[s.antiderivative[c] for c in chosenLevel if s.antiderivative[s.antiderivative[c]] != 0])
  end
  if !isempty(sets)
    local linked = linkSets(s, sets, aliasRoots(s, partition))
    empty!(sets)
    append!(sets, linked)
  end
  return dummies
end

"""
    CarriedStarts(values, aliased)

The start values carried through the explicit relations for the continuous variables that declare no start
(`carriedStarts`; finite values other than 0), and those of them whose alias set (`aliasRoots`: `a = b`, `a = -b`)
holds a variable with a declared start: their value is that alias's start, which the model gives (a tool's alias
set has one start), where another's is an estimate.
"""
struct CarriedStarts
  values::Dict{Symbol, Float64}
  aliased::Set{Symbol}
end

CarriedStarts() = CarriedStarts(Dict{Symbol, Float64}(), Set{Symbol}())

"""
    carriedStarts(s, partition, differentiated, variables, functions, start) -> CarriedStarts

The start values carried through the explicit relations (`propagatedValues` without `generic`; `start` holds the
point where the choice of dummies made it) of the continuous variables that declare no start: an estimate of the
initial point where the model gives none, the guesses the commit writes (`applyCarried!`). MSL SpringDamperSystem:
the fixed start is on `body1.r_0`; its alias `frame_a.r_0`, whose elements a state set selects, and the damper's
state `s = length` declare none: from 0 the initial system's residuals are not finite, and `r_0[2]`, solved from the
distance, takes the other root.
"""
function carriedStarts(s::Structure, partition::IR.Partition, differentiated::Dict{Int, Vector{IR.Equation}},
                       variables::IR.VariableSet, functions::Vector{IR.ModelicaFunction},
                       start::Base.RefValue{Union{Nothing, StartValues}})::CarriedStarts
  local carried::CarriedStarts = CarriedStarts()
  local open::Vector{Symbol} = Symbol[name for name in s.variables if declaresNoStart(get(variables, name, nothing))]
  isempty(open) && return carried
  local root::Vector{Int} = aliasRoots(s, partition)
  local declared::Set{Int} =
    Set{Int}(root[v] for v in eachindex(s.variables) if declaresStart(get(variables, s.variables[v], nothing)))
  if start[] === nothing
    local values::StartValues =
      StartValues(variables, functions; equations = vcat(partition.equations, partition.initialEquations))
    local byName::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions)
    start[] = propagatedValues(s, partition, differentiated, byName, values, naturalDerivatives(s); generic = false)
  end
  local point::StartValues = something(start[])
  for name in open
    local value::Union{Nothing, Float64} = get(point.cache, name, nothing)
    (value === nothing || !isfinite(value)) && continue
    value == 0.0 || (carried.values[name] = value)
    root[s.index[name]] in declared && push!(carried.aliased, name)
  end
  return carried
end

"Whether `v` is a continuous Real variable with a start attribute."
declaresStart(::Nothing)::Bool = false
declaresStart(v::IR.Variable)::Bool =
  v.ty isa IR.T_REAL && v.kind isa Union{IR.STATE, IR.ALGEBRAIC} && v.attributes.start !== nothing

"Whether `v` is a continuous Real variable without a start attribute."
declaresNoStart(::Nothing)::Bool = false
declaresNoStart(v::IR.Variable)::Bool =
  v.ty isa IR.T_REAL && v.kind isa Union{IR.STATE, IR.ALGEBRAIC} && v.attributes.start === nothing

"""
    applyCarried!(variables, carried) -> Nothing

The carried start values (`carriedStarts`) written as the start (a guess, fixed is not set) of the variables that
declare none, after the commit set the kinds: of the states, and of the variables with an alias that declares one
(`aliased`: the model's start; a variable solved from others takes the root near it). Not of the others: a start
attribute reads as declared to what follows (the derivatives' solve tries pivots at the given starts,
`readsGivenStarts`), and an algebraic variable's estimate is not that. A state set's states take theirs from the
candidates' carried starts (`dynamicSetParts`, `familyParts`).
"""
function applyCarried!(variables::IR.VariableSet, carried::CarriedStarts)::Nothing
  for (name, value) in carried.values
    local v::Union{Nothing, IR.Variable} = get(variables, name, nothing)
    (v === nothing || v.attributes.start !== nothing) && continue
    (v.kind isa IR.STATE || name in carried.aliased) || continue
    v.attributes = withStart(v.attributes, IR.REAL(value))
  end
  return nothing
end

"`attributes` with the start `start`."
withStart(a::IR.VariableAttributes, start::IR.Expression)::IR.VariableAttributes =
  IR.VariableAttributes(start, a.fixed, a.nominal, a.min, a.max, a.unit, a.displayUnit, a.quantity, a.stateSelect)

"""
    naturalDerivatives(s) -> BitVector

The variables the model's own (undifferentiated) equations read: of a derivative, its variable a
natural state (a filter's output, a body's position).
"""
function naturalDerivatives(s::Structure)::BitVector
  local natural = falses(length(s.variables))
  for r in eachindex(s.rows)
    s.origin[r] == 0 || continue
    for v::Int in s.incidence[r]
      natural[v] = true
    end
  end
  return natural
end

"""
    selectedStates(s, dummies) -> Vector{Int}

The states the dummy derivatives leave: the variables whose derivative is in the system and not
a dummy derivative.
"""
selectedStates(s::Structure, dummies::Set{Int})::Vector{Int} =
  Int[v for v in eachindex(s.variables) if s.derivative[v] != 0 && !(s.derivative[v] in dummies)]
