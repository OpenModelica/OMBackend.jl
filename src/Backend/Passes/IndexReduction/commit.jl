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

#= The plan of index reduction, made without changing the model, and its commit. =#

"""
    Plan(structure, differentiated, dummies, sets, known, carried, constants)

What index reduction changes in a partition: the structure Pantelides' algorithm grew (its new
derivative variables), the differentiated equations (by the index of the equation they are
derivatives of), the dummy derivatives (the dynamic sets' candidates among them), and the dynamic
state sets; the simulation code's values it was made with (`KNOWN_VALUES`; empty for a plan as
written), which the derivatives' solve reads too (`solveDerivatives!`); the start values carried
through the explicit relations for the variables that declare none (`carriedStarts`), which the
commit writes as the guesses of the states among them, of those with an alias that declares one, and of the
sets' states; the variables the structure read as constants (`withKnownValuesAndConstants`: no derivative variable,
their derivatives zero where an equation that reads them is differentiated as written, `arraySeeds`).
"""
struct Plan
  structure::Structure
  differentiated::Dict{Int, Vector{IR.Equation}}
  dummies::Set{Int}
  sets::Vector{DynamicSet}
  known::Dict{Symbol, IR.Expression}
  carried::CarriedStarts
  constants::Set{Symbol}
end

"""
    KNOWN_VALUES

The values the simulation code's passes find for a model's variables (OMBackend sets it once the simulation code is
loaded: `functionOutputValues(model)`, of the model `simulationValues` makes of the equations with calls; a record
function's constant outputs among them: MSL Spice3's `capbx`, which takes a capacitance's der() out of the system).
`nothing` when not set.
"""
const KNOWN_VALUES = Ref{Union{Nothing, Function}}(nothing)

"Whether `x` is a call of a function that is no built-in."
isFunctionCall(@nospecialize(x::IR.Expression))::Bool = x isa IR.CALL && !x.attributes.builtin

"""
    simulationValues(model) -> Dict{Symbol, IR.Expression}

The simulation code's values of the model's variables (`KNOWN_VALUES`), for a plan. A plan reads them only for the
variables a call of a Modelica function defines (`functionDefinedValues`: `v = f(...)`), so there are none to get
where the continuous equations call no such function, nor will index reduction put one in. Whether a call's output
is constant follows from the call alone, its arguments literals or not (the simulation code's abstract interpretation
starts from an empty environment), so the simulation code is made of the equations that call a function and those
that set a variable to a literal only, as this pass folds them (`functionCallModel`: the parameters' values and the
constants carried through the equations), not of every scalar equation: MSL EngineV6, 709 MiB of the 1937 MiB of its
reduction for 11185 equations, and no constant function output among them. Against the full first passes, of 38 MSL
models 35 have the same values for the variables a function defines (all 12 Spice3 examples, whose MOSFET and diode
capacitances are what they are for); the others differ where the full passes read the whole system (a variable they
had eliminated as an alias, a value they inferred from another equation), with the same simulation results.
"""
function simulationValues(model::IR.Model; shapes::Union{Nothing, EquationShapes} = nothing)::Dict{Symbol, IR.Expression}
  KNOWN_VALUES[] === nothing && return Dict{Symbol, IR.Expression}()
  #= an equation not written (`RowSource`) calls a function where its shape's first equation does =#
  local byClass::IdDict{ShapeClass, Bool} = IdDict{ShapeClass, Bool}()
  local called::Bool = false
  for p::IR.Partition in model.continuous, i::Int in eachindex(p.equations)
    if isassigned(p.equations, i)
      called = IR.anyExp(isFunctionCall, p.equations[i])
    else
      local class::ShapeClass = (shapeAt!(shapes::EquationShapes, p.equations, i)::EquationShape).class
      called = get!(() -> IR.anyExp(isFunctionCall, class.lhs) || IR.anyExp(isFunctionCall, class.rhs), byClass, class)
    end
    called && break
  end
  called || return Dict{Symbol, IR.Expression}()
  local (callModel::IR.Model, alike::Vector{Pair{Symbol, Vector{Symbol}}}) = functionCallModel(model, shapes)
  #= with the variables its equations read only; with all of them where the simulation code does not take that =#
  local values::Union{Nothing, Dict{Symbol, IR.Expression}} = KNOWN_VALUES[](callModel)
  values === nothing && (values = KNOWN_VALUES[](withVariables(callModel, model.variables)))
  local known::Dict{Symbol, IR.Expression} = values === nothing ? Dict{Symbol, IR.Expression}() : values
  #= the variables defined as the one whose equation went to the simulation code: its value =#
  for (first::Symbol, others::Vector{Symbol}) in alike
    local value::Union{Nothing, IR.Expression} = get(known, first, nothing)
    value === nothing && continue
    foreach((n::Symbol) -> (known[n] = value), others)
  end
  return known
end

"What a reference of a call's equation is to the simulation code's constant outputs (`callKey`): a code, a value, a name."
const CallKeyEntry = Tuple{UInt8, Float64, Symbol}

"""
    functionCallModel(model, shapes; representatives = true) -> Tuple{IR.Model, Vector{Pair{Symbol, Vector{Symbol}}}}

`model` with, of each continuous partition, only the scalar equations that define a variable by a call of a Modelica
function (`v = f(...)`, `(c, v) = f(...)`: what `functionDefinedValues` reads the values of) and the equations that
set a variable under a record or array such a call is passed to a literal, as the fold of this pass leaves them
(`withKnownValuesAndConstants`: a parameter by its known value, a variable an equation sets to a literal by that
literal); no initial equations. What the simulation code tells the constant function outputs from
(`simulationValues`). Whether an output is constant follows from the call's form and from which of its arguments,
and of the fields of a record passed whole, are literals: the equations of one shape whose references are alike to
that (`callKey`) have the same constant outputs, so one of them goes into the model (`representatives`) and the
others' variables are given with it: the variable it defines and those the others define (MSL EngineV6: 456 such
equations of 36 shapes, among 11185). An equation not written (`shapes`) is written only where it goes in. The model has the variables these equations read
only (`readVariables`); without `representatives`, every such equation and every variable.
"""
function functionCallModel(model::IR.Model, shapes::Union{Nothing, EquationShapes};
                           representatives::Bool = true)::Tuple{IR.Model, Vector{Pair{Symbol, Vector{Symbol}}}}
  local table::EquationShapes = shapes === nothing ? EquationShapes() : shapes
  local partitions::Vector{IR.Partition} = IR.Partition[]
  local alike::Vector{Pair{Symbol, Vector{Symbol}}} = Pair{Symbol, Vector{Symbol}}[]
  local resolve::Resolver = Resolver(Symbol[v.name for v in model.variables])
  local values::StartValues = StartValues(model.variables, model.functions; parametersOnly = true)
  for p::IR.Partition in model.continuous
    local folded::IR.Partition = first(withKnownValuesAndConstants(model, p; shapes = table, keep = shapes !== nothing))
    #= the variables the equations set to a literal, each with its equation =#
    local literals::Dict{Symbol, Tuple{Float64, Int}} = Dict{Symbol, Tuple{Float64, Int}}()
    local forms::IdDict{ShapeClass, Union{Nothing, Tuple{Int, IR.Expression}}} =
      IdDict{ShapeClass, Union{Nothing, Tuple{Int, IR.Expression}}}()
    local defining::Vector{Int} = Int[]
    local wanted::IdDict{ShapeClass, Bool} = IdDict{ShapeClass, Bool}()
    for i::Int in eachindex(folded.equations)
      local set::Union{Nothing, Tuple{Symbol, IR.Expression}} = nothing
      if !isassigned(folded.equations, i)
        local row::EquationShape = shapeAt!(table, folded.equations, i)::EquationShape
        local class::ShapeClass = row.class
        get!(() -> class.lhs isa IR.CREF && IR.anyExp(isFunctionCall, class.rhs), wanted, class) && push!(defining, i)
        set = setsConstant(row, model.variables, forms)
      else
        local eq::IR.Equation = folded.equations[i]
        eq isa IR.SCALAR_EQUATION || continue
        (eq.lhs isa Union{IR.CREF, IR.TUPLE} && IR.anyExp(isFunctionCall, eq.rhs)) && push!(defining, i)
        set = setsConstant(eq, model.variables)
      end
      set === nothing || (literals[set[1]] = (something(literalValue(set[2]), NaN), i))
    end
    #= one equation of each shape and key; the literal-setting equations of the variables under its references =#
    local rows::Vector{IR.Equation} = IR.Equation[]
    local chosen::IdDict{ShapeClass, Dict{Vector{CallKeyEntry}, Int}} = IdDict{ShapeClass, Dict{Vector{CallKeyEntry}, Int}}()
    local setters::Set{Int} = Set{Int}()
    for i::Int in defining
      local shape::Union{Nothing, EquationShape} = shapeAt!(table, folded.equations, i)
      if representatives && shape !== nothing && shape.class.lhs isa IR.CREF
        local defined::Symbol = shape.names[IR.shapePosition(shape.class.names, (shape.class.lhs::IR.CREF).cref.name)]
        local byKey::Dict{Vector{CallKeyEntry}, Int} = get!(() -> Dict{Vector{CallKeyEntry}, Int}(), chosen, shape.class)
        local key::Vector{CallKeyEntry} = callKey(shape.names, model.variables, resolve, values, literals)
        local at::Int = get(byKey, key, 0)
        if at != 0
          push!(alike[at].second, defined)
          continue
        end
        push!(alike, defined => Symbol[])
        byKey[key] = length(alike)
      end
      local written::IR.Equation = equationAt!(table, folded.equations, i)
      push!(rows, written)
      IR.foreachExp(written) do x
        x isa IR.CREF || return nothing
        for n::Symbol in resolve(x.cref.name)
          haskey(literals, n) && push!(setters, literals[n][2])
        end
        nothing
      end
    end
    for i::Int in sort!(collect(setters))
      push!(rows, equationAt!(table, folded.equations, i))
    end
    push!(partitions, IR.Partition(p.index, p.association, p.unknowns, rows, IR.Equation[]))
  end
  local all::IR.Model = IR.Model(model.name, model.variables, partitions, model.clocked, model.baseClocks, model.functions,
                                 model.initialMode, model.modes, model.transitions, model.frontendModel)
  return (representatives ? withVariables(all, readVariables(all, resolve)) : all, alike)
end

"`model` with the variables `variables`."
withVariables(model::IR.Model, variables::IR.VariableSet)::IR.Model =
  IR.Model(model.name, variables, model.continuous, model.clocked, model.baseClocks, model.functions, model.initialMode,
           model.modes, model.transitions, model.frontendModel)

"""
    readVariables(model, resolve) -> IR.VariableSet

The variables of `model` its continuous equations read (a record or array passed whole: those under it, `resolve`),
and those their bindings, attributes and kinds read in turn, in the model's order: what the simulation code of
`functionCallModel` needs (MSL EngineV6: 796 of 18986, 139 -> 53 MiB for its passes).
"""
function readVariables(model::IR.Model, resolve::Resolver)::IR.VariableSet
  local variables::IR.VariableSet = model.variables
  local read::Set{Symbol} = Set{Symbol}()
  local queue::Vector{Symbol} = Symbol[]
  local visit::Function = (@nospecialize(x::IR.Expression)) ->
    (x isa IR.CREF && queueRead!(queue, read, resolve, x.cref.name); nothing)
  for p::IR.Partition in model.continuous, eq::IR.Equation in p.equations
    IR.foreachExp(visit, eq)
  end
  while !isempty(queue)
    local v::IR.Variable = variables[pop!(queue)]
    local a::IR.VariableAttributes = v.attributes
    for e::Union{Nothing, IR.Expression} in (v.binding, a.start, a.fixed, a.nominal, a.min, a.max)
      e === nothing || IR.foreachExp(visit, e)
    end
    IR.mapKindNames((x::Symbol) -> (queueRead!(queue, read, resolve, x); x), v.kind)
  end
  #= `read` has names of the model's variables only (the resolver is of them) =#
  local out::IR.VariableSet = sizehint!(IR.VariableSet(), length(read))
  for v::IR.Variable in variables
    v.name in read && push!(out, v)
  end
  return out
end

"The variables under the name `n` (`resolve`) that are not in `read` yet, into it and onto `queue` (`readVariables`)."
function queueRead!(queue::Vector{Symbol}, read::Set{Symbol}, resolve::Resolver, n::Symbol)::Nothing
  for x::Symbol in resolve(n)
    x in read && continue
    push!(read, x)
    push!(queue, x)
  end
  return nothing
end

"""
    callKey(names, variables, resolve, values, literals) -> Vector{CallKeyEntry}

What the references `names` of an equation that defines a variable by a call are to the simulation code's constant
outputs, in order: a variable by its kind (a parameter or constant by its name: its value is the simulation
code's to tell); a reference over variables (a record or array passed whole) by each of them, the text after the
reference's and, of a parameter its known value (else its name), of a variable an equation sets to a literal that
literal, of another its kind; any other name by itself.
"""
function callKey(names::Vector{Symbol}, variables::IR.VariableSet, resolve::Resolver, values::StartValues,
                 literals::Dict{Symbol, Tuple{Float64, Int}})::Vector{CallKeyEntry}
  local key::Vector{CallKeyEntry} = CallKeyEntry[]
  sizehint!(key, length(names))
  for n::Symbol in names
    local v::Union{Nothing, IR.Variable} = get(variables, n, nothing)
    if v !== nothing
      push!(key, v.kind isa Union{IR.PARAMETER, IR.CONSTANT} ? (0x09, 0.0, n) : (kindCode(v.kind), 0.0, :_))
      continue
    end
    local under = resolve(n)
    if isempty(under)
      push!(key, (0x09, 0.0, n))
      continue
    end
    push!(key, (0x08, Float64(length(under)), :_))
    local prefix::Int = sizeof(n)
    for f::Symbol in under
      local field::IR.Variable = variables[f]
      local after::Symbol = Symbol(SubString(String(f), prefix + 1))
      if field.kind isa Union{IR.PARAMETER, IR.CONSTANT}
        local (kind::UInt8, x::Float64) = knownParameter(f, variables, values)
        push!(key, kind == 0x00 ? (0x09, 0.0, f) : (kind, x, after))
      elseif haskey(literals, f)
        push!(key, (0x04, literals[f][1], after))
      else
        push!(key, (kindCode(field.kind), 0.0, after))
      end
    end
  end
  return key
end

"A code of a variable's kind, by its type (`callKey`): 16 and up."
kindCode(kind::IR.VariableKind)::UInt8 = UInt8(16 + (hash(nameof(typeof(kind))) % 200))

"""
    plan(model, partition; indexOne = false, initialDerivatives = false) -> Union{Nothing, Plan}

The index reduction of `partition`, without changing the model; `nothing` where the partition
is of index 1 (nothing to differentiate), unless `indexOne`: then the plan that differentiates
nothing, which commits the states (the arrays-kept route's, `reduceIndexArrays!`). With `initialDerivatives` (the
arrays-kept route's) the equations of the variables the initial equations read der() of without a derivative
differentiated too (`initialDerivatives!`). Throws
NotHandled where a step does not handle it.
Made on the partition with the values known before the simulation as literals
(`withKnownValues`), the structure the code generators see, der() of an expression expanded
(`expandDerivatives!`).
"""
function plan(model::IR.Model, partition::IR.Partition;
              known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
              trace::Union{Nothing, Vector{BlockTrace}} = nothing, indexOne::Bool = false,
              initialDerivatives::Bool = false, shapes::EquationShapes = EquationShapes())::Union{Nothing, Plan}
  any(v -> v.ty isa IR.T_ARRAY && !(v.kind isa Union{IR.PARAMETER, IR.CONSTANT}), model.variables) &&
    throw(NotHandled("array variables (the arrays-kept path; scalarized models only)"))
  #= the structure the code generators see: the known values substituted =#
  #= `shapes`: the equations' shapes, kept by the caller across its plans of one model (the fold, the der()s and
     the structure once per shape) =#
  local (folded::IR.Partition, constants::Set{Symbol}) = withKnownValuesAndConstants(model, partition; known, shapes)
  local functions = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  local derived::Vector{Symbol} = expandDerivatives!(folded.equations, continuousNames(model.variables, folded), model.variables, functions; shapes)
  local s = Structure(model.variables, folded, model.functions; derived, shapes)
  local nRows = length(s.rows)
  nRows == unknownCount(s) ||
    throw(NotHandled("a continuous system of $(nRows) rows over $(unknownCount(s)) unknowns (not square as the structure reads it)"))
  local preferred = artificialStates!(s, folded, model.variables; prefer = envSwitch("OMBACKEND_PREFER_STATES"), shapes)
  preferred == 0 && return planStructure(s, nRows, folded, model; trace, known, indexOne, constants, initialDerivatives, shapes)
  try
    return planStructure(s, nRows, folded, model; trace, known, indexOne, constants, initialDerivatives, shapes)
  catch e
    e isa NotHandled || rethrow()
    #= the artificial states of StateSelect.prefer given up where their equations do not differentiate, as
       OpenModelica's sanityCheckArtificialStates (all of them here) =#
    local t = Structure(model.variables, folded, model.functions; derived, shapes)
    artificialStates!(t, folded, model.variables; prefer = false, shapes)
    return planStructure(t, nRows, folded, model; trace, known, indexOne, constants, initialDerivatives, shapes)
  end
end

"""
    undifferentiatedPlan(model, partition; initialDerivatives = false) -> Union{Nothing, Plan}

The plan `plan(model, partition; indexOne = true, initialDerivatives)` makes without known values where it
differentiates nothing (index 1, no artificial states, no derivatives the initial equations read): its structure
through Pantelides' algorithm and the initial equations' derivatives. `nothing` where the plan differentiates
equations, or where these throw NotHandled (the plan decides then). The test of `differentiates`, with what it built:
the caller that plans the same partition without known values next takes this plan (`knownPlan`), where the fold,
the structure and the matching were made a second time (a heated rod: 33 of 222 MiB of its reduction). NotHandled as
`plan` for a system that is not square or has arrays.
"""
function undifferentiatedPlan(model::IR.Model, partition::IR.Partition; initialDerivatives::Bool = false,
                              shapes::EquationShapes = EquationShapes())::Union{Nothing, Plan}
  any(v -> v.ty isa IR.T_ARRAY && !(v.kind isa Union{IR.PARAMETER, IR.CONSTANT}), model.variables) &&
    throw(NotHandled("array variables (the arrays-kept path; scalarized models only)"))
  local (folded::IR.Partition, constants::Set{Symbol}) = withKnownValuesAndConstants(model, partition; shapes)
  local functions::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  local derived::Vector{Symbol} = expandDerivatives!(folded.equations, continuousNames(model.variables, folded), model.variables, functions; shapes)
  local s::Structure = Structure(model.variables, folded, model.functions; derived, shapes)
  local nRows::Int = length(s.rows)
  nRows == unknownCount(s) ||
    throw(NotHandled("a continuous system of $(nRows) rows over $(unknownCount(s)) unknowns (not square as the structure reads it)"))
  try
    artificialStates!(s, folded, model.variables; prefer = envSwitch("OMBACKEND_PREFER_STATES"), shapes)
    local m::PantelidesMatching = pantelides!(s)
    length(s.rows) > nRows && return nothing
    initialDerivatives && initialDerivatives!(s, m, initialDerivativeReads(folded.initialEquations))
    length(s.rows) > nRows && return nothing
  catch err
    err isa NotHandled || rethrow()
    return nothing
  end
  return Plan(s, Dict{Int, Vector{IR.Equation}}(), Set{Int}(), DynamicSet[], Dict{Symbol, IR.Expression}(), CarriedStarts(), constants)
end

"""
    differentiates(model, partition; initialDerivatives = false) -> Bool

Whether `plan(model, partition; initialDerivatives)` differentiates equations (index above 1, artificial states, or
derivatives the initial equations read; `undifferentiatedPlan` makes none), without the choice of dummy derivatives;
true where its structure or Pantelides' algorithm throw NotHandled (the plan decides then). What `reduceIndex!`
decides by before it plans with the aliases substituted, which replaces the plan as written where it applies (MSL
EngineV6: 0.2 s instead of a plan's 0.6 s). NotHandled as `plan` for a system that is not square or has arrays.
"""
differentiates(model::IR.Model, partition::IR.Partition; initialDerivatives::Bool = false,
               shapes::EquationShapes = EquationShapes())::Bool =
  undifferentiatedPlan(model, partition; initialDerivatives, shapes) === nothing

"""
    planStructure(s, nRows, partition, model; trace, known, indexOne) -> Union{Nothing, Plan}

The plan of `plan` from the structure `s` of `partition` (its first `nRows` rows the partition's, its artificial
states' derivatives added): Pantelides' algorithm, the differentiated equations, the dummy derivatives; where nothing
is differentiated `nothing`, or with `indexOne` the plan of no differentiation. `known`: the simulation code's values
the plan is made with; `constants`: the variables `partition` was folded with as constants; `initialDerivatives`: as
`plan`'s.
"""
function planStructure(s::Structure, nRows::Int, partition::IR.Partition, model::IR.Model;
                       trace::Union{Nothing, Vector{BlockTrace}} = nothing,
                       known::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}(),
                       indexOne::Bool = false, constants::Set{Symbol} = Set{Symbol}(),
                       initialDerivatives::Bool = false,
                       shapes::Union{Nothing, EquationShapes} = nothing)::Union{Nothing, Plan}
  local m::PantelidesMatching = pantelides!(s)
  #= the steps below read every equation: those not written by then are (`writeRows!`; an index above 1) =#
  length(s.rows) > nRows && writeRows!(shapes, partition.equations)
  local sets = DynamicSet[]
  local start = Ref{Union{Nothing, StartValues}}(nothing)
  local dummies = Set{Int}()
  local differentiated::Dict{Int, Vector{IR.Equation}} = Dict{Int, Vector{IR.Equation}}()
  if length(s.rows) > nRows
    differentiated = differentiatedEquations(s, partition, model.functions)
    trace === nothing || empty!(trace)
    dummies = dummyDerivatives(s, partition, differentiated, model.variables, model.functions; sets, trace, start)
    for set in sets
      union!(dummies, set.candidates, set.linked...)
    end
  end
  #= the derivatives the initial equations read of variables that are no states, after the choice of states (which
     they do not change): their equations differentiated, the derivatives dummies =#
  if initialDerivatives
    local rows::Int = length(s.rows)
    union!(dummies, initialDerivatives!(s, m, initialDerivativeReads(partition.initialEquations)))
    if length(s.rows) > rows
      writeRows!(shapes, partition.equations)
      differentiated = differentiatedEquations(s, partition, model.functions)
    end
  end
  if length(s.rows) == nRows
    indexOne || return nothing
    return Plan(s, Dict{Int, Vector{IR.Equation}}(), Set{Int}(), DynamicSet[], known, CarriedStarts(), constants)
  end
  local carried::CarriedStarts =
    carriedStarts(s, partition, differentiated, model.variables, model.functions, start)
  return Plan(s, differentiated, dummies, sets, known, carried, constants)
end

"The names of the continuous variables of `partition` (`isContinuousVariable`)."
function continuousNames(variables::IR.VariableSet, partition::IR.Partition)::Set{Symbol}
  local discretes = discreteTargets(partition)
  return Set{Symbol}(v.name for v in variables if isContinuousVariable(v, discretes))
end

"""
    markFoldedParameters!(variables, plan, sourceOf, rowOf, arrayOf, written, functions) -> Nothing

The parameters whose translated values the plan's differentiated equations hold as literals (`plan` works on the
partition with the known values in place, `withKnownValues`) as structural (`IR.PARAMETER`): an override of one is
refused, as of any parameter the code holds the value of. It reached the equation as written and not its derivative:
`y = w * x; z = der(y)` with w overridden kept the translated w in z. `sourceOf(r)`: the equation as written that the
plan's row r is. One a derivative does not read (`y = x + p`) stays.

So too the parameters behind a variable that was read as a constant (`Plan.constants`: `a = 2 * w; y = a * x`), by its equations
among those as `written` (`parametersBehind!`). With arrays kept the constants are elements: `rowOf(r)`, the element equation of the
row r, reads them, and `arrayOf(name)` is the variable of `written` an element belongs to.
"""
function markFoldedParameters!(variables::IR.VariableSet, plan::Plan, sourceOf::Function, rowOf::Function, arrayOf::Function,
                               written::Vector{IR.Equation}, functions::Vector{IR.ModelicaFunction})::Nothing
  local byName::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in functions)
  local seeds::Seeds = derivativeSeeds(plan.structure, functions; constants = plan.constants)
  local values::StartValues = StartValues(variables, functions; parametersOnly = true)
  local behind::Set{Symbol} = Set{Symbol}()
  for (r::Int, chain::Vector{IR.Equation}) in plan.differentiated
    local source::IR.Equation = sourceOf(r)
    if !isempty(plan.constants) && !(source isa IR.FOR_EQUATION)
      local row::IR.Equation = rowOf(r)
      local constantsRead = eq::IR.Equation -> namesReadOf(eq, plan.constants)
      local lost::Set{Symbol} = constantsRead(row)
      for d::IR.Equation in chain
        isempty(lost) && break
        setdiff!(lost, constantsRead(d))
      end
      isempty(lost) || union!(behind, intersect!(lost, derivativeNames(row, length(chain), seeds, byName, constantsRead)))
    end
    local folded::Set{Symbol} = parametersRead(variables, source)
    for d::IR.Equation in chain
      isempty(folded) && break
      setdiff!(folded, parametersRead(variables, d))
    end
    isempty(folded) && continue
    if source isa IR.FOR_EQUATION
      #= differentiated as written (`forDerivatives`), but for the zeros =#
      filter!(n::Symbol -> values(n) === 0.0, folded)
    else
      intersect!(folded, derivativeNames(source, length(chain), seeds, byName, eq::IR.Equation -> parametersRead(variables, eq)))
    end
    for n::Symbol in folded
      variables[n].kind = IR.PARAMETER(true)
    end
  end
  isempty(behind) && return nothing
  local out::Set{Symbol} = Set{Symbol}()
  parametersBehind!(out, Set{Symbol}(arrayOf(n) for n in behind), written, Set{Symbol}(arrayOf(n) for n in plan.constants), variables)
  foreach(n::Symbol -> (variables[n].kind = IR.PARAMETER(true)), out)
  return nothing
end

"The names among `names` that `eq` reads, an array's for a read of an element of it."
function namesReadOf(eq::IR.Equation, names::Set{Symbol})::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  IR.foreachExp(eq) do e
    e isa IR.CREF || return nothing
    if e.cref.name in names
      push!(out, e.cref.name)
    elseif IR.hasSubscripts(e.cref)
      local base::Symbol = unsubscriptedName(e.cref)
      base in names && push!(out, base)
    end
    return nothing
  end
  return out
end

"""
    parametersBehind!(out, start, written, constants, variables)

The parameters that give the variables `start`, all of them `constants`, into `out`: those read by the equations that have one of them
on a side (or among a tuple's targets; in a loop or a branch too), and by the equations of the other constants these read. Where no
equation has it so, by all that read it.
"""
function parametersBehind!(out::Set{Symbol}, start::Set{Symbol}, written::Vector{IR.Equation}, constants::Set{Symbol},
                           variables::IR.VariableSet)::Nothing
  local definitions::Dict{Symbol, Vector{IR.Equation}} = Dict{Symbol, Vector{IR.Equation}}()
  local given = (name::Symbol, whole::IR.Equation) -> begin
    (name in constants) && push!(get!(Vector{IR.Equation}, definitions, name), whole)
    return nothing
  end
  foreach(eq::IR.Equation -> eachGiven(given, eq, eq), written)
  local seen::Set{Symbol} = copy(start)
  local left::Vector{Symbol} = collect(start)
  while !isempty(left)
    local name::Symbol = pop!(left)
    local by::Vector{IR.Equation} = get(definitions, name, IR.Equation[])
    isempty(by) && (by = IR.Equation[eq for eq in written if !isempty(namesReadOf(eq, Set{Symbol}((name,))))])
    for eq::IR.Equation in by
      union!(out, parametersRead(variables, eq))
      for n::Symbol in namesReadOf(eq, constants)
        n in seen || (push!(seen, n); push!(left, n))
      end
    end
  end
  return nothing
end

"`given(name, whole)` for each variable that is a side of `eq`, or an element of one or of a tuple there, in the equation `whole`."
function eachGiven(given::Function, eq::Union{IR.SCALAR_EQUATION, IR.ARRAY_EQUATION}, @nospecialize(whole::IR.Equation))::Nothing
  for side::IR.Expression in (eq.lhs, eq.rhs), e::IR.Expression in (side isa IR.TUPLE ? side.elements : (side,))
    local of::IR.Expression = e isa IR.SUBSCRIPTED ? e.exp : e
    of isa IR.CREF || continue
    given(of.cref.name, whole)
    IR.hasSubscripts(of.cref) && given(unsubscriptedName(of.cref), whole)
  end
  return nothing
end
eachGiven(given::Function, eq::IR.FOR_EQUATION, @nospecialize(whole::IR.Equation))::Nothing =
  foreach(e::IR.Equation -> eachGiven(given, e, whole), eq.body)
function eachGiven(given::Function, eq::IR.IF_EQUATION, @nospecialize(whole::IR.Equation))::Nothing
  foreach(b::IR.EquationBranch -> foreach(e::IR.Equation -> eachGiven(given, e, whole), b.equations), eq.branches)
  return foreach(e::IR.Equation -> eachGiven(given, e, whole), eq.elseEquations)
end
eachGiven(::Function, @nospecialize(eq::IR.Equation), @nospecialize(whole::IR.Equation))::Nothing = nothing

"The names `namesOf` gives of the first `order` derivatives of `eq` as written; of `eq` itself where it does not differentiate as written."
function derivativeNames(eq::IR.Equation, order::Int, seeds::Seeds, functions::Dict{Symbol, IR.ModelicaFunction},
                         @nospecialize(namesOf::Function))::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  try
    local current::IR.Equation = inlineEquation(eq, functions)
    for _ in 1:order
      current = differentiateEquation(current, seeds)
      union!(out, namesOf(current)::Set{Symbol})
    end
  catch err
    err isa NotHandled || rethrow()
    return namesOf(eq)::Set{Symbol}
  end
  return out
end

"The parameters (not structural ones) the equation reads, an array's elements as the array."
function parametersRead(variables::IR.VariableSet, eq::IR.Equation)::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  IR.foreachExp(eq) do e
    e isa IR.CREF || return
    local v::Union{Nothing, IR.Variable} = get(variables, e.cref.name, nothing)
    v === nothing && (v = get(variables, unsubscriptedName(e.cref), nothing))
    (v !== nothing && v.kind isa IR.PARAMETER && !v.kind.structural) && push!(out, v.name)
  end
  return out
end

"""
    commit!(model, partition, plan)

The plan applied: der() of an expression expanded in the partition's equations as the plan read
them (`expandDerivatives!`); the new derivative variables added to the model (kind by their role); each
continuous variable's kind by its derivative chain: a state where its derivative is not a dummy
(STATE, its derivative STATE_DER, a state too where its own derivative is no dummy: `der(x)` a
state of a second-order chain), else algebraic (DUMMY_STATE, its derivative DUMMY_DER); the
differentiated equations appended to the partition, each equation linked to its derivative
(`attributes.derivative`).
"""
function commit!(model::IR.Model, partition::IR.Partition, plan::Plan)::Nothing
  local s = plan.structure
  local D = plan.dummies
  #= der() of an expression by the chain rule, as the plan read it: a variable whose derivative the plan's folded
     equations do not read (no derivative variable in the structure: MSL Fourbar_analytic's rod1.v_CM_0, known 0) has
     the derivative 0 =#
  expandDerivatives!(partition.equations,
                     Set{Symbol}(n for n in continuousNames(model.variables, partition) if hasDerivativeVariable(s, n)),
                     model.variables, Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions))
  for (name, cref) in zip(s.variables, s.crefs)
    haskey(model.variables, name) && continue
    push!(model.variables, IR.Variable(cref, IR.T_REAL(), IR.ALGEBRAIC(), nothing, IR.NO_ATTRIBUTES, IR.NO_DIRECTION,
                                       false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :indexReduction))
  end
  for v in eachindex(s.variables)
    local kind = plannedKind(s, D, v)
    kind === nothing || (model.variables[s.variables[v]].kind = kind)
  end
  applyCarried!(model.variables, plan.carried)
  local asWritten = r::Int -> partition.equations[r]
  markFoldedParameters!(model.variables, plan, asWritten, asWritten, identity, partition.equations, model.functions)
  for (eq, chain) in sort!(collect(plan.differentiated); by = first)
    local previous = partition.equations[eq]
    for derivative in chain
      setDerivative!(previous, derivative)
      push!(partition.equations, derivative)
      previous = derivative
    end
  end
  for v in selectedStates(s, D)
    linkStateDerivative!(model, partition, s.variables[v], s.variables[s.derivative[v]])
  end
  for (k::Int, set::DynamicSet) in enumerate(plan.sets)
    dynamicSet!(model, partition, s, set, k, plan.carried.values)
  end
  return nothing
end

"Whether the variable `n` is one of the structure's with a derivative variable."
function hasDerivativeVariable(s::Structure, n::Symbol)::Bool
  local v::Int = get(s.index, n, 0)
  return v != 0 && s.derivative[v] != 0
end

"""
    plannedKind(s, dummies, v) -> Union{Nothing, VariableKind}

The kind the plan gives the structure variable `v`: a derivative is a dummy (DUMMY_DER) where it is one, else a
state derivative where it is the highest or its own derivative is a dummy; a variable with a derivative a dummy
state (DUMMY_STATE) where that derivative is a dummy, else a state; `nothing` for a variable without derivative
links (its kind unchanged).
"""
function plannedKind(s::Structure, dummies::Set{Int}, v::Int)::Union{Nothing, IR.VariableKind}
  local a = s.antiderivative[v]
  local d = s.derivative[v]
  if a != 0 && (v in dummies || d == 0 || d in dummies)
    return v in dummies ? IR.DUMMY_DER(s.variables[a]) : IR.STATE_DER(s.variables[a])
  elseif d != 0
    return d in dummies ? IR.DUMMY_STATE(s.variables[d]) : IR.STATE(1, s.variables[d], true)
  end
  return nothing
end

"""
    dynamicSet!(model, partition, s, set, k, carried)

The dynamic state set `set` as the `k`-th state set of the model (`\$STATESETk`, OpenModelica's
form): its candidates are dummy derivatives (commit!), their variables `V` dummy states; the
set's states `\$STATESETk.x[j]` (`setStateCref`), one less than the candidates, select from them by the discrete
matrix `\$STATESETk.A[j,i]` (0 or 1, the start values' choice first): `x[j] = sum(A[j,i] * V[i])`,
`der(x[j]) = sum(A[j,i] * der(V[i]))`, linear in `V` whatever the selection. Each linked level
(`set.linked`, the velocities of a pendulum's positions) selects by the same matrix, its states
`\$STATESETk.dx[j]` (`ddx` the next). The dummy is the candidate no state selects; a
when-equation makes candidate `d` the dummy where its pivot (`jacobian`, one row) grows past
twice the dummy's: `A` set to the selection of the others, the states of every level
reinitialized to it.
"""
function dynamicSet!(model::IR.Model, partition::IR.Partition, s::Structure, set::DynamicSet, k::Int,
                     carried::Dict{Symbol, Float64})::Nothing
  local (variables, equations) = dynamicSetParts(model.variables, s, set, k, carried)
  foreach(v -> push!(model.variables, v), variables)
  append!(partition.equations, equations)
  return nothing
end

"""
    dynamicSetParts(modelVariables, s, set, k, carried) -> Tuple{Vector{IR.Variable}, Vector{IR.Equation}}

The variables and equations of the dynamic state set `set` as the `k`-th state set of the model (`dynamicSet!`),
the model not changed. `modelVariables`: the variables the set's candidates are looked up in (their references, the
start values that guess the states).
"""
function dynamicSetParts(modelVariables::IR.VariableSet, s::Structure, set::DynamicSet, k::Int,
                         carried::Dict{Symbol, Float64})::Tuple{Vector{IR.Variable}, Vector{IR.Equation}}
  size(set.jacobian, 1) == 1 || throw(NotHandled("a dynamic state set of $(size(set.jacobian, 1)) rows"))
  local variables = IR.Variable[]
  local equations = IR.Equation[]
  local n = length(set.candidates)
  #= a variable of the model or the structure by its own reference (a matrix element as SimCode names it, a derivative
     `IR.derivativeCref`); NotHandled for another name =#
  local realRef::Function = (name::Symbol) -> IR.CREF(haskey(modelVariables, name) ? modelVariables[name].cref :
                                          haskey(s.index, name) ? s.crefs[s.index[name]] :
                                          throw(NotHandled("the state set's variable $(name), of neither the model nor the structure")), IR.T_REAL())
  local integerRef::Function = (cref::IR.ComponentRef) -> IR.CREF(cref, IR.T_INTEGER())
  local A::Matrix{IR.ComponentRef} = IR.ComponentRef[stateSetCref(k, :A, IR.Subscript[IR.INDEX(IR.INTEGER(j)), IR.INDEX(IR.INTEGER(i))], IR.T_INTEGER())
                            for j in 1:n-1, i in 1:n]
  #= the candidate the j-th state selects where candidate d is the dummy =#
  local index = (d::Int, j::Int) -> j < d ? j : j + 1
  local start = findfirst(==(only(set.chosen)), set.candidates)
  for j in 1:n-1, i in 1:n
    push!(variables, IR.Variable(A[j, i], IR.T_INTEGER(), IR.DISCRETE(), nothing,
                                 IR.VariableAttributes(IR.INTEGER(i == index(start, j) ? 1 : 0), IR.BOOLEAN(true), nothing,
                                                       nothing, nothing, nothing, nothing, nothing, nothing),
                                 IR.NO_DIRECTION, true, IR.NOT_CONNECTOR, IR.NO_SOURCE, :indexReduction))
  end
  local selection = (j::Int, names::Vector{Symbol}) -> foldl(plus, IR.Expression[times(integerRef(A[j, i]), realRef(names[i])) for i in 1:n])
  #= each level: its variables V and their states x =#
  local levels::Vector{Tuple{Vector{Symbol}, Vector{IR.ComponentRef}}} = Tuple{Vector{Symbol}, Vector{IR.ComponentRef}}[]
  for (l, candidates) in enumerate(vcat([set.candidates], set.linked))
    local V = Symbol[s.variables[s.antiderivative[c]] for c in candidates]
    local D = Symbol[s.variables[c] for c in candidates]
    local x::Vector{IR.ComponentRef} = IR.ComponentRef[setStateCref(k, l, j) for j in 1:n-1]
    push!(levels, (V, x))
    for j in 1:n-1
      local derivative::IR.ComponentRef = IR.derivativeCref(x[j])
      #= its guess: the start of the candidate it selects, where that declares none the start carried to it =#
      local var = get(modelVariables, V[index(start, j)], nothing)
      local guess::Union{Nothing, IR.Expression} = var === nothing ? nothing : var.attributes.start
      (guess === nothing && haskey(carried, V[index(start, j)])) && (guess = IR.REAL(carried[V[index(start, j)]]))
      local state::IR.Variable = IR.Variable(x[j], IR.T_REAL(), IR.STATE(1, derivative.name, true), nothing,
                                             IR.VariableAttributes(guess, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing),
                                             IR.NO_DIRECTION, true, IR.NOT_CONNECTOR, IR.NO_SOURCE, :indexReduction)
      local stateDerivative::IR.Variable = IR.Variable(derivative, IR.T_REAL(), IR.STATE_DER(x[j].name), nothing,
                                                       IR.NO_ATTRIBUTES, IR.NO_DIRECTION, true, IR.NOT_CONNECTOR, IR.NO_SOURCE,
                                                       :indexReduction)
      push!(variables, state)
      push!(variables, stateDerivative)
      push!(equations, IR.SCALAR_EQUATION(IR.CREF(state.cref, IR.T_REAL()), selection(j, V), IR.T_REAL(), IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
      push!(equations, IR.SCALAR_EQUATION(IR.CREF(stateDerivative.cref, IR.T_REAL()), selection(j, D), IR.T_REAL(), IR.NO_SOURCE,
                                          IR.DEFAULT_ATTRIBUTES))
    end
  end
  #= the dummy's pivot: each candidate's weighted by 1 - sum(A[:, i]), 1 for the candidate no state selects =#
  local magnitude = IR.Expression[builtin(:abs, set.jacobian[1, i]) for i in 1:n]
  local unselected = i::Int -> foldl(minus, IR.Expression[integerRef(A[j, i]) for j in 1:n-1]; init = ONE)
  local pivot = foldl(plus, IR.Expression[times(unselected(i), magnitude[i]) for i in 1:n])
  local branches = IR.WhenBranch[]
  for d in 1:n
    local trigger = IR.RELATION(magnitude[d], IR.GREATER, times(IR.REAL(2.0), pivot), 0)
    local body = IR.Statement[IR.ASSIGNMENT(integerRef(A[j, i]), IR.INTEGER(i == index(d, j) ? 1 : 0), IR.NO_SOURCE)
                              for j in 1:n-1 for i in 1:n]
    for (V, x) in levels, j in 1:n-1
      push!(body, IR.REINIT(x[j], realRef(V[index(d, j)]), IR.NO_SOURCE))
    end
    push!(branches, IR.WhenBranch(IR.Expression[trigger], false, false, body))
  end
  push!(equations, IR.WHEN_EQUATION(branches, IR.REGULAR_WHEN, IR.NO_SOURCE, IR.DEFAULT_ATTRIBUTES))
  return (variables, equations)
end

"""
    stateSetCref(k, name, subscripts, ty) -> ComponentRef

The reference of a variable of the `k`-th dynamic state set: the set's part (`\$STATESETk`) before its own (`x`, `A`) with
`subscripts` (`\$STATESET1.x[2]`, `\$STATESET1.A[1,2]`).
"""
stateSetCref(k::Int, name::Symbol, subscripts::Vector{IR.Subscript}, ty::IR.ModelicaType)::IR.ComponentRef =
  IR.ComponentRef(IR.CrefPart[IR.CrefPart(Symbol("\$STATESET", k), IR.Subscript[], IR.T_CLASS(:StateSet)), IR.CrefPart(name, subscripts, ty)])

"Whether `cref` is of a dynamic state set (`stateSetCref`: its first part of the class StateSet)."
isStateSetRef(cref::IR.ComponentRef)::Bool = !isempty(cref.parts) && cref.parts[1].ty == IR.T_CLASS(:StateSet)

"The `j`-th state of the `l`-th level of the `k`-th dynamic state set: `\$STATESETk.x[j]`, `\$STATESETk.dx[j]` (its derivative level), ..."
setStateCref(k::Int, l::Int, j::Int)::IR.ComponentRef =
  stateSetCref(k, Symbol("d"^(l - 1), "x"), IR.Subscript[IR.INDEX(IR.INTEGER(j))], IR.T_REAL())

"""
    linkStateDerivative!(model, partition, state, derivative)

The state's derivative as an algebraic unknown: `derivative` (`\$DER.x`, read by the
differentiated equations) becomes algebraic, a new variable `\$STATEDER.x` the state's
derivative, linked by the equation `\$STATEDER.x = \$DER.x`, so `der(x)` occurs in this one
equation (the code generators solve an equation reading one derivative for it, and the
differentiated equations read `der(x)` too: MTK's own index reduction writes its dummy
derivatives `xˍt` the same way). A `derivative` that is a state itself (a second-order chain)
stays one: `der(x) = \$DER.x` is then the order reduction.
"""
function linkStateDerivative!(model::IR.Model, partition::IR.Partition, state::Symbol, derivative::Symbol)::Nothing
  local x::IR.Variable = model.variables[state]
  local dx::IR.Variable = model.variables[derivative]
  local linkCref::IR.ComponentRef = IR.stateDerivativeCref(x.cref)
  push!(model.variables, IR.Variable(linkCref, IR.T_REAL(), IR.STATE_DER(state), nothing,
                                     IR.NO_ATTRIBUTES, IR.NO_DIRECTION, false, IR.NOT_CONNECTOR, IR.NO_SOURCE, :indexReduction))
  x.kind = IR.STATE(1, linkCref.name, true)
  dx.kind isa IR.STATE || (dx.kind = IR.ALGEBRAIC_DER(state))
  push!(partition.equations, IR.SCALAR_EQUATION(IR.CREF(linkCref, IR.T_REAL()), IR.CREF(dx.cref, IR.T_REAL()), IR.T_REAL(),
                                                IR.NO_SOURCE, IR.DERIVATIVE_LINK_ATTRIBUTES))
  return nothing
end

"`eq` linked to its derivative `derivative` (its attributes' `derivative`)."
function setDerivative!(eq::IR.Equation, derivative::IR.Equation)::Nothing
  hasfield(typeof(eq), :attributes) || return nothing
  local a = eq.attributes
  eq.attributes = IR.EquationAttributes(a.kind, a.differentiated, derivative, a.derivativeLink)
  return nothing
end

"""
    knownPlan(model, partition; trace) -> Union{Nothing, Plan}

`plan` of the partition, and where reduced again with the values the simulation code's passes
fold (they can take a der() out: `KNOWN_VALUES`).
"""
function knownPlan(model::IR.Model, partition::IR.Partition;
                   trace::Union{Nothing, Vector{BlockTrace}} = nothing)::Union{Nothing, Plan}
  local firstPlan = plan(model, partition; trace)
  local known::Dict{Symbol, IR.Expression} = firstPlan === nothing ? Dict{Symbol, IR.Expression}() : simulationValues(model)
  return isempty(known) ? firstPlan : plan(model, partition; known, trace)
end

"""
    aliasPlan(model, partition; trace) -> Tuple{Union{Nothing, Plan}, Union{Nothing, AliasUndo}}

The plan of a partition that needs index reduction (`differentiates`): with OMBACKEND_ALIAS_SUBSTITUTION planned with
the aliases read through their representatives (`substituteAliases!`), which the model keeps; where that leaves nothing
to reduce (the aliases were the constraint: a capacitor loop's `v1 = v2`) or is not handled, the model as written and
its plan (`knownPlan`; `nothing` where the simulation code's values leave nothing to reduce).
"""
function aliasPlan(model::IR.Model, partition::IR.Partition;
                   trace::Union{Nothing, Vector{BlockTrace}} = nothing)::Tuple{Union{Nothing, Plan}, Union{Nothing, AliasUndo}}
  if envSwitch("OMBACKEND_ALIAS_SUBSTITUTION")
    local aliases = substituteAliases!(model, partition)
    if aliases.substituted > 0
      local p = try
        knownPlan(model, partition; trace)
      catch err
        err isa NotHandled || rethrow()
        nothing
      end
      p === nothing || return (p, aliases)
    end
    undoAliases!(model, partition, aliases)
  end
  local known::Dict{Symbol, IR.Expression} = simulationValues(model)
  return (plan(model, partition; known, trace), nothing)
end

"""
    reduceIndex!(model) -> Model

Index reduction and state selection of the model's continuous partition (`OMBACKEND_INDEX_REDUCTION`,
on by default): the linear constraints the structure does not show written in first
(`exposeLinearConstraints!`, which keeps the equations' solutions); planned on the model as written; where reduced, again with the aliases read
through their representatives (`aliasPlan`, switch `OMBACKEND_ALIAS_SUBSTITUTION`), then
committed. A model of index 1 is left as it is. Where the plan does not handle the model (a
model with structural modes, a construct `NotHandled` names), the model is left as it is, MTK's
structural_simplify reduces its index, and the reason is logged.
"""
function reduceIndex!(model::IR.Model)::IR.Model
  if !isempty(model.modes) || length(model.continuous) != 1
    @info "[index reduction] $(model.name): a model with structural modes or several continuous partitions; MTK reduces the index"
    return model
  end
  local partition = model.continuous[1]
  local exposed = exposeLinearConstraints!(model, partition)
  local (p, aliases) = try
    differentiates(model, partition) ? aliasPlan(model, partition) : (nothing, nothing)
  catch err
    err isa NotHandled || rethrow()
    @info "[index reduction] $(model.name): $(sprint(showerror, err)); MTK reduces the index"
    return model
  end
  p === nothing && return model
  commit!(model, partition, p)
  local solved = envSwitch("OMBACKEND_SOLVE_DERIVATIVES") ? solveDerivatives!(model, partition; known = p.known) : Symbol[]
  local sets = isempty(p.sets) ? "" : "; dynamic state sets $(join(("{" * join(String.(p.structure.variables[[p.structure.antiderivative[c] for c in vcat(set.candidates, set.linked...)]]), ", ") * "}" for set in p.sets), ", "))"
  local aliasText = (aliases === nothing || aliases.substituted == 0) ? "" : "$(aliases.substituted) aliases substituted; "
  local exposedText = isempty(exposed) ? "" : "$(length(exposed)) hidden linear constraints exposed; "
  @debug "[index reduction] $(model.name): $(exposedText)$(aliasText)$(length(p.dummies)) dummy derivatives, states $(join(first(String.(p.structure.variables[selectedStates(p.structure, p.dummies)]), 8), ", "))$(sets)$(isempty(solved) ? "" : "; $(length(solved)) derivatives solved for")"
  return model
end
