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

"""
    foldConstantConditions!(model) -> Model

The if-equations of the continuous partitions whose conditions are constant replaced by the branch they take, as
OpenModelica's backend does with the variables it finds constant: a variable that an equation outside if- and
when-equations sets to a literal (`level = 0.0` of a binding, `{0.0, 0.0} = height`, a for-equation's
`regular[i] = level >= height[i]` that is a literal for each `i`) is a constant; a condition that is a literal
with the constants' values (for each iteration of a for-equation around it, the same branch) chooses its branch.
Repeated until no condition is resolved: a branch taken can set more variables to literals.

Why: an if-equation is one row per position of its branches for the index reduction, which reads every branch's
variables; a branch that is always taken can hold a constraint among the states the structure then does not show.
MSL Fluid's ClosedVolume with `use_portsData = false`: `regularFlow[i] = fluidLevel >= portsData_height[i]` is
`0 >= 0`, and its branch `ports[i].p = vessel_ps_static[i]` makes two directly connected volumes' pressures (or a
volume's and a pressure boundary's) one; with the else-branch's `ports[i].m_flow = 0` in the row, the volumes' p
stayed states, the port flows had no equation (ModelicaTest TestTemperature2: the flows 0 at the start, then NaN).
The switch `OMBACKEND_CONSTANT_CONDITIONS` (on by default).
"""
function foldConstantConditions!(model::IR.Model)::IR.Model
  envSwitch("OMBACKEND_CONSTANT_CONDITIONS") || return model
  for p::IR.Partition in model.continuous
    foldConstantConditions!(p)
  end
  return model
end

"`foldConstantConditions!` of one partition: its equations replaced while a condition is resolved."
function foldConstantConditions!(partition::IR.Partition)::Nothing
  any(_hasIfEquation, partition.equations) || return nothing
  local constants::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  while true
    _collectConstants!(constants, partition.equations)
    local (equations::Vector{IR.Equation}, changed::Bool) = _resolveIfs(partition.equations, constants, Dict{Symbol, Int}())
    changed || return nothing
    partition.equations = equations
  end
end

"Whether `eq` is an if-equation or a for-equation holding one."
_hasIfEquation(@nospecialize(eq::IR.Equation))::Bool =
  eq isa IR.IF_EQUATION || (eq isa IR.FOR_EQUATION && any(_hasIfEquation, eq.body))

"Whether `e` is a literal a constant can have."
_isConstantLiteral(@nospecialize(e::IR.Expression))::Bool = e isa Union{IR.REAL, IR.INTEGER, IR.BOOLEAN}

"""
    _collectConstants!(constants, equations) -> Bool

The variables `equations` (outside if- and when-equations; a for-equation's for each value of its iterator) set to
literals, added to `constants` until no more are found; whether any was added. A scalar equation with a reference on
one side is tried again only when a name it reads became a constant (a worklist: a chain of k aliases is not k
sweeps of the partition); the array and for-equations are swept again while they find more.
"""
function _collectConstants!(constants::Dict{Symbol, IR.Expression}, equations::Vector{IR.Equation})::Bool
  local scalars::Vector{Int} = Vector{Int}(undef, length(equations))
  local n::Int = 0
  local others::Vector{Int} = Int[]
  for (i::Int, eq::IR.Equation) in enumerate(equations)
    if eq isa IR.SCALAR_EQUATION
      (eq.lhs isa IR.CREF || eq.rhs isa IR.CREF) && !(eq.lhs isa IR.TUPLE || eq.rhs isa IR.TUPLE) && (scalars[n += 1] = i)
    elseif eq isa Union{IR.ARRAY_EQUATION, IR.FOR_EQUATION}
      push!(others, i)
    end
  end
  resize!(scalars, n)
  local readers::Dict{Symbol, Vector{Int}} = Dict{Symbol, Vector{Int}}()
  for i::Int in scalars
    local eq::IR.SCALAR_EQUATION = equations[i]::IR.SCALAR_EQUATION
    for side::IR.Expression in (eq.lhs, eq.rhs)
      IR.foreachExp((@nospecialize(x::IR.Expression)) -> (x isa IR.CREF && push!(get!(Vector{Int}, readers, x.cref.name), i); nothing),
                    side)
    end
  end
  local none::Dict{Symbol, Int} = Dict{Symbol, Int}()
  local added::Vector{Symbol} = Symbol[]
  local queue::Vector{Int} = copy(scalars)
  while true
    while !isempty(queue)
      local start::Int = length(added)
      _constantsOf!(constants, equations[pop!(queue)], none, added)
      _enqueueReaders!(queue, readers, added, start)
    end
    local swept::Int = length(added)
    for i::Int in others
      _constantsOf!(constants, equations[i], none, added)
    end
    length(added) == swept && return !isempty(added)
    _enqueueReaders!(queue, readers, added, swept)
  end
end

"The equations of `readers` that read the names `added` after its first `start`, pushed onto `queue`."
function _enqueueReaders!(queue::Vector{Int}, readers::Dict{Symbol, Vector{Int}}, added::Vector{Symbol}, start::Int)::Nothing
  for k::Int in (start + 1):length(added)
    append!(queue, get(readers, added[k], Int[]))
  end
  return nothing
end

"""
    _constantsOf!(constants, eq, iterators, added) -> Bool

The variables the equation `eq` sets to literals (at the iterators' values; a for-equation's for each value of its
own), added to `constants` and their names to `added`; whether any was.
"""
function _constantsOf!(constants::Dict{Symbol, IR.Expression}, @nospecialize(eq::IR.Equation),
                       iterators::Dict{Symbol, Int}, added::Vector{Symbol})::Bool
  if eq isa IR.SCALAR_EQUATION
    (eq.lhs isa IR.TUPLE || eq.rhs isa IR.TUPLE) && return false
    local lhs::IR.Expression = _withIterators(eq.lhs, iterators)
    local rhs::IR.Expression = _withIterators(eq.rhs, iterators)
    local found::Bool = false
    lhs isa IR.CREF && (found |= _setConstant!(constants, added, lhs.cref.name, rhs))
    rhs isa IR.CREF && (found |= _setConstant!(constants, added, rhs.cref.name, lhs))
    return found
  elseif eq isa IR.ARRAY_EQUATION
    isempty(iterators) || return false
    local (target::IR.Expression, value::IR.Expression) = eq.lhs isa IR.CREF ? (eq.lhs, eq.rhs) : (eq.rhs, eq.lhs)
    target isa IR.CREF || return false
    local array::Union{Nothing, IR.ARRAY} = value isa IR.ARRAY ? value : _filledArray(value)
    return array === nothing ? false : _arrayConstants!(constants, added, target.cref, array)
  elseif eq isa IR.FOR_EQUATION
    local values::Union{Nothing, Vector{Int}} = rangeValues(_withIterators(eq.iterator.range, iterators))
    values === nothing && return false
    local inBody::Bool = false
    #= one table for all the values: the calls read it, none keeps or changes it =#
    local inner::Dict{Symbol, Int} = copy(iterators)
    for v::Int in values
      inner[eq.iterator.name] = v
      for b::IR.Equation in eq.body
        inBody |= _constantsOf!(constants, b, inner, added)
      end
    end
    return inBody
  end
  return false
end

"`e` with the iterators' values (`substituteIterators`)."
_withIterators(@nospecialize(e::IR.Expression), iterators::Dict{Symbol, Int})::IR.Expression =
  isempty(iterators) ? e : substituteIterators(e, iterators)

"`name` a constant (onto `added`) where it is none yet and `value` is a literal with the constants' values; whether it was added."
function _setConstant!(constants::Dict{Symbol, IR.Expression}, added::Vector{Symbol}, name::Symbol,
                       @nospecialize(value::IR.Expression))::Bool
  haskey(constants, name) && return false
  local literal::Union{Nothing, IR.Expression} = _constantValue(value, constants)
  literal === nothing && return false
  constants[name] = literal
  push!(added, name)
  return true
end

"""
    _filledArray(e) -> Union{Nothing, ARRAY}

`fill(x, n, ...)`, `zeros(n, ...)` or `ones(n, ...)` of Integer literal sizes (omc's frontend writes MSL ClosedVolume's
`portsData_height = zeros(nPorts)` as `fill(0.0, 3) = portsData_height`) as the array literal; `nothing` for another
expression.
"""
function _filledArray(@nospecialize(e::IR.Expression))::Union{Nothing, IR.ARRAY}
  (e isa IR.CALL && e.name in (:fill, :zeros, :ones) && e.ty isa IR.T_ARRAY) || return nothing
  local sizes::Vector{IR.Expression} = e.name === :fill ? e.arguments[2:end] : e.arguments
  local x::IR.Expression = e.name === :fill ? e.arguments[1] : IR.REAL(e.name === :ones ? 1.0 : 0.0)
  (isempty(sizes) || !all((s::IR.Expression) -> s isa IR.INTEGER && s.value >= 0, sizes)) && return nothing
  local ty::IR.T_ARRAY = e.ty
  local made::IR.Expression = x
  for k::Int in length(sizes):-1:1
    local n::Int = (sizes[k]::IR.INTEGER).value
    made = IR.ARRAY(IR.Expression[made for _ in 1:n], IR.T_ARRAY(ty.elementType, ty.dimensions[k:end]))
  end
  return made::IR.ARRAY
end

"""
    _arrayConstants!(constants, added, cref, array, prefix) -> Bool

The elements of `cref` (no subscripts of its own) constants (`_setConstant!`) where those of the array literal
`array` are literals (a nested literal's by their indices after `prefix`); whether any was added.
"""
function _arrayConstants!(constants::Dict{Symbol, IR.Expression}, added::Vector{Symbol}, cref::IR.ComponentRef,
                          array::IR.ARRAY, prefix::Vector{IR.Subscript} = IR.Subscript[])::Bool
  IR.hasSubscripts(cref) && return false
  local found::Bool = false
  for (k::Int, e::IR.Expression) in enumerate(array.elements)
    local subs::Vector{IR.Subscript} = IR.Subscript[prefix; IR.INDEX(IR.INTEGER(k))]
    found |= e isa IR.ARRAY ? _arrayConstants!(constants, added, cref, e, subs) :
             _setConstant!(constants, added, IR.appendSubscripts(cref, subs).name, e)
  end
  return found
end

"""
    _constantValue(e, constants) -> Union{Nothing, Expression}

The literal `e` is with the constants' values (arithmetic folded: `foldScalar`; relations of literals; `not`, `and`,
`or`, the last two with one operand deciding); `nothing` where it reads anything else.
"""
function _constantValue(@nospecialize(e::IR.Expression), constants::Dict{Symbol, IR.Expression})::Union{Nothing, IR.Expression}
  local folded::IR.Expression = IR.mapExp((@nospecialize(x::IR.Expression)) -> _foldConstant(x, constants), e)
  return _isConstantLiteral(folded) ? folded : nothing
end

function _foldConstant(@nospecialize(x::IR.Expression), constants::Dict{Symbol, IR.Expression})::IR.Expression
  x isa IR.CREF && return get(constants, x.cref.name, x)
  if x isa IR.RELATION
    local c::Union{Nothing, Bool} = Evaluation.literalCondition(x)
    return c === nothing ? x : IR.BOOLEAN(c)
  elseif x isa IR.LUNARY
    return (x.op === IR.NOT && x.exp isa IR.BOOLEAN) ? IR.BOOLEAN(!x.exp.value) : x
  elseif x isa IR.LBINARY
    local (a::IR.Expression, b::IR.Expression) = (x.exp1, x.exp2)
    if x.op === IR.AND
      ((a isa IR.BOOLEAN && !a.value) || (b isa IR.BOOLEAN && !b.value)) && return IR.BOOLEAN(false)
      (a isa IR.BOOLEAN && b isa IR.BOOLEAN) && return IR.BOOLEAN(true)
    elseif x.op === IR.OR
      ((a isa IR.BOOLEAN && a.value) || (b isa IR.BOOLEAN && b.value)) && return IR.BOOLEAN(true)
      (a isa IR.BOOLEAN && b isa IR.BOOLEAN) && return IR.BOOLEAN(false)
    end
    return x
  elseif x isa IR.SUBSCRIPTED && IR.literalIndices(x.subscripts) !== nothing
    return Evaluation.selectElement(x.exp, x.subscripts, x.ty)
  end
  return Evaluation.foldScalar(x)
end

"""
    _branchTaken(eq, constants, iterators) -> Int

The branch of the if-equation `eq` its conditions choose with the constants' values: k for its k-th branch,
`length(eq.branches) + 1` for its else-equations, 0 where a condition before the one that holds is not constant.
"""
function _branchTaken(eq::IR.IF_EQUATION, constants::Dict{Symbol, IR.Expression}, iterators::Dict{Symbol, Int})::Int
  for (k::Int, b::IR.EquationBranch) in enumerate(eq.branches)
    local c::Union{Nothing, IR.Expression} = _constantValue(_withIterators(b.condition, iterators), constants)
    c isa IR.BOOLEAN || return 0
    c.value && return k
  end
  return length(eq.branches) + 1
end

"""
    _resolveIfs(equations, constants, iterators) -> Tuple{Vector{Equation}, Bool}

`equations` with each if-equation whose conditions are constant (in a for-equation: the same branch for every value
of its iterators) replaced by the equations of the branch it takes; whether any was.
"""
function _resolveIfs(equations::Vector{IR.Equation}, constants::Dict{Symbol, IR.Expression},
                     iterators::Dict{Symbol, Int})::Tuple{Vector{IR.Equation}, Bool}
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(equations))
  local changed::Bool = false
  for eq::IR.Equation in equations
    if eq isa IR.IF_EQUATION
      local taken::Int = _branchTaken(eq, constants, iterators)
      if taken != 0
        append!(out, taken <= length(eq.branches) ? eq.branches[taken].equations : eq.elseEquations)
        changed = true
        continue
      end
    elseif eq isa IR.FOR_EQUATION && any(_hasIfEquation, eq.body)
      local values::Union{Nothing, Vector{Int}} = rangeValues(_withIterators(eq.iterator.range, iterators))
      if values !== nothing && !isempty(values)
        local inner::Vector{Dict{Symbol, Int}} = Dict{Symbol, Int}[_withValue(iterators, eq.iterator.name, v) for v::Int in values]
        local (body::Vector{IR.Equation}, bodyChanged::Bool) = _resolveIfsForAll(eq.body, constants, inner)
        if bodyChanged
          push!(out, IR.FOR_EQUATION(eq.iterator, body, eq.source, eq.attributes))
          changed = true
          continue
        end
      end
    end
    push!(out, eq)
  end
  return (out, changed)
end

"""
    _resolveIfsForAll(body, constants, iterations) -> Tuple{Vector{Equation}, Bool}

A for-equation's `body` with each if-equation that takes the same branch at every one of `iterations` (the
iterators' values) replaced by that branch's equations; whether any was. In a nested for-equation: at every value of
its iterator too.
"""
function _resolveIfsForAll(body::Vector{IR.Equation}, constants::Dict{Symbol, IR.Expression},
                           iterations::Vector{Dict{Symbol, Int}})::Tuple{Vector{IR.Equation}, Bool}
  local out::Vector{IR.Equation} = sizehint!(IR.Equation[], length(body))
  local changed::Bool = false
  for eq::IR.Equation in body
    if eq isa IR.IF_EQUATION
      local taken::Int = _branchTaken(eq, constants, iterations[1])
      if taken != 0 && all(it -> _branchTaken(eq, constants, it) == taken, @view iterations[2:end])
        append!(out, taken <= length(eq.branches) ? eq.branches[taken].equations : eq.elseEquations)
        changed = true
        continue
      end
    elseif eq isa IR.FOR_EQUATION && any(_hasIfEquation, eq.body)
      local inner::Vector{Dict{Symbol, Int}} = _innerIterations(eq.iterator, iterations)
      if !isempty(inner)
        local (nested::Vector{IR.Equation}, nestedChanged::Bool) = _resolveIfsForAll(eq.body, constants, inner)
        if nestedChanged
          push!(out, IR.FOR_EQUATION(eq.iterator, nested, eq.source, eq.attributes))
          changed = true
          continue
        end
      end
    end
    push!(out, eq)
  end
  return (out, changed)
end

"`iterations` with each value of `iterator`; empty where a range of it is not known."
function _innerIterations(iterator::IR.Iterator, iterations::Vector{Dict{Symbol, Int}})::Vector{Dict{Symbol, Int}}
  local out::Vector{Dict{Symbol, Int}} = Dict{Symbol, Int}[]
  for it::Dict{Symbol, Int} in iterations
    local values::Union{Nothing, Vector{Int}} = rangeValues(_withIterators(iterator.range, it))
    values === nothing && return Dict{Symbol, Int}[]
    append!(out, _withValue(it, iterator.name, v) for v::Int in values)
  end
  return out
end

"A copy of `iterators` with `name` at `v`."
function _withValue(iterators::Dict{Symbol, Int}, name::Symbol, v::Int)::Dict{Symbol, Int}
  local out::Dict{Symbol, Int} = copy(iterators)
  out[name] = v
  return out
end

"""
    dropVanishingDerivatives!(model) -> Model

In the continuous partitions' scalar equations, each product `c * der(x)` (scalar, or with an array operand:
`_PRODUCT_OPS`) whose coefficient `c` is a literal 0 or 0 with the constants (`_collectConstants!`: the variables
equations outside if- and when-equations set to literals, arithmetic folded with `0 * y` and `0 / y` as 0) replaced
by 0 of its shape, the sums and products around it folded. A der() that only such products held
no longer makes its variable a state (`introduceDerivatives!` runs after).

Why: MSL Electrical's NPN with its capacitances 0 (HeatingNPN_NORGate's `CapVal = 0`, Evaluate = true) has
`Capcjc = 0.0` and `cbc = 0.0 / (NR * vt_t) * exlin2(...) + Capcjc`: cbc is 0, but `C.i = ... - cbc * der(vbc) - iS`
kept vbc (and vbe) states. Two transistors with joined collectors and emitters then have a constraint among these
states (vbc[1] - vbe[1] = vbc[2] - vbe[2]) the structure called singular, on both routes; OpenModelica's backend
folds the products away. The switch `OMBACKEND_VANISHING_DERIVATIVES` (on by default).
"""
function dropVanishingDerivatives!(model::IR.Model)::IR.Model
  envSwitch("OMBACKEND_VANISHING_DERIVATIVES") || return model
  local functions::Dict{Symbol, IR.ModelicaFunction} = Dict{Symbol, IR.ModelicaFunction}(f.name => f for f in model.functions)
  for p::IR.Partition in model.continuous
    _dropDerivativesInCalls!(p, functions)
    dropVanishingDerivatives!(p)
  end
  return model
end

"""
    _dropDerivativesInCalls!(partition, functions) -> Nothing

Each scalar equation with a der() in the argument of a model's function that is gone once the calls are inlined and
folded (`IndexReduction.inlineCalls`) as its inlined form; a for-equation of one with such a value of its iterator as
its scalar equations, those values' inlined.

Why: MSL FundamentalWave's converters have `-v = real(conj(N) * Complex(der(Phi.re), der(Phi.im)))`, and the first
phase's N is `Complex(5.0, 0.0)`: its der(Phi.im) has the coefficient 0. omc with its arrays kept leaves the calls in
the for-equation over the phases, so Phi.im[1], which is 0, stayed a state of a derivative no equation gives, and
PolyphaseInductance was structurally singular ("no unknown left for ...").
"""
function _dropDerivativesInCalls!(partition::IR.Partition, functions::Dict{Symbol, IR.ModelicaFunction})::Nothing
  local derInCall::Function = (@nospecialize(e::IR.Expression)) ->
    e isa IR.CALL && !e.attributes.builtin && haskey(functions, e.name) && any((a::IR.Expression) -> IR.anyExp(_isDer, a), e.arguments)
  any((eq::IR.Equation) -> _isScalarOrLoop(eq) && IR.anyExp(derInCall, eq), partition.equations) || return nothing
  local out::Vector{IR.Equation} = IR.Equation[]
  for eq::IR.Equation in partition.equations
    if !(_isScalarOrLoop(eq) && IR.anyExp(derInCall, eq))
      push!(out, eq)
    elseif eq isa IR.SCALAR_EQUATION
      push!(out, something(_withoutFoldedDerivatives(eq, functions), eq))
    else
      local loop::IR.FOR_EQUATION = eq::IR.FOR_EQUATION
      local values::Union{Nothing, Vector{Int}} = rangeValues(loop.iterator.range)
      local rows::Vector{IR.SCALAR_EQUATION} = values === nothing ? IR.SCALAR_EQUATION[] :
        IR.SCALAR_EQUATION[withIterator(loop.body[1], Dict{Symbol, Int}(loop.iterator.name => v)) for v::Int in values]
      local folded::Vector{Union{Nothing, IR.SCALAR_EQUATION}} =
        Union{Nothing, IR.SCALAR_EQUATION}[_withoutFoldedDerivatives(r, functions) for r in rows]
      all(isnothing, folded) ? push!(out, eq) : append!(out, something(f, r) for (f, r) in zip(folded, rows))
    end
  end
  partition.equations = out
  return nothing
end

"Whether `eq` is a scalar equation or a for-equation of one."
_isScalarOrLoop(@nospecialize(eq::IR.Equation))::Bool =
  eq isa IR.SCALAR_EQUATION || (eq isa IR.FOR_EQUATION && length(eq.body) == 1 && eq.body[1] isa IR.SCALAR_EQUATION)

"`eq` with its calls inlined and folded where that leaves fewer der() of variables than it has; else `nothing`."
function _withoutFoldedDerivatives(eq::IR.SCALAR_EQUATION,
                                   functions::Dict{Symbol, IR.ModelicaFunction})::Union{Nothing, IR.SCALAR_EQUATION}
  local lhs::IR.Expression = IndexReduction.inlineCalls(eq.lhs, functions)
  local rhs::IR.Expression = IndexReduction.inlineCalls(eq.rhs, functions)
  local inlined::IR.SCALAR_EQUATION = IR.SCALAR_EQUATION(lhs, rhs, eq.ty, eq.source, eq.attributes)
  return length(_derivedNames(inlined)) < length(_derivedNames(eq)) ? inlined : nothing
end

"The names of the variables whose der() `eq` reads."
function _derivedNames(eq::IR.SCALAR_EQUATION)::Set{Symbol}
  local names::Set{Symbol} = Set{Symbol}()
  for side::IR.Expression in (eq.lhs, eq.rhs)
    IR.foreachExp(side) do @nospecialize(x::IR.Expression)
      (_isDer(x) && (x::IR.CALL).arguments[1] isa IR.CREF) && push!(names, ((x::IR.CALL).arguments[1]::IR.CREF).cref.name)
      nothing
    end
  end
  return names
end

"`dropVanishingDerivatives!` of one partition."
function dropVanishingDerivatives!(partition::IR.Partition)::Nothing
  local products::Vector{Int} = Int[i for (i::Int, eq::IR.Equation) in enumerate(partition.equations)
                                     if eq isa IR.SCALAR_EQUATION && IR.anyExp(_isDerProduct, eq)]
  isempty(products) && return nothing
  local constants::Dict{Symbol, IR.Expression} = Dict{Symbol, IR.Expression}()
  #= no early exit without constants or zeros among them: a literal coefficient (`0.0 * der(x)`) needs none =#
  _collectConstants!(constants, partition.equations)
  for i::Int in products
    local eq::IR.SCALAR_EQUATION = partition.equations[i]::IR.SCALAR_EQUATION
    local drop::_DropVanishing = _DropVanishing(constants, false)
    local lhs::IR.Expression = IR.mapExp(drop, eq.lhs)
    local rhs::IR.Expression = IR.mapExp(drop, eq.rhs)
    drop.changed && (partition.equations[i] = IR.SCALAR_EQUATION(lhs, rhs, eq.ty, eq.source, eq.attributes))
  end
  return nothing
end

"Whether `e` is a der() call."
_isDer(@nospecialize(e::IR.Expression))::Bool = IR.isBuiltinCall(e, :der)

"The product operators of `dropVanishingDerivatives!`: the scalar one and those with an array operand."
const _PRODUCT_OPS = (IR.MUL, IR.MUL_SCALAR_ARRAY, IR.MUL_ARRAY_SCALAR, IR.MUL_VECTOR_MATRIX, IR.MUL_MATRIX_VECTOR,
                      IR.SCALAR_PRODUCT, IR.MATRIX_PRODUCT)

"Whether `e` is a product (scalar or with an array operand) with a der() in a factor."
_isDerProduct(@nospecialize(e::IR.Expression))::Bool =
  e isa IR.BINARY && e.op in _PRODUCT_OPS && (IR.anyExp(_isDer, e.exp1) || IR.anyExp(_isDer, e.exp2))

"""
    _isZeroCoefficient(c, constants) -> Bool

Whether the coefficient `c` is 0: a literal 0 or an array literal of zeros, 0 with `constants`, or a reference to a
whole array of known shape whose elements are all constants of value 0 (`_collectConstants!` keeps an array's
elements by their subscripted names: an unconnected frame's `for i in 1:3 loop frame_im.f[i] = 0.0; end for`).
"""
function _isZeroCoefficient(@nospecialize(c::IR.Expression), constants::Dict{Symbol, IR.Expression})::Bool
  Evaluation.isZeroExp(c) && return true
  local v::Union{Nothing, IR.Expression} = _constantValue(c, constants)
  (v !== nothing && Evaluation.isZeroExp(v)) && return true
  (c isa IR.CREF && c.ty isa IR.T_ARRAY && !IR.hasSubscripts(c.cref)) || return false
  local shape::Union{Nothing, Vector{Int}} = Evaluation.shapeOf(c)
  (shape === nothing || isempty(shape)) && return false
  for index::CartesianIndex in CartesianIndices(Tuple(shape))
    local subs::Vector{IR.Subscript} = IR.Subscript[IR.INDEX(IR.INTEGER(k)) for k in Tuple(index)]
    local e::Union{Nothing, IR.Expression} = get(constants, IR.appendSubscripts(c.cref, subs).name, nothing)
    (e !== nothing && Evaluation.isZero(e)) || return false
  end
  return true
end

"""
The `mapExp` function of `dropVanishingDerivatives!`: a product of a der() and a coefficient that is 0 (a literal,
or 0 with `constants`) replaced by 0 of the product's shape (`changed` set); a product with an array operand and a
zero operand (`isZeroExp`) replaced by its zeros; a scalar sum, difference, product, quotient or negation with a 0
operand folded.

Why the array products: MSL MultiBody's totalPower check (`checkTotalPower = true`) of a rod with mass 0 (JointSSP's
rod1 in Fourbar_analytic) lowers to `(0.0 * (der(v_CM_0) - g)) * v_CM_0`, a `MUL_SCALAR_ARRAY` inside a
`SCALAR_PRODUCT`; v_CM_0 stayed a state, and the arrays-kept route stopped on "no unknown left for {0.0, 0.0, 0.0}[1]
= jointSSP.rod1.v_CM_0[1]".
"""
mutable struct _DropVanishing
  const constants::Dict{Symbol, IR.Expression}
  changed::Bool
end

function (d::_DropVanishing)(@nospecialize(x::IR.Expression))::IR.Expression
  if _isDerProduct(x)
    local b::IR.BINARY = x::IR.BINARY
    for (c::IR.Expression, f::IR.Expression) in ((b.exp1, b.exp2), (b.exp2, b.exp1))
      (IR.anyExp(_isDer, f) && !IR.anyExp(_isDer, c)) || continue
      if _isZeroCoefficient(c, d.constants)
        local z::Union{Nothing, IR.Expression} = Evaluation.zeroOf(x)
        z === nothing && return x
        d.changed = true
        return z
      end
    end
  end
  if x isa IR.BINARY && x.op in _PRODUCT_OPS && x.op !== IR.MUL &&
     (Evaluation.isZeroExp(x.exp1) || Evaluation.isZeroExp(x.exp2))
    local z::Union{Nothing, IR.Expression} = Evaluation.zeroOf(x)
    return z === nothing ? x : z
  elseif x isa IR.BINARY && (Evaluation.isZero(x.exp1) || Evaluation.isZero(x.exp2))
    return Evaluation.foldScalar(x)
  elseif x isa IR.UNARY && Evaluation.isZero(x.exp)
    return Evaluation.foldScalar(x)
  end
  return x
end
