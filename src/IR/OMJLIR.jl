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
    OMJLIR

OMBackend's intermediate representation of a model, modelled on the new OpenModelica
backend's (NBackendDAE): variables with a structural kind (state, state derivative,
algebraic, discrete, parameter, ...), equations with a kind (continuous, discrete, clocked,
initial), and partitions of equations evaluated together (the continuous system, the clocked
partitions of MLS 16).

The frontend's flat model is lowered into OMJLIR, the backend passes transform it, and the
simulation code is generated from it. OMJLIR depends on no frontend package: names are
`Symbol`s, expressions, types and statements are its own.

Conventions:
- A variable's name is its flat Modelica name (`:x`, `Symbol("a.b")`,
  `Symbol("r[2].v")` for an element of a scalarized array of records). A component reference
  is that name and the subscripts selecting elements of an array variable (`x[i]`).
- The derivative of a state `x` is a variable of its own, `\$DER.x` (`derivativeCref`), of
  kind `STATE_DER`; `der(x)` in an equation is a reference to it. A state and its derivative
  name each other (`STATE.derivative`, `STATE_DER.state`). With the derivatives as unknowns
  and the states as knowns, a partition's structure (adjacency, matching, strong components)
  is that of NB, so index reduction (Pantelides, dummy derivatives) can work on it: it adds
  derivative variables and differentiated equations, links an equation to its derivative
  (`EquationAttributes.derivative`) and marks dummy derivatives and states (`DUMMY_DER`,
  `DUMMY_STATE`). A selected state's derivative variable that its link to the state's
  derivative made an algebraic unknown is `ALGEBRAIC_DER`.
- Expressions, types and component references are immutable values with structural equality
  (`==`, `hash`). Variables and equations are mutable entities with identity (NB's
  pointers): a pass changes a variable's kind or an equation's attributes in place, and every
  partition holding it sees the change.
- `nothing` for an absent optional value.
- NF's `Type` and `Function` are `ModelicaType` and `ModelicaFunction` here: in Julia, those
  names would shadow `Base.Type` and `Base.Function`.
"""
module OMJLIR

import ..Traversal
import ..Traversal: traverseFields, traverseElements

export Node, Expression, ModelicaType, Subscript, Dimension, ComponentRef, ClockKind
export Equation, Statement, Variable, VariableKind, VariableSet, ModelicaFunction, Partition, Model

#= ==================================================================================== =#
#= Abstract types: declared first, the concrete types refer to each other.              =#
#= ==================================================================================== =#

"Root of the immutable IR values that compare structurally (`==`, `hash`)."
abstract type Node end

"A Modelica expression."
abstract type Expression <: Node end

"The type of an expression or a variable."
abstract type ModelicaType <: Node end

"One subscript of a component reference or a subscripted expression."
abstract type Subscript <: Node end

"One dimension of an array type."
abstract type Dimension <: Node end

"The kind of a clock constructor (MLS 16.3)."
abstract type ClockKind <: Node end

"An equation of the model: a mutable entity, compared by identity."
abstract type Equation end

"A statement of an algorithm, a function body or a when-equation."
abstract type Statement <: Node end

"The structural kind of a variable."
abstract type VariableKind <: Node end

"How a partition is evaluated: continuously, or at the ticks of a clock."
abstract type Association <: Node end

"""
    fieldComparison(T, compare) -> Union{Bool, Expr}

The body of a field-by-field comparison of two values `a`, `b` of the node type `T`:
`compare(a.f₁, b.f₁) && compare(a.f₂, b.f₂) && ...`, `true` for a type without fields. For the
`@generated` `==` and `isequal` of OMJLIR's and SimCode's nodes (defined before them: a generator
runs in the world of its definition).
"""
function fieldComparison(T::DataType, compare::Function)::Union{Bool, Expr}
  local ex::Union{Bool, Expr} = true
  for f in reverse(fieldnames(T))
    ex = :($compare(getfield(a, $(QuoteNode(f))), getfield(b, $(QuoteNode(f)))) && $ex)
  end
  return ex
end

"""
    fieldHashing(T, hashField) -> Expr

The body of the hash of a value `a` of the node type `T` with the seed `h`: the type's name hashed,
then each field by `hashField` in field order, as a loop over `fieldnames(T)` would.
"""
function fieldHashing(T::DataType, hashField::Function)::Expr
  local ex::Expr = :(hash($(QuoteNode(nameof(T))), h))
  for f in fieldnames(T)
    ex = :($hashField(getfield(a, $(QuoteNode(f))), $ex))
  end
  return ex
end

"A value's field hashed: an enumeration value by its integer (Base's hash has its type's), any other value by its own."
fieldHash(x::Enum, h::UInt)::UInt = hash(Integer(x), h)
fieldHash(x::Any, h::UInt)::UInt = hash(x, h)

"""
Fields compared one by one: the IR values are trees of vectors, strings and symbols. Unrolled per
type (`fieldComparison`): a field read by a name known only at run time is a dynamic `getfield`
that boxes an `Int`, `Float64` or enumeration field.
"""
@generated function Base.:(==)(a::T, b::T)::Bool where {T <: Node}
  return fieldComparison(T, ==)
end
Base.:(==)(::Node, ::Node)::Bool = false

"""
Fields compared one by one with `isequal`, as `hash` hashes them: the identity of a `Dict` or
`Set` key (`REAL(0.0)` and `REAL(-0.0)` apart, `REAL(NaN)` equal to itself; `==` has them the
other way round, as numbers).
"""
@generated function Base.isequal(a::T, b::T)::Bool where {T <: Node}
  return fieldComparison(T, isequal)
end
Base.isequal(::Node, ::Node)::Bool = false

"""
Fields hashed one by one after the type's name: the same in every build. A type's own hash, and
with it an enumeration value's, Julia derives from its module's build id, new with every
precompile (the code generators' names and the iteration order of a `Dict` or `Set` of values
changed with it). Unrolled per type (`fieldHashing`).
"""
@generated function Base.hash(a::T, h::UInt)::UInt where {T <: Node}
  return fieldHashing(T, fieldHash)
end

#= ==================================================================================== =#
#= Source locations                                                                     =#
#= ==================================================================================== =#

"""
    Source(file, line, column)

Where an equation, a statement or a variable comes from in the Modelica source, for the
messages. `NO_SOURCE` for one the backend creates.
"""
struct Source <: Node
  file::String
  line::Int
  column::Int
end

"The source of what the backend creates."
const NO_SOURCE = Source("", 0, 0)

#= ==================================================================================== =#
#= Types                                                                                =#
#= ==================================================================================== =#

"`Integer`."
struct T_INTEGER <: ModelicaType end
"`Real`."
struct T_REAL <: ModelicaType end
"`Boolean`."
struct T_BOOLEAN <: ModelicaType end
"`String`."
struct T_STRING <: ModelicaType end
"`Clock` (MLS 16)."
struct T_CLOCK <: ModelicaType end

"An enumeration type: its name and its literals in order (literal `i` has index `i`)."
struct T_ENUMERATION <: ModelicaType
  name::Symbol
  literals::Vector{Symbol}
end

"Real, Integer or Boolean: a type of Julia `Number` values."
const NumberType = Union{T_REAL, T_INTEGER, T_BOOLEAN}

"A discrete-time scalar type: Integer, Boolean or an enumeration."
const DiscreteType = Union{T_INTEGER, T_BOOLEAN, T_ENUMERATION}

"A scalar type other than String and Clock: Real, Integer, Boolean or an enumeration."
const ScalarType = Union{T_REAL, T_INTEGER, T_BOOLEAN, T_ENUMERATION}

"An array type: its element type and its dimensions, outermost first."
struct T_ARRAY <: ModelicaType
  elementType::ModelicaType
  dimensions::Vector{Dimension}
end

"A field of a record type."
struct Field <: Node
  name::Symbol
  ty::ModelicaType
end

"A record type: its name (also the name of its constructor function) and its fields."
struct T_RECORD <: ModelicaType
  name::Symbol
  fields::Vector{Field}
end

"An external object class (MLS 12.9.7): its name, also of its constructor function."
struct T_EXTERNAL_OBJECT <: ModelicaType
  name::Symbol
end

"""
    T_CLASS(name)

The type of a component of a model, block or connector class: of a part of a component
reference (`body.frame_a.r_0`'s `body` and `frame_a`), never of a value.
"""
struct T_CLASS <: ModelicaType
  name::Symbol
end

"""
    T_COMPONENTS(cls, members)

The type of a part that stands for separately declared components of the class `cls` (EngineV6's `cylinder1`, ...,
`cylinder6`) rolled into an array of `length(members)` (`IndexReduction.rollComponents!`). The part subscripted by a
literal `k` is the member `members[k]` (`T_MEMBER`), so an element keeps its flat name (`cylinder3.x`).
"""
struct T_COMPONENTS <: ModelicaType
  cls::Symbol
  members::Vector{Symbol}
end

"""
    T_MEMBER(group, components, index)

The type of a part that names one member of rolled components (`cylinder3`): the element `index` of the group part
`group` of type `components` (`T_COMPONENTS`). The group part subscripted by a literal index is this part (`CrefPart`):
a name in a flat name; the element of its group in an array's view (`partSubscripts`, `unsubscriptedPart`).
"""
struct T_MEMBER <: ModelicaType
  group::Symbol
  components::T_COMPONENTS
  index::Int
end

"""
    T_DER()

The type of the first part of a derivative variable's reference, `\$DER` (`derivativeCref`): the variable is the
derivative of the reference of the parts after it (`operand`). The parts are joined as any (`flatName`), so the name
is `\$DER.` before the operand's (`\$DER.x`, `\$DER.c[2].T`); a reference into a derivative array has its subscripts
on its last part (`withLastSubscripts`: `\$DER.c.T[i]` of `der(c[i].T)`).
"""
struct T_DER <: ModelicaType end

"""
    T_STATEDER()

The type of the first part of a selected state's own derivative reference, `\$STATEDER` (`stateDerivativeCref`;
index reduction's link `\$STATEDER.x = \$DER.x`): the state is the reference of the parts after it (`operand`).
"""
struct T_STATEDER <: ModelicaType end

"""
    T_DERAUX()

The type of the first part of an auxiliary variable for `der(x)` that a lowering introduces (`der.x`,
`auxiliaryDerivativeCref`): lowerHigherOrderDerivatives' (`der(der(x))` as `der(der.x)` with `der.x = der(x)`), a
discretized clocked partition's (`der(x)` at its ticks). A variable of its own, not a derivative variable (`\$DER.x`,
`T_DER`); its identifier in the code is `der_x` (`legacyName`).
"""
struct T_DERAUX <: ModelicaType end

"""
    T_SLICE(inner, of)

The type of a part that names a slice of an array split along its inner dimensions (`IndexReduction.splitInner!`):
the elements of the array `of` (the part's type before) at the inner subscripts `inner`. The part is named with them
(`flatName`: `G.f.R.T[2,1]`, as its elements are, `cylinder3.f.R.T[2,1]`); its own subscripts follow them
(`\$DER.G.f.R.T[2,1][\$c]`).
"""
struct T_SLICE <: ModelicaType
  inner::Vector{Int}
  of::ModelicaType
end

"The type of a call to a function with several outputs."
struct T_TUPLE <: ModelicaType
  types::Vector{ModelicaType}
end

"The type of a function value (a functional input argument, a partial application)."
struct T_FUNCTION <: ModelicaType
  name::Symbol
  inputs::Vector{ModelicaType}
  outputs::Vector{ModelicaType}
end

"The type of a call to a function without outputs."
struct T_NORETCALL <: ModelicaType end

"A type the backend does not know (yet)."
struct T_UNKNOWN <: ModelicaType end

"A dimension of known size."
struct DIM_SIZE <: Dimension
  size::Int
end

"A dimension indexed by the literals of an enumeration: `Real x[E]`."
struct DIM_ENUM <: Dimension
  ty::T_ENUMERATION
end

"A dimension indexed by `false`, `true`: `Real x[Boolean]`."
struct DIM_BOOLEAN <: Dimension end

"A dimension whose size is an expression (a parameter not evaluated)."
struct DIM_EXP <: Dimension
  exp::Expression
end

"A dimension of unknown size (`:`)."
struct DIM_UNKNOWN <: Dimension end

#= ==================================================================================== =#
#= Component references and subscripts                                                  =#
#= ==================================================================================== =#

"""
    CrefPart(name, subscripts, ty)

One part of a component reference: a name, its subscripts (`b[2]` of `a.b[2].c`) and the type
of the component it names, before the subscripts (`Real[3]` of `b`). A part of rolled components (`T_COMPONENTS`)
subscripted by one literal index is made the member it names (`cylinder3`, `T_MEMBER`), without subscripts.
"""
struct CrefPart <: Node
  name::Symbol
  subscripts::Vector{Subscript}
  ty::ModelicaType
  function CrefPart(name::Symbol, subscripts::Vector{Subscript}, ty::ModelicaType)
    ty isa T_MEMBER && !isempty(subscripts) && throw(ArgumentError("the member $(name) subscripted"))
    if ty isa T_COMPONENTS && length(subscripts) == 1
      local k::Union{Nothing, Int} = literalIndex(subscripts[1])
      k === nothing || return new(ty.members[k], Subscript[], T_MEMBER(name, ty, k))
    end
    return new(name, subscripts, ty)
  end
end

"""
    ComponentRef(parts)
    ComponentRef(name)

A reference to a variable, `a.b[2].c`: its parts, the outermost first, and its flat `name`,
the parts joined with their subscripts (`x[1,2]`, `E.one` for an enumeration literal, an
expression as written: `x[i]`). A variable's name is the flat name of its reference (a
scalarized array's element `x[2]` is a variable of its own); a reference `x[i]` to an array
variable `x` is the variable subscripted (`variableName`).

Two references are equal when their names are: the parts are for the passes that rewrite
subscripts (an algorithm's loop over a scalarized array reads `x[i]`, then `x[2]`).
`ComponentRef(name)` is a reference of one part (a name without structure: an auxiliary variable the backend makes);
a reference with structure is built from its parts (`derivativeCref`, `withField`, `appendSubscripts`).
"""
struct ComponentRef <: Node
  parts::Vector{CrefPart}
  name::Symbol
  ComponentRef(parts::Vector{CrefPart}) = new(parts, flatName(parts))
end

ComponentRef(name::Symbol, ty::ModelicaType = T_UNKNOWN()) = ComponentRef(CrefPart[CrefPart(name, Subscript[], ty)])

Base.:(==)(a::ComponentRef, b::ComponentRef)::Bool = a.name === b.name
Base.isequal(a::ComponentRef, b::ComponentRef)::Bool = a.name === b.name
Base.hash(c::ComponentRef, h::UInt)::UInt = hash(c.name, h)

"Whether the part names a member of rolled components (`T_MEMBER`)."
isMember(p::CrefPart)::Bool = isMember(p.ty)
isMember(::T_MEMBER)::Bool = true
isMember(::ModelicaType)::Bool = false

"Whether a part's type is of rolled components: a group's (`T_COMPONENTS`) or a member's (`T_MEMBER`)."
isRolled(::Union{T_COMPONENTS, T_MEMBER})::Bool = true
isRolled(::ModelicaType)::Bool = false

"""
    partSubscripts(p) -> Vector{Subscript}

The subscripts of the part `p` in its array's view: its own; a member's (`T_MEMBER`) its index in its group
(`[3]` of `cylinder3`). The references taken apart into an array and the element's subscripts read these
(`subscripts`, `hasSubscripts`, `appendSubscripts`).
"""
partSubscripts(p::CrefPart)::Vector{Subscript} = partSubscripts(p, p.ty)
partSubscripts(p::CrefPart, ::ModelicaType)::Vector{Subscript} = p.subscripts
partSubscripts(::CrefPart, t::T_MEMBER)::Vector{Subscript} = Subscript[INDEX(INTEGER(t.index))]

"Whether the part is subscripted in its array's view (`partSubscripts`): a member is, by its index in its group."
isSubscripted(p::CrefPart)::Bool = !isempty(p.subscripts) || isMember(p)

"The name of the array the part `p` is of in its array's view: its own; a member's (`T_MEMBER`) its group's."
arrayName(p::CrefPart)::Symbol = arrayName(p, p.ty)
arrayName(p::CrefPart, ::ModelicaType)::Symbol = p.name
arrayName(::CrefPart, t::T_MEMBER)::Symbol = t.group

"The part `p` without its subscripts: of a member (`T_MEMBER`) its group's part (`cylinder1|...|cylinder6` of `cylinder3`)."
unsubscriptedPart(p::CrefPart)::CrefPart = unsubscriptedPart(p, p.ty)
unsubscriptedPart(p::CrefPart, ::ModelicaType)::CrefPart = CrefPart(p.name, Subscript[], p.ty)
unsubscriptedPart(::CrefPart, t::T_MEMBER)::CrefPart = CrefPart(t.group, Subscript[], t.components)

"The part `p` with `subscripts` in place of its own: of a member (`T_MEMBER`) its group's part subscripted (`unsubscriptedPart`)."
function withSubscripts(p::CrefPart, subscripts::Vector{Subscript})::CrefPart
  local base::CrefPart = unsubscriptedPart(p)
  return CrefPart(base.name, subscripts, base.ty)
end

"The subscripts of the last part: those of an array variable's reference (`partSubscripts`)."
subscripts(c::ComponentRef)::Vector{Subscript} = partSubscripts(c.parts[end])

"Whether `c` has a subscript in any part (`isSubscripted`)."
hasSubscripts(c::ComponentRef)::Bool = any(isSubscripted, c.parts)

"The name of the variable `c` references: its own, or without the last part's subscripts."
function variableName(c::ComponentRef, isVariable::F)::Symbol where {F}
  isVariable(c.name) && return c.name
  isSubscripted(c.parts[end]) || return c.name
  return withoutLastSubscripts(c).name
end

"Subscript by an index expression: `x[i]`."
struct INDEX <: Subscript
  exp::Expression
end

"Subscript by an array of indices or a range: `x[2:3]`, `x[{1, 3}]`."
struct SLICE <: Subscript
  exp::Expression
end

"The whole dimension: `x[:]`."
struct WHOLE <: Subscript end

#= ==================================================================================== =#
#= Expressions                                                                          =#
#= ==================================================================================== =#

"""
Arithmetic, logical and relational operators (NF's Operator.Op); the `_EW` ones are
element-wise, on operands of equal dimensions.
"""
@enum Op begin
  ADD; SUB; MUL; DIV; POW
  ADD_EW; SUB_EW; MUL_EW; DIV_EW; POW_EW
  ADD_SCALAR_ARRAY; ADD_ARRAY_SCALAR; SUB_SCALAR_ARRAY; SUB_ARRAY_SCALAR
  MUL_SCALAR_ARRAY; MUL_ARRAY_SCALAR; MUL_VECTOR_MATRIX; MUL_MATRIX_VECTOR
  SCALAR_PRODUCT; MATRIX_PRODUCT
  DIV_SCALAR_ARRAY; DIV_ARRAY_SCALAR; POW_SCALAR_ARRAY; POW_ARRAY_SCALAR; POW_MATRIX
  UMINUS
  AND; OR; NOT
  LESS; LESSEQ; GREATER; GREATEREQ; EQUAL; NEQUAL
end

"An `Integer` literal."
struct INTEGER <: Expression
  value::Int
end

"A `Real` literal."
struct REAL <: Expression
  value::Float64
end

"A `Boolean` literal."
struct BOOLEAN <: Expression
  value::Bool
end

"A `String` literal."
struct STRING <: Expression
  value::String
end

"An enumeration literal: its type, its name and its index (1-based)."
struct ENUM_LITERAL <: Expression
  ty::T_ENUMERATION
  name::Symbol
  index::Int
end

"A clock constructor: `Clock(...)` (MLS 16.3)."
struct CLOCK <: Expression
  kind::ClockKind
end

"A reference to a variable, of type `ty`."
struct CREF <: Expression
  cref::ComponentRef
  ty::ModelicaType
end

"The discarded output in a tuple assignment: `(a, _) = f(x)`."
struct WILD <: Expression end

"An array of `elements`, of type `ty`."
struct ARRAY <: Expression
  elements::Vector{Expression}
  ty::T_ARRAY
end

"A range `start:step:stop`; `step` is `nothing` for `start:stop`."
struct RANGE <: Expression
  start::Expression
  step::Union{Nothing, Expression}
  stop::Expression
  ty::T_ARRAY
end

"A tuple: the outputs of a call to a function with several outputs."
struct TUPLE <: Expression
  elements::Vector{Expression}
  ty::T_TUPLE
end

"A record value, its fields in the order of the record type's."
struct RECORD <: Expression
  elements::Vector{Expression}
  ty::T_RECORD
end

"""
    CallAttributes(builtin, impure, inline)

`builtin`: a Modelica built-in function or operator (`der`, `pre`, `sin`, `sum`, ...), named
by its plain name; otherwise a function of the model's `functions`. `impure`: the function is
impure (MLS 12.3). `inline`: the function has the annotation Inline = true.
"""
struct CallAttributes <: Node
  builtin::Bool
  impure::Bool
  inline::Bool
end

"The attributes of a call to a pure built-in function."
const BUILTIN_CALL = CallAttributes(true, false, false)

"""
The mark of a variable read by `sample(u, clock)` in a lowered clocked partition (a built-in call of one argument,
`\$sampled(u)`): the read takes u's left limit at the tick (MLS 16.5.1). The array code reads pre() of u
(`Passes.arrayCodeForm!`); the simulation code of the other routes reads u (`SimCode.simExp`: their sample
callbacks run before the instant's other events).
"""
const SAMPLED_READ = Symbol("\$sampled")
"The attributes of a call to a pure function of the model."
const FUNCTION_CALL = CallAttributes(false, false, false)

"A call `name(arguments...)` of type `ty` (`T_TUPLE` for several outputs)."
struct CALL <: Expression
  name::Symbol
  arguments::Vector{Expression}
  ty::ModelicaType
  attributes::CallAttributes
end

"""
    Iterator(name, range)

The iterator of a for-loop, an array constructor or a reduction: `name in range`.
"""
struct Iterator <: Node
  name::Symbol
  range::Expression
end

"An array constructor `{body for iterators}`."
struct ARRAY_CONSTRUCTOR <: Expression
  body::Expression
  iterators::Vector{Iterator}
  ty::T_ARRAY
end

"""
A reduction `reducer(body for iterators)`: `reducer` is `:sum`, `:product`, `:min` or `:max`.
"""
struct REDUCTION <: Expression
  reducer::Symbol
  body::Expression
  iterators::Vector{Iterator}
  ty::ModelicaType
end

"""
    PARTIAL_APPLICATION(name, arguments, argumentNames, inputs, ty)

`function name(argumentNames[i] = arguments[i], ...)`: a function value with some inputs
bound (MLS 12.4.2.1), of type `ty` (the inputs not bound); `inputs` are all the function's
inputs as declared, by name and type (where the bound ones are).
"""
struct PARTIAL_APPLICATION <: Expression
  name::Symbol
  arguments::Vector{Expression}
  argumentNames::Vector{Symbol}
  inputs::Vector{Pair{Symbol, ModelicaType}}
  ty::T_FUNCTION
end

"`size(exp)`, or `size(exp, dimension)`."
struct SIZE <: Expression
  exp::Expression
  dimension::Union{Nothing, Expression}
end

"`exp1 op exp2` for an arithmetic `op`, of type `ty`."
struct BINARY <: Expression
  exp1::Expression
  op::Op
  exp2::Expression
  ty::ModelicaType
end

"`op exp` for an arithmetic `op` (`UMINUS`), of type `ty`."
struct UNARY <: Expression
  op::Op
  exp::Expression
  ty::ModelicaType
end

"`exp1 op exp2` for `AND` and `OR`."
struct LBINARY <: Expression
  exp1::Expression
  op::Op
  exp2::Expression
end

"`not exp`."
struct LUNARY <: Expression
  op::Op
  exp::Expression
end

"""
    RELATION(exp1, op, exp2, index)

`exp1 op exp2` for a relational `op`. `index` numbers the relations that generate events
(zero crossings), from 1; 0 for one that does not (in `noEvent`, of discrete operands).
"""
struct RELATION <: Expression
  exp1::Expression
  op::Op
  exp2::Expression
  index::Int
end

"`if condition then thenExp else elseExp`, of type `ty`."
struct IF_EXPRESSION <: Expression
  condition::Expression
  thenExp::Expression
  elseExp::Expression
  ty::ModelicaType
end

"`exp` converted to type `ty` (`Integer` to `Real`)."
struct CAST <: Expression
  exp::Expression
  ty::ModelicaType
end

"`exp[subscripts]` for an expression that is not a component reference."
struct SUBSCRIPTED <: Expression
  exp::Expression
  subscripts::Vector{Subscript}
  ty::ModelicaType
end

"""
    TUPLE_ELEMENT(exp, index, ty)

Element `index` of the tuple a call `exp` returns: its position in the function's result as generated, a record
output's fields in place (`Passes.tupleAssignElements`: `(r, q) := f(x)` assigns `r.a`, `r.b`, `q` elements 1, 2, 3).
"""
struct TUPLE_ELEMENT <: Expression
  exp::Expression
  index::Int
  ty::ModelicaType
end

"Field `field` (number `index`) of the record `exp`."
struct RECORD_ELEMENT <: Expression
  exp::Expression
  index::Int
  field::Symbol
  ty::ModelicaType
end

#= Clocks (MLS 16.3) =#

"`Clock()`: a clock inferred from the clocks it is synchronized with."
struct INFERRED_CLOCK <: ClockKind end

"`Clock(intervalCounter, resolution)`: interval intervalCounter/resolution seconds."
struct INTEGER_CLOCK <: ClockKind
  intervalCounter::Expression
  resolution::Expression
end

"`Clock(interval)`: interval seconds."
struct REAL_CLOCK <: ClockKind
  interval::Expression
end

"`Clock(condition, startInterval)`: an event clock, ticking when `condition` becomes true."
struct BOOLEAN_CLOCK <: ClockKind
  condition::Expression
  startInterval::Expression
end

"`Clock(clock, solverMethod)`: `clock`, for discretizing a continuous-time partition."
struct SOLVER_CLOCK <: ClockKind
  clock::Expression
  solverMethod::Expression
end

#= ==================================================================================== =#
#= Statements: algorithms, function bodies and the bodies of when-equations             =#
#= ==================================================================================== =#

"`lhs := rhs`; `lhs` a component reference, a subscripted one or a `TUPLE` of them."
struct ASSIGNMENT <: Statement
  lhs::Expression
  rhs::Expression
  source::Source
end

"A condition and the statements executed when it holds."
struct StatementBranch <: Node
  condition::Expression
  body::Vector{Statement}
end

"""
    WhenBranch(triggers, atInitial, atTerminal, body)

A branch of a when-equation or a when-statement (MLS 8.3.5, 8.6): the conditions whose rising
edges fire it (`[c]` for `when c`, `[c1, c2]` for `when {c1, c2}`), whether it is also active
at the initialization (`when initial()`, `when {..., initial(), ...}`) and at the end of the
simulation (`terminal()`), and its statements. `when initial()` has no triggers.
"""
struct WhenBranch <: Node
  triggers::Vector{Expression}
  atInitial::Bool
  atTerminal::Bool
  body::Vector{Statement}
end

"`if ... elseif ... else ... end if`: the branches in order, then the else-statements."
struct IF_STATEMENT <: Statement
  branches::Vector{StatementBranch}
  elseBody::Vector{Statement}
  source::Source
end

"`for iterator loop body end for`."
struct FOR_STATEMENT <: Statement
  iterator::Iterator
  body::Vector{Statement}
  source::Source
end

"`while condition loop body end while`."
struct WHILE_STATEMENT <: Statement
  condition::Expression
  body::Vector{Statement}
  source::Source
end

"`when ... elsewhen ... end when` in an algorithm: the branches in order."
struct WHEN_STATEMENT <: Statement
  branches::Vector{WhenBranch}
  source::Source
end

"`assert(condition, message, level)`."
struct ASSERT <: Statement
  condition::Expression
  message::Expression
  level::Expression
  source::Source
end

"`terminate(message)`."
struct TERMINATE <: Statement
  message::Expression
  source::Source
end

"`reinit(state, value)`."
struct REINIT <: Statement
  state::ComponentRef
  value::Expression
  source::Source
end

"A call without outputs as a statement: `print(...)`, an external function's side effect."
struct NORETCALL <: Statement
  call::Expression
  source::Source
end

"`return`."
struct RETURN <: Statement
  source::Source
end

"`break`."
struct BREAK <: Statement
  source::Source
end

"""
    RECOMPILATION(component, newValue)

OMJL's structural change at an event: the model is translated again with the parameter
`component` set to `newValue`.
"""
struct RECOMPILATION <: Statement
  component::ComponentRef
  newValue::Expression
end

"""
    AGENTIC_RECOMPILATION(components, prompt, initialEquations)

OMJL's structural change at an event decided by an agent: the components it may change, the
prompt and the initial equations for the new model.
"""
struct AGENTIC_RECOMPILATION <: Statement
  components::Vector{ComponentRef}
  prompt::Union{Nothing, String}
  initialEquations::Union{Nothing, String}
end

"""
    TRANSITION(to)

OMJL's explicit structural transition (`structuralTransition(from, to, condition)`) as the body of a structural
when-equation of its mode `from` (`Passes.modeModels`): the switch to the mode `to` at the event.
"""
struct TRANSITION <: Statement
  to::String
end

#= ==================================================================================== =#
#= Equations                                                                            =#
#= ==================================================================================== =#

"""
When an equation is evaluated (NB's EquationKind): in the continuous-time system
(`EQ_CONTINUOUS`), at events only, its unknowns discrete-time (`EQ_DISCRETE`), at the ticks
of a clock (`EQ_CLOCKED`); `EQ_UNKNOWN` before classification.
"""
@enum EquationKind EQ_CONTINUOUS EQ_DISCRETE EQ_CLOCKED EQ_UNKNOWN

"""
    EquationAttributes(kind, differentiated, derivative, derivativeLink)

`kind`: when the equation is evaluated. `differentiated`: the equation is the time
derivative of another (made by index reduction). `derivative`: the equation's time
derivative, once index reduction differentiated it; `nothing` before. `derivativeLink`: the
equation links a selected state's derivative to the derivative variable the differentiated
equations read (index reduction's `\$STATEDER.x = \$DER.x`): the state's differential row.
"""
struct EquationAttributes
  kind::EquationKind
  differentiated::Bool
  derivative::Union{Nothing, Equation}
  derivativeLink::Bool
end

"The attributes of an equation before classification."
const DEFAULT_ATTRIBUTES = EquationAttributes(EQ_UNKNOWN, false, nothing, false)

"The attributes of a state's derivative link (`derivativeLink`) before classification."
const DERIVATIVE_LINK_ATTRIBUTES = EquationAttributes(EQ_UNKNOWN, false, nothing, true)

"`lhs = rhs` of scalar type `ty`."
mutable struct SCALAR_EQUATION <: Equation
  lhs::Expression
  rhs::Expression
  ty::ModelicaType
  source::Source
  attributes::EquationAttributes
end

"`lhs = rhs` of array type `ty`."
mutable struct ARRAY_EQUATION <: Equation
  lhs::Expression
  rhs::Expression
  ty::T_ARRAY
  source::Source
  attributes::EquationAttributes
end

"`lhs = rhs` of record type `ty`: `size` equations, one per field (a record or array field counts one)."
mutable struct RECORD_EQUATION <: Equation
  lhs::Expression
  rhs::Expression
  ty::ModelicaType
  size::Int
  source::Source
  attributes::EquationAttributes
end

"""
    ALGORITHM(statements, outputs, source, attributes)

An algorithm section: its statements and the variables it assigns (its unknowns, MLS 11.1.2).
"""
mutable struct ALGORITHM <: Equation
  statements::Vector{Statement}
  outputs::Vector{ComponentRef}
  source::Source
  attributes::EquationAttributes
end

"A condition and the equations that hold when it holds."
struct EquationBranch
  condition::Expression
  equations::Vector{Equation}
end

"`if ... elseif ... else ... end if` equations: the branches in order, then the else-equations."
mutable struct IF_EQUATION <: Equation
  branches::Vector{EquationBranch}
  elseEquations::Vector{Equation}
  source::Source
  attributes::EquationAttributes
end

"`for iterator loop body end for` equations."
mutable struct FOR_EQUATION <: Equation
  iterator::Iterator
  body::Vector{Equation}
  source::Source
  attributes::EquationAttributes
end

"""
A when-equation's role: a regular one; an initial one the passes made: an initial algorithm
section or an algorithm's `when initial()` body (`INITIAL_SECTION`: the initialization's first
pass runs them, before the system is solved), the initial arm of a lifted algorithm or discrete
cluster (`INITIAL_WHEN`); the initialization runs both before the model's own `when initial()`
equations; OMJL's structural transition (its body changes the model's structure:
`recompilation`, `agentic_recompilation`).
"""
@enum WhenKind REGULAR_WHEN INITIAL_WHEN INITIAL_SECTION STRUCTURAL_WHEN

"""
    WHEN_EQUATION(branches, kind, source, attributes)

`when ... elsewhen ... end when`: the branches in order, each with its triggers and the
statements (assignments, `reinit`, `assert`, `terminate`, calls) executed at its events.
"""
mutable struct WHEN_EQUATION <: Equation
  branches::Vector{WhenBranch}
  kind::WhenKind
  source::Source
  attributes::EquationAttributes
end

"`assert(condition, message, level)` in an equation section."
mutable struct ASSERT_EQUATION <: Equation
  condition::Expression
  message::Expression
  level::Expression
  source::Source
end

#= ==================================================================================== =#
#= Variables                                                                            =#
#= ==================================================================================== =#

"`StateSelect` (MLS 4.8.8.1)."
@enum StateSelect NEVER AVOID DEFAULT PREFER ALWAYS

"The causality of a top-level variable."
@enum Direction NO_DIRECTION INPUT OUTPUT

"The connector prefix of a variable."
@enum ConnectorKind NOT_CONNECTOR POTENTIAL FLOW STREAM

"A continuous-time variable that is not differentiated."
struct ALGEBRAIC <: VariableKind end

"""
    STATE(index, derivative, natural)

A differentiated variable. `index`: how often it is differentiated. `derivative`: the
variable holding its derivative, once the backend introduces it. `natural`: it is a state
because it is differentiated, not forced by StateSelect.
"""
struct STATE <: VariableKind
  index::Int
  derivative::Union{Nothing, Symbol}
  natural::Bool
end

"The derivative `der(state)` as a variable of its own."
struct STATE_DER <: VariableKind
  state::Symbol
end

"""
    ALGEBRAIC_DER(state)

The derivative of `state` as an algebraic unknown: index reduction's derivative variable `\$DER.x` of a selected
state, which the link `\$STATEDER.x = \$DER.x` (`STATE_DER`, the state's derivative) made algebraic. Algebraic for
every pass that asks for an algebraic variable.
"""
struct ALGEBRAIC_DER <: VariableKind
  state::Symbol
end

"A state or an algebraic variable (`ALGEBRAIC_DER` included): a continuous variable other than a state derivative."
const StateOrAlgebraic = Union{STATE, ALGEBRAIC, ALGEBRAIC_DER}

"A continuous-time variable of the continuous system: a state, a state derivative or an algebraic variable."
const ContinuousKind = Union{STATE, STATE_DER, ALGEBRAIC, ALGEBRAIC_DER}

"A state derivative that index reduction made algebraic: the derivative of `dummyState`."
struct DUMMY_DER <: VariableKind
  dummyState::Symbol
end

"A state that index reduction made algebraic; `dummyDerivative` is its derivative."
struct DUMMY_STATE <: VariableKind
  dummyDerivative::Symbol
end

"A discrete-time variable: it changes at events only."
struct DISCRETE <: VariableKind end

"""
    CLOCKED_STATE(previous, isStartFixed)

A variable of a clocked partition whose `previous` value is used (MLS 16.4): `previous`
names the variable holding it.
"""
struct CLOCKED_STATE <: VariableKind
  previous::Symbol
  isStartFixed::Bool
end

"A variable of type Clock."
struct CLOCK_VARIABLE <: VariableKind end

"""
    PARAMETER(structural = false)

A parameter; `structural`: the frontend evaluated it for the model's structure (an array size, a folded if-equation's
condition: its STRUCTURAL_PARAMETER), so the generated code holds its translated value.
"""
struct PARAMETER <: VariableKind
  structural::Bool
end

PARAMETER() = PARAMETER(false)

"Printed as its constructor call, `PARAMETER()` for one not structural (as before the flag: generated code texts)."
Base.show(io::IO, p::PARAMETER) = print(io, typeof(p), p.structural ? "(true)" : "()")

"A constant."
struct CONSTANT <: VariableKind end

"An external object (MLS 12.9.7), of the class `className`."
struct EXTERNAL_OBJECT <: VariableKind
  className::Symbol
end

"""
    VariableAttributes(start, fixed, nominal, min, max, unit, displayUnit, quantity, stateSelect)

The built-in attributes of a variable (MLS 4.8): an expression for each one given,
`nothing` for one not.
"""
struct VariableAttributes <: Node
  start::Union{Nothing, Expression}
  fixed::Union{Nothing, Expression}
  nominal::Union{Nothing, Expression}
  min::Union{Nothing, Expression}
  max::Union{Nothing, Expression}
  unit::Union{Nothing, Expression}
  displayUnit::Union{Nothing, Expression}
  quantity::Union{Nothing, Expression}
  stateSelect::Union{Nothing, StateSelect}
end

"No attributes given."
const NO_ATTRIBUTES = VariableAttributes(nothing, nothing, nothing, nothing, nothing, nothing,
                                         nothing, nothing, nothing)

"""
    Variable(cref, ty, kind, binding, attributes, direction, isProtected, connector, source, origin)

A variable of the model: its reference (its parts, each with its subscripts and type, as the
flat model names it) and its flat name `name` (`cref.name`, by which it is looked up). Mutable:
the passes change a variable's kind, binding or attributes in place, and every reference to it
sees the change. `origin`: `:model` for one of the flat model, else the pass that introduced it
(NB's auxiliaries: `\$DER.x`, a when-condition's variable, an if-expression's temporary).
"""
mutable struct Variable
  const cref::ComponentRef
  const name::Symbol
  ty::ModelicaType
  kind::VariableKind
  binding::Union{Nothing, Expression}
  attributes::VariableAttributes
  direction::Direction
  isProtected::Bool
  connector::ConnectorKind
  source::Source
  const origin::Symbol
  Variable(cref::ComponentRef, ty::ModelicaType, kind::VariableKind, binding::Union{Nothing, Expression},
           attributes::VariableAttributes, direction::Direction, isProtected::Bool, connector::ConnectorKind,
           source::Source, origin::Symbol) =
    new(cref, cref.name, ty, kind, binding, attributes, direction, isProtected, connector, source, origin)
end

"A variable the backend makes, of one part `name`."
Variable(name::Symbol, ty::ModelicaType, kind::VariableKind, binding::Union{Nothing, Expression},
         attributes::VariableAttributes, direction::Direction, isProtected::Bool, connector::ConnectorKind,
         source::Source, origin::Symbol) =
  Variable(ComponentRef(name, ty), ty, kind, binding, attributes, direction, isProtected, connector, source, origin)

"""
    VariableSet()

Variables in order, looked up by name (NB's VariablePointers).
"""
struct VariableSet
  index::Dict{Symbol, Int}
  variables::Vector{Variable}
end

VariableSet() = VariableSet(Dict{Symbol, Int}(), Variable[])

function VariableSet(variables::Vector{Variable})
  local set = VariableSet()
  for v in variables
    push!(set, v)
  end
  return set
end

Base.length(set::VariableSet)::Int = length(set.variables)
Base.isempty(set::VariableSet)::Bool = isempty(set.variables)
Base.iterate(set::VariableSet) = iterate(set.variables)
Base.iterate(set::VariableSet, state::Int) = iterate(set.variables, state)
Base.eltype(::Type{VariableSet}) = Variable
Base.haskey(set::VariableSet, name::Symbol)::Bool = haskey(set.index, name)
Base.getindex(set::VariableSet, name::Symbol)::Variable = set.variables[set.index[name]]

function Base.get(set::VariableSet, name::Symbol, default::Nothing)::Union{Nothing, Variable}
  local i = get(set.index, name, 0)
  return i == 0 ? default : set.variables[i]
end

"Add `v`; a variable of the same name must not be in `set`."
function Base.push!(set::VariableSet, v::Variable)::VariableSet
  haskey(set.index, v.name) && error("OMJLIR: variable $(v.name) is already in the set")
  push!(set.variables, v)
  set.index[v.name] = length(set.variables)
  return set
end

"Room for `n` variables (a set filled one by one grows its table and its vector again and again)."
function Base.sizehint!(set::VariableSet, n::Int)::VariableSet
  sizehint!(set.index, n)
  sizehint!(set.variables, n)
  return set
end

"Remove all the variables."
function Base.empty!(set::VariableSet)::VariableSet
  empty!(set.variables)
  empty!(set.index)
  return set
end

"Keep the variables for which `f` holds, in their order."
function Base.filter!(f::F, set::VariableSet)::VariableSet where {F}
  filter!(f, set.variables)
  empty!(set.index)
  for (i, v) in enumerate(set.variables)
    set.index[v.name] = i
  end
  return set
end

isState(v::Variable)::Bool = v.kind isa STATE
isParameter(v::Variable)::Bool = v.kind isa PARAMETER
isConstant(v::Variable)::Bool = v.kind isa CONSTANT
isDiscrete(v::Variable)::Bool = v.kind isa DISCRETE || v.kind isa CLOCKED_STATE

"A variable whose value is not computed from the equations: a parameter or a constant."
isKnown(v::Variable)::Bool = v.kind isa PARAMETER || v.kind isa CONSTANT

"The reference of the derivative variable of the variable `c` names: a part `\$DER` (T_DER) before `c`'s parts."
derivativeCref(c::ComponentRef)::ComponentRef = withOperator(CrefPart(Symbol("\$DER"), Subscript[], T_DER()), c)

"The reference of a selected state's own derivative (index reduction's link): a part `\$STATEDER` (T_STATEDER) before the state's parts."
stateDerivativeCref(c::ComponentRef)::ComponentRef = withOperator(CrefPart(Symbol("\$STATEDER"), Subscript[], T_STATEDER()), c)

"The reference of an auxiliary variable for `der(c)` (`der.x`, `T_DERAUX`): a part `der` before `c`'s parts."
auxiliaryDerivativeCref(c::ComponentRef)::ComponentRef = withOperator(CrefPart(:der, Subscript[], T_DERAUX()), c)

"Whether `c` is a derivative's reference (`\$DER.x`, `\$STATEDER.x`): its first part of type T_DER or T_STATEDER."
isDerivativeCref(c::ComponentRef)::Bool = c.parts[1].ty isa Union{T_DER, T_STATEDER}

"The reference a derivative's reference is of (`x` of `\$DER.x`, `\$DER.x` of `\$DER.\$DER.x`); `nothing` for another."
operand(c::ComponentRef)::Union{Nothing, ComponentRef} = isDerivativeCref(c) ? ComponentRef(c.parts[2:end]) : nothing

#= ==================================================================================== =#
#= References built from references                                                     =#
#= ==================================================================================== =#

"The operator part `op` (`\$DER`, `\$STATEDER`) before the parts of `c`."
withOperator(op::CrefPart, c::ComponentRef)::ComponentRef = ComponentRef(CrefPart[op; c.parts])

"The position of the first part of `c` after its derivative parts (2 of `\$DER.x`, 3 of `\$DER.\$DER.x`, 1 of `x`)."
function operandStart(c::ComponentRef)::Int
  local k::Int = 1
  while k < length(c.parts) && c.parts[k].ty isa Union{T_DER, T_STATEDER}
    k += 1
  end
  return k
end

"`base` under the derivative parts of `like` (`\$DER.b` of `\$DER.a` and `b`; `base` itself if `like` has none)."
withOperatorsOf(like::ComponentRef, base::ComponentRef)::ComponentRef =
  ComponentRef(CrefPart[like.parts[1:operandStart(like) - 1]; base.parts])

"""
`c` with the subscripts of its last part replaced by `subscripts` (`x[2]` of `x[1]`): an element of an array variable
or of a derivative array (`\$DER.c.T[i]` of `der(c[i].T)`: the subscripts on its last part); a member's on its group's
part (`unsubscriptedPart`).
"""
withLastSubscripts(c::ComponentRef, subscripts::Vector{Subscript})::ComponentRef =
  ComponentRef(CrefPart[(@view c.parts[1:end - 1]); withSubscripts(c.parts[end], subscripts)])

"`c` with `subscripts` after its last part's own (`x[1]` of `x`, `x[1,2]` of `x[1]`; `partSubscripts`)."
appendSubscripts(c::ComponentRef, subscripts::Vector{Subscript})::ComponentRef =
  withLastSubscripts(c, Subscript[partSubscripts(c.parts[end]); subscripts])

"`c` without its last part's subscripts (`a[1].x` of `a[1].x[2]`)."
withoutLastSubscripts(c::ComponentRef)::ComponentRef = withLastSubscripts(c, Subscript[])

"""
    crefsOverlap(a, b)

Whether the references `a` and `b` name the same variable or one a part of the other (`buf` and
`buf[2]`, `r` and `r.x`, a row `m[1]` and its element `m[1,2]`), by their parts: the shorter's are the
longer's first ones (`samePart`), its last part of the longer's name, one of the two not subscripted or
its subscripts the other's first ones; of another name a member of the rolled array the other names whole
(`isMemberOf`: `ifEq_tmp2` and `ifEq_tmp1|ifEq_tmp2`).
"""
function crefsOverlap(a::ComponentRef, b::ComponentRef)::Bool
  local (short::ComponentRef, long::ComponentRef) = length(a.parts) <= length(b.parts) ? (a, b) : (b, a)
  local n::Int = length(short.parts)
  for k in 1:n - 1
    samePart(short.parts[k], long.parts[k]) || return false
  end
  local (s::CrefPart, l::CrefPart) = (short.parts[n], long.parts[n])
  s.name === l.name || return isMemberOf(s, l) || isMemberOf(l, s)
  (isempty(s.subscripts) || isempty(l.subscripts)) && return true
  sliceInner(s) == sliceInner(l) || return false
  return sameSubscripts(s.subscripts, l.subscripts, min(length(s.subscripts), length(l.subscripts)))
end

"Whether the part `m` is a member (`T_MEMBER`) of the rolled array the part `g` names whole."
isMemberOf(m::CrefPart, g::CrefPart)::Bool = isMemberOf(m.ty, g)
isMemberOf(t::T_MEMBER, g::CrefPart)::Bool = t.group === g.name && isempty(g.subscripts)
isMemberOf(::ModelicaType, ::CrefPart)::Bool = false

"""
    samePart(p, q)

Whether the parts `p` and `q` print alike in a flat name (`flatName`): the same name, slice and subscripts; literal
subscripts compared by value, without printing.
"""
function samePart(p::CrefPart, q::CrefPart)::Bool
  p.name === q.name && sliceInner(p) == sliceInner(q) && length(p.subscripts) == length(q.subscripts) || return false
  return sameSubscripts(p.subscripts, q.subscripts, length(p.subscripts))
end

"A slice's inner subscripts (`T_SLICE`); `nothing` for another part."
sliceInner(p::CrefPart)::Union{Nothing, Vector{Int}} = p.ty isa T_SLICE ? (p.ty::T_SLICE).inner : nothing

"Whether the first `n` subscripts of `a` and `b` print alike: literal Integer and Boolean indices by value, another by its printed form."
function sameSubscripts(a::Vector{Subscript}, b::Vector{Subscript}, n::Int)::Bool
  for k in 1:n
    local (s::Subscript, t::Subscript) = (a[k], b[k])
    local (x::Union{Nothing, Expression}, y::Union{Nothing, Expression}) = (s isa INDEX ? s.exp : nothing, t isa INDEX ? t.exp : nothing)
    if x isa INTEGER && y isa INTEGER
      x.value == y.value || return false
    elseif x isa BOOLEAN && y isa BOOLEAN
      x.value == y.value || return false
    else
      sprint(_printSubscriptInName, s) == sprint(_printSubscriptInName, t) || return false
    end
  end
  return true
end

"The element `index` (literal Integer indices) of the array reference `c`: `c` with them after its last part's subscripts (`x[1,2]` of `x`)."
elementCref(c::ComponentRef, index::Vector{Int})::ComponentRef = appendSubscripts(c, Subscript[INDEX(INTEGER(k)) for k in index])

"""
`c` without the subscripts of its parts (`a.x` of `a[1].x[2]`; a slice's part keeps its inner ones, `T_SLICE`; a
member's part is its group's, `unsubscriptedPart`).
"""
withoutSubscripts(c::ComponentRef)::ComponentRef = ComponentRef(CrefPart[unsubscriptedPart(p) for p in c.parts])

"The field `name`, of type `ty`, of the record reference `c` (`r.f`)."
withField(c::ComponentRef, name::Symbol, ty::ModelicaType)::ComponentRef = ComponentRef(CrefPart[c.parts; CrefPart(name, Subscript[], ty)])

"""
    upToFirstSubscripted(c) -> ComponentRef

`c` up to its first part with subscripts, without them (`x` of `x[1,2]`, `c` of `c[2].T`): the array an element is of,
as the scalarized model names its elements. A rolled component's member (`T_MEMBER`) is a name. `c` itself where
no part has subscripts.
"""
function upToFirstSubscripted(c::ComponentRef)::ComponentRef
  for (k::Int, p::CrefPart) in enumerate(c.parts)
    isempty(p.subscripts) && continue
    return ComponentRef(CrefPart[c.parts[1:k - 1]; CrefPart(p.name, Subscript[], p.ty)])
  end
  return c
end

"""
The value of a literal subscript: an Integer's (`x[2]`: 2), an enumeration literal's position in its type
(`map[Logic.'U']` of an array over the enumeration: 1); `nothing` for another.
"""
function literalIndex(s::Subscript)::Union{Nothing, Int}
  s isa INDEX || return nothing
  local e::Expression = s.exp
  e isa INTEGER && return e.value
  return e isa ENUM_LITERAL ? e.index : nothing
end

"Whether `s` is a literal index: an Integer's or an enumeration literal (`x[2]`, `x[E.b]`; `literalIndex` for its Integer value)."
isLiteralSubscript(s::Subscript)::Bool = s isa INDEX && s.exp isa Union{INTEGER, ENUM_LITERAL}

"The literal Integer indices of `subscripts` (`literalIndex`); `nothing` if one is not."
function literalIndices(subscripts::Vector{Subscript})::Union{Nothing, Vector{Int}}
  local out::Vector{Int} = Vector{Int}(undef, length(subscripts))
  for (k::Int, s::Subscript) in enumerate(subscripts)
    local i::Union{Nothing, Int} = literalIndex(s)
    i === nothing && return nothing
    out[k] = i
  end
  return out
end

"""
    mapKindNames(f, kind) -> VariableKind

`kind` with each variable it names (a state's derivative, a derivative's state, a dummy's counterpart, a clocked
state's previous value) as `f` of it; a kind that names none as it is. The passes that split, roll or lower variables
rename what their kinds name by it.
"""
mapKindNames(f::F, k::STATE) where {F} = STATE(k.index, k.derivative === nothing ? nothing : f(k.derivative), k.natural)::VariableKind
mapKindNames(f::F, k::STATE_DER) where {F} = STATE_DER(f(k.state))::VariableKind
mapKindNames(f::F, k::ALGEBRAIC_DER) where {F} = ALGEBRAIC_DER(f(k.state))::VariableKind
mapKindNames(f::F, k::DUMMY_DER) where {F} = DUMMY_DER(f(k.dummyState))::VariableKind
mapKindNames(f::F, k::DUMMY_STATE) where {F} = DUMMY_STATE(f(k.dummyDerivative))::VariableKind
mapKindNames(f::F, k::CLOCKED_STATE) where {F} = CLOCKED_STATE(f(k.previous), k.isStartFixed)::VariableKind
mapKindNames(::F, k::VariableKind) where {F} = k

"The derivative variable of the state `state` in `set`; `nothing` before it is introduced."
function derivativeOf(set::VariableSet, state::Symbol)::Union{Nothing, Variable}
  local k = set[state].kind
  k isa STATE && k.derivative !== nothing || return nothing
  return set[k.derivative]
end

#= ==================================================================================== =#
#= Functions                                                                            =#
#= ==================================================================================== =#

"""
    ExternalDeclaration(name, language, arguments, output, annotation)

The external clause of a function (MLS 12.9): the external function's name and language
(`"C"`, `"FORTRAN 77"`), its arguments (in the function's variables), the variable receiving
its result (`nothing` for a void function), and the clause's annotation (`Include`,
`IncludeDirectory`, `Library`, ... as written, MLS 12.9.4; empty for none).
"""
struct ExternalDeclaration <: Node
  name::String
  language::String
  arguments::Vector{Expression}
  output::Union{Nothing, ComponentRef}
  annotation::String
end

"""
    FunctionVariable(name, ty, binding, fieldBindings)
    FunctionVariable(cref, ty, binding, fieldBindings)

An input, output or protected variable of a function: its name, its type (an array's
dimensions may be expressions of the inputs, `size(u, 1)`), its binding (an input's or
output's default, a protected variable's value), and for one of a record type the bindings
of its fields as the instance has them (its modifiers, the record's defaults; one reading
another field reads the variable's own: `w.a`); its reference, the name its flat name: a
declared variable's of one part, a flattened record's field's the record's and the field's
parts (`r.a`; an array of records' `u.re`, SimCode's lowerFunctions).
"""
struct FunctionVariable <: Node
  name::Symbol
  ty::ModelicaType
  binding::Union{Nothing, Expression}
  fieldBindings::Vector{Pair{Symbol, Expression}}
  cref::ComponentRef
  function FunctionVariable(name::Symbol, ty::ModelicaType, binding::Union{Nothing, Expression},
                            fieldBindings::Vector{Pair{Symbol, Expression}}, cref::ComponentRef)
    name === cref.name || error("FunctionVariable $(name): its reference names $(cref.name)")
    return new(name, ty, binding, fieldBindings, cref)
  end
end

FunctionVariable(name::Symbol, ty::ModelicaType, binding::Union{Nothing, Expression}, fieldBindings::Vector{Pair{Symbol, Expression}}) =
  FunctionVariable(name, ty, binding, fieldBindings, ComponentRef(name, ty))
FunctionVariable(cref::ComponentRef, ty::ModelicaType, binding::Union{Nothing, Expression}, fieldBindings::Vector{Pair{Symbol, Expression}}) =
  FunctionVariable(cref.name, ty, binding, fieldBindings, cref)

"""
    FunctionDerivative(derivative, order, excludedInputs[, zeroInputs])

An annotation derivative (MLS 12.7.1): the function computing the derivative of order
`order`, the inputs (by position) zeroDerivative or noDerivative exclude (the derivative
function has no derivative input for them), and of these the zeroDerivative ones (the
annotation holds only where they are constant; a partial by one is not 0).
"""
struct FunctionDerivative <: Node
  derivative::Symbol
  order::Int
  excludedInputs::Vector{Int}
  zeroInputs::Vector{Int}
end

FunctionDerivative(derivative::Symbol, order::Int, excludedInputs::Vector{Int}) =
  FunctionDerivative(derivative, order, excludedInputs, Int[])

"""
    FunctionInverse(input, inverse, arguments)

An annotation inverse (MLS 12.8) of a function `y = f(u1, ..., un)`: its `input`-th input is
`inverse(a1, ..., am)`, each argument an input of `f` by position or its output (`0`):
`inverse(u1 = g(y, u2))` is `(1, :g, [0, 2])`.
"""
struct FunctionInverse
  input::Int
  inverse::Symbol
  arguments::Vector{Int}
end

"""
    ModelicaFunction(name, inputs, outputs, locals, body, external, derivatives, impure,
                     inline, source[, inverses])

A function the model calls: its inputs, outputs and protected variables in declaration
order, its algorithm (empty for an external function), its external clause, its derivative
annotations, its prefixes (`inline`: Inline = true) and its inverse annotations (none by
default).
"""
struct ModelicaFunction
  name::Symbol
  inputs::Vector{FunctionVariable}
  outputs::Vector{FunctionVariable}
  locals::Vector{FunctionVariable}
  body::Vector{Statement}
  external::Union{Nothing, ExternalDeclaration}
  derivatives::Vector{FunctionDerivative}
  impure::Bool
  inline::Bool
  source::Source
  inverses::Vector{FunctionInverse}
end

ModelicaFunction(name::Symbol, inputs::Vector{FunctionVariable}, outputs::Vector{FunctionVariable},
                 locals::Vector{FunctionVariable}, body::Vector{Statement}, external::Union{Nothing, ExternalDeclaration},
                 derivatives::Vector{FunctionDerivative}, impure::Bool, inline::Bool, source::Source) =
  ModelicaFunction(name, inputs, outputs, locals, body, external, derivatives, impure, inline, source, FunctionInverse[])

#= ==================================================================================== =#
#= Partitions and the model                                                             =#
#= ==================================================================================== =#

"Evaluated in continuous time and at events."
struct CONTINUOUS_PARTITION <: Association end

"""
    SubClock(factor, shift, solverMethod)

A clock derived from a base clock (MLS 16.5.2): ticks at the base clock's ticks multiplied
by `factor` and shifted by `shift` (in base intervals); `solverMethod` for a solver clock.
"""
struct SubClock <: Node
  factor::Rational{Int}
  shift::Rational{Int}
  solverMethod::Union{Nothing, String}
end

"Evaluated at the ticks of the sub-clock `subClock` of base clock `baseClock`."
struct CLOCKED_PARTITION <: Association
  baseClock::Int
  subClock::SubClock
end

"""
    Adjacency(equationUnknowns, unknownEquations)

The structure of a partition: `equationUnknowns[i]`, the unknowns (indices into the
partition's `unknowns`) occurring in equation `i`; `unknownEquations[j]`, the equations
unknown `j` occurs in.
"""
struct Adjacency
  equationUnknowns::Vector{Vector{Int}}
  unknownEquations::Vector{Vector{Int}}
end

"""
    Matching(unknownEquation, equationUnknown)

Which equation each unknown is solved from and which unknown each equation is solved for;
0 for one unmatched.
"""
struct Matching
  unknownEquation::Vector{Int}
  equationUnknown::Vector{Int}
end

"""
    StrongComponent(equations, unknowns)

Equations solved together for unknowns (indices into the partition's): one equation for one
unknown, or an algebraic loop.
"""
struct StrongComponent
  equations::Vector{Int}
  unknowns::Vector{Int}
end

"""
    Partition(index, association, unknowns, equations, initialEquations)

Equations evaluated together (NB's Partition): a continuous-time system or a clocked
partition (MLS 16.7), the variables they are solved for (in the continuous system: the state
derivatives and the algebraic and discrete variables) and its initial equations.

The structural slots are `nothing` until causalization fills them: `adjacency` over
`equations` and `unknowns`, a `matching`, and the strong `components` in evaluation order.
Index reduction changes `unknowns` and `equations` and computes them again.
"""
mutable struct Partition
  const index::Int
  association::Association
  unknowns::Vector{Symbol}
  equations::Vector{Equation}
  initialEquations::Vector{Equation}
  adjacency::Union{Nothing, Adjacency}
  matching::Union{Nothing, Matching}
  components::Union{Nothing, Vector{StrongComponent}}
end

Partition(index::Int, association::Association, unknowns::Vector{Symbol},
          equations::Vector{Equation}, initialEquations::Vector{Equation}) =
  Partition(index, association, unknowns, equations, initialEquations, nothing, nothing, nothing)

"""
    StructuralMode(name, variables, system)

A mode of an OMJL model with structural modes: its variables and the system it switches to.
"""
struct StructuralMode
  name::String
  variables::VariableSet
  system::Partition
end

"""
    StructuralTransition(from, to, condition)

OMJL's explicit structural transition: from mode `from` to mode `to` when `condition`
becomes true.
"""
struct StructuralTransition <: Node
  from::String
  to::String
  condition::Expression
end

"""
    Model(name, variables, continuous, clocked, baseClocks, functions, initialMode, modes,
          transitions, frontendModel)

A model in OMJLIR (NB's BackendDAE MAIN):

- `variables`: all of them; their kinds tell states, derivatives, parameters, ...
- `continuous`: the continuous-time partitions (NB's ode partitions): the equations of the
  continuous-time system and its events, with the initial equations. One partition until
  the system is split into independent subsystems.
- `clocked`: the clocked partitions (MLS 16.7), after clock partitioning.
- `baseClocks`: the base clocks the clocked partitions tick with (`baseClock` indexes it).
- `functions`: the functions the model calls, in the frontend's order.
- `initialMode`, `modes`, `transitions`: OMJL's structural modes, if the model has them.
- `frontendModel`: what the frontend needs to translate the model again at a structural
  change; the backend does not look into it.
"""
struct Model
  name::String
  variables::VariableSet
  continuous::Vector{Partition}
  clocked::Vector{Partition}
  baseClocks::Vector{ClockKind}
  functions::Vector{ModelicaFunction}
  initialMode::Union{Nothing, String}
  modes::Vector{StructuralMode}
  transitions::Vector{StructuralTransition}
  frontendModel::Any
end

#= ==================================================================================== =#
#= Types of expressions                                                                 =#
#= ==================================================================================== =#

"The type of `e`."
function typeOf(@nospecialize(e::Expression))::ModelicaType
  return _typeOf(e)
end
_typeOf(::INTEGER)::ModelicaType = T_INTEGER()
_typeOf(::REAL)::ModelicaType = T_REAL()
_typeOf(::BOOLEAN)::ModelicaType = T_BOOLEAN()
_typeOf(::STRING)::ModelicaType = T_STRING()
_typeOf(e::ENUM_LITERAL)::ModelicaType = e.ty
_typeOf(::CLOCK)::ModelicaType = T_CLOCK()
_typeOf(::WILD)::ModelicaType = T_UNKNOWN()
_typeOf(::LBINARY)::ModelicaType = T_BOOLEAN()
_typeOf(::LUNARY)::ModelicaType = T_BOOLEAN()
_typeOf(::RELATION)::ModelicaType = T_BOOLEAN()
_typeOf(e::SIZE)::ModelicaType =
  e.dimension === nothing ? T_ARRAY(T_INTEGER(), Dimension[DIM_UNKNOWN()]) : T_INTEGER()
_typeOf(e::Expression)::ModelicaType = e.ty

"The number of indices of a dimension; `nothing` for one of unknown size."
dimensionSize(d::DIM_SIZE)::Union{Nothing, Int} = d.size
dimensionSize(d::DIM_ENUM)::Union{Nothing, Int} = length(d.ty.literals)
dimensionSize(::DIM_BOOLEAN)::Union{Nothing, Int} = 2
dimensionSize(::Union{DIM_EXP, DIM_UNKNOWN})::Union{Nothing, Int} = nothing

"""
    dimensionIndex(d, k)

The `k`-th index of the dimension `d` as a subscript expression: `k`, the `k`-th literal of
an enumeration, `false`/`true`.
"""
function dimensionIndex(d::Dimension, k::Int)::Expression
  d isa DIM_ENUM && return ENUM_LITERAL(d.ty, d.ty.literals[k], k)
  d isa DIM_BOOLEAN && return BOOLEAN(k == 2)
  return INTEGER(k)
end

"The element type of an array type; a scalar type itself."
elementType(ty::T_ARRAY)::ModelicaType = ty.elementType
elementType(ty::T_COMPONENTS)::ModelicaType = T_CLASS(ty.cls)
elementType(ty::T_SLICE)::ModelicaType = elementType(ty.of)
elementType(ty::ModelicaType)::ModelicaType = ty

"The dimensions of an array type; none for a scalar type."
dimensions(ty::T_ARRAY)::Vector{Dimension} = ty.dimensions
dimensions(ty::T_COMPONENTS)::Vector{Dimension} = Dimension[DIM_SIZE(length(ty.members))]
"A slice's: the dimensions of the array it is of without the inner ones its subscripts fix (`T_SLICE`)."
dimensions(ty::T_SLICE)::Vector{Dimension} = dimensions(ty.of)[1:end - length(ty.inner)]
dimensions(::ModelicaType)::Vector{Dimension} = Dimension[]

isArray(ty::ModelicaType)::Bool = ty isa T_ARRAY

#= ==================================================================================== =#
#= Shapes: values up to the names of their references                                   =#
#= ==================================================================================== =#

#= Two expressions have the same shape where one is the other with its references renamed one to one: the same
   nodes, operators, literals, called functions and types, and the same references equal to each other (`x - x` and
   `y - y`, not `x - y`). The equations of a model repeat by shape: the elements of an array equation, the instances
   of a component (MSL EngineV6: 10492 scalar equations of 201 shapes). A transformation that reads a reference's
   name only to tell it from another (inlining a call, folding, differentiating) gives the same result for each
   member up to the renaming, so it is made once per shape. =#

"The position of `name` among `names` (the references of a shape in the order first met), added where new."
function shapeIndex!(names::Vector{Symbol}, name::Symbol)::Int
  for k::Int in eachindex(names)
    names[k] === name && return k
  end
  push!(names, name)
  return length(names)
end

"The position of `name` among `names`; 0 where it is not one of them."
function shapePosition(names::Vector{Symbol}, name::Symbol)::Int
  for k::Int in eachindex(names)
    names[k] === name && return k
  end
  return 0
end

"""
    shapeHash(a, h, names) -> UInt

The hash of `a` up to the names of its references (`CREF`): a reference by its position among those met so far
(`names`, which it adds to: after the call the references of `a` in the order first met) and its type; any other
node as `hash`, its fields in turn. Equal for two values of the same shape (`sameShape`).
"""
@generated function shapeHash(a::T, h::UInt, names::Vector{Symbol})::UInt where {T <: Node}
  local ex::Expr = :(hash($(QuoteNode(nameof(T))), h))
  for f in fieldnames(T)
    ex = :(shapeFieldHash(getfield(a, $(QuoteNode(f))), $ex, names))
  end
  return ex
end
function shapeHash(a::CREF, h::UInt, names::Vector{Symbol})::UInt
  local out::UInt = hash(a.ty, hash(shapeIndex!(names, a.cref.name), hash(:CREF, h)))
  #= a subscript that is no literal is not in the name alone: its references are the value's too =#
  for p::CrefPart in a.cref.parts, s::Subscript in p.subscripts
    literalSubscript(s) || (out = shapeHash(s, out, names))
  end
  return out
end

"Whether the subscript is a literal index: part of its reference's name (`x[2]`), with no reference of its own."
literalSubscript(s::Subscript)::Bool = s isa INDEX && s.exp isa Union{INTEGER, BOOLEAN, ENUM_LITERAL}
#= a reference that is no expression of its own (a reinit's state), and a type: as they are =#
shapeHash(a::ComponentRef, h::UInt, ::Vector{Symbol})::UInt = hash(a, h)
shapeHash(a::ModelicaType, h::UInt, ::Vector{Symbol})::UInt = hash(a, h)

"A field's value hashed for `shapeHash`: a node and a vector of nodes by their shapes, another value as `fieldHash`."
shapeFieldHash(x::Node, h::UInt, names::Vector{Symbol})::UInt = shapeHash(x, h, names)
function shapeFieldHash(xs::Vector{<:Node}, h::UInt, names::Vector{Symbol})::UInt
  local out::UInt = hash(length(xs), h)
  for x in xs
    out = shapeHash(x, out, names)
  end
  return out
end
shapeFieldHash(x::Any, h::UInt, ::Vector{Symbol})::UInt = fieldHash(x, h)

"""
    mapReference(map, x) -> Expression

The reference `x` mapped by `map` (`mappedShapeHash`, `mappedSameShape`): a method per kind of map.
"""
function mapReference end

"""
    mappedShapeHash(a, h, names, map) -> UInt

`shapeHash` of the value `a` with each reference `x` replaced by `mapReference(map, x)`, without that value: the shape
of a value made of `a` by mapping its references alone (a for-equation's regular body at an iteration, its references
the elements the iteration reads), the value not built.
"""
@generated function mappedShapeHash(a::T, h::UInt, names::Vector{Symbol}, map::M)::UInt where {T <: Node, M}
  local ex::Expr = :(hash($(QuoteNode(nameof(T))), h))
  for f in fieldnames(T)
    ex = :(mappedFieldHash(getfield(a, $(QuoteNode(f))), $ex, names, map))
  end
  return ex
end
mappedShapeHash(a::CREF, h::UInt, names::Vector{Symbol}, map::M) where {M} = shapeHash(mapReference(map, a), h, names)
mappedShapeHash(a::ComponentRef, h::UInt, ::Vector{Symbol}, ::M) where {M} = hash(a, h)
mappedShapeHash(a::ModelicaType, h::UInt, ::Vector{Symbol}, ::M) where {M} = hash(a, h)

"A field's value hashed for `mappedShapeHash`: as `shapeFieldHash`, its references mapped."
mappedFieldHash(x::Node, h::UInt, names::Vector{Symbol}, map::M) where {M} = mappedShapeHash(x, h, names, map)
function mappedFieldHash(xs::Vector{<:Node}, h::UInt, names::Vector{Symbol}, map::M)::UInt where {M}
  local out::UInt = hash(length(xs), h)
  for x in xs
    out = mappedShapeHash(x, out, names, map)
  end
  return out
end
mappedFieldHash(x::Any, h::UInt, ::Vector{Symbol}, ::M) where {M} = fieldHash(x, h)

"""
    mappedSameShape(a, b, namesA, namesB, map) -> Bool

`sameShape` of `a` and the value made of `b` by mapping its references (`mappedShapeHash`; `namesB` its names), that
value not built.
"""
@generated function mappedSameShape(a::T, b::T, namesA::Vector{Symbol}, namesB::Vector{Symbol}, map::M)::Bool where {T <: Node, M}
  local ex::Union{Bool, Expr} = true
  for f in reverse(fieldnames(T))
    ex = :(mappedSameField(getfield(a, $(QuoteNode(f))), getfield(b, $(QuoteNode(f))), namesA, namesB, map) && $ex)
  end
  return ex
end
mappedSameShape(::Node, ::Node, ::Vector{Symbol}, ::Vector{Symbol}, ::M) where {M} = false
mappedSameShape(a::Node, b::CREF, namesA::Vector{Symbol}, namesB::Vector{Symbol}, map::M) where {M} =
  sameShape(a, mapReference(map, b), namesA, namesB)
mappedSameShape(a::CREF, b::CREF, namesA::Vector{Symbol}, namesB::Vector{Symbol}, map::M) where {M} =
  sameShape(a, mapReference(map, b), namesA, namesB)
mappedSameShape(a::ComponentRef, b::ComponentRef, ::Vector{Symbol}, ::Vector{Symbol}, ::M) where {M} = isequal(a, b)
mappedSameShape(a::T, b::T, ::Vector{Symbol}, ::Vector{Symbol}, ::M) where {T <: ModelicaType, M} = isequal(a, b)

"Two fields' values compared for `mappedSameShape`: as `sameShapeField`, the second's references mapped."
mappedSameField(a::Node, b::Node, namesA::Vector{Symbol}, namesB::Vector{Symbol}, map::M) where {M} =
  mappedSameShape(a, b, namesA, namesB, map)
function mappedSameField(a::Vector{<:Node}, b::Vector{<:Node}, namesA::Vector{Symbol}, namesB::Vector{Symbol}, map::M)::Bool where {M}
  length(a) == length(b) || return false
  for k::Int in eachindex(a)
    mappedSameShape(a[k], b[k], namesA, namesB, map) || return false
  end
  return true
end
mappedSameField(a::Any, b::Any, ::Vector{Symbol}, ::Vector{Symbol}, ::M) where {M} = isequal(a, b)

"""
    sameShape(a, b, namesA, namesB) -> Bool

Whether `a` and `b` are the same up to the names of their references: field by field as `isequal`, a reference of
`a` against one of `b` at the same position among its value's references (`namesA`, `namesB`: `shapeHash`'s, of the
whole values `a` and `b` are parts of), of the same type and form (`sameReferenceForm`). Then `b` is `a` with the
k-th name of `namesA` replaced by the k-th of `namesB`, one to one.
"""
@generated function sameShape(a::T, b::T, namesA::Vector{Symbol}, namesB::Vector{Symbol})::Bool where {T <: Node}
  local ex::Union{Bool, Expr} = true
  for f in reverse(fieldnames(T))
    ex = :(sameShapeField(getfield(a, $(QuoteNode(f))), getfield(b, $(QuoteNode(f))), namesA, namesB) && $ex)
  end
  return ex
end
sameShape(::Node, ::Node, ::Vector{Symbol}, ::Vector{Symbol})::Bool = false
sameShape(a::CREF, b::CREF, namesA::Vector{Symbol}, namesB::Vector{Symbol})::Bool =
  shapePosition(namesA, a.cref.name) == shapePosition(namesB, b.cref.name) && isequal(a.ty, b.ty) &&
  sameReferenceForm(a.cref, b.cref) && sameOpenSubscripts(a.cref, b.cref, namesA, namesB)

"The subscripts of `cref` that are no literals (`literalSubscript`), in order: those `shapeHash` reads."
function openSubscripts(cref::ComponentRef)::Vector{Subscript}
  local out::Vector{Subscript} = NO_SUBSCRIPTS
  for p::CrefPart in cref.parts, s::Subscript in p.subscripts
    literalSubscript(s) && continue
    out === NO_SUBSCRIPTS && (out = Subscript[])
    push!(out, s)
  end
  return out
end

"No subscripts (`openSubscripts` of a reference by literals: most of them); never changed."
const NO_SUBSCRIPTS = Subscript[]

"Whether the subscripts of `a` and `b` that are no literals are the same up to the names of their references."
function sameOpenSubscripts(a::ComponentRef, b::ComponentRef, namesA::Vector{Symbol}, namesB::Vector{Symbol})::Bool
  local (sa::Vector{Subscript}, sb::Vector{Subscript}) = (openSubscripts(a), openSubscripts(b))
  length(sa) == length(sb) || return false
  for k::Int in eachindex(sa)
    sameShape(sa[k], sb[k], namesA, namesB) || return false
  end
  return true
end
sameShape(a::ComponentRef, b::ComponentRef, ::Vector{Symbol}, ::Vector{Symbol})::Bool = isequal(a, b)
sameShape(a::T, b::T, ::Vector{Symbol}, ::Vector{Symbol}) where {T <: ModelicaType} = isequal(a, b)

"""
Whether a field or subscripts appended to `a` and to `b` give names made the same way (the appended text after the
name): their last parts both with subscripts or both without, both a slice (`T_SLICE`) or neither.
"""
function sameReferenceForm(a::ComponentRef, b::ComponentRef)::Bool
  local (p::CrefPart, q::CrefPart) = (a.parts[end], b.parts[end])
  return isempty(p.subscripts) == isempty(q.subscripts) && (p.ty isa T_SLICE) == (q.ty isa T_SLICE)
end

"Two fields' values compared for `sameShape`: nodes and vectors of nodes by their shapes, other values as `isequal`."
sameShapeField(a::Node, b::Node, namesA::Vector{Symbol}, namesB::Vector{Symbol})::Bool = sameShape(a, b, namesA, namesB)
function sameShapeField(a::Vector{<:Node}, b::Vector{<:Node}, namesA::Vector{Symbol}, namesB::Vector{Symbol})::Bool
  length(a) == length(b) || return false
  for k::Int in eachindex(a)
    sameShape(a[k], b[k], namesA, namesB) || return false
  end
  return true
end
sameShapeField(a::Any, b::Any, ::Vector{Symbol}, ::Vector{Symbol})::Bool = isequal(a, b)

#= ==================================================================================== =#
#= Traversal                                                                            =#
#= ==================================================================================== =#

#= By `Traversal` (Traversal.jl): what a node's field holds is declared here, per type; every
   traversal follows from it. =#

"Expressions, statements and equations: a traversal's children, handed to its `recur`."
const TraversalChild = Union{Expression, Statement, Equation}

"Iterators, branches, subscripts, reference parts and clocks: they hold children, traversed field by field."
const TraversalContainer = Union{Iterator, StatementBranch, WhenBranch, EquationBranch, Subscript, CrefPart, ClockKind}

#= A component reference holds its subscripts (its own rule below). Anything else (types,
   attributes, an equation's derivative link) is a leaf, kept. =#
Traversal.traverseField(@nospecialize(x::TraversalChild), recur::R, arg::A) where {R, A} = recur(x, arg)
Traversal.traverseField(x::TraversalContainer, recur::R, arg::A) where {R, A} = traverseFields(x, recur, arg)
Traversal.traverseField(xs::Vector{<:Union{TraversalChild, TraversalContainer, ComponentRef}}, recur::R, arg::A) where {R, A} =
  traverseElements(xs, recur, arg)

"""
Subscripts, each by a branch per type (`traverseElements` otherwise): a subscript's traversal by dynamic dispatch on
the abstract element type, or one returning a tuple of it, boxes what it returns (a tuple of an abstract type is not
concrete).
"""
function Traversal.traverseField(subscripts::Vector{Subscript}, recur::R, arg::A) where {R, A}
  local out::Union{Nothing, Vector{Subscript}} = nothing
  local a::A = arg
  for i in eachindex(subscripts)
    local s::Subscript = subscripts[i]
    local y::Subscript = s
    #= a subscript kept as it is where it did not change (a new one is boxed to be stored) =#
    if s isa INDEX
      local (index::INDEX, ai::A) = traverseFields(s, recur, a)
      a = ai
      index === s || (y = index)
    elseif s isa SLICE
      local (slice::SLICE, as::A) = traverseFields(s, recur, a)
      a = as
      slice === s || (y = slice)
    elseif !(s isa WHOLE)
      local (other, ao) = traverseFields(s, recur, a)
      (y, a) = (other::Subscript, ao::A)
    end
    if out === nothing && y !== s
      out = copy(subscripts)
    end
    out === nothing || (out[i] = y)
  end
  return (out === nothing ? subscripts : out, a)
end

"A component reference: its parts' subscripts traversed, its flat name following them."
function Traversal.traverseField(cref::ComponentRef, recur::R, arg::A) where {R, A}
  hasSubscripts(cref) || return (cref, arg)
  local (parts, a) = traverseElements(cref.parts, recur, arg)
  return (parts === cref.parts ? cref : ComponentRef(parts), a)
end

#= The traversals below hold the caller's function untyped, in a mutable wrapper. `traverseFields` is compiled per
   (node type, `recur` type, argument type): a wrapper typed by its function gives every closure of the passes its own
   copy of that code for each node type it meets. Untyped, there is one copy per wrapper and node type, compiled with
   the package. The function is then called by dynamic dispatch, once per node, and what it returns is asserted.
   Mutable: a wrapper is made once per traversal and passed as it is (an immutable one with an untyped field is boxed
   at each dynamic call). A child goes to `recur` as it is (`@nospecialize`: a static call), and each node once to the
   code of its type (`_visitFields`, `_anyFields`, `_mappedFields`), which returns nothing, a truth value or a new
   node: a call by dynamic dispatch that returns a tuple, or the node it was given, boxes it again (MSL EngineV6: a
   walk 323 bytes a node; now none). =#

"""
    mapChildren(g, e)

`e` with `g` applied to each of its direct subexpressions (the subscripts' expressions, the
iterators' ranges and the clocks' arguments included), one level; `e` itself if none changed.
"""
mapChildren(@nospecialize(g), @nospecialize(e::Expression))::Expression = first(traverseFields(e, _Apply(g), nothing))

"`g` as a traversal's `recur`: a child replaced by `g(child)`."
mutable struct _Apply
  const g::Any
end
(m::_Apply)(@nospecialize(x::Expression), a::Nothing) = (m.g(x)::Expression, a)

"""
    mapExp(f, e)

`e` with every subexpression `s` replaced by `f(s)`, bottom-up: `f` sees a node whose
children are already mapped. The subscripts' expressions are mapped too.
"""
mapExp(@nospecialize(f), @nospecialize(e::Expression))::Expression = _mapExp(_MapExp(f), e)

"`mapExp` of `f` as a traversal's `recur`: an expression mapped bottom-up, a statement or an equation field by field."
mutable struct _MapExp
  const f::Any
end
(m::_MapExp)(@nospecialize(x::Expression), a::Nothing) = (_mapExp(m, x), a)
(m::_MapExp)(x::Statement, a::Nothing) = (_mapFields(m, x)::Statement, a)
(m::_MapExp)(x::Equation, a::Nothing) = (_mapFields(m, x)::Equation, a)

"`mapExp` by its wrapper: the children of `e` mapped, then `m.f` of the result."
function _mapExp(m::_MapExp, @nospecialize(e::Expression))::Expression
  local mapped::Union{Nothing, Expression} = _mappedFields(m, e)
  return m.f(mapped === nothing ? e : mapped)::Expression
end

"`e` with its children mapped by `m`, compiled per node type; `nothing` where none changed (`e` returned would be boxed again)."
function _mappedFields(m::_MapExp, e::Expression)::Union{Nothing, Expression}
  local r::Expression = first(traverseFields(e, m, nothing))
  return r === e ? nothing : r
end

"A statement or an equation with its fields mapped by `m` (an equation in place)."
_mapFields(m::_MapExp, x::Union{Statement, Equation}) = first(traverseFields(x, m, nothing))

"""
    mapExpTopDown(f, e)

`e` mapped top-down: `f(e)` is `(e2, descend)`; `e2` replaces `e`, and its children are mapped
in turn if `descend` (a replacement that is final, a value substituted for a variable, is not).
"""
mapExpTopDown(@nospecialize(f), @nospecialize(e::Expression))::Expression = _mapExpTopDown(_TopDown(f), e)

"`mapExpTopDown` of `f` as a traversal's `recur`."
mutable struct _TopDown
  const f::Any
end
(m::_TopDown)(@nospecialize(x::Expression), a::Nothing) = (_mapExpTopDown(m, x), a)

"`mapExpTopDown` by its wrapper: one method for every node type, the node traversed is the one `m.f` returns."
function _mapExpTopDown(m::_TopDown, @nospecialize(e::Expression))::Expression
  local step::Tuple = m.f(e)::Tuple
  local r::Expression = step[1]::Expression
  return (step[2]::Bool) ? _mapChildrenTopDown(m, r) : r
end

"`e` with its children mapped top-down."
function _mapChildrenTopDown(m::_TopDown, @nospecialize(e::Expression))::Expression
  local mapped::Union{Nothing, Expression} = _mappedTopDown(m, e)
  return mapped === nothing ? e : mapped
end

"`e` with its children mapped top-down by `m`, compiled per node type; `nothing` where none changed (`_mappedFields`)."
function _mappedTopDown(m::_TopDown, e::Expression)::Union{Nothing, Expression}
  local r::Expression = first(traverseFields(e, m, nothing))
  return r === e ? nothing : r
end

"""
    foreachExp(f, e)

Call `f` on `e` and on every subexpression, top-down (a node before its children).
"""
foreachExp(@nospecialize(f), @nospecialize(e::Expression))::Nothing = _foreachExp(_VisitChild(f), e)

"`foreachExp` of `f` as a traversal's `recur`; as a function of an expression, for `foreachRootExp`."
mutable struct _VisitChild
  const f::Any
end
(v::_VisitChild)(@nospecialize(x::Expression), a::Nothing) = (_foreachExp(v, x); (x, a))
(v::_VisitChild)(@nospecialize(x::Expression))::Nothing = _foreachExp(v, x)

"`foreachExp` by its wrapper."
function _foreachExp(v::_VisitChild, @nospecialize(e::Expression))::Nothing
  v.f(e)
  _visitFields(v, e)
  return nothing
end

"The children of `e` visited by `v`, compiled per node type."
_visitFields(v::_VisitChild, e::Expression)::Nothing = (traverseFields(e, v, nothing); nothing)

"""
    anyExp(p, e)

Whether `p` holds for `e` or for one of its subexpressions; the children after the first that
holds are not visited.
"""
anyExp(@nospecialize(p), @nospecialize(e::Expression))::Bool = _anyExp(_Any(p), e)

"`anyExp` of `p` as a traversal's `recur`."
mutable struct _Any
  const p::Any
end
(s::_Any)(@nospecialize(x::Expression), found::Bool) = (x, found || _anyExp(s, x))

"`anyExp` by its wrapper."
function _anyExp(s::_Any, @nospecialize(e::Expression))::Bool
  (s.p(e)::Bool) && return true
  return _anyFields(s, e)
end

"Whether `p` of `s` holds in a child of `e`, compiled per node type."
_anyFields(s::_Any, e::Expression)::Bool = last(traverseFields(e, s, false))

"""
    anyExp(p, x::Union{Statement, Equation})

Whether `p` holds for an expression of a statement or an equation (or of the equations and statements in it), or for
one of its subexpressions, as `foreachExp` visits them; the expressions after the first that holds are not visited.
"""
anyExp(@nospecialize(p), @nospecialize(x::Union{Statement, Equation}))::Bool = _anyRootExp(_Any(p), x)

(s::_Any)(x::Union{Statement, Equation}, found::Bool) = (x, found || _anyRootExp(s, x))

"`anyExp` of a statement or an equation by its wrapper; a reinit's state as a reference (`foreachRootExp`)."
_anyRootExp(s::_Any, x::Union{Statement, Equation})::Bool = last(traverseFields(x, s, false))
_anyRootExp(s::_Any, r::REINIT)::Bool = _anyExp(s, CREF(r.state, T_REAL())) || _anyExp(s, r.value)

"The direct subexpressions of `e`, the subscripts' expressions included, in field order."
children(@nospecialize(e::Expression))::Vector{Expression} = last(traverseFields(e, _pushChild, Expression[]))

_pushChild(x::Expression, out::Vector{Expression})::Tuple{Expression, Vector{Expression}} = (push!(out, x); (x, out))

#= Statements and equations =#

"""
    mapStatement(f, s)

`s` with `f` mapped (as by `mapExp`) over all its expressions, its targets and the subscripts
of its references included.
"""
mapStatement(@nospecialize(f), @nospecialize(s::Statement))::Statement = _mapFields(_MapExp(f), s)

function mapStatements(@nospecialize(f), stmts::Vector{Statement})::Vector{Statement}
  local m::_MapExp = _MapExp(f)
  return Statement[_mapFields(m, s)::Statement for s in stmts]
end

"`cref` with `f` mapped (as by `mapExp`) over its subscripts' expressions."
mapCref(@nospecialize(f), cref::ComponentRef)::ComponentRef = first(Traversal.traverseField(cref, _MapExp(f), nothing))

"""
    mapEquation!(f, eq)

`eq` with `f` mapped (as by `mapExp`) over all its expressions, in place (equations are
entities); the equations of its branches and bodies too. Returns `eq`.
"""
mapEquation!(@nospecialize(f), @nospecialize(eq::Equation))::Equation = _mapFields(_MapExp(f), eq)

"""
    copyEquation(eq)

A copy of `eq` that `mapEquation!` can change without changing `eq`: `eq` and the equations of
its branches and bodies as new objects (the entities a traversal sets in place), its expressions
and statements shared (values: a traversal rebuilds them). A `deepcopy` copied every expression
node (EngineV6's index reduction: 0.12 s, 0.12 GB per plan).
"""
copyEquation(@nospecialize(eq::Equation))::Equation = first(traverseFields(_shallowCopy(eq), _copyNested, nothing))

"`copyEquation` as a traversal's `recur`: a nested equation copied, an expression or a statement kept."
_copyNested(@nospecialize(x::Equation), a::Nothing)::Tuple{Equation, Nothing} = (copyEquation(x), a)
_copyNested(@nospecialize(x::Union{Expression, Statement}), a::Nothing)::Tuple{Union{Expression, Statement}, Nothing} = (x, a)

"A new object of `x`'s (mutable) type with `x`'s field values."
@generated _shallowCopy(x::T) where {T} = :($T($((:(getfield(x, $i)) for i in 1:fieldcount(T))...)))

"""
    foreachRootExp(f, x::Union{Statement, Equation})

Call `f` on each root expression of a statement or an equation (its sides, conditions,
triggers, ranges, arguments, the subscripts of its references) and of the equations and
statements in it, without descending into the expressions: for a visitor that decides itself
where to descend. A reinit's state is a root expression, as a reference.
"""
foreachRootExp(@nospecialize(f),
               @nospecialize(x::Union{Statement, Equation}))::Nothing = _foreachRootExp(_RootVisit(f), x)

"`foreachRootExp` of `f` as a traversal's `recur`."
mutable struct _RootVisit
  const f::Any
end
(v::_RootVisit)(@nospecialize(e::Expression), a::Nothing) = (v.f(e); (e, a))
(v::_RootVisit)(x::Union{Statement, Equation}, a::Nothing) = (_foreachRootExp(v, x); (x, a))

"`foreachRootExp` by its wrapper; a reinit's state as a reference."
_foreachRootExp(v::_RootVisit, x::Union{Statement, Equation})::Nothing = (traverseFields(x, v, nothing); nothing)
_foreachRootExp(v::_RootVisit, s::REINIT)::Nothing = (v.f(CREF(s.state, T_REAL())); v.f(s.value); nothing)

"""
    foreachExp(f, x::Union{Statement, Equation})

Call `f` on every expression of a statement or an equation (and of the equations and
statements in it), each top-down.
"""
foreachExp(@nospecialize(f),
           @nospecialize(x::Union{Statement, Equation}))::Nothing = _foreachRootExp(_RootVisit(_VisitChild(f)), x)

"The component references in `e`, in the order of a top-down traversal, with duplicates."
function crefsOf(e::Expression)::Vector{ComponentRef}
  local out = ComponentRef[]
  foreachExp(s -> s isa CREF && push!(out, s.cref), e)
  return out
end

"""
    referenceProblems(model) -> Vector{Symbol}

The references of `model` (its variables', those its equations read, an algorithm's outputs, a `reinit`'s state, a
recompilation's components) a part of which carries structure in its name: a `.` or `[` outside a quoted identifier
(`'a.b'`). A reference is its parts and its flat name is derived from them (`flatName`), so no part may hide others or
subscripts; the passes then never take a name apart.
"""
function referenceProblems(model::Model)::Vector{Symbol}
  local out::Vector{Symbol} = Symbol[]
  local refs::Vector{ComponentRef} = ComponentRef[v.cref for v in model.variables]
  for p in Iterators.flatten((model.continuous, model.clocked)), eq in Iterators.flatten((p.equations, p.initialEquations))
    foreachExp(x::Expression -> (x isa CREF && push!(refs, x.cref); nothing), eq)
    eq isa ALGORITHM && (append!(refs, eq.outputs); statementReferences!(refs, eq.statements))
    eq isa WHEN_EQUATION && foreach(b::WhenBranch -> statementReferences!(refs, b.body), eq.branches)
  end
  for c in refs
    (structureInName(c) && !(c.name in out)) && push!(out, c.name)
  end
  return out
end

"Whether a part of `c` carries structure in its name: a `.` or `[` outside a quoted identifier (`referenceProblems`)."
function structureInName(c::ComponentRef)::Bool
  for p in c.parts
    local name::String = String(p.name)
    (startswith(name, '\'') && endswith(name, '\'')) && continue
    (occursin('.', name) || occursin('[', name)) && return true
  end
  return false
end

"The references the statements `body` hold outside their expressions (a `reinit`'s state, a recompilation's components), nested bodies' too, pushed onto `out`."
function statementReferences!(out::Vector{ComponentRef}, body::Vector{Statement})::Vector{ComponentRef}
  for s in body
    if s isa REINIT
      push!(out, s.state)
    elseif s isa RECOMPILATION
      push!(out, s.component)
    elseif s isa AGENTIC_RECOMPILATION
      append!(out, s.components)
    elseif s isa IF_STATEMENT
      foreach(b::StatementBranch -> statementReferences!(out, b.body), s.branches)
      statementReferences!(out, s.elseBody)
    elseif s isa WHEN_STATEMENT
      foreach(b::WhenBranch -> statementReferences!(out, b.body), s.branches)
    elseif s isa Union{FOR_STATEMENT, WHILE_STATEMENT}
      statementReferences!(out, s.body)
    end
  end
  return out
end

"Whether `e` is a call of the built-in `name` (`:der`, `:pre`, ...)."
isBuiltinCall(e::Expression, name::Symbol)::Bool =
  e isa CALL && e.name === name && e.attributes.builtin

#= ==================================================================================== =#
#= Printing, in Modelica syntax                                                         =#
#= ==================================================================================== =#

"`x` in Modelica syntax."
toString(x::Union{Node, Variable, Equation, EquationBranch, EquationAttributes, Partition})::String = sprint(_print, x)

Base.show(io::IO, x::Node) = _print(io, x)
Base.show(io::IO, v::Variable) = _print(io, v)
Base.show(io::IO, eq::Equation) = _print(io, eq)

const _OP_STRINGS = Dict{Op, String}(
  ADD => "+", SUB => "-", MUL => "*", DIV => "/", POW => "^",
  ADD_EW => ".+", SUB_EW => ".-", MUL_EW => ".*", DIV_EW => "./", POW_EW => ".^",
  ADD_SCALAR_ARRAY => ".+", ADD_ARRAY_SCALAR => ".+", SUB_SCALAR_ARRAY => ".-",
  SUB_ARRAY_SCALAR => ".-", MUL_SCALAR_ARRAY => "*", MUL_ARRAY_SCALAR => "*",
  MUL_VECTOR_MATRIX => "*", MUL_MATRIX_VECTOR => "*", SCALAR_PRODUCT => "*",
  MATRIX_PRODUCT => "*", DIV_SCALAR_ARRAY => "./", DIV_ARRAY_SCALAR => "/",
  POW_SCALAR_ARRAY => ".^", POW_ARRAY_SCALAR => ".^", POW_MATRIX => "^",
  UMINUS => "-", AND => "and", OR => "or", NOT => "not",
  LESS => "<", LESSEQ => "<=", GREATER => ">", GREATEREQ => ">=", EQUAL => "==",
  NEQUAL => "<>")

"The operator `op` in Modelica syntax."
opString(op::Op)::String = _OP_STRINGS[op]

function _printJoined(io::IO, xs::AbstractVector, sep::String = ", ")
  for (i, x) in enumerate(xs)
    i > 1 && print(io, sep)
    _print(io, x)
  end
end

_print(io::IO, ::T_INTEGER) = print(io, "Integer")
_print(io::IO, ::T_REAL) = print(io, "Real")
_print(io::IO, ::T_BOOLEAN) = print(io, "Boolean")
_print(io::IO, ::T_STRING) = print(io, "String")
_print(io::IO, ::T_CLOCK) = print(io, "Clock")
_print(io::IO, t::T_ENUMERATION) = print(io, t.name)
_print(io::IO, t::T_ARRAY) = (_print(io, t.elementType); print(io, "["); _printJoined(io, t.dimensions); print(io, "]"))
_print(io::IO, f::Field) = (_print(io, f.ty); print(io, " ", f.name))
_print(io::IO, t::T_RECORD) = print(io, t.name)
_print(io::IO, t::Union{T_EXTERNAL_OBJECT, T_CLASS}) = print(io, t.name)
_print(io::IO, t::T_COMPONENTS) = print(io, t.cls, "[", length(t.members), "]")
_print(io::IO, t::T_MEMBER) = print(io, t.components.cls)
_print(io::IO, ::T_DER) = print(io, "der")
_print(io::IO, ::T_STATEDER) = print(io, "stateDer")
_print(io::IO, ::T_DERAUX) = print(io, "derAux")
_print(io::IO, t::T_SLICE) = (_print(io, t.of); print(io, "[", join(t.inner, ","), "]"))
_print(io::IO, t::T_TUPLE) = (print(io, "("); _printJoined(io, t.types); print(io, ")"))
_print(io::IO, t::T_FUNCTION) = print(io, "function ", t.name)
_print(io::IO, ::T_NORETCALL) = print(io, "()")
_print(io::IO, ::T_UNKNOWN) = print(io, "unknown")
_print(io::IO, d::DIM_SIZE) = print(io, d.size)
_print(io::IO, d::DIM_ENUM) = print(io, d.ty.name)
_print(io::IO, ::DIM_BOOLEAN) = print(io, "Boolean")
_print(io::IO, d::DIM_EXP) = _print(io, d.exp)
_print(io::IO, ::DIM_UNKNOWN) = print(io, ":")

_print(io::IO, s::INDEX) = _print(io, s.exp)
_print(io::IO, s::SLICE) = _print(io, s.exp)
_print(io::IO, ::WHOLE) = print(io, ":")

_print(io::IO, cref::ComponentRef) = print(io, cref.name)
_print(io::IO, p::CrefPart) = print(io, flatName(CrefPart[p]))

"""
    flatName(parts)

The flat name of a reference's parts: the names joined by `.`, each with its subscripts in
brackets separated by `,`; a literal index as its value (`2`, `true`, `E.one`), another
expression as written; a slice's part (`T_SLICE`) with its inner subscripts first (`T[2,1]`).
"""
function flatName(parts::Vector{CrefPart})::Symbol
  length(parts) == 1 && isempty(parts[1].subscripts) && !(parts[1].ty isa T_SLICE) && return parts[1].name
  #= the bytes written into the task's buffer and made a Symbol as they are (`NameBytes`) =#
  local io::NameBytes = nameBytes()
  io.busy = true
  try
    for (i::Int, p::CrefPart) in enumerate(parts)
      i > 1 && write(io, UInt8('.'))
      write(io, p.name)
      local ty::ModelicaType = p.ty
      ty isa T_SLICE && _writeInner(io, ty.inner)
      isempty(p.subscripts) && continue
      write(io, UInt8('['))
      for (j::Int, sub::Subscript) in enumerate(p.subscripts)
        j > 1 && write(io, UInt8(','))
        _printSubscriptInName(io, sub)
      end
      write(io, UInt8(']'))
    end
    return Symbol(io.bytes)
  finally
    io.busy = false
  end
end

"""
    NameBytes

The bytes of a name being written (`flatName`, `unsubscriptedFlatName`): an IO over a byte vector kept per task
(`nameBytes`) and written again for the next name, the bytes made a Symbol as they are. An IOBuffer a name was its
object and its memory, 250 B (a heated rod: 1.3 KB a cell for its elements' names; a rod chain: 34 KB a mass).
`busy`: a name is being written into it (a name written while another is takes a buffer of its own).
"""
mutable struct NameBytes <: IO
  const bytes::Vector{UInt8}
  busy::Bool
end

Base.write(io::NameBytes, b::UInt8)::Int = (push!(io.bytes, b); 1)

function Base.unsafe_write(io::NameBytes, p::Ptr{UInt8}, n::UInt)::UInt
  local bytes::Vector{UInt8} = io.bytes
  local at::Int = length(bytes)
  resize!(bytes, at + Int(n))
  GC.@preserve bytes unsafe_copyto!(pointer(bytes, at + 1), p, n)
  return n
end

"The task's `NameBytes`, emptied; a new one while that is being written into."
function nameBytes()::NameBytes
  local io::NameBytes = get!(() -> NameBytes(sizehint!(UInt8[], 256), false), task_local_storage(), :OMJLIR_NameBytes)::NameBytes
  io.busy && return NameBytes(sizehint!(UInt8[], 128), false)
  empty!(io.bytes)
  return io
end

"The inner subscripts of a slice's part into a name: `[2,1]`."
function _writeInner(io::NameBytes, inner::Vector{Int})::Nothing
  write(io, UInt8('['))
  for (j::Int, k::Int) in enumerate(inner)
    j > 1 && write(io, UInt8(','))
    _writeDecimal(io, k)
  end
  write(io, UInt8(']'))
  return nothing
end

"""
    unsubscriptedFlatName(parts) -> Symbol

The flat name of the parts without their subscripts (`flatName` of their `unsubscriptedPart`s: a member's part its
group's name, a slice's part with its inner subscripts), written from the parts without making them (an array pass
asks it of most references it meets: MSL EngineV6, 22878 a walk of its equations, 1.1 KB each made, 355 B written).
"""
function unsubscriptedFlatName(parts::Vector{CrefPart})::Symbol
  #= EngineV6: 86 bytes a name on average; the bytes made a Symbol as they are (no String, `NameBytes`) =#
  local io::NameBytes = nameBytes()
  io.busy = true
  try
    for (i::Int, p::CrefPart) in enumerate(parts)
      i > 1 && write(io, UInt8('.'))
      local ty::ModelicaType = p.ty
      if ty isa T_MEMBER
        write(io, ty.group)
        continue
      end
      write(io, p.name)
      ty isa T_SLICE && _writeInner(io, ty.inner)
    end
    return Symbol(io.bytes)
  finally
    io.busy = false
  end
end

function _printSubscriptInName(io::IO, s::INDEX)
  local e::Expression = s.exp
  e isa INTEGER && return _writeDecimal(io, e.value)
  e isa BOOLEAN && return print(io, e.value)
  return _print(io, e)
end

"`n` in decimal, written digit by digit (`print` of an Int makes a String: 64 B a subscript of a name)."
function _writeDecimal(io::IO, n::Int)::Nothing
  n < 0 && write(io, '-')
  local u::UInt = n < 0 ? UInt(-(n + 1)) + UInt(1) : UInt(n)
  local p::UInt = UInt(1)
  while u ÷ p >= UInt(10)
    p *= UInt(10)
  end
  while p > UInt(0)
    write(io, UInt8('0') + UInt8((u ÷ p) % UInt(10)))
    p ÷= UInt(10)
  end
  return nothing
end
_printSubscriptInName(io::IO, s::Subscript) = _print(io, s)

_print(io::IO, e::INTEGER) = print(io, e.value)
_print(io::IO, e::REAL) = print(io, e.value)
_print(io::IO, e::BOOLEAN) = print(io, e.value)
_print(io::IO, e::STRING) = print(io, repr(e.value))
_print(io::IO, e::ENUM_LITERAL) = print(io, e.ty.name, ".", e.name)
_print(io::IO, e::CLOCK) = _print(io, e.kind)
_print(io::IO, e::CREF) = _print(io, e.cref)
_print(io::IO, ::WILD) = print(io, "_")
_print(io::IO, e::ARRAY) = (print(io, "{"); _printJoined(io, e.elements); print(io, "}"))
function _print(io::IO, e::RANGE)
  _print(io, e.start)
  e.step === nothing || (print(io, ":"); _print(io, e.step))
  print(io, ":")
  _print(io, e.stop)
end
_print(io::IO, e::TUPLE) = (print(io, "("); _printJoined(io, e.elements); print(io, ")"))
_print(io::IO, e::RECORD) = (print(io, e.ty.name, "("); _printJoined(io, e.elements); print(io, ")"))
_print(io::IO, e::CALL) = (print(io, e.name, "("); _printJoined(io, e.arguments); print(io, ")"))
_print(io::IO, it::Iterator) = (print(io, it.name, " in "); _print(io, it.range))
function _print(io::IO, e::ARRAY_CONSTRUCTOR)
  print(io, "{")
  _print(io, e.body)
  print(io, " for ")
  _printJoined(io, e.iterators)
  print(io, "}")
end
function _print(io::IO, e::REDUCTION)
  print(io, e.reducer, "(")
  _print(io, e.body)
  print(io, " for ")
  _printJoined(io, e.iterators)
  print(io, ")")
end
function _print(io::IO, e::PARTIAL_APPLICATION)
  print(io, "function ", e.name, "(")
  for (i, (n, a)) in enumerate(zip(e.argumentNames, e.arguments))
    i > 1 && print(io, ", ")
    print(io, n, " = ")
    _print(io, a)
  end
  print(io, ")")
end
function _print(io::IO, e::SIZE)
  print(io, "size(")
  _print(io, e.exp)
  e.dimension === nothing || (print(io, ", "); _print(io, e.dimension))
  print(io, ")")
end
_print(io::IO, e::Union{BINARY, LBINARY, RELATION}) =
  (print(io, "("); _print(io, e.exp1); print(io, " ", opString(e.op), " "); _print(io, e.exp2); print(io, ")"))
_print(io::IO, e::UNARY) = (print(io, "(", opString(e.op)); _print(io, e.exp); print(io, ")"))
_print(io::IO, e::LUNARY) = (print(io, "(not "); _print(io, e.exp); print(io, ")"))
function _print(io::IO, e::IF_EXPRESSION)
  print(io, "(if ")
  _print(io, e.condition)
  print(io, " then ")
  _print(io, e.thenExp)
  print(io, " else ")
  _print(io, e.elseExp)
  print(io, ")")
end
_print(io::IO, e::CAST) = (print(io, "/*"); _print(io, e.ty); print(io, "*/ "); _print(io, e.exp))
_print(io::IO, e::SUBSCRIPTED) = (_print(io, e.exp); print(io, "["); _printJoined(io, e.subscripts); print(io, "]"))
_print(io::IO, e::TUPLE_ELEMENT) = (_print(io, e.exp); print(io, "[", e.index, "]"))
_print(io::IO, e::RECORD_ELEMENT) = (_print(io, e.exp); print(io, ".", e.field))

_print(io::IO, ::INFERRED_CLOCK) = print(io, "Clock()")
_print(io::IO, k::INTEGER_CLOCK) = (print(io, "Clock("); _print(io, k.intervalCounter); print(io, ", "); _print(io, k.resolution); print(io, ")"))
_print(io::IO, k::REAL_CLOCK) = (print(io, "Clock("); _print(io, k.interval); print(io, ")"))
_print(io::IO, k::BOOLEAN_CLOCK) = (print(io, "Clock("); _print(io, k.condition); print(io, ", "); _print(io, k.startInterval); print(io, ")"))
_print(io::IO, k::SOLVER_CLOCK) = (print(io, "Clock("); _print(io, k.clock); print(io, ", "); _print(io, k.solverMethod); print(io, ")"))

_print(io::IO, s::Source) = s === NO_SOURCE ? print(io, "<backend>") : print(io, s.file, ":", s.line, ":", s.column)

function _printStatements(io::IO, body::Vector{Statement}, indent::String)
  for s in body
    print(io, indent)
    _print(io, s, indent)
    print(io, ";\n")
  end
end

_print(io::IO, s::Statement) = _print(io, s, "")
_print(io::IO, s::ASSIGNMENT, ::String) = (_print(io, s.lhs); print(io, " := "); _print(io, s.rhs))
function _printBranches(io::IO, keyword::String, elseKeyword::String, branches::Vector{StatementBranch}, indent::String)
  for (i, b) in enumerate(branches)
    print(io, i == 1 ? keyword : indent * elseKeyword, " ")
    _print(io, b.condition)
    print(io, " then\n")
    _printStatements(io, b.body, indent * "  ")
  end
end

"A when-branch's condition as written: its triggers, `initial()` and `terminal()` among them."
function _printWhenCondition(io::IO, b::WhenBranch)
  local members = Any[b.triggers...]
  b.atInitial && push!(members, "initial()")
  b.atTerminal && push!(members, "terminal()")
  length(members) == 1 && return (members[1] isa String ? print(io, members[1]) : _print(io, members[1]))
  print(io, "{")
  for (i, m) in enumerate(members)
    i > 1 && print(io, ", ")
    m isa String ? print(io, m) : _print(io, m)
  end
  print(io, "}")
end

function _printWhenBranches(io::IO, branches::Vector{WhenBranch}, indent::String)
  for (i, b) in enumerate(branches)
    print(io, i == 1 ? "when" : indent * "elsewhen", " ")
    _printWhenCondition(io, b)
    print(io, " then\n")
    _printStatements(io, b.body, indent * "  ")
  end
end
function _print(io::IO, s::IF_STATEMENT, indent::String)
  _printBranches(io, "if", "elseif", s.branches, indent)
  if !isempty(s.elseBody)
    print(io, indent, "else\n")
    _printStatements(io, s.elseBody, indent * "  ")
  end
  print(io, indent, "end if")
end
function _print(io::IO, s::FOR_STATEMENT, indent::String)
  print(io, "for ")
  _print(io, s.iterator)
  print(io, " loop\n")
  _printStatements(io, s.body, indent * "  ")
  print(io, indent, "end for")
end
function _print(io::IO, s::WHILE_STATEMENT, indent::String)
  print(io, "while ")
  _print(io, s.condition)
  print(io, " loop\n")
  _printStatements(io, s.body, indent * "  ")
  print(io, indent, "end while")
end
_print(io::IO, s::WHEN_STATEMENT, indent::String) =
  (_printWhenBranches(io, s.branches, indent); print(io, indent, "end when"))
_print(io::IO, s::ASSERT, ::String) =
  (print(io, "assert("); _printJoined(io, Expression[s.condition, s.message, s.level]); print(io, ")"))
_print(io::IO, s::TERMINATE, ::String) = (print(io, "terminate("); _print(io, s.message); print(io, ")"))
_print(io::IO, s::REINIT, ::String) = (print(io, "reinit("); _print(io, s.state); print(io, ", "); _print(io, s.value); print(io, ")"))
_print(io::IO, s::NORETCALL, ::String) = _print(io, s.call)
_print(io::IO, ::RETURN, ::String) = print(io, "return")
_print(io::IO, ::BREAK, ::String) = print(io, "break")
_print(io::IO, s::RECOMPILATION, ::String) = (print(io, "recompilation("); _print(io, s.component); print(io, ", "); _print(io, s.newValue); print(io, ")"))
_print(io::IO, s::AGENTIC_RECOMPILATION, ::String) =
  (print(io, "agenticRecompilation("); _printJoined(io, s.components); print(io, ")"))
_print(io::IO, s::TRANSITION, ::String) = print(io, "transition(", s.to, ")")

_print(io::IO, b::StatementBranch) = _printBranches(io, "if", "elseif", [b], "")
_print(io::IO, b::WhenBranch) = _printWhenBranches(io, [b], "")
_print(io::IO, b::EquationBranch) = (print(io, "if "); _print(io, b.condition); print(io, " then ..."))

function _printEquations(io::IO, eqs::Vector{Equation}, indent::String)
  for eq in eqs
    print(io, indent)
    _print(io, eq, indent)
    print(io, ";\n")
  end
end

_print(io::IO, eq::Equation) = _print(io, eq, "")
_print(io::IO, eq::Union{SCALAR_EQUATION, ARRAY_EQUATION, RECORD_EQUATION}, ::String) =
  (_print(io, eq.lhs); print(io, " = "); _print(io, eq.rhs))
function _print(io::IO, eq::ALGORITHM, indent::String)
  print(io, "algorithm\n")
  _printStatements(io, eq.statements, indent * "  ")
  print(io, indent, "end algorithm")
end
function _print(io::IO, eq::IF_EQUATION, indent::String)
  for (i, b) in enumerate(eq.branches)
    print(io, i == 1 ? "if " : indent * "elseif ")
    _print(io, b.condition)
    print(io, " then\n")
    _printEquations(io, b.equations, indent * "  ")
  end
  if !isempty(eq.elseEquations)
    print(io, indent, "else\n")
    _printEquations(io, eq.elseEquations, indent * "  ")
  end
  print(io, indent, "end if")
end
function _print(io::IO, eq::FOR_EQUATION, indent::String)
  print(io, "for ")
  _print(io, eq.iterator)
  print(io, " loop\n")
  _printEquations(io, eq.body, indent * "  ")
  print(io, indent, "end for")
end
function _print(io::IO, eq::WHEN_EQUATION, indent::String)
  eq.kind === REGULAR_WHEN || print(io, "/*", eq.kind, "*/ ")
  _printWhenBranches(io, eq.branches, indent)
  print(io, indent, "end when")
end
_print(io::IO, eq::ASSERT_EQUATION, ::String) =
  (print(io, "assert("); _printJoined(io, Expression[eq.condition, eq.message, eq.level]); print(io, ")"))

_print(io::IO, a::EquationAttributes) =
  print(io, a.kind, a.differentiated ? " differentiated" : "", a.derivativeLink ? " derivative link" : "",
        a.derivative === nothing ? "" : " (has derivative)")

_print(io::IO, ::ALGEBRAIC) = print(io, "algebraic")
_print(io::IO, k::STATE) = print(io, "state(", k.index, k.derivative === nothing ? "" : ", der = $(k.derivative)", ")")
_print(io::IO, k::STATE_DER) = print(io, "der(", k.state, ")")
_print(io::IO, k::ALGEBRAIC_DER) = print(io, "algebraic der(", k.state, ")")
_print(io::IO, k::DUMMY_DER) = print(io, "dummy der(", k.dummyState, ")")
_print(io::IO, k::DUMMY_STATE) = print(io, "dummy state, der = ", k.dummyDerivative)
_print(io::IO, ::DISCRETE) = print(io, "discrete")
_print(io::IO, k::CLOCKED_STATE) = print(io, "clocked state, previous = ", k.previous)
_print(io::IO, ::CLOCK_VARIABLE) = print(io, "clock")
_print(io::IO, ::PARAMETER) = print(io, "parameter")
_print(io::IO, ::CONSTANT) = print(io, "constant")
_print(io::IO, k::EXTERNAL_OBJECT) = print(io, "external object ", k.className)

function _print(io::IO, a::VariableAttributes)
  local first = true
  for f in fieldnames(VariableAttributes)
    local x = getfield(a, f)
    x === nothing && continue
    print(io, first ? "" : ", ", f, " = ")
    x isa Node ? _print(io, x) : print(io, x)
    first = false
  end
end

function _print(io::IO, v::Variable)
  v.direction === NO_DIRECTION || print(io, lowercase(string(v.direction)), " ")
  v.isProtected && print(io, "protected ")
  v.connector in (FLOW, STREAM) && print(io, lowercase(string(v.connector)), " ")
  print(io, "[")
  _print(io, v.kind)
  print(io, "] ")
  _print(io, v.ty)
  print(io, " ", v.name)
  v.origin === :model || print(io, " /*", v.origin, "*/")
  v.attributes == NO_ATTRIBUTES || (print(io, "("); _print(io, v.attributes); print(io, ")"))
  v.binding === nothing || (print(io, " = "); _print(io, v.binding))
end

_print(io::IO, c::SubClock) = print(io, "subClock(factor = ", c.factor, ", shift = ", c.shift,
                                   c.solverMethod === nothing ? "" : ", solverMethod = $(c.solverMethod)", ")")
_print(io::IO, ::CONTINUOUS_PARTITION) = print(io, "continuous")
_print(io::IO, a::CLOCKED_PARTITION) = (print(io, "clocked by base clock ", a.baseClock, ", "); _print(io, a.subClock))
_print(io::IO, t::StructuralTransition) = (print(io, t.from, " -> ", t.to, " when "); _print(io, t.condition))

"The partition as text: its association, unknowns, equations and initial equations."
function _print(io::IO, p::Partition)
  print(io, "// partition ", p.index, ": ")
  _print(io, p.association)
  println(io, "; unknowns ", join(p.unknowns, ", "))
  println(io, "equation")
  _printEquations(io, p.equations, "  ")
  if !isempty(p.initialEquations)
    println(io, "initial equation")
    _printEquations(io, p.initialEquations, "  ")
  end
end

Base.show(io::IO, p::Partition) = _print(io, p)

"""
    dump(io, model)

The model as text: its variables, its partitions and its structural transitions.
"""
function dump(io::IO, model::Model)
  println(io, "model ", model.name)
  println(io, "  // ", length(model.variables), " variables")
  for v in model.variables
    print(io, "  ")
    _print(io, v)
    println(io, ";")
  end
  for p in Iterators.flatten((model.continuous, model.clocked))
    _print(io, p)
  end
  for t in model.transitions
    print(io, "  // transition ")
    _print(io, t)
    println(io)
  end
  println(io, "end ", model.name, ";")
end

dump(model::Model)::String = sprint(dump, model)

#= ==================================================================================== =#
#= Forms: values alike as written                                                       =#
#= ==================================================================================== =#

"""
    sameForm(a, b) -> Bool

Whether `a` and `b` are alike as written, field by field (equations too, which `==` compares by identity), leaving
out what one occurrence carries: a source, an equation's attributes, a relation's index (its zero crossing). The
instances' equations of one class are alike (IndexReduction's component rolling matches them by it, `formHash`).
"""
sameForm(a, b)::Bool = a == b
sameForm(a::Vector, b::Vector)::Bool = length(a) == length(b) && all(k::Int -> sameForm(a[k], b[k]), eachindex(a))
sameForm(::Source, ::Source)::Bool = true
sameForm(::EquationAttributes, ::EquationAttributes)::Bool = true
sameForm(a::RELATION, b::RELATION)::Bool = a.op === b.op && sameForm(a.exp1, b.exp1) && sameForm(a.exp2, b.exp2)
@generated function sameForm(a::T, b::T)::Bool where {T <: Union{Node, Equation, EquationBranch}}
  return fieldComparison(T, sameForm)
end

"""
    formHash(x, h) -> UInt

The hash of `x`'s form: alike forms (`sameForm`) hash alike, the same in every build (a type by its name, an
enumeration value by its integer).
"""
formHash(x, h::UInt)::UInt = hash(x, h)
formHash(x::Enum, h::UInt)::UInt = hash(Integer(x), h)
function formHash(a::Vector, h::UInt)::UInt
  for x in a
    h = formHash(x, h)
  end
  return hash(length(a), h)
end
formHash(::Source, h::UInt)::UInt = h
formHash(::EquationAttributes, h::UInt)::UInt = h
formHash(a::RELATION, h::UInt)::UInt = formHash(a.exp2, formHash(a.exp1, hash(Integer(a.op), hash(:RELATION, h))))
@generated function formHash(a::T, h::UInt)::UInt where {T <: Union{Node, Equation, EquationBranch}}
  return fieldHashing(T, formHash)
end

end # module OMJLIR
