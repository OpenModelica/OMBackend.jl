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

#= The domain level's classes and their expression form, its passes (rerolling, folding, alias elimination, semiLinear
   chains) and the causal level (elements, matching, scheduling with loops, tearing, solving for an unknown): moved
   from CodeGeneration's ArrayPreserveDE.jl (2026-11-01), unchanged. =#

struct NotSupported <: Exception
  msg::String
end

ns(msg::AbstractString) = throw(NotSupported(String(msg)))

abstract type IR end

struct Lit <: IR
  v::Any
end

struct Slot <: IR
  k::Int
end

struct TimeIR <: IR end

#= A variable element: state, state derivative (der), algebraic, discrete or parameter. =#
struct Ref <: IR
  name::String
  subs::Vector{IR}
  der::Bool
end

#= pre(x): the value before the current event. =#
struct Pre <: IR
  ref::Ref
end

#= A relation that generates events; id numbers it within its class template. =#
struct Rel <: IR
  op::Symbol
  lhs::IR
  rhs::IR
  id::Int
end

struct Op <: IR
  op::Symbol
  args::Vector{IR}
end

#= An event-generating function floor/ceil/trunc of q (_evfn); id and id + 1 are its crossing
   slots in the relation numbering of its template. =#
struct EvFn <: IR
  kind::Symbol
  arg::IR
  id::Int
end

"""
    irKey(x) -> String

The key of the expression `x`: the same for expressions of one form (a literal array by its identity), and the order
`_canonical` sorts terms by. Written into one buffer (`_irKey!`): a key built from the keys of its parts as strings took
MSL EngineV6's `_reroll` 0.66 s.
"""
irKey(x::IR)::String = sprint(_irKey!, x)

"`x`'s key (`irKey`) written to `io`."
function _irKey!(io::IO, x::Lit)::Nothing
  x.v isa AbstractArray ? print(io, "arr", objectid(x.v)) : show(io, x.v)
  return nothing
end
_irKey!(io::IO, x::Slot)::Nothing = print(io, "\$", x.k)
_irKey!(io::IO, ::TimeIR)::Nothing = print(io, "time")
function _irKey!(io::IO, x::Ref)::Nothing
  print(io, x.der ? "der(" : "", x.name, "[")
  _irKeys!(io, x.subs)
  print(io, "]", x.der ? ")" : "")
  return nothing
end
function _irKey!(io::IO, x::Pre)::Nothing
  print(io, "pre(")
  _irKey!(io, x.ref)
  print(io, ")")
  return nothing
end
function _irKey!(io::IO, x::Rel)::Nothing
  print(io, "rel", x.id, x.op, "(")
  _irKey!(io, x.lhs)
  print(io, ",")
  _irKey!(io, x.rhs)
  print(io, ")")
  return nothing
end
function _irKey!(io::IO, x::Op)::Nothing
  print(io, x.op, "(")
  _irKeys!(io, x.args)
  print(io, ")")
  return nothing
end
function _irKey!(io::IO, x::EvFn)::Nothing
  print(io, "ev", x.id, x.kind, "(")
  _irKey!(io, x.arg)
  print(io, ")")
  return nothing
end

"The keys of `xs` written to `io`, separated by commas."
function _irKeys!(io::IO, xs::Vector{IR})::Nothing
  for (k::Int, y::IR) in enumerate(xs)
    k > 1 && print(io, ",")
    _irKey!(io, y)
  end
  return nothing
end

#= Reductions kept as one: `Op(:reduce, [Lit(fold), Lit(slot), Lit(lo), Lit(hi), body])`, `fold` (`:+`, `:*`, `:min`,
   `:max`) of `body` over the values `lo:hi` of its slot (translate.jl `_keptReductionIRx`). =#

"The first slot of a reduction's iterator (`_reductionSlot`), those of reductions inside it below."
const REDUCTION_SLOT = -1_000_000

"The reduction `fold` of `body` over the values `lo:hi` of the slot `slot`."
_reduction(fold::Symbol, slot::Int, lo::Int, hi::Int, body::IR)::Op =
  Op(:reduce, IR[Lit(fold), Lit(slot), Lit(lo), Lit(hi), body])

"Whether `x` is a reduction kept as one (`_reduction`)."
_isReduction(x::IR)::Bool = x isa Op && x.op === :reduce

"Whether `x` holds a reduction kept as one."
_holdsReduction(x::IR)::Bool = x isa Op && (x.op === :reduce || any(_holdsReduction, x.args))

"A reduction's fold (`:+`, `:*`, `:min`, `:max`)."
_reductionFold(x::Op)::Symbol = (x.args[1]::Lit).v::Symbol

"A reduction's terms: its body at each value of its slot, in order."
function _reductionTerms(x::Op)::Vector{IR}
  local slot::Int = (x.args[2]::Lit).v::Int
  local (lo::Int, hi::Int) = ((x.args[3]::Lit).v::Int, (x.args[4]::Lit).v::Int)
  local at::Dict{Int, Int} = Dict{Int, Int}(slot => lo)
  local terms::Vector{IR} = Vector{IR}(undef, hi - lo + 1)
  for v::Int in lo:hi
    at[slot] = v
    terms[v - lo + 1] = _substSlots(x.args[5], at)
  end
  return terms
end

"""
`x` with its reductions kept as one written out (`_reductionTerms` folded by `Passes.balancedFold`, as a reduction of
an array literal is), those in their terms too.
"""
function _writtenOut(x::IR)::IR
  x isa Op || return x
  if x.op === :reduce
    local fold::Symbol = _reductionFold(x)
    return Passes.balancedFold((a::IR, b::IR) -> Op(fold, IR[a, b]), IR[_writtenOut(t) for t in _reductionTerms(x)])
  end
  return _holdsReduction(x) ? Op(x.op, IR[_writtenOut(a) for a in x.args]) : x
end

"""
`x` with the reductions kept as one that read the access of key `key` written out (`_writtenOut`): what `_solveFor`
solves through; the others as they are. Their accesses in the same order (`accesses!`).
"""
function _writtenOutReading(x::IR, key::String)::IR
  (x isa Op && _holdsReduction(x)) || return x
  x.op === :reduce && return _readsKey(x, key) ? _writtenOut(x) : x
  local args::Vector{IR} = IR[_writtenOutReading(a, key) for a in x.args]
  return all(k::Int -> args[k] === x.args[k], eachindex(args)) ? x : Op(x.op, args)
end

"""
Whether `x` is a body a reduction is kept with (`_keptReductionIRx`): literals, slots, time, variables' elements (their
subscripts of slots and literals) and pre() of them, through +, -, *, /, ^ and negation. No relation (one number for
all terms), no call (`_branchCallMemos` would compute it once for all terms), no reduction.
"""
function _reducibleBody(x::IR)::Bool
  (x isa Lit || x isa Slot || x isa TimeIR) && return true
  x isa Ref && return all(_reducibleSubscript, x.subs)
  x isa Pre && return all(_reducibleSubscript, x.ref.subs)
  x isa Op && return x.op in (:+, :-, :*, :/, :^, :neg) && all(_reducibleBody, x.args)
  return false
end

"Whether a subscript in a reduction's body is of literals and slots through +, - and *."
_reducibleSubscript(x::IR)::Bool = (x isa Lit && x.v isa Integer) || x isa Slot ||
  (x isa Op && x.op in (:+, :-, :*) && all(_reducibleSubscript, x.args))

"""
The variable accesses of an expression, in a fixed order (not those inside subscripts,
not pre values); a reduction kept as one's of each of its terms (`_reductionTerms`).
"""
function accesses!(acc::Vector{Ref}, x::IR)
  if x isa Ref
    push!(acc, x)
  elseif x isa Op && x.op === :reduce
    for t::IR in _reductionTerms(x)
      accesses!(acc, t)
    end
  elseif x isa Op
    for a in x.args
      accesses!(acc, a)
    end
  elseif x isa Rel
    accesses!(acc, x.lhs)
    accesses!(acc, x.rhs)
  elseif x isa EvFn
    accesses!(acc, x.arg)
  end
  return acc
end

"Whether `pred` holds for one of `x`'s accesses (`accesses!`, in that order), without a vector of them."
function _anyAccess(pred::F, @nospecialize(x::IR))::Bool where {F}
  x isa Ref && return pred(x)
  if x isa Op
    for a::IR in (x.op === :reduce ? _reductionTerms(x) : x.args)
      _anyAccess(pred, a) && return true
    end
    return false
  end
  x isa Rel && return _anyAccess(pred, x.lhs) || _anyAccess(pred, x.rhs)
  x isa EvFn && return _anyAccess(pred, x.arg)
  return false
end

"Whether `r`'s key (`irKey`) is `key`: written only where `key` begins as the key of an element of `r`'s variable does."
function _isKey(r::Ref, key::String)::Bool
  if r.der
    (startswith(key, "der(") && startswith(SubString(key, 5), r.name)) || return false
  else
    startswith(key, r.name) || return false
  end
  return irKey(r) == key
end

"Whether `x` reads the access of key `key`."
_readsKey(@nospecialize(x::IR), key::String)::Bool = _anyAccess((r::Ref) -> _isKey(r, key), x)

"Whether `x` and `y` have the same key (`irKey`), without the strings where they are one value or two slots."
function _sameKey(@nospecialize(x::IR), @nospecialize(y::IR))::Bool
  x === y && return true
  (x isa Slot && y isa Slot) && return false
  return irKey(x) == irKey(y)
end

"""
    SimVariable(simVar, names, value)

A variable of the simulation code (the front half): the variable, its elements' names
(row-major, as the frontend's `c[2].T`), and a parameter's value (a scalar, or an array row-major) as the lowering
evaluated it; `nothing` for another variable.
"""
struct SimVariable
  simVar::SimCode.SIMVAR
  names::Vector{String}
  value::Any
end

mutable struct VarInfo
  kind::Symbol            #= :state, :alg, :discrete or :param =#
  dims::Vector{Int}
  perPart::Vector{Int}    #= subscripts per cref part, root first =#
  offset::Int             #= first element in u, the algebraic buffer or the discrete buffer =#
  vtype::Symbol           #= :real, :int or :bool =#
  var::SimVariable
  #= first element in the generated code's buffer: `offset`, but for an algebraic variable the place the array code's
     layout gives it (`_algebraicCodeLayout!`: the variables a run of statements of one shape assigns or reads next to
     each other) =#
  codeOffset::Int
end

VarInfo(kind::Symbol, dims::Vector{Int}, perPart::Vector{Int}, offset::Int, vtype::Symbol, var::SimVariable) =
  VarInfo(kind, dims, perPart, offset, vtype, var, offset)

"""
    EqClass(lhs, rhs, nslots, domain, nrel, text, nsample)

An equation over a domain: its sides over iterator slots, the slots' values per instance (`domain`, nslots x
instances), its relations' and `sample()` calls' numbers per instance (a sample-defined Boolean, CDL Discrete's
`sampleTrigger = sample(t0, samplePeriod)`: true at its ticks), its text.
"""
struct EqClass
  lhs::IR
  rhs::IR
  nslots::Int
  domain::Matrix{Int}
  nrel::Int
  text::String
  nsample::Int
end

"An equation over a domain without `sample()` calls."
EqClass(lhs::IR, rhs::IR, nslots::Int, domain::Matrix{Int}, nrel::Int, text::String) = EqClass(lhs, rhs, nslots, domain, nrel, text, 0)

#= A when-equation over a domain: its condition and body (discrete assignments, reinits). =#
struct WhenClass
  cond::IR                               #= Op(:elsewhen, conditions) for when ... elsewhen =#
  #= (:assign, :reinit, :switch (a state set's reinit) or :call (a statement), target, value) =#
  body::Vector{Tuple{Symbol, Ref, IR}}
  starts::Vector{Int}                    #= where each branch's body begins =#
  nslots::Int
  domain::Matrix{Int}
  nrel::Int
  nsample::Int
  text::String
  everyEvent::Bool                       #= run at every pass of every event (SC.EQ_ATTR's everyEvent) =#
  everyChange::Bool                      #= run while its condition holds, not on its rise (SC.EQ_ATTR's everyChange) =#
end

#= Statements of an algorithm section. =#
abstract type Stmt end

struct SAssign <: Stmt
  target::Ref
  value::IR
end

"`pre(target) = value` at the initialization (an initial equation on pre() of a discrete variable)."
struct SPreStart <: Stmt
  target::Ref
  value::IR
end

struct SIf <: Stmt
  branches::Vector{Tuple{IR, Vector{Stmt}}}   #= else: condition Lit(true) =#
end

struct SFor <: Stmt
  slot::Int
  range::Vector{Int}
  body::Vector{Stmt}
end

struct SWhile <: Stmt
  cond::IR
  body::Vector{Stmt}
end

#= A when-statement: each branch has its condition value in wcond (ids within the template). =#
struct SWhen <: Stmt   #= branches (condition, body); ids: a condition slot per element of each branch =#
  branches::Vector{Tuple{IR, Vector{Stmt}}}
  ids::Vector{Vector{Int}}
end

struct SCall <: Stmt   #= a call without a result (a check, a table's validation) =#
  call::IR
end

struct SAssert <: Stmt
  cond::IR
  k::Int   #= in ASSERTS =#
  msg::IR  #= the message, evaluated when the assert fails =#
end

struct SBreak <: Stmt end

#= An algorithm section over a domain (a vectorized algorithm keeps its loop). =#
struct AlgClass
  body::Vector{Stmt}
  nslots::Int
  domain::Matrix{Int}
  nrel::Int
  nwhen::Int
  text::String
end

#= An assert over a domain: its condition (no events), level and texts. =#
struct AssertClass
  cond::IR
  warning::Bool
  nslots::Int
  domain::Matrix{Int}
  condition::String
  message::String
  msg::IR
end

"""
    DelaySite(base, nslots, domain, value, time)

A delay() call of a domain system's equations (`_numberDelays!`): `delay(value, time)` in a class of the domain
`domain` (`nslots` slots), each column an instance with a history of its own, `base + column` of the run's delay
state.
"""
struct DelaySite
  base::Int
  nslots::Int
  domain::Matrix{Int}
  value::IR
  time::IR
end

"""
An external object the code reads (`_objectRead`, `_objectElementRead`), made once per build: its label (the
parameter, `name[i,j]` for an element of an array of them), the parameter it is of, its constructor's call and its
destructor's name.
"""
struct ObjectSlot
  label::String
  param::String
  value::IR
  destructor::String
end

mutable struct Gen
  vars::Dict{String, VarInfo}
  nStates::Int
  nAlg::Int
  nDiscrete::Int
  params::Dict{String, Any}
  paramSyms::Dict{String, Symbol}
  structural::Set{String}   #= parameters the code depends on structurally (subscripts) =#
  classes::Vector{EqClass}
  initClasses::Vector{EqClass}
  algs::Vector{AlgClass}
  assertTexts::Vector{Tuple{String, String, Bool}}
  whens::Vector{WhenClass}
  asserts::Vector{AssertClass}
  relBase::Int              #= relation numbering of the class being generated =#
  relCount::Int
  sampleBase::Int           #= sample numbering of the when being generated =#
  sampleCount::Int
  tmpSlot::Int              #= temporary slots (expanded reductions, products): -1, -2, ... =#
  usesInitial::Bool
  discUnknown::Dict{Int, Int}  #= discrete element (offset) computed by an equation -> unknown id =#
  initAlgs::Vector{AlgClass}   #= initial algorithms (run once at the initialization) =#
  freeParams::Vector{String}   #= parameters with fixed = false: unknowns of the initialization =#
  initAsserts::Vector{AssertClass}   #= asserts of initial equations: checked once after the initialization =#
  functions::Dict{String, Int}  #= the model's Modelica functions (Julia name: dots as _) -> number of outputs =#
  derOf::Dict{String, String}   #= the states' derivative links (SimCode's STATE_DERIVATIVE entries): \$STATEDER.x -> x =#
  startComputed::Set{String}    #= parameters the translation has no value of (an impure call): computed at each start =#
  strings::Vector{Tuple{String, String}}  #= String parameters the code reads (name, translated value): the run state's slots =#
  #= the external objects the code reads: one object per build, an array's elements in row-major order =#
  objects::Vector{ObjectSlot}
  usesLeft::Bool   #= the code reads an algebraic variable's left limit at an event (pre() of it) =#
  delays::Vector{DelaySite}   #= the delay() calls of the equations and when-equations, numbered (`_numberDelays!`) =#
  usesHomotopy::Bool   #= the code calls homotopy(): the initialization's continuation in its λ (`homotopyStart!`) =#
  #= the record constants (DATA_STRUCTURE) whose bindings are record literals, by name: a partial application's bound
     record input (`_partialApplicationIRx`, `data = Medium.data`) =#
  records::Dict{String, SC.RECORD}
  #= OMJL's structural changes of the when bodies, numbered in their order (`Op(:structural)`, `_whenEffect`): an
     explicit transition's switch `(:transition, mode, :none)`, a recompilation `(:recompilation, component, type)`, the
     type of its new value (`:Real`, `:Integer`, `:Boolean`) =#
  structuralChanges::Vector{Tuple{Symbol, String, Symbol}}
  #= the functions called as impure (MLS 12.3; `_allOutputsCallIRx`): each call evaluated, none shared (`_shareCalls`) =#
  impure::Set{String}
  #= the functions' inverse annotations (`_functionInverses`): what `_solveFor` solves `y = f(..., u, ...)` for `u` by =#
  inverses::Dict{String, Vector{SC.FunctionInverse}}
  #= the parameters with fixed = false whose initial equations give them from the start time and parameters: their
     values at each start (`_startParameters!`, `Gen.startComputed`) =#
  startBindings::Dict{String, IR}
  #= the external objects by name, with the parameters their constructors read (`_objectDependencies!`) =#
  objectReads::Dict{String, Vector{String}}
  #= the external objects made at each start: their constructors read a parameter the start time gives (`_objectStructure!`) =#
  startObjects::Set{String}
  #= the objects found so far are classified (`_objectStructure!`): one found later (a binding's read, at the code's
     generation) is at once =#
  objectsClassified::Bool
  #= indices: the first of `objects` of each label and of each parameter (`_pushObject!`), the slot of each String
     parameter in `strings` (`_stringRead`), the symbols `paramSyms` took (`_paramValue!`) =#
  objectAt::Dict{String, Int}
  objectOfParam::Dict{String, Int}
  stringAt::Dict{String, Int}
  takenParamSyms::Set{Symbol}
  #= the algebraic variables whose elements are all time-invariant (`_algebraicCodeLayout!`): constant between events, as a
     parameter =#
  invariants::Set{String}
  #= the model's functions with, for each output, whether it is one Real (`_hoistFixed`) =#
  realOutputs::Dict{String, Vector{Bool}}
end

"Appends the external object `slot` to `g.objects`, with its indices (`Gen.objectAt`, `Gen.objectOfParam`)."
function _pushObject!(g::Gen, slot::ObjectSlot)::Int
  push!(g.objects, slot)
  local k::Int = length(g.objects)
  get!(g.objectAt, slot.label, k)
  get!(g.objectOfParam, slot.param, k)
  return k
end

"A relation of a template by its expression and scope (the iterators' slots, the element-wise dimensions)."
const RelationKey = Tuple{SC.Exp, Dict{String, Int}, Vector{Int}}

struct Ctx
  iters::Dict{String, Int}  #= frontend iterator name -> slot =#
  elem::Vector{Int}         #= slots of the element-wise dimensions =#
  nrel::Base.RefValue{Int}  #= relations numbered so far in this template =#
  noEvent::Bool
  nsam::Base.RefValue{Int}  #= sample() calls numbered so far in this template =#
  #= the relations numbered in this template: an equal relation in the same scope is the same relation, one slot
     (`toIR`) =#
  relations::Dict{RelationKey, IR}
  #= an initial algorithm's: its relations of continuous values literal, a tie to rounding the exact tie
     (`Op(:startRelation)`) =#
  atStart::Bool
end

Ctx(iters, elem) = Ctx(iters, elem, Base.RefValue(0), false, Base.RefValue(0), Dict{RelationKey, IR}(), false)

Ctx(iters, elem, nrel, noEvent) =
  Ctx(iters, elem, nrel, noEvent, Base.RefValue(0), Dict{RelationKey, IR}(), false)

_with(ctx::Ctx; elem = ctx.elem, noEvent = ctx.noEvent, atStart = ctx.atStart) =
  Ctx(ctx.iters, elem, ctx.nrel, noEvent, ctx.nsam, ctx.relations, atStart)

function _paramValue!(g::Gen, name::String)
  haskey(g.params, name) && return g.params[name]
  local v::SimVariable = g.vars[name].var
  local val::Any = v.value === nothing ? ns("the value of parameter $(name)") : v.value
  g.params[name] = val
  #= the name's symbol, numbered where another parameter's name gives the same (`c.k` and `c_k`: P_c_k) =#
  local base::String = string("P_", replace(name, r"[^A-Za-z0-9_]" => "_"))
  local sym::Symbol = Symbol(base)
  local k::Int = 1
  while sym in g.takenParamSyms
    k += 1
    sym = Symbol(base, "_", k)
  end
  g.paramSyms[name] = sym
  push!(g.takenParamSyms, sym)
  return val
end

const MATH_BUILTINS = Dict("sin" => :sin, "cos" => :cos, "tan" => :tan, "asin" => :asin,
                           "acos" => :acos, "atan" => :atan, "atan2" => :atan, "exp" => :exp,
                           "log" => :log, "log10" => :log10, "sqrt" => :sqrt, "abs" => :abs,
                           "sinh" => :sinh, "cosh" => :cosh, "tanh" => :tanh,
                           "min" => :min, "max" => :max, "sign" => :sign,
                           #= the frontend's positiveMax of a stream connection (inStream of three or more
                              connectors): max(flow, eps), as the scalar code (modelicaBuiltins.jl) =#
                           "OMCPositiveMax" => :max)

const MATH_WRAPPED = ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "log", "log10")

"""
Whether an expression varies continuously (states, algebraic variables, time). A relation and an event function are
constant between events (discrete-time, MLS 3.8: `(if x > 0.5 then 5 else 0) >= 5.0` is no continuous comparison, its
operand jumps at the relation's own event: a crossing relation of it never fired).
"""
function _continuous(g::Gen, x::IR)::Bool
  x isa TimeIR && return true
  x isa Ref && return g.vars[x.name].kind in (:state, :alg) || any(s -> _continuous(g, s), x.subs)
  x isa Op && return any(a -> _continuous(g, a), x.args)
  return false
end

function _substSlots(x::IR, vals::Dict{Int, Int})::IR
  if x isa Slot
    return haskey(vals, x.k) ? Lit(vals[x.k]) : x
  elseif x isa Ref
    return Ref(x.name, IR[_substSlots(s, vals) for s in x.subs], x.der)
  elseif x isa Pre
    return Pre(_substSlots(x.ref, vals))
  elseif x isa Rel
    return Rel(x.op, _substSlots(x.lhs, vals), _substSlots(x.rhs, vals), x.id)
  elseif x isa EvFn
    return EvFn(x.kind, _substSlots(x.arg, vals), x.id)
  elseif x isa Op
    local args = IR[_substSlots(a, vals) for a in x.args]
    #= {a, b, c}[2] is b =#
    if x.op === :index && length(args) == 2 && args[1] isa Op && args[1].op === :vect && args[2] isa Lit
      return args[1].args[args[2].v]
    end
    return Op(x.op, args)
  end
  return x
end

#= Domains: one column per instance, one row per slot (the first slot varies slowest). =#
const NO_SLOTS = Matrix{Int}(undef, 0, 1)

function _crossDomain(d::Matrix{Int}, vals::Vector{Int})::Matrix{Int}
  local out = Matrix{Int}(undef, size(d, 1) + 1, size(d, 2) * length(vals))
  local c = 0
  for j in 1:size(d, 2), v in vals
    c += 1
    out[1:(end - 1), c] = @view d[:, j]
    out[end, c] = v
  end
  return out
end

_crossDomain(d::Matrix{Int}, ranges::Vector{Vector{Int}}) = foldl(_crossDomain, ranges; init = d)

"""
Whether `x` calls a function (`:fcall`) and reads parameters only (`_parametersOnly`).
"""
function _callOfParameters(g::Gen, x::IR)::Bool
  _parametersOnly(g, x) || return false
  return _holdsFunctionCall(x)
end

"Whether `x` is or holds (through operators) a call of a Modelica function (`:fcall`)."
_holdsFunctionCall(x::IR)::Bool = x isa Op && (x.op === :fcall || any(_holdsFunctionCall, x.args))

"""
Whether x reads only literals, iterators and parameters (no variable, no time).
"""
function _parametersOnly(g::Gen, x::IR)::Bool
  (x isa Lit || x isa Slot) && return true
  x isa Ref && return g.vars[x.name].kind === :param && !x.der && all(s -> _parametersOnly(g, s), x.subs)
  x isa Op && return !(x.op in (:sample, :initial)) && all(a -> _parametersOnly(g, a), x.args)
  return false
end

"""
The value of an expression that depends only on slots and parameters, at a domain column; `structural`: the code
depends on the parameters it reads (they are not tunable). NotSupported for another expression (`_notStaticReason`);
`_staticValue` is the same without the throw.
"""
function _evalStatic(g::Gen, x::IR, d::Matrix{Int}, col::Int; structural::Bool = true)
  local value = _staticValue(g, x, d, col, structural)
  value === NOT_STATIC && ns(_notStaticReason(g, x))
  return value
end

"The value `_staticValue` gives for an expression that does not depend only on slots and parameters with values."
struct NotStatic end
const NOT_STATIC = NotStatic()

"""
The value of `x` at the column `col` of the domain `d` where it depends only on slots and parameters with a value
(`_evalStatic`), else `NOT_STATIC`. Throws nothing itself: an error of the evaluation (an index out of bounds, a domain
error) is the caller's.
"""
function _staticValue(g::Gen, x::IR, d::Matrix{Int}, col::Int, structural::Bool)
  x isa Lit && return x.v
  #= a reduction's slot (`_reduction`) has no value at a column =#
  x isa Slot && return x.k >= 1 ? d[x.k, col] : NOT_STATIC
  if x isa Ref
    (g.vars[x.name].kind === :param && !x.der) || return NOT_STATIC
    structural && push!(g.structural, x.name)
    _hasParamValue(g, x.name) || return NOT_STATIC
    local v = _paramValue!(g, x.name)
    isempty(x.subs) && return v
    local subs::Vector{Any} = _staticValues(g, x.subs, d, col, structural)
    any(s -> s === NOT_STATIC, subs) && return NOT_STATIC
    return v[subs...]
  end
  x isa Op || return NOT_STATIC
  local a::Vector{Any} = _staticValues(g, x.args, d, col, structural)
  any(v -> v === NOT_STATIC, a) && return NOT_STATIC
  #= a String parameter's translated value: the code depends on it =#
  x.op === :stringparam && (structural && push!(g.structural, a[3]); return a[2])
  x.op === :neg && return -a[1]
  x.op === :! && return !a[1]
  x.op === :&& && return a[1] && a[2]
  x.op === :|| && return a[1] || a[2]
  x.op === :if && return a[1] ? a[2] : a[3]
  x.op === :index && return a[1][a[2:end]...]
  x.op === :vect && return a
  #= an array by its elements, column-major, its dimensions first (`_valueIRx`) =#
  x.op === :arrayval && return length(a[1]) == 1 ? a[2:end] : reshape(a[2:end], a[1]...)
  #= the common operators without the lookup of their name in Base and the splat =#
  if length(a) == 2
    x.op === :+ && return a[1] + a[2]
    x.op === :- && return a[1] - a[2]
    x.op === :* && return a[1] * a[2]
    x.op === :/ && return a[1] / a[2]
  end
  _isBaseOp(x.op) || return NOT_STATIC
  return getfield(Base, x.op)(a...)
end

"The values of `xs` (`_staticValue`), up to the first that is `NOT_STATIC`."
function _staticValues(g::Gen, xs::Vector{IR}, d::Matrix{Int}, col::Int, structural::Bool)::Vector{Any}
  local values::Vector{Any} = Vector{Any}(undef, length(xs))
  for (k::Int, y::IR) in enumerate(xs)
    local v = _staticValue(g, y, d, col, structural)
    values[k] = v
    v === NOT_STATIC && return resize!(values, k)
  end
  return values
end

"Whether the operator `op` of a static expression is a function of Base (`_staticValue`): not `initial()`, `sample()`."
_isBaseOp(op::Symbol)::Bool = !(op in (:initial, :sample)) && isdefined(Base, op)

"Whether the parameter `name` has a value at the translation (`_paramValue!`)."
_hasParamValue(g::Gen, name::String)::Bool = haskey(g.params, name) || g.vars[name].var.value !== nothing

"""
Why `_staticValue` gives `NOT_STATIC` for `x`: the message of `_evalStatic`'s NotSupported, of the first part (in
evaluation order) it cannot evaluate.
"""
function _notStaticReason(g::Gen, x::IR)::String
  (x isa Lit || x isa Slot) && return ""
  if x isa Ref
    (g.vars[x.name].kind === :param && !x.der) || return "condition on variable $(x.name)"
    _hasParamValue(g, x.name) || return "the value of parameter $(x.name)"
    return _firstReason(g, x.subs)
  end
  x isa Op || return "condition not static"
  local inner::String = _firstReason(g, x.args)
  isempty(inner) || return inner
  x.op in (:stringparam, :neg, :!, :&&, :||, :if, :index, :vect, :arrayval) && return ""
  return _isBaseOp(x.op) ? "" : "condition $(x.op)() in an if-equation"
end

"The first reason of `xs` (`_notStaticReason`), or \"\"."
function _firstReason(g::Gen, xs::Vector{IR})::String
  for y in xs
    local r::String = _notStaticReason(g, y)
    isempty(r) || return r
  end
  return ""
end

"""
Whether a condition depends on loop indices and parameters only, by what `_evalStatic` evaluates (no call of a
Modelica function, `:fcall`: such a condition is evaluated when the model runs). Not a parameter with fixed = false:
the initialization computes it, so a condition on it is evaluated when the model runs (MSL DCPowerSupply's
`if cp then`, cp from an initial algorithm). Nor a parameter computed at each start (`startComputed`: the
translation has no value of it, an external call's): Buildings' weather reader's `canRepeatWeatherFile`, from the
file's time span (omc: a condition whose binding has an external call is not structural).
"""
_isStatic(g::Gen, x::IR)::Bool =
  x isa Lit || x isa Slot ||
  (x isa Ref && !x.der && g.vars[x.name].kind === :param && !(x.name in g.freeParams) && !(x.name in g.startComputed) &&
   all(s -> _isStatic(g, s), x.subs)) ||
  (x isa Op && !(x.op in (:initial, :sample, :fcall)) && all(a -> _isStatic(g, a), x.args))

"""
initial() activates a when at the initialization only as its condition (MLS 8.6, as
OpenModelica): inside an expression (initial() or x > 0.6) it is false.
"""
_topLevelInitial(x::IR) = (x isa Op && x.op === :initial) ? x : _noInitial(x)

"""
The condition elements of a when (one for a scalar condition).
"""
_condElements(c::IR)::Vector{IR} = (c isa Op && c.op === :elsewhen) ? IR[e for b in c.args for e in _condElements(b)] :
                                   (c isa Op && c.op === :vect) ? c.args : IR[c]

_noInitial(x::IR) = !(x isa Op) ? x : x.op === :initial ? Lit(false) : Op(x.op, IR[_noInitial(a) for a in x.args])

function _initAlgTargets(g::Gen, stmts::Vector{Stmt})
  for st in stmts
    if st isa SAssign
      (g.vars[st.target.name].kind === :discrete || st.target.name in g.freeParams) ||
        ns("initial algorithm assigns $(st.target.name), not a discrete variable or a parameter with fixed = false")
    elseif st isa SPreStart
      g.vars[st.target.name].kind === :discrete ||
        ns("pre() of $(st.target.name), not a discrete variable, given a value")
    elseif st isa SIf
      foreach(b -> _initAlgTargets(g, b[2]), st.branches)
    elseif st isa SFor || st isa SWhile
      _initAlgTargets(g, st.body)
    end
  end
end

"The terms of `t` into `terms`: a sum's, its nested sums' flattened; another expression itself."
function _sumTerms!(terms::Vector{IR}, t::IR)::Vector{IR}
  if t isa Op && t.op === :+
    for a::IR in t.args
      _sumTerms!(terms, a)
    end
  else
    push!(terms, t)
  end
  return terms
end

"""
Sums as sorted term lists, so connection sums that list their terms in another order share
a shape. A sum's terms are those of its nested sums, each canonical, sorted once (`sortperm`: equal keys in their
order, as a sort of each nested sum before gave). Sorted again at each level of a left-deep sum of N terms, it was
O(N^2 log N): the ladder's ground node of 3200 cells, 2.18 s of `_reroll`. The sorted terms are added as a balanced
tree (`Passes.balancedFold`); `_sumTerms!` flattens it as it does a chain.
"""
function _canonical(x::IR)::IR
  x isa Op || return x
  x.op === :+ || return Op(x.op, IR[_canonical(a) for a in x.args])
  local terms::Vector{IR} = IR[_canonical(t) for t in _sumTerms!(IR[], x)]
  #= each term's key once (sort!'s `by` computes it per comparison) =#
  local keys::Vector{String} = String[irKey(_abstracted(t, Int[])) for t in terms]
  local sorted::Vector{IR} = terms[sortperm(keys)]
  return Passes.balancedFold((a::IR, b::IR) -> Op(:+, IR[a, b]), sorted)
end

"""
Literal integer subscripts replaced by new slots (their values pushed to `vals`).
"""
function _abstracted(x::IR, vals::Vector{Int})::IR
  if x isa Ref
    local subs::Vector{IR} = Vector{IR}(undef, length(x.subs))
    for (k::Int, s::IR) in enumerate(x.subs)
      if s isa Lit && s.v isa Int
        push!(vals, s.v)
        subs[k] = Slot(length(vals))
      else
        subs[k] = s
      end
    end
    return Ref(x.name, subs, x.der)
  elseif x isa Pre
    return Pre(_abstracted(x.ref, vals))
  elseif x isa Rel
    local l = _abstracted(x.lhs, vals)
    return Rel(x.op, l, _abstracted(x.rhs, vals), x.id)
  elseif x isa EvFn
    return EvFn(x.kind, _abstracted(x.arg, vals), x.id)
  elseif x isa Op
    return Op(x.op, IR[_abstracted(a, vals) for a in x.args])
  end
  return x
end

"""
Scalar equations (no slots) that differ only in literal subscripts become one class.
"""
function _reroll(classes::Vector{EqClass})::Vector{EqClass}
  local out = EqClass[]
  local groups = Dict{String, Int}()
  local members = Vector{Tuple{IR, IR, Vector{Vector{Int}}, Int, String}}()
  for c in classes
    if c.nslots > 0 || c.nrel > 0 || c.nsample > 0
      push!(out, c)
      continue
    end
    local vals::Vector{Int} = Int[]
    local (l::IR, r::IR) = (_canonical(c.lhs), _canonical(c.rhs))
    local lhs::IR = _abstracted(l, vals)
    local lhsKey::String = irKey(lhs)
    #= a = b and b = a are one shape: the side of the smaller key first, its slots numbered first =#
    local rhsKey::String = irKey(_abstracted(r, Int[]))
    if lhsKey > rhsKey
      (l, r) = (r, l)
      empty!(vals)
      lhs = _abstracted(l, vals)
      lhsKey = rhsKey
    end
    local rhs::IR = _abstracted(r, vals)
    local key::String = lhsKey * "=" * irKey(rhs)
    local gi = get(groups, key, 0)
    if gi == 0
      push!(members, (lhs, rhs, [vals], c.nrel, c.text))
      groups[key] = length(members)
    else
      push!(members[gi][3], vals)
    end
  end
  for (lhs, rhs, vals, nrel, text) in members
    local nslots = length(vals[1])
    if nslots == 0
      for _ in vals
        push!(out, EqClass(lhs, rhs, 0, Matrix{Int}(undef, 0, 1), nrel, text))
      end
    else
      push!(out, EqClass(lhs, rhs, nslots, reduce(hcat, vals), nrel, text))
    end
  end
  return out
end

#= ---------------------------------------------------------------- element level =#

"""
An Integer subscript's value (`_intValue`), or why it has none: `reason` is empty for a value (then `value` holds it).
"""
struct IntValue
  value::Int
  reason::String
end

"An `IntValue` that holds a value."
_intOk(value::Int)::IntValue = IntValue(value, "")

"An `IntValue` without a value, for `reason`."
_intFailed(reason::String)::IntValue = IntValue(0, reason)

"Whether `v` holds a value."
_hasValue(v::IntValue)::Bool = isempty(v.reason)

"""
The value of the Integer subscript `x` at the column `col` of the domain `d` (`_evalInt`), or why it has none.
Throws nothing itself.
"""
function _intValue(g::Gen, @nospecialize(x::IR), d::Matrix{Int}, col::Int)::IntValue
  if x isa Lit
    x.v isa Integer || return _intFailed("non-integer subscript")
    return _intOk(Int(x.v))
  elseif x isa Slot
    return _intOk(d[x.k, col])
  elseif x isa Op
    #= an element of a literal index vector (`u[{1, 3}[\$i1]]`, a selection) =#
    if x.op === :index && x.args[1] isa Lit && x.args[1].v isa AbstractArray{<:Integer}
      local values = x.args[1].v
      local ks::Vector{Int} = Vector{Int}(undef, length(x.args) - 1)
      for k in 2:length(x.args)
        local v::IntValue = _intValue(g, x.args[k], d, col)
        _hasValue(v) || return v
        ks[k - 1] = v.value
      end
      (length(ks) == ndims(values) && checkbounds(Bool, values, ks...)) || return _intFailed("subscript out of range")
      return _intOk(Int(values[ks...]))
    end
    #= every operand evaluated (the first without a value gives its reason), the first two kept =#
    local left::Int = 0
    local right::Int = 0
    for k in eachindex(x.args)
      local v::IntValue = _intValue(g, x.args[k], d, col)
      _hasValue(v) || return v
      if k == 1
        left = v.value
      elseif k == 2
        right = v.value
      end
    end
    x.op === :neg && return _intOk(-left)
    x.op in (:+, :-, :*) || return _intFailed("subscript operator $(x.op)")
    length(x.args) >= 2 || throw(BoundsError(x.args, 2))
    x.op === :+ && return _intOk(left + right)
    x.op === :- && return _intOk(left - right)
    return _intOk(left * right)
  elseif x isa Ref
    local info = g.vars[x.name]
    (info.kind === :param && isempty(info.dims)) || return _intFailed("subscript depends on variable $(x.name)")
    push!(g.structural, x.name)
    _hasParamValue(g, x.name) || return _intFailed("the value of parameter $(x.name)")
    local v = _paramValue!(g, x.name)
    v isa Integer || return _intFailed("non-integer subscript $(x.name)")
    return _intOk(Int(v))
  end
  return _intFailed("subscript")
end

"The value of the Integer subscript `x` at the column `col` of the domain `d`; NotSupported where it has none (`_intValue`)."
function _evalInt(g::Gen, @nospecialize(x::IR), d::Matrix{Int}, col::Int)::Int
  local v::IntValue = _intValue(g, x, d, col)
  _hasValue(v) || ns(v.reason)
  return v.value
end

"""
The zero-based position (row-major) of the element of the variable `name` at the 1-based subscripts `idx`, or why there
is none. Throws nothing.
"""
function _offsetValue(info::VarInfo, idx::Vector{Int}, name::String)::IntValue
  length(idx) == length(info.dims) || return _intFailed("subscript count of $(name)")
  local off::Int = 0
  for (i, d) in zip(idx, info.dims)
    (1 <= i <= d) || return _intFailed("subscript $(i) out of 1:$(d) on $(name)")
    off = off * d + (i - 1)
  end
  return _intOk(off)
end

"""
Zero-based position of an element in a variable (row-major); subscripts 1-based. NotSupported where there is none
(`_offsetValue`).
"""
function _elementOffset(info::VarInfo, idx::Vector{Int}, name::String)::Int
  local v::IntValue = _offsetValue(info, idx, name)
  _hasValue(v) || ns(v.reason)
  return v.value
end

"""
The zero-based position of the element of `info` (the variable `name`) that the subscripts `subs` name at the column
`col` of the domain `d` (`_intValue`, `_offsetValue`), or why there is none; `idx` is scratch.
"""
function _elementValue(g::Gen, info::VarInfo, name::String, subs::Vector{IR}, d::Matrix{Int}, col::Int,
                       idx::Vector{Int})::IntValue
  resize!(idx, length(subs))
  for (k::Int, s::IR) in enumerate(subs)
    local v::IntValue = _intValue(g, s, d, col)
    _hasValue(v) || return v
    idx[k] = v.value
  end
  return _offsetValue(info, idx, name)
end

"The ids of the event sources (a relation `Rel`, an event-generating function `EvFn`) in an expression that `want` takes, into `ids`."
function _sourceIds!(ids::Set{Int}, x::IR, want::F)::Set{Int} where {F}
  if x isa EvFn
    want(x) && push!(ids, x.id)
    _sourceIds!(ids, x.arg, want)
  elseif x isa Op
    foreach(a::IR -> _sourceIds!(ids, a, want), x.args)
  elseif x isa Rel
    want(x) && push!(ids, x.id)
    _sourceIds!(ids, x.lhs, want)
    _sourceIds!(ids, x.rhs, want)
  elseif x isa Ref
    foreach(s::IR -> _sourceIds!(ids, s, want), x.subs)
  end
  return ids
end

"The ids of the event sources in statements that `want` takes, into `ids`."
function _sourceIds!(ids::Set{Int}, stmts::Vector{Stmt}, want::F)::Set{Int} where {F}
  for st in stmts
    st isa Union{SAssign, SPreStart} && _sourceIds!(ids, st.value, want)
    if st isa SIf || st isa SWhen
      for (c, b) in st.branches
        _sourceIds!(ids, c, want)
        _sourceIds!(ids, b, want)
      end
    end
    st isa SFor && _sourceIds!(ids, st.body, want)
    st isa SWhile && (_sourceIds!(ids, st.cond, want); _sourceIds!(ids, st.body, want))
    st isa SCall && _sourceIds!(ids, st.call, want)
    st isa SAssert && _sourceIds!(ids, st.cond, want)
  end
  return ids
end

"""
The slots of the relation numbering of the event sources `want` takes, `width` from each id (an event-generating
function has two crossing functions): each template's ids at each column of its domain from its base.
"""
function _sourceSlots(g::Gen, nRelTotal::Int, relBases::Vector{Int}, whenRelBases::Vector{Int}, algRelBases::Vector{Int},
                      want::F, width::Int)::BitVector where {F}
  local slots::BitVector = falses(nRelTotal)
  local mark!::Function = function (ids::Set{Int}, base::Int, nrel::Int, ncols::Int)
    for col in 1:ncols, id in ids, k in id:(id + width - 1)
      slots[base + (col - 1) * nrel + k] = true
    end
  end
  for (ci, c) in enumerate(g.classes)
    c.nrel == 0 || mark!(_sourceIds!(_sourceIds!(Set{Int}(), c.lhs, want), c.rhs, want), relBases[ci], c.nrel, size(c.domain, 2))
  end
  for (wi, w) in enumerate(g.whens)
    w.nrel == 0 && continue
    local ids::Set{Int} = _sourceIds!(Set{Int}(), w.cond, want)
    foreach(b::Tuple{Symbol, Ref, IR} -> _sourceIds!(ids, b[3], want), w.body)
    mark!(ids, whenRelBases[wi], w.nrel, size(w.domain, 2))
  end
  for (ai, a) in enumerate(g.algs)
    a.nrel == 0 || mark!(_sourceIds!(Set{Int}(), a.body, want), algRelBases[ai], a.nrel, size(a.domain, 2))
  end
  return slots
end

"""
The first slot of each slot's equation instance in the relation numbering: a class's, a when-equation's or an
algorithm's at one column of its domain, whose relations are the slots from its base (`base + (col - 1) * nrel + id`).
The relations of one instance (an if-expression's conditions) have the same; a slot of no instance its own.
"""
function _relationInstances(g::Gen, nRelTotal::Int, relBases::Vector{Int}, whenRelBases::Vector{Int},
                            algRelBases::Vector{Int})::Vector{Int}
  local first::Vector{Int} = collect(1:nRelTotal)
  local mark!::Function = function (base::Int, nrel::Int, ncols::Int)
    for col in 1:ncols, id in 1:nrel
      first[base + (col - 1) * nrel + id] = base + (col - 1) * nrel + 1
    end
  end
  for (ci, c) in enumerate(g.classes)
    c.nrel == 0 || mark!(relBases[ci], c.nrel, size(c.domain, 2))
  end
  for (wi, w) in enumerate(g.whens)
    w.nrel == 0 || mark!(whenRelBases[wi], w.nrel, size(w.domain, 2))
  end
  for (ai, a) in enumerate(g.algs)
    a.nrel == 0 || mark!(algRelBases[ai], a.nrel, size(a.domain, 2))
  end
  return first
end

"""
The slots of the relation numbering that are relations (`_rel`, `p.rel`), not an event-generating function's two
crossing functions (`_evfn`).
"""
_relationSlots(g::Gen, nRelTotal::Int, relBases::Vector{Int}, whenRelBases::Vector{Int}, algRelBases::Vector{Int})::BitVector =
  .!_sourceSlots(g, nRelTotal, relBases, whenRelBases, algRelBases, (x::IR) -> x isa EvFn, 2)

"The slots of the relation numbering that are relations of time and an expression of the events (`_isTimeRelation`)."
_timeRelationSlots(g::Gen, nRelTotal::Int, relBases::Vector{Int}, whenRelBases::Vector{Int}, algRelBases::Vector{Int})::BitVector =
  _sourceSlots(g, nRelTotal, relBases, whenRelBases, algRelBases, (x::IR) -> x isa Rel && _isTimeRelation(g, x), 1)

"""
Whether the relation `x` is of `time` and an expression that changes only at events: a time event at its exact time.
A parameter expression (`time > 0.6`), or arithmetic of parameters, discrete variables and pre() (`_eventConstant`,
OpenModelica's `timeEventTrigger`): `time < T0 + Trising` with T0 a when-equation's. With the hysteresis of a state
event, 1e-10 (1 + |time|), such a relation changed 1e-10 s late: after the end of MSL Spice3 Inverter's run of
1e-11 s, its V_pulse sources ramping on to 200 V instead of 5 V.
"""
_isTimeRelation(g::Gen, x::Rel)::Bool =
  (x.lhs isa TimeIR && _timeEventOperand(g, x.rhs)) || (x.rhs isa TimeIR && _timeEventOperand(g, x.lhs))

"What a relation of `time` is a time event against (`_isTimeRelation`)."
_timeEventOperand(g::Gen, x::IR)::Bool = _parametersOnly(g, x) || _eventConstant(g, x)

"""
Whether `x` changes only at events: literals, iterators, parameters, discrete variables, pre() of a variable,
time-invariant algebraic variables once they are known (`Gen.invariants`: MSL Pulse's `time < T_start + T_width` with
`T_width = period * width / 100`, whose falling edge came 1e-10 (1 + |time|) late), and their sums, differences, products, quotients and powers (OpenModelica's `isEventConstantExp`).
"""
function _eventConstant(g::Gen, x::IR)::Bool
  (x isa Lit || x isa Slot || x isa Pre) && return true
  x isa Ref && return (g.vars[x.name].kind in (:param, :discrete) || x.name in g.invariants) && !x.der &&
    all(s::IR -> _eventConstant(g, s), x.subs)
  x isa Op && return x.op in (:+, :-, :*, :/, :^) && all(a::IR -> _eventConstant(g, a), x.args)
  return false
end

"""
Whether an expression varies in time other than through the unknowns it reads: time, a state, a discrete variable
(changed at events), a relation or event-generating function, pre(), sample(), initial(), delay() (its history).
"""
function _readsDynamic(g::Gen, x::IR)::Bool
  (x isa TimeIR || x isa Pre || x isa Rel || x isa EvFn) && return true
  x isa Ref && return g.vars[x.name].kind in (:state, :discrete) || x.der || any(s::IR -> _readsDynamic(g, s), x.subs)
  x isa Op && return x.op in (:sample, :sampleof, :initial, :delay) || any(a::IR -> _readsDynamic(g, a), x.args)
  return false
end

"The operators `_folded` evaluates on literal arguments."
const _FOLDABLE = Set{Symbol}([:+, :-, :*, :/, :^, :(==), :!=, :<, :<=, :>, :>=, :!, :min, :max, :abs])

"""
`x` with the operations on literals evaluated and an if-expression of a literal condition its branch: an inlined call's
structural choices (MSL MultiBody's gravity, `if 2 == 2 then g * normalizeWithAssert({0, -1, 0}) else ...` of the
positions, read the positions only in the branch never taken: time-dependent, it was evaluated in every right-hand
side).
"""
function _folded(x::IR)::IR
  if x isa Op
    local args::Vector{IR} = IR[_folded(a) for a in x.args]
    local literal::Function = (a::IR) -> a isa Lit && a.v isa Number
    if x.op === :if && args[1] isa Lit && args[1].v isa Bool
      return args[1].v ? args[2] : args[3]
    elseif x.op in (:&&, :||) && all(a::IR -> a isa Lit && a.v isa Bool, args)
      return Lit(x.op === :&& ? all(a::IR -> a.v, args) : any(a::IR -> a.v, args))
    elseif x.op === :neg && literal(args[1])
      return Lit(-args[1].v)
    elseif x.op in _FOLDABLE && all(literal, args)
      return Lit(getfield(Base, x.op)(Any[a.v for a in args]...))
    end
    return Op(x.op, args)
  elseif x isa Ref
    return Ref(x.name, IR[_folded(s) for s in x.subs], x.der)
  elseif x isa Rel
    return Rel(x.op, _folded(x.lhs), _folded(x.rhs), x.id)
  elseif x isa EvFn
    return EvFn(x.kind, _folded(x.arg), x.id)
  end
  return x
end

#= ---------------------------------------------------------------- aliases =#

"""
`e`'s terms of a sum (through +, binary - and negation) into `acc` as (negated, term); false past four terms.
"""
function _signedTerms!(acc::Vector{Tuple{Bool, IR}}, e::IR, negated::Bool)::Bool
  length(acc) > 3 && return false
  if e isa Op && e.op === :+
    return all(a::IR -> _signedTerms!(acc, a, negated), e.args)
  elseif e isa Op && e.op === :- && length(e.args) == 2
    return _signedTerms!(acc, e.args[1], negated) && _signedTerms!(acc, e.args[2], !negated)
  elseif e isa Op && e.op === :neg
    return _signedTerms!(acc, e.args[1], !negated)
  end
  push!(acc, (negated, e))
  return true
end

"""
    _aliasTerms(c) -> Union{Nothing, Tuple{Ref, Ref, Bool}}

The two variables of an alias equation `x = y` or `x = -y` (also written `x - y = 0`, `0 = x + y`): `lhs - rhs` the
signed sum of two plain references (not under der); whether `x = -y`.
"""
function _aliasTerms(c::EqClass)::Union{Nothing, Tuple{Ref, Ref, Bool}}
  local terms::Vector{Tuple{Bool, IR}} = Tuple{Bool, IR}[]
  (_signedTerms!(terms, c.lhs, false) && _signedTerms!(terms, c.rhs, true)) || return nothing
  filter!(t::Tuple{Bool, IR} -> !_isLit(t[2], 0.0), terms)
  length(terms) == 2 || return nothing
  local (n1::Bool, x::IR) = terms[1]; local (n2::Bool, y::IR) = terms[2]
  (x isa Ref && y isa Ref && !x.der && !y.der) || return nothing
  return (x, y, n1 == n2)
end

"The variables the initial algorithms assign (`which`: those of the algorithms it marks)."
function _initAlgAssigned(g::Gen, which::BitVector = trues(length(g.initAlgs)))::Set{String}
  local names::Set{String} = Set{String}()
  for (k::Int, a::AlgClass) in enumerate(g.initAlgs)
    which[k] && _assignedIn!(names, a.body, false)
  end
  return names
end

"The variables the statements `stmts` assign (nested ones too; in when-statements if `inWhens`), into `names`."
function _assignedIn!(names::Set{String}, stmts::Vector{Stmt}, inWhens::Bool)::Nothing
  for st::Stmt in stmts
    st isa SAssign && push!(names, st.target.name)
    if st isa SIf || (inWhens && st isa SWhen)
      for b::Tuple{IR, Vector{Stmt}} in st.branches
        _assignedIn!(names, b[2], inWhens)
      end
    end
    (st isa SFor || st isa SWhile) && _assignedIn!(names, st.body, inWhens)
  end
  return nothing
end

"The targets of the assignments in `stmts` (nested ones too, not in when-statements), into `targets`."
function _assignedTargets!(targets::Vector{Ref}, stmts::Vector{Stmt})::Vector{Ref}
  for st::Stmt in stmts
    st isa SAssign && push!(targets, st.target)
    st isa SIf && foreach((b::Tuple{IR, Vector{Stmt}}) -> _assignedTargets!(targets, b[2]), st.branches)
    (st isa SFor || st isa SWhile) && _assignedTargets!(targets, st.body)
  end
  return targets
end

"""
    _parameterAlgorithms(g) -> BitVector

The initial algorithms that compute parameters and discrete values from parameters: they assign parameters, discrete
variables (their initial value or pre() of it) no lifted cluster of discrete equations assigns, and the local of a
tuple-valued call only, and read literals, iterators, parameters and discrete values, each parameter with fixed = false
and each discrete value (or pre() of one) among them one such an algorithm assigns. They run before the initial
system, which reads what they assign (MSL Engine1b_analytic: `rodLength = length(rRod_ia)`, `length = rodLength`, then
the initial equation `positiveBranch = selectBranch(length, ...)`; MSL Noise's `r_raw = generator.random(pre(state))`,
read by Variance's `mu = u`). The others run after it. They may read the start time (`parameterAlgorithms!`'s t),
call integer() and check with assert(): CDL Logical.Sources.Pulse computes its first sample t0 and its output y from
`time`; run after the initial system, a Derivative block's `x = u - T*y_start/k` read y false (CDL PID: D.y = 10
at t = 0, omc 0).
"""
function _parameterAlgorithms(g::Gen)::BitVector
  local early::BitVector = falses(length(g.initAlgs))
  #= the discrete variables of lifted clusters: their initialized values come with the clusters (`initialClusters!`) =#
  local clusterNames::Set{String} = Set{String}()
  for w::WhenClass in g.whens, (kind::Symbol, target::Ref, _) in w.body
    (w.everyEvent && kind === :assign) && push!(clusterNames, target.name)
  end
  local isDiscrete::Function = (r::Ref) -> _isVarKind(g, r, :discrete)
  local isParam::Function = (r::Ref) -> _isVarKind(g, r, :param)
  local reads::Vector{Vector{Ref}} = Vector{Ref}[Ref[] for _ in g.initAlgs]
  local readable::Function = (r::Ref) -> isParam(r) || isDiscrete(r)
  local candidate::BitVector = BitVector([_parameterAlgorithmBody!(reads[k], a.body, g, clusterNames) && all(readable, reads[k])
                                          for (k::Int, a::AlgClass) in enumerate(g.initAlgs)])
  #= a parameter with fixed = false or a discrete value it reads: assigned by such an algorithm (a fixed point, from
     all candidates); a parameter with fixed = false by such algorithms only (one assigns `r[1] = s` after the system,
     another `r[2] = r[1] + 1` would read r[1] before) =#
  early .= candidate
  local changed::Bool = true
  while changed
    local known::Set{String} = _initAlgAssigned(g, early)
    local late::Set{String} = _initAlgAssigned(g, .!early)
    local given::Function = (r::Ref) -> !(r.name in g.freeParams || isDiscrete(r)) ||
      (r.name in known && !(r.name in g.freeParams && r.name in late))
    local next::BitVector = BitVector([early[k] && all(given, reads[k]) for k in eachindex(early)])
    changed = next != early
    early .= next
  end
  return early
end

"Whether `r` is a variable of `kind` of `g` (`:param`, `:discrete`), not its derivative."
_isVarKind(g::Gen, r::Ref, kind::Symbol)::Bool = g.vars[r.name].kind == kind && !r.der

"""
    _parameterAlgorithmBody!(acc, body, g, clusterNames) -> Bool

Whether the statements `body` of an initial algorithm can be a parameter algorithm (`_parameterAlgorithms`): each
assigns a parameter or a discrete variable no lifted cluster assigns (`clusterNames`), or sets a tuple call's local.
The references they read go into `acc`.
"""
function _parameterAlgorithmBody!(acc::Vector{Ref}, body::Vector{Stmt}, g::Gen, clusterNames::Set{String})::Bool
  for st::Stmt in body
    local ok::Bool = if st isa SAssign || st isa SPreStart
      local target::Ref = st.target
      (_isVarKind(g, target, :param) || (_isVarKind(g, target, :discrete) && !(target.name in clusterNames))) &&
        all(s::IR -> _parameterAlgorithmReads!(acc, s), target.subs) && _parameterAlgorithmReads!(acc, st.value)
    elseif st isa SIf
      all(b::Tuple{IR, Vector{Stmt}} -> _parameterAlgorithmReads!(acc, b[1]) &&
                                        _parameterAlgorithmBody!(acc, b[2], g, clusterNames), st.branches)
    elseif st isa SFor
      _parameterAlgorithmBody!(acc, st.body, g, clusterNames)
    elseif st isa SCall && st.call isa Op && st.call.op === :setlocal
      #= the local of a tuple-valued call, its outputs assigned from it: (cr, c0, c1) = f(...) (MSL
         Blocks.Continuous.Filter's coefficients, read by its steady-state initial equations der(x) = 0) =#
      _parameterAlgorithmReads!(acc, st.call)
    elseif st isa SAssert
      #= a check of what it computed (CDL Logical.Sources.Pulse's t0 <= time < t1) =#
      _parameterAlgorithmReads!(acc, st.cond) && _parameterAlgorithmReads!(acc, st.msg)
    else
      false
    end
    ok || return false
  end
  return true
end

"""
    _parameterAlgorithmReads!(acc, x) -> Bool

The references the expression `x` of a parameter algorithm reads, into `acc`; false when `x` holds anything but
literals, time, iterators, references, pre(), relations, integer()/floor() and operators other than sample() and
initial(). Subscripts and the
operands of a relation are collected without that check.
"""
function _parameterAlgorithmReads!(acc::Vector{Ref}, x::IR)::Bool
  if x isa Ref
    push!(acc, x)
    for s::IR in x.subs
      _parameterAlgorithmReads!(acc, s)
    end
  elseif x isa Pre
    _parameterAlgorithmReads!(acc, x.ref)
  elseif x isa Rel
    _parameterAlgorithmReads!(acc, x.lhs)
    _parameterAlgorithmReads!(acc, x.rhs)
  elseif x isa Op
    x.op in (:sample, :initial) && return false
    all(a::IR -> _parameterAlgorithmReads!(acc, a), x.args) || return false
  elseif x isa EvFn
    #= integer(), floor(): at the start no event =#
    return _parameterAlgorithmReads!(acc, x.arg)
  elseif !(x isa Lit || x isa Slot || x isa TimeIR)
    return false
  end
  return true
end

"""
The parameters with fixed = false the initial system solves for: those the parameter algorithms
(`_parameterAlgorithms`) do not compute before it.
"""
_initialFreeParams(g::Gen)::Set{String} =
  setdiff(Set{String}(g.freeParams), _initAlgAssigned(g, _parameterAlgorithms(g)))

"The variables algorithms (also initial ones) and when-equations assign."
function _assignedNames(g::Gen)::Set{String}
  local names::Set{String} = Set{String}()
  for a::AlgClass in g.algs
    _assignedIn!(names, a.body, true)
  end
  for a::AlgClass in g.initAlgs
    _assignedIn!(names, a.body, true)
  end
  for w in g.whens, (_, target, _) in w.body
    push!(names, target.name)
  end
  return names
end

"""
    _numberDelays!(g) -> Int

The delay() calls of the equations and the when-equations' bodies numbered (`Gen.delays`, a `DelaySite` each): each
call's `Op(:delay)` given its base, the run's histories `base + column` its instances'. After the passes (the
classes as the code generation takes them); the number of histories. A call elsewhere (an algorithm, an assert, an
initial equation, a parameter's binding) keeps the base -1, which the code generation refuses. NotSupported for a
relation or an event function in a call's argument or delay time (its events are not numbered here).
"""
function _numberDelays!(g::Gen)::Int
  empty!(g.delays)
  for (k::Int, c::EqClass) in enumerate(g.classes)
    local lhs::IR = _numberedDelays!(g, c.lhs, c.nslots, c.domain)
    local rhs::IR = _numberedDelays!(g, c.rhs, c.nslots, c.domain)
    g.classes[k] = EqClass(lhs, rhs, c.nslots, c.domain, c.nrel, c.text, c.nsample)
  end
  for (k::Int, w::WhenClass) in enumerate(g.whens)
    local body::Vector{Tuple{Symbol, Ref, IR}} =
      Tuple{Symbol, Ref, IR}[(kind, target, _numberedDelays!(g, value, w.nslots, w.domain))
                             for (kind, target, value) in w.body]
    g.whens[k] = WhenClass(w.cond, body, w.starts, w.nslots, w.domain, w.nrel, w.nsample, w.text, w.everyEvent, w.everyChange)
  end
  return isempty(g.delays) ? 0 : g.delays[end].base + size(g.delays[end].domain, 2)
end

"`x` with its delay() calls numbered as those of a class of the domain `domain` (`_numberDelays!`), the inner first."
function _numberedDelays!(g::Gen, x::IR, nslots::Int, domain::Matrix{Int})::IR
  if x isa Op
    local args::Vector{IR} = IR[_numberedDelays!(g, a, nslots, domain) for a in x.args]
    x.op === :delay || return Op(x.op, args)
    (_holdsEvent(args[2]) || _holdsEvent(args[3])) && ns("a relation or an event function in delay()")
    local base::Int = isempty(g.delays) ? 0 : g.delays[end].base + size(g.delays[end].domain, 2)
    push!(g.delays, DelaySite(base, nslots, domain, args[2], args[3]))
    return Op(:delay, IR[Lit(base), args[2], args[3]])
  elseif x isa Rel
    return Rel(x.op, _numberedDelays!(g, x.lhs, nslots, domain), _numberedDelays!(g, x.rhs, nslots, domain), x.id)
  elseif x isa EvFn
    return EvFn(x.kind, _numberedDelays!(g, x.arg, nslots, domain), x.id)
  end
  return x
end

"Whether `x` holds a relation or an event function (an event of its own)."
function _holdsEvent(x::IR)::Bool
  x isa Union{Rel, EvFn} && return true
  x isa Op && return any(_holdsEvent, x.args)
  return false
end

"""
`x` with every read of an alias member as ±its root (`alias`: member => (root, negated)); the same subscripts.
"""
function _substituted(x::IR, alias::Dict{String, Tuple{String, Bool}})::IR
  if x isa Ref
    local subs::Vector{IR} = IR[_substituted(s, alias) for s in x.subs]
    local a::Union{Nothing, Tuple{String, Bool}} = x.der ? nothing : get(alias, x.name, nothing)
    a === nothing && return Ref(x.name, subs, x.der)
    local root::Ref = Ref(a[1], subs, false)
    return a[2] ? Op(:neg, IR[root]) : root
  elseif x isa Pre
    local b::Union{Nothing, Tuple{String, Bool}} = get(alias, x.ref.name, nothing)
    b === nothing && return x
    local before::Pre = Pre(Ref(b[1], x.ref.subs, false))
    return b[2] ? Op(:neg, IR[before]) : before
  elseif x isa Op
    return Op(x.op, IR[_substituted(y, alias) for y in x.args])
  elseif x isa Rel
    return Rel(x.op, _substituted(x.lhs, alias), _substituted(x.rhs, alias), x.id)
  elseif x isa EvFn
    return EvFn(x.kind, _substituted(x.arg, alias), x.id)
  end
  return x
end

"An assignment's target with the reads in its subscripts substituted (`_substituted`)."
_substitutedTarget(t::Ref, alias::Dict{String, Tuple{String, Bool}})::Ref =
  Ref(t.name, IR[_substituted(s, alias) for s in t.subs], t.der)

"A statement with its reads substituted (`_substituted`)."
function _substituted(st::Stmt, alias::Dict{String, Tuple{String, Bool}})::Stmt
  local body::Function = (b::Vector{Stmt}) -> Stmt[_substituted(x, alias) for x in b]
  st isa SAssign && return SAssign(_substitutedTarget(st.target, alias), _substituted(st.value, alias))
  st isa SPreStart && return SPreStart(_substitutedTarget(st.target, alias), _substituted(st.value, alias))
  st isa SIf && return SIf(Tuple{IR, Vector{Stmt}}[(_substituted(c, alias), body(b)) for (c, b) in st.branches])
  st isa SFor && return SFor(st.slot, st.range, body(st.body))
  st isa SWhile && return SWhile(_substituted(st.cond, alias), body(st.body))
  st isa SWhen && return SWhen(Tuple{IR, Vector{Stmt}}[(_substituted(c, alias), body(b)) for (c, b) in st.branches], st.ids)
  st isa SCall && return SCall(_substituted(st.call, alias))
  st isa SAssert && return SAssert(_substituted(st.cond, alias), st.k, _substituted(st.msg, alias))
  return st
end

"""
    _eliminateAliases!(g) -> Int

Alias variables read through one representative, so the equations compute each alias set once (MSL connections:
`frame_b.r_0 = frame_a.r_0`, flange chains). A pair: two real variables of the same dimensions whose alias equations
(`_aliasTerms`, the same subscripts on both, no relations) cover every element once; the pairs join sets (signed
union-find), each rooted at its state or parameter, else at an algebraic variable (a set with two of them, a discrete
variable or one an algorithm or a when-equation assigns: not joined). Every read of another member becomes ±its
root's, in the equations, when-equations, algorithms and asserts; one alias equation per member, `member = ±root`,
still gives its value (the results, the initial equations). The initial equations read the members as written: read
through the root, a fixed start on an alias of a free parameter (`y = k`, `y(start = 3, fixed = true)`) became an
initial equation of the parameter, which OpenModelica leaves at its start. Returns the number of members read through
their roots.
"""
function _eliminateAliases!(g::Gen)::Int
  local assigned::Set{String} = _assignedNames(g)
  local eligible::Function = function (name::String)
    local info::VarInfo = g.vars[name]
    return info.kind in (:state, :param, :alg) && info.vtype === :real && !(name in assigned)
  end
  local known::Function = (name::String) -> g.vars[name].kind !== :alg
  #= the pairs: (x, y) by name => (negated, classes, the elements of x they cover) =#
  local pairs::Dict{Tuple{String, String}, Tuple{Bool, Vector{Int}, Vector{Int}}} = Dict{Tuple{String, String}, Tuple{Bool, Vector{Int}, Vector{Int}}}()
  local conflicting::Set{Tuple{String, String}} = Set{Tuple{String, String}}()
  local idx::Vector{Int} = Int[]
  for (ci, c) in enumerate(g.classes)
    c.nrel == 0 || continue
    local terms::Union{Nothing, Tuple{Ref, Ref, Bool}} = _aliasTerms(c)
    terms === nothing && continue
    local (x::Ref, y::Ref, negated::Bool) = terms
    (x.name != y.name && eligible(x.name) && eligible(y.name) && !(known(x.name) && known(y.name))) || continue
    local ix::VarInfo = g.vars[x.name]
    (ix.dims == g.vars[y.name].dims && length(x.subs) == length(y.subs) &&
     all(k::Int -> _sameKey(x.subs[k], y.subs[k]), eachindex(x.subs))) || continue
    local covered::Vector{Int} = Vector{Int}(undef, size(c.domain, 2))
    local complete::Bool = true
    for j in 1:size(c.domain, 2)
      local offset::IntValue = _elementValue(g, ix, x.name, x.subs, c.domain, j, idx)
      _hasValue(offset) || (complete = false; break)
      covered[j] = offset.value + 1
    end
    complete || continue
    local key::Tuple{String, String} = x.name < y.name ? (x.name, y.name) : (y.name, x.name)
    local entry::Tuple{Bool, Vector{Int}, Vector{Int}} = get!(() -> (negated, Int[], Int[]), pairs, key)
    entry[1] == negated || (push!(conflicting, key); continue)
    push!(entry[2], ci)
    append!(entry[3], covered)
  end
  #= the sets: a signed union-find over the pairs that cover their variables, at most one state or parameter each =#
  local parent::Dict{String, String} = Dict{String, String}(); local flip::Dict{String, Bool} = Dict{String, Bool}()
  local hasKnown::Dict{String, Bool} = Dict{String, Bool}()
  local find!::Function = function (v::String)
    haskey(parent, v) || (parent[v] = v; flip[v] = false; hasKnown[v] = known(v))
    local path::Vector{String} = String[]
    local r::String = v
    while parent[r] != r
      push!(path, r)
      r = parent[r]
    end
    #= compressed: each on the path straight to the root, its sign relative to it =#
    for w in reverse(path)
      parent[w] == r && continue
      flip[w] = xor(flip[w], flip[parent[w]])
      parent[w] = r
    end
    return (r, v == r ? false : flip[v])
  end
  local tree::Vector{Tuple{String, String, Bool, Vector{Int}}} = Tuple{String, String, Bool, Vector{Int}}[]
  for key in sort!(collect(keys(pairs)))
    key in conflicting && continue
    local (negated::Bool, classes::Vector{Int}, covered::Vector{Int}) = pairs[key]
    local n::Int = isempty(g.vars[key[1]].dims) ? 1 : prod(g.vars[key[1]].dims)
    (length(covered) == n && sort(covered) == 1:n) || continue
    local (ra::String, fa::Bool) = find!(key[1]); local (rb::String, fb::Bool) = find!(key[2])
    (ra == rb || (hasKnown[ra] && hasKnown[rb])) && continue
    #= a = ±b: the root of b's set under a's, its sign so that b's members keep theirs =#
    parent[rb] = ra
    flip[rb] = xor(fa, fb, negated)
    hasKnown[ra] = hasKnown[ra] || hasKnown[rb]
    push!(tree, (key[1], key[2], negated, classes))
  end
  isempty(tree) && return 0
  #= each set rooted at its state or parameter, else its first algebraic variable by name; the members by a walk from
     there, each computed by the alias equations of the pair it was reached by =#
  local adjacent::Dict{String, Vector{Tuple{String, Bool, Vector{Int}}}} = Dict{String, Vector{Tuple{String, Bool, Vector{Int}}}}()
  for (a, b, negated, classes) in tree
    push!(get!(() -> Tuple{String, Bool, Vector{Int}}[], adjacent, a), (b, negated, classes))
    push!(get!(() -> Tuple{String, Bool, Vector{Int}}[], adjacent, b), (a, negated, classes))
  end
  local members::Dict{String, Vector{String}} = Dict{String, Vector{String}}()
  foreach(v::String -> push!(get!(() -> String[], members, first(find!(v))), v), sort!(collect(keys(adjacent))))
  local alias::Dict{String, Tuple{String, Bool}} = Dict{String, Tuple{String, Bool}}()
  local computing::Vector{Tuple{String, Vector{Int}}} = Tuple{String, Vector{Int}}[]
  for (_, vs) in sort!(collect(members); by = first)
    local k::Union{Nothing, Int} = findfirst(known, vs)
    local root::String = k === nothing ? vs[1] : vs[k]
    local sign::Dict{String, Bool} = Dict{String, Bool}(root => false)
    local queue::Vector{String} = String[root]
    while !isempty(queue)
      local u::String = popfirst!(queue)
      for (v, negated, classes) in adjacent[u]
        haskey(sign, v) && continue
        sign[v] = xor(sign[u], negated)
        alias[v] = (root, sign[v])
        push!(computing, (v, classes))
        push!(queue, v)
      end
    end
  end
  #= each member's alias equations as `member = ±root` (the subscripts both sides had), then every read substituted =#
  local oriented::Dict{Int, EqClass} = Dict{Int, EqClass}()
  for (v, classes) in computing, ci in classes
    local c::EqClass = g.classes[ci]
    local subs::Vector{IR} = IR[_substituted(x, alias) for x in something(_aliasTerms(c))[1].subs]
    local (root::String, negated::Bool) = alias[v]
    local value::Ref = Ref(root, subs, false)
    oriented[ci] = EqClass(Ref(v, subs, false), negated ? Op(:neg, IR[value]) : value, c.nslots, c.domain, c.nrel, c.text,
                           c.nsample)
  end
  local sub::Function = (c::EqClass) -> EqClass(_substituted(c.lhs, alias), _substituted(c.rhs, alias), c.nslots, c.domain, c.nrel,
                                                c.text, c.nsample)
  g.classes = EqClass[get(() -> sub(c), oriented, ci) for (ci, c) in enumerate(g.classes)]
  g.whens = WhenClass[WhenClass(_substituted(w.cond, alias),
                                Tuple{Symbol, Ref, IR}[(kind, _substitutedTarget(t, alias), _substituted(e, alias)) for (kind, t, e) in w.body],
                                w.starts, w.nslots, w.domain, w.nrel, w.nsample, w.text, w.everyEvent,
                                w.everyChange) for w in g.whens]
  local subAlg::Function = (a::AlgClass) -> AlgClass(Stmt[_substituted(st, alias) for st in a.body], a.nslots, a.domain, a.nrel, a.nwhen, a.text)
  g.algs = AlgClass[subAlg(a) for a in g.algs]
  g.initAlgs = AlgClass[subAlg(a) for a in g.initAlgs]
  local subAssert::Function = (a::AssertClass) -> AssertClass(_substituted(a.cond, alias), a.warning, a.nslots, a.domain, a.condition, a.message,
                                                              _substituted(a.msg, alias))
  g.asserts = AssertClass[subAssert(a) for a in g.asserts]
  g.initAsserts = AssertClass[subAssert(a) for a in g.initAsserts]
  return length(alias)
end

"The names of the variables `x` mentions (its subscripts' and pre()'s too), into `names`."
function _mentions!(names::Set{String}, x::IR)::Set{String}
  if x isa Ref
    push!(names, x.name)
    foreach(s::IR -> _mentions!(names, s), x.subs)
  elseif x isa Pre
    _mentions!(names, x.ref)
  elseif x isa Op
    foreach(a::IR -> _mentions!(names, a), x.args)
  elseif x isa Rel
    _mentions!(names, x.lhs)
    _mentions!(names, x.rhs)
  elseif x isa EvFn
    _mentions!(names, x.arg)
  end
  return names
end

"The names of the variables the statements `stmts` mention, into `names`."
function _mentions!(names::Set{String}, stmts::Vector{Stmt})::Set{String}
  for st::Stmt in stmts
    if st isa SAssign || st isa SPreStart
      _mentions!(names, st.target)
      _mentions!(names, st.value)
    elseif st isa SIf || st isa SWhen
      for (c::IR, b::Vector{Stmt}) in st.branches
        _mentions!(names, c)
        _mentions!(names, b)
      end
    elseif st isa SFor
      _mentions!(names, st.body)
    elseif st isa SWhile
      _mentions!(names, st.cond)
      _mentions!(names, st.body)
    elseif st isa SCall
      _mentions!(names, st.call)
    elseif st isa SAssert
      _mentions!(names, st.cond)
      _mentions!(names, st.msg)
    end
  end
  return names
end

"""
    _resultAliases(g, extra) -> Dict{Int, Tuple{String, String, Bool}}

The alias equations only the results read one side of, per class: (member, root, negated), `member = ±root`. Most are
those `_eliminateAliases!` leaves, one per member (MSL EngineV6: 491 statements, 7834 of the 37209 nodes of
`equations!`). The code computes them all at once at the end of `equations!` (`_aliasValues!`), not as statements. The
member: a Real algebraic variable no other equation, when-equation, algorithm, assert or `extra` (the start rules) reads.
The initial equations may read it: their residuals are evaluated after `equations!`. The class covers each element of
the member once, with the subscripts the root has. The root has the same dimensions and is a Real state, algebraic
variable or parameter. A parameter has at most one dimension, so that its layout's column-major order is the member's
row-major one.
"""
function _resultAliases(g::Gen, extra::Vector{IR})::Dict{Int, Tuple{String, String, Bool}}
  local out::Dict{Int, Tuple{String, String, Bool}} = Dict{Int, Tuple{String, String, Bool}}()
  #= the names each class mentions, how many classes mention each; the names read elsewhere =#
  local byClass::Vector{Set{String}} = Set{String}[_mentions!(_mentions!(Set{String}(), c.lhs), c.rhs) for c in g.classes]
  local count::Dict{String, Int} = Dict{String, Int}()
  for names in byClass, n in names
    count[n] = get(count, n, 0) + 1
  end
  local elsewhere::Set{String} = Set{String}()
  for w::WhenClass in g.whens
    _mentions!(elsewhere, w.cond)
    for (_, target::Ref, value::IR) in w.body
      _mentions!(elsewhere, target)
      _mentions!(elsewhere, value)
    end
  end
  for a::AlgClass in Iterators.flatten((g.algs, g.initAlgs))
    _mentions!(elsewhere, a.body)
  end
  for a::AssertClass in Iterators.flatten((g.asserts, g.initAsserts))
    _mentions!(elsewhere, a.cond)
    _mentions!(elsewhere, a.msg)
  end
  foreach(x::IR -> _mentions!(elsewhere, x), extra)
  foreach(x::IR -> _mentions!(elsewhere, x), values(g.startBindings))
  local idx::Vector{Int} = Int[]
  for (ci::Int, c::EqClass) in enumerate(g.classes)
    (c.nrel == 0 && c.nsample == 0) || continue
    local terms::Union{Nothing, Tuple{Ref, Ref, Bool}} = _aliasTerms(c)
    terms === nothing && continue
    local (x::Ref, y::Ref, negated::Bool) = terms
    for (m::Ref, r::Ref) in ((x, y), (y, x))
      local mi::Union{Nothing, VarInfo} = get(g.vars, m.name, nothing)
      local ri::Union{Nothing, VarInfo} = get(g.vars, r.name, nothing)
      (mi !== nothing && ri !== nothing && m.name != r.name && mi.kind === :alg && mi.vtype === :real &&
       ri.kind in (:state, :alg, :param) && ri.vtype === :real && mi.dims == ri.dims &&
       get(count, m.name, 0) == 1 && !(m.name in elsewhere)) || continue
      (ri.kind !== :param || length(ri.dims) <= 1) || continue
      (length(m.subs) == length(r.subs) && all(k::Int -> _sameKey(m.subs[k], r.subs[k]), eachindex(m.subs))) ||
        continue
      local n::Int = prod(mi.dims; init = 1)
      local seen::BitVector = falses(n)
      local complete::Bool = size(c.domain, 2) == n
      for j in 1:size(c.domain, 2)
        complete || break
        local offset::IntValue = _elementValue(g, mi, m.name, m.subs, c.domain, j, idx)
        complete = _hasValue(offset) && 0 <= offset.value < n && !seen[offset.value + 1]
        complete && (seen[offset.value + 1] = true)
      end
      complete || continue
      out[ci] = (m.name, r.name, negated)
      break
    end
  end
  return out
end

#= ---------------------------------------------------------------- semiLinear =#

"""
`(x, sa, sb)` of the form `semiLinear(x, sa, sb)` lowers to (`if x >= 0 then x*sa else x*sb`, `toIR`); `nothing` for
another expression.
"""
function _semiLinearForm(e::IR)::Union{Nothing, NTuple{3, IR}}
  (e isa Op && e.op === :if && length(e.args) == 3) || return nothing
  local (cond::IR, kpos::IR, kneg::IR) = (e.args[1], e.args[2], e.args[3])
  (cond isa Op && cond.op === :>= && length(cond.args) == 2 && _isLit(cond.args[2], 0.0)) || return nothing
  (kpos isa Op && kpos.op === :* && length(kpos.args) == 2 && kneg isa Op && kneg.op === :* && length(kneg.args) == 2) ||
    return nothing
  local key::String = irKey(cond.args[1])
  (irKey(kpos.args[1]) == key && irKey(kneg.args[1]) == key) || return nothing
  return (cond.args[1], kpos.args[2], kneg.args[2])
end

"""
An instance of `y = semiLinear(x, sa, sb)` (`_simplifySemiLinear!`): its class and instance, `y` and `x` as written
(slots substituted), whether `y` is its root negated, the slopes oriented to the root (`-y = semiLinear(x, a, b)` is
`y = semiLinear(-x, b, a)`) with their keys (a variable's root element, else the expression).
"""
struct SemiLinearInstance
  class::Int
  instance::Int
  y::IR
  x::IR
  yNegated::Bool
  saKey::String
  sa::IR
  sbKey::String
  sb::IR
end

"""
The instances of one `y` and `x` in chain order, `sa -> s1 -> ... -> sb` (each one's second slope the next one's
first), no intermediate slope a literal (the caller checks them, `_chainNode`), each slope once; `nothing` for another
shape (the SimCode pass's `semiLinearChain`).
"""
function _semiLinearChain(eqs::Vector{SemiLinearInstance})::Union{Nothing, Vector{SemiLinearInstance}}
  length(eqs) >= 2 || return nothing
  local bySa::Dict{String, Int} = Dict{String, Int}()
  for (k, e) in enumerate(eqs)
    haskey(bySa, e.saKey) && return nothing
    bySa[e.saKey] = k
  end
  local sbs::Set{String} = Set{String}(e.sbKey for e in eqs)
  local starts::Vector{Int} = Int[k for (k, e) in enumerate(eqs) if !(e.saKey in sbs)]
  length(starts) == 1 || return nothing
  local chain::Vector{SemiLinearInstance} = Vector{SemiLinearInstance}(undef, length(eqs))
  chain[1] = eqs[only(starts)]
  for k in 2:length(eqs)
    local next::Int = get(bySa, chain[k - 1].sbKey, 0)
    (next == 0 || chain[k - 1].sb isa Lit) && return nothing
    chain[k] = eqs[next]
  end
  haskey(bySa, last(chain).sbKey) && return nothing
  return chain
end

"""
Whether `x` can be a semiLinear chain's intermediate slope, which the rewrite gives an equation: an algebraic unknown,
or an expression of algebraic unknowns and parameters that reads one (`cp*T`: MSL FluidHeatFlow's components compute
their enthalpy from their temperature); no state, discrete variable, time, pre() or relation (the SimCode pass's
`semiLinearChainNode`).
"""
function _chainNode(g::Gen, x::IR)::Bool
  local kinds::Set{Symbol} = Set{Symbol}()
  _refKinds!(kinds, g, x) || return false
  return :alg in kinds && issubset(kinds, (:alg, :param))
end

"""
The kinds of the variables `x` reads into `kinds`; false where it reads time, pre(), a relation, an event-generating
function, a derivative or a name that is no variable.
"""
function _refKinds!(kinds::Set{Symbol}, g::Gen, x::IR)::Bool
  (x isa TimeIR || x isa Pre || x isa Rel || x isa EvFn) && return false
  if x isa Ref
    (x.der || !haskey(g.vars, x.name)) && return false
    push!(kinds, g.vars[x.name].kind)
    return all(s::IR -> _refKinds!(kinds, g, s), x.subs)
  end
  x isa Op && return all(a::IR -> _refKinds!(kinds, g, a), x.args)
  return true
end

"""
    _simplifySemiLinear!(g) -> Int

MLS 3.7.2.5, rule 1, per element (on the scalar path the SimCode pass `simplifySemiLinear`): the instances
`y = semiLinear(x, sa, s1)`, `y = semiLinear(x, s1, s2)`, ..., `y = semiLinear(x, sN, sb)` of one `y` and `x` up to
the alias equations as `s1 = if x >= 0 then sa else sb`, `s2 = s1`, ..., `y = semiLinear(x, sa, sb)`, each instance
taken out of its class into one of its own. At `x = 0` the chain holds for any `s1`; an instance matched to `s1` is
solved through `x` (NaN at no flow). The elements are joined through the alias equations `_eliminateAliases!` leaves:
MSL DryAir2's rolled ShortPipes leave `ambient.port.H_flow = shortPipe1.port_a.H_flow`, a scalar and an array
element. Returns the number of chains.
"""
function _simplifySemiLinear!(g::Gen)::Int
  local forms::Vector{Int} = Int[ci for (ci, c) in enumerate(g.classes)
                                 if c.nrel == 0 && (_semiLinearForm(c.lhs) !== nothing || _semiLinearForm(c.rhs) !== nothing)]
  isempty(forms) && return 0
  #= the elements (variable, offset), joined by a signed union-find over the alias equations' instances =#
  local parent::Dict{Tuple{String, Int}, Tuple{String, Int}} = Dict{Tuple{String, Int}, Tuple{String, Int}}()
  local flip::Dict{Tuple{String, Int}, Bool} = Dict{Tuple{String, Int}, Bool}()
  local idx::Vector{Int} = Int[]
  local element::Function = function (r::Ref, c::EqClass, j::Int)
    local info::Union{Nothing, VarInfo} = get(g.vars, r.name, nothing)
    (info === nothing || r.der || length(r.subs) != length(info.dims)) && return nothing
    local offset::IntValue = _elementValue(g, info, r.name, r.subs, c.domain, j, idx)
    return _hasValue(offset) ? (r.name, offset.value) : nothing
  end
  local find::Function = function (v::Tuple{String, Int})
    local negated::Bool = false
    while haskey(parent, v)
      negated = xor(negated, flip[v])
      v = parent[v]
    end
    return (v, negated)
  end
  for c in g.classes
    c.nrel == 0 || continue
    local terms::Union{Nothing, Tuple{Ref, Ref, Bool}} = _aliasTerms(c)
    terms === nothing && continue
    for j in 1:size(c.domain, 2)
      local a::Union{Nothing, Tuple{String, Int}} = element(terms[1], c, j)
      local b::Union{Nothing, Tuple{String, Int}} = element(terms[2], c, j)
      (a === nothing || b === nothing) && continue
      local (ra::Tuple{String, Int}, fa::Bool) = find(a); local (rb::Tuple{String, Int}, fb::Bool) = find(b)
      ra == rb && continue
      #= a = ±b: b's root under a's, its sign so that b keeps its own =#
      parent[rb] = ra
      flip[rb] = xor(fa, fb, terms[3])
    end
  end
  #= an expression's root element and sign, if it is a (negated) variable =#
  local signed::Function = function (e::IR, c::EqClass, j::Int)
    local negated::Bool = false
    while e isa Op && e.op === :neg
      negated = !negated
      e = e.args[1]
    end
    e isa Ref || return nothing
    local el::Union{Nothing, Tuple{String, Int}} = element(e, c, j)
    el === nothing && return nothing
    local (root::Tuple{String, Int}, f::Bool) = find(el)
    return (root, xor(f, negated))
  end
  local slopeKey::Function = function (e::IR, c::EqClass, j::Int, written::IR)
    local s::Union{Nothing, Tuple{Tuple{String, Int}, Bool}} = signed(e, c, j)
    return s === nothing ? string("=", irKey(written)) : string(s[2] ? "-" : "+", s[1][1], "#", s[1][2])
  end
  #= the instances by (y's root, x's root, x negated relative to y) =#
  local groups::Dict{Tuple{Tuple{String, Int}, Tuple{String, Int}, Bool}, Vector{SemiLinearInstance}} =
    Dict{Tuple{Tuple{String, Int}, Tuple{String, Int}, Bool}, Vector{SemiLinearInstance}}()
  for ci in forms
    local c::EqClass = g.classes[ci]
    for j in 1:size(c.domain, 2)
      local vals::Dict{Int, Int} = Dict{Int, Int}(k => c.domain[k, j] for k in 1:c.nslots)
      for (ySide, formSide) in ((c.lhs, c.rhs), (c.rhs, c.lhs))
        local form::Union{Nothing, NTuple{3, IR}} = _semiLinearForm(formSide)
        form === nothing && continue
        local y::Union{Nothing, Tuple{Tuple{String, Int}, Bool}} = signed(ySide, c, j)
        local x::Union{Nothing, Tuple{Tuple{String, Int}, Bool}} = signed(form[1], c, j)
        (y === nothing || x === nothing || y[1] == x[1]) && continue
        local (a::IR, b::IR) = y[2] ? (form[3], form[2]) : (form[2], form[3])
        local (aw::IR, bw::IR) = (_substSlots(a, vals), _substSlots(b, vals))
        push!(get!(() -> SemiLinearInstance[], groups, (y[1], x[1], xor(x[2], y[2]))),
              SemiLinearInstance(ci, j, _substSlots(ySide, vals), _substSlots(form[1], vals), y[2],
                                 slopeKey(a, c, j, aw), aw, slopeKey(b, c, j, bw), bw))
        break
      end
    end
  end
  #= each chain's instances out of their classes, its equations as scalar classes of their own =#
  local taken::Dict{Int, Set{Int}} = Dict{Int, Set{Int}}()
  local added::Vector{EqClass} = EqClass[]
  local scalar::Matrix{Int} = Matrix{Int}(undef, 0, 1)
  local text::Function = (e::SemiLinearInstance) -> string("semiLinear chain (MLS 3.7.2.5): ", g.classes[e.class].text)
  #= an intermediate slope the rewrite gives an equation of (`_chainNode`) =#
  local algebraic::Function = (s::IR) -> _chainNode(g, s)
  local nChains::Int = 0
  for key in sort!(collect(keys(groups)))
    local chain::Union{Nothing, Vector{SemiLinearInstance}} = _semiLinearChain(groups[key])
    chain === nothing && continue
    local n::Int = length(chain)
    all(k::Int -> algebraic(chain[k].sb), 1:(n - 1)) || continue
    local (head::SemiLinearInstance, tail::SemiLinearInstance) = (chain[1], chain[n])
    local (sa::IR, sb::IR) = (head.sa, tail.sb)
    #= s1 = if x >= 0 then sa else sb, x the root's: the first instance's, negated with its y =#
    local x1::IR = head.yNegated ? Op(:neg, IR[head.x]) : head.x
    push!(added, EqClass(head.sb, Op(:if, IR[Op(:>=, IR[x1, Lit(0.0)]), sa, sb]), 0, scalar, 0, text(head)))
    for k in 2:(n - 1)
      push!(added, EqClass(chain[k].sb, chain[k - 1].sb, 0, scalar, 0, text(chain[k])))
    end
    #= y = semiLinear(x, sa, sb) as the last instance writes y and x: for a negated y the slopes swapped back =#
    local (p::IR, q::IR) = tail.yNegated ? (sb, sa) : (sa, sb)
    push!(added, EqClass(tail.y, Op(:if, IR[Op(:>=, IR[tail.x, Lit(0.0)]), Op(:*, IR[tail.x, p]), Op(:*, IR[tail.x, q])]),
                         0, scalar, 0, text(tail)))
    foreach(e::SemiLinearInstance -> push!(get!(() -> Set{Int}(), taken, e.class), e.instance), chain)
    nChains += 1
  end
  nChains == 0 && return 0
  local out::Vector{EqClass} = EqClass[]
  for (ci, c) in enumerate(g.classes)
    local js::Union{Nothing, Set{Int}} = get(taken, ci, nothing)
    if js === nothing
      push!(out, c)
      continue
    end
    local keep::Vector{Int} = Int[j for j in 1:size(c.domain, 2) if !(j in js)]
    isempty(keep) || push!(out, EqClass(c.lhs, c.rhs, c.nslots, c.domain[:, keep], c.nrel, c.text, c.nsample))
  end
  g.classes = append!(out, added)
  return nChains
end

"""
    InstanceTable(class, col, uptr, uid, upos, sptr, sid, outs, nEq, aliased, vanishing)

The instances of a domain system's classes (`_elements`), each a row: its class (> 0 an equation class, < 0 an
algorithm by its negated index) and column, its unknowns with their access positions (CSR: `uptr`, `uid`, `upos`), the
states it reads (`sptr`, `sid`), the unknowns an algorithm instance assigns (empty for equations), the number of
equation instances, the (instance, unknown) pairs read through two different references (`x[i]` and `x[2]` at
`i = 2`), and those whose unknown has a coefficient of parameters that is zero at the instance (`_zeroDivisor`: no
instance is matched to such an unknown, it stays one the instance reads). Unknown ids: state derivatives
`1:nStates`, algebraic elements after them, then the discrete unknowns.
"""
struct InstanceTable
  class::Vector{Int}     #= > 0 an equation class, < 0 an algorithm (-index) =#
  col::Vector{Int}
  uptr::Vector{Int}
  uid::Vector{Int}
  upos::Vector{Int}
  sptr::Vector{Int}
  sid::Vector{Int}
  outs::Vector{Vector{Int}}   #= unknowns an algorithm instance assigns (empty for equations) =#
  nEq::Int
  aliased::Set{Tuple{Int, Int}}   #= (instance, unknown) read through two different references (x[i] and x[2] at i = 2) =#
  vanishing::Set{Tuple{Int, Int}} #= (instance, unknown) with a coefficient of parameters that is zero there =#
end

"""
The unknown id of a variable element, or 0 (parameters, states read, when-assigned
discretes).
"""
function _unknownOf(g::Gen, info::VarInfo, off::Int, der::Bool)::Int
  info.kind === :alg && return g.nStates + off
  info.kind === :discrete && return get(g.discUnknown, off, 0)
  info.kind === :state && der && return off
  return 0
end

"""
The elements an algorithm instance reads and assigns, walking its statements (for-loops
with their static ranges).
"""
function _algAccesses!(g::Gen, stmts::Vector{Stmt}, env::Dict{Int, Int}, d::Matrix{Int}, col::Int,
                       outs::Set{Int}, ins::Set{Int}, sids::Set{Int})
  local readIR! = (x::IR) -> _algReads!(g, x, env, d, col, ins, sids)
  for st in stmts
    if st isa SAssign
      local info = g.vars[st.target.name]
      local idx = Int[_evalIntEnv(g, s, env, d, col) for s in st.target.subs]
      local off = info.offset + _elementOffset(info, idx, st.target.name) + 1
      local u = _unknownOf(g, info, off, false)
      u > 0 || ns("algorithm assigns $(st.target.name), which an equation or when-equation defines")
      push!(outs, u)
      readIR!(st.value)
    elseif st isa SPreStart
      readIR!(st.value)
    elseif st isa SIf || st isa SWhen
      for (c, body) in st.branches
        readIR!(c)
        _algAccesses!(g, body, env, d, col, outs, ins, sids)
      end
    elseif st isa SFor
      for v in st.range
        env[st.slot] = v
        _algAccesses!(g, st.body, env, d, col, outs, ins, sids)
      end
      delete!(env, st.slot)
    elseif st isa SWhile
      readIR!(st.cond)
      _algAccesses!(g, st.body, env, d, col, outs, ins, sids)
    elseif st isa SAssert
      readIR!(st.cond)
    elseif st isa SCall
      readIR!(st.call)
    end
  end
end

"The unknowns (into `ins`) and the states' offsets (into `sids`) the expression `x` of an algorithm reads (`_algAccesses!`)."
function _algReads!(g::Gen, x::IR, env::Dict{Int, Int}, d::Matrix{Int}, col::Int, ins::Set{Int}, sids::Set{Int})::Nothing
  if x isa Ref
    local info = g.vars[x.name]
    if info.kind !== :param
      local idx = Int[_evalIntEnv(g, s, env, d, col) for s in x.subs]
      local off = info.offset + _elementOffset(info, idx, x.name) + 1
      local u = _unknownOf(g, info, off, x.der)
      u > 0 && push!(ins, u)
      info.kind === :state && !x.der && push!(sids, off)
    end
  elseif x isa Op
    for a::IR in x.args
      _algReads!(g, a, env, d, col, ins, sids)
    end
  elseif x isa Rel
    _algReads!(g, x.lhs, env, d, col, ins, sids)
    _algReads!(g, x.rhs, env, d, col, ins, sids)
  elseif x isa EvFn
    _algReads!(g, x.arg, env, d, col, ins, sids)
  end
  return nothing
end

function _evalIntEnv(g::Gen, x::IR, env::Dict{Int, Int}, d::Matrix{Int}, col::Int)::Int
  x isa Slot && x.k < 0 && return get(env, x.k) do
    ns("subscript with a loop variable outside its loop")
  end
  x isa Op && return _evalInt(g, Op(x.op, IR[(a isa Lit && a.v isa AbstractArray) ? a : Lit(_evalIntEnv(g, a, env, d, col))
                                             for a in x.args]), d, col)
  return _evalInt(g, x, d, col)
end

function _elements(g::Gen)::InstanceTable
  local class = Int[]; local col = Int[]
  local uptr = Int[1]; local uid = Int[]; local upos = Int[]
  local sptr = Int[1]; local sid = Int[]
  local idx = Int[]
  local aliased::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
  local vanishing::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
  local keyOf::Dict{Int, String} = Dict{Int, String}()
  #= an entry per instance in `class` and `col`, one more in `uptr` and `sptr` =#
  local nRows::Int = sum((c::EqClass) -> size(c.domain, 2), g.classes; init = 0) +
                     sum((a::AlgClass) -> size(a.domain, 2), g.algs; init = 0)
  foreach((v::Vector{Int}) -> sizehint!(v, nRows + 1), (class, col, uptr, sptr))
  for (ci, c) in enumerate(g.classes)
    local acc = accesses!(accesses!(Ref[], c.lhs), c.rhs)
    local keys::Vector{String} = String[irKey(r) for r in acc]
    local infos::Vector{VarInfo} = VarInfo[g.vars[r.name] for r in acc]
    #= the divisors of each access (`_accessDivisors`), at the first one needed =#
    local divisors::Union{Nothing, Vector{Union{Nothing, Vector{IR}}}} = nothing
    #= an equation of discrete time: it reads the continuous variables through relations only (`off = s < 0`) =#
    local discreteTime::Bool = !(_continuous(g, c.lhs) || _continuous(g, c.rhs))
    for j in 1:size(c.domain, 2)
      push!(class, ci); push!(col, j)
      empty!(keyOf)
      local firstAccess::Int = length(uid) + 1
      for (pos, r) in enumerate(acc)
        local info::VarInfo = infos[pos]
        info.kind === :param && continue
        resize!(idx, length(r.subs))
        for (k::Int, s::IR) in enumerate(r.subs)
          idx[k] = _evalInt(g, s, c.domain, j)
        end
        local off = info.offset + _elementOffset(info, idx, r.name) + 1
        if info.kind === :discrete
          local du = get(g.discUnknown, off, 0)
          du > 0 && (push!(uid, du); push!(upos, pos))
        elseif info.kind === :alg
          push!(uid, g.nStates + off); push!(upos, pos)
        elseif r.der
          push!(uid, off); push!(upos, pos)
        else
          push!(sid, off)
        end
      end
      for i in firstAccess:length(uid)
        local k::String = get!(keyOf, uid[i], keys[upos[i]])
        k == keys[upos[i]] || push!(aliased, (length(class), uid[i]))
      end
      for i in firstAccess:length(uid)
        (length(class), uid[i]) in aliased && continue
        divisors === nothing && (divisors = _accessDivisors(g, c.lhs, c.rhs, keys))
        local ds::Union{Nothing, Vector{IR}} = divisors[upos[i]]
        (ds === nothing || isempty(ds)) && continue
        _zeroDivisor(g, ds, c, j) && push!(vanishing, (length(class), uid[i]))
      end
      #= an equation of discrete time is not solved for a continuous unknown (a relation gives none): its unknown is
         the discrete variable, which a continuous equation reading it then leaves to it (the matching gave an ideal
         diode's `off` to `i = s * (if off then Goff else 1)` and `s` to `off = s < 0`) =#
      if discreteTime
        for i in firstAccess:length(uid)
          uid[i] <= g.nStates + g.nAlg && push!(vanishing, (length(class), uid[i]))
        end
      end
      push!(uptr, length(uid) + 1)
      push!(sptr, length(sid) + 1)
    end
  end
  local nEq = length(class)
  local outs = [Int[] for _ in 1:nEq]
  for (ai, a) in enumerate(g.algs)
    for j in 1:size(a.domain, 2)
      local o = Set{Int}(); local ins = Set{Int}(); local sids = Set{Int}()
      _algAccesses!(g, a.body, Dict{Int, Int}(), a.domain, j, o, ins, sids)
      push!(class, -ai); push!(col, j)
      for u in sort!(collect(setdiff(ins, o)))
        push!(uid, u); push!(upos, 0)
      end
      append!(sid, sort!(collect(sids)))
      push!(uptr, length(uid) + 1); push!(sptr, length(sid) + 1)
      push!(outs, sort!(collect(o)))
    end
  end
  return InstanceTable(class, col, uptr, uid, upos, sptr, sid, outs, nEq, aliased, vanishing)
end

"""
Maximum matching instances <-> unknowns (greedy, then augmenting paths). No instance is matched to an unknown whose
coefficient is zero there (`InstanceTable.vanishing`): the explicit solution divides by it (MSL Spice3 BJT2,
`irc * p1.m_collectorResist = C.v - Cinternal` with a collector resistance of 0: `irc` was 0 / 0 from the first
evaluation on, the Oscillator ended in DtNaN). `texts`: the classes' equations, for the message.
"""
function _match(el::InstanceTable, nU::Int, texts::Vector{String})::Vector{Int}
  local N = el.nEq
  local matchRow = zeros(Int, length(el.class))
  local matchCol = zeros(Int, nU)
  #= the unknowns algorithms assign are theirs =#
  local nOut = 0
  for r in (N + 1):length(el.class), u in el.outs[r]
    matchCol[u] == 0 || ns("two algorithms assign one variable")
    matchCol[u] = r
    nOut += 1
  end
  #= more equations than unknowns: the search below names one without an unknown and those it competes with =#
  local counts::String = "$(N) equations for $(nU - nOut) unknowns (and $(nOut) assigned by algorithms)"
  N < nU - nOut && ns(counts)
  local vanishes::Bool = !isempty(el.vanishing)
  for r in 1:N
    for i in el.uptr[r]:(el.uptr[r + 1] - 1)
      local c = el.uid[i]
      (vanishes && (r, c) in el.vanishing) && continue
      if matchCol[c] == 0
        matchRow[r] = c; matchCol[c] = r
        break
      end
    end
  end
  local visited = zeros(Int, nU)
  for r in (N + 1):length(el.class), u in el.outs[r]
    visited[u] = -1   #= never part of an augmenting path =#
  end
  local stamp = 0
  #= the search's path, emptied for each instance =#
  local rows::Vector{Int} = Int[]; local iters::Vector{Int} = Int[]; local cols::Vector{Int} = Int[]
  for r0 in 1:N
    matchRow[r0] == 0 || continue
    stamp += 1
    push!(empty!(rows), r0); push!(empty!(iters), el.uptr[r0]); empty!(cols)
    local found = false
    while !isempty(rows)
      local r = rows[end]; local i = iters[end]
      if i >= el.uptr[r + 1]
        pop!(rows); pop!(iters)
        isempty(cols) || pop!(cols)
        continue
      end
      iters[end] = i + 1
      local c = el.uid[i]
      (vanishes && (r, c) in el.vanishing) && continue
      (visited[c] == stamp || visited[c] == -1) && continue
      visited[c] = stamp
      push!(cols, c)
      if matchCol[c] == 0
        for k in eachindex(rows)
          matchRow[rows[k]] = cols[k]; matchCol[cols[k]] = rows[k]
        end
        found = true
        break
      end
      push!(rows, matchCol[c]); push!(iters, el.uptr[matchCol[c]])
    end
    found || ns((N > nU - nOut ? counts * ": " : "structurally singular (index reduction needed, or " *
                                                 "under/over-determined): ") * "no unknown left for " *
                first(texts[el.class[r0]], 120) * _overdeterminedSet(el, matchCol, visited, stamp, r0, texts))
  end
  return matchRow
end

"""
The equations a failed search of `_match` went through: with the equation `r0` they are one more than the unknowns
they share. As text for the refusal, the first six of them.
"""
function _overdeterminedSet(el::InstanceTable, matchCol::Vector{Int}, visited::Vector{Int}, stamp::Int, r0::Int,
                            texts::Vector{String})::String
  local rows::Vector{Int} = Int[matchCol[c] for c in eachindex(visited) if visited[c] == stamp && matchCol[c] != 0]
  isempty(rows) && return " (it reads no unknown)"
  local shown::Vector{String} = unique!(String[first(texts[el.class[r]], 80) for r in rows])
  get(ENV, "OMBACKEND_ARRAY_TRACE", "") == "true" &&
    foreach(t -> println("[match] over-determined with ", texts[el.class[r0]], ": ", t),
            unique!(String[texts[el.class[r]] for r in rows]))
  return string("; with it ", length(rows) + 1, " equations share ", length(rows), " unknowns: ",
                join(first(shown, 6), "; "), length(shown) > 6 ? "; ..." : "")
end

"""
    ReadyQueues()

The ready nodes of Kahn's algorithm (`_schedule`, `_scheduleWithLoops`) by key: (class, matched access) of an
equation instance, (0, family) of a loop block. The keys are in a heap by priority: a key whose remaining nodes are
all ready first, then the one with the most ready, then the smallest key. A key's entry is pushed when its queue
grows; an entry that no longer gives its queue's priority is dropped when it comes up (`_hasReady!`). Before, each
round scanned all keys: rodChain (1600 masses on rods, arrays kept) has 20805 classes and 20803 rounds, `_schedule`
took 2.45 s.
"""
struct ReadyQueues
  queues::Dict{Tuple{Int, Int}, Vector{Int}}
  "The nodes of each key not yet scheduled (all filled before the first is ready)."
  remaining::Dict{Tuple{Int, Int}, Int}
  "(not all remaining ready, minus the ready count, key) of each key at each time its queue grew; the best first."
  heap::DataStructures.BinaryMinHeap{Tuple{Bool, Int, Tuple{Int, Int}}}
end

ReadyQueues() = ReadyQueues(Dict{Tuple{Int, Int}, Vector{Int}}(), Dict{Tuple{Int, Int}, Int}(),
                            DataStructures.BinaryMinHeap{Tuple{Bool, Int, Tuple{Int, Int}}}())

"The priority of `key`'s queue in the heap of `ready`."
function _readyEntry(ready::ReadyQueues, key::Tuple{Int, Int})::Tuple{Bool, Int, Tuple{Int, Int}}
  local n::Int = length(ready.queues[key])
  return (n != ready.remaining[key], -n, key)
end

"`node` ready, in the queue of `key`."
function _ready!(ready::ReadyQueues, key::Tuple{Int, Int}, node::Int)::Nothing
  push!(get!(() -> Int[], ready.queues, key), node)
  push!(ready.heap, _readyEntry(ready, key))
  return nothing
end

"Whether a key has ready nodes; the heap's entries before the best one that no longer give their queue's priority dropped."
function _hasReady!(ready::ReadyQueues)::Bool
  while !isempty(ready.heap)
    local top::Tuple{Bool, Int, Tuple{Int, Int}} = first(ready.heap)
    (!isempty(ready.queues[top[3]]) && top == _readyEntry(ready, top[3])) && return true
    pop!(ready.heap)
  end
  return false
end

"The best key and its ready nodes, taken (after `_hasReady!`): its queue empty, its remaining count less."
function _takeBest!(ready::ReadyQueues)::Tuple{Tuple{Int, Int}, Vector{Int}}
  local key::Tuple{Int, Int} = pop!(ready.heap)[3]
  local batch::Vector{Int} = ready.queues[key]
  ready.queues[key] = Int[]
  ready.remaining[key] -= length(batch)
  return (key, batch)
end

"""
Kahn's algorithm in batches: all ready instances of one (class, matched access) at a time,
a key whose remaining instances are all ready first. Returns the batches (consecutive equal
keys merged), the matched access per instance and the producer per unknown.
"""
function _schedule(el::InstanceTable, matchRow::Vector{Int}, nU::Int, settled::BitVector)
  local N = length(el.class)
  local producer = zeros(Int, nU)
  for r in 1:el.nEq
    producer[matchRow[r]] = r
  end
  for r in (el.nEq + 1):N, u in el.outs[r]
    producer[u] = r
  end
  local pos = zeros(Int, N)
  for r in 1:el.nEq
    for i in el.uptr[r]:(el.uptr[r + 1] - 1)
      if el.uid[i] == matchRow[r]
        #= read again: through the same reference (solved for linearly, `_solveFor`), or through another that is the
           same element only at this instance (InstanceTable' aliased: solved by its residual, `_loopFamilyCode`) =#
        pos[r] == 0 && (pos[r] = el.upos[i])
      end
    end
  end
  local indeg = zeros(Int, N)
  local dependents = [Int[] for _ in 1:N]
  local seen = Set{Int}()
  for r in 1:N
    empty!(seen)
    for i in el.uptr[r]:(el.uptr[r + 1] - 1)
      local u = el.uid[i]
      u == matchRow[r] && continue
      local q = producer[u]
      q == 0 && ns("an unknown no equation or algorithm defines")
      (q in seen || q == r) && continue
      push!(seen, q)
      push!(dependents[q], r)
      indeg[r] += 1
    end
  end
  local ready::ReadyQueues = ReadyQueues()
  local key = r -> (el.class[r], pos[r])
  for r in 1:N
    ready.remaining[key(r)] = get(ready.remaining, key(r), 0) + 1
  end
  for r in 1:N
    indeg[r] == 0 && _ready!(ready, key(r), r)
  end
  local batches = Tuple{Tuple{Int, Int}, Vector{Int}}[]
  local done = 0
  while _hasReady!(ready)
    local (best::Tuple{Int, Int}, batch::Vector{Int}) = _takeBest!(ready)
    done += length(batch)
    if !isempty(batches) && batches[end][1] == best
      append!(batches[end][2], batch)
    else
      push!(batches, (best, batch))
    end
    for r in batch
      for d in dependents[r]
        indeg[d] -= 1
        indeg[d] == 0 && _ready!(ready, key(d), d)
      end
    end
  end
  done == N && return (batches, pos, producer, LoopBlocks(Vector{Int}[], zeros(Int, N), Vector{Tuple{Int, Int}}[]))
  return _scheduleWithLoops(el, matchRow, producer, pos, settled)
end

"""
    LoopBlocks(blocks, blockOf, families)

The algebraic loops of an array model: each block's equation instances (a strongly connected set of the instance
graph, ordered by class, matched access and column: its template's order), the block of each instance (0 for none),
and the families' templates (the (class, matched access) of each position; the blocks of one template are solved by
one generated Newton solve, `_loopFamilyCode`).
"""
struct LoopBlocks
  blocks::Vector{Vector{Int}}
  blockOf::Vector{Int}
  families::Vector{Vector{Tuple{Int, Int}}}
end

"""
Blocks of more equation instances than this are solved where the equations reach them by a sparse Newton
(`blockSolve!`, the Jacobian's factorization kept from call to call), smaller ones by a generated Newton solve per
block (`_loopFamilyCode`).
"""
const NEWTON_BLOCK_SIZE = Base.RefValue(8)

"""
Whether `x` has relations of `time` against what changes only at events only (`_isTimeRelation`: time events) and no
event function: what has one value while an algebraic loop is solved.
"""
function _onlyTimeRelations(g::Gen, x::IR)::Bool
  x isa Rel && return _isTimeRelation(g, x)
  x isa EvFn && return false
  x isa Op && return all((a::IR) -> _onlyTimeRelations(g, a), x.args)
  return true
end

"Whether the block `rows` has an equation with relations, and all its relations are of time (`_onlyTimeRelations`)."
function _timeRelationsOnly(g::Gen, rows::Vector{Int}, el::InstanceTable)::Bool
  local found::Bool = false
  for r::Int in rows
    el.class[r] > 0 || continue
    local c::EqClass = g.classes[el.class[r]]
    c.nrel == 0 && continue
    (_onlyTimeRelations(g, c.lhs) && _onlyTimeRelations(g, c.rhs)) || return false
    found = true
  end
  return found
end

"""
The large blocks of `loops` (more than `NEWTON_BLOCK_SIZE` instances: loops that couple the elements, solved by
`blockSolve!`); NotSupported for a discrete unknown in one. A smaller loop whose equations have relations, all of
`time` against what changes only at events (`_onlyTimeRelations`: `0 = if time < 0.02 then ... else ...`, a source in
a loop of MSL's LightningSegmentedTransmissionLine, "relations in an algebraic loop"), is solved the same way:
`blockSolve!` evaluates relations, the generated Newton of a family does not, and such a relation has one value
while the loop is solved. Not one with a relation on the loop's variables: routed here, MSL OpAmps' SignalGenerator
settled at the unstable root of its comparator (v_out = 0, no oscillation), DCPM_withLosses and PumpingSystem
equalled the scalarized route. A smaller loop with an equation that divides by one of its unknowns
(`_dividesByBlockUnknowns`) is torn too, as omc's strict tearing never solves by dividing by a loop variable: the
generated Newton starts every unknown at its start value, 0 without one, and MSL HeatingRectifier's diode
`exp(v / (N * vt_t))` was NaN at vt_t = 0 (torn, vt_t is computed from the temperature). A loop's algorithm (MSL
Spice3's DIODE, `(cc, m_dCap) = diodeNoBypassCode(..., {pin, n.v})` in the loop of its inner node `pin`) runs from
the iterates, all its outputs at once, as omc's tearing solves an algorithm (`_tearBlock`; a family's,
`_loopFamilyCode`); not one with a when-statement (the solve would run it at each iterate) or one that assigns a
discrete unknown.
"""
function _largeBlocks(g::Gen, loops::LoopBlocks, matchRow::Vector{Int}, el::InstanceTable)::BitVector
  local large::BitVector =
    BitVector(length(b) > NEWTON_BLOCK_SIZE[] || _timeRelationsOnly(g, b, el) || _dividesByBlockUnknowns(g, b, el, matchRow)
              for b in loops.blocks)
  for rs in loops.blocks, r::Int in rs
    el.class[r] < 0 || continue
    local alg::AlgClass = g.algs[-el.class[r]]
    alg.nwhen == 0 || ns("a when-statement of an algorithm in an algebraic loop: " * first(alg.text, 120))
    any(u::Int -> u > g.nStates + g.nAlg, el.outs[r]) &&
      ns("a discrete unknown an algorithm assigns in an algebraic loop: " * first(alg.text, 120))
  end
  for (b, rs) in enumerate(loops.blocks)
    large[b] || continue
    local k::Union{Nothing, Int} = findfirst(r::Int -> matchRow[r] > g.nStates + g.nAlg, rs)
    k === nothing || ns("a discrete unknown in an algebraic loop: " * first(g.classes[el.class[rs[k]]].text, 120))
  end
  return large
end

"""
Whether `x` divides by what reads an unknown of an algebraic loop (`reads(r)`: the access `r` may be one, as for
`_piecewiseInUnknowns`). Relations and event-generating functions hold their values in the loop's solve: not
searched.
"""
function _dividesByUnknowns(x::IR, reads::F)::Bool where {F <: Function}
  x isa Op || return false
  x.op === :/ && length(x.args) == 2 && _anyAccess(reads, x.args[2]) && return true
  return any(a::IR -> _dividesByUnknowns(a, reads), x.args)
end

"""
Whether an equation of the block `rows` divides by one of the block's unknowns (`_dividesByUnknowns`). The unknowns
(`_unknownVariables`, a walk over all variables) are found only for a block with a divisor that reads a variable.
"""
function _dividesByBlockUnknowns(g::Gen, rows::Vector{Int}, el::InstanceTable, matchRow::Vector{Int})::Bool
  local classes::Vector{EqClass} = EqClass[g.classes[ci] for ci in Set{Int}(el.class[r] for r in rows if el.class[r] > 0)]
  local anyVariable::Function = (r::Ref) -> !_parametersOnly(g, r)
  any(c::EqClass -> _dividesByUnknowns(c.lhs, anyVariable) || _dividesByUnknowns(c.rhs, anyVariable), classes) || return false
  local unknowns::Set{Tuple{String, Bool}} = _unknownVariables(g, Int[matchRow[r] for r in rows])
  local reads::Function = (r::Ref) -> (r.name, r.der) in unknowns
  return any(c::EqClass -> _dividesByUnknowns(c.lhs, reads) || _dividesByUnknowns(c.rhs, reads), classes)
end

"""
    _accessDivisors(g, lhs, rhs, keys) -> Vector{Union{Nothing, Vector{IR}}}

Per access of `lhs = rhs` (`accesses!` order; `keys` their `irKey`s): the divisors `_solveFor` divides by when it
solves the equation for it, where all read parameters and literals only; nothing where it would divide by a variable
or cannot solve (omc's strict tearing: an equation of a loop is not solved by dividing by a variable, which may be
zero; `_tearBlock` also checks the divisors' values). One walk over the equation (`_divisorsWalk!`), an access read
more than once through its affine form (`_affineDivisors`, once per name): an access at a time walked the equation
and compared every access's key (a ladder's ground node of 400 rungs, a sum of 403 accesses: 0.89 s, O(n^3)). The
accesses under one product share their vector: not to be changed.
"""
function _accessDivisors(g::Gen, @nospecialize(lhs::IR), @nospecialize(rhs::IR), keys::Vector{String})::Vector{Union{Nothing, Vector{IR}}}
  local out::Vector{Union{Nothing, Vector{IR}}} = Union{Nothing, Vector{IR}}[]
  sizehint!(out, length(keys))
  local none::Vector{IR} = IR[]
  _divisorsWalk!(out, g, lhs, none, true)
  _divisorsWalk!(out, g, rhs, none, true)
  local counts::Dict{String, Int} = Dict{String, Int}()
  for k::String in keys
    counts[k] = get(counts, k, 0) + 1
  end
  local affine::Dict{String, Union{Nothing, Vector{IR}}} = Dict{String, Union{Nothing, Vector{IR}}}()
  for (pos::Int, k::String) in enumerate(keys)
    counts[k] > 1 || continue
    haskey(affine, k) || (affine[k] = _affineDivisors(g, lhs, rhs, k))
    out[pos] = affine[k]
  end
  return out
end

"""
The divisors of the accesses of `x` (`_accessDivisors`) onto `out`, in `accesses!` order: `divisors` those of the
path to `x`, `solvable` whether `_solveFor` gets through it (an access under a relation or an event function, or under
an operation it does not invert, is not solved for).
"""
function _divisorsWalk!(out::Vector{Union{Nothing, Vector{IR}}}, g::Gen, x::IR, divisors::Vector{IR}, solvable::Bool)::Nothing
  if x isa Ref
    push!(out, solvable ? divisors : nothing)
  elseif x isa Op && x.op === :reduce
    #= its terms' accesses (`accesses!`): through a sum as through `+`, `_solveFor` writes it out =#
    for t::IR in _reductionTerms(x)
      _divisorsWalk!(out, g, t, divisors, solvable && _reductionFold(x) === :+)
    end
  elseif x isa Op
    local binaryProduct::Bool = x.op === :* && length(x.args) == 2
    local inverted::Bool = x.op in (:+, :neg) || (x.op === :- && length(x.args) == 2)
    for (j::Int, a::IR) in enumerate(x.args)
      if !solvable
        _divisorsWalk!(out, g, a, divisors, false)
      elseif binaryProduct
        local other::IR = x.args[3 - j]
        _parametersOnly(g, other) ? _divisorsWalk!(out, g, a, IR[divisors; other], true) : _divisorsWalk!(out, g, a, divisors, false)
      else
        _divisorsWalk!(out, g, a, divisors, inverted || (x.op === :/ && j == 1))
      end
    end
  elseif x isa Rel
    _divisorsWalk!(out, g, x.lhs, divisors, false)
    _divisorsWalk!(out, g, x.rhs, divisors, false)
  elseif x isa EvFn
    _divisorsWalk!(out, g, x.arg, divisors, false)
  end
  return nothing
end

"""
The divisor of solving `lhs = rhs` for an access read more than once (by its key `key`), as `_solveFor` solves it
(`_solveLinear`): its coefficient (none where 1); nothing where the equation is not affine in it, or the coefficient is
0 or reads a variable.
"""
function _affineDivisors(g::Gen, lhs::IR, rhs::IR, key::String)::Union{Nothing, Vector{IR}}
  local l::Union{Nothing, Tuple{IR, IR}} = _affine(lhs, key)
  local r::Union{Nothing, Tuple{IR, IR}} = _affine(rhs, key)
  (l === nothing || r === nothing) && return nothing
  local coefficient::IR = _sub(l[1], r[1])
  (_isLit(coefficient, 0.0) || !_parametersOnly(g, coefficient)) && return nothing
  return _isLit(coefficient, 1.0) ? IR[] : IR[coefficient]
end

"""
Whether `d` reads a parameter whose value comes at the start, not at the translation: one with fixed = false (the
initialization computes it), one with a start binding (`Gen.startBindings`), one the translation has no value of
(`Gen.startComputed`: a binding it does not evaluate, its value a placeholder 0 until the start). MSL
InductionMachines.IMC_Transformer: the transformer's stray inductances `fill(L2sigma, m)` from its data record
(`sqrt(Z2ph^2 - R2^2) / (2 pi f)`), 0 at the translation; `_zeroDivisor` took `der(l2sigma.i)` out of the inductors'
equations and the matching ended one unknown short ("98 equations share 97 unknowns").
"""
_readsStartValue(g::Gen, d::IR)::Bool =
  _anyAccess((r::Ref) -> r.name in g.freeParams || haskey(g.startBindings, r.name) || r.name in g.startComputed, d)

"""
Whether the divisors of an explicit solve (`_accessDivisors`) are all nonzero at the instance column `col` of the
class `c` (with the parameters' values; round-off for zero, `_roundoffElement`, and one that cannot be evaluated count
as zero, as one that reads a parameter
with fixed = false: the initialization computes it, MSL PrismaticWithLengthConstraint's `if positiveBranch then k2
else -k2`).
"""
function _nonzeroDivisors(g::Gen, divisors::Vector{IR}, c::EqClass, col::Int)::Bool
  for d in divisors
    _anyAccess((r::Ref) -> r.name in g.freeParams || haskey(g.startBindings, r.name), d) && return false
    local value = _staticValue(g, d, c.domain, col, false)
    (value isa Real && !iszero(value) && !_roundoffElement(g, d, value)) || return false
    #= a literal at round-off beside 1 (`ROUNDOFF_LITERAL`): the unknown an iteration variable instead =#
    (d isa Lit && abs(value) < ROUNDOFF_LITERAL) && return false
  end
  return true
end

"""
The size of an element of a parameter array, relative to the array's largest, up to which it is round-off for zero
(`_roundoffElement`).
"""
const ROUNDOFF_ELEMENT = 1.0e-12

"""
The size of a literal coefficient a torn loop does not divide by: 0 that the frontend's evaluation left at round-off
(cos(pi/2) of a phase's orientation, `N[2] = Complex(7.5e-17, 1.22)` of MSL FundamentalWave's rotor cage). The loop of
SMEE_DOL solved `V_m[2].re = 4.8e-17 * i[2]` for `i[2]`: its residual stayed at 2.7e-3 and the run, a Success, ended at
25.09 A for 26.68 A. A small coefficient with a meaning loses nothing: its unknown is iterated on, not solved for.
"""
const ROUNDOFF_LITERAL = 4 * eps(Float64)

"""
Whether the divisor `d` of an explicit solve, of the value `value`, is an element of a parameter array that is
round-off beside the array's largest element: a zero that its computation left at 1e-16 (MSL's
symmetricTransformationMatrix, `sTM.im[3, 2]` -8.2e-17 beside 0.29: the zero-sequence row's sin(2 pi)). The solve
divides by it as by zero: QuasiStatic's polyphase converter, `iSymmetricalComponent[3].im = sum(sTM.re[3, k] *
i[k].im + sTM.im[3, k] * i[k].re)` solved for `i[2].re`, had a Jacobian of 1e16 in its loop and the loop's residuals
at 0.18 (the phase's imaginary current off by a factor of two, the run a Success).
"""
function _roundoffElement(g::Gen, d::IR, value::Real)::Bool
  (d isa Op && d.op === :neg && length(d.args) == 1) && return _roundoffElement(g, d.args[1], value)
  (d isa Ref && !isempty(d.subs)) || return false
  local whole::Any = _paramValue!(g, d.name)
  (whole isa AbstractArray{<:Real} && !isempty(whole)) || return false
  return abs(value) <= ROUNDOFF_ELEMENT * maximum(abs, whole)
end

"""
Whether a divisor of an explicit solve (`_accessDivisors`) is zero at the instance column `col` of the class `c`,
by the parameters' values (round-off for zero too, `_roundoffElement`); one that reads a parameter without a value at
the translation (`_readsStartValue`) or cannot be evaluated is not. The parameters stay tunable: an instance solved for
another of its unknowns is right for any value of the coefficient.
"""
function _zeroDivisor(g::Gen, divisors::Vector{IR}, c::EqClass, col::Int)::Bool
  for d in divisors
    _readsStartValue(g, d) && continue
    local value = _staticValue(g, d, c.domain, col, false)
    (value isa Real && (iszero(value) || _roundoffElement(g, d, value))) && return true
  end
  return false
end

"""
    _largestCoefficient(g, c, col, acc, access, others) -> Bool

Whether solving the equation class `c` at the instance column `col` for its access `access` divides by a coefficient at
least as large as those of the other accesses `others` to elements of the same variable (literal or parameter
coefficients, the affine forms of `lhs - rhs`; false where one has no such coefficient, a nonlinear term): tearing a
tridiagonal loop to one iteration variable solved its equations `-v[i - 1] + 3 * v[i] - v[i + 1] = x[i]` for
`v[i + 1]`, amplifying round-off threefold per element, and `... + 0.1 * v[i]^3` ran into NaN (the same variable, so
the magnitudes compare; another variable's coefficient has other units).
"""
function _largestCoefficient(g::Gen, c::EqClass, col::Int, acc::Vector{Ref}, access::Int, others::Vector{Int})::Bool
  local name::String = acc[access].name
  local same::Vector{Int} = Int[k for k in others if acc[k].name == name && irKey(acc[k]) != irKey(acc[access])]
  isempty(same) && return true
  local residual::IR = Op(:-, IR[c.lhs, c.rhs])
  local magnitude::Function = function (k::Int)
    local form::Union{Nothing, Tuple{IR, IR}} = _affine(residual, irKey(acc[k]))
    (form === nothing || !_parametersOnly(g, form[1])) && return nothing
    local value = _staticValue(g, form[1], c.domain, col, false)
    return value isa Real ? abs(Float64(value)) : nothing
  end
  local own::Union{Nothing, Float64} = magnitude(access)
  own === nothing && return true
  for k in same
    local m::Union{Nothing, Float64} = magnitude(k)
    (m === nothing || m > own) && return false
  end
  return true
end

"""
    TornBlock(tears, residuals, batches, pattern)

A large block torn (`_tearBlock`): its iteration variables (unknown ids), its residual instances (positions in the
block, as many), the batches of the others in causal order ((class, the access each is solved for), positions in the
block), each solved explicitly for that access's unknown given the iteration variables, and the residuals' sparsity in
the iteration variables (rows, columns).
"""
struct TornBlock
  tears::Vector{Int}
  residuals::Vector{Int}
  batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}
  pattern::Tuple{Vector{Int}, Vector{Int}}
end

"""
The number of candidates for an iteration variable `_tearBlock` compares by their cascades (`_tearCascade`), the best by
its greedy score first; 1: the greedy choice alone.
"""
const TEAR_LOOKAHEAD = Base.RefValue{Int}(4096)

"""
    _readyOpen(outs) -> Int

The unknowns a torn block's instance has left when it runs (`_tearOrder`): one for an equation (it is solved for it),
none for an algorithm (`outs`, the unknowns it assigns: it runs once its inputs are known).
"""
_readyOpen(outs::Vector{Int})::Int = isempty(outs) ? 1 : 0

"The scratch of `_tearCascade`: the changes it undoes (known, used, open), its queue and the unknowns it has yet to take."
struct CascadeLogs
  known::Vector{Int}
  used::Vector{Int}
  open::Vector{Int}
  queue::Vector{Int}
  pending::Vector{Int}
end

CascadeLogs() = CascadeLogs(Int[], Int[], Int[], Int[], Int[])

"""
    _tearCascade(v, known, used, open, reads, readers, outs, solves) -> Int

The number of a torn block's unknowns known once `v` is (`_tearBlock`'s state not changed): `v` and those the
instances then left with one unknown solve explicitly, or the algorithms whose inputs are then known assign, in turn.
The state is changed in place and undone before it returns (a log of the changes): the cost is the cascade's, not the
block's.
"""
function _tearCascade(v::Int, known::BitVector, used::BitVector, open::Vector{Int}, reads::Vector{Vector{Tuple{Int, Int}}},
                      readers::Vector{Vector{Int}}, outs::Vector{Vector{Int}}, solves::Function,
                      logs::CascadeLogs = CascadeLogs())::Int
  local knownLog::Vector{Int} = empty!(logs.known); local usedLog::Vector{Int} = empty!(logs.used)
  local openLog::Vector{Int} = empty!(logs.open)
  local queue::Vector{Int} = empty!(logs.queue)
  local pending::Vector{Int} = push!(empty!(logs.pending), v)
  local learned::Int = 0
  while !isempty(pending)
    local next::Int = pop!(pending)
    known[next] || (known[next] = true; push!(knownLog, next))
    learned += 1
    for e in readers[next]
      open[e] -= 1
      push!(openLog, e)
      (open[e] == _readyOpen(outs[e]) && !used[e]) && push!(queue, e)
    end
    while !isempty(queue) && isempty(pending)
      local e::Int = popfirst!(queue)
      (used[e] || open[e] != _readyOpen(outs[e])) && continue
      if !isempty(outs[e])
        used[e] = true
        push!(usedLog, e)
        append!(pending, outs[e])
        continue
      end
      local (x::Int, access::Int) = reads[e][findfirst(y::Tuple{Int, Int} -> !known[y[1]], reads[e])]
      solves(e, x, access) || continue
      used[e] = true
      push!(usedLog, e)
      push!(pending, x)
    end
  end
  foreach(x::Int -> (known[x] = false), knownLog)
  foreach(e::Int -> (used[e] = false), usedLog)
  foreach(e::Int -> (open[e] += 1), openLog)
  return learned
end

"""
    _piecewiseInUnknowns(x, reads) -> Bool

Whether `x` is piecewise in the unknowns of an algebraic loop, with a kink or a jump between its pieces (`reads(r)`:
the access `r` may be one, as for `_affineIn`): a relation under `noEvent`, `abs`, `min`, `max`, `sign`, `floor`,
`ceil` or `trunc` of what reads one, an if-expression whose condition reads one. A relation with events and an
event-generating function hold their values in the loop's solve (`_affineIn`): an ideal thyristor's `if off[i]` is
not piecewise in the loop's unknowns.
"""
function _piecewiseInUnknowns(x::IR, reads::F)::Bool where {F <: Function}
  x isa Op || return false
  if x.op in (:<, :<=, :>, :>=, :abs, :min, :max, :sign, :floor, :ceil, :trunc)
    any(a::IR -> _affineIn(a, reads)[2], x.args) && return true
  elseif x.op === :if
    _affineIn(x.args[1], reads)[2] && return true
  end
  return any(a::IR -> _piecewiseInUnknowns(a, reads), x.args)
end

"""
    _tearOrder(reads, readers, outs, solves, lookahead) -> (order, tears, used)

A block's unknowns (by index) in causal order: while an instance has one unknown left that it solves (`solves(e, v,
access)`), it is solved for it, and an algorithm whose inputs are known (`outs[e]`, the unknowns it assigns; empty for
an equation) runs, all its outputs known; when none can, an unknown is torn (an iteration variable; not an algorithm's
output): the one whose being known lets the most instances be solved or run so, then the most read; with
`lookahead > 1`, of the `lookahead` best so, the one that solves the most unknowns in turn (`_tearCascade`). Returns
the solved (instance, unknown, access) in order (an algorithm's (instance, 0, 0)), the torn unknowns, and the
instances solved. NotSupported where only algorithms' outputs are left (algorithms that read each other's outputs).
"""
function _tearOrder(reads::Vector{Vector{Tuple{Int, Int}}}, readers::Vector{Vector{Int}}, outs::Vector{Vector{Int}},
                    solves::Function, lookahead::Int)::Tuple{Vector{Tuple{Int, Int, Int}}, Vector{Int}, BitVector}
  local nE::Int = length(reads); local nU::Int = length(readers)
  local known::BitVector = falses(nU); local used::BitVector = falses(nE)
  local assigned::BitVector = falses(nU)   #= an algorithm's output =#
  foreach(o::Vector{Int} -> foreach(x::Int -> (assigned[x] = true), o), outs)
  local open::Vector{Int} = Int[length(reads[e]) for e in 1:nE]
  local order::Vector{Tuple{Int, Int, Int}} = Tuple{Int, Int, Int}[]
  local tears::Vector{Int} = Int[]
  local queue::Vector{Int} = Int[e for e in 1:nE if open[e] == _readyOpen(outs[e])]
  #= the candidates ranked by their scores (`_tearScore`), the best first and the lowest index among equal ones, as a
     stable sort of the scores in the unknowns' order: (-unlocks, -readers left, unknown). A score changes only where
     an instance the unknown reads changes (an unknown it reads learned, the instance used): those are marked
     (`stale`) and scored again before the next tear, not all unknowns =#
  local ranked::DataStructures.SortedSet{Tuple{Int, Int, Int}} = DataStructures.SortedSet{Tuple{Int, Int, Int}}()
  local scoreOf::Vector{Tuple{Int, Int}} = fill((0, 0), nU)
  local isRanked::BitVector = falses(nU)
  local stale::BitVector = falses(nU)
  local staleList::Vector{Int} = Int[]
  local unrank! = (v::Int) -> (isRanked[v] && (delete!(ranked, (-scoreOf[v][1], -scoreOf[v][2], v)); isRanked[v] = false); nothing)
  local rank! = function (v::Int)
    scoreOf[v] = _tearScore(v, known, used, open, reads, readers, outs, solves)
    push!(ranked, (-scoreOf[v][1], -scoreOf[v][2], v))
    isRanked[v] = true
    return nothing
  end
  local touch! = function (e::Int)
    for (x::Int, _) in reads[e]
      (stale[x] || known[x] || assigned[x]) && continue
      stale[x] = true
      push!(staleList, x)
    end
    return nothing
  end
  local use! = (e::Int) -> (used[e] = true; touch!(e))
  for v in 1:nU
    (known[v] || assigned[v]) || rank!(v)
  end
  local learn!::Function = function (v::Int)
    known[v] = true
    unrank!(v)
    for e in readers[v]
      open[e] -= 1
      (open[e] == _readyOpen(outs[e]) && !used[e]) && push!(queue, e)
      touch!(e)
    end
  end
  while true
    while !isempty(queue)
      local e::Int = popfirst!(queue)
      (used[e] || open[e] != _readyOpen(outs[e])) && continue
      if !isempty(outs[e])
        use!(e)
        push!(order, (e, 0, 0))
        foreach(learn!, outs[e])
        continue
      end
      local (v::Int, access::Int) = reads[e][findfirst(x::Tuple{Int, Int} -> !known[x[1]], reads[e])]
      solves(e, v, access) || continue
      use!(e)
      push!(order, (e, v, access))
      learn!(v)
    end
    all(known) && break
    for v in staleList
      stale[v] = false
      known[v] && continue
      unrank!(v)
      rank!(v)
    end
    empty!(staleList)
    isempty(ranked) && ns("algorithms in an algebraic loop that read each other's outputs")
    local best::Int = first(ranked)[3]
    if lookahead > 1
      local bestCascade::Int = -1
      local seen::Int = 0
      local logs::CascadeLogs = CascadeLogs()
      for (minusUnlocks, _, v) in ranked
        (seen += 1) > lookahead && break
        #= one that unlocks no instance solves none in turn: its cascade is itself =#
        minusUnlocks == 0 && break
        local c::Int = _tearCascade(v, known, used, open, reads, readers, outs, solves, logs)
        c > bestCascade && ((best, bestCascade) = (v, c))
      end
    end
    push!(tears, best)
    learn!(best)
  end
  return (order, tears, used)
end

"""
    _tearScore(v, known, used, open, reads, readers, outs, solves) -> (unlocks, readers left)

The score of tearing `v` (`_tearOrder`): the instances its being known lets be solved or run (an equation left with
one other unknown it solves, an algorithm left with `v` as its one input), then the instances reading it not used.
"""
function _tearScore(v::Int, known::BitVector, used::BitVector, open::Vector{Int}, reads::Vector{Vector{Tuple{Int, Int}}},
                    readers::Vector{Vector{Int}}, outs::Vector{Vector{Int}}, solves::Function)::Tuple{Int, Int}
  local unlocks::Int = 0
  local left::Int = 0
  for e::Int in readers[v]
    used[e] && continue
    left += 1
    if !isempty(outs[e])
      open[e] == 1 && (unlocks += 1)
      continue
    end
    open[e] == 2 || continue
    local other::Union{Nothing, Int} = findfirst(x::Tuple{Int, Int} -> !known[x[1]] && x[1] != v, reads[e])
    (other !== nothing && solves(e, reads[e][other]...)) && (unlocks += 1)
  end
  return (unlocks, left)
end

"""
    _tearBlock(g, el, block, matchRow) -> TornBlock

A large block torn as omc tears (greedily, each instance solved for the unknown it determines last, not its matched
one; `_tearOrder`): an instance is solved for an unknown it solves explicitly (`_accessDivisors`, a divisor
nonzero at the instance, the largest coefficient among the elements of its variable it reads, `_largestCoefficient`;
not one it reads through two references). Torn twice, greedily and comparing `TEAR_LOOKAHEAD` candidates by their
cascades (MSL EngineV6's loops in 52 iteration variables instead of 100); the one with fewer iteration variables is
kept, the greedy one on a tie (the cascade can pick more: MSL ThreeSprings 4 instead of 3, one a spring length
guessed 0). A block piecewise in its unknowns (`_piecewiseInUnknowns`) is torn greedily only: which unknowns are
torn decides how the bounds between the pieces move with the iteration variables and the block's inputs. MSL
DifferentialAmplifier's op-amp limiter, torn by the cascade in two currents (4 greedily), reached its input from the
sources with a gain of 1e9: each step's guess, the last solution, was saturated at the next time, and Newton jumped
between the supplies. A branch on a mode held through the solve is not piecewise in the unknowns: MSL
ThyristorBridge2mPulse_DC_Drive's thyristors (`if off[i]`), 6 iteration variables by cascades, 12 greedily, whose
events at the start did not settle. An algorithm of the block runs once its inputs are known, all its outputs at
once (`_tearOrder`; they are not iteration variables, and no equation is solved for one): MSL Spice3's DIODE, its
inner node's voltage torn, `(cc, m_dCap) = diodeNoBypassCode(..., {pin, n.v})` computed from it. The instances
left are the residuals. The others in batches of one (class, access): by level (`_levelBatches`) or along the
longest chains (`_tornBatches`), the one of fewer statements (`_batchStatements`).
"""
function _tearBlock(g::Gen, el::InstanceTable, block::Vector{Int}, matchRow::Vector{Int})::TornBlock
  local n::Int = length(block)
  #= the block's unknowns (by index): each equation's matched one, each algorithm's outputs (`outs`, by instance) =#
  local unknownIds::Vector{Int} = Int[]
  local outs::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:n]
  for (e, r) in enumerate(block)
    if el.class[r] > 0
      push!(unknownIds, matchRow[r])
      continue
    end
    for u::Int in el.outs[r]
      push!(unknownIds, u)
      push!(outs[e], length(unknownIds))
    end
  end
  local nU::Int = length(unknownIds)
  local index::Dict{Int, Int} = Dict{Int, Int}(u => k for (k, u) in enumerate(unknownIds))
  local assigned::BitVector = falses(nU)   #= an algorithm's output =#
  foreach(o::Vector{Int} -> foreach(x::Int -> (assigned[x] = true), o), outs)
  #= each instance's unknowns of the block (by index) and the access of each (0 for an algorithm's inputs) =#
  local reads::Vector{Vector{Tuple{Int, Int}}} = Vector{Tuple{Int, Int}}[Tuple{Int, Int}[] for _ in 1:n]
  local readers::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:nU]
  for (e, r) in enumerate(block), i in el.uptr[r]:(el.uptr[r + 1] - 1)
    local v::Int = get(index, el.uid[i], 0)
    (v == 0 || any(x::Tuple{Int, Int} -> x[1] == v, reads[e])) && continue
    push!(reads[e], (v, el.upos[i]))
    push!(readers[v], e)
  end
  #= per class: its accesses and their divisors (`_accessDivisors`) =#
  local accessesOf::Dict{Int, Vector{Ref}} = Dict{Int, Vector{Ref}}()
  local divisorsOf::Dict{Int, Vector{Union{Nothing, Vector{IR}}}} = Dict{Int, Vector{Union{Nothing, Vector{IR}}}}()
  local solvesOnce::Function = function (e::Int, v::Int, access::Int)
    assigned[v] && return false
    local r::Int = block[e]
    (r, unknownIds[v]) in el.aliased && return false
    local c::EqClass = g.classes[el.class[r]]
    local acc::Vector{Ref} = get!(() -> accesses!(accesses!(Ref[], c.lhs), c.rhs), accessesOf, el.class[r])
    local ds::Union{Nothing, Vector{IR}} =
      get!(() -> _accessDivisors(g, c.lhs, c.rhs, String[irKey(x) for x in acc]), divisorsOf, el.class[r])[access]
    (ds !== nothing && _nonzeroDivisors(g, ds, c, el.col[r])) || return false
    return _largestCoefficient(g, c, el.col[r], acc, access, Int[x[2] for x in reads[e] if x[1] != v])
  end
  #= the tearing asks the same (instance, unknown, access) many times (each candidate's score and lookahead cascades);
     the answer is fixed here (`assigned` and `reads` set above), so it is computed once =#
  local solvesMemo::Dict{Tuple{Int, Int, Int}, Bool} = Dict{Tuple{Int, Int, Int}, Bool}()
  local solves::Function = (e::Int, v::Int, access::Int) -> get!(() -> solvesOnce(e, v, access)::Bool, solvesMemo, (e, v, access))
  #= (instance, unknown, access) in causal order, the iteration variables, the instances solved =#
  local (order::Vector{Tuple{Int, Int, Int}}, tears::Vector{Int}, used::BitVector) = _tearOrder(reads, readers, outs, solves, 1)
  local unknowns::Set{Tuple{String, Bool}} = _unknownVariables(g, unknownIds)
  local readsUnknown::Function = (r::Ref) -> (r.name, r.der) in unknowns
  if TEAR_LOOKAHEAD[] > 1 && !any(ci::Int -> _piecewiseInUnknowns(g.classes[ci].lhs, readsUnknown) ||
                                             _piecewiseInUnknowns(g.classes[ci].rhs, readsUnknown),
                                  Set{Int}(el.class[r] for r in block if el.class[r] > 0))
    local cascaded::Tuple{Vector{Tuple{Int, Int, Int}}, Vector{Int}, BitVector} =
      _tearOrder(reads, readers, outs, solves, TEAR_LOOKAHEAD[])
    length(cascaded[2]) < length(tears) && ((order, tears, used) = cascaded)
  end
  local residuals::Vector{Int} = Int[]
  for e in 1:n
    used[e] || push!(residuals, e)
  end
  #= as many as iteration variables: each equation solved determines one unknown, each other unknown an equation
     determines is torn =#
  #= the batches by level and along the longest chains (`_tornBatches`): the one of fewer statements =#
  local classes::Vector{Int} = Int[el.class[r] for r in block]
  local batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}} = _levelBatches(classes, order, reads, outs, nU)
  local byChains::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}} = _tornBatches(classes, order, reads, outs, nU)
  _batchStatements(byChains) < _batchStatements(batches) && (batches = byChains)
  #= the residuals' sparsity: the iteration variables each reads, directly or through the instances solved before =#
  local dep::Vector{BitSet} = BitSet[BitSet() for _ in 1:nU]
  for (t, v) in enumerate(tears)
    push!(dep[v], t)
  end
  for (e, v, _) in order
    if v == 0
      for o::Int in outs[e], (x, _) in reads[e]
        union!(dep[o], dep[x])
      end
    else
      for (x, _) in reads[e]
        x == v || union!(dep[v], dep[x])
      end
    end
  end
  local I::Vector{Int} = Int[]; local J::Vector{Int} = Int[]
  for (t, e) in enumerate(residuals)
    local cols::BitSet = BitSet()
    foreach(x::Tuple{Int, Int} -> union!(cols, dep[x[1]]), reads[e])
    for j in cols
      push!(I, t); push!(J, j)
    end
  end
  return TornBlock(Int[unknownIds[v] for v in tears], residuals, batches, (I, J))
end

"""
    _levelBatches(classes, order, reads, outs, nU) -> batches

The batches of a torn block's solved instances (`_tearBlock`'s `order`; `classes`: each instance's class) by level (an
instance after the instances that solve what it reads, an iteration variable at level 0), then (class, access); an
algorithm's (its class, 0).
"""
function _levelBatches(classes::Vector{Int}, order::Vector{Tuple{Int, Int, Int}}, reads::Vector{Vector{Tuple{Int, Int}}},
                       outs::Vector{Vector{Int}}, nU::Int)::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}
  local level::Vector{Int} = zeros(Int, nU)   #= by unknown: 0 for an iteration variable =#
  local byKey::Dict{Tuple{Int, Int, Int}, Vector{Int}} = Dict{Tuple{Int, Int, Int}, Vector{Int}}()
  for (e, v, access) in order
    local at::Int = 1 + maximum((level[x] for (x, _) in reads[e] if x != v); init = 0)
    if v == 0
      foreach(o::Int -> (level[o] = at), outs[e])
    else
      level[v] = at
    end
    push!(get!(() -> Int[], byKey, (at, classes[e], access)), e)
  end
  return Tuple{Tuple{Int, Int}, Vector{Int}}[((k[2], k[3]), byKey[k]) for k in sort!(collect(keys(byKey)))]
end

"""
The statements of a torn block's batches (`_tearBlock`): one for an instance alone, two for a loop over two or more
(`_loopCode`'s loop, its indices computed from the column, about two instances' code).
"""
_batchStatements(batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}})::Int =
  sum(b::Tuple{Tuple{Int, Int}, Vector{Int}} -> min(length(b[2]), 2), batches; init = 0)

"""
    _tornBatches(classes, order, reads, outs, nU) -> batches

The batches of a torn block's solved instances (`_tearBlock`'s `order`; `classes`: each instance's class) along its
longest chains: Kahn's algorithm (`ReadyQueues`, as `_schedule`'s: all ready instances of one (class, access) at a
time, a key whose remaining instances are all ready first, consecutive equal keys merged), else the key whose ready
instance has the longest chain of solves after it, so that the instances off the chains wait for the others of their
class. An instance after those that solve what it reads; an iteration variable is known from the start; an
algorithm's key is (its class, 0). Each batch's instances in the block's order. MSL EngineV6's large block of 1055
instances: its six cylinders reached one after another along the crankshaft's cut torques (12 levels each), by level
695 batches, along the chains 492 (BLOCK_13! 37429 nodes to 24377).
"""
function _tornBatches(classes::Vector{Int}, order::Vector{Tuple{Int, Int, Int}}, reads::Vector{Vector{Tuple{Int, Int}}},
                      outs::Vector{Vector{Int}}, nU::Int)::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}
  local nN::Int = length(order)
  local producer::Vector{Int} = zeros(Int, nU)   #= by unknown: its node in `order`, 0 for an iteration variable =#
  for (k, (e, v, _)) in enumerate(order)
    if v == 0
      foreach(o::Int -> (producer[o] = k), outs[e])
    else
      producer[v] = k
    end
  end
  local indeg::Vector{Int} = zeros(Int, nN)
  local dependents::Vector{Vector{Int}} = Vector{Int}[Int[] for _ in 1:nN]
  local seen::BitSet = BitSet()
  for (k, (e, v, _)) in enumerate(order)
    empty!(seen)
    for (x, _) in reads[e]
      x == v && continue
      local q::Int = producer[x]
      (q == 0 || q == k || q in seen) && continue
      push!(seen, q)
      push!(dependents[q], k)
      indeg[k] += 1
    end
  end
  #= each node's height: the longest chain of solves from it to the block's end (`order` is causal) =#
  local height::Vector{Int} = ones(Int, nN)
  for k in nN:-1:1, d in dependents[k]
    height[k] = max(height[k], height[d] + 1)
  end
  local key::Function = (k::Int) -> (classes[order[k][1]], order[k][3])
  local ready::ReadyQueues = ReadyQueues()
  for k in 1:nN
    ready.remaining[key(k)] = get(ready.remaining, key(k), 0) + 1
  end
  local entry::Function = function (q::Tuple{Int, Int})
    local nodes::Vector{Int} = ready.queues[q]
    return (length(nodes) != ready.remaining[q], -maximum((height[k] for k in nodes); init = 0), q)
  end
  local readyNode!::Function = function (k::Int)
    push!(get!(() -> Int[], ready.queues, key(k)), k)
    push!(ready.heap, entry(key(k)))
    return nothing
  end
  for k in 1:nN
    indeg[k] == 0 && readyNode!(k)
  end
  local batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}} = Tuple{Tuple{Int, Int}, Vector{Int}}[]
  local done::Int = 0
  while true
    while !isempty(ready.heap)
      local top::Tuple{Bool, Int, Tuple{Int, Int}} = first(ready.heap)
      (!isempty(ready.queues[top[3]]) && top == entry(top[3])) && break
      pop!(ready.heap)
    end
    isempty(ready.heap) && break
    local (best::Tuple{Int, Int}, taken::Vector{Int}) = _takeBest!(ready)
    done += length(taken)
    local es::Vector{Int} = sort!(Int[order[k][1] for k in taken])
    if !isempty(batches) && batches[end][1] == best
      append!(batches[end][2], es)
    else
      push!(batches, (best, es))
    end
    for k in taken, d in dependents[k]
      indeg[d] -= 1
      indeg[d] == 0 && readyNode!(d)
    end
  end
  done == nN || error("a torn block's solved instances in a cycle")
  return batches
end

"The family of each block of `loops` (by its template)."
function _blockFamilies(el::InstanceTable, pos::Vector{Int}, loops::LoopBlocks)::Vector{Int}
  local byTemplate::Dict{Vector{Tuple{Int, Int}}, Int} = Dict{Vector{Tuple{Int, Int}}, Int}(t => f for (f, t) in enumerate(loops.families))
  return Int[byTemplate[Tuple{Int, Int}[(el.class[r], pos[r]) for r in b]] for b in loops.blocks]
end

"""
The strongly connected components of a graph (successor lists; Tarjan's algorithm with an explicit stack): the
component of each node.
"""
function _components(succ::Vector{Vector{Int}})::Vector{Int}
  local n::Int = length(succ)
  local index::Vector{Int} = zeros(Int, n); local low::Vector{Int} = zeros(Int, n); local onStack::BitVector = falses(n)
  local comp::Vector{Int} = zeros(Int, n)
  local stack::Vector{Int} = Int[]; local counter::Int = 0; local ncomp::Int = 0
  local work::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[]
  for v0 in 1:n
    index[v0] == 0 || continue
    push!(work, (v0, 1))
    while !isempty(work)
      local (v::Int, i::Int) = work[end]
      if i == 1
        counter += 1; index[v] = counter; low[v] = counter
        push!(stack, v); onStack[v] = true
      end
      local descended::Bool = false
      local k::Int = i
      while k <= length(succ[v])
        local w::Int = succ[v][k]
        k += 1
        if index[w] == 0
          work[end] = (v, k)
          push!(work, (w, 1))
          descended = true
          break
        elseif onStack[w]
          low[v] = min(low[v], index[w])
        end
      end
      descended && continue
      pop!(work)
      if low[v] == index[v]
        ncomp += 1
        while true
          local w::Int = pop!(stack)
          onStack[w] = false
          comp[w] = ncomp
          w == v && break
        end
      end
      isempty(work) || (low[work[end][1]] = min(low[work[end][1]], low[v]))
    end
  end
  return comp
end

"""
The instances that read what each instance produces (the edges of the instances' graph), without the edges of `cuts`
(producer, reader). With `comp` (the instances' strongly connected sets), the reads of a `settled` unknown within the
set of its producer are cut too, into `cuts` (`_scheduleWithLoops`).
"""
function _instanceSuccessors!(cuts::Set{Tuple{Int, Int}}, el::InstanceTable, matchRow::Vector{Int},
                              producer::Vector{Int}, settled::BitVector, comp::Vector{Int})::Vector{Vector{Int}}
  local N::Int = length(el.class)
  local succ::Vector{Vector{Int}} = [Int[] for _ in 1:N]
  for r in 1:N, i in el.uptr[r]:(el.uptr[r + 1] - 1)
    local u::Int = el.uid[i]
    u == matchRow[r] && continue
    local q::Int = producer[u]
    (q == 0 || q == r) && continue
    (!isempty(comp) && settled[u] && comp[q] == comp[r]) && push!(cuts, (q, r))
    (q, r) in cuts && continue
    push!(succ[q], r)
  end
  return succ
end

"""
The schedule of a model with algebraic loops (`_schedule`'s, where Kahn's algorithm leaves instances in cycles): the
strongly connected sets of instances blocks (`LoopBlocks`), each solved as one; the blocks of a template batched by
family (key (0, family), the batch listing block numbers), the other instances as `_schedule` batches them. A
block's algorithm runs from its iterates (`_largeBlocks`). A loop through a discrete unknown the event iteration
settles (`settled`: its equation reads the
continuous variables through relations only, an ideal diode's `off = s < 0`) is cut at that unknown: its readers in the
loop read its last value (it does not change between events; at an event the sweeps repeat until it stays, as
OpenModelica's mixed systems), its own instance comes after the loop, which is of the continuous unknowns.
"""
function _scheduleWithLoops(el::InstanceTable, matchRow::Vector{Int}, producer::Vector{Int}, pos::Vector{Int},
                            settled::BitVector)
  local N::Int = length(el.class)
  local cuts::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
  local succ::Vector{Vector{Int}} = _instanceSuccessors!(cuts, el, matchRow, producer, settled, Int[])
  local comp::Vector{Int} = _components(succ)
  if any(settled)
    #= cut, and the sets again: until no settled unknown is read within the set of its producer =#
    for _ in 1:N
      local before::Int = length(cuts)
      succ = _instanceSuccessors!(cuts, el, matchRow, producer, settled, comp)
      length(cuts) == before && break
      comp = _components(succ)
    end
  end
  local members::Dict{Int, Vector{Int}} = Dict{Int, Vector{Int}}()
  for r in 1:N
    push!(get!(() -> Int[], members, comp[r]), r)
  end
  local blocks::Vector{Vector{Int}} = Vector{Int}[]
  local blockOf::Vector{Int} = zeros(Int, N)
  for c in sort!(collect(keys(members)))
    local rs::Vector{Int} = members[c]
    length(rs) > 1 || continue
    sort!(rs; by = r::Int -> (el.class[r], pos[r], el.col[r]))
    push!(blocks, rs)
    foreach(r::Int -> (blockOf[r] = length(blocks)), rs)
  end
  local families::Vector{Vector{Tuple{Int, Int}}} = Vector{Tuple{Int, Int}}[]
  local familyOf::Dict{Vector{Tuple{Int, Int}}, Int} = Dict{Vector{Tuple{Int, Int}}, Int}()
  local blockFamily::Vector{Int} = Int[]
  for b in blocks
    local t::Vector{Tuple{Int, Int}} = Tuple{Int, Int}[(el.class[r], pos[r]) for r in b]
    push!(blockFamily, get!(() -> (push!(families, t); length(families)), familyOf, t))
  end
  #= Kahn's algorithm on the condensed graph: an instance, or a block (node N + block) =#
  local node::Function = (r::Int) -> blockOf[r] > 0 ? N + blockOf[r] : r
  local nNodes::Int = N + length(blocks)
  local indeg::Vector{Int} = zeros(Int, nNodes)
  local dependents::Vector{Vector{Int}} = [Int[] for _ in 1:nNodes]
  local seen::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
  for q in 1:N, r in succ[q]
    local (a::Int, b::Int) = (node(q), node(r))
    (a == b || (a, b) in seen) && continue
    push!(seen, (a, b))
    push!(dependents[a], b)
    indeg[b] += 1
  end
  local live::Vector{Int} = Int[n for n in 1:nNodes if n > N || blockOf[n] == 0]
  local key::Function = (n::Int) -> n <= N ? (el.class[n], pos[n]) : (0, blockFamily[n - N])
  local ready::ReadyQueues = ReadyQueues()
  for n in live
    ready.remaining[key(n)] = get(ready.remaining, key(n), 0) + 1
  end
  for n in live
    indeg[n] == 0 && _ready!(ready, key(n), n)
  end
  local batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}} = Tuple{Tuple{Int, Int}, Vector{Int}}[]
  local done::Int = 0
  while _hasReady!(ready)
    local (best::Tuple{Int, Int}, batch::Vector{Int}) = _takeBest!(ready)
    done += length(batch)
    local items::Vector{Int} = best[1] == 0 ? Int[n - N for n in batch] : batch
    if !isempty(batches) && batches[end][1] == best
      append!(batches[end][2], items)
    else
      push!(batches, (best, items))
    end
    for n in batch, d in dependents[n]
      indeg[d] -= 1
      indeg[d] == 0 && _ready!(ready, key(d), d)
    end
  end
  done == length(live) || ns("algebraic loop through the blocks ($(length(live) - done) left)")
  return (batches, pos, producer, LoopBlocks(blocks, blockOf, families))
end

"""
    _freeParameterDeps(g, el, batches, producer, loops) -> Vector{Set{Tuple{String, Int}}}

The elements (name, column-major index) of the parameters with fixed = false that every equation instance reads,
directly or through the unknowns it reads (in schedule order, as `_stateDeps`; a loop block's instances all of the
block's): the initialization's unknowns an initial equation of an algebraic variable can determine (MSL
InitSpringConstant: `rev.a = 0` fixes the spring's c through the equations). Empty sets for a model without them.
"""
function _freeParameterDeps(g::Gen, el::InstanceTable, batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}},
                            producer::Vector{Int},
                            loops::LoopBlocks)::Vector{Set{Tuple{String, Int}}}
  local N::Int = length(el.class)
  local deps::Vector{Set{Tuple{String, Int}}} = [Set{Tuple{String, Int}}() for _ in 1:N]
  isempty(g.freeParams) && return deps
  local free::Set{String} = _initialFreeParams(g)
  local done::BitVector = falses(N)
  #= the free parameter elements an instance reads itself =#
  local own::Function = (r::Int, s::Set{Tuple{String, Int}}) -> begin
    el.class[r] > 0 || return s
    local c::EqClass = g.classes[el.class[r]]
    for a::Ref in accesses!(accesses!(Ref[], c.lhs), c.rhs)
      a.name in free || continue
      local info::VarInfo = g.vars[a.name]
      local idx::Vector{Int} = Int[_evalInt(g, x, c.domain, el.col[r]) for x in a.subs]
      push!(s, (a.name, isempty(info.dims) ? 1 : LinearIndices(Tuple(info.dims))[idx...]))
    end
    return s
  end
  local through::Function = (r::Int, s::Set{Tuple{String, Int}}, skip::Function) -> begin
    for i::Int in el.uptr[r]:(el.uptr[r + 1] - 1)
      local q::Int = producer[el.uid[i]]
      (q == 0 || skip(q) || !done[q]) && continue
      union!(s, deps[q])
    end
    return s
  end
  for ((ci::Int, _), batch::Vector{Int}) in batches
    if ci == 0
      for b::Int in batch
        local rs::Vector{Int} = loops.blocks[b]
        local s::Set{Tuple{String, Int}} = Set{Tuple{String, Int}}()
        for r::Int in rs
          own(r, s)
          through(r, s, (q::Int) -> loops.blockOf[q] == b)
        end
        for r::Int in rs
          deps[r] = s
          done[r] = true
        end
      end
      continue
    end
    for r::Int in batch
      deps[r] = through(r, own(r, Set{Tuple{String, Int}}()), (q::Int) -> q == r)
      done[r] = true
    end
  end
  return deps
end

"""
The states every equation instance depends on, through the algebraic unknowns it reads
(in schedule order; not through a discrete unknown a loop was cut at, which comes after its readers); nothing when
that would be large.
"""
function _stateDeps(el::InstanceTable, matchRow, batches, producer, loops::LoopBlocks)
  local N = length(el.class)
  local deps = Vector{Vector{Int}}(undef, N)
  local total = 0
  for ((ci, _), batch) in batches
    if ci == 0
      #= a block: the states its instances read, through the unknowns of others (solved together) =#
      for b in batch
        local rs::Vector{Int} = loops.blocks[b]
        local s::Set{Int} = Set{Int}()
        for r in rs
          union!(s, @view(el.sid[el.sptr[r]:(el.sptr[r + 1] - 1)]))
          for i in el.uptr[r]:(el.uptr[r + 1] - 1)
            local q::Int = producer[el.uid[i]]
            #= not scheduled yet: a discrete unknown the loop was cut at (`_scheduleWithLoops`), constant between
               events: no dependency on the states =#
            (q == 0 || loops.blockOf[q] == b || !isassigned(deps, q)) && continue
            union!(s, deps[q])
          end
        end
        local d::Vector{Int} = sort!(collect(s))
        foreach(r::Int -> (deps[r] = d), rs)
        total += length(d) * length(rs)
        total > 20_000_000 && return nothing
      end
      continue
    end
    for r in batch
      local s = Set{Int}(@view el.sid[el.sptr[r]:(el.sptr[r + 1] - 1)])
      for i in el.uptr[r]:(el.uptr[r + 1] - 1)
        local u = el.uid[i]
        (u == matchRow[r] || !isassigned(deps, producer[u])) && continue
        union!(s, deps[producer[u]])
      end
      deps[r] = sort!(collect(s))
      total += length(deps[r])
      total > 20_000_000 && return nothing
    end
  end
  return deps
end

"""
State dependencies of every state derivative (the Jacobian's rows).
"""
function _jacobianPattern(el::InstanceTable, matchRow, deps, nStates::Int)
  deps === nothing && return nothing
  local N = length(el.class)
  local n::Int = 0
  for r in 1:N
    (1 <= matchRow[r] <= nStates) && (n += 1 + length(deps[r]))
  end
  local I::Vector{Int} = Vector{Int}(undef, n); local J::Vector{Int} = Vector{Int}(undef, n)
  local k::Int = 0
  for r in 1:N
    local u = matchRow[r]
    (1 <= u <= nStates) || continue
    k += 1
    I[k] = u; J[k] = u
    for c in deps[r]
      k += 1
      I[k] = u; J[k] = c
    end
  end
  return (I, J)
end

#= ---------------------------------------------------------------- solving =#

"The number of `x`'s accesses (`accesses!`), counted without a vector of them."
function _nAccesses(x::IR)::Int
  x isa Ref && return 1
  if x isa Op
    local n::Int = 0
    for a::IR in (x.op === :reduce ? _reductionTerms(x) : x.args)
      n += _nAccesses(a)
    end
    return n
  end
  x isa Rel && return _nAccesses(x.lhs) + _nAccesses(x.rhs)
  x isa EvFn && return _nAccesses(x.arg)
  return 0
end

"""
The equation lhs = rhs solved for its access number `pos` (accesses numbered over lhs,
then rhs): the access and the expression it equals. Through a call of a function with an inverse annotation for the
argument that holds the access (`inverses`, by the function's name): `y = f(a1, ..., an)` is `ai = g(...)`, the
inverse's call with `f`'s inputs as the arguments and its output as `y` (as omc, ExpressionSolve.solveInverse; the
functions need not be exact inverses: Buildings' basicFlowFunction_m_flow and basicFlowFunction_dp differ by 14% in
the laminar region, and omc and Dymola take the annotated one). An access read twice, once in each argument of one
`homotopy(actual, simplified)` and not affine there: `homotopy` of the two arguments' solutions, the actual one's at
λ = 1 (omc solves the simulation's equations with homotopy() as its actual argument; Buildings' flow resistances,
`dp = homotopy(basicFlowFunction_m_flow(m_flow, ...), dp_nominal * m_flow / m_flow_nominal)`).
"""
function _solveFor(@nospecialize(lhs::IR), @nospecialize(rhs::IR), pos::Int, text::String, inverses::Dict{String, Vector{SC.FunctionInverse}})
  local acc::Vector{Ref} = accesses!(accesses!(Ref[], lhs), rhs)
  local key::String = irKey(acc[pos])
  #= an access in a reduction kept as one: solved through it written out (its accesses in the same order) =#
  if _holdsReduction(lhs) || _holdsReduction(rhs)
    local (l::IR, r::IR) = (_writtenOutReading(lhs, key), _writtenOutReading(rhs, key))
    (l === lhs && r === rhs) || return _solveFor(l, r, pos, text, inverses)
  end
  local reads::Int = count(r::Ref -> _isKey(r, key), acc)
  #= read more than once: affine, or (below) twice under one homotopy() =#
  local twice::Bool = false
  if reads > 1
    (_affine(lhs, key) === nothing || _affine(rhs, key) === nothing) || return _solveLinear(lhs, rhs, acc[pos], text)
    reads == 2 || ns("cannot solve for an unknown it reads nonlinearly in: $(text)")
    twice = true
  end
  local nl::Int = _nAccesses(lhs)
  local inLhs::Bool = pos <= nl
  local s::IR = inLhs ? lhs : rhs
  local o::IR = inLhs ? rhs : lhs
  local k::Int = inLhs ? pos : pos - nl
  while true
    if s isa Ref && k == 1
      twice && ns("cannot solve for an unknown it reads nonlinearly in: $(text)")
      return (s, o)
    end
    s isa Op || ns("cannot solve for an unknown in: $(text)")
    if twice && s.op === :homotopy
      local positions::Vector{Int} = Int[]
      for a::IR in s.args
        local inArgument::Vector{Int} = findall(r::Ref -> irKey(r) == key, accesses!(Ref[], a))
        length(inArgument) == 1 || ns("cannot solve for an unknown it reads nonlinearly in: $(text)")
        push!(positions, inArgument[1])
      end
      return (acc[pos], Op(:homotopy, IR[_solveFor(a, o, p, text, inverses)[2] for (a::IR, p::Int) in zip(s.args, positions)]))
    end
    #= the argument holding access k =#
    local j::Int = 0; local before::Int = 0
    for (ai::Int, a::IR) in enumerate(s.args)
      local na::Int = _nAccesses(a)
      if k <= before + na
        j = ai
        break
      end
      before += na
    end
    local a::IR = s.args[j]
    #= without a comprehension: its filter would box the reassigned s and j =#
    local others::Vector{IR} = deleteat!(copy(s.args), j)
    if s.op === :+
      o = Op(:-, IR[o, length(others) == 1 ? others[1] : Op(:+, others)])
    elseif s.op === :- && j == 1
      o = Op(:+, IR[o, s.args[2]])
    elseif s.op === :- && j == 2
      o = Op(:-, IR[s.args[1], o])
    elseif s.op === :neg
      o = Op(:neg, IR[o])
    elseif s.op === :* && length(s.args) == 2
      o = Op(:/, IR[o, others[1]])
    elseif s.op === :/ && j == 1
      o = Op(:*, IR[o, s.args[2]])
    elseif s.op === :/ && j == 2
      o = Op(:/, IR[s.args[1], o])
    elseif s.op === :fcall
      local inverse::Union{Nothing, IR} = _inverseCall(s, j - 1, o, inverses)
      inverse === nothing && ns("cannot solve for an unknown under $(s.op) in: $(text)")
      o = inverse
    else
      ns("cannot solve for an unknown under $(s.op) in: $(text)")
    end
    s = a
    k -= before
  end
end

"""
The call `f(a1, ..., an)` (`call`, a `:fcall`: the function's name, then the arguments) equal to `value`, as its
`input`-th argument's value by the function's inverse annotation for that input: the inverse's call of the arguments
and `value`; `nothing` without one, or where the call's arguments are not the function's inputs one to one.
"""
function _inverseCall(call::Op, input::Int, value::IR, inverses::Dict{String, Vector{SC.FunctionInverse}})::Union{Nothing, IR}
  isempty(inverses) && return nothing
  local name::Lit = call.args[1]::Lit
  local candidates::Union{Nothing, Vector{SC.FunctionInverse}} = get(inverses, String(name.v::Symbol), nothing)
  candidates === nothing && return nothing
  local k::Union{Nothing, Int} = findfirst(c::SC.FunctionInverse -> c.input == input, candidates)
  k === nothing && return nothing
  local inverse::SC.FunctionInverse = candidates[k]
  all(a::Int -> a < length(call.args), inverse.arguments) || return nothing
  return Op(:fcall, IR[Lit(Symbol(inverse.name)); IR[a == 0 ? value : call.args[a + 1] for a in inverse.arguments]])
end

"""
    _functionInverses(functions) -> Dict{String, Vector{SC.FunctionInverse}}

The inverse annotations `_solveFor` solves by, by function: those of a function of one output and as many arguments
at its calls as inputs (none an array or a record a call passes as several), whose inverse is a function of the
model with one output and as many inputs as the annotation gives arguments.
"""
function _functionInverses(functions::Vector{SC.ModelicaFunction})::Dict{String, Vector{SC.FunctionInverse}}
  local inverses::Dict{String, Vector{SC.FunctionInverse}} = Dict{String, Vector{SC.FunctionInverse}}()
  any(f::SC.ModelicaFunction -> !isempty(f.inverses), functions) || return inverses
  local byName::Dict{String, SC.ModelicaFunction} = Dict{String, SC.ModelicaFunction}(f.name => f for f in functions)
  local scalar = (vs::Vector{SC.FunctionVariable}) ->
    all(v::SC.FunctionVariable -> isempty(v.dimensions) && v.ty isa Union{SC.TYPE_REAL, SC.TYPE_INTEGER, SC.TYPE_BOOL}, vs)
  for f::SC.ModelicaFunction in functions
    (isempty(f.inverses) || length(f.outputs) != 1 || !scalar(f.inputs) || !scalar(f.outputs)) && continue
    local kept::Vector{SC.FunctionInverse} = SC.FunctionInverse[]
    for inverse::SC.FunctionInverse in f.inverses
      local h::Union{Nothing, SC.ModelicaFunction} = get(byName, inverse.name, nothing)
      (h !== nothing && length(h.outputs) == 1 && length(h.inputs) == length(inverse.arguments) && scalar(h.inputs) &&
       scalar(h.outputs)) && push!(kept, inverse)
    end
    isempty(kept) || (inverses[f.name] = kept)
  end
  return inverses
end

"""
`x` as `a * u + b` for the access `u` (by its key), `a` and `b` free of it: (a, b); `nothing` where `x` is not affine
in it (through +, -, negation, a product of one factor that reads it, a quotient of a numerator that does).
"""
function _affine(x::IR, key::String)::Union{Nothing, Tuple{IR, IR}}
  _readsKey(x, key) || return (Lit(0.0), x)
  x isa Ref && return (Lit(1.0), Lit(0.0))
  x isa Op || return nothing
  if x.op in (:+, :-, :neg)
    local parts::Vector{Tuple{IR, IR}} = Vector{Tuple{IR, IR}}(undef, length(x.args))
    for (k::Int, a::IR) in enumerate(x.args)
      local ab::Union{Nothing, Tuple{IR, IR}} = _affine(a, key)
      ab === nothing && return nothing
      parts[k] = ab
    end
    x.op === :neg && return (_neg(parts[1][1]), _neg(parts[1][2]))
    x.op === :- && length(parts) == 2 && return (_sub(parts[1][1], parts[2][1]), _sub(parts[1][2], parts[2][2]))
    x.op === :- && return nothing
    return (mapfoldl(first, _add, parts), mapfoldl(last, _add, parts))
  elseif x.op === :*
    local reading::Vector{Int} = findall(a::IR -> _readsKey(a, key), x.args)
    length(reading) == 1 || return nothing
    local abFactor::Union{Nothing, Tuple{IR, IR}} = _affine(x.args[reading[1]], key)
    abFactor === nothing && return nothing
    local factor::IR = foldl(_mul, IR[a for (i, a) in enumerate(x.args) if i != reading[1]])
    return (_mul(factor, abFactor[1]), _mul(factor, abFactor[2]))
  elseif x.op === :/ && length(x.args) == 2 && !_readsKey(x.args[2], key)
    local abNumerator::Union{Nothing, Tuple{IR, IR}} = _affine(x.args[1], key)
    abNumerator === nothing && return nothing
    return (Op(:/, IR[abNumerator[1], x.args[2]]), Op(:/, IR[abNumerator[2], x.args[2]]))
  elseif x.op === :if && length(x.args) == 3 && !_readsKey(x.args[1], key)
    #= an if-expression on a condition that does not read it (an if-equation's residual, `_ifResidual`): affine in
       each branch; not where it is missing from one branch only (its coefficient zero there: no explicit solution) =#
    local abThen::Union{Nothing, Tuple{IR, IR}} = _affine(x.args[2], key)
    local abElse::Union{Nothing, Tuple{IR, IR}} = _affine(x.args[3], key)
    (abThen === nothing || abElse === nothing) && return nothing
    _isLit(abThen[1], 0.0) != _isLit(abElse[1], 0.0) && return nothing
    local coefficient::IR = _isLit(abThen[1], 0.0) ? Lit(0.0) : Op(:if, IR[x.args[1], abThen[1], abElse[1]])
    return (coefficient, Op(:if, IR[x.args[1], abThen[2], abElse[2]]))
  end
  return nothing
end

"""
    _unknownVariables(g, ids) -> Set{Tuple{String, Bool}}

The variables of the unknowns `ids` (a state's index for its derivative, an algebraic variable's after the states), as
(name, der) of the accesses that read them: every element of an array that holds one counts (`_affineIn` then errs
toward a nonlinear loop).
"""
function _unknownVariables(g::Gen, ids::AbstractArray{Int})::Set{Tuple{String, Bool}}
  local found::Set{Tuple{String, Bool}} = Set{Tuple{String, Bool}}()
  local nS::Int = g.nStates
  #= the states' and the algebraic variables' positions, sorted: a variable holds one where the first position past
     its offset is within its elements (a search per variable, not a scan of `ids`) =#
  local states::Vector{Int} = sort!(Int[u for u in ids if u <= nS])
  local algs::Vector{Int} = sort!(Int[u - nS for u in ids if u > nS])
  for (name::String, info::VarInfo) in g.vars
    local n::Int = prod(info.dims; init = 1)
    if info.kind === :state
      _holdsPosition(states, info.offset, n) && push!(found, (name, true))
    elseif info.kind === :alg
      _holdsPosition(algs, info.offset, n) && push!(found, (name, false))
    end
  end
  return found
end

"Whether the sorted positions `sorted` hold one in `offset + 1 : offset + n`."
function _holdsPosition(sorted::Vector{Int}, offset::Int, n::Int)::Bool
  local k::Int = searchsortedfirst(sorted, offset + 1)
  return k <= length(sorted) && sorted[k] <= offset + n
end

"""
    _affineIn(x, reads) -> Tuple{Bool, Bool}

Whether `x` is affine in the unknowns of an algebraic loop, and whether it reads one (`reads(r)`: the access `r` may be
one). Affine through +, -, negation, noEvent and homotopy of affine arguments, a product of which one factor reads
an unknown, a quotient whose numerator does, and an if-expression whose condition does not. A relation and an
event-generating function hold their values in a loop's solve (`_relationAt` with `mode` false), so they read none. An
access whose subscript reads an unknown is not affine, nor is any other operation on one.
"""
function _affineIn(x::IR, reads::F)::Tuple{Bool, Bool} where {F <: Function}
  if x isa Ref
    any(s::IR -> _affineIn(s, reads)[2], x.subs) && return (false, true)
    return (true, reads(x))
  end
  x isa Op || return (true, false)
  local parts::Vector{Tuple{Bool, Bool}} = Tuple{Bool, Bool}[_affineIn(a, reads) for a in x.args]
  any(last, parts) || return (true, false)
  local n::Int = length(parts)
  if x.op in (:+, :-, :neg, :noEvent, :homotopy) || (x.op === :reduce && _reductionFold(x) === :+)
    return (all(first, parts), true)
  elseif x.op === :*
    return (all(first, parts) && count(last, parts) == 1, true)
  elseif x.op === :/
    return (n == 2 && parts[1][1] && !parts[2][2], true)
  elseif x.op === :if
    return (n == 3 && !parts[1][2] && parts[2][1] && parts[3][1], true)
  elseif x.op === :probed
    #= a relation's value with its abs() argument's probe, evaluated for its crossing only =#
    return (parts[1][1], true)
  end
  return (false, true)
end

_isLit(x::IR, v::Float64)::Bool = x isa Lit && x.v isa Real && x.v == v

_add(a::IR, b::IR)::IR = _isLit(a, 0.0) ? b : _isLit(b, 0.0) ? a : Op(:+, IR[a, b])

_sub(a::IR, b::IR)::IR = _isLit(b, 0.0) ? a : _isLit(a, 0.0) ? _neg(b) : Op(:-, IR[a, b])

_neg(a::IR)::IR = _isLit(a, 0.0) ? a : (a isa Lit && a.v isa Real) ? Lit(-a.v) : Op(:neg, IR[a])

_mul(a::IR, b::IR)::IR = (_isLit(a, 0.0) || _isLit(b, 0.0)) ? Lit(0.0) : _isLit(a, 1.0) ? b : _isLit(b, 1.0) ? a :
  (a isa Lit && b isa Lit && a.v isa Real && b.v isa Real) ? Lit(a.v * b.v) : Op(:*, IR[a, b])

"""
lhs = rhs, which reads the access `target` more than once, solved for it where it is affine in it (`_affine`): the
access and `-b / a`.
"""
function _solveLinear(lhs::IR, rhs::IR, target::Ref, text::String)
  local key::String = irKey(target)
  local l::Union{Nothing, Tuple{IR, IR}} = _affine(lhs, key)
  local r::Union{Nothing, Tuple{IR, IR}} = _affine(rhs, key)
  (l === nothing || r === nothing) && ns("cannot solve for an unknown it reads nonlinearly in: $(text)")
  local a::IR = _sub(l[1], r[1])
  _isLit(a, 0.0) && ns("an unknown whose coefficient vanishes in: $(text)")
  local b::IR = _sub(r[2], l[2])
  return (target, _isLit(a, 1.0) ? b : Op(:/, IR[b, a]))
end
