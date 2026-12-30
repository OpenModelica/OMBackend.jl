#=
This file contains slightly modified code from MTK.
This is used here according to the MIT license.
Details below.
=#

#= The ModelingToolkit.jl package is licensed under the MIT "Expat" License:
# Copyright (c) 2018-25: Christopher Rackauckas, Julia Computing.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE  SOFTWARE.
=#


#=
This file contains "hacks".
This is done in order to get the equations on a MTK compatible format before calling functions such as structurally simplify.
TODO:
!Adjust the unnecessary string conversions!
=#


# MTK-stage dump helpers (see CodeGeneration/MTKDump.jl).
import .MTKDump: dumpMTKPreSimplify, dumpMTKPostSimplify

#= Global dictionary to store dynamically generated function implementations =#
#= The key is the function name, the value is the implementation function =#
const MODELICA_FUNCTION_IMPLS = Dict{Symbol, Function}()

#= Global dictionary to store RTG wrappers for each function =#
const MODELICA_FUNCTION_WRAPPERS = Dict{Symbol, Any}()

"""
The module whose code registered each Modelica function's implementation (generateFunctions): a
model's module, or CodeGeneration for the registration a translate makes before the model's module
exists (evalGeneratedFunctions!). registerModelFunctions! reads it.
"""
const MODELICA_FUNCTION_OWNERS = Dict{Symbol, Module}()

"""
The size of an array function's output as a function of its arguments, for an output sized by its inputs
(`output Real y[n, 2]`): a call with symbolic arguments takes it where the size is known (`_outputSizeAt`).
"""
const MODELICA_OUTPUT_SIZES = Dict{Symbol, Function}()

"Register (or, `nothing`, remove) the output size function of `name`."
_setOutputSize!(name::Symbol, f::Function) = (MODELICA_OUTPUT_SIZES[name] = f; nothing)
_setOutputSize!(name::Symbol, ::Nothing) = (delete!(MODELICA_OUTPUT_SIZES, name); nothing)

"The size of the output of `funcName` called with `args`, or () where it is not known as integers."
function _outputSizeAt(funcName::Symbol, args::Vector{Any})::Tuple{Vararg{Int}}
  local f = get(MODELICA_OUTPUT_SIZES, funcName, nothing)
  f === nothing && return ()
  local d = try
    Base.invokelatest(f, Any[unwrapForSymbolic(a) for a in args]...)
  catch err
    #= a size the symbolic arguments do not give (a condition on one: a TypeError) =#
    OMBackend._fallback(err, :outputSizeAt; expect = Union{_EAGER_SYMBOLIC_FAILURE, TypeError, BoundsError, ArgumentError})
    return ()
  end
  return d isa Tuple && all(x -> x isa Integer && x > 0, d) ? Tuple(Int(x) for x in d) : ()
end

"""
A model module's Modelica functions by the module's name: the functions' names and the code that
registers them, the code its module has (ODE_MODE_MTK_PROGRAM_GENERATION). registerModelFunctions!
reads it.
"""
const MODEL_FUNCTIONS = Dict{Symbol, Tuple{Vector{Symbol}, Vector{Expr}}}()

"""
    registerModelFunctions!(mod::Module)

Registers the Modelica functions of the model module `mod` again where another module's
registration replaced one, before `mod` is used without being evaluated again (its code unchanged,
a cached build). The registries are by function name: a translate registers its functions in
CodeGeneration before the model's module exists (evalGeneratedFunctions!), and another model's
module registers its functions of the same name. A reused module then called implementations that
read the model's constants from CodeGeneration (MSL RoomCO2WithControls translated twice: an
UndefVarError of `ductOut_Medium_nXi`) or another model's.
"""
function registerModelFunctions!(mod::Module)::Nothing
  local entry = get(MODEL_FUNCTIONS, nameof(mod), nothing)
  entry === nothing && return nothing
  local (names, code) = entry
  all(n -> get(MODELICA_FUNCTION_OWNERS, n, nothing) === mod, names) && return nothing
  Core.eval(mod, Expr(:block, code...))
  return nothing
end

#= A Modelica function's wrapper (createModelicaFunctionWrapper): its body `rgf`, a function of the arguments as one
   tuple, behind a method of the function's arity. A body that binds its arguments unchecked (a
   RuntimeGeneratedFunction) read past a shorter tuple and crashed the process (MSL Water IF97, 2026-09-30); here a
   wrong argument count is a MethodError. The generated functions' bodies are ModelicaFunctionCall. =#
struct ModelicaFunctionWrapper{N, F} <: Function
  name::Symbol
  rgf::F
end
ModelicaFunctionWrapper{N}(name::Symbol, rgf::F) where {N, F} = ModelicaFunctionWrapper{N, F}(name, rgf)
(w::ModelicaFunctionWrapper{N})(args::Vararg{Any, N}) where {N} = w.rgf(args)

"""
    ModelicaFunctionCall(name, arrayFunction, outputDims)

A generated Modelica function's wrapper body (createModelicaFunctionWrapper), called with the arguments as one tuple:
with a symbolic argument a term or its eager value (`_symbolicFuncDispatch`), else the function's implementation
(`MODELICA_FUNCTION_IMPLS`). One type for all functions: as a RuntimeGeneratedFunction each, every function's wrapper
was compiled for each argument types it met (MSL BatchPlant: 349 instances, 1.6 s, and 54 of its derivative rule,
0.8 s).
"""
struct ModelicaFunctionCall <: Function
  name::Symbol
  arrayFunction::Bool
  outputDims::Tuple{Vararg{Int}}
end

function (c::ModelicaFunctionCall)(args::Tuple)
  any(isSymbolicArg, args) && return _symbolicFuncDispatch(c.name, Any[args...], c.arrayFunction, c.outputDims)
  local impl::Function = MODELICA_FUNCTION_IMPLS[c.name]
  #= a compiled one takes the tuple as it is: splatted, each argument is boxed =#
  impl isa CompiledModelicaFunction && return _callWithTuple(impl, args)
  return Base.invokelatest(impl, args...)
end
Base.nameof(w::ModelicaFunctionWrapper) = w.name
Base.show(io::IO, w::ModelicaFunctionWrapper) = print(io, w.name)

"""
How long a compiled Modelica function runs interpreted before its body is called, in nanoseconds per
node of its code and the code of the compiled functions it calls, which compile with it (CompileTier):
about what compiling costs a node (MSL R134a2's dtofphOnePhase, 27,000 nodes: 2.6 s), so a function
runs interpreted about as long as its compilation would take, at most twice the time of the better of
the two. Every body compiled at its first call with numbers: R134a2's build compiled 58 of its 130
functions (390,000 nodes) for the few calls of its initialization, its translate 26 s (interpreted
8 s); by its own code alone, its 53 nodes, dt_ph compiled after 3 ms and dtofphOnePhase with it.
"""
const COMPILE_AFTER_NS_PER_NODE = Ref{UInt64}(50_000)

"""
Each compiled Modelica function's number of nodes and the compiled functions it calls, by name
(compiledFunction): the time it runs interpreted (_compileAfter).
"""
const COMPILED_CODE_SIZES = Dict{Symbol, Tuple{Int, Tuple{Vararg{Symbol}}}}()

"""
A compiled Modelica function's body (compiledFunction), the code and callees it was compiled from and their hash: a
hash hit is confirmed on the code (`_sameCode`, literals by type: `hash(1) == hash(1.0)`). A struct with a `Function`
field, not a tuple: a `Tuple{UInt, typeof(body)}` stored in the registry compiled its `setindex!` once per function
(465 instances, 2 s at MSL BatchPlant's first translate, 2026-11-07).
"""
struct CompiledBody
  codeHash::UInt
  code::Expr
  callees::Tuple{Vararg{Symbol}}
  body::Function
end

"""
Each compiled Modelica function's body (`CompiledBody`) by name: a translate of the same code again reuses it. A
method defined again discards its compiled code (a model translated again compiled its functions again, OM.simulate
after OM.translate), and while OMBackend's image is generated it is an error ("Method overwriting is not permitted
during Module precompilation": the workload translates a model twice, as OM.simulate does).
"""
const COMPILED_BODIES = Dict{Symbol, CompiledBody}()

"""
The calls of the compiled Modelica function `name` so far (CompiledModelicaFunction): the time they
ran interpreted, the time after which its body is called (_compileAfter, at its first call: 0 before),
whether it is.
"""
mutable struct CompileTier
  const name::Symbol
  interpreted::UInt64
  after::UInt64
  compiled::Bool
end

"""
A Modelica function's compiled implementation (compiledFunction): its body, a function of one
tuple of the arguments, behind a method of the function's arity, as ModelicaFunctionWrapper; its
interpreted closure, which runs its calls until its tier's time (CompileTier) and an evaluation with
symbolic arguments calls (_symbolicImpl). One per build: the call memo (_memoizedCallBy) starts over
for a new implementation. Not parametric in the body's type: the body is called only behind a barrier
(`inferencebarrier`, `invokelatest`), and with it every function compiled its call and constructor
again (MSL BatchPlant's first translate: about 600 instances, 1 s).
"""
struct CompiledModelicaFunction{N} <: Function
  f::Function
  interp::Function
  tier::CompileTier
end
CompiledModelicaFunction{N}(name::Symbol, f::Function, interp::Function; compiled::Bool = false) where {N} =
  CompiledModelicaFunction{N}(f, interp, CompileTier(name, 0, 0, compiled))
#= the body's call opaque to inference: compiling this method inferred the body for the arguments,
   called or not (MSL R134a2: its translate 30 s, interpreted 10 s) =#
(c::CompiledModelicaFunction{N})(args::Vararg{Any, N}) where {N} =
  c.tier.compiled ? Base.inferencebarrier(c.f)(args) : _interpreted(c, args)

"""
The call `args` of `c` by its interpreted closure, its time added to the tier's (CompileTier): past the
tier's time the calls are the body's.
"""
function _interpreted(c::CompiledModelicaFunction, args::Tuple)
  local tier = c.tier
  tier.after == 0 && (tier.after = _compileAfter(tier.name))
  local t0 = time_ns()
  local r = Base.invokelatest(c.interp, args...)
  tier.interpreted += time_ns() - t0
  tier.interpreted >= tier.after && (tier.compiled = true)
  return r
end

"""
The implementation of a Modelica function that an eager evaluation with symbolic arguments calls
(_symbolicFuncDispatch, the element functions): a compiled function's interpreted closure. Its body
called with them was compiled for Symbolics' types at each translate (MSL R134a2: 130 functions of
390,000 expression nodes; the translate 41 s and 8.5 GB allocated, interpreted 8 s).
"""
_symbolicImpl(impl::CompiledModelicaFunction)::Function = impl.interp
_symbolicImpl(impl::Function)::Function = impl

"""
`(a, b, ...) -> body` as a function of one tuple of its arguments,
`ˍ₋args -> (a = ˍ₋args[1]; b = ˍ₋args[2]; ...; body)`, and its number of arguments. An RGF called
with its arguments compiles for them as `Any` past a few dozen: its call splats them into
`generated_callfunc`, whose varargs signature Julia widens, and the body ran type-unstable (MSL
Spice3's mosCalcNoBypassCode, 159 arguments: 65 KB allocated a call). One tuple keeps the types.
"""
function _tupleArgFunction(ex::Expr)::Tuple{Expr, Int}
  ex.head === :-> || throw(ArgumentError("not an anonymous function: $(ex.head)"))
  local params = ex.args[1]
  local names = params isa Symbol ? Any[params] : params.args
  local unpack = Any[:($(n) = ˍ₋args[$i]) for (i, n) in enumerate(names)]
  return (Expr(:->, :ˍ₋args, Expr(:block, unpack..., ex.args[2])), length(names))
end

#= The same hash in every process for the functions of this module's terms
   (the wrappers above and the element extractors below). By default a
   RuntimeGeneratedFunction hashes by the address of its body Expr, and so
   does a wrapper holding one: the hash of every term calling a Modelica
   function changed from one process to the next, and with it the order of
   MTK's dictionaries, its alias choices and the summation order of the
   generated code. A stiff model at a loose tolerance went from Success to
   Unstable or InitialFailure by process (MSL DifferenceAmplifier with QNDF
   at 1e-2, 4 of 52 verify runs). An RGF's type holds a hash of its body's
   content (`id`), so its argument names and `id` identify the function. Not
   the type's own hash: that includes its module's build id, random per
   precompilation of OMBackend (`_RGF_TAG` is this module's type), so every
   OMBackend build ordered the terms and rounded the right-hand side
   differently (MSL BatchPlant_StandardWater: Success, Unstable or
   InitialFailure by build, with the same model code). =#
const _RGF_TAG = getfield(@__MODULE__, Symbol("#_RGF_ModTag"))

"""
    ExternalObjectHandle

The C object behind an external object (a table, an Include code's object), owned by the
build of one model: freed with it by the class's destructor (`freeExternalObjects!`). Every
`ExternalObjectRef` of the object shares it, so a reference that outlives its build (a
solution kept across a rebuild of its model) finds the object freed instead of passing freed
memory to C. Not shared between builds or models: an MSL table keeps the state of the
simulation reading it (its search index and time events).
"""
mutable struct ExternalObjectHandle
  id::Int
  ptr::Ptr{Cvoid}
  destructor::Union{Function, Nothing}
  model::String
  alive::Bool
  #= An MSL CombiTimeTable's next time event as its C object holds it: the last nextTimeEvent call's result
     (_combiTimeTableNext), NaN before the first (_combiTimeTableGet). =#
  tableNext::Float64
end

#= The handles' serial numbers: an object's identity in printed code and equality. Its
   address is not one: a freed table's memory goes to the next table allocated. =#
const EXTERNAL_OBJECT_COUNT = Threads.Atomic{Int}(0)

#= The external objects of each model's build (canonical model name => its handles), freed
   when the build goes (forgetBuild: a new translate, a failed build, the module evaluated
   again; clearCaches!). Written at the build and when freeing, under the lock. =#
const EXTERNAL_OBJECTS = Dict{String, Vector{ExternalObjectHandle}}()
const EXTERNAL_OBJECTS_LOCK = ReentrantLock()

#= An external object as the model's data structures hold it: hashed by its name. A raw Ptr
   hashes by its address, new in every build, so the order of the terms reading it, and with
   it the rounding of the generated code, changed from build to build (Buildings' CHPs
   ElectricalFollowing: an if-condition at ~0 at the start, 1 build in 5 simulated). A C
   function gets the pointer (namespaceifyExternalFunction: _externalPtr). =#
struct ExternalObjectRef
  name::Symbol
  ptr::Ptr{Cvoid}
  handle::ExternalObjectHandle
end
Base.hash(r::ExternalObjectRef, h::UInt) = hash(r.name, hash(:ExternalObjectRef, h))
Base.:(==)(a::ExternalObjectRef, b::ExternalObjectRef) = a.name == b.name && a.handle === b.handle
"""
Printed with its serial number: a RuntimeGeneratedFunction's id is the SHA1 of its body's
printed leaves, and its cache is global, so two builds whose generated functions differ only
in the object (two models with a table `tab`, or a rebuild with other table data) got the
first build's function and read its table (OMJL buildingsReproTests: TableStartOfInitialEquation
after TableInit3 read TableInit3's). Not by its address: since objects are freed, a new table
can take a freed one's address, and the rebuild got the freed table's function. The name
comes first, so a model's terms keep their order.
"""
Base.show(io::IO, r::ExternalObjectRef) = print(io, "ExternalObjectRef(", repr(r.name), ", ", r.handle.id, ")")

"""
    _externalObjectRef(name::Symbol, value, destructor::Symbol, model::String)

A data structure's value at module level: an external object as its `ExternalObjectRef`,
registered under `model` with the implementation of its class's `destructor` (nothing when the
build has none), anything else (a record) as it is.
"""
function _externalObjectRef(name::Symbol, @nospecialize(value), destructor::Symbol, model::String)
  value isa Ptr || return value
  local handle = ExternalObjectHandle(Threads.atomic_add!(EXTERNAL_OBJECT_COUNT, 1) + 1, value,
                                      get(MODELICA_FUNCTION_IMPLS, destructor, nothing), model, true, NaN)
  lock(EXTERNAL_OBJECTS_LOCK) do
    push!(get!(Vector{ExternalObjectHandle}, EXTERNAL_OBJECTS, model), handle)
  end
  return ExternalObjectRef(name, value, handle)
end

"""
    _replacedExternalObject(old, name, value, destructor, model)

`value` as `_externalObjectRef` makes it, in place of the object `old` of `model`, which is freed (a model's object
made at each start, made again from other parameter values: `ArrayPreserveDE._startObject!`).
"""
function _replacedExternalObject(@nospecialize(old), name::Symbol, @nospecialize(value), destructor::Symbol, model::String)
  local new = _externalObjectRef(name, value, destructor, model)
  if old isa ExternalObjectRef
    lock(EXTERNAL_OBJECTS_LOCK) do
      local handles = get(EXTERNAL_OBJECTS, model, nothing)
      handles === nothing || filter!(h -> h !== old.handle, handles)
    end
    _freeExternalObject!(old.handle)
  end
  return new
end

"""
The argument of a C function: the pointer of an external object (agnostic otherwise).
"""
_externalPtr(@nospecialize(x)) = x
_externalPtr(r::ExternalObjectRef) = r.handle.alive ? r.ptr : _freedExternalObject(r)

#= MSL CombiTimeTable. Its C object holds the event interval of its last nextTimeEvent call: at an
   event the call moves it one interval on, and a call at an earlier time starts it again. Its
   value calls read that interval. A read of the solution after the run (the observed outputs at
   the result's times) found the last interval: the output of a table of constant segments was
   its last value at every time (Buildings VDI6007 TestCase1's reference.y: 323.25 K throughout).
   A value call whose next event is not the object's sets the interval again first, at its time:
   a call at -floatmax starts the search again, a call at t finds t's interval. During the run
   the two agree: one comparison. =#
const _COMBI_TIME_TABLE_VALUES = (:ModelicaStandardTables_CombiTimeTable_getValue,
                                  :ModelicaStandardTables_CombiTimeTable_getDerValue,
                                  :ModelicaStandardTables_CombiTimeTable_getDer2Value)
const _COMBI_TIME_TABLE_NEXT = :ModelicaStandardTables_CombiTimeTable_nextTimeEvent

"""
    _combiTimeTableNext(f, table, t)

The table's next time event after `t` by its C function `f`, recorded on its handle.
"""
function _combiTimeTableNext(f::F, r::ExternalObjectRef, t) where {F}
  local next = f(_externalPtr(r), t)
  r.handle.tableNext = next
  return next
end
_combiTimeTableNext(f::F, @nospecialize(x), t) where {F} = f(x, t)

"""
    _combiTimeTableGet(f, table, icol, t, next, pre, args...)

A value of the table by its C function `f` at `t`, where its next event is `next` (`pre` the one
before). When the C object's is another, its interval is set again at `t` first. At `t >= next` (a
read at an event's time: the result's grids hold its times) the value is the interval's from `t`
on, with its next event: the C code's value before the event is the end of the object's interval,
the one before `next` during the run but the one after it once set again at `t`.
"""
function _combiTimeTableGet(f::F, r::ExternalObjectRef, icol, t, next, pre, args::Vararg{Any, N}) where {F, N}
  local ptr = _externalPtr(r)
  local h = r.handle
  if next != h.tableNext
    local nte = getfield(OMRuntimeExternalC, _COMBI_TIME_TABLE_NEXT)
    nte(ptr, -floatmax(Float64))
    local now::Float64 = nte(ptr, Float64(_primalValue(t)))
    h.tableNext = now
    t < next || return f(ptr, icol, t, now, now, args...)
  end
  return f(ptr, icol, t, next, pre, args...)
end
_combiTimeTableGet(f::F, @nospecialize(x), args::Vararg{Any, N}) where {F, N} = f(x, args...)

@noinline _freedExternalObject(r::ExternalObjectRef) =
  error("the external object $(r.name) of $(r.handle.model) was freed with the build it belonged to " *
        "(the model was translated or its module evaluated again, or the caches were cleared): " *
        "simulate the model again")

"""
    freeExternalObjects!(model::String) -> Int

Frees the external objects of `model`'s build (canonical name) by their destructors and returns
how many. A reference to one of them then throws instead of reaching C.
"""
function freeExternalObjects!(model::String)::Int
  local handles = lock(EXTERNAL_OBJECTS_LOCK) do
    pop!(EXTERNAL_OBJECTS, model, ExternalObjectHandle[])
  end
  foreach(_freeExternalObject!, handles)
  return length(handles)
end

"""
    freeAllExternalObjects!() -> Int

Frees the external objects of every model's build (clearCaches!) and returns how many.
"""
function freeAllExternalObjects!()::Int
  local models = lock(() -> collect(keys(EXTERNAL_OBJECTS)), EXTERNAL_OBJECTS_LOCK)
  return sum(freeExternalObjects!, models; init = 0)
end

function _freeExternalObject!(h::ExternalObjectHandle)::Nothing
  h.alive || return nothing
  h.alive = false
  h.destructor === nothing && return nothing
  try
    Base.invokelatest(h.destructor, h.ptr)
  catch e
    OMBackend._fallback(e, :externalObjectDestructor, impact = :result)
  end
  return nothing
end
"By its argument names and its code's hash (`id`), not its type (see `_RGF_TAG`)."
Base.hash(::RuntimeGeneratedFunctions.RuntimeGeneratedFunction{A, _RGF_TAG, _RGF_TAG, ID}, h::UInt) where {A, ID} =
  hash(ID, hash(A, hash(:RuntimeGeneratedFunction, h)))
"By its name and arity, not its type (see `_RGF_TAG`)."
Base.hash(w::ModelicaFunctionWrapper{N}, h::UInt) where {N} = hash(N, hash(w.name, hash(:ModelicaFunctionWrapper, h)))

#= der() of a call of a function with a derivative annotation that stays a term (an
   if-statement on its input: Buildings' equalPercentage, DerivativeCheck): the partial
   derivative by an input is the derivative function with that input's derivative 1 and the
   others' 0 (the derivative function is linear in them); 0 by an input without one
   (zeroDerivative, noDerivative, not Real). Name => (derivative function, the inputs whose
   derivatives it takes), set by the generated functions (generateFunctions). =#
const FUNCTION_DERIVATIVE_RULES = Dict{Symbol, Tuple{Symbol, Vector{Int}}}()

#= The Real zeroDerivative inputs of a function in FUNCTION_DERIVATIVE_RULES, by position. The
   annotation holds only where they are constant (MLS 12.7.1), so the partial by one is the
   numeric one, not 0: Buildings' basicFlowFunction_m_flow(m_flow, k, m_flow_turbulent) with
   zeroDerivative = k, in a valve whose k follows its opening, a controller's output. Without
   it the Jacobian entry of FlowDistributionPumpControl's valve by its flow was 59761 for
   92396: the projection's Newton converged linearly, Rodas stopped Unstable at 207 s.
   noDerivative inputs keep 0: the derivative function covers them. =#
const FUNCTION_ZERO_DERIVATIVE_INPUTS = Dict{Symbol, Vector{Int}}()

function Symbolics.derivative_rule(w::ModelicaFunctionWrapper{N}, ::Val{N},
                                   args::SymbolicUtils.ROArgsT{Symbolics.VartypeT}, ::Val{I}) where {N, I}
  local rule = get(FUNCTION_DERIVATIVE_RULES, w.name, nothing)
  local dw = rule === nothing ? nothing : get(MODELICA_FUNCTION_WRAPPERS, rule[1], nothing)
  dw === nothing && return NUMERIC_PARTIALS[] ? _partialTerm(ModelicaFunctionPartial{N, 1}(w.name, (I,)), args) : nothing
  local withDer = rule[2]
  local k = findfirst(==(I), withDer)
  if k === nothing
    return NUMERIC_PARTIALS[] && I in get(FUNCTION_ZERO_DERIVATIVE_INPUTS, w.name, Int[]) ?
           _partialTerm(ModelicaFunctionPartial{N, 1}(w.name, (I,), I), args) : Symbolics.SConst(0)
  end
  local r = Symbolics.unwrap(dw(args..., ntuple(j -> j == k ? 1.0 : 0.0, length(withDer))...))
  return r isa SymbolicUtils.BasicSymbolic ? r : Symbolics.SConst(r)
end

#= The partials below in the index reduction only for a build that failed without them
   (iMTKGen._buildAndCache): a rule for every call let ModelingToolkit differentiate calls it
   otherwise leaves alone, central differences in the index reduction (MSL AIMC_Conveyor:
   Unstable at 10 s). The Jacobian and the time derivative always have them
   (DirectRHSGeneration). =#
const NUMERIC_PARTIALS = Ref(false)

"""
    withNumericPartials(f)

Run `f()` with the numeric partials of calls without a derivative annotation, restoring
the previous setting afterwards.
"""
function withNumericPartials(f::Function)
  local previous = NUMERIC_PARTIALS[]
  NUMERIC_PARTIALS[] = true
  try
    return f()
  finally
    NUMERIC_PARTIALS[] = previous
  end
end

#= The partial derivative of a function call that stays a term and has no derivative
   annotation (an if-statement on an input: Buildings' smoothExponential, Media property
   functions; the derivative function of an annotation, for second derivatives): the
   function's implementation by central differences at run time (external C functions too),
   by the inputs `idx` in turn. Its own partials nest. The step for input `relIn` (a zeroDerivative input) is
   relative to its value, so a small input is not stepped past 0. =#
struct ModelicaFunctionPartial{N, K} <: Function
  name::Symbol
  idx::NTuple{K, Int}
  relIn::Int
end
ModelicaFunctionPartial{N, K}(name::Symbol, idx::NTuple{K, Int}) where {N, K} = ModelicaFunctionPartial{N, K}(name, idx, 0)
Base.nameof(p::ModelicaFunctionPartial) = Symbol(p.name, "_d", Base.join(p.idx, "_"))
Base.show(io::IO, p::ModelicaFunctionPartial) = print(io, nameof(p))
Base.hash(p::ModelicaFunctionPartial, h::UInt) = hash(p.relIn, hash(p.idx, hash(p.name, hash(:ModelicaFunctionPartial, h))))

function (p::ModelicaFunctionPartial{N, K})(args::Vararg{Any, N}) where {N, K}
  any(a -> a isa Symbolics.Num || a isa SymbolicUtils.BasicSymbolic, args) &&
    return _partialTerm(p, Any[Symbolics.unwrap(a) for a in args])
  return _centralPartial(MODELICA_FUNCTION_IMPLS[p.name], args, p.idx, eps(Float64)^(1 / (K + 2)), p.relIn)
end

function _centralPartial(impl, args::Tuple, idx::Tuple, rel::Float64, relIn::Int = 0)::Float64
  if isempty(idx)
    local r = _callWithTuple(impl, args)
    return Float64(r isa Tuple ? first(r) : r)
  end
  local i = last(idx)
  local x = Float64(args[i])
  #= relative to the input, with a floor near 0 =#
  local h = i == relIn && x != 0.0 ? rel * max(abs(x), 1.0e-12) : rel * max(1.0, abs(x))
  local up = _sidePartial(impl, Base.setindex(args, x + h, i), Base.front(idx), rel, relIn)
  local dn = _sidePartial(impl, Base.setindex(args, x - h, i), Base.front(idx), rel, relIn)
  (up isa Float64 && dn isa Float64) && return (up - dn) / (2h)
  #= One side outside the function's domain (its assert or error at x - h: a region check at
     a boundary the state is at, the MSL StepRejection pattern of IF97's): one-sided from x. =#
  local mid = _centralPartial(impl, args, Base.front(idx), rel, relIn)
  up isa Float64 && return (up - mid) / h
  dn isa Float64 && return (mid - dn) / h
  throw(up)
end

"""
A partial at one side, or the error of a function evaluation there (_RHS_STEP_ERRORS).
"""
function _sidePartial(impl, args::Tuple, idx::Tuple, rel::Float64, relIn::Int = 0)::Union{Float64, Exception}
  try
    return _centralPartial(impl, args, idx, rel, relIn)
  catch err
    err isa _RHS_STEP_ERRORS || rethrow()
    return err
  end
end

_partialTerm(p::ModelicaFunctionPartial, args::AbstractVector) = SymbolicUtils.Term{SymbolicUtils.SymReal}(p, collect(Any, args); type = Real)

function Symbolics.derivative_rule(p::ModelicaFunctionPartial{N, K}, ::Val{N},
                                   args::SymbolicUtils.ROArgsT{Symbolics.VartypeT}, ::Val{I}) where {N, K, I}
  return _partialTerm(ModelicaFunctionPartial{N, K + 1}(p.name, (p.idx..., I), p.relIn), args)
end

"""
The RuntimeGeneratedFunctions that are calls of a Modelica function in terms: an element extractor of its
outputs (getOrCreateElemFunc and the three others), a flat call (_getOrCreateFlatScalarFunc). A term of one
has partials (CallPartial) where NUMERIC_PARTIALS has them.
"""
const CALL_RGFS = Base.IdSet{Any}()

"""
The partial derivative of a term of a call function (CALL_RGFS) by its arguments `idx` in turn: central
differences of the function at run time (_centralPartial), as ModelicaFunctionPartial for a wrapper's
term. Its own partials nest. Without it such a term had no rule, and the whole Jacobian was finite
differences of the right-hand side (OMBACKEND_CALL_PARTIALS; MSL RoomCO2WithControls: the step of a
pressure of 1e5 crossed its ducts' zero-flow regularization, and the solve took 3000 steps to 0.0037 s).
"""
struct CallPartial{N, K} <: Function
  f::RuntimeGeneratedFunctions.RuntimeGeneratedFunction
  idx::NTuple{K, Int}
end
Base.nameof(p::CallPartial) = Symbol("call_d", Base.join(p.idx, "_"))
Base.show(io::IO, p::CallPartial) = print(io, nameof(p))
Base.hash(p::CallPartial, h::UInt) = hash(p.idx, hash(p.f, hash(:CallPartial, h)))

function (p::CallPartial{N, K})(args::Vararg{Any, N}) where {N, K}
  any(a -> a isa Symbolics.Num || a isa SymbolicUtils.BasicSymbolic, args) &&
    return _partialTerm(p, Any[Symbolics.unwrap(a) for a in args])
  return _centralPartial(p.f, args, p.idx, eps(Float64)^(1 / (K + 2)))
end

_partialTerm(p::CallPartial, args::AbstractVector) = SymbolicUtils.Term{SymbolicUtils.SymReal}(p, collect(Any, args); type = Real)

function Symbolics.derivative_rule(f::RuntimeGeneratedFunctions.RuntimeGeneratedFunction{<:Any, _RGF_TAG, _RGF_TAG}, ::Val{N},
                                   args::SymbolicUtils.ROArgsT{Symbolics.VartypeT}, ::Val{I}) where {N, I}
  (NUMERIC_PARTIALS[] && f in CALL_RGFS && OMBackend.envSwitch("OMBACKEND_CALL_PARTIALS")) || return nothing
  return _partialTerm(CallPartial{N, 1}(f, (I,)), args)
end

function Symbolics.derivative_rule(p::CallPartial{N, K}, ::Val{N},
                                   args::SymbolicUtils.ROArgsT{Symbolics.VartypeT}, ::Val{I}) where {N, K, I}
  return _partialTerm(CallPartial{N, K + 1}(p.f, (p.idx..., I)), args)
end

#= Cache for per-element extractor functions.
   Key: (funcName::Symbol, indices::Tuple{Vararg{Int}}, nArgs::Int)
   Value: the created function object
   nArgs is part of the key because the extractor RGF is built with
   fixed arity — calling an extractor with the wrong number of args
   triggers @inbounds __args[i] out-of-bounds → LLVM unreachable → SIGILL. =#
const ELEM_FUNC_CACHE = Dict{Tuple{Symbol, Tuple, Int}, Any}()
const TUPLE_ELEM_FUNC_CACHE = Dict{Tuple, Any}()

function _isKnownBooleanAnyTrueFunction(normalizedFuncName::String)::Bool
  return normalizedFuncName == "Modelica_StateGraph_Temporary_anyTrue" ||
         normalizedFuncName == "Modelica_Math_BooleanVectors_anyTrue"
end

function _isKnownBooleanAllTrueFunction(normalizedFuncName::String)::Bool
  return normalizedFuncName == "Modelica_StateGraph_Temporary_allTrue" ||
         normalizedFuncName == "Modelica_Math_BooleanVectors_allTrue"
end

"""
The lowered elements of the one argument of a Boolean reduction, an array literal; nothing
for another argument.
"""
function _booleanVectorTerms(args::Vector{SC.Exp}, simCode::SC.SIM_CODE)::Union{Nothing, Vector{Expr}}
  (length(args) == 1 && only(args) isa SC.ARRAY_EXP) || return nothing
  return Expr[expToJuliaExpMTK(e, simCode) for e in only(args).elements]
end

"""
`anyTrue(b)`: `1 - (1 - b1) * (1 - b2) ...`.
"""
function _booleanAnyTrueCallExpr(args::Vector{SC.Exp}, simCode::SC.SIM_CODE)
  local terms = _booleanVectorTerms(args, simCode)
  terms === nothing && return nothing
  isempty(terms) && return :(0)
  local result = :(1 - $(terms[1]))
  for term in terms[2:end]
    result = :($result * (1 - $term))
  end
  return :(1 - $result)
end

"""
`allTrue(b)`: `b1 * b2 ...`.
"""
function _booleanAllTrueCallExpr(args::Vector{SC.Exp}, simCode::SC.SIM_CODE)
  local terms = _booleanVectorTerms(args, simCode)
  terms === nothing && return nothing
  isempty(terms) && return :(1)
  local result = terms[1]
  for term in terms[2:end]
    result = :($result * $term)
  end
  return result
end

"""
    lowerKnownSymbolicFunctionCall(normalizedFuncName, args, simCode)

A call of a function with a stable symbolic equivalent (the Boolean reductions anyTrue and
allTrue), lowered as it; `nothing` for another. It keeps them out of the opaque
RuntimeGeneratedFunction path: MTK can rebuild opaque terms with `symtype=Any` during alias
elimination, which later trips SymbolicUtils arithmetic in linear-coefficient extraction.
"""
function lowerKnownSymbolicFunctionCall(normalizedFuncName::String, args::Vector{SC.Exp}, simCode::SC.SIM_CODE)
  _isKnownBooleanAnyTrueFunction(normalizedFuncName) && return _booleanAnyTrueCallExpr(args, simCode)
  _isKnownBooleanAllTrueFunction(normalizedFuncName) && return _booleanAllTrueCallExpr(args, simCode)
  return nothing
end

#= Stores the count of array-shaped subtrees found in the last structural_simplify call.
   Used by tests to assert the shape invariant (0 = clean for Pantelides).
   Contract: only updated when ENABLE_BACKEND_LOGGING is true at module load.
   When logging is off, this Ref stays at its sentinel -1 because the
   diagnostic walk that writes it is gated behind @BACKEND_LOGGING. Tests
   that read this value must guard with `!OMBackend.ENABLE_BACKEND_LOGGING`
   to skip the assertion in production runs. =#
const _LAST_ARRAY_SHAPE_COUNT = Ref{Int}(-1)

"""
Unwrap a value for use in symbolic Terms.
For arrays, unwraps each element. For scalars, unwraps directly.
Non-symbolic values (plain Float64, Int, etc.) pass through unchanged.
"""
function unwrapForSymbolic(x)
  if x isa AbstractArray
    return map(Symbolics.unwrap, x)
  else
    return Symbolics.unwrap(x)
  end
end

"""
The results a task's extractors keep of one Modelica function (`_memoizedCall`): its
implementation, then argument tuples and results in pairs, the oldest replaced first.
"""
mutable struct CallMemo
  impl::Any
  args::Vector{Any}
  results::Vector{Any}
  next::Int
end

"The results `_memoizedCall` keeps per function and task."
const CALL_MEMO_SLOTS = 16

"""
    _memoizedCall(name, impl, args...)

`impl(args...)` for the element extractors of a function's outputs (`getOrCreateElemFunc`,
`getOrCreateTupleElemFunc`; the flat ones by their scalar arguments, `_memoizedCallBy`): a
record- or tuple-valued call is one term per field, each
calling the function, so the function ran once per field (MSL Spice3 Nor: each MOSFET's
`mosCalcNoBypassCode` 5 times a right-hand side, 20 calls of 7 ms). Its last results with
equal arguments (`===`, plain values only: no array whose contents could change) are taken
again: a function an equation calls is pure (MLS 12.3; an impure one only in when-clauses,
initial sections or `pure()`). A finite-difference Jacobian's column changes some calls'
arguments only, so the others repeat. Kept per task (no locks between threads), for the
implementation they were computed with (a new build replaces it).
"""
_memoizedCall(name::Symbol, impl, args::Vararg{Any, N}) where {N} = _memoizedCallBy(name, impl, args, args...)

"""
    _memoizedCallBy(name, impl, key, args...)

`_memoizedCall` with the results kept by `key`: a flat extractor's scalar arguments, of which it
builds the array arguments (`_getOrCreateFlatElemFunc`: Spice3's MOSFET model takes an array).
"""
_memoizedCallBy(name::Symbol, impl, key::Tuple, args::Vararg{Any, N}) where {N} = _memoizedTupleCall(name, impl, key, args)

"""
`_memoizedCallBy` with the arguments as one tuple (an extractor's whole result, ExtractorWhole).
"""
function _memoizedTupleCall(name::Symbol, impl, key::Tuple, args::Tuple)
  isbitstype(typeof(key)) || return _callWithTuple(impl, args)
  local memos = get!(() -> Dict{Symbol, CallMemo}(), task_local_storage(), :ombackendCallMemo)::Dict{Symbol, CallMemo}
  local memo = get!(() -> CallMemo(impl, Any[], Any[], 0), memos, name)
  if memo.impl !== impl
    (memo.impl, memo.next) = (impl, 0)
    empty!(memo.args)
    empty!(memo.results)
  end
  for k in eachindex(memo.args)
    memo.args[k] === key && return memo.results[k]
  end
  local result = _callWithTuple(impl, args)
  if length(memo.args) < CALL_MEMO_SLOTS
    push!(memo.args, key)
    push!(memo.results, result)
  else
    memo.next = memo.next % CALL_MEMO_SLOTS + 1
    memo.args[memo.next] = key
    memo.results[memo.next] = result
  end
  return result
end

"""
`impl(args...)` from the tuple of its arguments, in the latest world: a compiled implementation
(CompiledModelicaFunction) takes the tuple as it is, so its arguments are not splatted.
"""
_callWithTuple(impl::CompiledModelicaFunction, args::Tuple) = impl.tier.compiled ? Base.invokelatest(impl.f, args) : _interpreted(impl, args)
_callWithTuple(impl, args::Tuple) = Base.invokelatest(impl, args...)

"""
The whole result of the Modelica function `name` whose outputs the element extractors read
(getOrCreateElemFunc and the three others), from one tuple of an extractor's arguments, through
the call memo as the extractors: the generated right-hand side calls it once per function and
arguments and reads the fields of its result (_hoistExtractorCalls!). `S`: the flat extractors'
shapes of the function's arguments (_getOrCreateFlatElemFunc), `nothing` for the arguments as they are.
"""
struct ExtractorWhole{S}
  name::Symbol
end
(w::ExtractorWhole{nothing})(args::Tuple) = _memoizedTupleCall(w.name, MODELICA_FUNCTION_IMPLS[w.name], args, args)
(w::ExtractorWhole{S})(args::Tuple) where {S} =
  _memoizedTupleCall(w.name, MODELICA_FUNCTION_IMPLS[w.name], args, _reassembleArgs(args, Val(S)))

"""
A flat extractor's arguments as the function takes them: its scalars, and the arrays of `shapes`
built from them as the extractor builds them (a vector literal, a matrix reshaped from one).
"""
@generated function _reassembleArgs(flat::Tuple, ::Val{shapes}) where {shapes}
  local exprs = Any[]
  local offset = 1
  for shape in shapes
    local n = prod(shape; init = 1)
    local elements = Expr(:vect, Any[:(flat[$k]) for k in offset:offset + n - 1]...)
    push!(exprs, shape == () ? :(flat[$offset]) : length(shape) == 1 ? elements : :(reshape($elements, $(shape...))))
    offset += n
  end
  return Expr(:tuple, exprs...)
end

"""
An element of a function's whole result, as getOrCreateElemFunc's extractor reads it; `i` a linear index (column-major,
also for a result of nested vectors).
"""
_pickElement(result, i::Int) = _linearNested(result, i)

"The element at the column-major linear index `i` of nested vectors (the first index the fastest), or of an array."
function _linearNested(r::AbstractVector, i::Int)
  (isempty(r) || !(first(r) isa AbstractVector)) && return r[i]
  local n::Int = length(r)
  return _linearNested(r[(i - 1) % n + 1], (i - 1) ÷ n + 1)
end
_linearNested(r, i::Int) = r[i]
function _pickElement(result, i::Int, j::Int)
  local row = result[i]
  return row isa AbstractVector ? row[j] : result[i, j]
end

"An array element of an output of a function's whole result, as getOrCreateTupleElemFunc's extractor reads it."
_pickTupleElement(result, t::Int, i::Int) = result[t][i]
function _pickTupleElement(result, t::Int, i::Int, j::Int)
  local element = result[t]
  local row = element[i]
  return row isa AbstractVector ? row[j] : element[i, j]
end

"""
What each element extractor reads (_hoistExtractorCalls!): its function's whole result
(ExtractorWhole), the pick (_pickElement, _pickTupleElement) and the pick's indices.
"""
const EXTRACTOR_INFO = IdDict{Any, Tuple{ExtractorWhole, Symbol, Tuple{Vararg{Int}}}}()

"""
The generated code's calls of element extractors (EXTRACTOR_INFO) with equal arguments as one call
of their function's whole result (ExtractorWhole) before the first, each field read from it: an
extractor is one call per field read, each through the call memo with all the function's arguments
(MSL Spice3 Nor: 20 calls of 162 arguments for its 4 MOSFETs; the right-hand side took 21 µs with
every call a memo hit, the MOSFET evaluations about 1.3 µs of it). In place, in each block of `ex`,
for an extractor call that is an assignment's right-hand side (`_statements`).
"""
function _hoistExtractorCalls!(ex::Expr)::Expr
  isempty(EXTRACTOR_INFO) && return ex
  local worklist = Any[ex]
  while !isempty(worklist)
    local e = pop!(worklist)
    e isa Expr || continue
    e.head === :block && _hoistExtractorCallsInBlock!(e)
    append!(worklist, e.args)
  end
  return ex
end

"Whether the statement `st` assigns a call of an element extractor (EXTRACTOR_INFO)."
function _isExtractorCall(@nospecialize(st))::Bool
  (st isa Expr && st.head === :(=) && length(st.args) == 2) || return false
  local call::Any = st.args[2]
  return call isa Expr && call.head === :call && !isempty(call.args) && haskey(EXTRACTOR_INFO, call.args[1])
end

"""
`_hoistExtractorCalls!` in the statements of one block.
"""
function _hoistExtractorCallsInBlock!(block::Expr)::Expr
  any(_isExtractorCall, block.args) || return block
  local wholes::Dict{Tuple{ExtractorWhole, Vector{Any}}, Symbol} = Dict{Tuple{ExtractorWhole, Vector{Any}}, Symbol}()
  local statements::Vector{Any} = sizehint!(Any[], length(block.args) + 1)
  for st::Any in block.args
    if _isExtractorCall(st)
      local call::Expr = st.args[2]
      local (whole::ExtractorWhole, pick::Symbol, indices::Tuple{Vararg{Int}}) = EXTRACTOR_INFO[call.args[1]]
      local key::Tuple{ExtractorWhole, Vector{Any}} = (whole, call.args[2:end])
      local v::Union{Nothing, Symbol} = get(wholes, key, nothing)
      if v === nothing
        v = gensym(:whole)
        wholes[key] = v
        push!(statements, :($v = $whole($(Expr(:tuple, key[2]...)))))
      end
      st = Expr(:(=), st.args[1], Expr(:call, GlobalRef(@__MODULE__, pick), v, indices...))
    end
    push!(statements, st)
  end
  block.args = statements
  return block
end

"""
The central differences of the whole result of a Modelica function (`whole`) by its arguments `idx` in turn: for
each, the results at x + h and x - h (the error of an evaluation there as its value) and h, with _centralPartial's
step for a first partial. Every element extractor of one call reads its partials from them (_hoistCallPartials!).
"""
struct WholePartials{K, W <: ExtractorWhole} <: Function
  whole::W
  idx::NTuple{K, Int}
end

function (w::WholePartials{K})(args::Tuple)::Vector{Tuple{Any, Any, Float64}} where {K}
  local rel::Float64 = eps(Float64)^(1 / 3)
  local out::Vector{Tuple{Any, Any, Float64}} = Vector{Tuple{Any, Any, Float64}}(undef, K)
  for k::Int in 1:K
    local i::Int = w.idx[k]
    local x::Float64 = Float64(args[i])
    local h::Float64 = rel * max(1.0, abs(x))
    out[k] = (_wholeAt(w.whole, Base.setindex(args, x + h, i)), _wholeAt(w.whole, Base.setindex(args, x - h, i)), h)
  end
  return out
end

"The whole result of `whole` at `args`, or the error of the evaluation there (_RHS_STEP_ERRORS)."
function _wholeAt(whole::ExtractorWhole, args::Tuple)::Any
  try
    return whole(args)
  catch err
    err isa _RHS_STEP_ERRORS || rethrow()
    return err
  end
end

"""
The partial of the element extractor `pick(result, indices...)` from an entry `g` of WholePartials: central, or
one-sided from the result at `args` where the evaluation at one side failed, as _centralPartial.
"""
function _pickPartial(g::Tuple{Any, Any, Float64}, whole::ExtractorWhole, args::Tuple, pick::Function, indices::Int...)::Float64
  local h::Float64 = g[3]
  local up::Union{Float64, Exception} = g[1] isa Exception ? g[1] : Float64(pick(g[1], indices...))
  local dn::Union{Float64, Exception} = g[2] isa Exception ? g[2] : Float64(pick(g[2], indices...))
  (up isa Float64 && dn isa Float64) && return (up - dn) / (2h)
  local mid::Float64 = Float64(pick(whole(args), indices...))
  up isa Float64 && return (up - mid) / h
  dn isa Float64 && return (mid - dn) / h
  throw(up)
end

"""
The generated code's first partials of element extractors (a CallPartial{N, 1} of an EXTRACTOR_INFO function) with
equal arguments as one WholePartials call before the first, by the arguments they differentiate, each partial read
from it (_pickPartial). A partial per extractor and argument was two calls of the function with all its arguments:
MSL Spice3BenchmarkFourBitBinaryAdder's Jacobian had 5146 for 270 calls of the transistor functions (105 and 35
arguments), 782k Expr nodes; of its nonzeros 1001:2000, 186k nodes compiled in 15.5 s and ran in 7.6 ms, 63k and
0.73 ms with the partials grouped. In place, in each block of `ex` (`_statements`), as
_hoistExtractorCalls!.
"""
function _hoistCallPartials!(ex::Expr)::Expr
  isempty(EXTRACTOR_INFO) && return ex
  local worklist::Vector{Any} = Any[ex]
  while !isempty(worklist)
    local e::Any = pop!(worklist)
    e isa Expr || continue
    e.head === :block && _hoistCallPartialsInBlock!(e)
    append!(worklist, e.args)
  end
  return ex
end

"Whether the statement `st` assigns a first partial of an element extractor (a CallPartial{N, 1} of an EXTRACTOR_INFO function)."
function _isExtractorPartial(@nospecialize(st))::Bool
  (st isa Expr && st.head === :(=) && length(st.args) == 2) || return false
  local call::Any = st.args[2]
  (call isa Expr && call.head === :call && !isempty(call.args)) || return false
  local p::Any = call.args[1]
  return p isa CallPartial && length(p.idx) == 1 && haskey(EXTRACTOR_INFO, p.f)
end

"`_hoistCallPartials!` in the statements of one block."
function _hoistCallPartialsInBlock!(block::Expr)::Expr
  local needed::Dict{Tuple{ExtractorWhole, Vector{Any}}, Vector{Int}} = Dict{Tuple{ExtractorWhole, Vector{Any}}, Vector{Int}}()
  for st::Any in block.args
    _isExtractorPartial(st) || continue
    local call::Expr = st.args[2]
    local p::CallPartial = call.args[1]
    local is::Vector{Int} = get!(needed, (EXTRACTOR_INFO[p.f][1], call.args[2:end]), Int[])
    p.idx[1] in is || push!(is, p.idx[1])
  end
  isempty(needed) && return block
  local groups::Dict{Tuple{ExtractorWhole, Vector{Any}}, Tuple{Symbol, Symbol}} = Dict{Tuple{ExtractorWhole, Vector{Any}}, Tuple{Symbol, Symbol}}()
  local statements::Vector{Any} = Any[]
  for st::Any in block.args
    if _isExtractorPartial(st)
      local call::Expr = st.args[2]
      local p::CallPartial = call.args[1]
      local (whole::ExtractorWhole, pick::Symbol, indices::Tuple{Vararg{Int}}) = EXTRACTOR_INFO[p.f]
      local key::Tuple{ExtractorWhole, Vector{Any}} = (whole, call.args[2:end])
      local is::Vector{Int} = needed[key]
      local group::Union{Nothing, Tuple{Symbol, Symbol}} = get(groups, key, nothing)
      if group === nothing
        group = (gensym(:args), gensym(:partials))
        groups[key] = group
        push!(statements, :($(group[1]) = $(Expr(:tuple, key[2]...))))
        push!(statements, :($(group[2]) = $(WholePartials{length(is), typeof(whole)}(whole, Tuple(is)))($(group[1]))))
      end
      local (argsVar::Symbol, partialsVar::Symbol) = group
      st = Expr(:(=), st.args[1], Expr(:call, GlobalRef(@__MODULE__, :_pickPartial), :($partialsVar[$(findfirst(==(p.idx[1]), is))]),
                                       whole, argsVar, GlobalRef(@__MODULE__, pick), indices...))
    end
    push!(statements, st)
  end
  block.args = statements
  return block
end

"""
Get or create a per-element extractor function for an array-returning Modelica function.
The extractor calls the implementation directly via MODELICA_FUNCTION_IMPLS and extracts
a single element by index. This avoids creating getindex(Term{Real}(...), i) symbolic
terms which crash Symbolics._linear_expansion (OffsetArrays.Origin error). `indices`: one index (a vector
result, or a linear index) or two (a matrix).
"""
function getOrCreateElemFunc(funcName::Symbol, indices::Union{Tuple{Int}, Tuple{Int, Int}}, nArgs::Int)
  local key = (funcName, indices, nArgs)
  local known::Any = get(ELEM_FUNC_CACHE, key, nothing)
  known === nothing || return known
  local fnQuote = QuoteNode(funcName)
  local argNames = [Symbol("a", k) for k in 1:nArgs]
  local implCall = Expr(:call, :_memoizedCall, fnQuote, :impl, argNames...)
  local body::Expr
  #= Results pass through exactly. Converting to Float64 corrupts Integer
     results (RNG state words exceed 2^53) and float-ifies integer exponents,
     so non-float Reals must keep their type. =#
  if length(indices) == 1
    local idx = indices[1]
    body = Expr(:->, Expr(:tuple, argNames...), Expr(:block,
      :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]),
      :(result = $implCall),
      :(return _pickElement(result, $idx))
    ))
  else
    local i = indices[1]
    local j = indices[2]
    body = Expr(:->, Expr(:tuple, argNames...), Expr(:block,
      :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]),
      :(result = $implCall),
      :(row = result[$i]),
      Expr(:if, :(row isa AbstractVector),
        :(return row[$j]),
        :(return result[$i, $j])
      )
    ))
  end
  local f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body)
  ELEM_FUNC_CACHE[key] = f
  EXTRACTOR_INFO[f] = (ExtractorWhole{nothing}(funcName), :_pickElement, indices)
  push!(CALL_RGFS, f)
  return f
end

"The lengths of nested vectors' levels, the first element's at each level."
function _nestedDims(a::AbstractVector)::Tuple
  local dims = Int[]
  local x = a
  while x isa AbstractVector && !isempty(x)
    push!(dims, length(x))
    x = first(x)
  end
  return Tuple(dims)
end

"""
Flatten array arguments into individual scalar elements.
Returns (flatArgs, shapes) where shapes is a tuple of () for scalars,
(n,) for vectors, or the size of an array of two or more dimensions (its
elements in column-major order). The flat element extractors use shapes to
reassemble arrays before calling the real implementation.
"""
function _flattenSymArgs(uwArgs::Vector{Any})
  local flatArgs::Vector{Any} = sizehint!(Any[], length(uwArgs))
  local shapes::Vector{Tuple} = Vector{Tuple}(undef, length(uwArgs))
  for (k, a) in enumerate(uwArgs)
    if a isa AbstractArray && ndims(a) >= 2
      shapes[k] = size(a)
      append!(flatArgs, vec(a))
    elseif a isa AbstractVector && !isempty(a) && first(a) isa AbstractVector
      #= Nested vectors: a Modelica array stored as Vector{Vector{...}}. Its elements in column-major order, as the
         extractors reshape them (a row-major order transposed a matrix that is not square). =#
      local dims = _nestedDims(a)
      shapes[k] = dims
      for I in CartesianIndices(dims)
        push!(flatArgs, foldl((x, i) -> x[i], Tuple(I); init = a))
      end
    elseif a isa AbstractVector
      shapes[k] = (length(a),)
      append!(flatArgs, a)
    else
      #= Scalar: pass through as-is. =#
      shapes[k] = ()
      push!(flatArgs, a)
    end
  end
  return flatArgs, Tuple(shapes)
end

"""
Get or create a flat element extractor that accepts individual scalar arguments,
reassembles them into the original array shapes, calls the implementation, and
extracts a single element. This avoids array_literal in Term arguments, which
Pantelides index reduction cannot differentiate. `indices` as `getOrCreateElemFunc`'s.
"""
function _getOrCreateFlatElemFunc(funcName::Symbol, indices::Union{Tuple{Int}, Tuple{Int, Int}}, nFlat::Int,
                                  shapes::Tuple)
  local key = (funcName, :flat, indices, nFlat, shapes)
  local known::Any = get(TUPLE_ELEM_FUNC_CACHE, key, nothing)
  known === nothing || return known
  local fnQuote = QuoteNode(funcName)
  local flatArgNames = [Symbol("f", k) for k in 1:nFlat]

  #= Build reassembly statements: reconstruct each original arg from flat scalars =#
  local stmts = Expr[]
  local origArgNames = Symbol[]
  local offset = 1
  for (k, shape) in enumerate(shapes)
    local orig = Symbol("a", k)
    push!(origArgNames, orig)
    if shape == ()
      push!(stmts, :($orig = $(flatArgNames[offset])))
      offset += 1
    elseif length(shape) == 1
      local n = shape[1]
      push!(stmts, :($orig = [$(flatArgNames[offset:offset+n-1]...)]))
      offset += n
    else
      local total = prod(shape)
      push!(stmts, :($orig = reshape([$(flatArgNames[offset:offset+total-1]...)], $(shape...))))
      offset += total
    end
  end

  local implCall = Expr(:call, :_memoizedCallBy, fnQuote, :impl, Expr(:tuple, flatArgNames...), origArgNames...)
  push!(stmts, :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]))
  push!(stmts, :(result = $implCall))

  #= Results pass through exactly. Converting to Float64 corrupts Integer
     results (RNG state words exceed 2^53) and float-ifies integer exponents,
     so non-float Reals must keep their type. =#
  if length(indices) == 1
    push!(stmts, :(return _pickElement(result, $(indices[1]))))
  else
    local i = indices[1]
    local j = indices[2]
    push!(stmts, :(row = result[$i]))
    push!(stmts, Expr(:if, :(row isa AbstractVector),
      :(return row[$j]),
      :(return result[$i, $j])
    ))
  end

  local body = Expr(:->, Expr(:tuple, flatArgNames...), Expr(:block, stmts...))
  local f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body)
  TUPLE_ELEM_FUNC_CACHE[key] = f
  EXTRACTOR_INFO[f] = (ExtractorWhole{shapes}(funcName), :_pickElement, indices)
  push!(CALL_RGFS, f)
  return f
end

# OMBackend always wraps Modelica-function impls in RTG callables (a function's
# own behind a ModelicaFunctionWrapper) that return Real (or tuples of Real, but
# extractor RGFs project a single Real). Pin the
# symtype here so any SymbolicUtils path that hits _promote_symtype on an RTG
# (e.g. hashcons-cached Terms, internal rewrites, default safe_ctors.jl Term
# construction) yields Real instead of Any. Without this, an Any-typed Term
# can be cached and later returned even when makeSymbolicTerm passes
# `type = Real` explicitly, poisoning subsequent sums and breaking
# `-(::SymReal, ::SymReal)` in MTK alias_elimination.
SymbolicUtils._promote_symtype(::Union{RuntimeGeneratedFunctions.RuntimeGeneratedFunction, ModelicaFunctionWrapper, ModelicaFunctionPartial, CallPartial}, _) = Real
SymbolicUtils._promote_symtype(::typeof(floor), _) = Real

# Same reason for shape. Scalar-returning extractor RGFs must be reported as
# scalar (`ShapeVecT()`) rather than the default `Unknown(-1)` so they can be
# summed against other scalar terms without triggering `_added_shape`'s rank
# mismatch in MTK's substitution rebuild path (terminterface.jl `maketerm` for
# `+`/`-`). Without this, a wrapper whose body returns a Modelica vector can
# poison a sum with shape `Unknown(2)`.
SymbolicUtils.promote_shape(::Union{RuntimeGeneratedFunctions.RuntimeGeneratedFunction, ModelicaFunctionWrapper, ModelicaFunctionPartial, CallPartial}, ::SymbolicUtils.ShapeT...) = SymbolicUtils.ShapeVecT()
SymbolicUtils.promote_shape(::typeof(floor), ::SymbolicUtils.ShapeT...) = SymbolicUtils.ShapeVecT()
SymbolicUtils.promote_shape(::typeof(floor), ::SymbolicUtils.Unknown) = SymbolicUtils.ShapeVecT()

"""
    makeSymbolicTerm(f, args)

Create a `Symbolics.Num`-wrapped `SymbolicUtils.Term` for a Modelica function call.
Centralizes the SymbolicUtils type parameter so there is a single point of change
when the SymbolicUtils API evolves.

Variant type: `SymReal` (the default variant in SymbolicUtils, and the variant
that `Symbolics.Num` wraps via `infer_vartype(::Type{Num}) = SymReal`).
MTK unknowns are `BasicSymbolic{SymReal}`, so terms wrapping them must also
be `SymReal` to avoid cross-variant errors.

symtype: `Real` (passed as `type = Real` keyword). This is required because the
`Num` constructor asserts `symtype(ex) <: Number`. Without it, the safe_ctors.jl
default `_promote_symtype(f, args)` cannot infer the return type of our RTG
element extractor functions.
"""
function makeSymbolicTerm(f, args::Vector{Any})
  #= Guard: reject ALL array arguments. SymbolicUtils wraps Term arguments into
     BasicSymbolic nodes. Arrays (whether symbolic or numeric) get array shape
     metadata that triggers "Differentiation with array expressions is not yet
     supported" during Pantelides index reduction.
     Callers must flatten array args via _flattenSymArgs before reaching here. =#
  for (i, a) in enumerate(args)
    if a isa AbstractArray
      error("makeSymbolicTerm: argument $i is an AbstractArray ($(typeof(a)), length=$(length(a))). " *
            "All array arguments must be flattened to scalars before creating Terms. " *
            "Use _flattenSymArgs to decompose arrays into individual scalar elements.")
    end
  end
  return Symbolics.Num(SymbolicUtils.Term{SymbolicUtils.SymReal}(f, args; type = Real))
end

#= Closed-form symbolic expansions for library functions whose general
   implementation branches on symbolic values (so eager evaluation fails).
   An expander receives the original call arguments and returns the full
   result (tuple for tuple-returning functions), or nothing when the call
   shape is outside its closed form. Expanded calls stay differentiable and
   never reach the opaque invokelatest extractors. =#
const EAGER_SYMBOLIC_EXPANSIONS = Dict{Symbol, Function}()

#= A 2-point abscissa has a single interval: linear inter-/extrapolation,
   loop-free. The second tuple element is the returned interval index. =#
EAGER_SYMBOLIC_EXPANSIONS[:Modelica_Math_Vectors_interpolate] = function (args...)
  length(args) < 3 && return nothing
  local x, y, xi = args[1], args[2], args[3]
  (x isa AbstractVector && y isa AbstractVector) || return nothing
  (length(x) == 2 && length(y) == 2) || return nothing
  local yi = y[1] + (xi - x[1]) * ((y[2] - y[1]) / (x[2] - x[1]))
  return (yi, 1)
end

#= What an eager evaluation of a Modelica function throws for symbolic
   arguments: a MethodError of the implementation (an operation without a
   symbolic method), a FieldError (a record field read from a symbolic
   value, as in the MSL records' functions), an UndefVarError (the MSL
   QuasiStatic machines' Complex functions: `v` undefined in the model
   module, open); a TypeError (a condition on a symbolic value) is not a
   programming error anyway. The opaque extractors then take over. =#
const _EAGER_SYMBOLIC_FAILURE = Union{MethodError, FieldError, UndefVarError}

"""
Call a tuple-returning Modelica function and extract a specific element.
Used by the TSUB handler in equation code generation to avoid the problem
where Num(scalar_term)[ix] is a no-op in the Symbolics framework.

When called with symbolic arguments, creates a Term{Real} wrapping an
element-specific RTG function that extracts element `ix` at numeric evaluation time.
When called with numeric arguments, calls the function impl directly and extracts element `ix`.

All symbolic terms are created via `makeSymbolicTerm`. `ix`: an index, or a matrix
output's two (`tupleArrayElementOf`).
"""
function tupleElementCall(funcName::Symbol, ix::Union{Int, Tuple{Int, Int}}, args...)
  local indices::Union{Tuple{Int}, Tuple{Int, Int}} = ix isa Int ? (ix,) : ix
  if hasSymbolicArgs(args...)
    local expander = get(EAGER_SYMBOLIC_EXPANSIONS, funcName, nothing)
    if expander !== nothing
      local expanded = expander(args...)
      expanded === nothing || return tupleArrayElementOf(expanded, indices)
    end
    #= Try eager evaluation: call impl with original (Num-wrapped) args.
       Produces elementary symbolic expressions Symbolics can differentiate.
       Falls back to opaque RTG extractors if eval fails (if-statement on symbolic). =#
    if !_eagerFailed(funcName, args)
      try
        local impl = _symbolicImpl(MODELICA_FUNCTION_IMPLS[funcName])
        local preparedArgs = _prepareArgsForEagerEval(args)
        local result = Base.invokelatest(impl, preparedArgs...)
        return tupleArrayElementOf(result, indices)
      catch err
        #= Symbolic arguments: the opaque extractors below (_EAGER_SYMBOLIC_FAILURE). =#
        _eagerFailure!(funcName, args, err)
        OMBackend._fallback(err, :eagerFunctionElement; expect = _EAGER_SYMBOLIC_FAILURE)
      end
    end
    #= Fallback: opaque RTG Term extractors =#
    local uwArgs = Any[unwrapForSymbolic(a) for a in args]
    local hasArrayArgs = any(a -> a isa AbstractArray, uwArgs)
    if hasArrayArgs
      local flatArgs, shapes = _flattenSymArgs(uwArgs)
      local nFlat = length(flatArgs)
      local elemFunc = _getOrCreateFlatElemFunc(funcName, indices, nFlat, shapes)
      return makeSymbolicTerm(elemFunc, flatArgs)
    else
      local nArgs = length(uwArgs)
      local elemFunc = getOrCreateElemFunc(funcName, indices, nArgs)
      return makeSymbolicTerm(elemFunc, uwArgs)
    end
  else
    local impl = MODELICA_FUNCTION_IMPLS[funcName]
    local result = Base.invokelatest(impl, args...)
    return tupleArrayElementOf(result, indices)
  end
end

"""
Get or create a per-element extractor function for an array element within a
tuple-returning Modelica function. The extractor calls the implementation,
extracts the tuple element at tupleIdx, then extracts the array element at arrayIndices.
"""
function getOrCreateTupleElemFunc(funcName::Symbol, tupleIdx::Int, arrayIndices::Tuple{Vararg{Int}}, nArgs::Int)
  local key = (funcName, :tsub, tupleIdx, arrayIndices, nArgs)
  local known::Any = get(TUPLE_ELEM_FUNC_CACHE, key, nothing)
  known === nothing || return known
  local fnQuote = QuoteNode(funcName)
  local argNames = [Symbol("a", k) for k in 1:nArgs]
  local implCall = Expr(:call, :_memoizedCall, fnQuote, :impl, argNames...)
  local body
  #= Results pass through exactly. Converting to Float64 corrupts Integer
     results (RNG state words exceed 2^53) and float-ifies integer exponents,
     so non-float Reals must keep their type. =#
  if length(arrayIndices) == 1
    local idx = arrayIndices[1]
    body = Expr(:->, Expr(:tuple, argNames...), Expr(:block,
      :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]),
      :(result = $implCall),
      :(tupleElem = result[$tupleIdx]),
      :(return tupleElem[$idx])
    ))
  elseif length(arrayIndices) == 2
    local i = arrayIndices[1]
    local j = arrayIndices[2]
    body = Expr(:->, Expr(:tuple, argNames...), Expr(:block,
      :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]),
      :(result = $implCall),
      :(tupleElem = result[$tupleIdx]),
      :(row = tupleElem[$i]),
      Expr(:if, :(row isa AbstractVector),
        :(return row[$j]),
        :(return tupleElem[$i, $j])
      )
    ))
  else
    error("3D+ tuple array indices not supported")
  end
  local f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body)
  TUPLE_ELEM_FUNC_CACHE[key] = f
  EXTRACTOR_INFO[f] = (ExtractorWhole{nothing}(funcName), :_pickTupleElement, (tupleIdx, arrayIndices...))
  push!(CALL_RGFS, f)
  return f
end

"""
Flat variant of `getOrCreateTupleElemFunc`. Accepts individual scalar arguments,
reassembles them into the original array shapes, calls the implementation, extracts
tuple element at `tupleIdx`, then extracts array element at `arrayIndices`.
This avoids array_literal in Term arguments, which Pantelides cannot differentiate.
"""
function _getOrCreateFlatTupleElemFunc(funcName::Symbol, tupleIdx::Int, arrayIndices::Tuple{Vararg{Int}}, nFlat::Int, shapes::Tuple)
  local key = (funcName, :flat_tsub, tupleIdx, arrayIndices, nFlat, shapes)
  local known::Any = get(TUPLE_ELEM_FUNC_CACHE, key, nothing)
  known === nothing || return known
  local fnQuote = QuoteNode(funcName)
  local flatArgNames = [Symbol("f", k) for k in 1:nFlat]

  #= Build reassembly statements: reconstruct each original arg from flat scalars =#
  local stmts = Expr[]
  local origArgNames = Symbol[]
  local offset = 1
  for (k, shape) in enumerate(shapes)
    local orig = Symbol("a", k)
    push!(origArgNames, orig)
    if shape == ()
      push!(stmts, :($orig = $(flatArgNames[offset])))
      offset += 1
    elseif length(shape) == 1
      local n = shape[1]
      push!(stmts, :($orig = [$(flatArgNames[offset:offset+n-1]...)]))
      offset += n
    else
      local total = prod(shape)
      push!(stmts, :($orig = reshape([$(flatArgNames[offset:offset+total-1]...)], $(shape...))))
      offset += total
    end
  end

  local implCall = Expr(:call, :_memoizedCallBy, fnQuote, :impl, Expr(:tuple, flatArgNames...), origArgNames...)
  push!(stmts, :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]))
  push!(stmts, :(result = $implCall))
  push!(stmts, :(tupleElem = result[$tupleIdx]))

  #= Results pass through exactly. Converting to Float64 corrupts Integer
     results (RNG state words exceed 2^53) and float-ifies integer exponents,
     so non-float Reals must keep their type. =#
  if length(arrayIndices) == 1
    local idx = arrayIndices[1]
    push!(stmts, :(return tupleElem[$idx]))
  elseif length(arrayIndices) == 2
    local i = arrayIndices[1]
    local j = arrayIndices[2]
    push!(stmts, :(row = tupleElem[$i]))
    push!(stmts, Expr(:if, :(row isa AbstractVector),
      :(return row[$j]),
      :(return tupleElem[$i, $j])
    ))
  else
    error("3D+ tuple array indices not supported")
  end

  local body = Expr(:->, Expr(:tuple, flatArgNames...), Expr(:block, stmts...))
  local f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body)
  TUPLE_ELEM_FUNC_CACHE[key] = f
  EXTRACTOR_INFO[f] = (ExtractorWhole{shapes}(funcName), :_pickTupleElement, (tupleIdx, arrayIndices...))
  push!(CALL_RGFS, f)
  return f
end

"""
Call a tuple-returning Modelica function and extract a specific tuple element
that is an array. Returns a symbolic array (Vector{Num} or Matrix{Num}) where
each element is a per-element extractor Term.

Used by the TSUB handler when the tuple element type is T_ARRAY.
"""
function tupleArrayElementCall(funcName::Symbol, tupleIdx::Int, dims::Tuple{Vararg{Int}}, args...)
  if hasSymbolicArgs(args...)
    #= Try eager evaluation: call impl with Num-wrapped args, extract tuple element.
       Produces elementary symbolic expressions for Pantelides differentiation. =#
    try
      local impl = _symbolicImpl(MODELICA_FUNCTION_IMPLS[funcName])
      local preparedArgs = _prepareArgsForEagerEval(args)
      local result = Base.invokelatest(impl, preparedArgs...)
      local tupleElem = result[tupleIdx]
      return _ensureArrayShape(tupleElem, dims)
    catch err
      #= Symbolic arguments: the opaque extractors below (_EAGER_SYMBOLIC_FAILURE). =#
      OMBackend._fallback(err, :eagerFunctionTupleElement; expect = _EAGER_SYMBOLIC_FAILURE)
    end
    #= Fallback: opaque RTG Term extractors =#
    local uwArgs = Any[unwrapForSymbolic(a) for a in args]
    local hasArrayArgs = any(a -> a isa AbstractArray, uwArgs)
    if hasArrayArgs
      local flatArgs, shapes = _flattenSymArgs(uwArgs)
      local nFlat = length(flatArgs)
      if length(dims) == 1
        return [makeSymbolicTerm(_getOrCreateFlatTupleElemFunc(funcName, tupleIdx, (i,), nFlat, shapes), flatArgs) for i in 1:dims[1]]
      elseif length(dims) == 2
        return [makeSymbolicTerm(_getOrCreateFlatTupleElemFunc(funcName, tupleIdx, (i, j), nFlat, shapes), flatArgs) for i in 1:dims[1], j in 1:dims[2]]
      else
        error("3D+ tuple array elements not supported")
      end
    else
      local nArgs = length(uwArgs)
      if length(dims) == 1
        return [makeSymbolicTerm(getOrCreateTupleElemFunc(funcName, tupleIdx, (i,), nArgs), uwArgs) for i in 1:dims[1]]
      elseif length(dims) == 2
        return [makeSymbolicTerm(getOrCreateTupleElemFunc(funcName, tupleIdx, (i, j), nArgs), uwArgs) for i in 1:dims[1], j in 1:dims[2]]
      else
        error("3D+ tuple array elements not supported")
      end
    end
  else
    local impl = MODELICA_FUNCTION_IMPLS[funcName]
    local result = Base.invokelatest(impl, args...)
    return result[tupleIdx]
  end
end

"""
Call a tuple-returning Modelica function and extract a single element at
(tupleIdx, arrayIndices...). Returns a symbolic Num for symbolic args, or the
actual element value for numeric args. Used when codegen knows the specific
indices at compile time (e.g., ASUB(ASUB(CALL, [tupleIx]), [i, j])).
"""
function tupleArrayElementAt(funcName::Symbol, tupleIdx::Int, arrayIndices::Tuple{Vararg{Int}}, args...)
  if hasSymbolicArgs(args...)
    #= Try eager evaluation: call impl with Num-wrapped args, extract scalar. =#
    try
      local impl = _symbolicImpl(MODELICA_FUNCTION_IMPLS[funcName])
      local preparedArgs = _prepareArgsForEagerEval(args)
      local result = Base.invokelatest(impl, preparedArgs...)
      local tupleElem = result[tupleIdx]
      if length(arrayIndices) == 1
        return tupleElem[arrayIndices[1]]
      elseif length(arrayIndices) == 2
        local row = tupleElem[arrayIndices[1]]
        if row isa AbstractVector
          return row[arrayIndices[2]]
        else
          return tupleElem[arrayIndices[1], arrayIndices[2]]
        end
      end
    catch err
      #= Symbolic arguments: the opaque extractors below (_EAGER_SYMBOLIC_FAILURE). =#
      OMBackend._fallback(err, :eagerFunctionMatrixElement; expect = _EAGER_SYMBOLIC_FAILURE)
    end
    #= Fallback: opaque RTG Term extractors =#
    local uwArgs = Any[unwrapForSymbolic(a) for a in args]
    local hasArrayArgs = any(a -> a isa AbstractArray, uwArgs)
    if hasArrayArgs
      local flatArgs, shapes = _flattenSymArgs(uwArgs)
      local nFlat = length(flatArgs)
      local f = _getOrCreateFlatTupleElemFunc(funcName, tupleIdx, arrayIndices, nFlat, shapes)
      return makeSymbolicTerm(f, flatArgs)
    else
      local nArgs = length(uwArgs)
      local f = getOrCreateTupleElemFunc(funcName, tupleIdx, arrayIndices, nArgs)
      return makeSymbolicTerm(f, uwArgs)
    end
  else
    return tupleArrayElementOf(modelicaFunctionResult(funcName, args...)[tupleIdx], arrayIndices)
  end
end

"""
    modelicaFunctionResult(funcName, args...)

The outputs of the Modelica function `funcName` for numeric arguments, as its implementation
returns them (a tuple of several). A when body that reads one call's outputs in several
statements evaluates it so once (createWhenStatementsMTK).
"""
modelicaFunctionResult(funcName::Symbol, args...) = Base.invokelatest(MODELICA_FUNCTION_IMPLS[funcName], args...)

"""
    tupleArrayElementOf(output, arrayIndices)

The element `arrayIndices` of an array output of a function (a matrix's also from a vector of
its rows). Any value its implementation returns that indexes so (generic on purpose).
"""
function tupleArrayElementOf(output::Any, arrayIndices::Tuple{Vararg{Int}})
  if length(arrayIndices) == 1
    return output[arrayIndices[1]]
  elseif length(arrayIndices) == 2
    local row::Any = output[arrayIndices[1]]
    return row isa AbstractVector ? row[arrayIndices[2]] : output[arrayIndices[1], arrayIndices[2]]
  end
  error("3D+ tuple array indices not supported")
end

"""
Get or create a flat scalar function. Like `_getOrCreateFlatElemFunc` but returns
the function result directly (no element indexing). Used for scalar-returning
functions that have array input arguments.
"""
function _getOrCreateFlatScalarFunc(funcName::Symbol, nFlat::Int, shapes::Tuple)
  local key = (funcName, :flat_scalar, nFlat, shapes)
  local known::Any = get(TUPLE_ELEM_FUNC_CACHE, key, nothing)
  known === nothing || return known
  local fnQuote = QuoteNode(funcName)
  local flatArgNames = [Symbol("f", k) for k in 1:nFlat]

  local stmts = Expr[]
  local origArgNames = Symbol[]
  local offset = 1
  for (k, shape) in enumerate(shapes)
    local orig = Symbol("a", k)
    push!(origArgNames, orig)
    if shape == ()
      push!(stmts, :($orig = $(flatArgNames[offset])))
      offset += 1
    elseif length(shape) == 1
      local n = shape[1]
      push!(stmts, :($orig = [$(flatArgNames[offset:offset+n-1]...)]))
      offset += n
    else
      local total = prod(shape)
      push!(stmts, :($orig = reshape([$(flatArgNames[offset:offset+total-1]...)], $(shape...))))
      offset += total
    end
  end

  local implCall = Expr(:call, :(Base.invokelatest), :impl, origArgNames...)
  push!(stmts, :(impl = MODELICA_FUNCTION_IMPLS[$fnQuote]))
  #= Result passes through exactly; Float64() here corrupts Integer results. =#
  push!(stmts, :(return $implCall))

  local body = Expr(:->, Expr(:tuple, flatArgNames...), Expr(:block, stmts...))
  local f = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body)
  TUPLE_ELEM_FUNC_CACHE[key] = f
  push!(CALL_RGFS, f)
  return f
end

"""
Create a scalar symbolic Term for a function call, handling array arguments.
If any argument is a symbolic array, flattens to scalar elements and creates a
flat scalar extractor. Otherwise calls makeSymbolicTerm directly.
Used by wrapper functions for scalar-returning Modelica functions with array inputs.
"""
function _makeScalarSymbolicTerm(funcName::Symbol, uwArgs::Vector{Any})
  local hasArrayArgs = any(a -> a isa AbstractArray, uwArgs)
  if hasArrayArgs
    local flatArgs, shapes = _flattenSymArgs(uwArgs)
    local nFlat = length(flatArgs)
    local f = _getOrCreateFlatScalarFunc(funcName, nFlat, shapes)
    return makeSymbolicTerm(f, flatArgs)
  else
    return makeSymbolicTerm(MODELICA_FUNCTION_WRAPPERS[funcName], uwArgs)
  end
end

"""
Precreate extractor functions for array-returning Modelica wrappers.
Creating them eagerly during wrapper setup avoids first-use world-age issues
when symbolic array calls are constructed during MTK lowering.
"""
function precreateElementExtractors(funcName::Symbol, nArgs::Int, dims::Tuple{Vararg{Int}})
  if isempty(dims)
    return nothing
  elseif length(dims) == 1
    for i in 1:dims[1]
      getOrCreateElemFunc(funcName, (i,), nArgs)
    end
  elseif length(dims) == 2
    for i in 1:dims[1], j in 1:dims[2]
      getOrCreateElemFunc(funcName, (i, j), nArgs)
    end
  else
    for i in 1:prod(dims)
      getOrCreateElemFunc(funcName, (i,), nArgs)
    end
  end
  return nothing
end

"""
Create a symbolic array representation for an array-returning function call.
Returns a Vector{Num} for 1D outputs or Matrix{Num} for 2D outputs.
Each element is a scalar Term{Real} calling a per-element extractor function,
avoiding the getindex operation that triggers OffsetArrays.Origin errors in
Symbolics._linear_expansion.

Each element is a scalar symbolic term created via `makeSymbolicTerm`.
"""
function createSymbolicArrayCall(funcRef, uwArgs::Vector{Any}, dims::Tuple{Vararg{Int}}; funcName::Symbol = Symbol())
  #= If funcName not provided, try to extract it from funcRef (a new local: the reassigned keyword is boxed by the
     comprehensions below) =#
  local name::Symbol = funcName !== Symbol() ? funcName : funcRef isa Symbol ? funcRef : nameof(funcRef)
  #= Check if any argument is an array. ALL arrays must be flattened to scalars
     because SymbolicUtils wraps Term arguments with array shape metadata that
     triggers "Differentiation with array expressions" in Pantelides. =#
  local hasArrayArgs = any(a -> a isa AbstractArray, uwArgs)
  if hasArrayArgs
    local flatArgs, shapes = _flattenSymArgs(uwArgs)
    local nFlat = length(flatArgs)
    if length(dims) == 1
      return [makeSymbolicTerm(_getOrCreateFlatElemFunc(name, (i,), nFlat, shapes), flatArgs) for i in 1:dims[1]]
    elseif length(dims) == 2
      return [makeSymbolicTerm(_getOrCreateFlatElemFunc(name, (i, j), nFlat, shapes), flatArgs) for i in 1:dims[1], j in 1:dims[2]]
    else
      local totalLen = prod(dims)
      return reshape([makeSymbolicTerm(_getOrCreateFlatElemFunc(name, (i,), nFlat, shapes), flatArgs) for i in 1:totalLen], dims)
    end
  else
    local nArgs = length(uwArgs)
    if length(dims) == 1
      return [makeSymbolicTerm(getOrCreateElemFunc(name, (i,), nArgs), uwArgs) for i in 1:dims[1]]
    elseif length(dims) == 2
      return [makeSymbolicTerm(getOrCreateElemFunc(name, (i, j), nArgs), uwArgs) for i in 1:dims[1], j in 1:dims[2]]
    else
      local totalLen = prod(dims)
      return reshape([makeSymbolicTerm(getOrCreateElemFunc(name, (i,), nArgs), uwArgs) for i in 1:totalLen], dims)
    end
  end
end

"""
Helper to check if a value is symbolic (Symbolics.Num or contains symbolic expressions).
Also recursively checks arrays, since record field arrays assembled from scalarized
parameters may be Vector{Symbolics.Num} or Vector{Vector{Symbolics.Num}}.
"""
isSymbolicArg(::Float64) = false
isSymbolicArg(::Int64) = false
isSymbolicArg(::Bool) = false
isSymbolicArg(::AbstractArray{Float64}) = false
isSymbolicArg(::AbstractArray{Int64}) = false
function isSymbolicArg(x)
  x isa Symbolics.Num && return true
  x isa Symbolics.Arr && return true
  x isa SymbolicUtils.BasicSymbolic && return true
  if x isa AbstractArray
    for el in x
      isSymbolicArg(el) && return true
    end
  end
  return false
end

"""
Helper to check if any argument in a tuple/collection is symbolic.
"""
function hasSymbolicArgs(args...)
  return any(isSymbolicArg, args)
end

"""
Named functor for the symbolic-argument table lookup. Must be a NAMED type, not
an anonymous closure: MTK's `substitute` / `alias_elimination` rebuild the term
via `maketerm`, which RE-INFERS the symtype from `promote_symtype(op, ...)`,
ignoring the explicit `type = Real` set in `makeSymbolicTerm`. An anonymous
closure has no `promote_symtype` method, so the rebuilt term defaults to symtype
`Any`; arithmetic on it then trips the SymReal/`Any` subtraction guard in
`find_eq_solvables!` (`-(::SymReal, ::SymReal)` throws when a symtype is
non-numeric). Declaring the result `Real` keeps the rebuilt term numeric.
"""
struct ConstTableLookupFn{A <: AbstractArray}
  table::A
end
"""
By its table's content: the default hashed the table's address, which
differs by process (see `_RGF_TAG`).
"""
Base.hash(f::ConstTableLookupFn, h::UInt) = hash(f.table, hash(:ConstTableLookupFn, h))

"""
Primal value of a table index. A constant table lookup is piecewise-constant
in its (discrete/enum) index, so an autodiff `Dual` index must collapse to its
primal before rounding to an integer: this both avoids `Float64(::Dual)` in the
nonlinear-solve Jacobian and gives the lookup an identically-zero derivative
w.r.t. the index (the returned table entry carries no partials). Dependency-free
so OMBackend need not depend on ForwardDiff; `Dual` exposes a `.value` field.
"""
function _primalValue(@nospecialize(v))
  hasproperty(v, :value) && return _primalValue(getproperty(v, :value))
  return Float64(v)
end
_primalValue(v::Union{Integer, AbstractFloat}) = v

function (c::ConstTableLookupFn)(rt_idxs::Vararg{Any, N}) where {N}
  local resolved = ntuple(Val(N)) do k
    local v = rt_idxs[k]
    local raw = v isa Integer ? Int(v) : Int(round(_primalValue(v)))
    clamp(raw, 1, size(c.table, k))
  end
  return c.table[resolved...]
end
SymbolicUtils.promote_symtype(::ConstTableLookupFn, _...) = Real

"""
A constant table lookup is piecewise constant in its indices (`_primalValue`): its derivative by each
is 0. Without this rule the symbolic Jacobian had no derivative for the lookup and the whole
Jacobian went to the solver's finite differences, and the event re-solves, which need the
problem's Jacobian, to BrownFullBasicInit: MSL IMC_InverterDrive's space-vector PWM table
(`{{true, false, false}, ...}[ka + 1, :]`), 0.65 s per switching event.
"""
Symbolics.derivative_rule(::ConstTableLookupFn, ::Val{N}, ::SymbolicUtils.ROArgsT{Symbolics.VartypeT}, ::Val{I}) where {N, I} =
  Symbolics.SConst(0)
"""
maketerm RE-INFERS shape too, not just symtype; the generic fallback yields
Unknown, which trips `promote_shape(==, Unknown, scalar)` once the rebuilt term
lands in a relational during substitute/full_equations. The lookup is scalar.
"""
SymbolicUtils.promote_shape(::ConstTableLookupFn, ::SymbolicUtils.ShapeT...) = SymbolicUtils.ShapeVecT()

"""
Look up an element of a constant Modelica array using runtime-resolvable
subscripts. Used for `Table[in1, in2]` patterns where the table is constant
but indices are runtime CREFs (Modelica.Electrical.Digital gates, lookup
tables, etc.).

When called with numeric args, returns `table[Int(round(i)), Int(round(j))]`
directly. When called with at least one symbolic arg, wraps the lookup in an
opaque Symbolics term so MTK structural-simplify treats it as a black box
(rather than refusing to use a Num as an array index, or constructing an
unwieldy ifelse chain).

Vararg subscripts to support both vectors and N-dimensional arrays.
"""
function constTableLookup(table::AbstractArray, idxs::Vararg{Any, N}) where {N}
  if hasSymbolicArgs(idxs...)
    return makeSymbolicTerm(ConstTableLookupFn(table), Any[idxs...])
  else
    return table[ntuple(k -> _tableIndex(idxs[k], size(table, k)), Val(N))...]
  end
end

"""
An index of a constant table (constTableLookup): a scalar clamped to `1:n` (_toIndex), a slice's
indices as they are (a function's `X[1:nXi]` of an inlined literal X: the clamp's MethodError of a
range).
"""
_tableIndex(v::Union{Colon, AbstractVector{<:Integer}}, ::Int) = v
_tableIndex(v::Any, n::Int) = clamp(_toIndex(v), 1, n)

"""
Clamp the resolved table index to the valid range [1, size(table, k)].
During DAE initialization the integer / enum simvars that index into
constant tables are still at their default 0.0 (Float64 unknown
storage) until the `start` attributes are applied. Without clamping,
a `constTableLookup` invoked during the init Newton solve hits a
BoundsError at index 0. Treating an out-of-range index as the first
row/column (typically the "Unknown" / "U" entry in MSL Digital
tables) is consistent with Modelica §17.4.4 (uninitialised discretes
are treated as their start values, and the init solver is allowed to
probe the residual with provisional values that have not yet been
pinned). Once init completes the indices are valid and clamping is
a no-op.
"""
function _toIndex(v)
  if v isa Integer
    return Int(v)
  else
    return Int(round(_primalValue(v)))
  end
end

"""
Prepare arguments for eager evaluation of Modelica functions with symbolic args.
Converts Vector{Vector{T}} (Modelica nested-vector matrices) to Matrix{T} so that
generated function bodies using A[i,j] indexing work correctly.
Other argument types pass through unchanged.
"""
function _prepareArgsForEagerEval(args)
  return map(args) do a
    if a isa AbstractVector && !isempty(a) && first(a) isa AbstractVector
      local nrows = length(a)
      local ncols = length(first(a))
      return [a[i][j] for i in 1:nrows, j in 1:ncols]
    else
      return a
    end
  end
end

"""
Ensure an array result from eager evaluation has the expected shape.
Converts Vector{Vector{T}} (nested vectors) to Matrix{T} for 2D output.
"""
function _ensureArrayShape(result, dims::Tuple{Vararg{Int}})
  if length(dims) == 2 && result isa AbstractVector && !isempty(result) && first(result) isa AbstractVector
    local nrows = length(result)
    local ncols = length(first(result))
    return [result[i][j] for i in 1:nrows, j in 1:ncols]
  end
  return result
end

"""
Try eager symbolic evaluation of a Modelica function, falling back to RTG Terms.
When the impl can be called directly with symbolic (Num) args, it produces
elementary expressions (sin, cos, +, *) that Symbolics CAN differentiate via
chain rule during Pantelides index reduction. If eager eval fails (e.g.,
if-statement branches on a symbolic value), falls back to opaque RTG Term
extractors that cannot be differentiated.
"""
function _symbolicFuncDispatch(funcName::Symbol, origArgs::Vector{Any}, isArray::Bool, dims::Tuple)
  #= an output sized by the inputs: its size at this call =#
  (isArray && isempty(dims)) && (dims = _outputSizeAt(funcName, origArgs))
  local expander = get(EAGER_SYMBOLIC_EXPANSIONS, funcName, nothing)
  if expander !== nothing
    local expanded = expander(origArgs...)
    expanded === nothing || return expanded
  end
  local key::Tuple = Tuple(origArgs)
  if !_eagerFailed(funcName, key)
    try
      local impl = _symbolicImpl(MODELICA_FUNCTION_IMPLS[funcName])
      local preparedArgs = _prepareArgsForEagerEval(origArgs)
      local result = Base.invokelatest(impl, preparedArgs...)
      if isArray && !isempty(dims)
        return _ensureArrayShape(result, dims)
      end
      return result
    catch err
      _eagerFailure!(funcName, key, err)
      OMBackend._fallback(err, :eagerFunctionCall; expect = _EAGER_SYMBOLIC_FAILURE)
    end
  end
  local uwArgs = Any[unwrapForSymbolic(a) for a in origArgs]
  if isArray && !isempty(dims)
    return createSymbolicArrayCall(MODELICA_FUNCTION_WRAPPERS[funcName], uwArgs, dims; funcName=funcName)
  else
    return _makeScalarSymbolicTerm(funcName, uwArgs)
  end
end

"""
The eager symbolic evaluations of a function that failed (a TypeError: a condition on a symbolic value; an
_EAGER_SYMBOLIC_FAILURE), by their
arguments' pattern (_eagerPattern), for the implementation they ran with (`impl`; a new build has new ones). The same call throws again; it
falls back at once (`_eagerFailed`). A throw cost 0.5-2 ms on this Mac: MSL BatchPlant's translate threw 4918 times,
most of the 8 s its eliminated variables' residuals took. One record for all tasks (EAGER_FAILURES, under its lock):
the translation's tasks each started empty when it was kept per task, and BatchPlant still threw 1161 times.
"""
mutable struct EagerFailures
  impl::Any
  args::Set{Tuple}
end

const EAGER_FAILURES = Dict{Symbol, EagerFailures}()
const EAGER_FAILURES_LOCK = ReentrantLock()

"The failures of `funcName` for its current implementation; the caller holds EAGER_FAILURES_LOCK."
function _eagerFailures(funcName::Symbol)::EagerFailures
  local impl::Any = get(MODELICA_FUNCTION_IMPLS, funcName, nothing)
  local f::EagerFailures = get!(() -> EagerFailures(impl, Set{Tuple}()), EAGER_FAILURES, funcName)
  f.impl === impl || (f.impl = impl; empty!(f.args))
  return f
end

"A symbolic argument (or array element) in an eager evaluation's pattern (_eagerPattern)."
struct SymbolicSlot end

"""
The arguments of an eager evaluation as its control flow sees them: a symbolic value (a Num or
term that is not a number) is `SymbolicSlot()`, an array is the Tuple of its elements' patterns,
every other value is itself. The code up to the first condition on a symbolic value runs the
same for every call with the same pattern, so a TypeError there (a symbolic value in a boolean
context) or a MethodError (a term where a record goes) is thrown again: MSL BatchPlant's IF97 functions threw 1630 times with arguments
recorded by value, once per function and pattern by this.
"""
_eagerPattern(args::Tuple)::Tuple = map(_eagerPatternOf, args)
_eagerPatternOf(x::Union{Float64, Int, Bool})::Union{Float64, Int, Bool} = x
_eagerPatternOf(x::AbstractArray)::Tuple = Tuple(_eagerPatternOf(el) for el in x)
function _eagerPatternOf(x)
  local v = Symbolics.unwrap(x)
  (x isa Symbolics.Num || x isa SymbolicUtils.BasicSymbolic) && !(v isa Number) && return SymbolicSlot()
  x isa Symbolics.Arr && return SymbolicSlot()
  return x isa Symbolics.Num ? v : x
end

"Whether the eager evaluation of `funcName` with arguments of the pattern of `args` failed before (EagerFailures)."
function _eagerFailed(funcName::Symbol, args::Tuple)::Bool
  local pattern::Tuple = _eagerPattern(args)
  return @lock EAGER_FAILURES_LOCK pattern in _eagerFailures(funcName).args
end

"""
A failed eager evaluation recorded by its arguments' pattern (EagerFailures): a TypeError, or an
_EAGER_SYMBOLIC_FAILURE, as the MethodError of IF97's `rho_ph`, whose `waterBaseProp_ph` call
fell back to a term where `rho_props_ph` takes a record (BatchPlant: 1129 of its 1161 throws).
"""
function _eagerFailure!(funcName::Symbol, args::Tuple, err)::Nothing
  err isa Union{TypeError, _EAGER_SYMBOLIC_FAILURE} || return nothing
  local pattern::Tuple = _eagerPattern(args)
  @lock EAGER_FAILURES_LOCK push!(_eagerFailures(funcName).args, pattern)
  return nothing
end

"""
A Modelica function's code as a RuntimeGeneratedFunction can compile it, or `nothing`. An RGF's
body can define no closure ("the function body AST defined by this @generated function is not
pure"); RGF turns an anonymous function or an `Expr(:generator)` into an opaque closure, not
the frontend's comprehension `Expr(:comprehension, body, k = r)` (ComplexLoweringTests'
quasiRMS), and a generator of several iterators it zips, where a comprehension takes their
product. Here a comprehension is `Base.collect([T, ]Base.Generator(k -> body, r))`, as Julia
lowers it, several iterators `Base.Iterators.product`'s; a generator's filter or nested loops
and a `do` block: `nothing` (the function stays a closure of the model module).
"""
function _compilableFunction(ex::Expr)::Union{Expr, Nothing}
  local body = _compilableCode(ex.args[2])
  return body === _NOT_COMPILABLE ? nothing : Expr(:->, ex.args[1], body)
end

const _NOT_COMPILABLE = gensym(:notCompilable)

"""
`ex` with its comprehensions and generators as calls (_compilableFunction), or _NOT_COMPILABLE.
"""
function _compilableCode(ex)
  ex isa Expr || return ex
  ex.head in (:do, :filter, :flatten) && return _NOT_COMPILABLE
  if ex.head === :comprehension || ex.head === :typed_comprehension
    local typed = ex.head === :typed_comprehension
    local rest = typed ? ex.args[2:end] : ex.args
    local gen = length(rest) == 1 && rest[1] isa Expr && rest[1].head === :generator ? rest[1] : Expr(:generator, rest...)
    local g = _compilableCode(gen)
    g === _NOT_COMPILABLE && return g
    if typed
      local T = _compilableCode(ex.args[1])
      return T === _NOT_COMPILABLE ? T : :(Base.collect($T, $g))
    end
    return :(Base.collect($g))
  end
  if ex.head === :generator
    local iters = ex.args[2:end]
    (!isempty(iters) && all(it -> it isa Expr && it.head === :(=) && it.args[1] isa Symbol, iters)) || return _NOT_COMPILABLE
    local body = _compilableCode(ex.args[1])
    local ranges = Any[_compilableCode(it.args[2]) for it in iters]
    (body === _NOT_COMPILABLE || any(r -> r === _NOT_COMPILABLE, ranges)) && return _NOT_COMPILABLE
    length(iters) == 1 && return :(Base.Generator($(Expr(:->, iters[1].args[1], body)), $(ranges[1])))
    local t = gensym(:iteration)
    local unpack = Any[:(local $(it.args[1]) = $t[$i]) for (i, it) in enumerate(iters)]
    return :(Base.Generator($(Expr(:->, t, Expr(:block, unpack..., body))), Base.Iterators.product($(ranges...))))
  end
  local args::Vector{Any} = Vector{Any}(undef, length(ex.args))
  for (i, a) in enumerate(ex.args)
    local c = _compilableCode(a)
    c === _NOT_COMPILABLE && return c
    args[i] = c
  end
  return Expr(ex.head, args...)
end

"""
A Modelica function's implementation compiled (OMBACKEND_COMPILED_FUNCTIONS). A closure of the
model module runs interpreted (the module is compile=min, _moduleCompilerOptions): MSL Spice3's
MOSFET evaluation (mosCalcNoBypassCode, 1355 statements and 10 nested calls) took 45 µs a call,
5 s of the Spice3 Nor's 8.5 s; MSL Media MoistAir1 7.2 s (compiled 0.09 s). Here `name`'s code
`ex` becomes two functions of CodeGeneration: its body, of one tuple of the arguments
(_tupleArgFunction), and its entry, which a compiled function's call of it (one of `callees`)
calls: the body for numeric arguments, decided by their types (_isNumericArg), so that the call
is inferred, else the wrapper (a symbolic call, _symbolicFuncDispatch). A call through the
wrapper's global was dynamic and its result Any: the MOSFET body that destructures drainCur's
result ran type-unstable (46 KB a call; through the entries 48 ns, none). Its names are CodeGeneration's: a call of a function not
compiled (an external one) finds the wrapper createModelicaFunctionWrapper binds. Where an
evaluation into this module is rejected (another package's precompile), an RGF, its calls through the
wrappers. `interp`, the function's closure in `mod`, runs the calls until the function has run
interpreted about as long as compiling its body takes (CompileTier), and the evaluations with
symbolic arguments (_symbolicImpl).
"""
function compiledFunction(name::Symbol, ex::Expr, callees::Tuple{Vararg{Symbol}}, mod::Module, interp::Function)::Function
  ex = _modelNamesFrom(ex, mod)
  COMPILED_CODE_SIZES[name] = (_exprNodes(ex), callees)
  OMBackend.evaluationRejected(@__MODULE__) && return _compiledRGF(name, ex, interp)
  local (body, n) = _tupleArgFunction(ex)
  local codeHash::UInt = hash((ex, callees))
  local known::Union{Nothing, CompiledBody} = get(COMPILED_BODIES, name, nothing)
  #= a body an earlier build compiled is called at once: its compilation is paid (MSL BatchPlant's warm translate ran
     its IF97 functions interpreted again, the initialization 7.5 s instead of 2.3 s) =#
  (known !== nothing && known.codeHash == codeHash && known.callees == callees && _sameCode(known.code, ex)) &&
    return CompiledModelicaFunction{n}(name, known.body, interp; compiled = true)
  local params = ex.args[1] isa Symbol ? Any[ex.args[1]] : ex.args[1].args
  local bodyName = _compiledBodyName(name)
  local numeric = foldr((a, b) -> :($a && $b), Any[:(_isNumericArg($p)) for p in params]; init = true)
  Core.eval(@__MODULE__, quote
    function $bodyName(ˍ₋args::Tuple)
      $(_entryCalls!(deepcopy(body.args[2]), callees))
    end
    function $(_compiledEntryName(name))($(params...))
      $numeric && return $bodyName($(Expr(:tuple, params...)))
      return MODELICA_FUNCTION_WRAPPERS[$(QuoteNode(name))]($(params...))
    end
  end)
  local compiled::Function = Base.invokelatest(getglobal, @__MODULE__, bodyName)
  COMPILED_BODIES[name] = CompiledBody(codeHash, ex, callees, compiled)
  return CompiledModelicaFunction{n}(name, compiled, interp)
end

"""
`ex` compiled as a RuntimeGeneratedFunction of CodeGeneration (compiledFunction where an evaluation is rejected):
its calls of other functions through their wrappers' globals.
"""
function _compiledRGF(name::Symbol, ex::Expr, interp::Function)::Function
  local (body, n) = _tupleArgFunction(ex)
  return CompiledModelicaFunction{n}(name, RuntimeGeneratedFunctions.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, body), interp)
end

"The number of nodes of `ex`."
function _exprNodes(ex::Expr)::Int
  local nodes = 0
  local worklist = Any[ex]
  while !isempty(worklist)
    local e = pop!(worklist)
    nodes += 1
    e isa Expr && append!(worklist, e.args)
  end
  return nodes
end

"""
The time the compiled function `name` runs interpreted before its body is called (CompileTier): by
the nodes of its code and of the compiled functions it calls, directly or not (COMPILED_CODE_SIZES).
"""
function _compileAfter(name::Symbol)::UInt64
  local nodes = 0
  local seen = Set{Symbol}((name,))
  local worklist = Symbol[name]
  while !isempty(worklist)
    local (n, callees) = get(COMPILED_CODE_SIZES, pop!(worklist), (0, ()))
    nodes += n
    for c in callees
      c in seen || (push!(seen, c); push!(worklist, c))
    end
  end
  return COMPILE_AFTER_NS_PER_NODE[] * max(nodes, 1)
end

"""
`ex` (a function's code, `args -> body`) with each name it reads that is neither its own (an argument, a
local, an iteration variable) nor one of CodeGeneration's read from `mod`, the model's module, where its
closure read it: a constant of the model's code (MSL Fluid's `pipe4_Medium_nXi`, a medium's number of
independent mass fractions, in its pipe's functions; compiled in CodeGeneration it was an UndefVarError,
BranchingDynamicPipes and RoomCO2WithControls 4.1.0). A copy.
"""
function _modelNamesFrom(ex::Expr, mod::Module)::Expr
  local code = deepcopy(ex)
  local own = _ownNames(code)
  local worklist::Vector{Expr} = Expr[code]
  while !isempty(worklist)
    local e = pop!(worklist)
    for i in eachindex(e.args)
      local a = e.args[i]
      if a isa Expr
        push!(worklist, a)
      elseif a isa Symbol && !(a in own) && !isdefined(@__MODULE__, a) && !_isNotRead(e, i)
        e.args[i] = GlobalRef(mod, a)
      end
    end
  end
  return code
end

"""
The names `ex` defines: its arguments, the names it assigns or declares local, its loops' and
comprehensions' variables, its closures' arguments.
"""
function _ownNames(ex::Expr)::Set{Symbol}
  local own::Set{Symbol} = Set{Symbol}()
  local worklist = Any[ex]
  while !isempty(worklist)
    local e = pop!(worklist)
    e isa Expr || continue
    if e.head === :(=) || e.head === :->
      _addOwnNames!(own, e.args[1])
    elseif e.head === :local
      for a in e.args
        _addOwnNames!(own, a)
      end
    end
    append!(worklist, e.args)
  end
  return own
end

"""
The names the binding target `x` introduces into `own` (`_ownNames`): a symbol; through a tuple, a typed name (its
name), a splat, keyword parameters and a default's left side.
"""
function _addOwnNames!(own::Set{Symbol}, @nospecialize(x))::Nothing
  if x isa Symbol
    push!(own, x)
  elseif x isa Expr && x.head in (:tuple, :(::), :..., :parameters)
    for a in (x.head === :(::) ? x.args[1:1] : x.args)
      _addOwnNames!(own, a)
    end
  elseif x isa Expr && x.head === :(=)
    _addOwnNames!(own, x.args[1])
  end
  return nothing
end

"Whether `e.args[i]` is a name that is not read: `end` and `begin` in an index, a macro's name, a keyword's name."
_isNotRead(e::Expr, i::Int)::Bool =
  (e.head === :ref && (e.args[i] === :end || e.args[i] === :begin)) || (e.head === :macrocall && i == 1) ||
  (e.head === :kw && i == 1)

"The function of a compiled Modelica function's body (compiledFunction)."
_compiledBodyName(name::Symbol)::Symbol = Symbol("#omjl_body#", name)

"The function a compiled function's call of the compiled function `name` calls (compiledFunction)."
_compiledEntryName(name::Symbol)::Symbol = Symbol("#omjl_entry#", name)

"""
Whether a compiled entry's argument is numeric by its type alone (compiledFunction): with all its
arguments numeric the entry's symbolic branch is compiled away and its result type is its body's.
"""
_isNumericArg(::Union{Float64, Int64, Bool, String}) = true
_isNumericArg(::AbstractArray{<:Union{Float64, Int64, Bool, String}}) = true
_isNumericArg(::Any) = false

"""
`ex` with its calls of `callees` calling their entries (_compiledEntryName), in place.
"""
function _entryCalls!(ex::Expr, callees::Tuple{Vararg{Symbol}})::Expr
  isempty(callees) && return ex
  local worklist = Any[ex]
  local visited = Base.IdSet{Any}()
  while !isempty(worklist)
    local e = pop!(worklist)
    e isa Expr || continue
    e in visited && continue
    push!(visited, e)
    if e.head === :call && !isempty(e.args)
      local f::Any = e.args[1]
      f isa Symbol && f in callees && (e.args[1] = _compiledEntryName(f))
    end
    append!(worklist, e.args)
  end
  return ex
end

function createModelicaFunctionWrapper(funcName::Symbol, nArgs::Int, arrayFunction::Bool = false, outputDims::Tuple{Vararg{Int}} = ())
  #= Always (re-)create the wrapper so the correct arrayFunction flag is applied. =#

  #= Its body a method of OMBackend, defined before any model's world: callable from any world, as the model's
     generated code calls it (an @eval-created function was "too new" there). =#
  MODELICA_FUNCTION_WRAPPERS[funcName] =
    ModelicaFunctionWrapper{nArgs}(funcName, ModelicaFunctionCall(funcName, arrayFunction, outputDims))
  if arrayFunction && !isempty(outputDims)
    precreateElementExtractors(funcName, nArgs, outputDims)
  end

  #= Create/update a module-level binding so equation expressions that reference
     the function by name (e.g., in rewritten equations) can find it.
     Always update the binding to point to the latest RTG wrapper. =#
  local fnQuote2 = QuoteNode(funcName)
  @eval $funcName = MODELICA_FUNCTION_WRAPPERS[$fnQuote2]
end

#=
So we know about t an der in the global scope.
This is needed for the rules below to match correctly.
=#

@independent_variables t
const D = Differential(t)
using DataStructures

"""
Rewrite equations for MTK: move derivatives to the LHS, rename der to D,
qualify Modelica function calls, and wrap dynamic calls with invokelatest.
"""
function rewriteEquations(edeqs, simCode)
  local funcNames = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  return rewriteEquationsExprLevel(edeqs isa Vector{Expr} ? edeqs : Expr[e for e in edeqs];
                                   modelicaFuncNames = funcNames)
end

"""
  Check if a symbol is a registered dynamic Modelica function.
  Uses the MODELICA_FUNCTION_WRAPPERS dictionary populated by createModelicaFunctionWrapper.
"""
function isDynamicModelicaFunction(sym::Symbol)
  return haskey(MODELICA_FUNCTION_WRAPPERS, sym)
end

"""
Check if an Expr represents a qualified call to OMBackend.CodeGeneration.X
by inspecting the Expr structure directly instead of stringifying.
"""
function _isOMBackendQualifiedCall(e::Expr)
  e.head === :. || return false
  length(e.args) >= 1 || return false
  local lhs = e.args[1]
  #= Check for nested dot: OMBackend.CodeGeneration =#
  if lhs isa Expr && lhs.head === :.
    return lhs == :(OMBackend.CodeGeneration)
  end
  return false
end
_isOMBackendQualifiedCall(_) = false

"""
  Wrap function calls to dynamically generated Modelica functions with Base.invokelatest
  to avoid world-age issues.
"""
function wrapWithInvokelatest(expr::Expr)
  if expr.head === :call
    func = expr.args[1]
    #= Check if the function is a qualified call to OMBackend.CodeGeneration =#
    #= or a bare symbol that is a registered dynamic function: wrapped with Base.invokelatest =#
    if (func isa Expr && _isOMBackendQualifiedCall(func)) || (func isa Symbol && isDynamicModelicaFunction(func))
      local wrapped::Vector{Any} = Vector{Any}(undef, length(expr.args) + 1)
      wrapped[1] = :(Base.invokelatest)
      wrapped[2] = func
      for i in 2:length(expr.args)
        wrapped[i + 1] = wrapWithInvokelatest(expr.args[i])
      end
      return Expr(:call, wrapped...)
    end
    #= Recursively process arguments; allocate a new args vector only when a
       child actually changes, else return the original Expr unchanged. =#
    local newArgs = nothing
    for (i, a) in enumerate(expr.args)
      local r = wrapWithInvokelatest(a)
      if r !== a
        newArgs === nothing && (newArgs = copy(expr.args))
        newArgs[i] = r
      end
    end
    return newArgs === nothing ? expr : Expr(:call, newArgs...)
  end
  #= For all other Expr types; allocate only when a child changes. =#
  local newArgs = nothing
  for (i, a) in enumerate(expr.args)
    local r = wrapWithInvokelatest(a)
    if r !== a
      newArgs === nothing && (newArgs = copy(expr.args))
      newArgs[i] = r
    end
  end
  return newArgs === nothing ? expr : Expr(expr.head, newArgs...)
end

wrapWithInvokelatest(x) = x  #= For non-Expr types, return as-is =#

"""
  Filter out equations that contain no symbolic variables (e.g. `0 ~ 0.0`, `0 ~ 255.0`).
  These arise when a variable is reclassified as a parameter but its defining equation is kept.
  Such equations are either tautologies or contradictions and confuse the initialization system.
"""
function filterConstantEquations(eqs::AbstractVector)
  filtered = filter(eqs) do eq
    !isempty(Symbolics.get_variables(eq.lhs)) || !isempty(Symbolics.get_variables(eq.rhs))
  end
  local n_removed = length(eqs) - length(filtered)
  if n_removed > 0
    @debug "[MTK GEN: cleanup] Removed $n_removed constant-only equations (no unknowns)"
  end
  return filtered
end

"""
der(<expression>) in the continuous equations by the chain rule, down to
derivatives of variables (MSL FluxTubes' Tellinen hysteresis:
`dHyst = der(hystR - mu0*Hstat)`): MTK takes a Differential only of an
unknown. A variable an equation `x ~ f` defines explicitly (hystR) has
der(f) for der(x), as OpenModelica differentiates it: left as D(x), index
reduction made x a state and recovered the chain behind f backwards
(P3 = (... - hystR)/P4, H3 from P3's atan), singular once the branch
saturated. Only in these equations; the model's own der(x) stay. An
equation with a function Symbolics has no derivative rule for (a Modelica
function, a table lookup) stays as it is. The initial equations keep
D(expr), which the init solve differentiates itself
(_observedDerivativeTargets).
"""
function expandExpressionDerivatives(eqs::AbstractVector)
  local touched = BitVector(_hasExpressionDerivative(eq.lhs) || _hasExpressionDerivative(eq.rhs) for eq in eqs)
  any(touched) || return eqs
  local definitions = _explicitDefinitions(eqs)
  local memo = Dict{Any, Any}()
  local side = ex -> _derivativesByDefinitions(_expandDerivatives(ex), definitions, memo, Set{Any}())
  return map(eachindex(eqs)) do i
    touched[i] || return eqs[i]
    try
      side(eqs[i].lhs) ~ side(eqs[i].rhs)
    catch e
      e isa InterruptException && rethrow()
      eqs[i]
    end
  end
end

"""
Symbolics' chain rule, throwing at a function without a derivative rule
(by default it writes D(f(u))*D(u) for it).
"""
_expandDerivatives(ex) = Symbolics.expand_derivatives(ex, false; throw_no_derivative = true)

"""
The Differential terms of `ex` (or of a vector or tuple of them), outermost
ones: get_variables keeps a Differential term whole (an Operator is atomic)
and, unlike a walk over `arguments`, builds no argument lists (every
model's equations pass through _hasExpressionDerivative).
"""
function _differentials(ex)
  local out = OrderedSet{Any}()
  for e in (ex isa Union{AbstractArray, Tuple} ? ex : (ex,)), v in Symbolics.get_variables(e)
    _isDifferentialTerm(v) && push!(out, v)
  end
  return out
end

"Whether `v` is a Differential term."
_isDifferentialTerm(v)::Bool = SymbolicUtils.iscall(v) && SymbolicUtils.operation(v) isa ModelingToolkit.Differential

"Whether a Differential term of `ex` (`_differentials`) is of an expression, not of an unknown."
function _hasExpressionDerivative(ex)::Bool
  for e in (ex isa Union{AbstractArray, Tuple} ? ex : (ex,)), v in Symbolics.get_variables(e)
    _isDifferentialTerm(v) && !_isDifferentiableUnknown(v) && return true
  end
  return false
end

"""
x => f for the equations `x ~ f` with x a variable: f neither reads x nor
differentiates, x has no other such equation and the model does not
differentiate x itself (a state: its D(x) is the state derivative, and
D(f) would make index reduction solve f for f's operands).
"""
function _explicitDefinitions(eqs)
  local out = Dict{Any, Any}()
  local seen = Set{Any}()
  local differentiated = Set{Any}()
  for eq in eqs, d in _differentials((eq.lhs, eq.rhs))
    push!(differentiated, Symbolics.unwrap(SymbolicUtils.arguments(d)[1]))
  end
  for eq in eqs
    local x = Symbolics.unwrap(eq.lhs)
    (SymbolicUtils.iscall(x) && SymbolicUtils.issym(SymbolicUtils.operation(x))) || continue
    if x in seen
      delete!(out, x)
      continue
    end
    push!(seen, x)
    x in differentiated && continue
    local f = Symbolics.unwrap(eq.rhs)
    any(v -> _isDifferentialTerm(v) || isequal(v, x), Symbolics.get_variables(f)) && continue
    out[x] = f
  end
  return out
end

#= `ex` with each D(x) of an explicitly defined x replaced by the derivative
   of its definition, recursively; a D(x) inside its own chain (`open`),
   deeper than _MAX_DEFINITION_CHAIN, or whose definition Symbolics cannot
   differentiate, stays. The memo ignores `open`: a result a cycle left less
   expanded is still the derivative. =#
const _MAX_DEFINITION_CHAIN = 32

function _derivativesByDefinitions(ex, definitions, memo, open::Set{Any})
  local subs = Dict{Any, Any}()
  for d in _differentials(ex)
    local x = Symbolics.unwrap(SymbolicUtils.arguments(d)[1])
    local definition::Any = get(definitions, x, nothing)
    (definition !== nothing && !(x in open) && length(open) < _MAX_DEFINITION_CHAIN) || continue
    local dx = get(memo, x, nothing)
    if dx === nothing
      dx = try
        local inner = _expandDerivatives(SymbolicUtils.operation(d)(definition))
        local e = _derivativesByDefinitions(inner, definitions, memo, union(open, Set{Any}([x])))
        _hasExpressionDerivative(e) ? d : e
      catch err
        err isa InterruptException && rethrow()
        d
      end
      memo[x] = dx
    end
    subs[d] = dx
  end
  return isempty(subs) ? ex : Symbolics.substitute(ex, subs)
end

"""
A variable x(t), or a derivative of one (D(D(x))): what MTK differentiates.
"""
function _isDifferentiableUnknown(v)
  SymbolicUtils.iscall(v) || return SymbolicUtils.issym(v)
  local op = SymbolicUtils.operation(v)
  op isa ModelingToolkit.Differential && return _isDifferentiableUnknown(Symbolics.unwrap(SymbolicUtils.arguments(v)[1]))
  return SymbolicUtils.issym(op)
end

"""
build_explicit_observed_function for reads that may hold derivatives (an
event relation `asc = der(Hstat) > 0`, MSL FluxTubes' Tellinen
hysteresis), which it takes only as variables of the system: D(x) of a
differential unknown becomes the right-hand side of its equation, any
other D(x) the derivative variable index reduction made for x (xˍt, an
unknown or observed). A D(x) the system has neither for is left (the
build then fails as before).
"""
function _buildObservedFunction(sys, exprs; kwargs...)
  return ModelingToolkit.build_explicit_observed_function(sys, _derivativesAsSystemTerms(sys, exprs); kwargs...)
end

function _derivativesAsSystemTerms(sys, exprs)
  local ds = _differentials(exprs)
  isempty(ds) && return exprs
  local rhsOf = Dict{Any, Any}()
  for eq in ModelingToolkit.equations(sys)
    local l = Symbolics.unwrap(eq.lhs)
    _isDifferentialTerm(l) && (rhsOf[l] = eq.rhs)
  end
  local byName = Dict{Symbol, Any}()
  for x in ModelingToolkit.unknowns(sys)
    byName[ModelingToolkit.getname(x)] = x
  end
  for eq in ModelingToolkit.observed(sys)
    byName[ModelingToolkit.getname(eq.lhs)] = eq.lhs
  end
  local subs = Dict{Any, Any}()
  for d in ds
    if haskey(rhsOf, d)
      subs[d] = rhsOf[d]
    else
      local term = get(byName, ModelingToolkit.getname(Symbolics.diff2term(d)), nothing)
      term === nothing || (subs[d] = term)
    end
  end
  isempty(subs) && return exprs
  return exprs isa AbstractArray ? Any[Symbolics.substitute(e, subs) for e in exprs] : Symbolics.substitute(exprs, subs)
end

"""
Per-call-site index of the candidate (non-differential) equations, keyed by
the names of the variables each contains (`variableName`). A scan of every
equation for every resolve made initialization quadratic in system size on
large reduced systems and dominated the whole simulate call.
"""
struct AliasEqIndex
  exprs::Vector{Any}
  varCounts::Vector{Int}
  byVar::OrderedDict{String, Vector{Int}}
end

function buildAliasEqIndex(eqs)::AliasEqIndex
  local exprs::Vector{Any} = Vector{Any}(undef, length(eqs))
  local varCounts::Vector{Int} = Vector{Int}(undef, length(eqs))
  local i::Int = 0
  local byVar = OrderedDict{String, Vector{Int}}()
  for eq in eqs
    local lhsV = Symbolics.value(eq.lhs)
    #= Differential equations are dynamics, not algebraic alias candidates. =#
    if _isDifferentialTerm(lhsV)
      continue
    end
    local expr = eq.lhs - eq.rhs
    local vs = Symbolics.get_variables(expr)
    i += 1
    exprs[i] = expr
    varCounts[i] = length(vs)
    for v in vs
      local name::Union{Nothing, String} = variableName(v)
      name === nothing || push!(get!(() -> Int[], byVar, name), i)
    end
  end
  return AliasEqIndex(resize!(exprs, i), resize!(varCounts, i), byVar)
end

"""
    resolveAliasInitialValue(diffState, idx, ivMap)

  Resolve the initial value of a differential state that has no direct Modelica
  start value (typically an MTK-generated derivative variable like `Xˍt`).

  Scans the equations of `idx` that read `diffState` for a linear one whose
  other variables have known values in `ivMap`. Uses symbolic variable analysis
  (`Symbolics.get_variables`, `isequal`, `substitute`).

  Returns the resolved value, or `nothing` if no alias equation was found.
"""
function resolveAliasInitialValue(diffState, idx::AliasEqIndex, ivMap::Dict)
  for i in get(idx.byVar, variableName(diffState), Int[])
    #= Rational{Int} arithmetic inside substitute/simplify can overflow the
       denominator to 0 (DivideError) on pathological candidates; skip them. So is
       one whose start values give a power of a negative number (`(a - b)^0.3`, a
       DomainError where the substitution evaluates it). =#
    local resolved = try
      _resolveAliasFromExpr(diffState, idx.exprs[i], idx.varCounts[i], ivMap)
    catch e
      e isa Union{DivideError, OverflowError, InexactError, DomainError} || rethrow()
      nothing
    end
    resolved === nothing || return resolved
  end
  return nothing
end

"""
Whether a symbolic expression has more than `cap` nodes, counted as a tree
(shared subexpressions count each time); stops at the cap.
"""
function _exprLargerThan(@nospecialize(ex), cap::Int)::Bool
  local n = 0
  local stack = Any[Symbolics.unwrap(ex)]
  while !isempty(stack)
    local e = pop!(stack)
    n += 1
    n > cap && return true
    SymbolicUtils.iscall(e) && append!(stack, SymbolicUtils.arguments(e))
  end
  return false
end

"""
The branch that a condition without variables selects, for an `ifelse` call; `nothing` for anything else, and for
a condition that has no value (`sqrt` of a negative number: the `ifelse` stays).
"""
function _constantBranch(@nospecialize(ex))
  (SymbolicUtils.iscall(ex) && SymbolicUtils.operation(ex) === ifelse) || return nothing
  local args = SymbolicUtils.arguments(ex)
  isempty(Symbolics.get_variables(args[1])) || return nothing
  local condition = try
    SymbolicUtils.unwrap_const(SymbolicUtils.evaluate(args[1]))
  catch e
    e isa DomainError || rethrow()
    nothing
  end
  condition isa Bool || return nothing
  return condition ? args[2] : args[3]
end

"""
`ex` with every `ifelse` whose condition holds no variable (a pre-evaluated `ifCond` flag, a comparison of known
values) replaced by the branch the condition selects. The condition is evaluated as a number
(`SymbolicUtils.evaluate`); nothing else is rewritten, and `simplify` is not called.
"""
function _takeConstantBranches(@nospecialize(ex))
  return SymbolicUtils.Rewriters.Postwalk(SymbolicUtils.Rewriters.PassThrough(_constantBranch))(ex)
end

function _resolveAliasFromExpr(diffState, @nospecialize(expr), varCount::Int, ivMap::Dict)
  local exprSub = Symbolics.substitute(expr, ivMap)
  #= Fast path: plain substitution. =#
  local intercept = Symbolics.value(Symbolics.substitute(exprSub, Dict(diffState => 0)))
  local sumOnePoint = Symbolics.value(Symbolics.substitute(exprSub, Dict(diffState => 1)))
  if !(intercept isa Number && sumOnePoint isa Number)
    #= Slow path only when free vars remain. Capped to small equations: an alias equation never has many
       variables. Its size is capped too: in a system with few unknowns every equation has few variables, but
       with the observed variables substituted (full_equations) an equation can be huge, and simplify then runs
       out of memory (the V6 cylinder rig: 8 unknowns). =#
    varCount <= 8 || return nothing
    _exprLargerThan(exprSub, 200) && return nothing
    #= A constant-condition `ifelse` is replaced by its taken branch, so the branch that is not taken does not
       keep spurious free variables that would block the resolution. =#
    local exprS = _takeConstantBranches(exprSub)
    #= A variable other than the state left: the equation gives the state no number (a + b*x has numeric a and
       a + b only when neither holds a variable). Decided before any `simplify`: on a quotient of sums of
       exponentials that keeps variables, SymbolicUtils' polynomial gcd throws a BoundsError for some orders of
       the terms (MSL HysteresisModelComparison's Everett function, aliasInitialValueTests.jl; the order differs
       between processes and platforms). =#
    any(v -> !isequal(v, diffState), Symbolics.get_variables(exprS)) && return nothing
    #= Only the state is left: with a number for it `simplify` folds what the substitution leaves (a condition
       on the state, `sqrt(0)`). =#
    intercept = Symbolics.value(Symbolics.simplify(Symbolics.substitute(exprS, Dict(diffState => 0))))
    sumOnePoint = Symbolics.value(Symbolics.simplify(Symbolics.substitute(exprS, Dict(diffState => 1))))
  end
  if !(intercept isa Number && sumOnePoint isa Number)
    return nothing
  end
  #= Convert to Float64 before arithmetic: pure Rational{Int} subtraction here
     can overflow the denominator product to 0 and throw DivideError. =#
  local interceptF = Float64(intercept)
  local sumOnePointF = Float64(sumOnePoint)
  local slope = sumOnePointF - interceptF
  if !iszero(slope)
    return -interceptF / slope
  end
  return nothing
end

"`resolveAliasInitialValue` over the equations `fullEqs` (their index built here)."
function resolveAliasInitialValue(diffState, fullEqs, ivMap::Dict)
  return resolveAliasInitialValue(diffState, buildAliasEqIndex(fullEqs), ivMap)
end

#= Sidecar from splitInitialValues to the DirectRHS init solve: which initial
   values are user/Modelica constraints (pinnable) as opposed to propagated
   seeds. Keyed by system NAME: the system object is rebound between the
   record and lookup sites (guess merging via @set!), so identity keys miss. =#
const _EXPLICIT_PINNED_INITIAL_VALUE_KEYS = Dict{Symbol, OrderedSet{String}}()

function _pinnedSidecarKey(reducedSystem)::Symbol
  return nameof(reducedSystem)
end

function explicitPinnedInitialValueKeys(reducedSystem, hardInitialValues)::OrderedSet{String}
  return get(() -> _variableNames(first(p) for p in hardInitialValues),
             _EXPLICIT_PINNED_INITIAL_VALUE_KEYS, _pinnedSidecarKey(reducedSystem))
end

"The names (`variableName`) of the variables among `xs` into `out`, in order; anything else (a derivative, a number) has none."
function _addVariableNames!(out::OrderedSet{String}, xs)::OrderedSet{String}
  for x in xs
    local name::Union{Nothing, String} = variableName(x)
    name === nothing || push!(out, name)
  end
  return out
end

"""
Names (`variableName`) of variables that appear in an algebraic (non-differential)
equation of `sys`, including observed equations: structural_simplify moves
eliminated algebraic constraints to observed, so a state coupled only through
them is still algebraically coupled. A differential equation `D(x) ~ rhs` is
skipped: the state `x`'s initial condition is free unless it is also
constrained by an algebraic equation. Used by splitInitialValues to decide
which non-fixed starts are safe to keep as hard u0 (uncoupled states) vs must
be relaxed to guesses (algebraically coupled states).
"""
function _algebraicCoupledVarStrs(sys)::OrderedSet{String}
  local out = OrderedSet{String}()
  local eqs = equations(sys)
  for eq in eqs
    local lhs = Symbolics.value(eq.lhs)
    _isDifferentialTerm(lhs) && continue
    _addVariableNames!(out, Symbolics.get_variables(eq.lhs))
    _addVariableNames!(out, Symbolics.get_variables(eq.rhs))
  end
  local obsEqs = observed(sys)
  for eq in obsEqs
    #= An observed lhs is the eliminated variable itself; only the rhs couples. =#
    _addVariableNames!(out, Symbolics.get_variables(eq.rhs))
  end
  return out
end

#= Names (`variableName`) of the variables initialization equations determine:
   the left-hand side of each, and x for every derivative D(x) in them. The
   arguments of other right-hand sides (e.g. positions passed to a branch
   selection function) are only read. =#
"""
The left sides of the initialization equations that fix a value (a literal
or parameter right side). A signal-valued one (its rhs references a
time-dependent variable, unknown or observed) determines its lhs through
the init solve's residual rows; marking the lhs fixed would hold it at a
stale numeric guess that fights the very equation it encodes. A right side of
constant parameters and time only stays pinnable: one that reads a variable of
time (a call `x(t)`: an unknown, or a parameter MTK made of a discrete, `d(t)`)
does not.
"""
function _fixedTrueLhsStrs(initEqs)::OrderedSet{String}
  local out::OrderedSet{String} = OrderedSet{String}()
  for eq in initEqs
    local rhsVars = Symbolics.get_variables(eq.rhs)
    any(v -> SymbolicUtils.iscall(Symbolics.unwrap(v)), rhsVars) && continue
    local name::Union{Nothing, String} = variableName(eq.lhs)
    name === nothing || push!(out, name)
  end
  return out
end

"""
With `reads`, the variables a right side reads too: an initialization
equation determines them as much as its left side (`der(v) = x - 1` fixes
x; pinned at its start, the init solve moved the fixed v instead).
"""
function _initializationVarStrs(initEqs; reads::Bool = false)::OrderedSet{String}
  local out::OrderedSet{String} = OrderedSet{String}()
  for eq in initEqs
    _initializationVarStrs!(out, eq.lhs, true, reads)
    _initializationVarStrs!(out, eq.rhs, false, reads)
  end
  return out
end

"`_initializationVarStrs` of the side `ex` of an equation (`isLhs0`: the left side) onto `out`."
function _initializationVarStrs!(out::OrderedSet{String}, @nospecialize(ex), isLhs0::Bool, reads::Bool)::Nothing
  local isLhs::Bool = isLhs0 || reads
  local v = Symbolics.unwrap(ex)
  if !SymbolicUtils.iscall(v)
    #= a parameter, time or a constant (no name) =#
    local name::Union{Nothing, String} = variableName(v)
    isLhs && name !== nothing && push!(out, name)
    return nothing
  end
  local op = SymbolicUtils.operation(v)
  if op isa ModelingToolkit.Differential
    #= D(x), or D(expr): an observed variable the backend replaced by its
       definition; every variable in it. =#
    for a in SymbolicUtils.arguments(v)
      _addVariableNames!(out, Symbolics.get_variables(a))
    end
    return nothing
  end
  #= x(t) is a call of x on t: a variable, not an expression. =#
  if SymbolicUtils.issym(op)
    isLhs && push!(out, variableName(v))
    return nothing
  end
  #= An expression on the left (`x + y = 1`) determines every variable in it. =#
  for a in SymbolicUtils.arguments(v)
    _initializationVarStrs!(out, a, isLhs, reads)
  end
  return nothing
end

"""
    mergeSoftGuesses(reducedSystem, pairs; force = false)

Seed guesses for reduced unknowns: `pairs` of a variable's name (SimCode's, a String or a Symbol: the if-equations'
relay guesses, the trusted t0 values, the propagated guesses) and its value, matched to the unknowns by name
(`variableName`); overrides only absent or default-0.0 entries, every entry with `force`.
"""
function mergeSoftGuesses(reducedSystem, pairs::AbstractVector; force::Bool = false)
  isempty(pairs) && return reducedSystem
  local unkByStr = Dict{String, Any}()
  for u in unknowns(reducedSystem)
    unkByStr[variableName(u)] = u
  end
  local gs = Dict{Any, Any}(ModelingToolkit.guesses(reducedSystem))
  #= the guesses' keys by name, once (not a scan of the guesses per pair): a name of one key reads its value; a name
     of several is scanned as before (the first in the Dict's order, which an insertion may change) =#
  local keysByName = Dict{String, Vector{Any}}()
  for k in keys(gs)
    local kn = variableName(k)
    kn === nothing || push!(get!(() -> Any[], keysByName, kn), k)
  end
  local changed = false
  for p in pairs
    local nm::String = String(first(p)::Union{Symbol, AbstractString})
    local unk::Any = get(unkByStr, nm, nothing)
    unk === nothing && continue
    local named::Vector{Any} = get(keysByName, nm, Any[])
    local cur = nothing
    if length(named) == 1
      cur = gs[only(named)]
    elseif length(named) > 1
      for (k, v) in gs
        if variableName(k) == nm
          cur = v
          break
        end
      end
    end
    #= guesses values may be Num-wrapped; unwrap before the default-0.0 test =#
    local curv = cur === nothing ? nothing : Symbolics.value(cur)
    if force || curv === nothing || (curv isa Number && iszero(curv))
      foreach(k -> delete!(gs, k), named)
      gs[unk] = last(p)
      keysByName[nm] = Any[unk]
      changed = true
    end
  end
  changed || return reducedSystem
  @set! reducedSystem.guesses = gs
  return reducedSystem
end

"""
    splitInitialValues(reducedSystem, finalInitialValues)

  Split initial values into hard constraints and soft guesses based on the mass matrix.
  Differential states (mass matrix diagonal != 0) get hard u0 values.
  Algebraic states (mass matrix diagonal == 0) become guesses to avoid
  overdetermining the initialization system.
  For pure ODE systems (identity mass matrix), all values stay hard.

  Returns `(system, hardInitialValues)` where system may have updated guesses.
"""
function splitInitialValues(reducedSystem,
                            finalInitialValues::Vector{<:Pair{Symbolics.Num}},
                            allInitialValues::Vector{<:Pair},
                            pars::AbstractDict = Dict{Any, Any}())
  return splitInitialValues(reducedSystem,
                            Pair{Any, Any}[p for p in finalInitialValues],
                            Pair{Any, Any}[p for p in allInitialValues],
                            pars)
end

function splitInitialValues(reducedSystem, finalInitialValues::AbstractVector,
                            ::AbstractVector = Pair[],
                            pars::AbstractDict = Dict{Any, Any}())
  local massMatrix = ModelingToolkit.calculate_massmatrix(reducedSystem)
  local reducedUnks = unknowns(reducedSystem)
  #= Identity mass matrix means pure ODE: all states are differential =#
  if massMatrix isa LinearAlgebra.UniformScaling
    @debug "[MTK GEN: init] ODEProblem: pure ODE (identity mass matrix), $(length(finalInitialValues)) hard u0, $(length(reducedUnks)) unknowns"
    #= The starts stay u0; as pins (the init solve's fixed values, where it
       runs: _hasSolvedInitializationRows) only the fixed ones, as in a DAE.
       A non-fixed start an initialization equation determines was pinned:
       the init solve then freed every variable and moved the fixed ones
       (`x = 2y + 1` with y fixed at 2: y = 0, OpenModelica 2). =#
    local pinnedKeys::OrderedSet{String} = _variableNames(first(p) for p in finalInitialValues)
    local odeInitEqs = ModelingToolkit.initialization_equations(reducedSystem)
    if !isempty(odeInitEqs)
      local fixedLhs = _fixedTrueLhsStrs(odeInitEqs)
      local initCoupled = _initializationVarStrs(odeInitEqs; reads = true)
      filter!(k -> k in fixedLhs || !(k in initCoupled), pinnedKeys)
    end
    _EXPLICIT_PINNED_INITIAL_VALUE_KEYS[_pinnedSidecarKey(reducedSystem)] = pinnedKeys
    return (reducedSystem, finalInitialValues)
  end
  #= DAE system: classify states by mass matrix diagonal =#
  @BACKEND_LOGGING @debug "[splitIV] finalInitialValues keys:" [string(p.first) for p in finalInitialValues]
  @BACKEND_LOGGING @debug "[splitIV] reducedUnks:" [string(u) for u in reducedUnks]
  local diffStateSet = OrderedSet{Any}()
  local diffStateStrSet = OrderedSet{String}()
  for i in 1:min(size(massMatrix, 1), length(reducedUnks))
    if massMatrix[i, i] != 0
      push!(diffStateSet, reducedUnks[i])
      push!(diffStateStrSet, variableName(reducedUnks[i]))
    end
  end
  #= By name (`variableName`): finalInitialValues keys are Num-wrapped while
     diffStateSet contains unwrapped BasicSymbolic values. =#
  local isHard::Vector{Bool} = Bool[variableName(pair.first) in diffStateStrSet for pair in finalInitialValues]
  local hardInitialValues = Pair{Any, Any}[pair for (pair, hard) in zip(finalInitialValues, isHard) if hard]
  local softInitialValues = Pair{Any, Any}[pair for (pair, hard) in zip(finalInitialValues, isHard) if !hard]
  #= When a DAE has only algebraic vars with explicit starts and no differential
     state has one, pin the algebraic starts as hard u0. MTK's DAE initializer
     then has a well-determined system (algebraic-pin + residuals) and converges
     to the correct root for differential states (e.g. Pendulum: x,y pinned at 10
     forces phi = 3π/4 via x=L*sin(phi), y=-L*cos(phi)). Soft guesses alone are
     insufficient because the NLS minimises motion from the guess and moves x,y
     instead of phi, collapsing to phi=0 and x=0,y=-L.

     Skip when the System carries non-empty `initialization_eqs`: those
     constraints define the IC, and pinning every default-0 algebraic IV as
     hard u0 over-constrains the init problem so MTK silently picks a
     trivial-zero root and violates the user's `start = N`. =#
  local initEqs = ModelingToolkit.initialization_equations(reducedSystem)
  local hasInitConstraints = !isempty(initEqs)
  if isempty(hardInitialValues) && !isempty(softInitialValues) && !hasInitConstraints
    @debug "[MTK GEN: init] No differential states have explicit IVs; pinning $(length(softInitialValues)) algebraic IVs as hard u0 so DAE init can solve for diff states"
    hardInitialValues = softInitialValues
    softInitialValues = Pair{Any, Any}[]
  end
  #= Promote `lhs ~ literal` init_eqs to hard u0 entries when `lhs` is a
     reduced unknown. MTK's init solver treats `initialization_eqs` as
     least-squares residuals, so a single `Inertia_w ~ 10` can be sacrificed
     against many algebraic residuals minimised toward zero. =#
  #= Build the set of variables that have an explicit fixed=true init constraint.
     Modelica spec: only `fixed=true` variables get hard initial conditions; vars
     with explicit `start` but `fixed=false` are guesses for the init solver.
     OMBackend's getFixedStartConstraintsMTK emits one init eq per fixed=true var,
     so reading initialization_equations(reducedSystem) gives us the authoritative
     fixed=true set. Vars whose start landed in finalInitialValues but whose lhs
     is not in this set are non-fixed defaults — relax them to guesses so the
     algebraic constraints can solve consistently with the user's hard pins. =#
  local fixedTrueLhsSet = _fixedTrueLhsStrs(initEqs)
  if hasInitConstraints
    local hardKeyStrSet::OrderedSet{String} = _variableNames(first(p) for p in hardInitialValues)
    local reducedUnkStrSet::OrderedSet{String} = _variableNames(reducedUnks)
    local promoted::OrderedSet{String} = OrderedSet{String}()
    for eq in initEqs
      local rhsVal = Symbolics.value(eq.rhs)
      rhsVal isa Number || continue
      local lhsStr::Union{Nothing, String} = variableName(eq.lhs)
      lhsStr in reducedUnkStrSet || continue
      lhsStr in hardKeyStrSet && continue
      push!(hardInitialValues, eq.lhs => Float64(rhsVal))
      push!(hardKeyStrSet, lhsStr)
      push!(promoted, lhsStr)
    end
    if !isempty(promoted)
      softInitialValues = filter(p -> !(variableName(p.first) in promoted), softInitialValues)
      @debug "[MTK GEN: init] Promoted $(length(promoted)) initialization_eqs literal constraints to hard u0"
    end
    #= Demote hard u0 entries that came from `fixed=false` defaults.
       Modelica spec: only `fixed=true` vars get hard initial conditions; vars
       with explicit `start` but `fixed=false` are guesses for the init solver.
       Without this demote, e.g. m1.s(start=0) without fixed=true would over-pin
       the DAE system and force algebraic vars (sd1.s_rel) to satisfy the
       residual at the wrong value.

       BUT only demote a non-fixed differential state that is actually COUPLED to an
       algebraic constraint (appears in some non-differential equation). A differential
       state whose IC is genuinely free — it occurs only as `D(x)` in its own equation,
       never in an algebraic constraint — cannot over-pin anything, so its start must
       remain a hard u0; demoting it to a soft guess that the DAE initializer then
       fails to honour drops the user's start (e.g. an event-held discrete's consumer
       state landing at 0 instead of its start). =#
    local _algCoupled = _algebraicCoupledVarStrs(reducedSystem)
    #= Likewise a state an initialization equation determines (its left-hand
       side, or x in D(x)): `der(x) = 0` (steady state, MSL filters) fixes x
       through its differential equation, and pinning x at its start as well
       over-determines the initialization (the init solve then frees every
       variable and moves the fixed=true ones; the MSL EngineV6's crank). =#
    local _initCoupled = _initializationVarStrs(initEqs; reads = true)
    local demoted::Vector{Pair{Any, Any}} = filter(p -> (local name::Union{Nothing, String} = variableName(p.first);
                                 !(name in fixedTrueLhsSet) && (name in _algCoupled || name in _initCoupled)),
                           hardInitialValues)
    if !isempty(demoted)
      local _demotedKeys::OrderedSet{String} = _variableNames(first(p) for p in demoted)
      hardInitialValues = filter(p -> !(variableName(p.first) in _demotedKeys), hardInitialValues)
      append!(softInitialValues, demoted)
      @debug "[MTK GEN: init] Demoted $(length(demoted)) non-fixed algebraic-coupled hard u0 entries to guesses (start without fixed=true)"
    end
  end
  #= Pin only user/Modelica constraints (fixed=true starts, promoted literal
     initialization equations, and the deliberate algebraic-start special case).
     Alias-propagated values and MTK derivative defaults added below are seeds,
     not constraints; DirectRHS uses this sidecar to keep them adjustable. =#
  local explicitPinnedKeyStrSet::OrderedSet{String} = _variableNames(first(p) for p in hardInitialValues)
  if !isempty(softInitialValues)
    #= Drop pairs whose key unwrapped to a numeric constant. This happens when
       the keyed variable was eliminated by `structural_simplify` so its module
       symbol resolved to a constant Num at start-equation eval time. Feeding
       such a `Num(0.0) => ...` to `guesses` later crashes `AtomicArrayDict`
       conversion because the key cannot be a non-symbolic value. =#
    local sanitisedSoft = filter(softInitialValues) do p
      local k = Symbolics.value(p.first)
      !(k isa Number)
    end
    if length(sanitisedSoft) != length(softInitialValues)
      @debug "[MTK GEN: init] dropped $(length(softInitialValues) - length(sanitisedSoft)) soft IVs whose keys folded to numeric constants (eliminated by structural_simplify)"
    end
    if !isempty(sanitisedSoft)
      local currentGuesses = ModelingToolkit.guesses(reducedSystem)
      local newGuesses = merge(currentGuesses, Dict(sanitisedSoft))
      @set! reducedSystem.guesses = newGuesses
    end
  end
  #= Ensure all differential states have hard initial values.
     MTK's order-lowering creates derivative variables (e.g. Inertia_phiˍt for
     der(Inertia_phi)) that have no Modelica start value.
     Use resolveAliasInitialValue to find alias equations in the reduced system.
     The allIVMap includes both reduced-system unknowns AND pre-simplification
     variables (allInitialValues) so we can resolve aliases to variables that
     were eliminated by structural_simplify. =#
  #= The hard IVs by name: their keys are Num-wrapped (finalInitialValues),
     reducedUnks/diffStateSet BasicSymbolic. =#
  local hardSymStrSet::OrderedSet{String} = _variableNames(first(iv) for iv in hardInitialValues)
  local mtkDerivatives::Set{Any} = mtkDerivativeVariables(reducedSystem)
  #= Only the hard starts feed the alias resolver (set in each round of the propagation
     below). `allInitialValues` carries default 0.0 entries for non-explicit vars;
     substituting those lets a trivial-zero alias win over a non-zero user-explicit one. =#
  local explicitIVMap::Dict{Any, Any} = Dict{Any, Any}()
  local fullEqs = ModelingToolkit.full_equations(reducedSystem)
  local aliasIdx = buildAliasEqIndex(fullEqs)
  #= Propagate hard u0 entries through algebraic alias chains in the reduced
     system. Iterates to a fixed point so multi-step chains resolve, and
     covers MTK-generated derivative-suffix vars regardless of mass-matrix
     classification (Engine1a's `Inertia_phiˍt` is the differential state but
     `Inertia_w` is its algebraic alias; promoting `Inertia_w ~ 10` to hard u0
     lets us propagate to `Inertia_phiˍt` via the alias). =#
  # resolver consults hard u0 only; soft default-zero entries would let
  # the wrong alias chain match first
  local progressed = true
  while progressed
    progressed = false
    explicitIVMap = Dict{Any, Any}(iv.first => iv.second for iv in hardInitialValues)
    for unk in reducedUnks
      local unkStr::Union{Nothing, String} = variableName(unk)
      unkStr in hardSymStrSet && continue
      Symbolics.unwrap(unk) in mtkDerivatives || continue
      #= explicitIVMap holds hard IVs only, whose names are all in hardSymStrSet and so not unkStr: nothing to filter
         (the resolver only reads it); a nameless unknown filtered as before =#
      local ivMapForResolve::Dict{Any, Any} =
        unkStr === nothing ? filter(p -> variableName(p.first) != unkStr, explicitIVMap) : explicitIVMap
      local resolved = resolveAliasInitialValue(unk, aliasIdx, ivMapForResolve)
      resolved === nothing && continue
      push!(hardInitialValues, unk => Float64(resolved))
      push!(hardSymStrSet, unkStr)
      progressed = true
      @debug "[MTK GEN: init] Resolved $(unk) to $(resolved) via equation alias"
    end
  end
  local _defaulted0Starts = String[]
  #= A start demoted to a guess above is an explicit start: the 0.0 default
     below must not replace it (a capacitor's vc(start = 10) went to 0). =#
  local softSymStrSet::OrderedSet{String} = _variableNames(first(p) for p in softInitialValues)
  for diffState in diffStateSet
    local diffStateStr::Union{Nothing, String} = variableName(diffState)
    if !(diffStateStr in hardSymStrSet) && !(diffStateStr in softSymStrSet)
      #= Only attempt alias resolution for MTK-generated derivative variables
         (e.g. Inertia_phiˍt; `mtkDerivativeVariables`), which have no Modelica
         start value.
         For regular Modelica variables without explicit start values, do NOT add
         a hard u0 entry. Let MTK's initialization solver infer their values from
         algebraic constraints and guesses (e.g. phi inferred from x,y via
         x = L*sin(phi)). Adding hard 0.0 would override this inference. =#
      if Symbolics.unwrap(diffState) in mtkDerivatives
        #= as above: diffStateStr is not in hardSymStrSet, which holds every name of explicitIVMap =#
        local ivMapForResolve::Dict{Any, Any} =
          diffStateStr === nothing ? filter(p -> variableName(p.first) != diffStateStr, explicitIVMap) : explicitIVMap
        local resolved = resolveAliasInitialValue(diffState, aliasIdx, ivMapForResolve)
        local finalVal = something(resolved, 0.0)
        push!(hardInitialValues, diffState => finalVal)
        if resolved !== nothing
          @debug "[MTK GEN: init] Resolved differential state $(diffState) to $(finalVal) via equation alias"
        else
          @debug "[MTK GEN: init] Defaulted MTK derivative $(diffState) to 0.0 (no alias equation found)"
        end
      else
        #= Provide 0.0 as a guess (not hard) for Modelica variables without explicit start.
           This gives MTK an initial iterate. If algebraic constraints determine the
           value, MTK can override the guess during initialization. =#
        push!(softInitialValues, diffState => 0.0)
        push!(_defaulted0Starts, diffStateStr)
        local currentGuesses2 = ModelingToolkit.guesses(reducedSystem)
        local newGuesses2 = merge(currentGuesses2, Dict(diffState => 0.0))
        @set! reducedSystem.guesses = newGuesses2
        @debug "[MTK GEN: init] Providing default 0.0 guess for differential state $(diffState) (no explicit start value)"
      end
    end
  end
  #= Final sweep: ensure every reduced unknown has at least a guess.
     The loop above only covers differential states (non-zero mass matrix diagonal).
     Algebraic unknowns that were omitted from finalInitialValues (because
     skipDefaultStarts was true) and are not in diffStateSet fall through with
     nothing. MTK requires every unknown to have either a hard u0 or a guess. =#
  #= Final sweep: ensure every reduced unknown has at least a guess.
     Even when the initialization problem is built, some unknowns may still lack
     coverage. The sweep provides 0.0 guesses as a safety net. =#
  local hardSymStrSetFinal::OrderedSet{String} = _variableNames(first(iv) for iv in hardInitialValues)
  local currentGuessKeysFinal::OrderedSet{String} = _variableNames(keys(ModelingToolkit.guesses(reducedSystem)))
  local missingUnks = filter(reducedUnks) do unk
    local s::Union{Nothing, String} = variableName(unk)
    !(s in hardSymStrSetFinal) && !(s in currentGuessKeysFinal)
  end
  if !isempty(missingUnks)
    local fallbackGuesses = Dict{Any, Any}(unk => 0.0 for unk in missingUnks)
    local currentGuesses3 = ModelingToolkit.guesses(reducedSystem)
    @set! reducedSystem.guesses = merge(currentGuesses3, fallbackGuesses)
    append!(_defaulted0Starts, [variableName(u) for u in missingUnks])
    @debug "[MTK GEN: init] Providing default 0.0 guesses for $(length(missingUnks)) uncovered unknowns: $(join([variableName(u) for u in missingUnks], ", "))"
  end
  local totalGuesses = length(softInitialValues) + length(missingUnks)
  @debug "[MTK GEN: init] ODEProblem: DAE, $(length(hardInitialValues)) hard u0 (differential), $(totalGuesses) as guesses (algebraic), $(length(reducedUnks)) unknowns ($(length(diffStateSet)) differential)"
  if OMBackend.WARN_MISSING_START_VALUES[] && !isempty(_defaulted0Starts)
    local _u = sort!(unique(_defaulted0Starts))
    local _shown = _u[1:min(end, 30)]
    @warn "[MTK GEN: init] Defaulted $(length(_u)) unknown(s) to a 0.0 start/guess (no explicit start). A wrong 0.0 here can make the DAE-init residual NaN: " *
          join(_shown, ", ") * (length(_u) > 30 ? ", ... (+$(length(_u) - 30) more)" : "")
  end
  #= Propagate non-zero initial guesses. A unknown that defaulted to a 0.0 guess
     (no explicit start) whose true init value is set by the equations (e.g. a
     pump speed driven by a source's offset) makes the DAE-init residual NaN via
     downstream divisions. Seed with parameters + t0 + hard u0, then resolve the
     0.0-guessed unknowns from their defining equations in fixed-point order; a
     target resolves only when every other variable in some equation is already
     known, so the chain (ramp output -> speed -> flow) resolves correctly and
     coupled/nonlinear equations are skipped until their operands are known.
     mergeSoftGuesses overrides only 0.0 guesses, so non-zero results replace the
     bad defaults while genuine 0.0 starts are untouched. =#
  if !isempty(pars)
    local _eqsR = vcat(ModelingToolkit.equations(reducedSystem), ModelingToolkit.observed(reducedSystem))
    local _idxR = buildAliasEqIndex(_eqsR)
    local _seed = Dict{Any, Any}(ModelingToolkit.get_iv(reducedSystem) => 0.0)
    for (k, v) in pars; _seed[k] = v; end
    for p in hardInitialValues; _seed[p.first] = p.second; end
    local _targets = Any[k for (k, v) in ModelingToolkit.guesses(reducedSystem)
                         if (Symbolics.value(v) isa Number && iszero(Symbolics.value(v)))]
    local _resolved = Dict{Any, Float64}()
    for _ in 1:6
      local _progress = false
      #= the seed and what is resolved so far, kept so as each target is tried (a copy per target was quadratic in the
         unknowns): its own value left out while it is resolved =#
      local _ivm = Dict{Any, Any}(_seed)
      for (k, v) in _resolved; _ivm[k] = v; end
      for X in _targets
        haskey(_resolved, X) && continue
        local _had::Bool = haskey(_ivm, X)
        local _was::Any = _had ? _ivm[X] : nothing
        delete!(_ivm, X)
        local _rv = resolveAliasInitialValue(X, _idxR, _ivm)
        if _rv !== nothing && isfinite(_rv)
          _resolved[X] = _rv; _progress = true
          _ivm[X] = _rv
        elseif _had
          _ivm[X] = _was
        end
      end
      _progress || break
    end
    if !isempty(_resolved)
      reducedSystem = mergeSoftGuesses(reducedSystem, Pair{Any, Any}[variableName(k) => v for (k, v) in _resolved
                                                                    if variableName(k) !== nothing])
      @info "[MTK GEN: init] PROPAGATED $(length(_resolved)) init guesses: " *
            join([string(variableName(k), "=", round(v; digits=4)) for (k, v) in _resolved], ", ")
    else
      @info "[MTK GEN: init] propagation resolved nothing (targets=$(length(_targets)), pars=$(length(pars)))"
    end
  end
  _EXPLICIT_PINNED_INITIAL_VALUE_KEYS[_pinnedSidecarKey(reducedSystem)] = explicitPinnedKeyStrSet
  return (reducedSystem, hardInitialValues)
end

"""
    isPureODESystem(reducedSystem) -> Bool

Return `true` when `reducedSystem`'s mass matrix is the identity (pure ODE),
`false` when it is a singular DAE mass matrix. Callable from generated code
that does not import LinearAlgebra directly.
"""
function isPureODESystem(reducedSystem)
  local mm = ModelingToolkit.calculate_massmatrix(reducedSystem)
  return mm isa LinearAlgebra.UniformScaling
end

"""
    buildDefaultGuesses(reducedSystem, finalInitialValues, allInitialValues)

Build a Dict of default guesses for all reduced unknowns that are NOT already
covered by `finalInitialValues` (hard u0). The init solver uses guesses as
fallback iterates without adding equations, so this does not overdetermine
the system. Values are taken from `allInitialValues` when available, otherwise
defaulted to 0.0.
"""
function buildDefaultGuesses(reducedSystem, finalInitialValues, allInitialValues)
  local reducedUnks = ModelingToolkit.unknowns(reducedSystem)
  local hardKeys::OrderedSet{String} = _variableNames(first(iv) for iv in finalInitialValues)
  local allIVMap::Dict{String, Any} = Dict{String, Any}()
  for iv in allInitialValues
    local name::Union{Nothing, String} = variableName(first(iv))
    name === nothing || (allIVMap[name] = last(iv))
  end
  local guessDict = Dict{Any, Any}()
  for unk in reducedUnks
    local unkStr::Union{Nothing, String} = variableName(unk)
    if !(unkStr in hardKeys)
      guessDict[unk] = get(allIVMap, unkStr, 0.0)
    end
  end
  if !isempty(guessDict)
    @debug "[MTK GEN: init] buildDefaultGuesses: $(length(guessDict)) guesses for unknowns not in u0"
  end
  return guessDict
end

"""
    injectObservedEquations(sys, observedEqs)

Append `observedEqs` to the observed equations of a completed system, one per
left-hand side variable (by `variableName`; the first of `observedEqs`, none for
a variable the system observes already). Used to inject observed equations
AFTER structural_simplify so they do not interfere with AffectSystem tearing
during callback compilation.

Updates the full parent chain so that MTK's getproperty delegation
(which walks parents until it finds a root) can resolve the new variables.
Both `observed` and `var_to_name` are updated at every level.
"""
function injectObservedEquations(sys, observedEqs::Vector)
  local existingObs = ModelingToolkit.get_observed(sys)
  local seenLHS = OrderedSet{String}()
  for eq in existingObs
    push!(seenLHS, variableName(eq.lhs))
  end
  local newEqs = Symbolics.Equation[]
  for eq in observedEqs
    local lhsKey::Union{Nothing, String} = variableName(eq.lhs)
    if !(lhsKey in seenLHS)
      push!(seenLHS, lhsKey)
      push!(newEqs, eq)
    end
  end
  if isempty(newEqs)
    return sys
  end
  @debug "[MTK GEN: observed] injectObservedEquations: existing=$(length(existingObs)), new=$(length(newEqs))"
  local allObs = vcat(existingObs, newEqs)
  #= Collect the full parent chain: [sys, parent, grandparent, ...] =#
  local chain = [sys]
  local cur = sys
  while true
    local p = ModelingToolkit.get_parent(cur)
    if p === nothing
      break
    end
    push!(chain, p)
    cur = p
  end
  #= Update from the deepest (root) back to sys.
     Each level gets updated observed, var_to_name, and parent pointer. =#
  local updated = nothing
  for i in length(chain):-1:1
    local node = chain[i]
    node = Setfield.set(node, Setfield.PropertyLens{:observed}(), allObs)
    #= Add new observed LHS variables to var_to_name for getproperty lookup =#
    local vtn = copy(ModelingToolkit.get_var_to_name(node))
    for eq in newEqs
      local lhsUW = Symbolics.unwrap(eq.lhs)
      local varName = SymbolicUtils.hasmetadata(lhsUW, Symbolics.VariableSource) ?
        SymbolicUtils.getmetadata(lhsUW, Symbolics.VariableSource)[2] : nothing
      if varName !== nothing
        vtn[varName] = lhsUW
      end
    end
    node = Setfield.set(node, Setfield.PropertyLens{:var_to_name}(), vtn)
    if updated !== nothing
      node = Setfield.set(node, Setfield.PropertyLens{:parent}(), updated)
    end
    updated = node
  end
  if updated !== nothing && hasfield(typeof(updated), :index_cache) &&
     ModelingToolkit.get_index_cache(updated) !== nothing
    try
      local _icFresh = ModelingToolkit.IndexCache(updated)
      updated = Setfield.set(updated, Setfield.PropertyLens{:index_cache}(), _icFresh)
    catch _err
      #= The index_cache rebuild is skipped. =#
      OMBackend._fallback(_err, :observedIndexCache)
    end
  end
  return updated
end

"""
StateSelect.prefer / avoid lower to soft (|priority| <= 2) VariableStatePriority
hints. They are advisory; StateSelect.always / never (|priority| = 10) are hard.
When a soft hint forces MTK index reduction into a structurally singular reduced
system, neutralizing it to the default (0) lets MTK pick a feasible state set.
Returns the count of neutralized unknowns and a freshly-constructed System that
carries the neutralized unknowns. The state priority that MTK honours is read
from the unknowns vector passed to the constructor, so the system must be rebuilt
through `System(...)` (mutating the field via `@set`/`substitute` is a no-op:
`setmetadata` leaves variables `isequal`, so MTK keeps the original priority).
"""
function neutralizeSoftStatePriority(sys::ModelingToolkit.AbstractSystem)
  #= a Ref: a counter the closure increments is boxed =#
  local n::Base.RefValue{Int} = Base.RefValue{Int}(0)
  local newUnknowns = map(ModelingToolkit.get_unknowns(sys)) do u
    local uv = Symbolics.unwrap(u)
    local p = SymbolicUtils.getmetadata(uv, ModelingToolkit.VariableStatePriority, nothing)
    if p !== nothing && abs(p) <= 2
      n[] += 1
      SymbolicUtils.setmetadata(uv, ModelingToolkit.VariableStatePriority, 0)
    else
      uv
    end
  end
  n[] == 0 && return (0, sys)
  local relaxed = ModelingToolkit.System(
    equations(sys),
    ModelingToolkit.get_iv(sys),
    newUnknowns,
    ModelingToolkit.get_ps(sys);
    name = nameof(sys),
    continuous_events = ModelingToolkit.get_continuous_events(sys),
    discrete_events = ModelingToolkit.get_discrete_events(sys),
    guesses = ModelingToolkit.get_guesses(sys),
    initialization_eqs = ModelingToolkit.get_initialization_eqs(sys),
  )
  return (n[], relaxed)
end

#= simplify=true polynomial normalization rationalizes Float64 coefficients;
   exact folding can overflow into Rational{BigInt}, and a single such literal
   promotes every numeric consumer (RHS, Jacobian, observed, event functions)
   to allocating BigFloat arithmetic. Demote back to Float64 once the symbolic
   algebra is done. Only equations that actually carry a wide literal are
   rebuilt, so shape/metadata reconstruction risk stays confined to offenders. =#
#= Exact BigInt integer literals stay untouched: RNG state constants are
   bit-exact and exceed Float64's 2^53 integer range. =#
const _WideNumeric = Union{Rational{BigInt}, BigFloat}

function _containsWideNumeric(ex)::Bool
  ex isa _WideNumeric && return true
  if ex isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(ex)
    return any(_containsWideNumeric, SymbolicUtils.arguments(ex))
  end
  return false
end

function _demoteWideNumerics(ex)
  ex isa _WideNumeric && return Float64(ex)
  if ex isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(ex)
    local args = SymbolicUtils.arguments(ex)
    local newArgs = Any[_demoteWideNumerics(a) for a in args]
    if newArgs != args
      return SymbolicUtils.maketerm(typeof(ex), SymbolicUtils.operation(ex),
                                    newArgs, SymbolicUtils.metadata(ex))
    end
  end
  return ex
end

function _demoteWideNumericsInEquations(eqs)
  #= which first, then the count: a counter the closure increments is boxed =#
  local wide::Vector{Bool} = Bool[_containsWideNumeric(Symbolics.unwrap(eq.lhs)) || _containsWideNumeric(Symbolics.unwrap(eq.rhs))
                                  for eq in eqs]
  local newEqs = map(eqs, wide) do eq, w::Bool
    w ? Symbolics.Equation(_demoteWideNumerics(Symbolics.unwrap(eq.lhs)), _demoteWideNumerics(Symbolics.unwrap(eq.rhs))) : eq
  end
  return (newEqs, count(wide))
end

"""
Mark time as possibly zero (MTK's maybe_zeros): tearing then solves no
variable through a coefficient with time or sin(time) as a factor.
DOCCMinimal's M9 (v = (cos(time), sin(time)), v*conj(i) = 1): sin(t)*i_re =
cos(t)*i_im was solved as i_re = cos(t)*i_im/sin(t), 0/0 at t = 0.
"""
function _timeMayBeZero(sys::ModelingToolkit.AbstractSystem)
  local iv = ModelingToolkit.get_iv(sys)
  iv === nothing && return sys
  local mayBeZero = copy(ModelingToolkit.get_maybe_zeros(sys))
  push!(mayBeZero, Symbolics.unwrap(iv))
  return @set sys.maybe_zeros = mayBeZero
end

"""
    _ifConditionReaders(reduced::ModelingToolkit.AbstractSystem, original::ModelingToolkit.AbstractSystem) -> Vector{Any}

The unknowns of `original` that `reduced` made observed variables reading a derivative index
reduction created (MTK's `xˍt`) of an if-equation's condition parameters (`ifCond…`):
`sd = der(s)` of an if-equation's `s` became `sd ~ sˍt` with `sˍt ~ ifelse(ifCond…, …)`. Only
these direct readers: the variables computed from them read them from the solution. Kept as
unknowns too, the 3.2.3 RobotR3.fullRobot's 107 path-planning, motor and controller variables
moved its friction modes' switching off the reference (event conditions read interpolated
algebraic unknowns).
"""
function _ifConditionReaders(reduced::ModelingToolkit.AbstractSystem, original::ModelingToolkit.AbstractSystem)::Vector{Any}
  local conditions::Set{Any} = Set{Any}(Symbolics.unwrap(p) for p in ModelingToolkit.parameters(original) if isIfConditionParameter(p))
  isempty(conditions) && return Any[]
  local observed = ModelingToolkit.observed(reduced)
  #= the derivatives index reduction created (the variables MTK's schedule substitutes for derivatives) that read a
     condition, directly or through each other =#
  local created::Set{Any} = mtkDerivativeVariables(reduced)
  local derivatives = Set{Any}()
  local changed = true
  while changed
    changed = false
    for eq in observed
      local lhs = Symbolics.unwrap(eq.lhs)
      (lhs in derivatives || !(lhs in created)) && continue
      if any(v -> v in conditions || v in derivatives, Symbolics.get_variables(eq.rhs))
        push!(derivatives, lhs)
        changed = true
      end
    end
  end
  isempty(derivatives) && return Any[]
  local readers = Set{Any}(Symbolics.unwrap(eq.lhs) for eq in observed
                           if any(v -> v in derivatives, Symbolics.get_variables(eq.rhs)))
  return Any[Symbolics.unwrap(u) for u in ModelingToolkit.unknowns(original)
             if Symbolics.unwrap(u) in readers && !ModelingToolkit.isirreducible(u)]
end

"""
    _withIrreducible(sys::ModelingToolkit.AbstractSystem, vars::Vector{Any}) -> ModelingToolkit.AbstractSystem

`sys` with `vars` irreducible: structural_simplify keeps them unknowns.
"""
function _withIrreducible(sys::ModelingToolkit.AbstractSystem, vars::Vector{Any})::ModelingToolkit.AbstractSystem
  local marked = Dict{Any, Any}(v => SymbolicUtils.setmetadata(v, ModelingToolkit.VariableIrreducible, true) for v in vars)
  @set! sys.eqs = Symbolics.Equation[Symbolics.substitute(eq, marked) for eq in ModelingToolkit.get_eqs(sys)]
  @set! sys.unknowns = Any[get(marked, Symbolics.unwrap(u), u) for u in ModelingToolkit.get_unknowns(sys)]
  return sys
end

"""
    mtkcompileLogged(sys, simplify, split, kwargs) -> System

`ModelingToolkit.mtkcompile` of `sys`, timed under `BACKEND_LOGGING`.
"""
function mtkcompileLogged(sys::ModelingToolkit.AbstractSystem, simplify::Bool, split::Bool, kwargs::NamedTuple)
  OMBackend.BACKEND_LOGGING[] || return ModelingToolkit.mtkcompile(sys; simplify = simplify, split = split, kwargs...)
  local timed = @timed ModelingToolkit.mtkcompile(sys; simplify = simplify, split = split, kwargs...)
  @debug "[MTK GEN: simplify] structural_simplify took $(timed.time)s, $(round(timed.bytes / 1e9, digits=2)) GiB"
  return timed.value
end

"""
    readsNonUnitInteger(ex) -> Bool

Whether the symbolic expression `ex` reads a numeric literal that is an integer other than 0
and ±1 within MTK's coefficient range (|c| <= 127).
"""
function readsNonUnitInteger(@nospecialize(ex))::Bool
  local stack = Any[ex]
  while !isempty(stack)
    local e = pop!(stack)
    if SymbolicUtils.isconst(e)
      local v = SymbolicUtils.unwrap_const(e)
      (v isa Real && !(v isa Bool) && isfinite(v) && isinteger(v) && 1 < abs(v) <= 127) && return true
    elseif SymbolicUtils.iscall(e)
      append!(stack, SymbolicUtils.arguments(e))
    end
  end
  return false
end

"""
    scaleNonUnitIntegerEquations(sys) -> (n, System)

`sys` with each of its `n` algebraic equations that read an integer literal other than 0 and ±1
(`readsNonUnitInteger`) multiplied on both sides by 1/√2: no coefficient of it is an integer, so
MTK's alias elimination leaves it to tearing. The fallback when that elimination overflows Int64.
"""
function scaleNonUnitIntegerEquations(sys::ModelingToolkit.AbstractSystem)::Tuple{Int, ModelingToolkit.AbstractSystem}
  local k = sqrt(0.5)
  local n = 0
  local eqs = Symbolics.Equation[]
  for eq in ModelingToolkit.get_eqs(sys)
    if ModelingToolkit.isdiffeq(eq) || !readsNonUnitInteger(Symbolics.unwrap(eq.rhs - eq.lhs))
      push!(eqs, eq)
    else
      push!(eqs, Symbolics.Equation(k * eq.lhs, k * eq.rhs))
      n += 1
    end
  end
  @set! sys.eqs = eqs
  return (n, sys)
end

"""
The array-shaped subtrees of `expr` into `results` as (path, shape, node), a raw array with the shape `:raw_array`;
50 levels deep at most. A diagnostic of `structural_simplify` (BACKEND_LOGGING).
"""
function _findArrayShapes!(results::Vector{Tuple{String, Any, Any}}, @nospecialize(expr), path::String,
                           depth::Int)::Nothing
  depth > 50 && return nothing
  if expr isa SymbolicUtils.BasicSymbolic
    local sh::Any = try; Symbolics.shape(expr); catch; nothing; end
    if sh !== nothing && sh !== () && SymbolicUtils.is_array_shape(sh)
      push!(results, (path, sh, expr))
      return nothing
    end
    if SymbolicUtils.iscall(expr)
      for (j, a) in enumerate(SymbolicUtils.arguments(expr))
        _findArrayShapes!(results, a, "$path.args[$j]", depth + 1)
      end
    end
  elseif expr isa AbstractArray
    push!(results, (path, :raw_array, expr))
  end
  return nothing
end

"""
  The irreducible variables scheme does not work using plain simplify.

  It should be noted that for some models both running tearing and structural simplification are needed.
  Report an issue for the MTK reporters giving an example of this behavior.

  One example is running tearing twice broke the system
"""
function structural_simplify(sys::ModelingToolkit.AbstractSystem,
                             _ = nothing;
                             simplify = false,
                             allow_parameter = true,
                             kwargs...)
  local pre_eqs = length(equations(sys))
  local pre_unknowns = length(unknowns(sys))
  @info "[MTK GEN: simplify] Before structural_simplify: $pre_eqs equations, $pre_unknowns unknowns"
  dumpMTKPreSimplify(sys, pre_eqs, pre_unknowns)
  #= DirectRHS uses a plain Float64[] parameter vector, so the reduced system
     must use split=false (flat vector) rather than split=true (MTKParameters).
     This also makes generate_continuous_callbacks produce callbacks compatible
     with the flat format. The non-DirectRHS path (VSS, standard ODEProblem)
     needs split=true for SCCNonlinearProblem initialization to work.
     The split value is embedded at codegen time by performStructuralSimplify. =#
  #= Diagnostic: scan for array-shaped subtrees before structural_simplify.
     Gated behind @BACKEND_LOGGING (compile-time) so production runs pay
     nothing. _LAST_ARRAY_SHAPE_COUNT[] stays at its sentinel -1 in that
     case; tests that need the invariant must run with ENABLE_BACKEND_LOGGING
     set, and the assertion in mslTests.jl handles the off case. =#
  @BACKEND_LOGGING begin
    let
      local allResults::Vector{Tuple{Int, String, Any, Any}} = Tuple{Int, String, Any, Any}[]
      for (i, eq) in enumerate(equations(sys))
        local found::Vector{Tuple{String, Any, Any}} = Tuple{String, Any, Any}[]
        _findArrayShapes!(found, Symbolics.unwrap(eq.lhs), "eq[$i].lhs", 0)
        _findArrayShapes!(found, Symbolics.unwrap(eq.rhs), "eq[$i].rhs", 0)
        for (p, sh, node) in found
          push!(allResults, (i, p, sh, node))
        end
      end
      _LAST_ARRAY_SHAPE_COUNT[] = length(allResults)
      if !isempty(allResults)
        @warn "Found $(length(allResults)) array-shaped subtree(s) in equations before structural_simplify"
        for (idx, p, sh, node) in allResults[1:min(10, length(allResults))]
          nodeStr = try; string(node)[1:min(200, length(string(node)))]; catch; "$(typeof(node))"; end
          @warn "  eq $idx at $p: shape=$sh node=$nodeStr"
        end
      else
        @info "[MTK GEN: simplify] No array-shaped subtrees found in equations (clean for Pantelides)"
      end
    end
  end

  local useSplit = get(kwargs, :split, true)
  #= fully_determined = false for a system OMBackend reduced (tearing only); not passed otherwise =#
  local compileKwargs = haskey(kwargs, :fully_determined) ? (; fully_determined = kwargs[:fully_determined]) : (;)
  sys = _timeMayBeZero(sys)
  local _preSimplifySys = sys
  #= the system the accepted reduction came from: the relaxed one after a retry below =#
  local _simplifiedFrom = sys
  sys = try
    mtkcompileLogged(sys, simplify, useSplit, compileKwargs)
  catch e
    e isa OverflowError || rethrow()
    #= MTK's alias elimination runs fraction-free Bareiss in Int64 over the linear equations of
       integer coefficients (|c| <= 127); on a large system the entries outgrow Int64 (MSL
       BranchingDynamicPipes' `Is = 10 * m_flow`: -5625000000 * -1875000000; Spice3's
       FourBitBinaryAdder, EngineV6). The equations with a coefficient other than ±1 are kept out
       of it (scaleNonUnitIntegerEquations); the aliases stay. =#
    local (nScaled, scaledSys) = scaleNonUnitIntegerEquations(sys)
    nScaled == 0 && rethrow()
    @info "[MTK GEN: simplify] alias elimination overflowed Int64; $(nScaled) equation(s) with integer coefficients other than ±1 kept out of it"
    _preSimplifySys = scaledSys
    _simplifiedFrom = scaledSys
    mtkcompileLogged(scaledSys, simplify, useSplit, compileKwargs)
  end
  #= A structurally singular reduction (equations != unknowns) can be caused by a
     soft StateSelect hint conflicting with a constraint MTK index-reduces. Retry
     once with soft state-priority hints neutralized before accepting the result. =#
  if length(equations(sys)) != length(unknowns(sys))
    local (nNeutralized, relaxedSys) = neutralizeSoftStatePriority(_preSimplifySys)
    if nNeutralized > 0
      local retried = try
        ModelingToolkit.mtkcompile(relaxedSys; simplify = simplify, split = useSplit, compileKwargs...)
      catch e
        @warn "[MTK GEN: simplify] retry without soft state-priority hints threw" exception = (e, catch_backtrace())
        nothing
      end
      if retried !== nothing && length(equations(retried)) == length(unknowns(retried))
        @info "[MTK GEN: simplify] recovered structural balance by neutralizing $(nNeutralized) soft state-priority hint(s)"
        sys = retried
        _simplifiedFrom = relaxedSys
      end
    end
  end
  #= An observed variable that reads an if-equation's condition parameter (ifCond…) is
     evaluated from the solution with the parameters' final values: it read the last branch at
     every time. MSL 4's KinematicPTP: sd = der(s) of an if-equation's s, index-reduced to
     ifelse(ifCond…, …), was 0 throughout, and q its end value (CascadeControlledDrive). Such a
     derivative's readers stay unknowns, which the solver computes with the parameters of each
     time (_ifConditionReaders). The general fix is a history of the condition parameters for the
     read-back. =#
  local readers = _ifConditionReaders(sys, _simplifiedFrom)
  if !isempty(readers)
    local marked = _withIrreducible(_simplifiedFrom, readers)
    #= a refinement: when MTK cannot reduce the marked system, the first reduction stays =#
    local again = try
      ModelingToolkit.mtkcompile(marked; simplify = simplify, split = useSplit)
    catch e
      OMBackend._fallback(e, :structural_simplify_ifConditionReaders; expect = Exception, impact = :result)
      nothing
    end
    #= accepted when balanced with the same differential states: the readers become algebraic
       unknowns, nothing else =#
    local nDiff = r -> count(eq -> ModelingToolkit.isdiffeq(eq), equations(r))
    if again !== nothing && length(equations(again)) == length(unknowns(again)) && nDiff(again) == nDiff(sys)
      @info "[MTK GEN: simplify] kept $(length(readers)) variable(s) reading if-equation conditions as unknowns" readers = string.(readers)
      sys = again
    end
  end
  try
    local (newEqs, nEq) = _demoteWideNumericsInEquations(equations(sys))
    local (newObs, nObs) = _demoteWideNumericsInEquations(ModelingToolkit.observed(sys))
    if nEq > 0
      @set! sys.eqs = newEqs
    end
    if nObs > 0
      @set! sys.observed = newObs
    end
    (nEq + nObs) > 0 &&
      @info "[MTK GEN: simplify] demoted wide numeric literals (Rational{BigInt}/BigFloat) in $(nEq) equation(s), $(nObs) observed equation(s)"
  catch ex
    @warn "[MTK GEN: simplify] wide-numeric demotion failed; continuing with original system" exception = (ex, catch_backtrace())
  end
  local post_eqs = length(equations(sys))
  #= Diagnostic only: full_equations expands observed eqs and can hit
     SymbolicUtils Rational{Int64} overflow on some systems. A log count must
     never abort the build, so fall back to -1 (rendered as "n/a") on failure. =#
  local post_full_eqs = let reduced = sys
    OMBackend._tryOr(() -> length(ModelingToolkit.full_equations(reduced)), -1, :fullEquationsCount)
  end
  local post_unknowns = length(unknowns(sys))
  @info "[MTK GEN: simplify] After structural_simplify: equations=$(post_eqs), full_equations=$(post_full_eqs), unknowns=$(post_unknowns)"
  if post_eqs != post_unknowns
    @warn "equations(sys) != unknowns(sys): $post_eqs vs $post_unknowns"
    for (i, eq) in enumerate(equations(sys))
      @debug "[MTK GEN: simplify] eq[$i]: $eq"
    end
    for (i, u) in enumerate(unknowns(sys))
      @debug "[MTK GEN: simplify] unk[$i]: $u"
    end
  end
  if post_full_eqs >= 0 && post_full_eqs != post_unknowns
    @warn "full_equations(sys) != unknowns(sys): $post_full_eqs vs $post_unknowns"
  end
  dumpMTKPostSimplify(sys)
  #= Workaround: after structural_simplify, the tearing state's graph may have
     stale dimensions (more equations/variables than equations(sys)/unknowns(sys)).
     This causes a DimensionMismatch in W_sparsity when the graph-based Jacobian
     sparsity (nsrcs x nsrcs) is broadcast against the mass matrix (neqs x neqs).
     Clearing the tearing state forces jacobian_sparsity to fall back to symbolic
     computation, which uses the correct equation/unknown counts. =#
  try
    local ts = ModelingToolkit.get_tearing_state(sys)
    if ts !== nothing
      local g = ts.structure.graph
      local graph_eqs = ModelingToolkit.BipartiteGraphs.nsrcs(g)
      local sys_eqs = length(equations(sys))
      if graph_eqs != sys_eqs
        @warn "Tearing state graph has $graph_eqs equations but system has $sys_eqs; clearing tearing state"
        @set! sys.tearing_state = nothing
      end
    end
  catch ex
    @warn "Could not inspect tearing state" exception=(ex, catch_backtrace())
  end
  #= Filter guesses to only include variables that are unknowns of the reduced system.
     After structural_simplify, many original unknowns become observed (algebraically
     determined). Keeping guesses for those creates an overdetermined initialization. =#
  local reducedUnknowns = OrderedSet(unknowns(sys))
  local currentGuesses = ModelingToolkit.guesses(sys)
  local filteredGuesses = Dict(k => v for (k, v) in currentGuesses if k in reducedUnknowns)
  if length(filteredGuesses) != length(currentGuesses)
    @debug "[MTK GEN: init] Filtered guesses: $(length(currentGuesses)) -> $(length(filteredGuesses)) (removed $(length(currentGuesses) - length(filteredGuesses)) non-unknown guesses)"
    @set! sys.guesses = filteredGuesses
  end
  return sys
end

function getStatesAsSymbols(odeFunc::ODEFunction)
  odeFunc.sys === nothing && return Symbol[]
  local states = ModelingToolkit.get_unknowns(odeFunc.sys)
  map(x->x.f.name, states)
end

function getStatesAsSymbols(daeFunc::ModelingToolkit.SciMLBase.DAEFunction)
  daeFunc.sys === nothing && return Symbol[]
  local states = ModelingToolkit.get_unknowns(daeFunc.sys)
  map(x->x.f.name, states)
end

"""
The names the legacy callbacks index the state vector by
(`lookuptableStates[:name]`; the older form `lookuptableStates[Symbol("name")]` is recognized too) in
generated code `ex`, and the variables a compiled continuous-when condition
reads (`WhenCondition(names, ...)`, not its parameters): it reads them by the
system's value functions, which read an observed variable too, but they stay
unknowns as they were while the condition looked them up (the same system,
the same solution).
"""
function namedStateLookups(ex, simCode::SC.SIM_CODE)::Vector{String}
  local names::OrderedSet{String} = OrderedSet{String}()
  _namedStateLookups!(names, ex, simCode)
  return collect(names)
end

"`namedStateLookups` of the expression `e` (its subexpressions too) onto `names`."
function _namedStateLookups!(names::OrderedSet{String}, @nospecialize(e), simCode::SC.SIM_CODE)::Nothing
  e isa Expr || return nothing
  if e.head === :call && length(e.args) == 3 && e.args[2] isa Vector{String} &&
     e.args[1] == :(OMBackend.CodeGeneration.WhenCondition)
    union!(names, Iterators.filter(n -> !SC.isScalarParameter(last(simCode.stringToSimVarHT[n])), e.args[2]))
  end
  local key = if e.head === :ref && length(e.args) == 2 && e.args[1] === :lookuptableStates
    e.args[2]
  elseif e.head === :call && length(e.args) == 3 && e.args[2] === :lookuptableStates && e.args[1] in (:getindex, getindex)
    e.args[3]
  else
    nothing
  end
  if key isa Expr && key.head === :call && length(key.args) == 2 && key.args[1] === :Symbol && key.args[2] isa String
    push!(names, key.args[2])
  elseif key isa QuoteNode && key.value isa Symbol
    push!(names, string(key.value))
  end
  for a in e.args
    _namedStateLookups!(names, a, simCode)
  end
  return nothing
end

"""
    checkNamedStateLookups(problem, names)

Warn when a variable the callbacks read from or write to the state vector by
name is not an unknown of the simplified system: its lookup would fail when
the callback runs.
"""
function checkNamedStateLookups(problem, names::Vector{String})
  isempty(names) && return nothing
  local f = problem.f
  (hasproperty(f, :sys) && f.sys !== nothing) || return nothing
  local have = Set{String}(string(s) for s in getStatesAsSymbols(f))
  local missingNames = filter(n -> !(n in have), names)
  isempty(missingNames) ||
    @warn "[events] callbacks index the state vector by these names, but they are not unknowns of the simplified system" missingNames
  return nothing
end

"""
The index of each name in `names` (the states or parameters of a callback's lookup tables).
"""
_indexTable(names::AbstractVector)::Dict{Symbol, Int} = Dict{Symbol, Int}(Symbol(n) => i for (i, n) in enumerate(names))

"""
The last system's lookup tables (`sharedLookupTables`): the system and its states' and parameters' indices by name.
"""
const _SHARED_LOOKUP_TABLES = Ref{Any}(nothing)

"""
    sharedLookupTables(f) -> (states, params)

The indices of the states and the parameters of `f`'s system by name, which the callbacks' lookup tables hold (read
only). They depend on the system only: built once per system and shared by all callbacks of its problems, not once per
callback (C callbacks held C copies over all states and parameters).
"""
function sharedLookupTables(f)::Tuple{Dict{Symbol, Int}, Dict{Symbol, Int}}
  local sys = f.sys
  local last = _SHARED_LOOKUP_TABLES[]
  last !== nothing && last[1] === sys && return last[2]
  local tables = (_indexTable(getStatesAsSymbols(f)), _indexTable(getParametersAsSymbols(f)))
  _SHARED_LOOKUP_TABLES[] = (sys, tables)
  return tables
end

function getParametersAsSymbols(odeFunc::ODEFunction)
  odeFunc.sys === nothing && return Symbol[]
  local params = ModelingToolkit.parameters(odeFunc.sys)
  map(params) do x
    local uw = SymbolicUtils.unwrap(x)
    #= Regular parameters are Sym (have .name), time-dependent discrete
       parameters like ifCond(t) are Term (have .f.name). =#
    hasproperty(uw, :name) ? uw.name : uw.f.name
  end
end

function getParametersAsSymbols(daeFunc::ModelingToolkit.SciMLBase.DAEFunction)
  daeFunc.sys === nothing && return Symbol[]
  local params = ModelingToolkit.parameters(daeFunc.sys)
  map(params) do x
    local uw = SymbolicUtils.unwrap(x)
    hasproperty(uw, :name) ? uw.name : uw.f.name
  end
end

"""
Convert an ODEProblem (possibly with mass matrix) to a DAEProblem in residual
form F(du, u, p, t) = M*du - f(u, p, t) = 0. This allows solvers like
Sundials.IDA to be used, which share the same BDF/DASPK lineage as
OpenModelica's DASSL and produce closely matching results.

Handles both pure ODEs (UniformScaling mass matrix) and semi-explicit DAEs
(singular mass matrix from structural_simplify).
"""
function ode_to_dae(prob::ODEProblem)
  local M = prob.f.mass_matrix
  local ode_f! = prob.f.f
  local n::Int = length(prob.u0)
  local du0::Vector{Float64} = zeros(n)
  ode_f!(du0, prob.u0, prob.p, prob.tspan[1])
  local diff_vars::Vector{Bool}
  local residual!::Function
  if M isa UniformScaling
    #= an ODE (the array path's: its algebraic loops are solved in f): du - f(u), without an n-by-n matrix =#
    local λ::Float64 = Float64(M.λ)
    residual! = (resid, du, u, p, t) -> (ode_f!(resid, u, p, t); resid .= λ .* du .- resid; nothing)
    du0 ./= λ
    diff_vars = fill(λ != 0.0, n)
  else
    residual! = (resid, du, u, p, t) -> (ode_f!(resid, u, p, t); resid .= M * du .- resid; nothing)
    for i in 1:n
      du0[i] = M[i, i] != 0.0 ? du0[i] / M[i, i] : 0.0
    end
    diff_vars = Bool[M[i, i] != 0.0 for i in 1:n]
  end
  # Explicitly clear initialization_data — MTK's ODE init metadata triggers
  # CheckInit on the DAE residual form and rejects perfectly fine guesses.
  local daefunc = ModelingToolkit.SciMLBase.DAEFunction(residual!; sys = prob.f.sys, initialization_data = nothing)
  # Only forward the callback from the source ODEProblem; MTK's initialization_data
  # describes ODE-mass-matrix init and conflicts with DAE residual form (gives
  # spurious CheckInit failures with residual norm > tol).
  local _cb = get(prob.kwargs, :callback, nothing)
  if _cb === nothing
    ModelingToolkit.SciMLBase.DAEProblem(daefunc, du0, prob.u0, prob.tspan, prob.p;
                                         differential_vars = diff_vars)
  else
    ModelingToolkit.SciMLBase.DAEProblem(daefunc, du0, prob.u0, prob.tspan, prob.p;
                                         differential_vars = diff_vars,
                                         callback = _cb)
  end
end
