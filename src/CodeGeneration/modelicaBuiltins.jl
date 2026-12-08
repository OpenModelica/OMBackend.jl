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

#=
  Modelica built-in function implementations for Julia code generation.

  This file provides Julia implementations for all Modelica built-in functions
  defined in NFModelicaBuiltin.mo. Functions are organized by category.

  Functions that map 1:1 to Julia builtins are re-exported for completeness
  so the mapping table is the single source of truth.

  Reference: Modelica Specification 3.5, Section 3.7 (Built-in Functions)
  Source: OMFrontend.jl/lib/NFModelicaBuiltin.mo
=#

import LinearAlgebra
import Printf
import Symbolics

#= ============================================================================
   Mapping table: Modelica function name -> Julia function
   Used by the code generator to resolve Modelica built-in function calls.
   ============================================================================ =#

"""
    MODELICA_BUILTIN_FUNCTIONS

Maps Modelica built-in function names (as SimCode calls name them)
to qualified Julia function references in OMBackend.CodeGeneration scope.

The code generator looks up function names here before falling through
to the default (emit function name as-is) behavior.
"""
const MODELICA_BUILTIN_FUNCTIONS = Dict{String, Symbol}(
  #= --- Mathematical (scalar) --- =#
  "abs"       => :modelica_abs,
  "sign"      => :modelica_sign,
  "sqrt"      => :modelica_sqrt,
  "ceil"      => :modelica_ceil,
  "floor"     => :modelica_floor,
  "integer"   => :modelica_integer,
  "Integer"   => :modelica_Integer,
  "div"       => :modelica_div,
  "mod"       => :modelica_mod,
  "rem"       => :modelica_rem,

  #= String formatting: modelicaStringCall, which takes the argument types from
     the expressions (the values can arrive as Float64s). =#

  #= --- Trigonometric --- =#
  "sin"       => :modelica_sin,
  "cos"       => :modelica_cos,
  "tan"       => :modelica_tan,
  "asin"      => :modelica_asin,
  "acos"      => :modelica_acos,
  "atan"      => :modelica_atan,
  "atan2"     => :modelica_atan2,
  "sinh"      => :modelica_sinh,
  "cosh"      => :modelica_cosh,
  "tanh"      => :modelica_tanh,

  #= --- Exponential and logarithmic --- =#
  "exp"       => :modelica_exp,
  "log"       => :modelica_log,
  "log10"     => :modelica_log10,

  #= --- Array/matrix constructors --- =#
  "identity"  => :modelica_identity,
  "diagonal"  => :modelica_diagonal,
  "zeros"     => :modelica_zeros,
  "ones"      => :modelica_ones,
  "fill"      => :modelica_fill,
  "linspace"  => :modelica_linspace,
  "array"     => :modelica_array,
  "cat"       => :modelica_cat,

  #= --- Array/matrix operations --- =#
  "transpose"    => :modelica_transpose,
  "outerProduct" => :modelica_outerProduct,
  "cross"        => :modelica_cross,
  "skew"         => :modelica_skew,
  "symmetric"    => :modelica_symmetric,
  "promote"      => :modelica_promote,

  #= --- MSL library functions with Inline=true that the frontend currently
     does not inline (NFFunction.jl `commentIsInlineFunc` is a stub). Routed
     here so qualified MSL calls resolve to a stable Julia equivalent rather
     than an unresolved Symbol. =#
  "Modelica_Math_Vectors_length" => :modelica_vectors_length,
  "Modelica_Math_isEqual"        => :modelica_math_isEqual,

  #= --- Array reductions --- =#
  "sum"       => :modelica_sum,
  "product"   => :modelica_product,
  "min"       => :modelica_min,
  "max"       => :modelica_max,
  #= The frontend's positiveMax of a stream connection (inStream with three or
     more connectors, NFConnectEquations.makePositiveMaxCall): max(flow, eps),
     as OpenModelica's runtime (MSL Fluid AST_BatchPlant). =#
  "OMCPositiveMax" => :modelica_max,

  #= --- Array shape/query --- =#
  "size"      => :modelica_size,
  "ndims"     => :modelica_ndims,
  "scalar"    => :modelica_scalar,
  "vector"    => :modelica_vector,
  "matrix"    => :modelica_matrix,

  #= --- Event and state --- =#
  "smooth"       => :modelica_smooth,
  "noEvent"      => :modelica_noEvent,
  "sample"       => :modelica_sample,
  "edge"         => :modelica_edge,
  "change"       => :modelica_change,
  "delay"        => :modelica_delay,
  "homotopy"     => :modelica_homotopy,
  "semiLinear"   => :modelica_semiLinear,

  #= --- OpenModelica's ModelicaServices --- =#
  "OpenModelica_uriToFilename" => :modelica_uriToFilename,
)

"""
    MODELICA_UTILITIES_TO_RUNTIME_C

Maps the dot-flattened (`_`-joined) name of qualified Modelica.Utilities.*
function paths to the corresponding flat C-level function names exported by
OMRuntimeExternalC. Keys use the underscore form because `string(path)` on
an `Absyn.QUALIFIED` already collapses the segments with `_`. Used by
`_modelicaFunctionCallExpr` to route qualified Modelica.Utilities.Strings /
Files / Streams calls to the OMRuntimeExternalC API. Without this mapping
the per-model module raises UndefVarError for the dot-flattened Modelica
name (e.g. `Modelica_Utilities_Strings_substring`) because no such Symbol
is bound in the generated module.

Only entries whose OMRuntimeExternalC counterpart actually exists are listed.
Add new entries here as additional Modelica.Utilities calls show up in
real models.
"""
const MODELICA_UTILITIES_TO_RUNTIME_C = Dict{String, Symbol}(
  "Modelica_Utilities_Strings_length"          => :ModelicaStrings_length,
  "Modelica_Utilities_Strings_substring"       => :ModelicaStrings_substring,
  "Modelica_Utilities_Strings_compare"         => :ModelicaStrings_compare,
  "Modelica_Utilities_Strings_skipWhiteSpace"  => :ModelicaStrings_skipWhiteSpace,
  "Modelica_Utilities_Strings_scanIdentifier"  => :ModelicaStrings_scanIdentifier,
  "Modelica_Utilities_Strings_scanInteger"     => :ModelicaStrings_scanInteger,
  "Modelica_Utilities_Strings_scanReal"        => :ModelicaStrings_scanReal,
  "Modelica_Utilities_Strings_scanString"      => :ModelicaStrings_scanString,
  "Modelica_Utilities_Strings_hashString"      => :ModelicaStrings_hashString,
  #= Modelica.Math.Random.Utilities impure RNG: MSL algorithm bodies the codegen
     does not translate; provided by OMRuntimeExternalC under the flattened name. =#
  "Modelica_Math_Random_Utilities_initializeImpureRandom" => :Modelica_Math_Random_Utilities_initializeImpureRandom,
  "Modelica_Math_Random_Utilities_impureRandom"           => :Modelica_Math_Random_Utilities_impureRandom,
  "Modelica_Math_Random_Utilities_impureRandomInteger"    => :Modelica_Math_Random_Utilities_impureRandomInteger,
)

"""
    RuntimeCCall(f)(args...)

A call of the OMRuntimeExternalC function `f` from an equation or a parameter binding. A
symbolic argument (a parameter while the model is built: `id = initializeImpureRandom(globalSeed)`)
gives an opaque term that MTK evaluates once the parameters have values. Those values arrive as
Float64, so integral ones are passed as Integers, which the C side's Integer arguments take, and
a Bool as an Integer (`caseSensitive`). The functions of MODELICA_UTILITIES_TO_RUNTIME_C take
Integers and Strings only; one with a Real argument would need this conversion narrowed.
"""
struct RuntimeCCall{F} <: Function
  f::F
end
function (c::RuntimeCCall)(args...)
  if any(a -> a isa Symbolics.Num || a isa Symbolics.SymbolicUtils.BasicSymbolic, args)
    return CodeGeneration.makeSymbolicTerm(c, Any[Symbolics.unwrap(a) for a in args])
  end
  return c.f(map(_integralAsInt, args)...)
end
_integralAsInt(x::AbstractFloat) = isinteger(x) && abs(x) <= maxintfloat(Float64) ? Int(x) : x
_integralAsInt(x::Bool) = Int(x)
_integralAsInt(x) = x


#= ============================================================================
   Mathematical functions (scalar)
   ============================================================================ =#

modelica_abs(x) = abs(x)
modelica_sign(x) = sign(x)
modelica_sqrt(x) = sqrt(x)
modelica_ceil(x) = ceil(x)
modelica_floor(x) = floor(x)
modelica_integer(x::Symbolics.Num) =
  CodeGeneration.makeSymbolicTerm(floor, Any[Symbolics.unwrap(x)])
modelica_integer(x::Number) = floor(Int, x)
modelica_integer(x) = floor(x)

"""
Modelica `Integer(enum_value)` returns the 1-based index of an enum literal.
Our codegen lowers enum CREFs to integer indices and ENUM_LITERAL to its
`index` field, so this is the identity at the Julia level.
"""
modelica_Integer(x) = x
"""
Truncated toward zero (MLS 3.7.1: div(-7, 2) = -3), as Base.div; a symbolic
quotient through sign and floor (it was floor: -4).
"""
modelica_div(x, y) = div(x, y)
modelica_div(x::Symbolics.Num, y) = _truncSymbolic(x / y)
modelica_div(x, y::Symbolics.Num) = _truncSymbolic(x / y)
modelica_div(x::Symbolics.Num, y::Symbolics.Num) = _truncSymbolic(x / y)
_truncSymbolic(q) = sign(q) * floor(abs(q))
modelica_mod(x, y) = mod(x, y)
modelica_rem(x, y) = rem(x, y)


#= ============================================================================
   Trigonometric functions
   ============================================================================ =#

modelica_sin(x)  = sin(x)
modelica_cos(x)  = cos(x)
modelica_tan(x)  = tan(x)
modelica_asin(x) = asin(x)
modelica_acos(x) = acos(x)
modelica_atan(x) = atan(x)
modelica_atan2(y, x) = atan(y, x)
modelica_sinh(x) = sinh(x)
modelica_cosh(x) = cosh(x)
modelica_tanh(x) = tanh(x)


#= ============================================================================
   Exponential and logarithmic functions
   ============================================================================ =#

modelica_exp(x)   = exp(x)
modelica_log(x)   = log(x)
modelica_log10(x) = log10(x)


#= ============================================================================
   Array/matrix constructors
   Modelica semantics differ from Julia for several of these.
   ============================================================================ =#

"""
    modelica_identity(n)

Modelica: identity(n) returns an n x n identity matrix (Integer).
Julia's identity(x) returns x, so we need a custom implementation.
"""
modelica_identity(n) = Float64[i == j ? 1.0 : 0.0 for i in 1:n, j in 1:n]

"""
    modelica_diagonal(v)

Modelica: diagonal(v) returns a square matrix with v on the diagonal.
Julia: diagm(v) or diagm(0 => v).
"""
modelica_diagonal(v) = LinearAlgebra.diagm(0 => collect(v))

"""
    modelica_zeros(dims...)

Modelica: zeros(n1, n2, ...) returns an array of zeros.
Julia: zeros(dims...) is identical.
"""
modelica_zeros(dims...) = zeros(Float64, dims...)

"""
    modelica_ones(dims...)

Modelica: ones(n1, n2, ...) returns an array of ones.
Julia: ones(dims...) is identical.
"""
modelica_ones(dims...) = ones(Float64, dims...)

"""
    modelica_fill(s, dims...)

Modelica: fill(s, n1, n2, ...) returns an array filled with value s.
Julia: fill(s, dims...) is identical for a scalar s. Of an array s (MLS 10.3.3) the result has the
dimensions n1, n2, ... and then s's, each element at the leading indices s: `fill({1, 2, 3}, 2)` is
2 x 3 (Julia's `fill` gives a vector of two vectors, which `y[i, 1] + i` then failed on).
Dimensions are integers in Modelica; coerce numeric dims so Real-typed dimension expressions do not fault.
"""
modelica_fill(s, dims...) = fill(s, _fillDims(dims)...)
function modelica_fill(s::AbstractArray, dims...)
  local n = _fillDims(dims)
  return repeat(reshape(s, ntuple(_ -> 1, length(n))..., size(s)...); outer = (n..., ntuple(_ -> 1, ndims(s))...))
end

"The dimensions of `modelica_fill` as integers."
_fillDims(dims::Tuple) = map(d -> d isa Integer ? d : Int(round(d)), dims)

"""
    modelica_linspace(x1, x2, n)

Modelica: linspace(x1, x2, n) returns n equally spaced points from x1 to x2.
Julia: range or LinRange.
"""
modelica_linspace(x1, x2, n) = collect(range(x1, x2, length=n))

"""
    modelica_array(args...)

Modelica: array(a, b, c) constructs an array {a, b, c}.
Julia: collect or vcat.
"""
modelica_array(args...) = collect(args)

"""
    modelica_cat(dim, arrays...)

Modelica: cat(k, A, B, ...) concatenates arrays along dimension k.
Julia: cat(dims=k, A, B, ...).
"""
modelica_cat(dim, arrays...) = cat(arrays...; dims=dim)


#= ============================================================================
   Array/matrix operations
   ============================================================================ =#

"""
    modelica_transpose(A)

Modelica: transpose(A) transposes a matrix.
Julia: transpose(A) or permutedims(A).
Note: Julia's transpose is recursive (conjugate for complex). For Modelica
semantics (pure structural transpose) we use permutedims for matrices.
"""
function modelica_transpose(A)
  if A isa AbstractMatrix
    return permutedims(A)
  elseif A isa AbstractVector
    return permutedims(A)
  elseif A isa AbstractArray && ndims(A) > 2
    #= MLS 10.3.3: the first two dimensions swapped (Buildings' Borefields
       TemporalSuperposition: transpose of a 3-dimensional array) =#
    return permutedims(A, (2, 1, 3:ndims(A)...))
  else
    return Base.transpose(A)
  end
end

"""
    modelica_outerProduct(v1, v2)

Modelica: outerProduct(v1, v2) = v1 * transpose(v2), producing a matrix.
"""
modelica_outerProduct(v1, v2) = collect(v1) * permutedims(collect(v2))

"""
    modelica_cross(x, y)

Modelica: cross(x, y) computes the cross product of two 3-vectors.
Julia: LinearAlgebra.cross(x, y).
"""
modelica_cross(x, y) = LinearAlgebra.cross(collect(x), collect(y))

"""
Euclidean norm mirroring MSL Modelica.Math.Vectors.length(v) = sqrt(v*v).
"""
modelica_vectors_length(v::AbstractVector) = sqrt(sum(x -> x * x, v))
modelica_vectors_length(v::Number) = abs(v)

"""
MSL Modelica.Math.isEqual(s1, s2, eps=0) = abs(s1-s2) <= eps.
"""
modelica_math_isEqual(s1, s2, eps = 0.0) = abs(s1 - s2) <= eps

"""
    modelica_skew(x)

Modelica: skew(x) returns the skew-symmetric matrix associated with vector x.
  skew(x) = [0, -x[3], x[2]; x[3], 0, -x[1]; -x[2], x[1], 0]
"""
function modelica_skew(x)
  return Float64[
     0.0   -x[3]  x[2]
     x[3]   0.0  -x[1]
    -x[2]   x[1]  0.0
  ]
end

"""
    modelica_symmetric(A)

Modelica: symmetric(A) returns (A + A') / 2, making a symmetric matrix.
"""
modelica_symmetric(A) = (A .+ permutedims(A)) ./ 2

"""
    modelica_promote(A, n)

Modelica: promote(A, n) adds dimensions of size 1 from the right
until ndims(A) == n. For example, promote(vector, 2) turns a
1D vector of length N into an Nx1 matrix (column matrix).
See Modelica Spec 3.4, Section 10.3.3.
NOT the same as Julia's promote() which does type promotion.
"""
function modelica_promote(A, n::Int)
  currentDims = ndims(A)
  if currentDims >= n
    return A
  end
  newShape = (size(A)..., ntuple(_ -> 1, n - currentDims)...)
  return reshape(A, newShape)
end


#= ============================================================================
   Array reductions
   ============================================================================ =#

"""Modelica's sum: 0 for an empty array, of any element type (`sum(Any[])` has no zero to start from)."""
modelica_sum(a) = isempty(a) ? (eltype(a) <: Number ? zero(eltype(a)) : 0) : sum(a)
"""Modelica's product: 1 for an empty array, of any element type."""
modelica_product(a) = isempty(a) ? (eltype(a) <: Number ? one(eltype(a)) : 1) : prod(a)

"""
min/max: Modelica overloads these for both scalars and arrays
"""
modelica_min(a) = minimum(a)
modelica_min(a, b) = min(a, b)
modelica_max(a) = maximum(a)
modelica_max(a, b) = max(a, b)


#= ============================================================================
   Array shape/query functions
   ============================================================================ =#

modelica_size(a) = size(a)
modelica_size(a, dim) = size(a, dim)
modelica_ndims(a) = ndims(a)

"""
    modelica_scalar(a)

Modelica: scalar(a) converts a one-element array to a scalar.
"""
function modelica_scalar(a)
  if a isa AbstractArray
    return only(a)
  else
    return a
  end
end

"""
    modelica_vector(a)

Modelica: vector(a) converts an array to a 1D vector.
"""
modelica_vector(a) = vec(collect(a))

"""
    modelica_matrix(a)

Modelica: matrix(a) returns the first two dimensions of an array as a matrix.
For a vector, wraps it as a column matrix.
"""
function modelica_matrix(a)
  if a isa AbstractVector
    return reshape(a, length(a), 1)
  elseif a isa AbstractMatrix
    return a
  else
    return collect(a)
  end
end


#= ============================================================================
   Event and state functions
   ============================================================================ =#

"""
    modelica_smooth(p, expr)

Modelica: smooth(p, expr) guarantees expr is p-times continuously differentiable.
At code generation level this is a no-op; the hint is for symbolic analysis only.
"""
modelica_smooth(_, expr) = expr

"""
    modelica_noEvent(expr)

Modelica: noEvent(expr) disables event triggering for the expression.
At code generation level this is a no-op (the solver does not see events).
"""
modelica_noEvent(expr) = expr

"""
    modelica_sample(start, period)

Modelica: sample(start, period) is true at sample times start+i*period.
In continuous expression context the integrator is between sample events,
so this returns false. The actual periodic firing is handled by a
PeriodicCallback emitted from the when-equation pass (see codeGen.jl
isPeriodic branch). Without this stub the per-model module raises
UndefVarError("sample") whenever sample() leaks into a non-when expression
(e.g. inside SignalPWM blocks used by DC-DC choppers).
"""
modelica_sample(_, _) = false

"""
    modelica_edge(b)

Modelica: edge(b) is `b and not pre(b)`, true at the instant Boolean b
becomes true. In continuous expression context the integrator sits between
events, so b == pre(b) and edge(b) is false. The actual rising-edge firing
is handled by the when-clause callback infrastructure. Without this stub
the per-model module raises UndefVarError("edge") whenever edge() leaks
into a residual or other non-when expression (e.g. switches with arc).
"""
modelica_edge(_) = false

"""
    modelica_change(v)

Modelica: change(v) is `v <> pre(v)`, true at the instant v changes value.
In continuous expression context v == pre(v), so this returns false.
Discrete change-event firing is handled by when-clause callbacks.
"""
modelica_change(_) = false

"""
    modelica_delay(expr, delayTime[, delayMax])

Modelica: delay(expr, delayTime) evaluates `expr` at an earlier time. OMBackend
does not currently build DDE history terms for generated Modelica functions, so
the algorithmic builtin must at least resolve to the current expression instead
of leaving a bare `delay` binding inside the generated model module.
"""
modelica_delay(expr, _) = expr
modelica_delay(expr, _, _) = expr

"""
    modelica_String(r::Real, significantDigits, minimumLength, leftJustified)
    modelica_String(x::Integer, minimumLength, leftJustified)
    modelica_String(r::Real, format)

Modelica's `String` (MLS 3.7.2), formatted as OpenModelica does (C's printf,
its runtime's modelica_string.c): a Real with `significantDigits` significant
digits (`%.*g`); an Integer or a Boolean (`true`, `false`); at least
`minimumLength` characters, padded with blanks on the right if
`leftJustified`, else on the left; or a Real in a C format without its `%`
(`"8.3f"`: conversion f, e, E, g or G). The frontend fills in the defaults:
a generated call has every argument (modelicaStringCall, which also gives an
enumeration value as its literal's name).
"""
modelica_String(x::Real, significantDigits::Integer, minimumLength::Integer, leftJustified::Bool) =
  _cFormat(leftJustified ? "%-*.*g" : "%*.*g", Float64(x); width = minimumLength, precision = significantDigits)
modelica_String(x::Integer, minimumLength::Integer, leftJustified::Bool) =
  modelica_String(x isa Bool ? (x ? "true" : "false") : string(x), minimumLength, leftJustified)
"""
An enumeration literal's name.
"""
modelica_String(x::AbstractString, minimumLength::Integer, leftJustified::Bool) =
  leftJustified ? rpad(x, minimumLength) : lpad(x, minimumLength)
function modelica_String(x::Real, format::AbstractString)
  occursin(r"^[#0 +-]*[0-9]*(\.[0-9]*)?[feEgG]$", format) ||
    throw(ArgumentError("String(r, format = \"$(format)\"): not a format of a Real (flags, width, precision, then f, e, E, g or G)"))
  return _cFormat("%" * format, Float64(x))
end

"""
C's printf of one double, after the width and precision of a `*.*` format,
through Julia's Printf (the same conversions, as C): Windows exports no
snprintf symbol (the Universal CRT defines it inline), and the ccall failed
there ("could not load symbol", 2026-10-03).
"""
function _cFormat(fmt::String, x::Float64; width::Union{Integer, Nothing} = nothing, precision::Integer = 0)
  width === nothing || (fmt = replace(fmt, "*.*" => string(width, ".", precision)))
  return Printf.format(Printf.Format(fmt), x)
end

"""
A call of Modelica's String with the arguments the frontend fills in, each
lowered by `lower`: (r, significantDigits, minimumLength, leftJustified),
(x, minimumLength, leftJustified) of an Integer, Boolean or enumeration
value, or (r, format). Where the integrator holds the values they are
Float64s: Integer arguments are rounded, Boolean ones true above 1/2 (`boolValue`), and
an enumeration value is its literal's name.
"""
function modelicaStringCall(args::Vector{SimCode.Exp}, lower)::Expr
  local S = :(OMBackend.CodeGeneration.AlgorithmicCodeGeneration.modelica_String)
  local int = e -> :(round(Int, $(lower(e))))
  local bool = e -> :(OMBackend.CodeGeneration.boolValue($(lower(e))))
  local n = length(args)
  n == 4 && return Expr(:call, S, lower(args[1]), int(args[2]), int(args[3]), bool(args[4]))
  n == 2 && return Expr(:call, S, lower(args[1]), lower(args[2]))
  n == 3 || CodeGeneration.unsupported("String with $(n) arguments", args)
  local x = args[1]
  local ty = SimCode.typeOf(x)
  local value = if x isa SimCode.ENUM_LITERAL
    String(last(split(String(x.name), '.')))
  elseif ty isa SimCode.TYPE_ENUM && !isempty(ty.names)
    :($(ty.names)[round(Int, $(lower(x)))])
  elseif ty isa SimCode.TYPE_BOOL
    bool(x)
  elseif ty isa SimCode.TYPE_INTEGER
    int(x)
  else
    CodeGeneration.unsupported("String of a value whose type the expression does not give", x)
  end
  return Expr(:call, S, value, int(args[2]), bool(args[3]))
end

"""
    modelica_homotopy(actual, simplified)

Modelica: homotopy(actual, simplified) for initialization.
We return the actual expression (lambda=1 case).
"""
modelica_homotopy(actual, _) = actual

"""
In the equations, with the homotopy parameter λ: the actual expression at
λ = 1 (the simplified one is not used there, and may be anything), the
blend λ actual + (1 - λ) simplified below it.
"""
modelica_homotopy(actual, simplified, λ) = ifelse(λ >= 1, actual, λ * actual + (1 - λ) * simplified)

"""
    modelica_semiLinear(x, k_pos, k_neg)

Modelica: semiLinear(x, k_pos, k_neg) = if x >= 0 then k_pos*x else k_neg*x.
"""
modelica_semiLinear(x, k_pos, k_neg) = ifelse(x >= 0, k_pos * x, k_neg * x)

"""
    modelica_uriToFilename(uri) -> String

OpenModelica.Scripting.uriToFilename, which MSL's `Modelica.Utilities.Files.loadResource` calls (OpenModelica's
ModelicaServices; Buildings' `getAbsolutePath`): the file of a `modelica://Package.Sub/path` URI where the frontend
loaded the library from (`OMBackend.resolveModelicaURI`), the path of a `file://` URI, or the string itself. An existing
path as its real path (a directory with a trailing `/` where the URI has one), as omc's runtime
(`OpenModelica_uriToFilename_impl`). An error for an empty string, another scheme, or a `modelica://` URI that no
frontend resolves.
"""
function modelica_uriToFilename(uri::AbstractString)::String
  isempty(uri) && error("Malformed URI (got an empty string)")
  local path::String
  if startswith(lowercase(uri), "modelica://")
    local resolve::Function = CodeGeneration.OMBackend.resolveModelicaURI
    applicable(resolve, String(uri)) || error("Failed to look up URI $(uri): no frontend resolves it")
    path = resolve(String(uri))
  elseif startswith(lowercase(uri), "file://")
    path = String(chop(uri; head = 7, tail = 0))
  else
    occursin("://", uri) && error("Unknown URI schema: $(uri)")
    path = String(uri)
  end
  ispath(path) || return path
  local real::String = realpath(path)
  return (isdir(real) && endswith(uri, "/") && !endswith(real, "/")) ? real * "/" : real
end
