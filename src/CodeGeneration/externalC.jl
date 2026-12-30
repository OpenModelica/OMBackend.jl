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

#= External "C" functions that OMRuntimeExternalC does not have, from the C code of their
   Include annotation (Buildings' getTimeSpan.c: #include <getTimeSpan.c> with
   IncludeDirectory = "modelica://Buildings/Resources/C-Sources"): the code compiled to a
   shared library once (by its content), and OMRuntimeExternalC given a function of the
   name that ccalls it (in externalCModule()), with the C types of the Modelica declaration. The generated call
   then goes the way of the other external functions (namespaceifyExternalFunction).
   ModelicaError and the other utility functions resolve at load time from
   OMRuntimeExternalC's libModelicaExternalC (loaded RTLD_GLOBAL). A function that a library
   OMRuntimeExternalC ships defines (its Library annotation) is called there, not compiled. =#

"""
The string values of every key = "..." (or key = {"...", ...}) in an annotation (the
flat annotation has the default IncludeDirectory before the declared one).
"""
function _annotationStrings(ann::AbstractString, key::AbstractString)::Vector{String}
  local out = String[]
  for m in eachmatch(_ANNOTATION_VALUES[key], ann)
    for s in eachmatch(r"\"((?:[^\"\\]|\\.)*)\"", m.captures[1])
      push!(out, unescape_string(s.captures[1]))
    end
  end
  return out
end

"Per key of an annotation that is read (`_annotationStrings`): the pattern of its values, compiled once."
const _ANNOTATION_VALUES = Dict{String, Regex}(
  key => Regex("\\b" * key * "\\s*=\\s*(\\{[^}]*\\}|\"(?:[^\"\\\\]|\\\\.)*\")") for key in ("Library", "Include", "IncludeDirectory"))

#= The declarations of ModelicaUtilities.h that the callbacks library defines. =#
const _MODELICA_UTILITIES_H = """
#ifndef MODELICA_UTILITIES_H
#define MODELICA_UTILITIES_H
#include <stddef.h>
#include <stdarg.h>
#if defined(__cplusplus)
extern "C" {
#endif
void ModelicaMessage(const char *string);
void ModelicaFormatMessage(const char *string, ...);
void ModelicaVFormatMessage(const char *string, va_list args);
void ModelicaWarning(const char *string);
void ModelicaFormatWarning(const char *string, ...);
void ModelicaVFormatWarning(const char *string, va_list args);
void ModelicaError(const char *string);
void ModelicaFormatError(const char *string, ...);
void ModelicaVFormatError(const char *string, va_list args);
char* ModelicaAllocateString(size_t len);
char* ModelicaAllocateStringWithErrorReturn(size_t len);
#if defined(__cplusplus)
}
#endif
#endif
"""

"""
The shared library of the C code (cached by the code and its include directories).
"""
function _compileIncludeLibrary(code::String, dirs::Vector{String})::String
  local dir = joinpath(first(DEPOT_PATH), "omjl", "external-c")
  mkpath(dir)
  local key = string(hash((code, dirs)); base = 16)
  local lib = joinpath(dir, "lib" * key * (Sys.isapple() ? ".dylib" : Sys.iswindows() ? ".dll" : ".so"))
  isfile(lib) && return lib
  local src = joinpath(dir, "src" * key * ".c")
  write(src, code * "\n")
  write(joinpath(dir, "ModelicaUtilities.h"), _MODELICA_UTILITIES_H)
  local incs = String["-I" * dir]
  append!(incs, ["-I" * d for d in dirs])
  local undefinedFlag = Sys.isapple() ? `-undefined dynamic_lookup` : ``
  #= a new file, then moved: a library the process loaded is not overwritten in place
     (macOS kills a process whose mapped library's signature no longer matches) =#
  local tmp = lib * ".tmp" * string(getpid())
  local cmd = `cc -shared -fPIC -O1 -w $undefinedFlag $incs -o $tmp $src`
  try
    run(pipeline(cmd; stdout = devnull, stderr = joinpath(dir, "src" * key * ".log")))
  catch e
    e isa ProcessFailedException || rethrow()
    CodeGeneration.unsupported("an external C function whose Include code does not compile (" *
                          joinpath(dir, "src" * key * ".log") * ")", first(code, 200))
  end
  mv(tmp, lib; force = true)
  return lib
end

"""
The C type of a Modelica scalar type.
"""
function _cScalarType(t::SimCode.SType)
  t isa SimCode.TYPE_REAL && return :Cdouble
  t isa SimCode.DiscreteSType && return :Cint
  t isa SimCode.TYPE_STRING && return :Cstring
  #= an external object (its constructor's result, the other functions' argument): the
     C pointer (Buildings' weeklyScheduleInit, initArray, fileWriterInit) =#
  t isa SimCode.TYPE_COMPLEX && !t.isRecord && return :(Ptr{Cvoid})
  return nothing
end

"""
The Library annotation names of the Modelica Standard Library whose C functions are in OMRuntimeExternalC's
library (libModelicaExternalC holds what MSL builds as ModelicaExternalC, ModelicaStandardTables, ModelicaIO,
ModelicaMatIO and zlib).
"""
const SHIPPED_LIBRARY_NAMES = ("ModelicaExternalC", "ModelicaStandardTables", "ModelicaIO", "ModelicaMatIO", "zlib")

"""
The library OMRuntimeExternalC ships (its path), when a name of the Library annotation is one of
SHIPPED_LIBRARY_NAMES and the library defines the function: OMRuntimeExternalC has no Julia function
for every C function of the library (MSL's ModelicaInternal_mkdir; its Include, ModelicaInternal.h,
only declares it).
"""
function _shippedLibraryDefining(ann::AbstractString, cname::Symbol)::Union{String, Nothing}
  local lib::Union{String, Nothing} = OMRuntimeExternalC.libraryPath()
  lib === nothing && return nothing
  any(name -> name in SHIPPED_LIBRARY_NAMES, _annotationStrings(ann, "Library")) || return nothing
  local handle = Base.Libc.Libdl.dlopen(lib, Base.Libc.Libdl.RTLD_GLOBAL | Base.Libc.Libdl.RTLD_LAZY; throw_error = false)
  handle === nothing && return nothing
  return Base.Libc.Libdl.dlsym(handle, cname; throw_error = false) === nothing ? nothing : lib
end

"The shared library of the Include code of an external function's annotation; `nothing` where it has none."
function _includeLibrary(ann::AbstractString)::Union{Nothing, String}
  local includes::Vector{String} = _annotationStrings(ann, "Include")
  isempty(includes) && return nothing
  #= the default IncludeDirectory (modelica://Lib/Resources/Include) of a library not loaded,
     or one that does not exist, is no directory =#
  local dirs::Vector{String} = String[]
  for d::String in _annotationStrings(ann, "IncludeDirectory")
    #= where the frontend loaded the library from (OMFrontend's extension); a model of another frontend has none =#
    local resolve::Function = CodeGeneration.OMBackend.resolveModelicaURI
    local path::Union{Nothing, String} = applicable(resolve, d) ?
      CodeGeneration.OMBackend._tryOr(() -> resolve(d), nothing, :externalCIncludeDirectory; only = ErrorException) : nothing
    path !== nothing && isdir(path) && push!(dirs, path)
  end
  return _compileIncludeLibrary(join(includes, "\n"), dirs)
end

"""
    UsertabConstructor(constructor, library, kind)

A constructor of MSL's tables (`ModelicaStandardTables_CombiTable1D_init3`) in a model whose C code defines `usertab`
(`SimCode.USERTAB_MARK`), called in its place: a table given by a name and no file is the one `usertab` of `library`
returns (Modelica.Blocks.Tables: "statically stored in function usertab"), given to the constructor as the model's. MSL's
C code calls `usertab` itself, where the linker finds the user's; the library OMRuntimeExternalC ships has its own, an
error. `kind`: the interpolation asked for, 0 a time table, 1 of one input, 2 of two.
"""
struct UsertabConstructor <: Function
  constructor::Function
  library::String
  kind::Cint
end

"The table constructors by the interpolation `usertab` is asked for (`UsertabConstructor`)."
const USERTAB_KINDS = Dict{String, Cint}("ModelicaStandardTables_CombiTimeTable" => 0, "ModelicaStandardTables_CombiTable1D" => 1,
                                         "ModelicaStandardTables_CombiTable2D" => 2)

function (c::UsertabConstructor)(fileName::AbstractString, tableName::AbstractString, table, nRow::Integer, nColumn::Integer, rest...)
  (_isGivenName(tableName) && !_isGivenName(fileName)) || return c.constructor(fileName, tableName, table, nRow, nColumn, rest...)
  local values::Matrix{Float64} = _usertab(c.library, String(tableName), c.kind)
  return c.constructor("NoName", "NoName", values, size(values, 1), size(values, 2), rest...)
end

"Whether a table's or a file's name is given (ModelicaStandardTables.c's isValidName)."
_isGivenName(name::AbstractString)::Bool = name != "NoName" && !all(isspace, name)

"The table `name` of the function `usertab` in `library` (its interface: ModelicaStandardTables.c)."
function _usertab(library::String, name::String, kind::Cint)::Matrix{Float64}
  local f::Ptr{Cvoid} = Base.Libc.Libdl.dlsym(Base.Libc.Libdl.dlopen(library), :usertab)
  local dims::Vector{Cint} = zeros(Cint, 2)
  local columnWise::Base.RefValue{Cint} = Base.RefValue{Cint}(0)
  local data::Base.RefValue{Ptr{Cdouble}} = Base.RefValue{Ptr{Cdouble}}(C_NULL)
  local failed::Cint = ccall(f, Cint, (Cstring, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Ptr{Cdouble}}), name, kind, dims, columnWise, data)
  (failed == 0 && data[] != C_NULL) || error("usertab: no table \"$(name)\"")
  #= row by row, or column by column with the dimensions so too (`dim[0]` the columns) =#
  local stored::Matrix{Float64} = copy(unsafe_wrap(Matrix{Float64}, data[], (Int(dims[2]), Int(dims[1]))))
  return columnWise[] == 0 ? permutedims(stored) : stored
end

"The call `ex` of the external function `func`, by a `UsertabConstructor` where it constructs a table that `usertab` may give."
function _usertabCall(func::SimCode.EXTERNAL_MODELICA_FUNCTION, ex::Expr)::Expr
  local ann::String = func.external.annotation
  local mark::Union{Nothing, UnitRange{Int}} = findfirst(SimCode.USERTAB_MARK, ann)
  mark === nothing && return ex
  local library::Union{Nothing, String} = _includeLibrary(ann[(last(mark) + 1):end])
  library === nothing && return ex
  local call::Expr = ex.head === :(=) ? ex.args[2] : ex
  call.args[1] = UsertabConstructor(call.args[1], library, USERTAB_KINDS[first(split(func.external.name, "_init"))])
  return ex
end

"""
    ensureExternalC!(func) -> Symbol

The name the Julia function of an external C function goes by: its own, or for one defined here its own and a hash of its
library and its call (two models' functions of one name are each compiled from their Include: ModelicaTest's tables all
have a `mydummyfunc`, one of an array and one of a number). For an external "C" function (SimCode.EXTERNAL_MODELICA_FUNCTION) whose C function
OMRuntimeExternalC has no Julia function for: one that ccalls it in the library of its Library
annotation that OMRuntimeExternalC ships, or else compiled from the code of its Include.

A scalar output argument is the caller's `Ref` (generateExternalOutputAllocations), passed as
the pointer the C function writes (MSL ModelicaInternal_getenv's `content` and `exist`). A String
array is a `const char**`: an input as the strings' pointers, an output as pointers the C
function sets (strings of ModelicaAllocateString), read back into the caller's array
(ModelicaInternal_readFile's `stringVector`, ModelicaInternal_readDirectory's `names`).
"""
function ensureExternalC!(func::SimCode.EXTERNAL_MODELICA_FUNCTION)::Symbol
  local call = _externalCallExpr(func.external)
  local (resultVar, callExpr) = call.head === :(=) ? (call.args[1], call.args[2]) : (nothing, call)
  local cname = callExpr.args[1]
  isdefined(OMRuntimeExternalC, cname) && return cname
  local ann = func.external.annotation
  local lib = _shippedLibraryDefining(ann, cname)
  if lib === nothing
    lib = _includeLibrary(ann)
    lib === nothing && return cname
  end
  local vars = _externalVariables(func)
  local outputs = Set{Symbol}(_varSymbol(v) for v in func.outputs)
  local n::Int = length(callExpr.args) - 1
  local params = Vector{Symbol}(undef, n); local types = Vector{Any}(undef, n); local args = Vector{Any}(undef, n)
  local prep = Expr[]; local back = Expr[]
  for (k, a) in enumerate(@view callExpr.args[2:end])
    local p = Symbol("a", k)
    params[k] = p
    local v = a isa Symbol ? get(vars, a, nothing) : nothing
    if v !== nothing
      if _funcParamIsArray(v)
        local ct = _cScalarType(_funcParamElemType(v))
        (ct === nothing || ct == :(Ptr{Cvoid})) && CodeGeneration.unsupported("an external C function's array argument of this type", a)
        local c = Symbol("c", k)
        #= Modelica arrays are row-major in C =#
        local rowMajor = :(ndims($p) > 1 ? permutedims($p, ndims($p):-1:1) : $p)
        if ct === :Cstring
          #= the strings' pointers (a Julia String ends in a NUL); an output's set by the C function =#
          push!(prep, a in outputs ? :(local $c = fill(Ptr{UInt8}(C_NULL), length($p))) :
                                     :(local $c = Ptr{UInt8}[pointer(s) for s in $rowMajor]))
          types[k] = :(Ptr{Ptr{UInt8}}); args[k] = c
          if a in outputs
            local s = Symbol("s", k)
            push!(back, :(local $s = String[x == C_NULL ? "" : unsafe_string(x) for x in $c]))
            push!(back, :(ndims($p) > 1 ? ($p .= permutedims(reshape($s, reverse(size($p))), ndims($p):-1:1)) : ($p .= $s)))
          end
        else
          local jt = ct === :Cdouble ? :Float64 : :Cint
          push!(prep, :(local $c = Array{$jt}($rowMajor)))
          types[k] = :(Ptr{$jt}); args[k] = c
          a in outputs && push!(back, :(ndims($p) > 1 ? ($p .= permutedims($c, ndims($c):-1:1)) : ($p .= $c)))
        end
      else
        local ct = _cScalarType(v.ty)
        ct === nothing && CodeGeneration.unsupported("an external C function's argument of this type", a)
        if a in outputs
          #= the caller's Ref (generateExternalOutputAllocations) =#
          ct == :(Ptr{Cvoid}) && CodeGeneration.unsupported("an external C function's scalar output argument", a)
          types[k] = :(Ref{$ct}); args[k] = p
        else
          types[k] = ct; args[k] = ct === :Cdouble ? :(Float64($p)) : ct === :Cint ? :(Cint($p)) : p
        end
      end
    elseif a isa AbstractString
      types[k] = :Cstring; args[k] = p
    elseif a isa AbstractFloat
      types[k] = :Cdouble; args[k] = :(Float64($p))
    else
      #= an Integer literal or size(x, k) =#
      types[k] = :Cint; args[k] = :(Cint($p))
    end
  end
  local rt = resultVar === nothing ? :Cvoid :
    (resultVar isa Symbol && haskey(vars, resultVar) ? _cScalarType(vars[resultVar].ty) : nothing)
  rt === nothing && CodeGeneration.unsupported("an external C function's result of this type", func.external)
  local ccallExpr = Expr(:call, :ccall, Expr(:tuple, QuoteNode(cname), lib), rt === :Cstring ? :(Ptr{UInt8}) : rt,
                         Expr(:tuple, types...), args...)
  #= the arguments kept alive through the call: a String array's pointers point into its strings =#
  local body = quote
    $(prep...)
    local r = $(Expr(:macrocall, GlobalRef(Base.GC, Symbol("@preserve")), nothing, params..., ccallExpr))
    $(back...)
    return $(rt === :Cstring ? :(unsafe_string(r)) : rt === :Cvoid ? :nothing : :r)
  end
  local name::Symbol = Symbol(cname, "_", string(hash((lib, string(prep), string(ccallExpr), string(back))); base = 16))
  isdefined(externalCModule(), name) || Core.eval(externalCModule(), Expr(:function, Expr(:call, name, params...), body))
  return name
end

#= The functions ensureExternalC! defines: a module made at run time (OMRuntimeExternalC is
   a closed, precompiled module). =#
const _EXTERNAL_C_MODULE = Ref{Union{Module, Nothing}}(nothing)
function externalCModule()::Module
  local m = _EXTERNAL_C_MODULE[]
  m === nothing || return m
  m = Module(:OMJLExternalC)
  _EXTERNAL_C_MODULE[] = m
  return m
end
