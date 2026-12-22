#= Helpers of the array path tests (arrayPathTests.jl, arrayPathRoutesTests.jl): the models of Models/ArrayPath.mo and
   of Modelica texts translated on either route. =#
const ARRAY_PATH_FILE = joinpath(@__DIR__, "Models", "ArrayPath.mo")
#= `modelica://ArrayPath/...` (a test's data file) in the directory of ArrayPath.mo, as `OMFrontend.loadLibrary` would
   register it =#
OMFrontend.LIBRARY_ROOTS["ArrayPath"] = dirname(ARRAY_PATH_FILE)
const _ARRAY_PATH_SCODE = Ref{Any}(nothing)

function _arrayPathTranslate(model::String; scalarized::Bool)
  _ARRAY_PATH_SCODE[] === nothing &&
    (_ARRAY_PATH_SCODE[] = OMFrontend.translateToSCode(OMFrontend.parseFile(ARRAY_PATH_FILE)))
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(model, _ARRAY_PATH_SCODE[]; scalarize = scalarized)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = scalarized)
  return OMBackend.canonicalName(model)
end

#= A test's own models written beside it, `Modelica"""..."""` (the parser package: parsed when this file is loaded), for
   `_bothWaysOf`; the models of Models/ArrayPath.mo are those of the tests before. =#
const var"@Modelica_str" = OMFrontend.OpenModelicaParser.var"@Modelica_str"

"The model `model` of the Modelica text `program` translated (as `_arrayPathTranslate`); its name."
function _translateProgram(program, model::String; scalarized::Bool)::String
  local scode = OMFrontend.translateToSCode(program)
  local (fm, cache) = OMFrontend.instantiateSCodeToFM(model, scode; scalarize = scalarized)
  OMBackend.translate(fm; functionList = OMFrontend.cacheToFunctionList(cache), scalarize = scalarized)
  return OMBackend.canonicalName(model)
end

"Whether the model `name` took the array code with its arrays kept: not that of its elements, for which the refusal of its arrays stays recorded."
_arrayPathTaken(name) = name in OMBackend.ARRAY_PRESERVE_DE_MODELS && !haskey(OMBackend.ARRAY_PATH_REASONS, name)
_values(sol, names) = [OMBackend.variableValues(sol, n)[end] for n in names]
