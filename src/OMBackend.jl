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

module OMBackend
# Plots is a weak dependency: it is loaded here no more, the extension OMBackendPlotsExt adds the plot methods
# when the user loads Plots. On Windows Plots (and through it Glib's gettext runtime) must be loaded BEFORE any
# package that pulls in OMRuntimeExternalC, which OMBackend does: OMRuntimeExternalC loads its own bundled
# libintl-8.dll/libiconv-2.dll into the process, and if that happens first, Glib's libgio-2.0-0.dll later binds
# against the older gettext and fails to load with "the specified procedure could not be found" (OMBackend.jl#101).
# So `using Plots` goes before `using OMBackend` (OM and the tests of OMBackend do it).
const CURRENT_DIRECTORY = @__DIR__
include("$CURRENT_DIRECTORY/util.jl")
include("$CURRENT_DIRECTORY/globalConstants.jl")
include("$CURRENT_DIRECTORY/errorPolicy.jl")
#= The models kept for the session, within a memory limit. =#
include("$CURRENT_DIRECTORY/Cache/Cache.jl")
include("$CURRENT_DIRECTORY/BackendUtil/BackendUtil.jl")
include("$CURRENT_DIRECTORY/IR/Traversal.jl")
include("$CURRENT_DIRECTORY/IR/OMJLIR.jl")
include("$CURRENT_DIRECTORY/frontendInterface.jl")
include("$CURRENT_DIRECTORY/Backend/LowerUtil.jl")
include("$CURRENT_DIRECTORY/Backend/Passes/Passes.jl")
include("$CURRENT_DIRECTORY/SimCode/SimCode.jl")
include("$CURRENT_DIRECTORY/Runtime/Runtime.jl")
include("$CURRENT_DIRECTORY/CodeGeneration/CodeGeneration.jl")
#= In-backend MTK path (System construction + structural_simplify at translate
   time). Included after CodeGeneration so it can `import ..CodeGeneration`. =#
include("$CURRENT_DIRECTORY/CodeGeneration/IMTKGen.jl")
include("backendUtils.jl")
#= Finally add the API=#
include("backendAPI.jl")
include("Export/exportModel.jl")
using .CodeGeneration: ModelicaAssertionError, isStepControl, isEventCallback
using .SimCode: EliminationOptions
#= The public API: these names hold for all of 2.x (docs/src/api.md, test/publicAPITests.jl; 1.3.0 replaced printModel,
   modelToString and writeModelToFile with exportModel; 2.0.0 removed the names and keywords of 0.x that 1.0 renamed;
   2.2.0 added translate(lower, name; scalarize) for another frontend).
   Nothing is exported:
   call them as `OMBackend.name`. Every other name is internal and may change in any release. =#
public translate, BackendMode, IMTK_MODE, MTK_MODE, EliminationOptions, explainIndexReduction,
  scalarizedFallbackReason, canonicalName
public simulate, resimulate, getMTKProblem, defaultSolver, daeFallbackSolver, variableValues,
  eventCallbacks, isEventCallback, isStepControl, ModelicaAssertionError, plot
public withTunableParameters, withFixedParameters, isTunable, pristineParameters, buildId
public availableModels, exportModel, ExportFormat, JuliaSource, Executable
public clearCaches!, forgetModel
#= The modules of the source, for the error policy's programming errors. =#
_collectSourceModules!(@__MODULE__)
#= Precompile workload: warm shared MTK/OrdinaryDiffEq build+solve instances. =#
include("precompile.jl")
"The logging switches from the loading process's environment (`readLoggingSwitches!`), not the precompile cache's."
__init__() = readLoggingSwitches!()
end #=OMBackend=#
