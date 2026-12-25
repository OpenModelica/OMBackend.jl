#= The models of OMBackend's precompile workload (src/precompileModels/*.jls, `_precompileWarmupModels`), written again.

   Each file is the OMJLIR model a frontend hands to `OMBackend.translate(lower, name)`, serialized: here omc's
   frontend through OMCompiler.jl (OpenModelica/OMCompiler/Compiler/OpenModelica.rs/OMCompiler.jl), which needs the
   Rust port of omc (OPENMODELICAHOME: its install tree) and the Modelica Standard Library 4.1.0. The workload needs
   neither: it reads the files. A file no longer reads after a change of OMJLIR's types (the workload shows a ✗ line
   for it, test/precompileModelsTests.jl fails): run this again.

   In an environment with OMCompiler and this OMBackend:
     OPENMODELICAHOME=<install tree> julia --project=<env> utilities/harvestPrecompileModels.jl
   `<model>` omc scalarizes (its default); `<model>@kept` it gives with its arrays kept. =#
import OMCompiler, OMBackend, Serialization

"""
The models: MSL examples that are small as OMJLIR, over the libraries' kinds of equations, most with their arrays kept, as a
frontend gives them to `translate` (one scalarized, for that input). Each must take the array
code: the scalar code of a model with functions evaluates them into OMBackend.CodeGeneration (`compiledFunction`),
which is closed while OMBackend precompiles; the model's module is left unclosed and the image did not load (Blocks
Filter scalarized, Noise.UniformNoise: a segmentation fault in `jl_validate_binding_partition`, Julia 1.13.4).
"""
const MODELS = String[
  "Modelica.Blocks.Examples.PID_Controller@kept",                                    # blocks, events
  "Modelica.Blocks.Examples.InverseModel@kept",                                      # a DAE from inverted blocks
  "Modelica.Blocks.Examples.BooleanNetwork1@kept",                                   # Boolean and discrete equations
  "Modelica.Blocks.Examples.Filter@kept",                                            # arrays kept by the frontend
  "Modelica.Electrical.Analog.Examples.Rectifier@kept",                              # ideal diodes
  "Modelica.Electrical.Analog.Examples.OpAmps.ControlCircuit@kept",
  "Modelica.Electrical.Analog.Examples.CauerLowPassSC@kept",                         # many switching events
  "Modelica.Electrical.Digital.Examples.Counter3@kept",                              # discrete logic, when-equations
  "Modelica.Electrical.Machines.Examples.DCMachines.DCPM_Start@kept",
  "Modelica.Electrical.Machines.Examples.SynchronousMachines.SMPM_Inverter@kept",    # polyphase arrays, reductions
  "Modelica.Electrical.PowerConverters.Examples.DCDC.HBridge.HBridge_DC_Drive@kept", # samples, algebraic loops
  "Modelica.Mechanics.Rotational.Examples.First@kept",
  "Modelica.Mechanics.Rotational.Examples.CoupledClutches@kept",                     # friction: mixed systems
  "Modelica.Mechanics.Translational.Examples.Friction@kept",
  "Modelica.Mechanics.MultiBody.Examples.Elementary.Pendulum",                       # scalarized: MultiBody, index reduction
  "Modelica.Mechanics.MultiBody.Examples.Elementary.DoublePendulum@kept",
  "Modelica.Mechanics.MultiBody.Examples.Loops.Fourbar1@kept",                       # a kinematic loop
  "Modelica.Thermal.HeatTransfer.Examples.TwoMasses@kept",
  "Modelica.Thermal.FluidHeatFlow.Examples.SimpleCooling@kept",
  "Modelica.Fluid.Examples.Tanks.EmptyTanks@kept",                                   # media functions
  "Modelica.Fluid.Examples.TraceSubstances.RoomCO2@kept",                            # functions with loops and records
  "Modelica.StateGraph.Examples.ControlledTanks@kept",                               # Boolean arrays, when-equations of them
]

function harvest(out::String = joinpath(dirname(@__DIR__), "src", "precompileModels"))::Nothing
  mkpath(out)
  foreach(rm, filter(endswith(".jls"), readdir(out; join = true)))
  for spec in MODELS
    local kept::Bool = endswith(spec, "@kept")
    local model::String = kept ? spec[1:(end - 5)] : spec
    local fm = OMCompiler.instantiate(model; libraries = ["Modelica 4.1.0"], scalarize = !kept)
    local ir::OMBackend.OMJLIR.Model = OMCompiler.LowerFlatModel.lowerFlatModel(fm.model, fm.functions)
    local path::String = joinpath(out, string(model, kept ? ".kept" : "", ".jls"))
    Serialization.serialize(path, ir)
    println(rpad(basename(path), 90), lpad(filesize(path) ÷ 1024, 6), " kB")
  end
  return nothing
end

harvest()
