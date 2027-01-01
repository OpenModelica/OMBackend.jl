#= /*
* This file is part of OpenModelica.
*
* Copyright (c) 1998-2027, Open Source Modelica Consortium (OSMC),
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
  Author: John Tinnerholm
=#
import ..OMBackend
import .AlgorithmicCodeGeneration

#= Size of each emitted helper chunk in `decompose*` and `generate*Block` paths.
   Tunable at runtime via `OMBackend.CodeGeneration.CHUNK_SIZE[] = N`. =#
const CHUNK_SIZE = Ref{Int}(50)

#= Julia-AST symbols used by the discrete-dummy demotion pattern matchers in
   ODE_MODE_MTK_MODEL_GENERATION. Promoted to module-level constants so a
   rename upstream (e.g. `floor` → `modelica_floor`) is a single-line change
   here instead of a scatter-hunt across closures. =#
const DERIVATIVE_HEADS        = (:der, :D)
const INTEGER_DEF_HEADS       = (:integer, :modelica_integer, :floor)
const COMPARISON_OPS          = (:<, :<=, :>, :>=, :(==), :(!=))
const IFELSE_HEAD             = :ifelse
const CONST_TABLE_LOOKUP_HEAD = :constTableLookup

"""
    evalGeneratedFunctions!(modelName, functions)

For `ODE_MODE_MTK_MODEL_GENERATION`: `eval` each generated Modelica
function body in OMBackend. Each binds the function's name to its wrapper
(createModelicaFunctionWrapper), which makes a term of a call with a
symbolic argument; nothing is registered with Symbolics. (A
`@register_symbolic` of the bound name failed, "already has a value", after
expanding 3^n methods for n arguments: 25 GB for a Fluid function with its
records flattened.)

The eval must happen here (not at simulate time) because subsequent codegen
phases need the function bindings to exist when they construct symbolic
equation expressions.

On function-eval failure, the offending generated source is dumped to
`/tmp/om_bad_function.jl` and the error rethrown.
"""
function evalGeneratedFunctions!(modelName::String, functions::Vector{Expr})
  #= Under another package's precompile (OMJL's workload), eval'ing the model's generated Modelica
     functions into the already-closed `CodeGeneration` module is rejected by Julia ("breaks incremental
     compilation"). Skip the eval + registration here: the codegen that PRODUCED `functions`
     has already run (so its method instances are warmed for the bake), and a real runtime
     translate registers them normally — the guard is precompile-only. Mirrors the
     guard in generateIMTKCode (IMTKGen.jl). =#
  if OMBackend.evaluationRejected(@__MODULE__)
    return nothing
  end
  for f in functions
    try
      eval(f)
    catch e
      local dumpPath = "/tmp/om_bad_function.jl"
      try
        open(dumpPath, "w") do io
          println(io, "# Offending generated function. Eval error: ", sprint(showerror, e))
          println(io, "# Model: $modelName")
          println(io, string(Base.remove_linenums!(deepcopy(f))))
        end
        @error "Generated Modelica-function eval failed; dumped Julia source for inspection" modelName error=sprint(showerror, e) dumpPath
      catch ioErr
        @error "Generated function eval failed, also failed to dump" modelName error=sprint(showerror, e) ioErr
      end
      rethrow(e)
    end
  end
  return nothing
end

"""
    ClassifiedVariables

Result of `classifyVariables` — every simvar in `simCode.stringToSimVarHT`
bucketed by `varKind`, plus the StateSelect priority pairs MTK needs.

The buckets are deliberately the names downstream phases use, so the
unpacking at the call site reads as a phase index.
"""
struct ClassifiedVariables
  stateVariables        :: Vector{String}
  algebraicVariables    :: Vector{String}
  discreteVariables     :: Vector{String}
  parameters            :: Vector{String}
  arrayParameters       :: Vector{String}
  stateDerivatives      :: Vector{String}
  dataStructureVariables:: Vector{String}
  statePriorityPairs    :: Vector{Tuple{Symbol, Int}}
end

"""
    classifyVariables(simCode) -> ClassifiedVariables

For `ODE_MODE_MTK_MODEL_GENERATION`: walk `simCode.stringToSimVarHT`
once and bucket each variable by its `varKind`. An `ALG_VARIABLE` is algebraic, unless a
when-equation sets it (`SC.whenAssignedNames`): then discrete.

Also extracts the per-variable `StateSelect` annotation (`NEVER`,
`AVOID`, `PREFER`, `ALWAYS`) into MTK state-priority pairs, but only for
variables that will become real MTK unknowns (states / algebraic / occ /
array). Helper parameters like `*_start` may carry stateSelect from
source attributes but never become MTK variables, so emitting a priority
for them would `UndefVarError` at the batched eval.
"""
function classifyVariables(simCode::SC.SIM_CODE)::ClassifiedVariables
  local stateVariables         = String[]
  local algebraicVariables     = String[]
  local discreteVariables      = String[]
  local parameters             = String[]
  local arrayParameters        = String[]
  local stateDerivatives       = String[]
  local dataStructureVariables = String[]
  local statePriorityPairs     = Tuple{Symbol, Int}[]
  local whenTargets = SC.whenAssignedNames(simCode)
  for (varName, (_, var)) in simCode.stringToSimVarHT
    local varType = var.varKind
    if varType isa SC.INPUT
      unsupported("INPUT variable", varName)
    elseif varType isa SC.STATE || SC.isArrayAlgebraic(var)
      push!(stateVariables, varName)
    elseif SC.isArrayParameter(var)
      push!(arrayParameters, varName)
    elseif varType isa SC.PARAMETER
      push!(parameters, varName)
    elseif varType isa SC.DISCRETE
      push!(discreteVariables, varName)
    elseif varType isa SC.ALG_VARIABLE
      #= An algebraic variable a when sets is a discrete (`classifyAdditionalDiscretes` makes them
         so, but not in a model with structural modes or translated again at its changes). =#
      varName in whenTargets ? push!(discreteVariables, varName) : push!(algebraicVariables, varName)
    elseif varType isa SC.DATA_STRUCTURE
      push!(dataStructureVariables, varName)
    elseif varType isa SC.STATE_DERIVATIVE
      push!(stateDerivatives, varName)
    end
    #= String parameters are non-numeric; excluded from MTK parameter system. =#
    #= StateSelect → MTK state_priority, only on actual MTK unknowns. =#
    local priority = var.elementType isa SC.TYPE_REAL ? get(STATE_PRIORITIES, something(var.attributes.stateSelect, :default), nothing) : nothing
    if priority !== nothing && varType isa Union{SC.STATE, SC.ALG_VARIABLE}
      push!(statePriorityPairs, (Symbol(varName), priority))
    end
  end
  return ClassifiedVariables(stateVariables, algebraicVariables,
                             discreteVariables,
                             parameters, arrayParameters,
                             stateDerivatives, dataStructureVariables,
                             statePriorityPairs)
end

"MTK's state_priority of a StateSelect (none for `default`)."
const STATE_PRIORITIES = Dict{Symbol, Int}(:never => -10, :avoid => -2, :prefer => 2, :always => 10)

"""
    buildIfEquationEventDecl(events::Vector{Expr}) -> Expr

Wrap the collected `SymbolicContinuousCallback` expressions in the
`events = ...` assignment that the generated model module expects.
`Base.invokelatest` is needed because the event exprs reference variables
created via `eval` earlier in the model function body, so they must run
in the new world age.
"""
function buildIfEquationEventDecl(events::Vector{Expr})::Expr
  isempty(events) && return :(events = [])
  return :(events = Base.invokelatest(() -> [$(events...)]))
end

"""
    collectIrreducibleSymbols(simCode, conditionalEquations,
                              stateVariables, algebraicVariables)
        -> Vector{Symbol}

Build the list of variable symbols that MTK's tearing pass must NOT
eliminate. Sources:

1. `simCode.irreducibleVariables` — names the SimCode pass already flagged.
2. The LHS of every `ifEq_tmpN ~ ifelse(...)` conditional equation —
   if MTK eliminates the LHS, the if-equation lowering breaks.
3. Variables with `fixed = true` (a start, or the default one) — the init
   constraint emitted by `getFixedStartConstraintsMTK` must land on a
   surviving unknown, so the symbol cannot be torn.

ifCond discrete parameters are NOT in this list: they are parameters,
not unknowns, so MTK never tries to eliminate them in the first place.
"""
function collectIrreducibleSymbols(simCode::SC.SIM_CODE,
                                   conditionalEquations::Vector{Expr},
                                   stateVariables::Vector{String},
                                   algebraicVariables::Vector{String})::Vector{Symbol}
  #= Sort: `irreducibleVariables` is an unordered collection, and this list feeds
     structural_simplify's tearing — a non-deterministic order yields a
     non-deterministic (occasionally unsolvable) reduced system. =#
  local syms = Symbol[Symbol(vn) for vn in sort!(collect(simCode.irreducibleVariables))]
  for ceq in conditionalEquations
    if ceq isa Expr && ceq.head === :call && length(ceq.args) >= 2
      local lhs = ceq.args[2]
      lhs isa Symbol && push!(syms, lhs)
    end
  end
  local seen::Set{Symbol} = Set{Symbol}(syms)
  for vn in fixedStartVarNames(vcat(stateVariables, algebraicVariables), simCode)
    local sym::Symbol = Symbol(vn)
    sym in seen || (push!(seen, sym); push!(syms, sym))
  end
  return syms
end

"""
    whenConditionDiscreteSyms(simCode) -> OrderedSet{Symbol}

Names of DISCRETE variables referenced in any when-equation condition. The
generated DiscreteCallback condition reads each by its own name from the state
vector, so these must not be aliased away by relay elimination.
"""
function whenConditionDiscreteSyms(simCode::SC.SIM_CODE)::OrderedSet{Symbol}
  local out = OrderedSet{Symbol}()
  local ht = simCode.stringToSimVarHT
  for weq in simCode.whenEquations
    local stmts = weq.whenEquation
    while stmts !== nothing
      for nm in SC.allCrefNames(stmts.condition)
        local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, nm, nothing)
        (entry !== nothing && SC.isDiscrete(last(entry))) && push!(out, Symbol(nm))
      end
      stmts = stmts.elsewhenPart
    end
  end
  return out
end

"""
    whenAssignedDiscreteSyms(simCode) -> OrderedSet{Symbol}

Names of the DISCRETE variables a when-equation assigns: the representative of their relay component (`i = Integer(e)`
of a when's `e`). The component's start is theirs (relayed away, `e`'s fixed start `E.one` gave way to `i`'s default
0) and the callbacks write them.
"""
function whenAssignedDiscreteSyms(simCode::SC.SIM_CODE)::OrderedSet{Symbol}
  local out = OrderedSet{Symbol}()
  local ht = simCode.stringToSimVarHT
  for weq in simCode.whenEquations
    local stmts = weq.whenEquation
    while stmts !== nothing
      for st in stmts.body
        (st isa SC.ASSIGN && st.left isa SC.EXP_CREF) || continue
        local nm::String = SC.crefName(st.left.cref)
        local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(ht, nm, nothing)
        (entry !== nothing && SC.isDiscrete(last(entry))) && push!(out, Symbol(nm))
      end
      stmts = stmts.elsewhenPart
    end
  end
  return out
end

"""
    substituteRelayAliasesInWhens(simCode, relayAliases) -> simCode

Re-point when-equation reads of relay-eliminated leaf names at the surviving
representative, so the generated callbacks read surviving unknowns.
"""
function substituteRelayAliasesInWhens(simCode::SC.SIM_CODE, relayAliases::Dict{Symbol, Symbol})::SC.SIM_CODE
  isempty(relayAliases) && return simCode
  local wanted = OrderedSet{String}(string(k) for k in keys(relayAliases))
  #= The type of each name the whens read, for its representative's reference. =#
  local tyOf = Dict{String, SC.SType}()
  local collectTy = (@nospecialize(e::SC.Exp)) -> SC.foreachExp(e) do @nospecialize(x::SC.Exp)
    x isa SC.EXP_CREF || return
    local nm = SC.crefName(x.cref)
    (nm in wanted && !haskey(tyOf, nm)) && (tyOf[nm] = x.ty)
  end
  for weq in simCode.whenEquations
    local stmts = weq.whenEquation
    while stmts !== nothing
      collectTy(stmts.condition)
      for st in stmts.body
        st isa SC.ASSIGN && (collectTy(st.left); collectTy(st.right))
        st isa SC.REINIT && collectTy(st.value)
      end
      stmts = stmts.elsewhenPart
    end
  end
  local replacements = SC.Replacements()
  for (k, r) in relayAliases
    local ty = get(tyOf, string(k), nothing)
    ty === nothing && continue
    local entry::Union{Nothing, Tuple{Int, SC.SIMVAR}} = get(simCode.stringToSimVarHT, string(r), nothing)
    replacements[string(k)] = SC.Replacement(SC.EXP_CREF(SC.SimCref(Symbol(r), Int[], entry === nothing ? nothing : last(entry).ref), ty), false, false)
  end
  isempty(replacements) && return simCode
  return SC.update(simCode; whenEquations = SC.WHEN_EQUATION[SC.WHEN_EQUATION(SC.substitute(w.whenEquation, replacements), w.source, w.attr)
                                                              for w in simCode.whenEquations])
end

#= ---- ODEProblem-construction strategies ----

   At codegen time the function picks one of three strategies for building
   the SciML ODEProblem. Each strategy lives in its own emitter so the
   WHY-comment for each lives next to the code it justifies, and the
   final call site reads as `problem = $(emitProblemConstruction(...))`. =#

"""
    emitDirectRHSProblem()

Strategy 1: build the problem via `OMBackend.CodeGeneration.buildDirectRHSProblem`.
Used when `useDirectRHS == true`. Skips MTK's standard `ODEProblem`
constructor in favor of the direct-RHS path.
"""
emitDirectRHSProblem() = :(
  problem = OMBackend.CodeGeneration.buildDirectRHSProblem(
    reducedSystem, finalInitialValues, pars, tspan, callbacks;
    liftedDiscretes = (@isdefined(LIFTED_DISCRETES) ? LIFTED_DISCRETES : String[]),
    freeParameters = (@isdefined(FREE_PARAMETERS) ? FREE_PARAMETERS : String[]),
    assignedParameters = (@isdefined(ASSIGNED_PARAMETERS) ? ASSIGNED_PARAMETERS : String[]),
    userPins = (@isdefined(USER_PINS) ? USER_PINS : String[]),
    discreteVariables = (@isdefined(DISCRETE_VARIABLES) ? DISCRETE_VARIABLES : String[]),
    tunableParameters = (@isdefined(TUNABLE_NAMES) ? TUNABLE_NAMES : String[]),
    initRelations = (@isdefined(_ifInitLiterals) ? _ifInitLiterals : Any[]),
    initClusters = (@isdefined(_initDiscreteClusters) ? _initDiscreteClusters : Any[]),
    discreteStarts = (@isdefined(LIFTED_DISCRETE_STARTS) ? LIFTED_DISCRETE_STARTS : Dict{String, Float64}()))
)

"""
    emitStructuralTransitionProblem()

Strategy 2: structural-transition submodel. The codegen-time decision is
already made — we know we should skip MTK's initialization problem — but
the choice between pure-ODE and DAE paths depends on the mass matrix,
which only exists at simulate time. So this emitter returns an `Expr`
that dispatches at runtime:

- Pure ODE (identity mass matrix): all unknowns are differential, no
  constraints to solve. Provide u0 for ALL unknowns (filling algebraic
  defaults via `buildDefaultGuesses` at 0.0) and skip the initialization
  solver. Preserves the fast path for models such as BouncingBall and
  FreeFall.
- DAE (singular mass matrix, e.g. Pendulum with algebraic `x = L*sin(phi)`
  constraints): `splitInitialValues` has already pinned explicit-start
  algebraic IVs as hard u0 and registered 0.0 soft guesses for uncovered
  differential states on `reducedSystem.guesses`. Pass only
  `finalInitialValues` as u0 and let MTK's initializer solve the algebraic
  residuals consistently. Injecting `_missingU0` as hard u0 here would
  override the guesses (e.g. phi=0 instead of phi=3π/4) and silently
  violate the constraint, so it must not be merged.
"""
emitStructuralTransitionProblem() = quote
  local _isPureODE = Base.invokelatest(
    OMBackend.CodeGeneration.isPureODESystem, reducedSystem)
  if _isPureODE
    local _missingU0 = Base.invokelatest(
      OMBackend.CodeGeneration.buildDefaultGuesses, reducedSystem, finalInitialValues, initialValues)
    problem = ModelingToolkit.ODEProblem(reducedSystem,
                                         merge(Dict(finalInitialValues), _missingU0, pars),
                                         tspan;
                                         callback = callbacks,
                                         warn_initialize_determined = false,
                                         build_initializeprob = false)
  else
    problem = ModelingToolkit.ODEProblem(reducedSystem,
                                         merge(Dict(finalInitialValues), pars),
                                         tspan;
                                         callback = callbacks,
                                         warn_initialize_determined = false)
  end
end

"""
    compositeProblemConstruction(defaultMode::Bool) -> Expr

The composite model's problem (`compositeProblem`) in a VSS model's function, from the initial mode's (`subModel`,
built from `reducedSystem` with `finalInitialValues`, `initialValues` and `pars`) with the structural callbacks
(`callbackSet`) after its own. A model without explicit modes (`defaultMode`, a recompilation's) has the model itself
as its mode, built as the composite is (`emitStructuralTransitionProblem`): the mode's problem remade with the
callbacks, not built a second time. Explicit modes are built as models of their own (their initialization solved:
`emitInitSolveDAEProblem`): the composite is built from the mode's system as `emitStructuralTransitionProblem` builds
it.
"""
function compositeProblemConstruction(defaultMode::Bool)::Expr
  defaultMode && return quote
    compositeProblem = ModelingToolkit.SciMLBase.remake(subModel;
      callback = OMBackend.CodeGeneration._joinCallbacks(get(subModel.kwargs, :callback, nothing), callbackSet...),
      lazy_initialization = true)
  end
  #= Dispatch on the mass matrix of the initial submodel exactly like the submodel builder does: pure ODE takes the
     fast fill-all-u0 / skip-initializer path; DAE routes finalInitialValues as hard u0 while letting the initializer
     use reducedSystem.guesses (already populated by splitInitialValues) to solve algebraic residuals such as
     x = L*sin(phi) for the Pendulum. Injecting _compositeGuesses as hard u0 for a DAE submodel would pin phi = 0 and
     silently violate the constraint. =#
  return quote
    local _compositeIsPureODE = Base.invokelatest(OMBackend.CodeGeneration.isPureODESystem, reducedSystem)
    if _compositeIsPureODE
      local _compositeGuesses = Base.invokelatest(
        OMBackend.CodeGeneration.buildDefaultGuesses, reducedSystem, finalInitialValues, initialValues)
      compositeProblem = ModelingToolkit.ODEProblem(reducedSystem, merge(Dict(finalInitialValues), _compositeGuesses, pars),
                                                    tspan; callback = callbackConditions,
                                                    warn_initialize_determined = false, build_initializeprob = false)
    else
      compositeProblem = ModelingToolkit.ODEProblem(reducedSystem, merge(Dict(finalInitialValues), pars), tspan;
                                                    callback = callbackConditions, warn_initialize_determined = false)
    end
  end
end

"""
    emitInitSolveDAEProblem()

Strategy 3: standard DAE-with-init-solver. Force MTK to build the
initialization problem and solve as NLS so algebraic states pinned via
`initialization_eqs` are honoured even when system algebraic residuals
would otherwise pull them to a different consistent root. Without
`fully_determined = false` MTK can sacrifice a `var ~ start` init
residual against many algebraic residuals; without
`build_initializeprob = true` MTK may skip the init solve entirely and
leave `prob.u0` inconsistent with the init eqs.
"""
emitInitSolveDAEProblem() = :(
  problem = ModelingToolkit.ODEProblem(reducedSystem,
                                       merge(Dict(finalInitialValues), pars),
                                       tspan;
                                       callback = callbacks,
                                       warn_initialize_determined = false,
                                       build_initializeprob = true,
                                       fully_determined = false)
)

"""
    emitProblemConstruction(useDirectRHS::Bool, skipInitializeProb::Bool) -> Expr

Pick the right ODEProblem-construction `Expr` for the codegen-time strategy
combination. Three mutually exclusive strategies; see
`emitDirectRHSProblem`, `emitStructuralTransitionProblem`,
`emitInitSolveDAEProblem` for the WHY of each.
"""
function emitProblemConstruction(useDirectRHS::Bool, skipInitializeProb::Bool)::Expr
  useDirectRHS         && return emitDirectRHSProblem()
  skipInitializeProb   && return emitStructuralTransitionProblem()
  return emitInitSolveDAEProblem()
end

"""
    SimCodeKind(name, category, irKind, irOrigin)

What an MTK variable is in the simulation code, as Symbolics metadata the generated model sets where it declares
its variables: the variable's name, its SimCode category (the type of `SIMVAR.varKind`: STATE, ALG_VARIABLE,
DISCRETE, ...), its OMJLIR kind (`SIMVAR.irKind`: ALGEBRAIC_DER, DUMMY_DER, ...) and its OMJLIR origin (`:model`, or
the pass that introduced it). Immutable values only: the generated code's hash, which decides whether a translate
reuses the compiled module, stays the same for the same model.
"""
struct SimCodeKind
  name::Symbol
  category::Type{<:SC.SimVarType}
  irKind::Union{Nothing, SC.IR.VariableKind}
  irOrigin::Union{Nothing, Symbol}
end

"""
    simCodeKind(u) -> Union{Nothing, SimCodeKind}

What the MTK variable `u` is in the simulation code; `nothing` for a variable the code generation or MTK made
(MTK's derivative variables `xˍt`, if-equation and relation variables). A variable MTK derives from a declared one
keeps its metadata (Symbolics' `rename`: `xˍt` from `x`), so the kind is `u`'s only where it names `u`.
"""
function simCodeKind(@nospecialize(u))::Union{Nothing, SimCodeKind}
  local x = Symbolics.unwrap(u)
  local k::Union{Nothing, SimCodeKind} = SymbolicUtils.getmetadata(x, SimCodeKind, nothing)
  return k !== nothing && variableName(x) == String(k.name) ? k : nothing
end

"""
Symbolics metadata of the parameters the generated model declares for its if-equations' conditions (`ifCond…`,
`generateDiscreteIfCondDeclaration`).
"""
struct IfConditionParameter end

"Whether `p` is a parameter the generated model declared for an if-equation's condition."
isIfConditionParameter(@nospecialize(p))::Bool =
  SymbolicUtils.getmetadata(Symbolics.unwrap(p), IfConditionParameter, false)

"""
    simCodeKinds(simCode) -> Vector{Tuple{Symbol, SimCodeKind}}

Each variable of the simulation code by name with what it is there (`SimCodeKind`), for the generated model's
declarations.
"""
simCodeKinds(simCode::SC.SIM_CODE)::Vector{Tuple{Symbol, SimCodeKind}} =
  Tuple{Symbol, SimCodeKind}[(Symbol(name), SimCodeKind(Symbol(name), typeof(v.varKind), v.irKind, v.irOrigin))
                             for (name, (_, v)) in simCode.stringToSimVarHT]

"""
    simCodeKindsExpr(simCode) -> Expr

Code that builds `simCodeKinds(simCode)`, for the generated model: exported (`exportModel`), it is Julia that
parses, where the values themselves print in OMJLIR's notation.
"""
function simCodeKindsExpr(simCode::SC.SIM_CODE)::Expr
  local entries::Vector{Expr} = Expr[:(($(QuoteNode(n)), $(_constructorExpr(k)))) for (n, k) in simCodeKinds(simCode)]
  return :(Tuple{Symbol, OMBackend.CodeGeneration.SimCodeKind}[$(entries...)])
end

"The constructor call of a `SimCodeKind`, its category and OMJLIR kind by their qualified names."
_constructorExpr(k::SimCodeKind)::Expr =
  :(OMBackend.CodeGeneration.SimCodeKind($(QuoteNode(k.name)), OMBackend.SimCode.$(nameof(k.category)),
                                         $(_constructorExpr(k.irKind)), $(QuoteNode(k.irOrigin))))
_constructorExpr(::Nothing)::Nothing = nothing
_constructorExpr(k::SC.IR.VariableKind)::Expr =
  Expr(:call, :(OMBackend.OMJLIR.$(nameof(typeof(k)))),
       (_literalExpr(getfield(k, f)) for f in fieldnames(typeof(k)))...)
_literalExpr(x::Symbol)::QuoteNode = QuoteNode(x)
_literalExpr(x::Union{Nothing, Bool, Int})::Union{Nothing, Bool, Int} = x

"""
    defaultSolverFor(solver, problem, reducedSystem, eventTriggers, hasWhens) -> solver

Switch the Rosenbrock default (Rodas5P) to FBDF for the DAE shapes where
Rosenbrock mass-matrix stepping is brittle: purely algebraic systems, and,
in a model without when-equations, algebraic rows of the model's discrete
variables (`simCodeKind`; not the event-trigger discretes `eventTriggers`, which
the DiscreteCallbacks latch). Brake reaches a consistent
initial residual, but Rodas5P aborts at once with dt_epsilon/NaN while FBDF
advances the same mass-matrix problem. With when-equations the callbacks keep
the discretes consistent, and FBDF's post-event re-initialization collapses
dt at the first event. A solver the user chose is kept. Runs here rather than
in the generated module, where a model variable (`count`) shadows Base.
"""
function defaultSolverFor(solver, problem, reducedSystem, eventTriggers::AbstractSet{Symbol}, hasWhens::Bool)
  local ODECore::Module = OrdinaryDiffEq.OrdinaryDiffEqCore
  solver isa Union{ODECore.OrdinaryDiffEqRosenbrockAlgorithm, ODECore.OrdinaryDiffEqRosenbrockAdaptiveAlgorithm} || return solver
  local name::String = string(nameof(typeof(solver)))
  local n = problem.u0 === nothing ? 0 : length(problem.u0)
  local mm = problem.f.mass_matrix
  #= UniformScaling (pure ODE) reads 1 on the diagonal. =#
  local nDiff = count(i -> mm[i, i] != 0, 1:n)
  if nDiff == 0
    @info "[MTK GEN: solver] zero differential states detected, switching default $(name) -> FBDF for purely-algebraic DAE"
    return OMBackend.daeFallbackSolver()
  end
  (hasWhens || nDiff == n) && return solver
  local unknowns::Vector = ModelingToolkit.unknowns(reducedSystem)
  for i in 1:min(n, length(unknowns))
    (mm[i, i] == 0 && _isModelDiscrete(unknowns[i], eventTriggers)) || continue
    @info "[MTK GEN: solver] algebraic rows involving generated discrete variables detected in mass-matrix system; switching default $(name) -> FBDF"
    return OMBackend.daeFallbackSolver()
  end
  return solver
end

"Whether the unknown `u` is a discrete variable of the model that is not one of the `eventTriggers` (`defaultSolverFor`)."
function _isModelDiscrete(@nospecialize(u), eventTriggers::AbstractSet{Symbol})::Bool
  local k::Union{Nothing, SimCodeKind} = simCodeKind(u)
  return k !== nothing && k.category === SC.DISCRETE && !(ModelingToolkit.getname(u) in eventTriggers)
end

"""
    defaultInitializeKwargs(problem, kwargs, tableClusters) -> NamedTuple

The DAE initialization of a solve when the caller chose none, as the event
re-solve's stages and acceptance (`StartReinit`). Table-cluster models: Newton with
finite differences (`tableClusterInitAlg`). Otherwise, for
a problem without an initialization problem (OMJL solves the initial values
itself): BrownFullBasicInit at the solve's abstol, which OrdinaryDiffEq used by
default before OrdinaryDiffEqCore 4 (alone it held the raw residual to the abstol: MSL
TanksWithEmptyingPipe2). The default since then only checks u0, and fails where
OMJL's initial values leave a residual in an algebraic equation (the PID models of
PIDDecomposition.mo). It is also the re-solve at the events of a callback without
its own (`_mergeableReinit`).
"""
function defaultInitializeKwargs(problem, kwargs, tableClusters::Bool)
  haskey(kwargs, :initializealg) && return (;)
  tableClusters && return (; initializealg = StartReinit(tableClusterInitAlg()))
  ModelingToolkit.SciMLBase.has_initializeprob(problem.f) && return (;)
  #= A caller's abstol per unknown: NonlinearSolve takes a scalar (a vector
     was a MethodError in its termination check). =#
  local abstol = get(kwargs, :abstol, 1.0e-6)
  return (; initializealg = StartReinit(DiffEqBase.BrownFullBasicInit(abstol isa Number ? abstol : minimum(abstol))))
end

"""
    defaultToleranceKwargs(problem, kwargs, solver = nothing) -> NamedTuple

The absolute tolerance per unknown of a mass-matrix problem whose algebraic
unknowns include derivatives (`xˍt`: MTK's dummy derivatives from index
reduction, the variables its schedule substitutes for derivatives): Inf for those, so the error control leaves them out, and the
solve's abstol (1e-6 by default) for the others. Nothing when the caller gave
an abstol per unknown, or for a problem without such unknowns.

A dummy derivative follows its state's derivative, which the error control of
the states already bounds; OpenModelica's ODE mode integrates the states only.
Controlled, it held the steps of MSL DifferenceAmplifier at 1e-11 s while
V1's 0.2 GHz sine moved the transistors' der(vbc) by 1e9 V/s, until the solve
stopped near 2e-6 s (MaxIters or Unstable); left out, it runs to 1 s in
6000 steps and ends at OpenModelica's values. A derivative that is a state
(`xˍt` after order lowering, a mass-matrix row of 1) stays controlled.

The dummy derivatives of OMBackend's index reduction (kind DUMMY_DER, `simCodeKind`)
are left out too: they jump at events; controlled, the transformer currents' of
MSL Rectifier6pulse held the steps at the diodes' switching until MaxIters
(SMEE_Rectifier and Rectifier12pulse too). So are its other derivative unknowns
(ALGEBRAIC_DER, a state's derivative kept as an unknown), as in OpenModelica:
after MSL IMC_YDarc's arc went out, the stator currents' derivatives were
fixed only through the open switch's Goff (the algebraic block's condition
3.6e9), their noise was above the tolerance at any step, and the solve
stalled in 5e-13 s steps (MaxIters at 2.0027 s; left out, 2.5 s in 28 s).
Controlled, they were what MSL 3.2.3's AIMC_DOL needed (2026-10-23); on 4.1.0
its IMC_DOL is closer to the reference left out (0.0033 A against 0.0060).

A solve by a Rosenbrock method (`solver`: Rodas5P, the default) controls the error of the states only, as
OpenModelica's DASSL and the array code do (switch OMBACKEND_STATES_ERROR_CONTROL): every algebraic unknown is left
out (`STATES_ONLY_ABSTOL`, which the algebraic step control and the event re-solve's checks read as the solve's own
tolerance), and the error norm is the RMS over the states (`StatesRMSNorm`). The algebraic unknowns follow the states
through the constraints, which the step's projection and the re-solves keep within the tolerance. MSL QuasiStatic
IMC_Transformer sim 19.4 -> 8.5 s (130893 -> 56232 steps,
the same values against omc).
"""
function defaultToleranceKwargs(problem, kwargs, solver = nothing)
  local abstol = get(kwargs, :abstol, 1.0e-6)
  abstol isa Number || return (;)
  local rows::Vector{Int} = _algebraicRows(problem.f)
  isempty(rows) && return (;)
  local n::Int = length(problem.u0)
  local perUnknown::Vector{Float64} = fill(Float64(abstol), n)
  perUnknown[_derivativeRows(problem, rows)] .= Inf
  if _statesErrorControl(problem, solver, kwargs) && length(rows) < n
    for k in rows
      isinf(perUnknown[k]) || (perUnknown[k] = STATES_ONLY_ABSTOL)
    end
    return (; abstol = perUnknown, internalnorm = StatesRMSNorm(n, n - length(rows)))
  end
  any(isinf, perUnknown) || return (;)
  return (; abstol = perUnknown)
end

"""
    _derivativeRows(problem, rows) -> Vector{Int}

The algebraic `rows` of `problem` whose unknowns are derivatives (`defaultToleranceKwargs`): OMBackend's by their kind
(DUMMY_DER, ALGEBRAIC_DER), MTK's own by its schedule. None for a problem without a system.
"""
function _derivativeRows(problem, rows::Vector{Int})::Vector{Int}
  problem.f.sys === nothing && return Int[]
  local unknowns::Vector = ModelingToolkit.get_unknowns(problem.f.sys)
  length(unknowns) == length(problem.u0) || return Int[]
  local mtkDerivatives::Set{Any} = mtkDerivativeVariables(problem.f.sys)
  return Int[k for k in rows if _isDerivativeUnknown(unknowns[k], mtkDerivatives)]
end

"Whether the unknown `u` is a derivative: OMBackend's by its kind, MTK's own by `mtkDerivatives` (`_derivativeRows`)."
function _isDerivativeUnknown(@nospecialize(u), mtkDerivatives::Set{Any})::Bool
  local k::Union{Nothing, SimCodeKind} = simCodeKind(u)
  return k === nothing ? Symbolics.unwrap(u) in mtkDerivatives : k.irKind isa Union{SC.IR.DUMMY_DER, SC.IR.ALGEBRAIC_DER}
end

"OrdinaryDiffEqRosenbrock, whose Rodas5Pr OrdinaryDiffEq does not export (`_statesErrorControl`)."
const _ROSENBROCK = parentmodule(OrdinaryDiffEq.Rodas5P)

"""
Whether a solve of `problem` by `solver` controls the error of the states only (`defaultToleranceKwargs`): a Rodas
method (Rodas5P, the default) with the algebraic step control (`_isRodas`: its cap and projection keep the algebraic
unknowns within the tolerance), the switch OMBACKEND_STATES_ERROR_CONTROL on. Not:
- FBDF or another method with a Newton iteration: it measures its convergence in the same tolerances;
- Rosenbrock23 and the other FSAL methods: no algebraic step control, their DAE residual term divided by the tolerance;
- Rodas5Pr: its residual control divides by the tolerances;
- with a norm or an initialization of the caller's (CheckInit's residual check divides by the tolerances), or an
  initialization problem (OverrideInit passes the tolerance to NonlinearSolve, which takes a scalar).
"""
_statesErrorControl(problem, solver, kwargs)::Bool =
  _isRodas(solver) && !(solver isa _ROSENBROCK.Rodas5Pr) &&
  !haskey(kwargs, :internalnorm) && !haskey(kwargs, :initializealg) &&
  !ModelingToolkit.SciMLBase.has_initializeprob(problem.f) && OMBackend.envSwitch("OMBACKEND_STATES_ERROR_CONTROL")

"""
    StatesRMSNorm(nUnknowns, nStates)

The error norm of a solve whose error control is on the states only (`defaultToleranceKwargs`): the root mean square
over the states of a vector of all the unknowns, whose algebraic entries the tolerance `STATES_ONLY_ABSTOL` made 0;
OrdinaryDiffEq's norm divides by every unknown, sqrt(nUnknowns / nStates) times looser (MSL IMC_Transformer:
112 unknowns, 27 states, 2.0). A scalar's absolute value, a
vector of another length or of other numbers (ForwardDiff's Duals) the default norm. Where the algebraic entries are
not 0 it is larger than the default, sqrt(nUnknowns / nStates) times: BrownFullBasicInit's check of the residual
before its nonlinear solve (the last of the event re-solve's methods, `_eventReinit!`) is that much stricter.
"""
struct StatesRMSNorm
  nUnknowns::Int
  nStates::Int
end
(n::StatesRMSNorm)(u::Number, t) = DiffEqBase.ODE_DEFAULT_NORM(u, t)
function (n::StatesRMSNorm)(u::AbstractArray, t)
  (eltype(u) === Float64 && length(u) == n.nUnknowns) || return DiffEqBase.ODE_DEFAULT_NORM(u, t)
  return sqrt(real(sum(abs2, u)) / n.nStates)
end
#= a scalar in OrdinaryDiffEq's broadcasts (calculate_residuals!) =#
Base.broadcastable(n::StatesRMSNorm) = Ref(n)


"""
    IfEquationComponent

Codegen artifacts for one Modelica `if`-equation that has been lifted to an
MTK event + residual pair. Produced by `createIfEquation`, consumed by
`ODE_MODE_MTK_MODEL_GENERATION`.

# Fields
- `events`              : `Vector{Expr}` — one `SymbolicContinuousCallback`
                          per branch condition. Each callback flips one of
                          this if-equation's `ifCondN` discrete parameters
                          at the branch's zero crossing.
- `conditionalEquations`: `Vector{Expr}` — residual rewrites of the form
                          `lhs ~ ifelse(ifCondN == 1, thenExpr, elseExpr)`,
                          one per LHS variable the if-equation touches.
- `conditionVariables`  : `Vector{Symbol}` — the `:ifCondNI` parameter
                          symbols introduced for this if-equation. Marked
                          irreducible at codegen time so MTK does not tear
                          them.
- `conditionNameAndIV`  : `Vector{Tuple{String, Bool}}` — `(name, initialValue)`
                          pairs used to declare the discrete parameters with
                          their compile-time initial values.
"""
struct IfEquationComponent
  events               :: Vector{Expr}
  conditionalEquations :: Vector{Expr}
  conditionVariables   :: Vector{Symbol}
  conditionNameAndIV   :: Vector{Tuple{String, Bool}}
  #= Deferred pure-time-event branches: (ifCondSym, zeroCrossingLHS, mtkConditionEq,
     postCrossingValue). `createIfEquations` builds one refresh callback per entry;
     each fires at its own threshold, sets its own ifCond to the post-crossing value,
     and re-derives the OTHER pure-time ifConds just after the event time so that
     coincident time events cannot drop one another's affect. =#
  pureTimeEvents       :: Vector{Tuple{Symbol, Any, Any, Float64}}
  #= `target => value` pair Exprs: the t0-selected branch RHS evaluated at the
     start-value map, merged as soft guesses so guarded denominators do not
     start at 0/0 in the DAE init. =#
  relayGuesses         :: Vector{Expr}
  #= (ifCond, crossing function, scale, whether the condition reads time) of each branch whose event has a
     hysteresis: checked after every step by the event iteration
     (withRelationRefresh). =#
  relations            :: Vector{Tuple{Symbol, Any, Any, Bool}}
  #= (ifCond, observed names, observed crossing functions, observed -> Bool)
     of the relations whose literal value the initialization settles
     (_settleInitialRelations!): the t0 value, from the solved state. =#
  initLiterals         :: Vector{Expr}
end
IfEquationComponent(events, conditionalEquations, conditionVariables, conditionNameAndIV, pureTimeEvents,
                    relayGuesses) =
  IfEquationComponent(events, conditionalEquations, conditionVariables, conditionNameAndIV, pureTimeEvents,
                      relayGuesses, Tuple{Symbol, Any, Any, Bool}[], Expr[])

#= The hysteresis parameter H of the event crossing functions (set per solve
   from its reltol, as OpenModelica's tolZC = 1e-4 * relTol). =#
const ZC_HYSTERESIS = :_zcHysteresis
const ZC_HYSTERESIS_DEFAULT = 1.0e-7   # reltol 1e-3, DifferentialEquations' default
#= After a branch switch the equations change: the algebraic unknowns are
   solved again at the event with the states kept (Modelica's event
   iteration re-solves the system; NoInit left e.g. `y = if ... then 1 else 2`
   at its old value until the end of the next step). =#
const _BRANCH_EVENT_REINIT = :(OMBackend.CodeGeneration.EventReinit())

"""
  Generates simulation code targeting modeling toolkit.
  Loop code removed was on old branch.
"""
generateMTKCode(simCode::SC.SIM_CODE) = ODE_MODE_MTK(simCode)

"""
The generated model module compiles with optimize=0 compile=min infer=false
(a short build); OMBACKEND_MODULE_COMPILE_MIN off: default compilation, to
measure what the per-step closures of the module cost interpreted.
"""
_moduleCompilerOptions() = OMBackend.envSwitch("OMBACKEND_MODULE_COMPILE_MIN") ?
  :(Base.Experimental.@compiler_options optimize=0 compile=min infer=false) : nothing

"""
  The entry point of MTK code generation.
  Either calls ODE_MODE_MTK_PROGRAM_GENERATION
  or do code generation for a model with structural submodels.
"""
function ODE_MODE_MTK(simCode::SC.SIM_CODE)
  #=If our model name is separated by . replace it with __ =#
  local MODEL_NAME = simCode.name
  #= Generate code for algorithmic Modelica =#
  (functions, _) = AlgorithmicCodeGeneration.generateFunctions(simCode.functions)
  if !SC.hasStructuralTransitions(simCode) && !SC.hasSubModels(simCode)
    #= Generate using the standard name =#
    return ODE_MODE_MTK_PROGRAM_GENERATION(simCode, simCode.name, functions)
  end
  #= Handle structural submodels =#
  local activeModelName = simCode.activeModel
  local structuralModes = Expr[]
  for mode in simCode.subModels
    push!(structuralModes, ODE_MODE_MTK_MODEL_GENERATION(mode, mode.name, functions; useDirectRHS = false))
  end
  if isempty(simCode.subModels)
    local modelName = string(MODEL_NAME, "DEFAULT")
    defaultModel = ODE_MODE_MTK_MODEL_GENERATION(simCode, modelName, functions; useDirectRHS = false)
    activeModelName = modelName
    push!(structuralModes, defaultModel)
  end
  local structuralCallbacks = createStructuralCallbacks(simCode, simCode.structuralTransitions)
  local structuralAssignments = createStructuralAssignments(simCode, simCode.structuralTransitions)
  #=
  Initialize array where the common variables are stored.
  That is variables all modes have
  =#
  local commonVariables = createCommonVariables(simCode.sharedVariables)
  #= Collect DATA_STRUCTURE (Modelica constant) assignments for module-level emission.
     Without these, parameter binding expressions that reference MSL constants
     (e.g. Modelica.Mechanics.MultiBody.Types.Defaults.*) would fail at runtime
     because the symbols are never defined in the generated module scope. =#
  local _dsVarNames = String[name for (name, (_, var)) in simCode.stringToSimVarHT if var.varKind isa SC.DATA_STRUCTURE]
  local DATA_STRUCTURE_ASSIGNMENTS = createDataStructureAssignments(_dsVarNames, simCode)
  #= and the modes' (their variables are theirs, a mode's table was undefined), after the
     parameters they read: owned by the model's build, freed with it. A top-level one is in
     every mode too: assigned once. =#
  local MODE_DATA_STRUCTURE_PRELUDES = Expr[]
  local _assigned = Set{String}(_dsVarNames)
  for mode in simCode.subModels
    local modeNames = String[]
    for (varName, (_, var)) in mode.stringToSimVarHT
      var.varKind isa SC.DATA_STRUCTURE && !(varName in _assigned) && push!(modeNames, varName)
    end
    isempty(modeNames) && continue
    union!(_assigned, modeNames)
    append!(MODE_DATA_STRUCTURE_PRELUDES, createStringParameterAssignments(mode), createArrayParameterPrelude(mode))
    append!(DATA_STRUCTURE_ASSIGNMENTS, createDataStructureAssignments(modeNames, mode; owner = simCode.name))
  end
  #= Append top level variables to the common variables =#
  #= END =#
  code = quote
    $(_modeModuleImports())
    $(_moduleCompilerOptions())
    $(createStringParameterAssignments(simCode)...)
    $(createArrayParameterPrelude(simCode)...)
    $(MODE_DATA_STRUCTURE_PRELUDES...)
    $(DATA_STRUCTURE_ASSIGNMENTS...)
    $(structuralModes...)
    $(structuralCallbacks...)
    #=
      This function can be used to fetch the top level callbacks that is the collected callbacks of the model.
      Each callback is coupled to each "when-equation" with a recompilation expression.
    =#
    function $(Symbol(MODEL_NAME * "Model"))(tspan = (0.0, 1.0))
      #=  Assign the initial model  =#
      (subModel, callbacks, finalInitialValues, initialValues, reducedSystem, _, pars, vars1) = $(Symbol(string(activeModelName, "Model")))(tspan)
      global LATEST_REDUCED_SYSTEM = reducedSystem
      #= Assign the structural callbacks =#
      $(structuralAssignments)
      $(commonVariables)
      #= END =#
      # Also need to have the original callbacks
      callbackConditions = OMBackend.CodeGeneration._joinCallbacks(callbacks, callbackSet...)
      $(compositeProblemConstruction(isempty(simCode.subModels)))
      #=
      Note the difference between the two here.
      In the case of recompilation we will get fresh callbacks updated to the new structure of the final code.
      =#
      result = $(if simCode.frontendModel === nothing
                   :(OMBackend.Runtime.OM_ProblemStructural($(activeModelName),
                                                            compositeProblem,
                                                            structuralCallbacks,
                                                            pars,
                                                            commonVariables,
                                                            $([Symbol(string(i,"(t)")) for i in simCode.topVariables]),
                                                            callbackSet))
                 else
                 :(OMBackend.Runtime.OM_ProblemRecompilation($(activeModelName),
                                                             compositeProblem,
                                                             structuralCallbacks,
                                                             callbackConditions))
                 end)
      return result
    end
    # function $(Symbol("$(MODEL_NAME)Simulate"))(tspan = (0.0, 1.0), solver = OMBackend.defaultSolver())
    #   $(Symbol("$(MODEL_NAME)Model_problem")) = $(Symbol("$(MODEL_NAME)Model"))(tspan)
    #   OMBackend.Runtime.solve($(Symbol("$(MODEL_NAME)Model_problem")), tspan, solver)
    # end

    function simulate(tspan = (0.0, 1.0), solver = OMBackend.defaultSolver(); kwargs...)
      $(Symbol("$(MODEL_NAME)Model_problem")) = $(Symbol("$(MODEL_NAME)Model"))(tspan)
      OMBackend.Runtime.solve($(Symbol("$(MODEL_NAME)Model_problem")), tspan, solver; kwargs...)
    end
  end
  local moduleExpr = Expr(:module, true, Symbol(MODEL_NAME), stripBeginBlocks(code))
  return (MODEL_NAME, moduleExpr)
end

"""
    _modeModuleImports() -> Expr

The imports of the module of a structural model (ODE_MODE_MTK) and of a recompiled model
(recompiledModelModule), whose code is ODE_MODE_MTK_MODEL_GENERATION's.
"""
function _modeModuleImports()::Expr
  return quote
    import DataStructures.OrderedCollections
    using DataStructures.OrderedCollections: OrderedSet, OrderedDict
    import OMBackend
    import OMBackend.CodeGeneration
    import Setfield
    using ModelingToolkit
    using DifferentialEquations
    using DiffEqCallbacks
  end
end

"""
    recompiledModelModule(simCode::SC.SIM_CODE, owner::String) -> Expr

The module `Recompiled` of a model recompiled during its simulation (Runtime.recompilation), to
evaluate in the model's module: its functions, the parameters and data structures (tables) its
code reads at module level, the tables owned by the build of the model `owner` and freed with
it, and `<name>Model`. Evaluated in the Runtime module the code had none of them (an
UndefVarError of the first function or table).
"""
function recompiledModelModule(simCode::SC.SIM_CODE, owner::String)::Expr
  local (functions, _) = AlgorithmicCodeGeneration.generateFunctions(simCode.functions)
  local model = ODE_MODE_MTK_MODEL_GENERATION(simCode, simCode.name, functions; useDirectRHS = false)
  local dataStructureNames = String[name for (name, (_, var)) in simCode.stringToSimVarHT
                                    if var.varKind isa SC.DATA_STRUCTURE]
  local code = quote
    $(_modeModuleImports())
    $(_moduleCompilerOptions())
    $(createStringParameterAssignments(simCode)...)
    $(createArrayParameterPrelude(simCode)...)
    $(createDataStructureAssignments(dataStructureNames, simCode; owner = owner)...)
    $(model)
  end
  return Expr(:module, true, :Recompiled, stripBeginBlocks(code))
end

"""
  Generates a MTK program with a model
"""
function ODE_MODE_MTK_PROGRAM_GENERATION(simCode::SC.SIM_CODE, modelName::String, functions::Vector{Expr})
  local MODEL_NAME = modelName
  local _condDiscretes = whenConditionDiscreteSyms(simCode)
  #= Functions are eval'd inside ODE_MODE_MTK_MODEL_GENERATION (called below)
     immediately before @register_symbolic, so no need to eval them here. =#
  local dataStructureVariables = String[name for (name, (_, var)) in simCode.stringToSimVarHT if var.varKind isa SC.DATA_STRUCTURE]
  local DATA_STRUCTURE_ASSIGNMENTS = createDataStructureAssignments(dataStructureVariables, simCode)
  local model = ODE_MODE_MTK_MODEL_GENERATION(simCode, modelName, functions; earlyInitialAlgorithm = true)
  #= Qualify bare Modelica function calls in function bodies so they resolve correctly
     when the program is eval'd in OMBackend scope (backendAPI.jl) rather than CodeGeneration scope.
     Without this, implementation bodies that call other Modelica functions (e.g., normalizeWithAssert
     calling Vectors_length) would fail with UndefVarError. =#
  local funcNames = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  if !isempty(funcNames)
    for f in functions
      qualifyModelicaFunctions!(f, funcNames)
    end
  end
  MODEL_FUNCTIONS[Symbol(MODEL_NAME)] = (collect(funcNames), functions)
  programBody = quote
    using ModelingToolkit
    using DifferentialEquations
    using DiffEqCallbacks
    using OrdinaryDiffEq
    using Symbolics
    using OMBackend
    using DataStructures.OrderedCollections: OrderedSet, OrderedDict
    import Setfield
    $(_moduleCompilerOptions())
    #= Add import to the external runtime if the generated code calls Modelica Functions =#
    $(if simCode.externalRuntime
        generateExternalRuntimeImport()
      end)
    $(functions...)
    $(createStringParameterAssignments(simCode)...)
    $(createArrayParameterPrelude(simCode)...)
    $(DATA_STRUCTURE_ASSIGNMENTS...)
    $(generateInitialAlgorithmEarlyFunction(simCode))
    $(generateInitialAlgorithmFunction(simCode))
    $(model)
    #= simulateFromBuild: post-build solve pipeline (init-alg, Rodas/FBDF auto-switch,
       DAE routing, InitialFailure retry, terminal events). Extracted from simulate so
       the iMTK path can drive it with a cached build; simulate behavior is unchanged. =#
    #= The problem of a build after the runtime initial algorithm (the initial arms of the when-equations, as
       simulateFromBuild and getMTKProblem run it): its parameter assignments in the problem, its other assignments
       hard starts (remake). (the problem, the problem before the remake, whether it was remade) =#
    function problemFromBuild(built, tspan = (0.0, 1.0))
      ($(Symbol("$(MODEL_NAME)Model_problem")), _, _, _, $(Symbol("$(MODEL_NAME)Model_ReducedSystem"))) = built
      global LATEST_REDUCED_SYSTEM = $(Symbol("$(MODEL_NAME)Model_ReducedSystem"))
      global LATEST_PROBLEM = $(Symbol("$(MODEL_NAME)Model_problem"))
      #= Run in the latest world age: __runInitialAlgorithm! is compiled at
         module-eval time, before `Model()` runs `eval(_batchBlock)` to create
         the Symbolics bindings (e.g. `a`, `iNV3S_enable`) that algorithm-lifter
         bodies reference. Calling the function directly resolves those names
         in the older compile-time world and throws
         `UndefVarError: ... binding may be too new`. =#
      local _hardStarts = Base.invokelatest(__runInitialAlgorithm!, Float64(tspan[1]))
      #= Stash the un-remake'd problem so the solve() fallback below can
         retry without enforced init-alg u0 if MTK's init system finds the
         hard-start values infeasible against the algebraic constraints. =#
      local _origProblem = $(Symbol("$(MODEL_NAME)Model_problem"))
      local _didRemake = false
      #= If the init algorithm assigned any non-parameter variables, replay
         those values through `remake(prob; u0=…)` so MTK treats them as
         hard initial conditions (Modelica §11.2). Symbolic-Num dict keys
         from LATEST_REDUCED_SYSTEM are required — bare Symbol keys are
         silently no-op'd by MTK's u0 dispatch. =#
      if _hardStarts isa AbstractDict && !isempty(_hardStarts)
        #= Filter to only the keys that are actual `unknowns` of the reduced
           system. Init-algorithm LHSs that get alias-eliminated post-simplify
           still resolve via `getproperty` (they survive as observed equations)
           but `remake`'s u0 validator rejects them with "present in the
           system but … is not an unknown". Their values are dropped here;
           the early pass (`__runInitialAlgorithmEarly!`) makes the
           `initial algorithm` assignments initialization equations, which
           cover them; an assignment in a runtime `when initial()` body to
           such a variable has no effect. =#
        local _unkNames = OrderedSet(string(u) for u in ModelingToolkit.unknowns(LATEST_REDUCED_SYSTEM))
        #= Float-convert: Int-valued entries make remake_buffer promote a
           Float64 parameter buffer to Int64, failing on fractional entries. =#
        local _hardFiltered = Dict(Base.first(p) => Float64(Base.last(p))
                                   for p in _hardStarts if string(Base.first(p)) in _unkNames)
        if !isempty(_hardFiltered)
          try
            global LATEST_PROBLEM = ModelingToolkit.SciMLBase.remake(
              LATEST_PROBLEM; u0 = _hardFiltered)
            $(Symbol("$(MODEL_NAME)Model_problem")) = LATEST_PROBLEM
            _didRemake = true
          catch _ialgErr
            OMBackend._fallback(_ialgErr, :initAlgRemake)
            #= The remake is redundant for variables that the
               module-load-time `__runInitialAlgorithmEarly!()` path already
               pinned via `initialization_eqs`. After MTK's init solve runs
               those constraints, alias elimination can prune the symbolic
               key out of the problem's u0 vector, and `remake(; u0 = Dict)`
               then raises `BoundsError` / "key not an unknown". That is
               harmless because the init-eq value is already in the solved
               state. Demote to debug — a real failure would still surface
               from the solve itself. =#
            @debug "[MTK GEN: simulate] init-alg hard-start remake skipped (init-eqs already covered)" exception=_ialgErr
          end
        end
      end
      return (LATEST_PROBLEM, _origProblem, _didRemake)
    end
    function simulateFromBuild(built, tspan = (0.0, 1.0), solver = OMBackend.defaultSolver(); kwargs...)
      $(_startTimeGuard(simCode))
      ($(Symbol("$(MODEL_NAME)Model_problem")), callbacks, ivs, _ivs_all, $(Symbol("$(MODEL_NAME)Model_ReducedSystem")), _tspan2, _pars, _vars, _irreducible) = built
      local (_initProblem, _origProblem, _didRemake) = problemFromBuild(built, tspan)
      $(Symbol("$(MODEL_NAME)Model_problem")) = _initProblem
      #= Event-trigger discretes (referenced in a when-condition) are latched by
         DiscreteCallbacks and are not part of the brittle Rosenbrock mass-matrix
         coupling the FBDF switch targets; excluding them keeps the default
         Rosenbrock solver, which handles them without the FBDF tstop chatter. =#
      local _solver = OMBackend.CodeGeneration.defaultSolverFor(solver, $(Symbol("$(MODEL_NAME)Model_problem")), LATEST_REDUCED_SYSTEM,
                                                                $(Set{Symbol}(_condDiscretes)),
                                                                $(!isempty(simCode.whenEquations)))
      # Route DAE-native solvers (e.g. Sundials.IDA, DABDF2, DFBDF) through a residual-form DAEProblem rather than the ODEProblem with mass matrix.
      OMBackend.CodeGeneration.setZCHysteresis!($(Symbol("$(MODEL_NAME)Model_problem")), $(QuoteNode(ZC_HYSTERESIS)),
                                                get(kwargs, :reltol, 1.0e-3))
      #= The initialization reads the delay() arguments themselves, not a previous solve's history; a
         spatialDistribution() its initial points. =#
      OMBackend.CodeGeneration.clearDelayHistories!()
      OMBackend.CodeGeneration.clearSpatialStates!()
      local _problemForSolver = if _solver isa ModelingToolkit.SciMLBase.AbstractDAEAlgorithm
        OMBackend.CodeGeneration.ode_to_dae($(Symbol("$(MODEL_NAME)Model_problem")))
      else
        $(Symbol("$(MODEL_NAME)Model_problem"))
      end
      #= The problem carries the model's callbacks (withProblemCallbacks); a
         `callback` among kwargs is merged with them by solve(). =#
      #= Stash the exact runtime solve inputs so a manual integrator loop can
         reproduce the real event wiring (debug aid for friction/event work):
         `init(t[1], t[2])`, the callbacks are the problem's. =#
      global LATEST_SOLVE_TRIPLE = (_problemForSolver, _solver, nothing)
      local _initKw = OMBackend.CodeGeneration.defaultInitializeKwargs(_problemForSolver, kwargs,
                                                                       $(_modelHasTableClusters(simCode)))
      local _tolKw = (; OMBackend.CodeGeneration.defaultToleranceKwargs(_problemForSolver, kwargs, _solver)...,
                      OMBackend.Runtime.solverVerbosity(kwargs)...)
      #= the relations' crossings checked as often as the array code checks them, a delay's history as dense as
         OpenModelica's (relationStepKwargs) =#
      _tolKw = (; _tolKw..., OMBackend.CodeGeneration.relationStepKwargs(_problemForSolver, kwargs, tspan;
                                                                         delays = $(!isempty(MTK_CodeGenerationUtil.DELAY_CALLS) ||
                                                                                    !isempty(MTK_CodeGenerationUtil.SPATIAL_CALLS)))...)
      OMBackend.CodeGeneration._resetRHSError!()
      #= a terminate() the initial algorithm reached: the solve ends at its start =#
      local _sol = $(_initialTerminates(simCode) ?
                     :(__TERMINATE_AT_START[] === nothing ? solve(_problemForSolver, _solver; kwargs..., _initKw..., _tolKw...) :
                       OMBackend.CodeGeneration.solveStoppedAtStart(_problemForSolver, _solver, __TERMINATE_AT_START[];
                                                                    kwargs..., _initKw..., _tolKw...)) :
                     :(solve(_problemForSolver, _solver; kwargs..., _initKw..., _tolKw...)))
      #= If the init-alg-remake'd problem produced InitialFailure (MTK could
         not reconcile init-alg hard-start u0 with the algebraic constraints),
         fall back to the un-remake'd problem so the solver can pick any
         consistent u0. This is the behaviour without the remake for models where
         the init-alg LHS values would be silently overwritten by MTK's init
         solver anyway (e.g. KinematicPTPHandwritten — algebraic-only model
         whose init-alg assignments conflict with algebraic equations). =#
      if _didRemake && _sol.retcode == ModelingToolkit.SciMLBase.ReturnCode.InitialFailure
        @info "[MTK GEN: simulate] init-alg hard-start caused InitialFailure; retrying without hard-start"
        global LATEST_PROBLEM = _origProblem
        $(Symbol("$(MODEL_NAME)Model_problem")) = _origProblem
        local _fallbackProb = if _solver isa ModelingToolkit.SciMLBase.AbstractDAEAlgorithm
          OMBackend.CodeGeneration.ode_to_dae(_origProblem)
        else
          _origProblem
        end
        _sol = solve(_fallbackProb, _solver; kwargs..., _initKw..., _tolKw...)
      end
      OMBackend.CodeGeneration._rethrowRHSError(_sol)
      #= Run `when terminal()` bodies once against the final solution (gated: emitted only if the model has a terminal event). =#
      $(createTerminalBodyRunner(simCode))
      OMBackend.CodeGeneration.dropPreInitializationPoint!(_sol)
    end
    function simulate(tspan = (0.0, 1.0), solver = OMBackend.defaultSolver(); cached_build = nothing, kwargs...)
      local built = cached_build === nothing ? $(Symbol("$(MODEL_NAME)Model"))(tspan) : cached_build
      return simulateFromBuild(built, tspan, solver; kwargs...)
    end
  end
  #= MODEL_NAME is preprocessed with . replaced with _=#
  local moduleExpr = Expr(:module, true, Symbol(MODEL_NAME), stripBeginBlocks(programBody))
  return MODEL_NAME, moduleExpr
end

"""
  Generates a MTK model.

  `earlyInitialAlgorithm`: the model reads the results of
  `__runInitialAlgorithmEarly!`. Only ODE_MODE_MTK_PROGRAM_GENERATION's module
  defines it (and `__runInitialAlgorithm!`); the modes of a structural model
  and the models of a runtime recompilation (Runtime.translateToMTK) have
  neither (one per mode would collide), so their initial algorithms do not
  run, a limitation of those paths.
"""
function ODE_MODE_MTK_MODEL_GENERATION(simCode::SC.SIM_CODE, modelName::String, functions::Vector{Expr};
                                       useDirectRHS::Bool = OMBackend.DIRECT_RHS_GENERATION[],
                                       earlyInitialAlgorithm::Bool = false)
  RESET_CALLBACKS()
  MTK_CodeGenerationUtil.resetLoweringCalls!()
  MTK_CodeGenerationUtil.DELAY_MODEL[] = Symbol(modelName)

  #= Eval the generated Modelica functions and their @register_symbolic
     calls into OMBackend so subsequent codegen sees the bindings. =#
  evalGeneratedFunctions!(modelName, functions)

  #= Bucket each simvar by varKind (state / algebraic / discrete
     / parameter / array / occ / data-structure / state-derivative) and
     extract StateSelect priority pairs. =#
  local vars = classifyVariables(simCode)
  local stateVariables         = vars.stateVariables
  local algebraicVariables     = vars.algebraicVariables
  local discreteVariables      = vars.discreteVariables
  local parameters             = vars.parameters
  local arrayParameters        = vars.arrayParameters
  local statePriorityPairs     = vars.statePriorityPairs


  local skipInitializeProb = SC.hasStructuralTransitions(simCode) || SC.hasFrontendModel(simCode)
  #= Solve parametric initial equations (initial equations that only involve parameters).
     This determines values for fixed=false parameters before code generation. =#
  solveParametricInitialEquations!(simCode)
  #= Create equations for variables not in a loop + parameters and stuff=#
  #= homotopy() as the blend in the continuous equations (HOMOTOPY_BLEND). =#
  local usesHomotopy = _usesHomotopy(simCode)
  #= `@with`, not `with(...) do`: a closure would box simCode and algebraicVariables, which are reassigned below =#
  local EQUATIONS = Base.ScopedValues.@with(HOMOTOPY_BLEND => usesHomotopy,
    createResidualEquationsMTK(stateVariables, algebraicVariables, simCode.residualEquations, simCode))
  @BACKEND_LOGGING writeEqsToFile(EQUATIONS, OMBackend.logPath("backend/codeGen", "equationFirstStageCodeGen.log"))
  #=
  If missing from variable map error is thrown check the start condition.
  Readded discretes here....
  =#
  local INITIAL_GUESS_EQUATIONS = createStartConditionsEquationsMTK(stateVariables,
                                                                      algebraicVariables,
                                                                      simCode)


  local DISCRETE_START_VALUES = vcat(generateInitialEquations(simCode.initialEquations, simCode; parameterAssignment = true),
                                     getStartConditionsMTK(discreteVariables, simCode))
  local PARAMETER_EQUATIONS = createParameterEquationsMTK(parameters, simCode)
  local PARAMETER_ASSIGNMENTS = createParameterAssignmentsMTK(parameters, simCode)
  local PARAMETER_RAW_ARRAY = createParameterArray(parameters, simCode)
  local ARRAY_PARAMETERS = createArrayParametersMTK(arrayParameters, simCode)
  #= Legacy callback generation is deferred until after relay elimination so
     the callbacks read the surviving relay representatives (see below). =#
  local IF_EQUATION_COMPONENTS::Vector{IfEquationComponent} =
    createIfEquations(stateVariables, algebraicVariables, simCode)
  local RELAY_GUESS_PAIRS = collect(Iterators.flatten(c.relayGuesses for c in IF_EQUATION_COMPONENTS))
  #= Deterministic t0 values derived from parameters and fixed=true starts;
     they override guess-grade init values (wrong guesses near a guarded
     division start the consistent-IC solve at a blow-up point). =#
  local TRUSTED_GUESS_PAIRS = Expr[:($(QuoteNode(k)) => $(v)) for (k, v) in
                                   MTK_CodeGenerationUtil.buildT0TrustedDerivedPairs(simCode)]
  #= Symbolic names =#
  local algebraicVariablesSym = Symbol[:($(Symbol(v))) for v in algebraicVariables]
  local stateVariablesSym = Symbol[:($(Symbol(v))) for v in stateVariables]
  local parVariablesSym = Symbol[Symbol(p) for p in parameters]
  #= Discrete-dummy demotion. Each discrete variable starts with a
     placeholder `der(d) ~ 0` so SciML has a state slot for callbacks to
     write into. When a residual equation already pins `d` definitionally
     (alias, ifelse, comparison, integer cast, ifEq_tmp target, pairwise
     discrete alias, ...), MTK's structural_simplify uses that equation
     to eliminate `d`, stranding the dummy and over-determining the system.
     `planDemotions` detects those cases (plus cyclic-SCC discretes and a
     bounded heuristic for any remaining excess) and `applyDemotionPlan!`
     drops the corresponding dummies, reclassifying the names as algebraic.
     See OMBackend/src/CodeGeneration/discreteDummyDemotion.jl for the
     full pattern catalogue and the when-equation safety rule. =#
  local discreteVariablesSym = Symbol[:($(Symbol(v))) for v in discreteVariables]
  local DISCRETE_DUMMY_EQUATIONS = [:(der($(Symbol(dv))) ~ 0) for dv in discreteVariables]
  local _demotionPlan = planDemotions(simCode, EQUATIONS, IF_EQUATION_COMPONENTS,
                                      discreteVariables,
                                      length(stateVariables),
                                      length(algebraicVariables))
  (DISCRETE_DUMMY_EQUATIONS, discreteVariablesSym) =
    applyDemotionPlan!(_demotionPlan, discreteVariables, DISCRETE_DUMMY_EQUATIONS,
                       discreteVariablesSym, algebraicVariablesSym)
  #= Flatten the per-if-equation components into one event-decl
     Expr (wrapped in invokelatest because event exprs reference Symbolics
     bindings only created later inside the model function), plus three
     flat lists used by downstream phases. =#
  local IF_EQUATION_EVENTS = collect(Iterators.flatten(c.events for c in IF_EQUATION_COMPONENTS))
  #= Synthesised discrete-Boolean whens become MTK SymbolicContinuousCallbacks
     (observed-variable-capable), appended to the if-equation event vector. =#
  IF_EQUATION_EVENTS = vcat(IF_EQUATION_EVENTS, createDiscreteBoolWhenEvents(simCode),
                            createSelfSchedulingTimeWhenEvents(simCode))
  local IF_EQUATION_EVENT_DECLARATION = buildIfEquationEventDecl(IF_EQUATION_EVENTS)
  local CONDITIONAL_EQUATIONS = collect(Iterators.flatten(c.conditionalEquations for c in IF_EQUATION_COMPONENTS))
  local ifConditionNameAndIV = collect(Iterators.flatten(c.conditionNameAndIV for c in IF_EQUATION_COMPONENTS))
  local ifConditionalVariables = collect(Iterators.flatten(c.conditionVariables for c in IF_EQUATION_COMPONENTS))
  #= ifCond variables are parameters (not ODE unknowns).
     Build @parameters declarations WITHOUT time dependency to avoid MTK creating
     Shift operators. Plain parameters are still modifiable by callback affects. =#
  local ifCondParamDecls::Vector{Expr} =
    Expr[Expr(:(=), Symbol(name), initVal ? 1.0 : 0.0) for (name, initVal) in ifConditionNameAndIV]
  local ifCondParamPairs::Vector{Expr} =
    Expr[:($(Symbol(name)) => $(initVal ? 1.0 : 0.0)) for (name, initVal) in ifConditionNameAndIV]
  #= Branch events with a hysteresis share the parameter H (set per solve). =#
  local IF_RELATIONS = collect(Iterators.flatten(c.relations for c in IF_EQUATION_COMPONENTS))
  #= Kill switch OMBACKEND_INIT_DISCRETES=false: no initial fixpoint of the
     discrete clusters (_settleInitialDiscretes!). =#
  local DISCRETE_CLUSTERS::Vector{Expr} = _discreteClusterSpecs(simCode)
  local INIT_DISCRETE_CLUSTERS = OMBackend.envSwitch("OMBACKEND_INIT_DISCRETES") ? DISCRETE_CLUSTERS : Expr[]
  local IF_INIT_LITERALS = OMBackend.envSwitch("OMBACKEND_INIT_RELATIONS") ?
    collect(Iterators.flatten(c.initLiterals for c in IF_EQUATION_COMPONENTS)) : Expr[]
  local ifCondParamNames = copy(ifConditionalVariables)
  if !isempty(IF_RELATIONS)
    push!(ifCondParamDecls, Expr(:(=), ZC_HYSTERESIS, ZC_HYSTERESIS_DEFAULT))
    push!(ifCondParamPairs, :($(ZC_HYSTERESIS) => $(ZC_HYSTERESIS_DEFAULT)))
    push!(ifCondParamNames, ZC_HYSTERESIS)
  end
  if usesHomotopy
    push!(ifCondParamDecls, Expr(:(=), HOMOTOPY_LAMBDA, 1.0))
    push!(ifCondParamPairs, :($(HOMOTOPY_LAMBDA) => 1.0))
    push!(ifCondParamNames, HOMOTOPY_LAMBDA)
  end
  #= Collect the symbols MTK tearing must not eliminate
     (simCode-flagged irreducibles + ifEq_tmp LHS targets + fixed-start
     variables). =#
  local irreducibleSyms = collectIrreducibleSymbols(simCode, CONDITIONAL_EQUATIONS,
                                                    stateVariables, algebraicVariables)
  #= its names as a set, for the membership tests of the additions below (a test on the vector per name was
     quadratic in the variables); the vector keeps the order the generated code lists them in =#
  local irreducibleSet::Set{Symbol} = Set{Symbol}(irreducibleSyms)

  #= Heuristic for initialization:
     - If any state variable has an explicit start value, assume the system has algebraic
       constraints and only initialize states with explicit starts (avoid overdetermination).
     - If NO state has an explicit start, provide defaults for all states (pure ODE case).
     - Exception: when build_initializeprob is disabled (structural transition models),
       there is no initialization solver to infer values from constraints/guesses, so
       we MUST provide u0 defaults for all unknowns.
     This handles both constrained DAE systems (like Pendulum) and pure ODE systems
     (like MatrixVectorMult where states have no explicit start). =#
  local startValueVariables = startValueVariableNames(simCode)
  local anyStateHasExplicitStart = hasExplicitStartValue(startValueVariables, simCode)
  local skipDefaultsForStates = anyStateHasExplicitStart
  #= Build default guesses for unknowns not in the heuristic-filtered u0.
     Guesses are passed to ODEProblem so the init solver has fallback values
     without overdetermining the system. =#
  local INITIAL_VALUE_EQUATIONS = unique!(createStartConditionsEquationsMTK(
    startValueVariables,
    String[],
    simCode; skipDefaultStateStarts = skipDefaultsForStates))
  INITIAL_VALUE_EQUATIONS = vcat(DISCRETE_START_VALUES, INITIAL_VALUE_EQUATIONS)
  INITIAL_GUESS_EQUATIONS = vcat(DISCRETE_START_VALUES, INITIAL_GUESS_EQUATIONS)
  #=
    Merge equations. ifCond variables are discrete parameters so they are NOT
    included in stateVariablesSym and do NOT get der() ~ 0 equations.
  =#
  stateVariablesSym = vcat(discreteVariablesSym, stateVariablesSym)
  #= Discretes read by a callback condition must survive relay elimination under
     their own name: the generated condition indexes the state vector by that name,
     so re-aliasing it to another leaf strands the lookup. Force them to be the
     relay component root. =#
  local _condDiscretes = whenConditionDiscreteSyms(simCode)
  #= Every discrete variable with der(v) = 0 must survive structural_simplify
     as an unknown: events change it, and the callbacks read and write it in
     the state vector by name. ModelingToolkit folds a state whose derivative
     is zero into a constant unless it is irreducible (11.45 does; 11.21 kept
     it). The condition discretes are among them. =#
  for _s in discreteVariablesSym
    _s in irreducibleSet || (push!(irreducibleSet, _s); push!(irreducibleSyms, _s))
  end
  #= Parameters have no module-global symbolic binding (they live in the local
     @parameters block and the pars dict), so a relay must never collapse a
     variable onto one. =#
  local _paramSyms = OrderedSet{Symbol}(Symbol(name)
    for (name, (_, sv)) in simCode.stringToSimVarHT
    if sv.varKind isa SC.PARAMETER)
  #= after OMBackend's index reduction, a state and the derivative variables aliased to it (`\$DER.x`)
     form relays: the state keeps its name, unless introduceDerivatives or index reduction made it (a second-order
     chain's `\$DER.x`, a state set's variables); `der.x` of lowerHigherOrderDerivatives (`der_x` in the code) is a state of the model =#
  local _keepDiscretes = union(_condDiscretes, whenAssignedDiscreteSyms(simCode))
  local _relayKeep = simCode.indexReduced ? let simVars = simCode.stringToSimVarHT
    union(_keepDiscretes, OrderedSet{Symbol}(Symbol(s) for s in stateVariables
                                             if !(last(simVars[s]).irOrigin in (:introduceDerivatives, :indexReduction))))
  end : _keepDiscretes
  #= Not a representative: a discrete the demotion made algebraic. Of a pure alias of two discretes it demoted one;
     kept as the relay's representative it had no equation left and its held partner was substituted away (MSL
     ControlledTanks' radio buttons: `pre(shut.reset[2]) = false` then read no variable of the system). =#
  local _demoted = Set{Symbol}(Symbol(d) for d in _demotionPlan.toDemote)
  local (_ifEqRelay_eqs, _ifEqRelay_aliases) = eliminateIfEqRelays(EQUATIONS; preferKeep = _relayKeep, paramSyms = _paramSyms,
                                                                   avoid = _demoted)
  EQUATIONS = _ifEqRelay_eqs
  #= after OMBackend's index reduction, the fixed starts of the relay members dropped here hold on
     their representative (a dummy derivative's start: MSL DoublePendulumInitTip's v_rel_a_1) =#
  local _relayFixedStarts = simCode.indexReduced ? relayFixedStarts(algebraicVariables, _ifEqRelay_aliases, simCode) : String[]
  if !isempty(_ifEqRelay_aliases)
    @info "[RELAY] aliases" _ifEqRelay_aliases
    stateVariablesSym = _withoutRelayed(stateVariablesSym, _ifEqRelay_aliases)
    algebraicVariablesSym = _withoutRelayed(algebraicVariablesSym, _ifEqRelay_aliases)
    algebraicVariables = _withoutRelayed(algebraicVariables, _ifEqRelay_aliases)
    irreducibleSyms = _withoutRelayed(irreducibleSyms, _ifEqRelay_aliases)
    irreducibleSet = Set{Symbol}(irreducibleSyms)
    #= The pairs and equations of the dropped symbols out, the relay aliases substituted inside the surviving
       ones so a value side referencing an eliminated leaf (e.g. `variance_mu => variance_u`)
       resolves to the surviving rep symbol rather than leaving an undefined name. =#
    local _nBefore::Int = length(INITIAL_GUESS_EQUATIONS)
    INITIAL_GUESS_EQUATIONS = _relayedEquations(_isRelayedPair, INITIAL_GUESS_EQUATIONS, _ifEqRelay_aliases)
    @info "[RELAY] INITIAL_GUESS_EQUATIONS filtered" before=_nBefore after=length(INITIAL_GUESS_EQUATIONS)
    INITIAL_VALUE_EQUATIONS = _relayedEquations(_isRelayedPair, INITIAL_VALUE_EQUATIONS, _ifEqRelay_aliases)
    DISCRETE_START_VALUES = _relayedEquations(_isRelayedPair, DISCRETE_START_VALUES, _ifEqRelay_aliases)
    DISCRETE_DUMMY_EQUATIONS = _relayedEquations(_isRelayedDummy, DISCRETE_DUMMY_EQUATIONS, _ifEqRelay_aliases)
    IF_EQUATION_EVENTS = [_substSyms(ev, _ifEqRelay_aliases) for ev in IF_EQUATION_EVENTS]
    IF_EQUATION_EVENT_DECLARATION = buildIfEquationEventDecl(IF_EQUATION_EVENTS)
    CONDITIONAL_EQUATIONS = [_substSyms(eq, _ifEqRelay_aliases) for eq in CONDITIONAL_EQUATIONS]
  end
  #= Generate the legacy callback set against when-equations re-pointed at the
     surviving relay representatives, so callback lookups hit live unknowns. =#
  simCode = substituteRelayAliasesInWhens(simCode, _ifEqRelay_aliases)
  local CALL_BACK_EQUATIONS = createCallbackCode(modelName, simCode; generateSaveFunction = false)
  local NAMED_STATE_LOOKUPS = namedStateLookups(CALL_BACK_EQUATIONS, simCode)
  #= The callbacks read and write these by name in the state vector, so they
     must survive structural_simplify: an explicit algebraic a when body reads
     (`z = w2` with `w2 = w + 1`) became observed, and the affect failed with a
     KeyError. =#
  local _declared::Set{Symbol} = union!(Set{Symbol}(stateVariablesSym), algebraicVariablesSym)
  for _n in NAMED_STATE_LOOKUPS
    local _s = Symbol(_n)
    _s in _declared && !(_s in irreducibleSet) && (push!(irreducibleSet, _s); push!(irreducibleSyms, _s))
  end
  EQUATIONS = vcat(EQUATIONS,
                   DISCRETE_DUMMY_EQUATIONS,
                   CONDITIONAL_EQUATIONS)
  EQUATIONS = rewriteEquations(EQUATIONS, simCode)
  #= A state with der(v) = 0 must survive structural_simplify too: an initial
     algorithm or initial equation sets it, and it is read by name.
     ModelingToolkit turns such a state into a parameter unless it is
     irreducible (11.45 does; 11.21 kept it). =#
  for _s in zeroDerivativeSymbols(EQUATIONS)
    _s in irreducibleSet || (push!(irreducibleSet, _s); push!(irreducibleSyms, _s))
  end
  local _seenMtkEquationExprs::Set{String} = sizehint!(Set{String}(), length(EQUATIONS))
  local _dedupedMtkEquations::Vector{Expr} = Vector{Expr}(undef, length(EQUATIONS))
  local _nKeptMtkEquations::Int = 0
  for eq in EQUATIONS
    local key::String = string(stripLineNodes(eq))
    key in _seenMtkEquationExprs && continue
    push!(_seenMtkEquationExprs, key)
    _nKeptMtkEquations += 1
    _dedupedMtkEquations[_nKeptMtkEquations] = eq
  end
  if _nKeptMtkEquations < length(EQUATIONS)
    @debug "[MTK GEN: equations] removed $(length(EQUATIONS) - _nKeptMtkEquations) duplicate MTK equations after rewrite"
    EQUATIONS = resize!(_dedupedMtkEquations, _nKeptMtkEquations)
  end
  #= Reset the callback counter=#
  RESET_CALLBACKS()
  #=
    Formulate the problem as a DAE Problem.
    For this variant we keep it on its own line
    https://github.com/SciML/ModelingToolkit.jl/issues/998
  =#
  #=If our model name is separated by . replace it with __ =#
  local MODEL_NAME = modelName
  #= Decompose variables, equations, and start equations into (outer_defs, inner_refs).
     outer_defs go at module level (before model function) to avoid nested closure JIT.
     inner_refs go inside the model function body. =#
  local modelPrefix = "_" * MODEL_NAME * "_"
  local (varOuterDefs, varInnerRefs) = decomposeVariables(
    stateVariablesSym, algebraicVariablesSym; modelPrefix = modelPrefix)
  local (parOuterDefs, parInner) = decomposeParametersDeclaration(
    parVariablesSym; unassigned = unassignedParameters(parameters, simCode), modelPrefix = modelPrefix)
  #= StateSelect priorities of the declared variables only: one dropped since the
     classification has no binding to set metadata on (UndefVarError: MSL Fluid
     TanksWithOverflow's lowerTank_V, stateSelect = never). =#
  statePriorityPairs = filter(p -> first(p) in _declared, statePriorityPairs)
  local asserts::Vector{AssertCode} = assertEntries(simCode)
  model = quote
    $(CALL_BACK_EQUATIONS)
    #= The discretes of the discrete clusters (the direct-RHS initialization
       leaves them to the clusters' start bodies). =#
    $(liftedDiscretesDecl(simCode))
    #= The parameters the initialization computes (fixed = false, no binding). =#
    $(freeParametersDecl(simCode))
    #= The user's fixed values, which the initialization must hold. =#
    $(userPinsDecl(simCode, _ifEqRelay_aliases))
    $(discreteVariablesDecl(simCode))
    $(tunableParametersDecl())
    #= Variable constructor function definitions at module level (outside model function)
       to avoid JIT overhead from compiling nested closures.
       Variable constructors only return symbol tuples, so they have no scope dependencies. =#
    $(varOuterDefs)
    $(parOuterDefs)
    #= The variables' kinds and the asserts at module level too: in the build function, with
       its thousands of locals, Julia's lowering of it took 55 s (MSL LightningSegmentedTransmissionLine). =#
    function $(Symbol(modelPrefix, "simCodeKinds"))()
      return $(simCodeKindsExpr(simCode))
    end
    $(emitAssertsFunction(asserts, modelPrefix))
    function $(Symbol(MODEL_NAME * "Model"))(tspan = (0.0, 1.0))
      ModelingToolkit.@independent_variables t
      D = ModelingToolkit.Differential(t)
      $(parInner)
      #= Create array parameters with proper dimensions =#
      $(ARRAY_PARAMETERS...)
      #= Declare ifCond variables as discrete time-dependent parameters.
         These are modified by SymbolicContinuousCallback affects and are NOT
         part of the ODE state vector, so the solver never perturbs them. =#
      $(generateDiscreteIfCondDeclaration(ifCondParamDecls, ifCondParamNames, Symbol[Symbol(v) for v in ifConditionalVariables]))
      #=
        Only variables that are present in the equation system later should be a part of the variables in the MTK system.
        This means that certain algebraic variables should not be listed among the variables (These are the discrete variables).
      =#
      $(varInnerRefs)
      allVariables = Any[]
      #= Generate variables =#
      for constructor in variableConstructors
        vars = map(n -> (n, Symbolics.variable(n, T = Symbolics.FnType{Tuple, Real, Nothing})(t)), Base.invokelatest(constructor))
        push!(allVariables, vars)
      end
      vars = collect(Iterators.flatten(allVariables))
      #= Batch all variable assignments and metadata into a single eval call.
         Each individual eval triggers a world-age bump and JIT overhead.
         For models with 1000+ variables this reduces N evals to 1. =#
      local _batchBlock = Expr(:block)
      for (sym, var) in vars
        push!(_batchBlock.args, :($sym = $var))
      end
      #= what each variable is in the simulation code (`simCodeKind`) =#
      local _declared = Set{Symbol}(first.(vars))
      for (sym, kind) in Base.invokelatest($(Symbol(modelPrefix, "simCodeKinds")))
        sym in _declared || continue
        push!(_batchBlock.args, :($sym = SymbolicUtils.setmetadata($sym, OMBackend.CodeGeneration.SimCodeKind, $kind)))
      end
      local irreducibleSyms = $(irreducibleSyms)
      for sym in irreducibleSyms
        push!(_batchBlock.args, :($sym = SymbolicUtils.setmetadata($sym, ModelingToolkit.VariableIrreducible, true)))
      end
      local _statePriorityPairs = $(statePriorityPairs)
      for (sym, priority) in _statePriorityPairs
        push!(_batchBlock.args, :($sym = SymbolicUtils.setmetadata($sym, ModelingToolkit.VariableStatePriority, $priority)))
      end
      #= Dump the resolved variable-binding batch before `eval`. See
         CodeGeneration/MTKDump.jl. The dump runs at simulate time inside
         the model module, so it must reference MTKDump by its absolute
         module path (the model module does not import MTKDump). =#
      OMBackend.CodeGeneration.MTKDump.dumpBatchBlock(vars, irreducibleSyms, _statePriorityPairs, _batchBlock)
      eval(_batchBlock)
      # re-fetch decorated Nums from module scope (eval rebinds names but
      # local vars still holds pre-eval references)
      vars = [Base.invokelatest(getfield, @__MODULE__, sym) for (sym, _) in vars]
      #= The calls the parameter bindings share (_parameterBindingExpr). =#
      local _parameterCalls = Dict{UInt, Any}()
      #= Initial values for the continuous system. =#
      $(decomposeParameterEquationsInline(PARAMETER_EQUATIONS))
      #= Add ifCond discrete parameter values to pars dict =#
      $(generateIfCondParamAssignments(ifCondParamPairs))
      startEquationComponents = Any[]
      $(decomposeStartEquationsInline(INITIAL_GUESS_EQUATIONS, :startEquationComponents))
      initialValues = collect(Iterators.flatten(startEquationComponents))
      #= Process the final initial guesses =#
      startEquationComponents = Any[]
      $(decomposeStartEquationsInline(INITIAL_VALUE_EQUATIONS, :startEquationComponents))
      finalInitialValues = collect(Iterators.flatten(startEquationComponents))
      #= Equations =#
      equationComponents = Any[]
      $(decomposeEquationsInline(EQUATIONS, PARAMETER_ASSIGNMENTS, :equationComponents))
      eqs = collect(Iterators.flatten(equationComponents))
      eqs = Base.invokelatest(OMBackend.CodeGeneration.filterConstantEquations, eqs)
      eqs = Base.invokelatest(OMBackend.CodeGeneration.expandExpressionDerivatives, eqs)
      #= System(eqs, ...) requires eqs::Vector{Equation}; an equation-free model yields an untyped empty vector. =#
      eqs = convert(Vector{Symbolics.Equation}, eqs)
      #= Events and observed equations =#
      $(IF_EQUATION_EVENT_DECLARATION)
      $(generateAliasObservedBlock(simCode, _ifEqRelay_aliases))
      $(generateEliminatedObservedBlock(simCode, _ifEqRelay_aliases))
      #= Initial-equation constraints (from Modelica `initial equation` block).
         Passed as `initialization_eqs` to MTK so they actually constrain the
         t=0 state — the `initialValues` Pair list above is only a guess.
         Wrapped in invokelatest so symbol references resolve against the
         freshly-eval'd Symbolics bindings. =#
      local _algResults = $(earlyInitialAlgorithm ? :(Base.invokelatest(__runInitialAlgorithmEarly!)) : :(Dict{Symbol, Float64}()))
      function _buildInitialConstraintEqs()
        local _eqs = Symbolics.Equation[$([_substSyms(e, _ifEqRelay_aliases) for e in Base.ScopedValues.@with(HOMOTOPY_BLEND => usesHomotopy, MTK_CodeGenerationUtil.LAZY_CALL_BRANCHES => true,
                                             generateInitialEquationsAsConstraints(simCode.initialEquations, simCode))]...),
                                        $([_substSyms(e, _ifEqRelay_aliases) for e in getFixedStartConstraintsMTK(vcat(stateVariables, algebraicVariables, discreteVariables, _relayFixedStarts), simCode)]...)]
        $(emitInitAlgConstraintAppends(simCode)...)
        return _eqs
      end
      local initialConstraintEqs = Base.invokelatest(_buildInitialConstraintEqs)
      #= Also merge the early-eval init-algorithm results into `finalInitialValues`
         as hard u0 entries. Needed because the `_isPureODE` branch (state with
         der=0 and no algebraic constraints) skips `build_initializeprob` — MTK's
         init solver never runs, so the `initialization_eqs` set above would not
         be honoured on its own. With u0 set here, both the pure-ODE fast path
         and the DAE-with-init-solver path produce the same initial values. =#
      function _mergeInitAlgIntoU0!(fiv)
        $(emitInitAlgU0Appends(simCode)...)
        return fiv
      end
      Base.invokelatest(_mergeInitAlgIntoU0!, finalInitialValues)
      #= ODE System =#
      nonLinearSystem = $(odeSystemWithEvents(!isempty(ifConditionalVariables) || !isempty(IF_EQUATION_EVENTS), modelName;
                                              hasObserved = !isempty(simCode.aliasMap) ||
                                                            !isempty(simCode.eliminatedVariables)))
      firstOrderSystem = nonLinearSystem
      #= What reads the problem once it is built, made before the structural simplification: its observed filter
         keeps the observed variables these read. The relations and the discrete clusters the initialization
         settles (clusters of their own), the discrete clusters and the if-equation relations of the event
         iteration, the delay() arguments and delay times. In the latest world, like the event list: the symbolic
         variables are globals bound while the model is built (MSL Digital FullAdder's delay arguments). =#
      _ifInitLiterals = Base.invokelatest(() -> Any[$(IF_INIT_LITERALS...)])
      _initDiscreteClusters = Base.invokelatest(() -> Any[$(INIT_DISCRETE_CLUSTERS...)])
      local _discreteClusters::Vector{Any} = $(discreteClusterList(DISCRETE_CLUSTERS))
      local _ifRelationEntries::Vector{Any} = $(relationRefreshEntries(IF_RELATIONS))
      local _delayArguments::Vector{Any} = Base.invokelatest(() -> Any[$([c[2] for c in MTK_CodeGenerationUtil.DELAY_CALLS]...)])
      local _delayTimes::Vector{Any} = Base.invokelatest(() -> Any[$([c[3] for c in MTK_CodeGenerationUtil.DELAY_CALLS]...)])
      local _spatialArguments::Vector{Any} =
        Base.invokelatest(() -> Any[$([:(Any[$(c[2]...)]) for c in MTK_CodeGenerationUtil.SPATIAL_CALLS]...)])
      #= Structural simplification =#
      $(performStructuralSimplify(; observedFilter = simCode.observedFilter, split = !useDirectRHS, indexReduced = simCode.indexReduced,
                                  lateReads = [:_ifInitLiterals, :_initDiscreteClusters, :_discreteClusters, :_ifRelationEntries,
                                               :_delayArguments, :_delayTimes, :_spatialArguments],
                                  lateReadNames = MTK_CodeGenerationUtil.eventSideReadNames(simCode)))
      #= Inject observed equations post-simplification so they do not interfere
         with AffectSystem tearing during callback compilation. =#
      if @isdefined(observedEqs) && !isempty(observedEqs)
        #= One equation per left-hand side (injectObservedEquations): both alias and eliminated observed blocks can
           produce the same equation. =#
        reducedSystem = OMBackend.CodeGeneration.injectObservedEquations(reducedSystem, observedEqs)
      end
      #= Callbacks setup =#
      local eventParameters = [$(PARAMETER_RAW_ARRAY...)]
      #= Wrap discrete start values in a function and call with invokelatest to avoid world-age issues =#
      function _getDiscreteVars()
        collect(values(OrderedDict($(DISCRETE_START_VALUES...))))
      end
      local discreteVars = Base.invokelatest(_getDiscreteVars)
      eventParameters = vcat(eventParameters, discreteVars)
      local aux = Vector{Any}(undef, 3)
      aux[1] = eventParameters
      aux[2] = Float64[]
      aux[3] = reducedSystem
      #= Maps OMBackend variable indices to actual state indices =#
      callbacks = $(Symbol("$(MODEL_NAME)CallbackSet"))(aux)
      #= Split initial values =#
      local _finalInitialValuesForSplit = Pair{Any, Any}[p for p in finalInitialValues]
      local _initialValuesForSplit = Pair{Any, Any}[p for p in initialValues]
      (reducedSystem, finalInitialValues) = Base.invokelatest(
        OMBackend.CodeGeneration.splitInitialValues, reducedSystem, _finalInitialValuesForSplit, _initialValuesForSplit, pars)
      reducedSystem = Base.invokelatest(OMBackend.CodeGeneration.mergeSoftGuesses,
        reducedSystem, Pair{Any, Any}[$(RELAY_GUESS_PAIRS...)])
      reducedSystem = Base.invokelatest(OMBackend.CodeGeneration.mergeSoftGuesses,
        reducedSystem, Pair{Any, Any}[$(TRUSTED_GUESS_PAIRS...)]; force = true)
      #= Build ODEProblem. The codegen-time strategy (DirectRHS / structural
         transition / standard DAE-with-init-solver) is picked here; the
         structural-transition branch additionally dispatches at runtime on
         the mass matrix. See `emitProblemConstruction` and its three
         strategy emitters for the full rationale. =#
      #= The set the problem is built with (withProblemCallbacks replaces it). =#
      local _buildCallbacks = callbacks
      $(emitProblemConstruction(useDirectRHS, skipInitializeProb))
      OMBackend.CodeGeneration.checkNamedStateLookups(problem, $(NAMED_STATE_LOOKUPS))
      $(emitDiscreteClusters(simCode, DISCRETE_CLUSTERS, :_discreteClusters))
      #= Only with delay() calls: a callback on every model made each one a model with
         events (OMSurrogates' UDEs refuse those). =#
      $(isempty(MTK_CodeGenerationUtil.DELAY_CALLS) ? :() :
        :(callbacks = OMBackend.CodeGeneration.withDelayEvents(callbacks, $(QuoteNode(Symbol(MODEL_NAME))))))
      $(emitRelationRefresh(:_ifRelationEntries))
      callbacks = OMBackend.CodeGeneration.withHeldDiscretes(callbacks, problem, $(heldDiscreteNames(DISCRETE_DUMMY_EQUATIONS)),
                                                             $(integralDiscreteNames(discreteVariablesSym, simCode)))
      #= Asserts after the event iteration: they check the settled state. =#
      $(emitAssertCallback(simCode, asserts, modelPrefix))
      callbacks = OMBackend.CodeGeneration.withDelayRecords(callbacks, problem, $(QuoteNode(Symbol(MODEL_NAME))),
                                                            _delayArguments, _delayTimes)
      callbacks = OMBackend.CodeGeneration.withSpatialRecords(callbacks, problem, $(QuoteNode(Symbol(MODEL_NAME))),
                                                              _spatialArguments)
      #= First among the discrete callbacks: it reads the step as the solver took it. =#
      callbacks = OMBackend.CodeGeneration.withAlgebraicStepControl(callbacks, problem)
      #= The problem carries them all: a solve uses the problem's. =#
      problem = OMBackend.CodeGeneration.withProblemCallbacks(problem, _buildCallbacks, callbacks)
      return (problem, callbacks, finalInitialValues, initialValues, reducedSystem, tspan, pars, vars, irreducibleSyms)
    end
  end
  #= Qualify bare Modelica function calls with OMBackend.CodeGeneration. prefix.
     This covers all generated code: equations, parameter assignments, start conditions. =#
  local funcNames = OrderedSet{Symbol}(Symbol(f.name) for f in simCode.functions)
  if !isempty(funcNames)
    qualifyModelicaFunctions!(model, funcNames)
  end
  return hoistBuildClosures!(model, Symbol(MODEL_NAME * "Model"))
end

"The variables `names` without those the relay elimination dropped (the keys of `aliases`)."
_withoutRelayed(names::Vector{Symbol}, aliases::Dict{Symbol, Symbol})::Vector{Symbol} =
  Symbol[s for s in names if !haskey(aliases, s)]
_withoutRelayed(names::Vector{String}, aliases::Dict{Symbol, Symbol})::Vector{String} =
  String[s for s in names if !haskey(aliases, Symbol(s))]

"Whether `eq` is a pair `x => v` of a variable `x` the relay elimination dropped (a key of `aliases`)."
function _isRelayedPair(eq::Expr, aliases::Dict{Symbol, Symbol})::Bool
  local inner::Any = _unwrapBlock(eq)
  (inner isa Expr && inner.head === :call && length(inner.args) == 3 && inner.args[1] === :(=>)) || return false
  local x::Any = inner.args[2]
  return x isa Symbol && haskey(aliases, x)
end

"Whether `eq` is the equation `der(x) ~ v` of a variable `x` the relay elimination dropped (a key of `aliases`)."
function _isRelayedDummy(eq::Expr, aliases::Dict{Symbol, Symbol})::Bool
  local inner::Any = _unwrapBlock(eq)
  (inner isa Expr && inner.head === :call && length(inner.args) == 3 && inner.args[1] === :~) || return false
  local lhs::Any = _unwrapBlock(inner.args[2])
  (lhs isa Expr && lhs.head === :call && length(lhs.args) == 2 &&
   (lhs.args[1] === :der || lhs.args[1] === :D)) || return false
  local x::Union{Nothing, Symbol} = _simpleLeafSymbol(lhs.args[2])
  return x !== nothing && haskey(aliases, x)
end

"The `equations` that are not `isRelayed(eq, aliases)`, with the relay aliases substituted in them."
function _relayedEquations(isRelayed::F, equations::Vector{Expr}, aliases::Dict{Symbol, Symbol})::Vector{Expr} where {F}
  local out::Vector{Expr} = Vector{Expr}(undef, length(equations))
  local n::Int = 0
  for eq in equations
    isRelayed(eq, aliases) && continue
    n += 1
    out[n] = _substSyms(eq, aliases)
  end
  return resize!(out, n)
end

#= The build function's `Base.invokelatest(() -> body)` calls (the if-equation events, the discrete clusters, the
   if-relations' start literals, the delays) as functions of the model's module. Julia's lowering of a function is
   quadratic in its closures: MSL BatchPlant's build function held 471, and lowering it took 2.4-4.6 s, 0.7 s without
   these. =#

"""
    hoistBuildClosures!(model, buildName) -> model

Each `Base.invokelatest(() -> body)` of the build function `buildName` in `model` (a block of the module's
definitions) as `Base.invokelatest(_<buildName>_part<k>, x...)`, `_<buildName>_part<k>(x...) = body` a function of
the module defined before it (named by the build function: the structural modes of a model share its module), `x` the build function's locals the body reads (`_buildLocals`): the values the closure read, read
at the same time (it was called at once). Not one in a loop, a `let`, a `try` or a closure (their own locals), nor a
body that assigns a local of the build function. The same body twice (but for its line numbers) is one function (the
discrete clusters: an instance set for the initialization and one for the solve, each call its own).
"""
function hoistBuildClosures!(model::Expr, buildName::Symbol)::Expr
  local k::Union{Nothing, Int} = findfirst(a -> a isa Expr && a.head === :function && a.args[1] isa Expr &&
                                                a.args[1].head === :call && a.args[1].args[1] === buildName, model.args)
  k === nothing && return model
  local build::Expr = model.args[k]
  local locals::Set{Symbol} = _buildLocals(build)
  local parts::Vector{Expr} = Expr[]
  local named::Vector{Tuple{Any, Vector{Symbol}, Symbol}} = Tuple{Any, Vector{Symbol}, Symbol}[]
  _hoistInvokelatest!(build.args[2], locals, parts, named, string("_", buildName, "_part"))
  isempty(parts) && return model
  splice!(model.args, k:(k - 1), parts)
  return model
end

"""
The locals of the build function `fn`: its arguments and the names its body assigns, declares `local`, defines as a
function (`function f` or `f(x) = ...`), or declares with ModelingToolkit's variable macros (`x`, `x(t)`, `x(t) = v`,
`x(t)[1:n]`, a `begin` block of them), outside a new scope (a loop, `let`, `try`, a closure, a comprehension, quoted
code); inside other macros too (`@named x = ...`). A name counted that is not a local is harmless (a hoisted body gets
it as an argument, read at the same time), a local missed is not (the hoisted body would read the module's global).
"""
function _buildLocals(fn::Expr)::Set{Symbol}
  local out::Set{Symbol} = Set{Symbol}()
  for a in fn.args[1].args[2:end]
    _assignedNames!(out, a isa Expr && a.head === :kw ? a.args[1] : a)
  end
  _buildLocals!(out, fn.args[2])
  return out
end

const _MTK_VARIABLE_MACROS = (Symbol("@independent_variables"), Symbol("@variables"), Symbol("@parameters"))

"The heads of the expressions that open a new scope or are not code of the build function (_buildLocals)."
const _NEW_SCOPE_HEADS = (:function, :->, :for, :while, :let, :try, :comprehension, :generator, :typed_comprehension,
                          :quote, :struct, :module)

"""
The names the left side `x` of an assignment or a `local` declaration binds into `out`: `x`, `x::T`, `x = v`,
`(a, b)`, `(; a, b)`, `x = default` (an argument), and `f(x)` / `f(x) where T` (a short-form function).
"""
function _assignedNames!(out::Set{Symbol}, @nospecialize(x))::Nothing
  if x isa Symbol
    push!(out, x)
  elseif x isa Expr && x.head in (:(=), :(::), :where, :call, :kw)
    _assignedNames!(out, x.args[1])
  elseif x isa Expr && x.head in (:tuple, :parameters)
    foreach(y -> _assignedNames!(out, y), x.args)
  end
  return nothing
end

"""
The name each argument `y` of a ModelingToolkit variable macro declares into `out`: `x`, `x(t)`, `x = v`,
`x(t)[1:n]`, `x::T`, the declarations of a `begin` block (its metadata vectors declare nothing).
"""
function _declaredVariables!(out::Set{Symbol}, @nospecialize(y))::Nothing
  if y isa Symbol
    push!(out, y)
  elseif y isa Expr && y.head in (:(=), :call, :ref, :(::))
    _declaredVariables!(out, y.args[1])
  elseif y isa Expr && y.head === :block
    foreach(a -> _declaredVariables!(out, a), y.args)
  end
  return nothing
end

"""
The locals the build function's body `e` binds into `out` (_buildLocals).
"""
function _buildLocals!(out::Set{Symbol}, @nospecialize(e))::Nothing
  e isa Expr || return nothing
  if e.head === :local
    for x in e.args
      _assignedNames!(out, x)
    end
  elseif e.head === :(=)
    local lhs::Any = e.args[1]
    _assignedNames!(out, lhs)
    #= the right side of a short-form function is its body, a new scope =#
    (lhs isa Expr && lhs.head in (:call, :where)) || _buildLocals!(out, e.args[2])
  elseif e.head === :function
    e.args[1] isa Expr && _assignedNames!(out, e.args[1])
  elseif e.head === :macrocall
    local m::Any = e.args[1]
    local name::Any = m isa Expr && m.head === :. ? m.args[2].value : m
    if name in _MTK_VARIABLE_MACROS
      foreach(y -> _declaredVariables!(out, y), e.args[2:end])
    else
      foreach(a -> _buildLocals!(out, a), e.args[2:end])
    end
  elseif !(e.head in _NEW_SCOPE_HEADS)
    foreach(a -> _buildLocals!(out, a), e.args)
  end
  return nothing
end

"Whether `e` is `Base.invokelatest(() -> body)`."
_isInvokelatestClosure(@nospecialize(e))::Bool =
  e isa Expr && e.head === :call && length(e.args) == 2 && e.args[2] isa Expr && e.args[2].head === :-> &&
  _isInvokeLatest(e.args[1]) && e.args[2].args[1] == Expr(:tuple)

"""
`e`'s `Base.invokelatest(() -> body)` calls hoisted (`hoistBuildClosures!`) into `parts`, each function's body,
arguments and name (`prefix` and its number) in `named`; not into a new scope.
"""
function _hoistInvokelatest!(@nospecialize(e), locals::Set{Symbol}, parts::Vector{Expr},
                             named::Vector{Tuple{Any, Vector{Symbol}, Symbol}}, prefix::String)::Nothing
  e isa Expr || return nothing
  e.head in (:quote, :function, :->, :for, :while, :let, :try, :comprehension, :generator, :typed_comprehension,
             :macrocall) && return nothing
  for (i, a) in enumerate(e.args)
    if _isInvokelatestClosure(a)
      local body::Any = a.args[2].args[2]
      local own::Set{Symbol} = _ownNames(Expr(:block, body))
      isempty(intersect(own, locals)) || continue
      local reads::Vector{Symbol} = sort!(collect(intersect(_readNames!(Set{Symbol}(), body), locals)))
      #= the same body by its code: the discrete clusters' two lists differ in their line numbers =#
      local same::Union{Nothing, Int} = findfirst(p -> p[2] == reads && _sameCode(p[1], body), named)
      local name::Symbol = same === nothing ? Symbol(prefix, length(parts) + 1) : named[same][3]
      if same === nothing
        push!(parts, :(function $(name)($(reads...)) $(_splitClosureList!(deepcopy(body), reads, parts, name)) end))
        push!(named, (body, reads, name))
      end
      e.args[i] = :(Base.invokelatest($(name), $(reads...)))
    else
      _hoistInvokelatest!(a, locals, parts, named, prefix)
    end
  end
  return nothing
end

"How many closures a hoisted list may hold in one function (`_splitClosureList!`)."
const _MAX_CLOSURES_PER_FUNCTION = 8

"The closures (`->`) in `e`, nested ones included."
function _closureCount(@nospecialize(e))::Int
  e isa Expr || return 0
  return (e.head === :-> ? 1 : 0) + sum(_closureCount, e.args; init = 0)
end

"""
A hoisted body `body` (the list of a build function's callbacks: `[cb, ...]`, `T[cb, ...]`) with more than
`_MAX_CLOSURES_PER_FUNCTION` closures: each element that holds a closure as a call of a function of its own in `parts`,
`<name>_<j>(x...)`, `x` the part's arguments `reads` the element reads. Julia's lowering of a function is quadratic
in its closures: MSL BatchPlant's if-equation callbacks, 43 closures in one function, took 0.18 s. Other bodies as
they are.
"""
function _splitClosureList!(body::Expr, reads::Vector{Symbol}, parts::Vector{Expr}, name::Symbol)::Expr
  local list::Expr = body.head === :block && count(a -> !(a isa LineNumberNode), body.args) == 1 ?
    body.args[findfirst(a -> !(a isa LineNumberNode), body.args)] : body
  (list.head in (:vect, :ref) && _closureCount(list) > _MAX_CLOSURES_PER_FUNCTION) || return body
  local readSet::Set{Symbol} = Set{Symbol}(reads)
  for j in (list.head === :ref ? 2 : 1):length(list.args)
    local el::Any = list.args[j]
    _closureCount(el) == 0 && continue
    local elReads::Vector{Symbol} = sort!(collect(intersect(_readNames!(Set{Symbol}(), el), readSet)))
    local elName::Symbol = Symbol(name, "_", j)
    push!(parts, :(function $(elName)($(elReads...)) $(el) end))
    list.args[j] = :($(elName)($(elReads...)))
  end
  return body
end
_splitClosureList!(@nospecialize(body), ::Vector{Symbol}, ::Vector{Expr}, ::Symbol) = body

"""
The names `e` reads (its symbols but quoted code, keyword names, macro names), into `out`; an over-approximation
(a name of a nested closure's own counts), bounded by the build function's locals.
"""
function _readNames!(out::Set{Symbol}, @nospecialize(e))::Set{Symbol}
  if e isa Symbol
    push!(out, e)
  elseif e isa Expr
    e.head === :quote && return _interpolatedNames!(out, e)
    for (i, a) in enumerate(e.args)
      (e.head === :kw && i == 1) && continue
      (e.head === :macrocall && i == 1) && continue
      _readNames!(out, a)
    end
  end
  return out
end

"""
Whether the code `a` and `b` are the same but for line numbers, in quoted code too, their literal values compared by
`isequal` (an Expr's own `==` compares them by identity: two equal `Vector{String}` literals differ).
"""
function _sameCode(@nospecialize(a), @nospecialize(b))::Bool
  if a isa Expr
    (b isa Expr && a.head === b.head) || return false
    local xs::Vector{Any} = a.args
    local ys::Vector{Any} = b.args
    local i::Int = _nextCodeIndex(xs, 1)
    local j::Int = _nextCodeIndex(ys, 1)
    while i <= length(xs) && j <= length(ys)
      _sameCode(xs[i], ys[j]) || return false
      i = _nextCodeIndex(xs, i + 1)
      j = _nextCodeIndex(ys, j + 1)
    end
    return i > length(xs) && j > length(ys)
  end
  a isa QuoteNode && return b isa QuoteNode && _sameCode(a.value, b.value)
  return typeof(a) === typeof(b) && isequal(a, b)
end

"The index of the first of `args` from `k` on that is no line number; `length(args) + 1` without one."
function _nextCodeIndex(args::Vector{Any}, k::Int)::Int
  local i::Int = k
  while i <= length(args) && args[i] isa LineNumberNode
    i += 1
  end
  return i
end

"The names a quoted expression interpolates (`\$x`)."
function _interpolatedNames!(out::Set{Symbol}, @nospecialize(e))::Set{Symbol}
  e isa Expr || return out
  e.head === :$ && return _readNames!(out, e.args[1])
  foreach(a -> _interpolatedNames!(out, a), e.args)
  return out
end

"""
   Creates equations from the residual equations in unsorted order
"""
createResidualEquationsMTK(::Vector, ::Vector, equations::AbstractVector{SC.RESIDUAL_EQUATION},
                           simCode::SC.SIM_CODE)::Vector{Expr} =
  Expr[:(0 ~ $(expToJuliaExpMTK(eq.exp, simCode))) for eq in equations]


"""
    generateAliasObservedBlock(simCode)

Generate a code block that creates observed equations for eliminated alias variables.
Each alias entry produces:
  - A symbolic variable declaration for the eliminated variable
  - An observed equation: `eliminated(t) ~ representative(t)` (or negated)
These are passed to `ODESystem` via the `observed` keyword so that eliminated
variables remain accessible in the solution (e.g. `sol[var"eliminated"]`).
"""
function generateAliasObservedBlock(simCode::SC.SIM_CODE,
                                    relayAliases::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}())
  if isempty(simCode.aliasMap) && isempty(relayAliases)
    return :(observedEqs = [])
  end
  #= Generate the observed equations as runtime code.
     The alias map entries are known at code-gen time, so we can embed
     the variable names as string literals. At runtime, these create
     Symbolics variables and equations. =#
  local nAliases::Int = length(simCode.aliasMap)
  local obsEntries = Vector{Tuple{Symbol, Symbol, Bool}}(undef, nAliases + length(relayAliases))
  local emittedElims::Set{Symbol} = Set{Symbol}()
  for (i, entry) in enumerate(simCode.aliasMap)
    local elimSym::Symbol = Symbol(entry.eliminatedName)
    local repSym::Symbol = Symbol(entry.representativeName)
    push!(emittedElims, elimSym)
    obsEntries[i] = (elimSym, get(relayAliases, repSym, repSym), entry.negated)
  end
  local nEntries::Int = nAliases
  for elimSym in sort!(collect(keys(relayAliases)))
    elimSym in emittedElims && continue
    nEntries += 1
    obsEntries[nEntries] = (elimSym, _relayRepresentative(relayAliases, relayAliases[elimSym]), false)
  end
  resize!(obsEntries, nEntries)
  #= Collect eliminated symbol names at code-gen time. The Num objects
     are constructed at runtime (below) using the function-scope `t` so
     they share the system's independent variable. =#
  local elimSymbols::Vector{Symbol} = unique!(Symbol[first(entry) for entry in obsEntries])
  return quote
    #= Build eliminated alias variables at function scope so they share
       the `@independent_variables t` object with the main system, then
       bind their names into the module namespace via a single eval (with
       the Num objects embedded by value). Using `ModelingToolkit.t_nounits`
       here would create variables with a different iv, which later trips
       `validate_operator` with `iv::Nothing` during Pantelides. =#
    local _elimBatch = Expr(:block)
    for _elimName in $(elimSymbols)
      local _elimVar = Symbolics.variable(_elimName,
                                          T = Symbolics.FnType{Tuple, Real, Nothing})(t)
      push!(_elimBatch.args, :($_elimName = $_elimVar))
    end
    eval(_elimBatch)
    #= Create observed equations using module lookups so symbols created by
       the preceding eval are visible without relying on generated helper
       function global resolution. =#
    observedEqs = Symbolics.Equation[]
    for (_elimName, _repName, _negated) in $(obsEntries)
      local _elimVar = Base.invokelatest(getfield, @__MODULE__, _elimName)
      local _repVar = Base.invokelatest(getfield, @__MODULE__, _repName)
      push!(observedEqs, _negated ? (_elimVar ~ -_repVar) : (_elimVar ~ _repVar))
    end
  end
end

"The representative the relay `aliases` lead from `sym` to; of a cycle the first name met twice."
function _relayRepresentative(aliases::Dict{Symbol, Symbol}, sym::Symbol)::Symbol
  local next::Union{Nothing, Symbol} = get(aliases, sym, nothing)
  next === nothing && return sym
  local cur::Symbol = sym
  local seen::Set{Symbol} = Set{Symbol}()
  while next !== nothing && !(cur in seen)
    push!(seen, cur)
    cur = next
    next = get(aliases, cur, nothing)
  end
  return cur
end

"""
The eliminated pairs in an order where each equation comes after the
eliminated variables it reads (the observed equations are evaluated in
order). The passes append their pairs one after another, and an earlier
pair can read a later one's variable (the fold's `total` reading the
output-only `v[2]`, a name of the second alias pass). Depth first, with a
stack (a long chain); a cycle is broken where the search entered it.
"""
function _eliminatedDependencyOrder(elimVars::Vector{String}, elimEqs::Vector{SC.RESIDUAL_EQUATION})::Vector{Int}
  local position = Dict(v => i for (i, v) in enumerate(elimVars))
  local reads = map(elimEqs) do eq
    local names = SC.identifierNames!(OrderedSet{String}(), eq.exp)
    filter!(>(0), Int[get(position, n, 0) for n in names])
  end
  local order::Vector{Int} = Vector{Int}(undef, length(elimVars))
  local nPlaced::Int = 0
  local state = zeros(Int8, length(elimVars))  #= 0 new, 1 on the stack, 2 placed =#
  local stack = Tuple{Int, Int}[]               #= (pair, its next read) =#
  for root in eachindex(elimVars)
    state[root] == 0 || continue
    state[root] = 1
    push!(stack, (root, 1))
    while !isempty(stack)
      local (i, k) = stack[end]
      if k <= length(reads[i])
        stack[end] = (i, k + 1)
        local j = reads[i][k]
        if state[j] == 0
          state[j] = 1
          push!(stack, (j, 1))
        end
      else
        pop!(stack)
        state[i] = 2
        nPlaced += 1
        order[nPlaced] = i
      end
    end
  end
  return order
end

function generateEliminatedObservedBlock(simCode::SC.SIM_CODE,
                                         relayAliases::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}())
  if isempty(simCode.eliminatedVariables)
    return :()
  end
  local elimVars = simCode.eliminatedVariables
  local elimEqs = simCode.eliminatedEquations
  @assert length(elimVars) == length(elimEqs) "eliminatedVariables and eliminatedEquations must be parallel"
  #= Always create Symbolics bindings for every eliminated variable so that
     other observed equations (and any downstream code) can resolve the
     variable name against a valid Num. Without this, an eliminated variable
     that is referenced by another eliminated variable's residual would raise
     a UndefVarError at module eval time (observed in DCEE_Start/DCPM_Start,
     where `wMechanical` is referenced by sibling eliminated equations). =#
  local allElimSymbols = Symbol[Symbol(v) for v in elimVars]
  #= A residual with a der() call: solved as `elimVar ~ Differential(t)(x)`
     it is rejected when MTK builds the initialization system with the iv-less
     3-arg `System(eqs, vars, ps)` constructor (validate_operator:
     OperatorIndepvarMismatchError). der(x) is replaced by the right side of
     x's explicit equation (substituteDerivatives); without one the variable
     is left out. =#
  #= Names already emitted by `generateAliasObservedBlock` from `aliasMap`
     have a direct `elim ~ rep` observed equation. Re-deriving the same
     observation here via `symbolic_linear_solve(0 ~ residual, elim)` is redundant and
     fails when the residual has already been alias-substituted (the
     residual no longer mentions `elim` and `symbolic_linear_solve` returns NaN, which
     then propagates into `sol(t; idxs = elim)`). =#
  local aliasNames = OrderedSet{String}(entry.eliminatedName for entry in simCode.aliasMap)
  union!(aliasNames, string.(keys(relayAliases)))
  local solveBodyExprs = Expr[]
  for i in _eliminatedDependencyOrder(elimVars, elimEqs)
    local varName = elimVars[i]
    varName in aliasNames && continue
    local elimSym = Symbol(varName)
    local residualExpr = expToJuliaExpMTK(elimEqs[i].exp, simCode)
    if !isempty(relayAliases)
      residualExpr = _substSyms(residualExpr, relayAliases)
    end
    if containsDerCall(elimEqs[i].exp)
      #= `a = der(x)`: der(x) by its explicit equation `D(x) ~ f` (the system's
         equations, `eqs`). It was left out: `a` was in no result (an
         acceleration sensor's output, OpenModelica has it). Without such an
         equation, as before: left out. =#
      push!(solveBodyExprs, quote
        local _elimResidual = OMBackend.CodeGeneration.substituteDerivatives($(residualExpr), eqs)
        if _elimResidual !== nothing
          push!(_elimObsEqs, $(elimSym) ~ Symbolics.symbolic_linear_solve(0 ~ _elimResidual, $(elimSym)))
        end
      end)
      continue
    end
    push!(solveBodyExprs, quote
      local _elimResidual = $(residualExpr)
      local _elimRhs = Symbolics.symbolic_linear_solve(0 ~ _elimResidual, $(elimSym))
      push!(_elimObsEqs, $(elimSym) ~ _elimRhs)
    end)
  end
  return quote
    #= Build eliminated non-dynamic variables at function scope so they
       share the function-scope `@independent_variables t` object with the
       main system, then bind their names into the module namespace via a
       single eval (with the Num objects embedded by value). =#
    local _elimBatch = Expr(:block)
    for _elimName in $(allElimSymbols)
      local _elimVar = Symbolics.variable(_elimName,
                                          T = Symbolics.FnType{Tuple, Real, Nothing})(t)
      push!(_elimBatch.args, :($_elimName = $_elimVar))
    end
    eval(_elimBatch)
    #= Solve residuals and create observed equations. Wrapped in a function
       + invokelatest to handle world-age from the preceding eval. Variables
       whose der() has no explicit equation are skipped here but still have
       bindings above, so any sibling residual referencing them resolves. =#
    function _solveEliminatedObserved()
      local _elimObsEqs = Symbolics.Equation[]
      $(solveBodyExprs...)
      return _elimObsEqs
    end
    append!(observedEqs, Base.invokelatest(_solveEliminatedObserved))
  end
end
