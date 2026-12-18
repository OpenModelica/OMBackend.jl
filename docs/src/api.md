```@meta
CurrentModule = OMBackend
```

# API reference

The names on this page are OMBackend's public API: they are marked `public` and hold for all of 2.x. 1.3.0 replaced
`printModel`, `modelToString` and `writeModelToFile` with [`exportModel`](@ref); 2.0.0 removed the 0.x names that 1.0
renamed ([Removed in 2.0](@ref)); 2.2.0 added `translate(lower, name; scalarize)` for another frontend.
Nothing is exported: call them as `OMBackend.name`. Every other name is internal and may change in any release.

## Translate

```@docs
OMBackend.translate
OMBackend.BackendMode
OMBackend.MTK_MODE
OMBackend.IMTK_MODE
OMBackend.EliminationOptions
OMBackend.explainIndexReduction
OMBackend.scalarizedFallbackReason
OMBackend.canonicalName
```

## Simulate

```@docs
OMBackend.simulate
OMBackend.resimulate
OMBackend.getMTKProblem
OMBackend.defaultSolver
OMBackend.daeFallbackSolver
OMBackend.variableValues
OMBackend.eventCallbacks
OMBackend.isEventCallback
OMBackend.isStepControl
OMBackend.ModelicaAssertionError
OMBackend.plot
```

## Tunable parameters

Parameters kept symbolic at translate time, set again at each simulate without a new translation. OMSurrogates
builds on these (parametric models, surrogates, neural blocks trained in the compiled model).

```@docs
OMBackend.withTunableParameters
OMBackend.withFixedParameters
OMBackend.isTunable
OMBackend.pristineParameters
OMBackend.buildId
```

## Inspect and export models

```@docs
OMBackend.availableModels
OMBackend.exportModel
OMBackend.ExportFormat
OMBackend.JuliaSource
OMBackend.Executable
```

## Caches

```@docs
OMBackend.clearCaches!
OMBackend.forgetModel
```

## Removed in 2.0

The 0.x names that 1.0 renamed, deprecated through 1.x, are removed in 2.0.

| removed | use |
|:---|:---|
| `simulateModel(name; MODE)` | `simulate(name; mode)` |
| `resimulateModel(name; MODE)` | `resimulate(name; mode)` |
| `getVariableValues` | `variableValues` |
| `translate(fm; BackendMode, scalarized)` | `translate(fm; mode, scalarize)` |
| `translateReducedArrays(fm; BackendMode)` | `translate(fm; scalarize = false, mode)` |

`availableModels` returns a `Vector{String}` (0.x: one `String` with headings). `generateTargetCode`, `knownValues`
and `dumpGeneratedCode` are internal.

## Index

```@index
Pages = ["api.md"]
```
