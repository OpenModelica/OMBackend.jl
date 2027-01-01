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

"""
    InitialMatching(matchRow, nRows, freeColumns, steady)

The causal level of the initialization (`causalSchedule!`): each instance of the initial equations (by class in their
order, then by column) matched to an unknown it reaches (a state element that is not fixed, directly or through the
algebraic unknowns it depends on, or a free parameter's element: unknown `nStates + k` the `k`-th of `freeColumns`), the
instances' number, the free parameter elements (name, column-major index), the states whose derivative an instance reads
(`der(x) = 0` is solved for `x` where it can be). Free states no initial equation reaches
keep their start values (as omc). An instance no unknown is left for has 0: an initial equation beyond the free
states (two inductors in series, each with `i = 0`: one current is a state), out of the square system and checked
at the solution (as omc removes a redundant consistent initial equation).
"""
struct InitialMatching
  matchRow::Vector{Int}
  nRows::Int
  freeColumns::Vector{Tuple{String, Int}}
  steady::Set{Int}
end

"""
    InitialSystem(blockBase, rowBase, nLoop, reads)

The initialization as OpenModelica's initial system (`_initialSystem`): besides the free states and parameters of the
square system (`InitialMatching`), the unknowns of the algebraic loops the initial equations reach are unknowns of the
initial solve and the loops' residuals its rows, solved from the start values in blocks sorted by the structure. Per
loop block the offset of its unknowns among the loops' unknowns (-1: solved in the equations), per instance solved
alone (nonlinear in its unknown) its offset, the loops' unknowns' number, and per row of the solve (the square
system's initial equations, then the loops' residuals in their unknowns' order) the unknowns it reads (the free
states, the free parameters, then the loops' unknowns; directly or through the unknowns solved explicitly; `nothing`
where that would be large). OpenModelica solves MSL RobotR3's locked bearing friction `a_relfric = if locked then 0
else ...` for `sa` alone, after the initial equations fixed the accelerations: its residual is zero at the start value
and stays there (sa = 0, the motor holds the load). A solve of the states alone has no unknown there: it kept the
motor's current at its start and the loop put the load into the friction (sa = 1304 > tau0_max: the bearing slid).
"""
struct InitialSystem
  blockBase::Vector{Int}
  rowBase::Dict{Int, Int}
  nLoop::Int
  reads::Union{Nothing, Vector{Vector{Int}}}
end

"""
    Schedule(elements, nUnknowns, matchRow, batches, pos, producer, loops, hasArrays, large, deps, pattern, solutions,
             torn, initial, initialSystem, needed, relNeeded, invariant)

The causal level of a domain system (`causalSchedule!`): the instances' elements and the unknowns' number (states,
algebraic variables, the discrete variables equations compute), each row's matched unknown, the schedule (batches of
instances of a class, each row's position and each unknown's producing row, the loop blocks and their families),
whether the model keeps arrays a loop may go through, the large blocks (solved by a Newton solve of their own), the
rows each state derivative depends on and the Jacobian's sparsity pattern (`nothing` where not computed); each
(class, access) a batch or a torn block solves for its unknown, solved (`_solveFor`: the target and its value;
`nothing` where the class is nonlinear in it), each large block torn (`_tearBlock`; `nothing` for another block), the
initialization's matching (`InitialMatching`) and its system with the loops it reaches (`InitialSystem`), and per row
whether the state derivatives need it (the right-hand side), whether the relations need it (the crossing functions),
whether it is time-invariant (an explicit solution from parameters and invariant unknowns only: computed once per
solve after the initialization).
"""
struct Schedule
  elements::InstanceTable
  nUnknowns::Int
  matchRow::Vector{Int}
  batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}
  pos::Vector{Int}
  producer::Vector{Int}
  loops::LoopBlocks
  hasArrays::Bool
  large::BitVector
  deps::Union{Nothing, Vector{Vector{Int}}}
  pattern::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}}
  solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}}
  torn::Vector{Union{Nothing, TornBlock}}
  initial::InitialMatching
  initialSystem::InitialSystem
  needed::BitVector
  relNeeded::BitVector
  invariant::BitVector
end

"""
    domainPasses!(g) -> Gen

The domain level's passes on the domain system `g` (`domainSystem`): its classes rerolled and folded, the alias
variables read through their roots, semiLinear chains rewritten (MLS 3.7.2.5), the discrete variables equations
compute numbered as unknowns of the system (after the states and algebraic variables), and the delay() calls
numbered (`_numberDelays!`).
"""
function domainPasses!(g::Gen)::Gen
  g.classes = _reroll(g.classes)
  g.classes = EqClass[EqClass(_folded(c.lhs), _folded(c.rhs), c.nslots, c.domain, c.nrel, c.text, c.nsample) for c in g.classes]
  g.initClasses = EqClass[EqClass(_folded(c.lhs), _folded(c.rhs), c.nslots, c.domain, c.nrel, c.text, c.nsample)
                          for c in g.initClasses]
  local nAliases::Int = _eliminateAliases!(g)
  _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE") && println("[arraycode] ", nAliases, " alias variables read through their roots")
  local nChains::Int = _simplifySemiLinear!(g)
  (nChains > 0 && _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE")) && println("[arraycode] ", nChains, " semiLinear chain(s) rewritten (MLS 3.7.2.5)")
  #= Discrete variables not assigned in a when-equation or an initial algorithm (which they keep between events) are
     computed by equations: unknowns of the system, kept in the discrete buffer (they change only at events: their
     relations are fixed between events). =#
  #= an element a lifted cluster assigns at literal subscripts (`enableFire[2]` of a rolled component array, in its
     when-equation and its initial arm): that element alone; the others stay computed by equations. A variable another
     when assigns (an algorithm's: its whole array is its output, MLS 11.1.2; when-equations are not told apart from
     them here) is taken whole, also where an initial algorithm assigns it. =#
  local byElement::Set{String} = Set{String}()
  local byName::Set{String} = Set{String}()
  for w in g.whens, (kind, t, _) in w.body
    kind === :assign || continue
    push!((w.everyEvent && haskey(g.vars, t.name) && _literalElement(t, g.vars[t.name])) ? byElement : byName, t.name)
  end
  setdiff!(byElement, byName)
  local targets::Vector{Ref} = Ref[t for w in g.whens for (kind, t, _) in w.body if kind === :assign]
  foreach((a::AlgClass) -> _assignedTargets!(targets, a.body), g.initAlgs)
  local assigned::Set{String} = Set{String}()
  local assignedElements::Set{Tuple{String, Int}} = Set{Tuple{String, Int}}()
  for t in targets
    local info::Union{Nothing, VarInfo} = get(g.vars, t.name, nothing)
    if info !== nothing && t.name in byElement && _literalElement(t, info)
      push!(assignedElements, (t.name, _elementOffset(info, Int[s.v for s in t.subs], t.name) + 1))
    else
      push!(assigned, t.name)
    end
  end
  local nU::Int = g.nStates + g.nAlg
  for (nm, info) in sort!(collect(g.vars); by = first)
    (info.kind === :discrete && !(nm in assigned)) || continue
    for k in 1:(isempty(info.dims) ? 1 : prod(info.dims))
      (nm, k) in assignedElements && continue
      g.discUnknown[info.offset + k] = (nU += 1)
    end
  end
  _numberDelays!(g)
  return g
end

"Whether `t` is one element of its variable `info` at literal subscripts (`domainPasses!`)."
_literalElement(t::Ref, info::VarInfo)::Bool =
  !isempty(t.subs) && length(t.subs) == length(info.dims) && all((s::IR) -> s isa Lit && s.v isa Integer, t.subs)

"""
    causalSchedule!(g; keepsArrays, full, fixedMask) -> Schedule

The causal level of the domain system `g` after its passes (`domainSystem`, `domainPasses!`): its classes, variables
and equations read only, its parameter tables filled with the parameters the subscripts' evaluation reads (their values
and symbols, `_paramValue!`; those read structurally, `g.structural`, which a free parameter may not be). The
instances' elements, the matching, the schedule with its loops, the large blocks torn, each batch's explicit solution,
the state dependencies and the Jacobian's pattern, the initialization's matching (`fixedMask`: the states whose start
is fixed), the rows the right-hand side and the relations need and the time-invariant ones. `keepsArrays`: the model
keeps arrays an algebraic loop may go through; `full`: events, asserts and `initial()` taken (`ArrayPreserveDE.FULL`).
NotSupported for what the array code does not take.
"""
function causalSchedule!(g::Gen; keepsArrays::Bool, full::Bool, fixedMask::Vector{Bool})::Schedule
  local nU::Int = g.nStates + g.nAlg + length(g.discUnknown)
  if !full
    isempty(g.whens) || ns("when-equations (OMBackend.ARRAY_PATH_FULL)")
    isempty(g.asserts) && isempty(g.assertTexts) || ns("asserts (OMBackend.ARRAY_PATH_FULL)")
    any(c -> c.nrel > 0, g.classes) && ns("relations on continuous variables: events (OMBackend.ARRAY_PATH_FULL)")
    any(a -> a.nrel > 0 || a.nwhen > 0, g.algs) && ns("events in an algorithm (OMBackend.ARRAY_PATH_FULL)")
    g.usesInitial && ns("initial() (OMBackend.ARRAY_PATH_FULL)")
  end
  local el::InstanceTable = _elements(g)
  local matchRow::Vector{Int} = _match(el, nU, String[c.text for c in g.classes])
  #= the discrete unknowns the event iteration settles: computed from the continuous variables through relations
     only (a Boolean's `off = s < 0`), so constant between events; a loop is cut there (`_scheduleWithLoops`) =#
  local settled::BitVector = falses(nU)
  for r in 1:el.nEq
    matchRow[r] > g.nStates + g.nAlg || continue
    local own::EqClass = g.classes[el.class[r]]
    settled[matchRow[r]] = !(_continuous(g, own.lhs) || _continuous(g, own.rhs))
  end
  local (batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}, pos::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks) =
    _schedule(el, matchRow, nU, settled)
  if _OMBACKEND.envSwitch("OMBACKEND_ARRAY_TRACE")
    local blockSizes::Dict{Int, Int} = Dict{Int, Int}()
    foreach(b::Vector{Int} -> (blockSizes[length(b)] = get(blockSizes, length(b), 0) + 1), loops.blocks)
    println("[arraycode] ", length(g.classes), " classes, ", length(el.class), " instances; loop blocks (instances => count): ",
            sort!(collect(blockSizes)), "; ", length(loops.families), " families")
  end
  #= whether the model keeps arrays (a class of more than one instance, and `keepsArrays`: not only rolled components
     of a model of index 1). Its algebraic loops are the array code's either way: a model of scalars is one of
     arrays of no dimensions (a loop that does not start declines the array code at the translate,
     `OMBackend._arrayStartFailure`) =#
  local hasArrays::Bool = keepsArrays && any(c::EqClass -> size(c.domain, 2) > 1, g.classes)
  local large::BitVector = _largeBlocks(g, loops, matchRow, el)
  local deps::Union{Nothing, Vector{Vector{Int}}} = _stateDeps(el, matchRow, batches, producer, loops)
  local pattern::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}} = _jacobianPattern(el, matchRow, deps, g.nStates)
  local initial::InitialMatching =
    _initialMatching(g, deps, producer, fixedMask, _freeParameterDeps(g, el, batches, producer, loops))
  #= initial algorithms that run after the initial system: what they assign, which initial equations may not read =#
  local initAlgOuts::Set{String} = _initAlgAssigned(g, .!_parameterAlgorithms(g))
  for c in g.initClasses, r in accesses!(accesses!(Ref[], c.lhs), c.rhs)
    r.name in initAlgOuts && ns("initial equation reads $(r.name), which an initial algorithm assigns")
  end
  local needed::BitVector = _neededRows(g, el, matchRow, producer, loops, Int[r for r in eachindex(el.class) if 0 < matchRow[r] <= g.nStates])
  local relNeeded::BitVector = _neededRows(g, el, matchRow, producer, loops,
                                           Int[r for r in eachindex(el.class)
                                               if el.class[r] > 0 ? g.classes[el.class[r]].nrel > 0 :
                                                  (g.algs[-el.class[r]].nrel > 0 || g.algs[-el.class[r]].nwhen > 0)])
  local solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}} = Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}}()
  local invariant::BitVector = _invariantRows!(solutions, g, el, matchRow, producer, loops, batches)
  local torn::Vector{Union{Nothing, TornBlock}} = Union{Nothing, TornBlock}[nothing for _ in loops.blocks]
  for ((ci, p), batch) in batches
    if ci == 0 && large[batch[1]]
      for b in batch
        local t::TornBlock = _tearBlock(g, el, loops.blocks[b], matchRow)
        torn[b] = t
        for ((tci, tp), _) in t.batches
          tci > 0 || continue   #= an algorithm: its statements =#
          local c::EqClass = g.classes[tci]
          get!(() -> _solveFor(c.lhs, c.rhs, tp, c.text, g.inverses), solutions, (tci, tp))
        end
      end
    elseif ci > 0 && !any(r::Int -> (r, matchRow[r]) in el.aliased, batch)
      _solution!(solutions, g, g.classes[ci], ci, p)
    end
  end
  #= a class with sample() calls only solved explicitly, outside an algebraic loop (its ticks' flags per instance) =#
  for ((ci, p), batch) in batches
    if ci == 0
      any(b::Int -> any(r::Int -> el.class[r] > 0 && g.classes[el.class[r]].nsample > 0, loops.blocks[b]), batch) &&
        ns("sample() in an algebraic loop")
    elseif ci > 0 && g.classes[ci].nsample > 0 && get(solutions, (ci, p), nothing) === nothing
      ns("sample() in an equation not solved explicitly: $(g.classes[ci].text)")
    end
  end
  local systemOf::Function = (m::InitialMatching, rows::BitVector, columns::Vector{Int}) ->
    _initialSystem(g, el, matchRow, batches, producer, loops, large, torn, solutions, m, rows, columns)
  local initialSystem::InitialSystem = systemOf(initial, initial.matchRow .!= 0, _matchedColumns(initial))
  if !_structurallyRegular(initialSystem.reads)
    local throughLoops::InitialMatching = _matchedThroughLoops(initial, fixedMask, systemOf)
    if throughLoops !== initial
      initial = throughLoops
      initialSystem = systemOf(initial, initial.matchRow .!= 0, _matchedColumns(initial))
    end
  end
  return Schedule(el, nU, matchRow, batches, pos, producer, loops, hasArrays, large, deps, pattern, solutions, torn,
                  initial, initialSystem, needed, relNeeded, invariant)
end

"""
    _solution!(solutions, g, c, ci, p) -> Union{Nothing, Tuple{Ref, IR}}

The class `c` (the `ci`-th) solved for its access `p` (`_solveFor`), once (`solutions`): `nothing` where it is
nonlinear in that unknown (each instance solved by Newton's method on its residual then).
"""
function _solution!(solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}}, g::Gen, c::EqClass, ci::Int,
                    p::Int)::Union{Nothing, Tuple{Ref, IR}}
  return get!(solutions, (ci, p)) do
    try
      _solveFor(c.lhs, c.rhs, p, c.text, g.inverses)
    catch err
      (err isa NotSupported && startswith(err.msg, "cannot solve")) || rethrow(err)
      nothing
    end
  end
end

"""
    _neededRows(g, el, matchRow, producer, loops, roots) -> BitVector

The rows `roots` need (backwards from them, through the algebraic unknowns they read, a loop block whole; discrete
values are read from the discrete buffer, set at events): from the rows that solve for a state derivative, those the
right-hand side computes (the MTK path likewise leaves outputs to the observed functions: acos(u) of an output was
evaluated a hair outside its domain by the solver's finite-difference time gradient); from the rows with relations,
those the crossing functions compute.
"""
function _neededRows(g::Gen, el::InstanceTable, matchRow::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks,
                     roots::Vector{Int})::BitVector
  local needed::BitVector = falses(length(el.class))
  local stack::Vector{Int} = copy(roots)
  foreach(r -> (needed[r] = true), stack)
  #= a block's members marked once: a second member of it finds them all needed =#
  local expanded::BitVector = falses(length(loops.blocks))
  while !isempty(stack)
    local r::Int = pop!(stack)
    #= a block is solved whole =#
    if loops.blockOf[r] > 0 && !expanded[loops.blockOf[r]]
      expanded[loops.blockOf[r]] = true
      for q in loops.blocks[loops.blockOf[r]]
        needed[q] && continue
        needed[q] = true
        push!(stack, q)
      end
    end
    for i in el.uptr[r]:(el.uptr[r + 1] - 1)
      local u::Int = el.uid[i]
      (u > g.nStates + g.nAlg || u == matchRow[r] || u in el.outs[r]) && continue
      local q::Int = producer[u]
      (q > 0 && !needed[q]) || continue
      needed[q] = true
      push!(stack, q)
    end
  end
  return needed
end

"""
    _assertRows(g, el, matchRow, producer, loops, invariant, functionAsserts) -> BitVector

The rows the asserts' checks during a solve compute (`assertRows!`: `checkAsserts`, `assertCrossings!`): the rows that
give what the asserts' conditions and messages read (algebraic values, state derivatives; `_assertReads`), the
algorithms with an assert, and where a function has an assert (`functionAsserts`) the rows that call a function; with
the rows they need (`_neededRows`), but not the time-invariant ones (computed once per solve, `invariants!`, which ran
the functions they call before the solve). MSL EngineV6: its 72 assert instances read 60 of the 15470 algebraic
values; each step's two checks computed all of the equations (33 us and a buffer of 124 KB each), 36 and 91 us, now
1.6 and 1.5 us; its solve 3.23 -> 2.73 s, 2.06 -> 0.87 GB allocated.
"""
function _assertRows(g::Gen, el::InstanceTable, matchRow::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks,
                     invariant::BitVector, functionAsserts::Bool)::BitVector
  local reads::Set{Int} = Set{Int}()
  foreach(a::AssertClass -> _assertReads!(reads, g, a), g.asserts)
  local roots::Vector{Int} = Int[q for q in (producer[u] for u in reads) if q > 0]
  for r in eachindex(el.class)
    local ci::Int = el.class[r]
    local check::Bool = ci < 0 ? any(st::Stmt -> _checks(st, functionAsserts), g.algs[-ci].body) :
                                 functionAsserts && (_callsFunction(g.classes[ci].lhs) || _callsFunction(g.classes[ci].rhs))
    check && push!(roots, r)
  end
  return _neededRows(g, el, matchRow, producer, loops, unique!(roots)) .& .!invariant
end

"""
    _assertReads!(reads, g, a) -> Set{Int}

The unknowns the assert `a` reads in its condition and message, over its instances, into `reads` (`_unknownReads!`).
"""
function _assertReads!(reads::Set{Int}, g::Gen, a::AssertClass)::Set{Int}
  return _unknownReads!(reads, g, accesses!(accesses!(Ref[], a.cond), a.msg), a.domain)
end

"""
    _unknownReads!(reads, g, acc, domain) -> Set{Int}

The unknowns the variable accesses `acc` of a class over `domain` read, over its instances, into `reads`: algebraic
values and state derivatives (as `_elements` numbers them); every element of a variable read with a subscript not known
here (`_knownSubscript`).
"""
function _unknownReads!(reads::Set{Int}, g::Gen, acc::Vector{Ref}, domain::Matrix{Int})::Set{Int}
  local idx::Vector{Int} = Int[]
  for r::Ref in acc
    local info::VarInfo = g.vars[r.name]
    local base::Int = info.kind === :alg ? g.nStates + info.offset : (info.kind === :state && r.der) ? info.offset : -1
    base < 0 && continue
    local n::Int = isempty(info.dims) ? 1 : prod(info.dims)
    for j in 1:size(domain, 2)
      empty!(idx)
      for s::IR in r.subs
        local k::Union{Nothing, Int} = _knownSubscript(s, domain, j)
        k === nothing && break
        push!(idx, k)
      end
      if length(idx) == length(info.dims) && all(i::Int -> 1 <= idx[i] <= info.dims[i], eachindex(idx))
        push!(reads, base + _elementOffset(info, idx, r.name) + 1)
      else
        #= a subscript that is not known: every element, once (the columns after it add none: they were pushed
           again for each, n elements times the domain's columns) =#
        foreach(k::Int -> push!(reads, base + k), 1:n)
        break
      end
    end
  end
  return reads
end

"""
    _conditionRows(g, el, matchRow, producer, loops, relNeeded) -> BitVector

The rows the event callback's condition computes at a point of a step in a model with when-equations (`crossings!`
with the when-conditions, `conditions!`): the rows the relations need (`relNeeded`), the rows that give what the
when-conditions read (algebraic values, state derivatives: `_unknownReads!`) and the rows that compute a discrete
value (an equation solved for a discrete unknown, an algorithm with a discrete output: the equations set them at each
point, and the when-conditions and the right-hand side read them from the discrete buffer), with the rows they need
(`_neededRows`). The condition evaluated all the equations at each of its points (`RELATION_CHECKS` per step and the
root finder's): MSL IMC_YD's 634 algebraic values 40000 times a run for 15 relations and 6 when-conditions (1.6 us
each, now 0.1 us), BatchPlant_StandardWater's 1895 (172 us, now 30 us).
"""
function _conditionRows(g::Gen, el::InstanceTable, matchRow::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks,
                        relNeeded::BitVector)::BitVector
  local reads::Set{Int} = Set{Int}()
  foreach(w::WhenClass -> _unknownReads!(reads, g, accesses!(Ref[], w.cond), w.domain), g.whens)
  local roots::Vector{Int} = Int[q for q in (producer[u] for u in reads) if q > 0]
  local nContinuous::Int = g.nStates + g.nAlg
  for r in eachindex(el.class)
    (relNeeded[r] || matchRow[r] > nContinuous || any(u::Int -> u > nContinuous, el.outs[r])) && push!(roots, r)
  end
  return _neededRows(g, el, matchRow, producer, loops, unique!(roots))
end

"""
    _knownSubscript(x, d, col) -> Union{Nothing, Int}

The value of the subscript `x` at the instance `col` of the domain `d` from literals, the domain's slots and integer
arithmetic; `nothing` for another (a loop's iterator, a parameter: `_evalInt` would make it structural).
"""
function _knownSubscript(x::IR, d::Matrix{Int}, col::Int)::Union{Nothing, Int}
  x isa Lit && return x.v isa Integer ? Int(x.v) : nothing
  x isa Slot && return 1 <= x.k <= size(d, 1) ? d[x.k, col] : nothing
  x isa Op || return nothing
  local n::Int = length(x.args)
  (n == 1 || n == 2) || return nothing
  local a::Union{Nothing, Int} = _knownSubscript(x.args[1], d, col)
  a === nothing && return nothing
  n == 1 && return x.op === :neg ? -a : nothing
  local b::Union{Nothing, Int} = _knownSubscript(x.args[2], d, col)
  b === nothing && return nothing
  x.op === :+ && return a + b
  x.op === :- && return a - b
  x.op === :* && return a * b
  return nothing
end

"Whether `x` calls a function (`:fcall`, also in a relation's or an event-generating function's operand)."
_callsFunction(::IR)::Bool = false
_callsFunction(x::Op)::Bool = x.op === :fcall || any(_callsFunction, x.args)
_callsFunction(x::Rel)::Bool = _callsFunction(x.lhs) || _callsFunction(x.rhs)
_callsFunction(x::EvFn)::Bool = _callsFunction(x.arg)

"""
    _checks(st, functionAsserts) -> Bool

Whether the algorithm statement `st` asserts (`SAssert`) or, where a function has an assert (`functionAsserts`), calls
a function (`_callsFunction`), at any depth.
"""
_checks(::Stmt, ::Bool)::Bool = false
_checks(::SAssert, ::Bool)::Bool = true
_checks(st::SAssign, functionAsserts::Bool)::Bool = functionAsserts && _callsFunction(st.value)
_checks(st::SCall, functionAsserts::Bool)::Bool = functionAsserts && _callsFunction(st.call)
_checks(st::Union{SIf, SWhen}, functionAsserts::Bool)::Bool =
  any(b::Tuple{IR, Vector{Stmt}} -> (functionAsserts && _callsFunction(b[1])) || any(s::Stmt -> _checks(s, functionAsserts), b[2]),
      st.branches)
_checks(st::SFor, functionAsserts::Bool)::Bool = any(s::Stmt -> _checks(s, functionAsserts), st.body)
_checks(st::SWhile, functionAsserts::Bool)::Bool =
  (functionAsserts && _callsFunction(st.cond)) || any(s::Stmt -> _checks(s, functionAsserts), st.body)

"""
    _invariantRows!(solutions, g, el, matchRow, producer, loops, batches) -> BitVector

The time-invariant rows: an equation solved explicitly (`_solution!`, into `solutions`) for an algebraic unknown from
parameters and invariant unknowns only (`_readsDynamic` neither side), computed once per solve after the
initialization (`invariants!`), not in the right-hand side (MSL MultiBody's normalized axes, world frames, fixed
rotations).
"""
function _invariantRows!(solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}}, g::Gen, el::InstanceTable,
                         matchRow::Vector{Int}, producer::Vector{Int}, loops::LoopBlocks,
                         batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}})::BitVector
  local invariant::BitVector = falses(length(el.class))
  local staticClass::Dict{Int, Bool} = Dict{Int, Bool}()
  for ((ci, p), batch) in batches
    ci > 0 || continue
    local c::EqClass = g.classes[ci]
    get!(() -> c.nrel == 0 && !_readsDynamic(g, c.lhs) && !_readsDynamic(g, c.rhs), staticClass, ci) || continue
    any(r::Int -> (r, matchRow[r]) in el.aliased, batch) && continue
    _solution!(solutions, g, c, ci, p) === nothing && continue
    for r in batch
      (loops.blockOf[r] == 0 && g.nStates < matchRow[r] <= g.nStates + g.nAlg && el.sptr[r] == el.sptr[r + 1]) || continue
      invariant[r] = all(i::Int -> (local u::Int = el.uid[i];
                                    u == matchRow[r] || (u <= g.nStates + g.nAlg && producer[u] > 0 && invariant[producer[u]])),
                         el.uptr[r]:(el.uptr[r + 1] - 1))
    end
  end
  return invariant
end

"""
    _initialMatching(g, deps, producer, fixedMask, freeDeps) -> InitialMatching

The initial equations as a square system (`InitialMatching`): each instance matched (augmenting paths) to a state
element that is not fixed (`fixedMask`) and that it depends on (directly or through the algebraic unknowns: `deps` of
their producing rows), or to an element of a free parameter it reads (directly or through the algebraic unknowns:
`freeDeps`, `_freeParameterDeps`; not one an initial algorithm computes before: `_initialFreeParams`). An instance
without one is matched to none (0: over-determined, held only if the others' solution satisfies it). NotSupported
for a model whose dependencies were not computed (a large pattern).
"""
function _initialMatching(g::Gen, deps::Union{Nothing, Vector{Vector{Int}}}, producer::Vector{Int},
                          fixedMask::Vector{Bool}, freeDeps::Vector{Set{Tuple{String, Int}}})::InitialMatching
  isempty(g.initClasses) && return InitialMatching(Int[], 0, Tuple{String, Int}[], Set{Int}())
  #= a free parameter element (name, column-major index) is unknown g.nStates + k =#
  local freeCols::Vector{Tuple{String, Int}} = Tuple{String, Int}[]
  local freeCol::Dict{Tuple{String, Int}, Int} = Dict{Tuple{String, Int}, Int}()
  deps === nothing && ns("initialization of a model with a large dependency pattern")
  local free::Set{String} = _initialFreeParams(g)
  #= candidate free states per initial equation instance, and those whose derivatives it reads =#
  local nInstances::Int = sum(c::EqClass -> size(c.domain, 2), g.initClasses)
  local rows::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, nInstances)
  local derived::Vector{Set{Int}} = Vector{Set{Int}}(undef, nInstances)
  local nRows::Int = 0
  local idx::Vector{Int} = Int[]   #= scratch: an access's subscripts =#
  for c in g.initClasses
    local acc::Vector{Ref} = accesses!(accesses!(Ref[], c.lhs), c.rhs)
    for j in 1:size(c.domain, 2)
      local cand::Set{Int} = Set{Int}()
      local own::Set{Int} = Set{Int}()
      for r in acc
        local info::VarInfo = g.vars[r.name]
        if info.kind === :param
          r.name in free || continue
          local pidx::Vector{Int} = Int[_evalInt(g, s, c.domain, j) for s in r.subs]
          local lin::Int = isempty(info.dims) ? 1 : LinearIndices(Tuple(info.dims))[pidx...]
          push!(cand, _freeUnknown!(freeCols, freeCol, g.nStates, (r.name, lin)))
          continue
        end
        local at::IntValue = _elementValue(g, info, r.name, r.subs, c.domain, j, idx)
        _hasValue(at) || ns(at.reason)
        local off::Int = info.offset + at.value + 1
        if info.kind === :state && !r.der
          push!(cand, off)
        elseif info.kind === :discrete
          local du::Int = get(g.discUnknown, off, 0)
          du > 0 || continue
          union!(cand, deps[producer[du]])
          for key::Tuple{String, Int} in freeDeps[producer[du]]
            push!(cand, _freeUnknown!(freeCols, freeCol, g.nStates, key))
          end
        else
          local u::Int = info.kind === :alg ? g.nStates + off : off
          union!(cand, deps[producer[u]])
          for key::Tuple{String, Int} in freeDeps[producer[u]]
            push!(cand, _freeUnknown!(freeCols, freeCol, g.nStates, key))
          end
          r.der && (push!(cand, off); push!(own, off))
          #= the derivative as an algebraic variable, `\$DER.x` =#
          local state::Union{Nothing, VarInfo} = startswith(r.name, "\$DER.") ? get(g.vars, chopprefix(r.name, "\$DER."), nothing) : nothing
          (state !== nothing && state.kind === :state && state.dims == info.dims) &&
            push!(own, state.offset + _elementOffset(state, idx, r.name) + 1)
        end
      end
      nRows += 1
      rows[nRows] = sort!(Int[k for k in cand if k > g.nStates || !fixedMask[k]])
      derived[nRows] = own
    end
  end
  local matchRow::Vector{Int} = _matchedRows(rows)
  #= fewer equations than free states: which states keep their starts is the matching's choice. `der(x) = 0` is solved for `x`,
     as OpenModelica does (OpenIPSL's machines: for the rotor's angle, the first state, the whole network was turned) =#
  local chosen::Set{Int} = Set{Int}(matchRow)
  if any(k::Int -> !(k in chosen), Iterators.flatten(rows)) && any(!isempty, derived)
    for (row, own) in zip(rows, derived)
      sort!(row; by = k::Int -> (!(k in own), k))
    end
    matchRow = _matchedRows(rows)
  end
  local steady::Set{Int} = Set{Int}()
  for own::Set{Int} in derived
    union!(steady, own)
  end
  return InitialMatching(matchRow, length(rows), freeCols, steady)
end

"The unknown of the free parameter element `key` (`_initialMatching`): `nStates` + its place in `freeCols`, a new one last."
function _freeUnknown!(freeCols::Vector{Tuple{String, Int}}, freeCol::Dict{Tuple{String, Int}, Int}, nStates::Int,
                       key::Tuple{String, Int})::Int
  local k::Int = get!(freeCol, key, length(freeCols) + 1)
  k > length(freeCols) && push!(freeCols, key)
  return nStates + k
end

"The free states and free parameters the initial equations of `m` are matched to, in their order."
_matchedColumns(m::InitialMatching)::Vector{Int} = Int[k for k in m.matchRow if k != 0]

"Whether each row of the initial system has an unknown of its own among those it reads (`true` where they are not known)."
_structurallyRegular(::Nothing)::Bool = true
_structurallyRegular(reads::Vector{Vector{Int}})::Bool = all(!=(0), _matchedRows(reads))

"""
    _matchedThroughLoops(initial, fixedMask, systemOf) -> InitialMatching

The initial equations matched in the system with the unknowns and the residuals of the algebraic loops they reach
(`systemOf(matching, rows, columns)`: that system of all instances and all free states and parameters): the loops' residuals
all matched, then as many instances as have an unknown left, the states of `der(x) = 0` before others. `initial` itself where
a residual has no unknown of its own. `_initialMatching`
takes what a loop's unknown depends on for what an equation that reads it can be solved for, each of them anew: `der(p) = 0`
of two volumes with one pressure are the same equation, `\$DER.p` of a loop, and both were in the square system, an equation
for a temperature out of it (MSL Fluid IncompressibleFluidNetwork with water: 22 derivatives of 10 pressures; its initial
system had the rank 73 of 85).
"""
function _matchedThroughLoops(initial::InitialMatching, fixedMask::Vector{Bool}, @nospecialize(systemOf::Function))::InitialMatching
  local nStates::Int = length(fixedMask)
  local columns::Vector{Int} = vcat(Int[k for k in 1:nStates if !fixedMask[k]], nStates .+ eachindex(initial.freeColumns))
  local every::InitialSystem = systemOf(initial, trues(initial.nRows), columns)
  every.reads === nothing && return initial
  #= the loops' residuals first, each to a loop's unknown where it can be, then to a state of `der(x) = 0` =#
  local nLoop::Int = every.nLoop
  local order::Vector{Int} = vcat((initial.nRows + 1):length(every.reads), 1:initial.nRows)
  local match::Vector{Int} = _matchedRows(Vector{Int}[sort(every.reads[i]; by = c::Int -> c > length(columns) ? (0, c) : (columns[c] in initial.steady ? 1 : 2, c)) for i in order])
  any(==(0), @view match[1:nLoop]) && return initial
  local ofRow::Vector{Int} = match[(nLoop + 1):end]
  #= the instances matched to a loop's unknown get the free unknowns the loops' residuals are matched to =#
  local left::Vector{Int} = Int[columns[c] for c in @view(match[1:nLoop]) if c <= length(columns)]
  local matchRow::Vector{Int} = Int[c == 0 ? 0 : c <= length(columns) ? columns[c] : popfirst!(left) for c in ofRow]
  return InitialMatching(matchRow, initial.nRows, initial.freeColumns, initial.steady)
end

"A maximum matching of the rows, each to one of its candidates, the first ones first (augmenting paths); 0 for none."
function _matchedRows(rows::Vector{Vector{Int}})::Vector{Int}
  #= the candidates are numbered from 1; `visited`: the last row whose search came to the candidate =#
  local n::Int = maximum(row::Vector{Int} -> maximum(row; init = 0), rows; init = 0)
  local matchCol::Vector{Int} = zeros(Int, n)
  local matchRow::Vector{Int} = zeros(Int, length(rows))
  local visited::Vector{Int} = zeros(Int, n)
  for r0::Int in eachindex(rows)
    _augment!(rows, matchCol, matchRow, visited, r0, r0)
  end
  return matchRow
end

"""
An augmenting path from the row `r` (`_matchedRows`) in the search of the row `root`: `r` matched, the rows on the path
rematched.
"""
function _augment!(rows::Vector{Vector{Int}}, matchCol::Vector{Int}, matchRow::Vector{Int}, visited::Vector{Int},
                   root::Int, r::Int)::Bool
  for c::Int in rows[r]
    visited[c] == root && continue
    visited[c] = root
    if matchCol[c] == 0 || _augment!(rows, matchCol, matchRow, visited, root, matchCol[c])
      matchCol[c] = r; matchRow[r] = c
      return true
    end
  end
  return false
end

"""
    _initialReads(g, c, acc, j, free) -> Tuple{Vector{Int}, Vector{Int}, Vector{Tuple{String, Int}}}

What the instance `j` of the initial equation class `c` (its accesses `acc`) reads: the states it reads (not their derivatives), the
unknowns (a state's derivative, an algebraic element; not a discrete one: the relations hold their values while the
initial system is solved), the elements (name, column-major index) of the free parameters `free`; as
`_initialMatching` reads them.
"""
function _initialReads(g::Gen, c::EqClass, acc::Vector{Ref}, j::Int,
                       free::Set{String})::Tuple{Vector{Int}, Vector{Int}, Vector{Tuple{String, Int}}}
  local states::Vector{Int} = Int[]
  local unknowns::Vector{Int} = Int[]
  local params::Vector{Tuple{String, Int}} = Tuple{String, Int}[]
  for r::Ref in acc
    local info::VarInfo = g.vars[r.name]
    info.kind === :discrete && continue
    local idx::Vector{Int} = Int[_evalInt(g, s, c.domain, j) for s in r.subs]
    if info.kind === :param
      r.name in free || continue
      push!(params, (r.name, isempty(info.dims) ? 1 : LinearIndices(Tuple(info.dims))[idx...]))
      continue
    end
    local off::Int = info.offset + _elementOffset(info, idx, r.name) + 1
    if info.kind === :state && !r.der
      push!(states, off)
    else
      push!(unknowns, info.kind === :alg ? g.nStates + off : off)
    end
  end
  return (states, unknowns, params)
end

"""
    _blockIterates(block, torn, el, matchRow) -> Vector{Int}

The unknowns a loop block's solve iterates: a torn block's iteration variables (`torn`), a family member's equations'
unknowns (an algorithm's outputs are computed from them, `_loopFamilyCode`).
"""
_blockIterates(block::Vector{Int}, ::Nothing, el::InstanceTable, matchRow::Vector{Int})::Vector{Int} =
  Int[matchRow[r] for r in block if el.class[r] > 0]
_blockIterates(::Vector{Int}, torn::TornBlock, ::InstanceTable, ::Vector{Int})::Vector{Int} = torn.tears

"""
    _initialSystem(g, el, matchRow, batches, producer, loops, large, torn, solutions, initial, included, columns) -> InitialSystem

The initial system with the algebraic loops the initial equations reach (`InitialSystem`): those loop blocks (a large
block by its iteration variables and residuals, `TornBlock`; a family member by its equations, `_blockIterates`) and
the instances solved alone, in schedule order; each row's reads in the solve's unknowns, an unknown solved explicitly
read through what its row reads (a large block's non-iteration unknowns, a family member's algorithm's outputs,
through all the block reads). `included`: the initial equations' instances that are its rows, `columns` the free states and
free parameters (numbered as `InitialMatching`'s) that are its unknowns. Empty for a model without initial equations.
"""
function _initialSystem(g::Gen, el::InstanceTable, matchRow::Vector{Int},
                        batches::Vector{Tuple{Tuple{Int, Int}, Vector{Int}}}, producer::Vector{Int}, loops::LoopBlocks,
                        large::BitVector, torn::Vector{Union{Nothing, TornBlock}},
                        solutions::Dict{Tuple{Int, Int}, Union{Nothing, Tuple{Ref, IR}}},
                        initial::InitialMatching, included::BitVector, columns::Vector{Int})::InitialSystem
  local N::Int = length(el.class)
  local nSA::Int = g.nStates + g.nAlg
  local blockBase::Vector{Int} = fill(-1, length(loops.blocks))
  local rowBase::Dict{Int, Int} = Dict{Int, Int}()
  initial.nRows == 0 && return InitialSystem(blockBase, rowBase, 0, nothing)
  local free::Set{String} = _initialFreeParams(g)
  #= the initial equations' instances of the square system and what each reads =#
  local initReads::Vector{Tuple{Vector{Int}, Vector{Int}, Vector{Tuple{String, Int}}}} =
    Vector{Tuple{Vector{Int}, Vector{Int}, Vector{Tuple{String, Int}}}}(undef, count(included))
  local (i::Int, nIncluded::Int) = (0, 0)
  for c::EqClass in g.initClasses
    local acc::Vector{Ref} = accesses!(accesses!(Ref[], c.lhs), c.rhs)
    for j::Int in 1:size(c.domain, 2)
      i += 1
      included[i] && (initReads[nIncluded += 1] = _initialReads(g, c, acc, j, free))
    end
  end
  #= the instances solved implicitly alone: nonlinear in their unknown, or reading it through two references =#
  local implicit::BitVector = falses(N)
  for ((ci::Int, p::Int), batch::Vector{Int}) in batches
    ci > 0 || continue
    (any(r::Int -> (r, matchRow[r]) in el.aliased, batch) || get(solutions, (ci, p), nothing) === nothing) || continue
    foreach(r::Int -> (implicit[r] = true), batch)
  end
  #= the instances the initial equations reach, backwards through the unknowns read (a block whole) =#
  local reached::BitVector = falses(N)
  local stack::Vector{Int} = Int[]
  for (_, us::Vector{Int}, _) in initReads, u::Int in us
    _reach!(reached, stack, producer, nSA, u)
  end
  while !isempty(stack)
    local q::Int = pop!(stack)
    if loops.blockOf[q] > 0
      for r::Int in loops.blocks[loops.blockOf[q]]
        reached[r] && continue
        reached[r] = true
        push!(stack, r)
      end
    end
    for k::Int in el.uptr[q]:(el.uptr[q + 1] - 1)
      _reach!(reached, stack, producer, nSA, el.uid[k])
    end
  end
  #= the solve's unknowns: the free states, the free parameters (as the square system orders them), the loops' =#
  local stateCol::Dict{Int, Int} = Dict{Int, Int}()
  local paramCol::Dict{Tuple{String, Int}, Int} = Dict{Tuple{String, Int}, Int}()
  local nz::Int = 0
  for k::Int in columns
    k <= g.nStates && (stateCol[k] = (nz += 1))
  end
  for k::Int in columns
    k > g.nStates && (paramCol[initial.freeColumns[k - g.nStates]] = (nz += 1))
  end
  local loopCol::Dict{Int, Int} = Dict{Int, Int}()
  local residualRows::Vector{Int} = Int[]
  local nLoop::Int = 0
  for ((ci::Int, _), batch::Vector{Int}) in batches
    if ci == 0
      for b::Int in batch
        reached[loops.blocks[b][1]] || continue
        blockBase[b] = nLoop
        local t::Union{Nothing, TornBlock} = torn[b]
        for u::Int in _blockIterates(loops.blocks[b], t, el, matchRow)
          loopCol[u] = nz + (nLoop += 1)
        end
        append!(residualRows, t === nothing ? Int[r for r in loops.blocks[b] if el.class[r] > 0] :
                                              Int[loops.blocks[b][k] for k in t.residuals])
      end
    elseif ci > 0
      for r::Int in batch
        (implicit[r] && reached[r]) || continue
        rowBase[r] = nLoop
        loopCol[matchRow[r]] = nz + (nLoop += 1)
        push!(residualRows, r)
      end
    end
  end
  #= each reached instance's reads, in schedule order (what it reads is read before) =#
  local reads::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, N)
  local total::Int = 0
  for ((ci::Int, _), batch::Vector{Int}) in batches
    if ci == 0
      for b::Int in batch
        local rs::Vector{Int} = loops.blocks[b]
        reached[rs[1]] || continue
        if large[b] || any(r::Int -> el.class[r] < 0, rs)
          #= the iteration variables, and what the block reads from outside (a family's algorithm: its outputs from
             the iterates) =#
          local s::Set{Int} = Set{Int}(loopCol[u] for u in _blockIterates(rs, torn[b], el, matchRow))
          for r::Int in rs
            _ownReads!(s, r, g, el, stateCol, paramCol, free)
            _readsThrough!(s, @view(el.uid[el.uptr[r]:(el.uptr[r + 1] - 1)]), reads, loopCol, producer, loops.blockOf,
                           nSA, 0, b)
          end
          local d::Vector{Int} = sort!(collect(s))
          foreach(r::Int -> (reads[r] = d), rs)
          total += length(d) * length(rs)
        else
          for r::Int in rs
            local own::Set{Int} = _ownReads!(Set{Int}(), r, g, el, stateCol, paramCol, free)
            reads[r] = sort!(collect(_readsThrough!(own, @view(el.uid[el.uptr[r]:(el.uptr[r + 1] - 1)]), reads, loopCol,
                                                    producer, loops.blockOf, nSA, 0, b)))
            total += length(reads[r])
          end
        end
        total > 20_000_000 && return InitialSystem(blockBase, rowBase, nLoop, nothing)
      end
      continue
    end
    for r::Int in batch
      reached[r] || continue
      local own::Set{Int} = _ownReads!(Set{Int}(), r, g, el, stateCol, paramCol, free)
      reads[r] = sort!(collect(_readsThrough!(own, @view(el.uid[el.uptr[r]:(el.uptr[r + 1] - 1)]), reads, loopCol,
                                              producer, loops.blockOf, nSA, r, 0)))
      total += length(reads[r])
      total > 20_000_000 && return InitialSystem(blockBase, rowBase, nLoop, nothing)
    end
  end
  local nInit::Int = length(initReads)
  local rows::Vector{Vector{Int}} = Vector{Vector{Int}}(undef, nInit + length(residualRows))
  for (row::Int, (states::Vector{Int}, us::Vector{Int}, params::Vector{Tuple{String, Int}})) in enumerate(initReads)
    local s::Set{Int} = Set{Int}()
    for k::Int in states
      local ofState::Int = get(stateCol, k, 0)
      ofState > 0 && push!(s, ofState)
    end
    for key::Tuple{String, Int} in params
      local ofParam::Int = get(paramCol, key, 0)
      ofParam > 0 && push!(s, ofParam)
    end
    rows[row] = sort!(collect(_readsThrough!(s, us, reads, loopCol, producer, loops.blockOf, nSA, 0, 0)))
  end
  for (k::Int, r::Int) in enumerate(residualRows)
    rows[nInit + k] = reads[r]
  end
  return InitialSystem(blockBase, rowBase, nLoop, rows)
end

"The instance that gives the unknown `u` onto `stack` and into `reached`, where it is not there yet (`_initialSystem`)."
function _reach!(reached::BitVector, stack::Vector{Int}, producer::Vector{Int}, nSA::Int, u::Int)::Nothing
  (0 < u <= nSA && producer[u] > 0 && !reached[producer[u]]) || return nothing
  reached[producer[u]] = true
  push!(stack, producer[u])
  return nothing
end

"""
What the instance `r` reads itself of the unknowns of `_initialSystem`'s solve, into `s`: the free states (`stateCol`)
and the elements of the free parameters `free` (`paramCol`).
"""
function _ownReads!(s::Set{Int}, r::Int, g::Gen, el::InstanceTable, stateCol::Dict{Int, Int},
                    paramCol::Dict{Tuple{String, Int}, Int}, free::Set{String})::Set{Int}
  for i::Int in el.sptr[r]:(el.sptr[r + 1] - 1)
    local k::Int = get(stateCol, el.sid[i], 0)
    k > 0 && push!(s, k)
  end
  (el.class[r] > 0 && !isempty(free)) || return s
  local c::EqClass = g.classes[el.class[r]]
  for a::Ref in accesses!(accesses!(Ref[], c.lhs), c.rhs)
    a.name in free || continue
    local info::VarInfo = g.vars[a.name]
    local idx::Vector{Int} = Int[_evalInt(g, x, c.domain, el.col[r]) for x in a.subs]
    local p::Int = get(paramCol, (a.name, isempty(info.dims) ? 1 : LinearIndices(Tuple(info.dims))[idx...]), 0)
    p > 0 && push!(s, p)
  end
  return s
end

"""
What the unknowns `us` read of the unknowns of `_initialSystem`'s solve, into `s`: a loop's unknown (`loopCol`) itself,
another through the `reads` of the instance that gives it, where they are known; not through the instance `row` and those
of the loop block `block` (0: none).
"""
function _readsThrough!(s::Set{Int}, us::AbstractVector{Int}, reads::Vector{Vector{Int}}, loopCol::Dict{Int, Int},
                        producer::Vector{Int}, blockOf::Vector{Int}, nSA::Int, row::Int, block::Int)::Set{Int}
  for u::Int in us
    u > nSA && continue
    local k::Int = get(loopCol, u, 0)
    if k > 0
      push!(s, k)
      continue
    end
    local q::Int = producer[u]
    (q == 0 || q == row || (block > 0 && blockOf[q] == block) || !isassigned(reads, q)) && continue
    union!(s, reads[q])
  end
  return s
end
