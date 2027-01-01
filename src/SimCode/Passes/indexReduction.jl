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

#= After OMBackend's index reduction (OMBACKEND_INDEX_REDUCTION, SIM_CODE.indexReduced). =#

"""
    derivativesOfDummyStates(simCode) -> SIM_CODE

`der(v)` of a variable that is no state (an initial equation's `der(flange.phi) = w_start`, the
alias elimination having replaced `flange.phi` by a dummy state) as v's derivative variable, which
index reduction made an unknown (the dummy state's kind names it: `DUMMY_STATE`), or that
variable's alias representative (negated where the alias is). A state's `der` stays; a `der(v)`
with no derivative variable stays too (the code generators report it).
"""
function derivativesOfDummyStates(simCode::SIM_CODE)::SIM_CODE
  local aliases = Dict{String, Tuple{String, Bool}}(e.eliminatedName => (e.representativeName, e.negated) for e in simCode.aliasMap)
  local replaced = Ref(0)
  local f = (@nospecialize(e::Exp)) -> begin
    e isa DER || return e
    local d = dummyDerivativeExp(simCode, aliases, crefName(e.cref))
    d === nothing && return e
    replaced[] += 1
    return d
  end
  local initialEquations::Vector{Equation} = Equation[mapEquation(f, eq) for eq in simCode.initialEquations]
  replaced[] == 0 && return simCode
  @debug "[SIMCODE: $(simCode.name): derivativesOfDummyStates] $(replaced[]) der() of non-states replaced"
  return update(simCode; initialEquations)
end

"""
The derivative variable of the dummy state `name`, or its alias representative by `aliases` (negated where the alias
is); nothing for a variable that is no dummy state or has none (`derivativesOfDummyStates`).
"""
function dummyDerivativeExp(simCode::SIM_CODE, aliases::Dict{String, Tuple{String, Bool}}, name::String)::Union{Nothing, Exp}
  local ht::HT = simCode.stringToSimVarHT
  local entry::Union{Nothing, Tuple{Int, SIMVAR}} = get(ht, name, nothing)
  entry === nothing && return nothing
  local kind::Union{Nothing, IR.VariableKind} = last(entry).irKind
  kind isa IR.DUMMY_STATE || return nothing
  local d::String = String(kind.dummyDerivative)
  haskey(ht, d) && return derivativeReference(simCode, d)
  local alias::Union{Nothing, Tuple{String, Bool}} = get(aliases, d, nothing)
  alias === nothing && return nothing
  local (representative, negated) = alias
  local reference::EXP_CREF = derivativeReference(simCode, representative)
  return negated ? UNARY(OP_UMINUS, reference) : reference
end

"The reference of the derivative variable `name`."
derivativeReference(simCode::SIM_CODE, name::String)::EXP_CREF =
  EXP_CREF(SimCref(Symbol(name), Int[], referenceOf(simCode, name)), TYPE_REAL())

"""
    unnegatedInitialEquations(simCode) -> SIM_CODE

An initial equation `-x = e` (alias elimination substituted a negated representative:
MultiPhase Rectifier's `supplyL.i[2] = -IDC` as `-sineVoltage.plug_p.pin[2].i = -IDC`) as
`x = -e`, `-(-c)` as `c`: the code generators read an initial equation's value by its
left-hand side's name.
"""
function unnegatedInitialEquations(simCode::SIM_CODE)::SIM_CODE
  local negated = e::Exp -> e isa UNARY && e.op === OP_UMINUS
  any(eq -> eq isa EQUATION && negated(eq.lhs), simCode.initialEquations) || return simCode
  local initialEquations = Equation[(eq isa EQUATION && negated(eq.lhs)) ?
    EQUATION(eq.lhs.exp, negated(eq.rhs) ? eq.rhs.exp : UNARY(OP_UMINUS, eq.rhs), eq.source, eq.attr) : eq
    for eq in simCode.initialEquations]
  return update(simCode; initialEquations)
end

"""
    unlinkUnreadStateDerivatives(simCode) -> SIM_CODE

The link `der(x) = \$DER_x` (index reduction's, the state's only `der(x)`; `\$DER_x` of kind
`ALGEBRAIC_DER`) of a state whose derivative variable nothing else reads any more, a fold having removed its readers (MSL Spice3's
`icapbx = capbx * der(vbx)`, capbx folded to 0): dropped with `\$DER_x`, so that the state is
dead (`demoteDeadStates`), as without index reduction.
"""
function unlinkUnreadStateDerivatives(simCode::SIM_CODE)::SIM_CODE
  local ht = simCode.stringToSimVarHT
  local links = Dict{Int, String}()
  for (i, eq) in enumerate(simCode.residualEquations)
    local d = linkedDerivative(ht, eq)
    d === nothing || (links[i] = d)
  end
  isempty(links) && return simCode
  #= the links' derivative variables less those that every equation but the links' own reads =#
  local unreadNames = Set{String}(values(links))
  foreachEquationExp(simCode; eliminated = true) do place::Tuple{Symbol, Int}, @nospecialize(e::Exp)
    (place[1] === :residualEquations && haskey(links, place[2])) || dropReadNames!(unreadNames, e)
  end
  for e in simCode.aliasMap
    delete!(unreadNames, e.representativeName)
  end
  local unread = Set{Int}(i for (i, d) in links if d in unreadNames)
  isempty(unread) && return simCode
  local newHT = copy(ht)
  foreach(i -> delete!(newHT, links[i]), unread)
  @debug "[SIMCODE: $(simCode.name): unlinkUnreadStateDerivatives] $(sort([links[i] for i in unread]))"
  return update(simCode; stringToSimVarHT = newHT,
                residualEquations = RESIDUAL_EQUATION[eq for (i, eq) in enumerate(simCode.residualEquations) if !(i in unread)])
end

"The derivative variable of a residual `der(x) - \$DER_x` (`unlinkUnreadStateDerivatives`); nothing for another residual."
function linkedDerivative(ht::HT, eq::RESIDUAL_EQUATION)::Union{Nothing, String}
  local e = eq.exp
  (e isa BINARY && e.op === OP_SUB && e.exp1 isa DER && e.exp2 isa EXP_CREF) || return nothing
  local d::String = crefName(e.exp2.cref)
  local entry::Union{Nothing, Tuple{Int, SIMVAR}} = get(ht, d, nothing)
  entry === nothing && return nothing
  local v::SIMVAR = last(entry)
  return (v.varKind isa ALG_VARIABLE && v.irKind isa Union{IR.ALGEBRAIC_DER, IR.DUMMY_DER}) ? d : nothing
end

"The names of the references and `pre()` variables of `e` struck from `names`; nothing to do where none is left."
function dropReadNames!(names::Set{String}, @nospecialize(e::Exp))::Nothing
  isempty(names) && return nothing
  return foreachExp((@nospecialize(x::Exp)) -> x isa Union{EXP_CREF, PRE} && delete!(names, crefName(x.cref)), e)
end
