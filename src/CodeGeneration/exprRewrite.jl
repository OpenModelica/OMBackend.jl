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
Expr-level equation rewriting. Operates directly on Julia Expr trees
instead of the old Symbolics round-trip.
=#

"""
Collect all distinct `:(der(x))` / `:(D(x))` argument exprs in an Expr tree.
"""
function findAllDerivativeVars!(found::Vector{Any}, expr::Expr)
    if expr.head === :call && length(expr.args) >= 2 &&
       (expr.args[1] === :der || expr.args[1] === :D)
        any(v -> v == expr.args[2], found) || push!(found, expr.args[2])
        return found
    end
    for a in expr.args
        findAllDerivativeVars!(found, a)
    end
    return found
end

findAllDerivativeVars!(found::Vector{Any}, _) = found

"""
Replace `:(der(var))` with `val` throughout an Expr tree. Returns a new Expr.
"""
function substituteDer(expr::Expr, var, val)
    if expr.head === :call && length(expr.args) >= 2 &&
       (expr.args[1] === :der || expr.args[1] === :D) && expr.args[2] == var
        return val
    end
    return _exprOfArgs(expr.head, Any[substituteDer(a, var, val) for a in expr.args])
end

substituteDer(x, _, _) = x

"The expression of the head `head` and the arguments `args`, which it keeps (not splatted: a dynamic call per node)."
function _exprOfArgs(head::Symbol, args::Vector{Any})::Expr
    local ex::Expr = Expr(head)
    ex.args = args
    return ex
end

"""
Transform `:(0 ~ expr)` into `:(D(x) ~ -rest/coeff)` where the derivative
coefficient is extracted via linearity: substitute der(x)=0 and der(x)=1.
Algebraic equations pass through unchanged.
"""
function moveDerivativeToLHS(eq_expr::Expr)
    if !(eq_expr.head === :call && length(eq_expr.args) == 3 && eq_expr.args[1] === :~)
        return eq_expr
    end
    rhs = eq_expr.args[3]
    local derVars = findAllDerivativeVars!(Any[], rhs isa Expr ? rhs : Expr(:block, rhs))
    if isempty(derVars)
        return eq_expr
    end
    #= The affine isolation below is only well-posed for a single derivative
       variable; with several, the solve target is ambiguous and a derivative
       that does not affect the residual yields a zero coefficient. Keep the
       residual implicit and let structural simplification handle it. =#
    if length(derVars) > 1
        return eq_expr
    end
    der_var = derVars[1]
    rest  = rhs isa Expr ? substituteDer(rhs, der_var, 0) : rhs
    atOne = rhs isa Expr ? substituteDer(rhs, der_var, 1) : rhs
    coeff = Expr(:call, :-, atOne, rest)
    return Expr(:call, :~, Expr(:call, :D, der_var),
                Expr(:call, :/, Expr(:call, :-, rest), coeff))
end

"""
Rename `:der` to `:D` in call positions, in place.
For non-residual equations (e.g. `:(der(x) ~ 0)`) where `moveDerivativeToLHS`
does not apply.
"""
function renameDerToD!(expr::Expr)
    if expr.head === :call && length(expr.args) >= 1 && expr.args[1] === :der
        expr.args[1] = :D
    end
    for a in expr.args
        renameDerToD!(a)
    end
    return expr
end

renameDerToD!(x) = x

"""
Qualify bare Modelica function calls with `OMBackend.CodeGeneration.` prefix, in place.
"""
function qualifyModelicaFunctions!(expr::Expr, funcNames::OrderedSet{Symbol})
    #= Iterative traversal: deeply nested wrappers (e.g. the generated body for
       Modelica.Utilities.Strings.scanToken and its scan-family helpers) push
       the previous recursive walker past Julia's runtime stack guard, firing
       SIGSEGV recoveries that cost ~30ms each. A worklist keeps the call
       depth flat regardless of AST shape. =#
    #= Dedup by object identity: the generated model Expr is a DAG with heavy
       sub-Expr sharing, so a plain worklist re-expands shared nodes
       exponentially. Visiting each unique node once is sufficient (the rewrite
       mutates the shared object in place, visible through every reference). =#
    local worklist = Any[expr]
    local visited = Base.IdSet{Any}()
    while !isempty(worklist)
        local e = pop!(worklist)
        e isa Expr || continue
        e in visited && continue
        push!(visited, e)
        if e.head === :call && length(e.args) >= 1
            local callee = e.args[1]
            if callee isa Symbol
                callee in funcNames &&
                    (e.args[1] = Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)), QuoteNode(callee)))
            elseif _isInvokeLatest(callee) && length(e.args) >= 2 &&
                   e.args[2] isa Symbol && e.args[2] in funcNames
                e.args[2] = Expr(:., Expr(:., :OMBackend, QuoteNode(:CodeGeneration)), QuoteNode(e.args[2]))
            end
        end
        for a in e.args
            a isa Expr && push!(worklist, a)
        end
    end
    return expr
end

qualifyModelicaFunctions!(x, ::OrderedSet{Symbol}) = x

"Whether `x` is the code `Base.invokelatest` (compared with a quoted one, a new Expr is made each time)."
_isInvokeLatest(@nospecialize(x))::Bool =
  x isa Expr && x.head === :. && length(x.args) == 2 && x.args[1] === :Base && x.args[2] === QuoteNode(:invokelatest)

"""
Return true when `x` is a zero numeric literal.
"""
_isZeroLiteral(x) = (x isa Integer || x isa AbstractFloat) && x == 0

"""
Unwrap `begin ... end` blocks that wrap a single expression (with optional
LineNumberNodes). `createResidualEquationsMTK` and `expToJuliaExpMTK` emit
variables inside `:block` wrappers; the additive flattener and leaf detector
must look through them.
"""
function _unwrapBlock(x)
    while x isa Expr && x.head === :block
        local content = nothing
        local extra = false
        for a in x.args
            a isa LineNumberNode && continue
            if content === nothing
                content = a
            else
                extra = true
                break
            end
        end
        (extra || content === nothing) && return x
        x = content
    end
    return x
end

"""
Return true when the Expr tree rooted at `x` contains a `der(...)` call.
"""
function _containsDerivativeCall(x::Expr)
    if x.head === :call && !isempty(x.args)
        x.args[1] === :der && return true
    end
    return any(_containsDerivativeCall, x.args)
end
_containsDerivativeCall(_) = false

"""
Return true when `x` is a single resolvable leaf: a plain Symbol (but not `:t`)
or a single-argument call `f(t)` (MTK variable-at-time encoding). Blocks that
wrap a single such expression also qualify.
"""
function _isSimpleLeafExpr(x)
    x = _unwrapBlock(x)
    x isa Symbol && return x !== :t
    if x isa Expr && x.head === :call && length(x.args) == 2
        return x.args[1] isa Symbol && x.args[2] === :t
    end
    return false
end

"""
Flatten a sum/difference expression into `(sign, term)` pairs, in place into `acc`.
Looks through `:block` wrappers so equations from `createResidualEquationsMTK`
(which emits each sub-expression inside `begin ... end`) flatten correctly.
"""
function _flattenAdditiveTerms!(acc::Vector{Tuple{Int,Any}}, expr, sign::Int = 1)
    expr = _unwrapBlock(expr)
    if expr isa Expr && expr.head === :call && !isempty(expr.args)
        fn = expr.args[1]
        if fn === :+ && length(expr.args) == 3
            _flattenAdditiveTerms!(acc, expr.args[2], sign)
            _flattenAdditiveTerms!(acc, expr.args[3], sign)
            return acc
        elseif fn === :- && length(expr.args) == 3
            _flattenAdditiveTerms!(acc, expr.args[2], sign)
            _flattenAdditiveTerms!(acc, expr.args[3], -sign)
            return acc
        elseif fn === :- && length(expr.args) == 2
            _flattenAdditiveTerms!(acc, expr.args[2], -sign)
            return acc
        end
    end
    push!(acc, (sign, expr))
    return acc
end

"""
Reconstruct a sum expression from `(sign, term)` pairs (left-associative).
Returns 0 for an empty list.
"""
function _buildSumExpr(terms::Vector{Tuple{Int,Any}})
    isempty(terms) && return 0
    local acc = nothing
    for (i, (sign, term)) in enumerate(terms)
        local piece = sign == 1 ? term : Expr(:call, :-, term)
        acc = i == 1 ? piece : Expr(:call, :+, acc, piece)
    end
    return acc
end

"""
Convert `0 ~ expr` to `lhs ~ rhs` when `expr` has exactly one simple-leaf term
with unit coefficient that appears only once and contains no derivative.

Conservative: does nothing when the pattern does not match.
"""
function residualToExplicit(eq_expr::Expr)
    if !(eq_expr.head === :call && length(eq_expr.args) == 3 && eq_expr.args[1] === :~)
        return eq_expr
    end
    _isZeroLiteral(eq_expr.args[2]) || return eq_expr

    rhs = eq_expr.args[3]
    terms = Tuple{Int,Any}[]
    _flattenAdditiveTerms!(terms, rhs)

    idx = findfirst(terms) do (sign, term)
        abs(sign) == 1 && _isSimpleLeafExpr(term) && !_containsDerivativeCall(term)
    end
    idx === nothing && return eq_expr

    cand_sign, cand = terms[idx]
    rest = deleteat!(terms, idx)
    rest_expr = _buildSumExpr(rest)

    if isempty(rest)
        return Expr(:call, :~, cand, 0)
    elseif cand_sign == 1
        # 0 ~ cand + rest  →  cand ~ -rest
        neg = rest_expr isa Integer ? -rest_expr : Expr(:call, :-, rest_expr)
        return Expr(:call, :~, cand, neg)
    else
        # 0 ~ -cand + rest  →  cand ~ rest
        return Expr(:call, :~, cand, rest_expr)
    end
end

"""
The number an expression of numeric literals and + - * / evaluates to,
or nothing. The emitters wrap literals in blocks with line numbers.
"""
function _numericLiteralValue(@nospecialize(ex))
    ex = _unwrapBlock(ex)
    ex isa Real && return ex
    (ex isa Expr && ex.head === :call && length(ex.args) >= 2 && ex.args[1] in (:+, :-, :*, :/)) || return nothing
    local args = Any[_numericLiteralValue(a) for a in @view(ex.args[2:end])]
    any(isnothing, args) && return nothing
    local op = ex.args[1] === :+ ? (+) : ex.args[1] === :- ? (-) : ex.args[1] === :* ? (*) : (/)
    return op(args...)
end

"""
    zeroDerivativeSymbols(equations) -> Vector{Symbol}

The variables of the equations `D(v) ~ c` whose right-hand side is a numeric
zero: `der(v) = 0` in the model, after `moveDerivativeToLHS` (which leaves
`-((0 - 0.0)) / ((1 - 0.0) - (0 - 0.0))`). Such a v changes only where an
initial algorithm, an initial equation or an event sets it.
"""
function zeroDerivativeSymbols(equations)::Vector{Symbol}
    local out = Symbol[]
    for eq in equations
        local e = _unwrapBlock(eq)
        (e isa Expr && e.head === :call && length(e.args) == 3 && e.args[1] === :~) || continue
        local lhs = e.args[2]
        (lhs isa Expr && lhs.head === :call && length(lhs.args) == 2 && lhs.args[1] in (:D, :der) &&
         lhs.args[2] isa Symbol) || continue
        local v = _numericLiteralValue(_unwrapBlock(e.args[3]))
        (v !== nothing && iszero(v)) && push!(out, lhs.args[2])
    end
    return out
end

"""
Expr-level replacement for `rewriteEquations`. Returns Vector{Expr}.
"""
function rewriteEquationsExprLevel(edeqs::Vector{Expr}; modelicaFuncNames::OrderedSet{Symbol} = OrderedSet{Symbol}())
    local result = Vector{Expr}(undef, length(edeqs))
    for (i, eq) in enumerate(edeqs)
        rewritten = moveDerivativeToLHS(eq)
        rewritten = residualToExplicit(rewritten)
        renameDerToD!(rewritten)
        if !isempty(modelicaFuncNames)
            qualifyModelicaFunctions!(rewritten, modelicaFuncNames)
        end
        result[i] = wrapWithInvokelatest(rewritten)
    end
    return result
end

"""
    eliminateIfEqRelays(equations) -> (Vector{Expr}, Dict{Symbol,Symbol})

Remove pure relay equations `A ~ B` where both sides are simple leaf
variables. Returns the filtered equation list and an alias map
`A => canonical` so callers can drop the aliased symbols from variable lists.

Chain A → B → C is resolved to A → C before substitution.

`preferKeep` names a set of symbols that must survive as the canonical
representative of their alias component (e.g. discretes referenced in an
event condition, whose name the generated callback reads from the state
vector). When a component contains such a symbol it is forced to be the
root so it is never substituted away; of two, the first in `preferKeep`'s order.

`avoid` names symbols that must not be a representative (the discretes the
demotion made algebraic: once the relay is gone they have no equation); a
component whose representative is one is re-rooted onto a member that is not.

`paramSyms` names symbols that are parameters (no module-global symbolic
binding). A relay touching one is kept as an equation rather than
eliminated: collapsing a bound variable onto a parameter strands the
canonical name at module scope, and `structural_simplify` aliases the
variable to the parameter correctly on its own.
"""
function eliminateIfEqRelays(equations::Vector{Expr};
                             preferKeep::OrderedSet{Symbol} = OrderedSet{Symbol}(),
                             paramSyms::OrderedSet{Symbol} = OrderedSet{Symbol}(),
                             avoid::AbstractSet{Symbol} = Set{Symbol}())
    #= Union-find (not a plain map): a variable that is the leaf-alias LHS of two
       relays (`A~B`, `A~C`) means A≡B≡C; a `raw[k]=v` map overwrites and drops one
       side, disconnecting it from its definer. Union-find keeps the component intact. =#
    local parent = Dict{Symbol,Symbol}()
    local non_relay = Vector{Expr}(undef, length(equations))
    local nKept::Int = 0
    for eq in equations
        if _isIfEqTmpRelay(eq)
            local (k, v) = _ifEqRelayPair(eq)
            #= A relay onto a parameter has no module-global binding for the
               canonical name; keep the equation so structural_simplify aliases
               the variable to the parameter itself. =#
            if !(k === nothing || v === nothing || k in paramSyms || v in paramSyms)
                local rk = _aliasRoot!(parent, k)
                local rv = _aliasRoot!(parent, v)
                rk === rv || (parent[rk] = rv)
                continue
            end
        end
        nKept += 1
        non_relay[nKept] = eq
    end
    isempty(parent) && return (equations, Dict{Symbol,Symbol}())
    resize!(non_relay, nKept)
    #= Re-root any component that contains a preferKeep symbol onto that symbol,
       so the alias map substitutes the other members toward it. =#
    local rank = Dict{Symbol,Int}(s => i for (i, s) in enumerate(preferKeep))
    if !isempty(preferKeep)
        local rootOf = Dict{Symbol,Symbol}()
        for k in keys(parent)
            local at::Int = get(rank, k, 0)
            at == 0 && continue
            local r = _aliasRoot!(parent, k)
            local best = get(rootOf, r, nothing)
            if best === nothing || at < rank[best]
                rootOf[r] = k
            end
        end
        for (r, keep) in rootOf
            r == keep && continue
            parent[r] = keep
            parent[keep] = keep
        end
    end
    #= A component an equation pins to a constant (`0 ~ x - false`: MSL StateGraphRoot's `suspend = false`, read
       through the ports' `subgraphStatePort.suspend`) is defined by it: its representative a member the demotion
       made algebraic, where it has one, first in `preferKeep`'s order. A held member kept its dummy der equation as
       representative, one equation too many (Buildings StageIndex with the arrays kept: the equations' order chose
       `sta[1]` over the demoted `sta[3]`, ExtraEquationsSystemException). =#
    local pinned = Set{Symbol}()
    if !isempty(avoid)
        for eq in non_relay
            local s = _constantPinnedSymbol(eq)
            s === nothing || push!(pinned, s)
        end
        for (r, ms) in _aliasMembers!(parent)
            (r in avoid || !any(in(pinned), ms)) && continue
            #= by name: Symbols sort as their strings =#
            local cands = sort!(filter(in(avoid), ms); by = m -> (get(rank, m, typemax(Int)), m))
            isempty(cands) && continue
            local keep = first(cands)
            parent[r] = keep
            parent[keep] = keep
        end
    end
    #= A component whose representative is to be avoided and that no other equation reads (it has none once the
       relays are gone; one another equation defines is a representative as before: MSL Digital's auxiliaries)
       re-rooted onto its first other member (by name) that is not. =#
    if !isempty(avoid)
        local others = Set{Symbol}()
        for eq in non_relay
            _collectSymbols!(others, eq)
        end
        for (r, ms) in _aliasMembers!(parent)
            (r in avoid && !(r in others) && !any(in(pinned), ms)) || continue
            sort!(ms)
            local i = findfirst(m -> !(m in avoid), ms)
            i === nothing && continue
            local keep = ms[i]
            parent[r] = keep
            parent[keep] = keep
        end
    end
    local alias = Dict{Symbol,Symbol}()
    for k in keys(parent)
        local r = _aliasRoot!(parent, k)
        k === r || (alias[k] = r)
    end
    return (Expr[_substSyms(eq, alias) for eq in non_relay], alias)
end

"The representative of `x` in the union-find `parent` (`eliminateIfEqRelays`), which `x` is added to where it is new."
function _aliasRoot!(parent::Dict{Symbol,Symbol}, x::Symbol)::Symbol
    local up::Symbol = get!(parent, x, x)
    while up !== x
        x = up
        up = parent[x]
    end
    return x
end

"The members of each component of the union-find `parent` (`eliminateIfEqRelays`), by representative."
function _aliasMembers!(parent::Dict{Symbol,Symbol})::Dict{Symbol,Vector{Symbol}}
    local members = Dict{Symbol,Vector{Symbol}}()
    for k in keys(parent)
        push!(get!(Vector{Symbol}, members, _aliasRoot!(parent, k)), k)
    end
    return members
end

"""
The variable an equation `x ~ c`, `c ~ x` or `0 ~ x - c` (`0 ~ c - x`) pins to a constant `c` (literals and
arithmetic of them: `false`, `-(-false)`), `nothing` for another equation.
"""
function _constantPinnedSymbol(@nospecialize(eq))::Union{Nothing, Symbol}
    local e = _unwrapBlock(eq)
    (e isa Expr && e.head === :call && length(e.args) == 3 && e.args[1] === :~) || return nothing
    local (l, r) = (_unwrapBlock(e.args[2]), _unwrapBlock(e.args[3]))
    if _isZeroLiteral(l) && r isa Expr && r.head === :call && length(r.args) == 3 && r.args[1] === :-
        (l, r) = (_unwrapBlock(r.args[2]), _unwrapBlock(r.args[3]))
    end
    local x = _simpleLeafSymbol(l)
    x !== nothing && _isConstantExpr(r) && return x
    x = _simpleLeafSymbol(r)
    x !== nothing && _isConstantExpr(l) && return x
    return nothing
end

"Whether `x` is a literal or arithmetic and logical negation of literals."
function _isConstantExpr(@nospecialize(x))::Bool
    x = _unwrapBlock(x)
    x isa Union{Bool, Number} && return true
    (x isa Expr && x.head === :call && x.args[1] in (:+, :-, :*, :/, :!)) || return false
    return all(_isConstantExpr, @view(x.args[2:end]))
end

"The symbols an expression reads, added to `out`."
function _collectSymbols!(out::Set{Symbol}, @nospecialize(ex))::Set{Symbol}
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr
        for a in ex.args
            _collectSymbols!(out, a)
        end
    end
    return out
end

# Extract symbol from any simple leaf (plain Symbol or sym(t) call).
function _simpleLeafSymbol(x)
    x = _unwrapBlock(x)
    x isa Symbol && return x
    if x isa Expr && x.head === :call && length(x.args) == 2 && x.args[2] === :t
        x.args[1] isa Symbol && return x.args[1]
    end
    return nothing
end

# Detect pure leaf aliases in both post-rewrite (`A(t) ~ B(t)`) and
# pre-rewrite (`0 ~ A(t) - B(t)`) forms.  MTK's alias_elimination cannot
# subtract two SymReal leaf variables, so these are eliminated before MTK.
function _isIfEqTmpRelay(eq)
    eq isa Expr || return false
    eq.head === :call || return false
    length(eq.args) == 3 || return false
    eq.args[1] === :~ || return false
    local lhs2 = _unwrapBlock(eq.args[2])
    local rhs2 = _unwrapBlock(eq.args[3])
    # Post-rewrite: A(t) ~ B(t)
    if _isSimpleLeafExpr(lhs2) && _isSimpleLeafExpr(rhs2)
        return true
    end
    # Pre-rewrite: 0 ~ A - B
    _isZeroLiteral(lhs2) || return false
    rhs2 isa Expr || return false
    rhs2.head === :call || return false
    rhs2.args[1] === :- && length(rhs2.args) == 3 || return false
    local a = _unwrapBlock(rhs2.args[2])
    local b = _unwrapBlock(rhs2.args[3])
    return _isSimpleLeafExpr(a) && _isSimpleLeafExpr(b)
end

# Extract (alias_sym, canonical_sym) from a relay.
# alias_sym → canonical_sym (alias_sym gets substituted away).
function _ifEqRelayPair(eq)
    local lhs = _unwrapBlock(eq.args[2])
    local rhs = _unwrapBlock(eq.args[3])
    if _isZeroLiteral(lhs)
        # Pre-rewrite: 0 ~ A - B  →  A → B
        local a = _unwrapBlock(rhs.args[2])
        local b = _unwrapBlock(rhs.args[3])
        return (_simpleLeafSymbol(a), _simpleLeafSymbol(b))
    end
    # Post-rewrite: A(t) ~ B(t)  →  A → B
    return (_simpleLeafSymbol(lhs), _simpleLeafSymbol(rhs))
end

_substSyms(x, _) = x
_substSyms(sym::Symbol, alias::Dict{Symbol,Symbol}) = get(alias, sym, sym)
function _substSyms(ex::Expr, alias::Dict{Symbol,Symbol})
    #= Affect bodies read NamedTuple fields through QuoteNodes; rewrite those in
       step with the kw keys or an aliased read misses its observed entry. =#
    if ex.head === :. && length(ex.args) == 2 &&
       (ex.args[1] === :observed || ex.args[1] === :modified) &&
       ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
        local quoted = ex.args[2].value
        return Expr(:., ex.args[1], QuoteNode(get(alias, quoted, quoted)))
    end
    return _exprOfArgs(ex.head, Any[_substSyms(a, alias) for a in ex.args])
end
