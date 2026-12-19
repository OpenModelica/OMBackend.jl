#= Author: John Tinnerholm

   The element copies `a[i] = ±a[j]` out of the array code's solver functions (ArrayPreserveDE._withoutAliasCopies):
   in RHS!, the crossing functions, the torn blocks and the loop families' residuals a read of a copied element reads
   its source, and the copy goes where nothing else needs it. Three cases that went wrong before: a read inside a call
   whose result is indexed (MSL Spice3's `(mosCalcNoBypassCode(..., [a[55], ...]))[1 + _run]`: the copy went, the read
   stayed); a copy in a torn block whose element is a result of equations! (MSL HeatingNPN_NORGate: R1.n.v read from
   memory never written); a loop family's residuals (`LOOPRES_f!`, subscripts by member from `LOOP_COLS_f`), which
   left every copy in place. =#
using Test
import OMBackend

"The copies `a[i] = ±a[j]` in the function `name` of `code`."
function _copiesIn(code::Expr, name::Symbol)::Int
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local defs::Vector{Expr} = Expr[]
  APDE._functionsIn!(defs, code)
  local count(x) = x isa Expr ? (APDE._copyOf(x)[1] ? 1 : 0) + sum(count, x.args; init = 0) : 0
  return sum(d -> APDE._functionName(d) === name ? count(d.args[2]) : 0, defs; init = 0)
end

"The elements of `a` the function `name` of `code` reads at literal subscripts (not those it assigns)."
function _literalReads(code::Expr, name::Symbol)::Set{Int}
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local defs::Vector{Expr} = Expr[]
  APDE._functionsIn!(defs, code)
  local out::Set{Int} = Set{Int}()
  local walk(x) = x isa Expr && ((x.head === :ref && x.args[1] === :a && x.args[2] isa Int && push!(out, x.args[2]));
                                 foreach(walk, x.head === :(=) ? x.args[2:end] : x.args))
  foreach(d -> APDE._functionName(d) === name && walk(d.args[2]), defs)
  return out
end

"""
A model module's functions with element copies: two loop-family members (`LOOP_COLS_1`: member m at column m), their
unknowns a[2], a[3] (`LOOP_IDS_1`, nS = 1); `f` the model's function.
"""
function _aliasTestCode()::Expr
  return quote
    const LOOP_COLS_1 = $([1 2])
    const LOOP_IDS_1 = $([3 4])
    function RHS!(du, u, p, t)
      local a = p.abuf
      a[1] = u[1]
      a[4] = a[1]
      a[5] = a[4]
      a[8] = -(a[4])
      a[6] = (f(a[8], [a[5]]))[1]
      loopFamilySolve!(LOOPRES!, 1, LOOP_IDS_1, LOOP_GUESS_1, LOOP_NOMINAL_1, LOOP_INITIAL_1, 1, false, false, false,
                       du, a, u, p, t, z, mode, fire)
      BLOCKS!(1, res, y, du, a, u, p, t, z, mode, fire)
      du[1] = a[6] + a[5]
    end
    function equations!(du, a, u, p, t, z, mode, fire)
      a[1] = u[1]
      a[4] = a[1]
      a[5] = a[4]
      a[8] = -(a[4])
      a[6] = (f(a[8], [a[5]]))[1]
      BLOCKS!(1, res, y, du, a, u, p, t, z, mode, fire)
    end
    function BLOCKS!(k, res, y, du, a, u, p, t, z, mode, fire)
      k == 1 && return BLOCK_1!(res, y, du, a, u, p, t, z, mode, fire)
      return nothing
    end
    function BLOCK_1!(res, y, du, a, u, p, t, z, mode, fire)
      a[7] = a[1]
      res[1] = a[7] - y[1]
    end
    function LOOPRES!(f, rv, du, a, u, p, t, z, mode, fire, m)
      f == 1 && return LOOPRES_1!(rv, du, a, u, p, t, z, mode, fire, m)
      return nothing
    end
    function LOOPRES_1!(_rv, du, a, u, p, t, z, mode, fire, _m)
      let _col = LOOP_COLS_1[1, _m], s1 = $([1 2])[1, _col]
        _rv[1] = a[3 + s1] - a[1 + s1]
      end
    end
    function f(x, v)
      return [x + v[1]]
    end
  end
end

@testset "Element copies out of the solver's functions (array code)" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local code::Expr = _aliasTestCode()
  local out::Expr = APDE._withoutAliasCopies(code, Set{Symbol}([:f]))
  #= RHS!: no copies, its reads (also inside f's indexed call) of the source; equations! keeps its own =#
  @test _copiesIn(out, :RHS!) == 0
  @test _literalReads(out, :RHS!) == Set([1, 6])
  @test _copiesIn(out, :equations!) == 3
  #= the block's copy writes a result of equations!, which has none of its own: it stays; its read is the source =#
  @test _copiesIn(out, :BLOCK_1!) == 1
  @test _literalReads(out, :BLOCK_1!) == Set([1])
  #= the loop family's residuals: a[4], a[5] of both members read as a[1] =#
  local residuals::String = string(out)
  @test !occursin("a[3 + s1]", residuals)
  #= a loop family's residuals without their table: the code as it is =#
  local noTable::Expr = deepcopy(code)
  noTable.args = filter(x -> !(x isa Expr && x.head === :const && x.args[1].args[1] === :LOOP_COLS_1), noTable.args)
  @test APDE._withoutAliasCopies(noTable, Set{Symbol}([:f])) === noTable
end
