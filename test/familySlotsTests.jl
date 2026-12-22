#= Author: John Tinnerholm

   A slot of an array model's loop family with one value in all its members, written as that value in the family's
   residuals (`_familyStatement`): MSL BranchingDynamicPipes' 21 families of one cell each, half of its module's code,
   read every subscript from a table, and no call they repeat was shared. =#
using Test
import OMBackend

@testset "A loop family's slots with one value in all its members" begin
  local APDE = OMBackend.CodeGeneration.ArrayPreserveDE
  local code::Expr = :(_rv[1] = a[10 + (s1 - 1)] - u[(s2 - 1) * 2 + 1])
  local column::Expr = :(LOOP_COLS_1[1, _m])
  local statement = (cols::Vector{Int}) -> Base.remove_linenums!(APDE._familyStatement(code, 2, [1 2 3; 4 4 5], cols, column))
  #= one member: literal subscripts, no table read =#
  @test statement([2]) == Expr(:let, Expr(:block), :(_rv[1] = a[11] - u[7]))
  #= two members with the same second slot: that one a literal =#
  local two::Expr = statement([1, 2])
  @test two.args[2] == :(_rv[1] = a[10 + (s1 - 1)] - u[7])
  @test [b.args[1] for b in two.args[1].args] == [:_col, :s1]
end
