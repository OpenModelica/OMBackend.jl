#= The initial system's blocks of one level (none reads another's unknowns) solved in lockstep: one evaluation of the
   system per round for all of them, each block's solution the one it has solved alone (ScalableTestSuite's heat
   exchangers: 3837 blocks of one state each, each evaluating the whole system: quadratic in the blocks). =#
using Test
import OMBackend

@testset "Initial blocks of one level solved in lockstep" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  local n::Int = 40
  local calls::Base.RefValue{Int} = Ref(0)
  local throws::Base.RefValue{Int} = Ref(0)
  #= rows 1-30 each read their own unknown (level 1, nonlinear), rows 31-40 also one of the first (level 2); the system
     throws where the unknowns of blocks 5 and 6 are both in (1, 1.5), short of their solutions (1.516, 1.634): trial
     points of the two at once, which a block solved alone never sees (the other at its start or its solution). Such a
     round is evaluated block by block. =#
  local residual! = function (r::Vector{Float64}, z::Vector{Float64})
    calls[] += 1
    (1.0 < z[5] < 1.5 && 1.0 < z[6] < 1.5) && (throws[] += 1; throw(DomainError(z[5], "two trial points at once")))
    for i in 1:30
      r[i] = z[i]^3 + z[i] - i
    end
    for i in 31:40
      r[i] = z[i] - 2 * z[i - 30]
    end
    return nothing
  end
  local reads::Vector{Vector{Int}} = [[[i] for i in 1:30]; [[i, i - 30] for i in 31:40]]
  local (blocks, incidence) = AG.initialBlocks(residual!, zeros(n), ones(n), reads)
  @test length(blocks) == n
  @test length.(AG._blockLevels(blocks, incidence)) == [30, 10]
  #= each block alone, in the blocks' order =#
  calls[] = 0
  local alone::Vector{Float64} = zeros(n)
  @test all(b -> AG._solveBlock!(alone, residual!, ones(n), b), blocks)
  local aloneCalls::Int = calls[]
  calls[] = 0
  local (ok, z, _) = AG.sortedInitialSolve(residual!, zeros(n), ones(n), reads)
  @test ok
  @test throws[] > 0
  @test z == alone
  @test calls[] < aloneCalls / 4
  local r::Vector{Float64} = zeros(n)
  residual!(r, z)
  @test maximum(abs, r) < 1e-8
  #= at most `steps` steps: a step of homotopy()'s continuation gives up early (CONTINUATION_SOLVE_STEPS) =#
  local cubic! = (r, z) -> (r[1] = z[1]^3 + z[1] - 31; nothing)
  @test AG.scaledTrustRegionSolve(cubic!, [0.0], [1.0])[1]
  @test !AG.scaledTrustRegionSolve(cubic!, [0.0], [1.0], 1)[1]
end

@testset "An initial system's differences by groups of unknowns" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  local calls::Base.RefValue{Int} = Ref(0)
  #= a chain, one block: each row reads its unknown and the two beside it; the square root is of one row's unknown, whose
     trial points below 0 throw =#
  local n::Int = 30
  local chain! = function (r::Vector{Float64}, z::Vector{Float64})
    calls[] += 1
    for i in 1:n
      r[i] = z[i]^3 + 3 * z[i] - (i > 1 ? z[i - 1] : 0.0) - (i < n ? z[i + 1] : 0.0) - sin(i)
    end
    r[7] += sqrt(z[7])
    return nothing
  end
  local reads::Vector{Vector{Int}} = [collect(max(1, i - 1):min(n, i + 1)) for i in 1:n]
  @test length(AG.ColumnGroups(n, reads).groups) == 3
  @test length(AG.ColumnGroups(n, nothing).groups) == n
  local (ok, z, _) = AG.scaledTrustRegionSolve(chain!, fill(0.1, n), ones(n), 1000, reads)
  local grouped::Int = calls[]
  calls[] = 0
  local (okEach, zEach, _) = AG.scaledTrustRegionSolve(chain!, fill(0.1, n), ones(n))
  @test ok && okEach
  @test z == zEach
  @test grouped < calls[] / 3
end
