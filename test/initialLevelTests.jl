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
  #= rounds of `steps` steps while the residual shrinks (CONTINUATION_SOLVE_STEPS; DeltaRobot takes more than 100): the
     root found all the same; without one, given up in the first rounds =#
  local evaluations::Base.RefValue{Int} = Ref(0)
  local decay! = (r, z) -> (evaluations[] += 1; r[1] = exp(z[1]) - 1.0e-9; nothing)
  local (found::Bool, root::Vector{Float64}, _) = AG.scaledTrustRegionSolve(decay!, [5.0], [1.0], 2, nothing, 0)
  @test found && exp(root[1]) < 1.0e-7
  local rootless! = (r, z) -> (evaluations[] += 1; r[1] = z[1]^2 + 1; nothing)
  evaluations[] = 0
  @test !AG.scaledTrustRegionSolve(rootless!, [3.0], [1.0], 5, nothing, 0)[1]
  @test evaluations[] < 100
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

@testset "An initial system singular at its start values" begin
  local AG::Module = OMBackend.CodeGeneration.ArrayPreserveDE
  #= two cells with the pressures and temperatures (p1, p2, T1, T2), a flow of 0.01 through them, heated in the first: at
     equal pressures the flow is 0 and no row reads T1 =#
  local cells! = function (r::Vector{Float64}, z::Vector{Float64})
    local (p1, p2, T1, T2) = z
    local flow::Float64 = p1 - p2
    r[1] = 0.01 - flow
    r[2] = flow - 1e-5 * (p2 - 1e5)
    r[3] = 0.01 * 300 + 5 - flow * T1
    r[4] = flow * (T1 - T2) - 0.1 * (T2 - 293)
    return nothing
  end
  local start::Vector{Float64} = [1.3e5, 1.3e5, 353.0, 353.0]
  local reads::Vector{Vector{Int}} = [[1, 2], [1, 2], [1, 2, 3], [1, 2, 3, 4]]
  @test !AG.scaledTrustRegionSolve(cells!, start, start, AG.INITIAL_SOLVE_STEPS, reads)[1]
  local (ok, z) = AG.leastNormNewton(cells!, start, start, reads)
  @test ok
  @test z ≈ [101000.01, 101000.0, 800.0, 37.3 / 0.11] rtol = 1e-9
  @test AG._solveInitial(cells!, start, start, AG.INITIAL_SOLVE_STEPS, reads)[2] == z
  #= singular at every point: no solution, although all points of a line are =#
  @test !AG.leastNormNewton((r, z) -> (r .= z[1] + z[2] - 3; nothing), [1.0, 1.0], [1.0, 1.0])[1]
  #= not singular: the second unknown is determined, by a coefficient far below the first one's =#
  local small! = (r, z) -> (r[1] = z[1]; r[2] = z[1] + 1e-16 * z[2]; nothing)
  local (okSmall, zSmall) = AG.leastNormNewton(small!, [0.0, 1.0], [1.0, 1.0])
  @test okSmall
  @test abs(zSmall[2]) < 1e-6
end
