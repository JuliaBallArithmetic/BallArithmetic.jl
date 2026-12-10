using Test
using BallArithmetic
using LinearAlgebra
using Random

@testset "definiteness_bound_L2_opnorm: Rump (2011), (3.18) and (3.19)" begin
    rng = MersenneTwister(2011)
    for T in (Float64, ComplexF64), n in (50, 200)
        A = randn(rng, T, n, n)
        o = opnorm(A)
        for M in (A, A + A')               # (3.18), and (3.19) for the Hermitian one
            oM = opnorm(M)
            b = definiteness_bound_L2_opnorm(BallMatrix(M))
            # the bound is above the norm by the relative margin e = 1e-6, times at most 10²
            @test b >= oM * (1 + 1e-9)
            @test b <= oM * (1 + 1e-3)
        end
        # a ball: every member below the bound
        R = fill(1e-8, n, n)
        b = definiteness_bound_L2_opnorm(BallMatrix(A, R))
        @test b >= o + 1e-8 * n * (1 - 1e-6)    # ‖R‖₂ = n·1e-8 is added
        for _ in 1:5
            X = A .+ 1e-8 .* (2 .* rand(rng, n, n) .- 1)
            @test opnorm(X) <= b
        end
        @test upper_bound_L2_opnorm(BallMatrix(A); definite = true) == min(
            upper_bound_L2_opnorm(BallMatrix(A)), definiteness_bound_L2_opnorm(BallMatrix(A)))
    end
    # rectangular and zero
    A = randn(rng, 30, 70)
    b = definiteness_bound_L2_opnorm(BallMatrix(A))
    @test opnorm(A) <= b <= opnorm(A) * (1 + 1e-3)
    @test definiteness_bound_L2_opnorm(BallMatrix(zeros(4, 4))) == 0
    @test definiteness_bound_L2_opnorm(BallMatrix(zeros(4, 4), fill(1.0, 4, 4))) >= 4
end
