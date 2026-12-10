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

@testset "upper_bound_L2_opnorm on BigFloat balls: Rump (2011) in Float64" begin
    setprecision(BigFloat, 256) do
        rng = MersenneTwister(64)
        for T in (Float64, ComplexF64), n in (40, 120)
            A = randn(rng, T, n, n)
            # midpoints that Float64 does not represent, and a radius
            Ab = BallMatrix(big.(A) .+ big(1) / 3 * big(1e-20), fill(big(1e-30), n, n))
            o = big(opnorm(A))
            b = upper_bound_L2_opnorm(Ab)
            @test b isa BigFloat
            @test o * (1 - 1e-12) <= b <= o * (1 + 1e-3)
            native = upper_bound_L2_opnorm(Ab; float64 = false)
            @test native >= o * (1 - 1e-12)
            @test b < native                                     # the Rump (2011) bound
            # a tolerance below what the conversion costs sends the call to BigFloat
            @test upper_bound_L2_opnorm(Ab; float64_rtol = 1e-30) == native
            # every member below the bound
            for _ in 1:3
                X = mid(Ab) .+ big(1e-30) .* (2 .* rand(rng, n, n) .- 1)
                @test big(opnorm(Complex{Float64}.(X))) * (1 - 1e-12) <= b
            end
        end
        # entries outside the Float64 range: the power-of-two scaling
        A = randn(rng, 30, 30)
        for f in (big(10)^400, big(10)^-400)
            b = upper_bound_L2_opnorm(BallMatrix(big.(A) .* f))
            @test big(opnorm(A)) * f * (1 - 1e-12) <= b <= big(opnorm(A)) * f * (1 + 1e-3)
        end
        @test upper_bound_L2_opnorm(BallMatrix(zeros(BigFloat, 3, 3))) == 0
    end
end
