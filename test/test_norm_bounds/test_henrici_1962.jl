using Test
using LinearAlgebra
using Random
using BallArithmetic

@testset "Henrici bound for the inverse of a triangular matrix" begin
    rng = MersenneTwister(20261215)

    @testset "an upper bound of ‖U⁻¹‖₂ for the members of the ball, $S" for S in (Float64,
        ComplexF64)
        for n in (1, 2, 5, 12), _ in 1:30
            Uc = Matrix(UpperTriangular(randn(rng, S, n, n) .* 0.3)) +
                 Diagonal(S.(rand(rng, n) .+ 1.0) .* rand(rng, (-1, 1), n))
            Ur = Matrix(UpperTriangular(rand(rng, n, n))) .* 10.0^rand(rng, -8:-2)
            U = BallMatrix(Uc, Ur)
            bound = henrici_inverse_two_norm_bound(U)
            @test isfinite(bound)
            for _ in 1:5          # members of the ball, upper triangular
                M = Uc + triu((2 .* rand(rng, n, n) .- 1) .* Ur) .*
                         (S <: Complex ? cis.(2π .* rand(rng, n, n)) : 1)
                @test opnorm(inv(M)) <= bound
            end
            @test henrici_inverse_two_norm_bound(Uc) >= opnorm(inv(Uc))
        end
    end

    @testset "the value of the formula" begin
        d = [3.0, -2.0, 5.0, 0.5im]
        @test henrici_inverse_two_norm_bound(Matrix(Diagonal(d))) == 2.0       # N = 0: 1/δ
        @test henrici_inverse_two_norm_bound(fill(4.0, 1, 1)) == 0.25
        # δ = 1 and ‖N‖₂ = 1 for the Jordan block of order m: (1 + ⋯ + 1)/1 = m
        for m in (2, 6, 10)
            J = Matrix(Bidiagonal(ones(m), ones(m - 1), :U))
            b = henrici_inverse_two_norm_bound(J)
            @test opnorm(inv(J)) <= b
            @test b <= m * (1 + 1e-12)
        end
    end

    @testset "Inf where a diagonal entry may vanish; the arguments are checked" begin
        @test henrici_inverse_two_norm_bound([1.0 2.0; 0.0 0.0]) == Inf
        @test henrici_inverse_two_norm_bound(BallMatrix([1.0 2.0; 0.0 1e-3],
            [0.0 0.0; 0.0 1e-2])) == Inf
        @test_throws ArgumentError henrici_inverse_two_norm_bound([1.0 0.0; 1.0 1.0])
        @test_throws DimensionMismatch henrici_inverse_two_norm_bound(ones(2, 3))
    end
end
